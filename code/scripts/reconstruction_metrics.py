"""Metric partial-surface evaluation, independent of frozen depth protocol v1."""
import hashlib
import json

import numpy as np
from scipy.spatial import cKDTree
import torch


ROLES = {'observed': (0, 1), 'target': (2,), 'joint': (0, 1, 2)}
SPEC = {
    'version': 'scannet-partial-reconstruction-v1',
    'input_depth_units': 'meters; already registered at inference from observations',
    'coordinate_frame': 'dataset world; integer pixel centers; supplied K and c2w',
    'scale_fitting': 'none during scoring; never fit to GT depth or target geometry',
    'roles': {name: list(views) for name, views in ROLES.items()},
    'representation': 'depth-backprojected partial surface; not native Gaussian centers or a full-room mesh',
    'evaluation_domain': 'valid-GT pixel rays of the selected views; no whole-room GT',
    'depth_mask': 'dataset valid AND finite GT AND GT>0; no depth cap',
    'prediction_mask': 'same evaluation domain AND finite prediction AND prediction>0',
    'voxel_size_m': 0.02, 'voxel_representative': 'centroid',
    'max_points_per_cloud': 50000, 'sampling_seed': 0,
    'distance': 'unsquared Euclidean nearest neighbor',
    'Accuracy': 'mean prediction-to-GT distance',
    'Completeness': 'mean GT-to-prediction distance',
    'CD': '(Accuracy+Completeness)/2', 'report_units': 'centimeters',
    'aggregation': 'equal weight per scored manifest tuple, not full-scene mesh averaging',
    'empty_prediction': 'count failure; primary distances null if any GT-valid sample has no predicted points; conditional mean explicitly separate',
    'empty_gt': 'count separately; no geometric reference available',
}
SPEC_HASH = hashlib.sha256(json.dumps(SPEC, sort_keys=True).encode()).hexdigest()


def _array(value):
    return value.detach().float().cpu().numpy() if torch.is_tensor(value) else np.asarray(value)


def backproject(depth, mask, intrinsics, c2w):
    depth = np.asarray(depth, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    c2w = np.asarray(c2w, dtype=np.float64)
    if depth.ndim != 2 or mask.shape != depth.shape or intrinsics.shape != (3, 3) or c2w.shape != (4, 4):
        raise ValueError('Expected HW depth/mask, 3x3 K and 4x4 c2w')
    if not np.isfinite(intrinsics).all() or not np.isfinite(c2w).all():
        raise ValueError('Nonfinite evaluation camera')
    if not np.allclose(c2w[3], [0, 0, 0, 1], atol=1e-5):
        raise ValueError('Evaluation camera must be homogeneous c2w')
    rotation = c2w[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-4) or not np.isclose(np.linalg.det(rotation), 1, atol=1e-4):
        raise ValueError('c2w rotation must be proper; it cannot contain scale')
    yy, xx = np.nonzero(mask & np.isfinite(depth) & (depth > 0))
    pixels = np.stack([xx, yy, np.ones_like(xx)], -1)
    rays = pixels @ np.linalg.inv(intrinsics).T
    if not np.allclose(rays[:, 2], 1, atol=1e-6):
        raise ValueError('Depth must be camera z with a standard calibrated K')
    camera = rays * depth[yy, xx, None]
    return camera @ rotation.T + c2w[:3, 3]


def sample_surface(points):
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError('Expected finite Nx3 metric points')
    if not len(points):
        return points
    # Float64 voxel keys avoid integer overflow for finite but extreme predictions.
    cells = np.floor(points / SPEC['voxel_size_m'])
    _, indices, count = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
    centroids = np.stack([np.bincount(indices, weights=points[:, axis]) / count for axis in range(3)], -1)
    if len(centroids) > SPEC['max_points_per_cloud']:
        indices = np.random.default_rng(SPEC['sampling_seed']).choice(
            len(centroids), SPEC['max_points_per_cloud'], replace=False)
        centroids = centroids[np.sort(indices)]
    return centroids


def surface_distances(predicted, truth):
    if not len(predicted) or not len(truth):
        raise ValueError('Nearest-neighbor distances require two nonempty surfaces')
    accuracy = float(cKDTree(truth).query(predicted, workers=1)[0].mean())
    completeness = float(cKDTree(predicted).query(truth, workers=1)[0].mean())
    return np.array([accuracy, completeness, (accuracy + completeness) / 2], dtype=np.float64)


def reconstruction_sums(predicted_depth, gt_depth, valid, intrinsics, c2w):
    """Returns ten additive totals per role; consumes no GT-fitted scale."""
    pred, gt, valid, ks, poses = map(_array, (predicted_depth, gt_depth, valid, intrinsics, c2w))
    if pred.shape != gt.shape or valid.shape != gt.shape or gt.ndim != 3 or gt.shape[0] != 3:
        raise ValueError('Expected three same-resolution VHW depth maps and masks')
    if ks.shape != (3, 3, 3) or poses.shape != (3, 4, 4):
        raise ValueError('Expected three supplied K/c2w cameras')
    clouds, references, masks, good_masks = [], [], [], []
    for view in range(3):
        mask = valid[view].astype(bool) & np.isfinite(gt[view]) & (gt[view] > 0)
        good = mask & np.isfinite(pred[view]) & (pred[view] > 0)
        clouds.append(backproject(pred[view], good, ks[view], poses[view]))
        references.append(backproject(gt[view], mask, ks[view], poses[view]))
        masks.append(mask); good_masks.append(good)
    totals = {}
    for role, views in ROLES.items():
        cloud = sample_surface(np.concatenate([clouds[v] for v in views]))
        reference = sample_surface(np.concatenate([references[v] for v in views]))
        total = np.zeros(10, dtype=np.float64)
        # distances, scored samples, empty prediction/GT, invalid/GT pixels, sampled pred/GT points
        total[6] = sum((masks[v] & ~good_masks[v]).sum() for v in views)
        total[7] = sum(masks[v].sum() for v in views)
        total[8:10] = [len(cloud), len(reference)]
        if not len(reference):
            total[5] = 1
        elif not len(cloud):
            total[4] = 1
        else:
            total[:3] = surface_distances(cloud, reference)
            total[3] = 1
        totals[role] = total
    return totals


def reconstruction_result(totals):
    values = _array(totals).astype(np.float64)
    if values.shape != (10,) or not np.isfinite(values).all():
        raise ValueError('Invalid reconstruction aggregate')
    scored, failed, empty_gt = map(int, values[3:6])
    distances = {name: float(value * 100 / scored) if scored else None
                 for name, value in zip(['Accuracy_cm', 'Completeness_cm', 'CD_cm'], values[:3])}
    return dict(**{name: value if not failed else None for name, value in distances.items()},
                conditional_nonempty_mean=distances,
                samples_scored=scored, empty_prediction_samples=failed, empty_gt_samples=empty_gt,
                empty_prediction_fraction=failed / (scored + failed) if scored + failed else None,
                invalid_depth_fraction=float(values[6] / values[7]) if values[7] else None,
                valid_gt_pixels=int(values[7]), sampled_prediction_points=int(values[8]), sampled_gt_points=int(values[9]))


def self_test():
    torch.set_num_threads(1)
    gt = np.ones((3, 4, 4), dtype=np.float64)
    mask = np.ones_like(gt, dtype=bool)
    ks = np.repeat(np.array([[10., 0, 1.5], [0, 10., 1.5], [0, 0, 1.]])[None], 3, axis=0)
    poses = np.repeat(np.eye(4)[None], 3, axis=0)
    exact = reconstruction_sums(gt, gt, mask, ks, poses)
    for total in exact.values():
        assert np.allclose(total[:3], 0) and total[3] == 1
    # A scale error must stay visible instead of being fitted away with GT.
    wrong = reconstruction_sums(gt * 2, gt, mask, ks, poses)
    assert wrong['joint'][2] >= 1 and reconstruction_result(wrong['joint'])['CD_cm'] >= 100
    pred = np.array([[0., 0, 0]])
    truth = np.array([[0., 0, 0], [2., 0, 0]])
    assert np.allclose(surface_distances(pred, truth), [0, 1, .5])
    assert np.allclose(surface_distances(truth, pred), [1, 0, .5])
    # Distinct known cameras must fuse observations of the same surface coherently.
    poses[1, 0, 3] = .1
    points0 = backproject(gt[0], mask[0], ks[0], poses[0])
    points1 = backproject(gt[1], mask[1], ks[1], poses[1])
    assert np.allclose(points0[1], points1[0])
    rotation = np.array([[0., -1, 0], [1, 0, 0], [0, 0, 1]])
    poses[0, :3, :3] = rotation; poses[0, :3, 3] = [2, 3, 4]
    transformed = backproject(gt[0], mask[0], ks[0], poses[0])
    assert np.allclose(transformed, points0 @ rotation.T + [2, 3, 4])
    empty = reconstruction_sums(np.zeros_like(gt), gt, mask, ks, poses)
    result = reconstruction_result(empty['joint'] + exact['joint'])
    assert result['CD_cm'] is None and result['empty_prediction_samples'] == 1
    assert result['conditional_nonempty_mean']['CD_cm'] == 0
    partial = gt.copy(); partial[0, 0, 0] = np.nan
    total = reconstruction_sums(partial, gt, mask, ks, poses)['observed']
    assert reconstruction_result(total)['invalid_depth_fraction'] == 1 / 32
    no_gt = reconstruction_sums(gt, gt, np.zeros_like(mask), ks, poses)['joint']
    assert reconstruction_result(no_gt)['empty_gt_samples'] == 1
    repeated = np.repeat(points0, 3, axis=0)
    assert np.allclose(sample_surface(points0), sample_surface(repeated))
    extreme = sample_surface(np.array([[1e25, 0., 1.]]))
    assert np.isfinite(extreme).all() and extreme[0, 0] == 1e25
    old_limit = SPEC['max_points_per_cloud']
    SPEC['max_points_per_cloud'] = 5
    try:
        assert np.array_equal(sample_surface(points0), sample_surface(points0))
    finally:
        SPEC['max_points_per_cloud'] = old_limit
    print('PASS: metric scale, direction, c2w, multi-view fusion, deterministic sampling, invalid/empty failures')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--self-test', action='store_true', required=True)
    parser.parse_args()
    self_test()
