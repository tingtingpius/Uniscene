"""Frozen ScanNet20 evaluation primitives, protocol version 1.

Run the CPU checks with: python unified_eval_metrics.py --self-test
"""
import hashlib
import json
import math
import os
from pathlib import Path

import torch
import torch.nn.functional as F


CLASSES = ('wall', 'floor', 'cabinet', 'bed', 'chair', 'sofa', 'table',
           'door', 'window', 'bookshelf', 'picture', 'counter', 'desk',
           'curtain', 'refrigerator', 'shower curtain', 'toilet', 'sink',
           'bathtub', 'otherfurniture')
SPEC = {
    'version': 'scannet20-unified-v1',
    'resolution': [256, 256],
    'observed_views': [0, 1], 'target_views': [2],
    'source_frames': 'center-gap, center+gap', 'target_frame': 'center',
    'frame_gap': 20, 'frame_stride': 10, 'dataset_epoch': 0, 'dataset_seed': 0,
    'class_names': list(CLASSES), 'ignore_gt_label': 0,
    'predicted_void': 'counts as an error on valid GT',
    'semantic_aggregation': 'global confusion matrix; mean over nonempty unions',
    'depth_thresholds': [1.03, 1.25], 'depth_units': 'meters',
    'depth_alignment': ['none', 'per_view_paired_valid_median_ratio'],
    'depth_gt_mask': 'dataset valid AND finite GT AND GT>0; no depth cap',
    'invalid_depth': 'nonfinite or <=0; score as zero, fail both deltas',
    'depth_aggregation': 'pooled valid-GT pixels',
    'rgb_range': [0, 1], 'psnr_mse_floor': 1e-9,
    'ssim': '11x11 gaussian sigma=1.5, valid convolution, C1=.01^2 C2=.03^2',
    'lpips_backbones': ['vgg', 'alex'], 'lpips_input_range': [-1, 1],
    'rgb_aggregation': 'mean over target views',
    'inference_steps': 20, 'generation_seed': 123,
    'warp_depth_source': 'predicted_observed',
    'target_rgb_depth_labels': 'scoring only, never conditions or token layouts',
    'uni3r_registration': 'first observed predicted camera + observed camera baseline scale; degenerate baseline uses native scale=1; no target fitting',
}
SPEC_HASH = hashlib.sha256(json.dumps(SPEC, sort_keys=True).encode()).hexdigest()


def world_to_camera(points, c2w):
    """points [..., H, W, 3], c2w [..., 4, 4]."""
    rotation = c2w[..., :3, :3].transpose(-1, -2)
    centered = points - c2w[..., None, None, :3, 3]
    return torch.einsum('...ij,...hwj->...hwi', rotation, centered)


def depth_sums(pred, gt, mask, aligned=False):
    mask = mask.bool() & torch.isfinite(gt) & (gt > 0)
    good = mask & torch.isfinite(pred) & (pred > 0)
    scale = 1.0
    if aligned and good.any():
        scale = float(torch.median(gt[good]) / torch.median(pred[good]))
    values = torch.zeros_like(pred, dtype=torch.float64)
    values[good] = pred[good].double() * scale
    p, g = values[mask], gt[mask].double()
    ratio = torch.maximum(p / g, g / p.clamp_min(1e-12))
    delta_valid = good[mask]
    sums = torch.stack([
        ((p - g).abs() / g).sum(), ((p - g) ** 2).sum(),
        ((ratio < 1.03) & delta_valid).sum(),
        ((ratio < 1.25) & delta_valid).sum(),
        (mask & ~good).sum(), mask.sum(),
    ]).double()
    return sums, scale


def depth_result(sums):
    ar, square, d103, d125, invalid, n = sums.tolist()
    return {
        'AbsRel': ar / n if n else None,
        'RMSE_m': math.sqrt(square / n) if n else None,
        'delta_1.03': d103 / n if n else None,
        'delta_1.25': d125 / n if n else None,
        'invalid_depth_fraction': invalid / n if n else None,
        'valid_gt_pixels': int(n),
    }


def confusion_matrix(pred, gt):
    if pred.shape != gt.shape:
        raise ValueError('Semantic prediction and GT shapes differ')
    if ((pred < 0) | (pred > 20) | (gt < 0) | (gt > 20)).any():
        raise ValueError('Labels must use 0=void and 1..20=ScanNet20')
    valid = gt > 0
    indices = gt[valid].long() * 21 + pred[valid].long()
    return torch.bincount(indices, minlength=441).reshape(21, 21).double()


def semantic_result(confusion):
    matrix = confusion.double().cpu()
    intersection = matrix.diag()[1:]
    union = matrix[1:].sum(1) + matrix[:, 1:].sum(0) - intersection
    present = union > 0
    count = float(matrix[1:].sum())
    return {
        'mIoU': float((intersection[present] / union[present]).mean()) if present.any() else None,
        'pixel_accuracy': float(intersection.sum()) / count if count else None,
        'class_iou': {name: float(i / u) if u else None
                      for name, i, u in zip(CLASSES, intersection, union)},
        'classes_in_mean': [name for name, ok in zip(CLASSES, present) if ok],
        'valid_gt_pixels': int(count),
        'predicted_void_fraction': float(matrix[1:, 0].sum()) / count if count else None,
    }


def rgb_scores(pred, gt, lpips_models):
    """Inputs NCHW in [-1,1]; returns per-view PSNR/SSIM/VGG/Alex."""
    if pred.shape != gt.shape or not torch.isfinite(pred).all():
        raise ValueError('Invalid RGB prediction')
    pred = pred.float().clamp(-1, 1)
    gt = gt.float().clamp(-1, 1)
    p, g = (pred + 1) / 2, (gt + 1) / 2
    mse = (p - g).square().mean((1, 2, 3))
    psnr = -10 * torch.log10(mse.clamp_min(1e-9))
    axis = torch.arange(11, device=pred.device).float() - 5
    kernel = torch.exp(-axis.square() / (2 * 1.5 ** 2))
    kernel /= kernel.sum()
    window = (kernel[:, None] * kernel[None])[None, None].expand(3, 1, 11, 11)
    conv = lambda x: F.conv2d(x, window, groups=3)
    mp, mg = conv(p), conv(g)
    vp, vg = conv(p * p) - mp.square(), conv(g * g) - mg.square()
    cov = conv(p * g) - mp * mg
    ss = ((2 * mp * mg + .01 ** 2) * (2 * cov + .03 ** 2) /
          ((mp.square() + mg.square() + .01 ** 2) * (vp + vg + .03 ** 2)))
    ssim = ss.mean((1, 2, 3))
    vgg = lpips_models['vgg'](pred, gt).flatten()
    alex = lpips_models['alex'](pred, gt).flatten()
    return torch.stack([psnr, ssim, vgg, alex], dim=1).double()


def atomic_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.tmp.{os.getpid()}')
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False,
                                    allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def self_test():
    torch.set_num_threads(1)
    gt = torch.ones(2, 2)
    invalid = torch.tensor([[1., 0.], [float('nan'), -1.]])
    sums, _ = depth_sums(invalid, gt, gt.bool(), aligned=True)
    result = depth_result(sums)
    assert result['delta_1.25'] == .25 and result['delta_1.03'] == .25
    assert result['invalid_depth_fraction'] == .75 and result['AbsRel'] == .75
    result = depth_result(depth_sums(gt * 2, gt, gt.bool(), True)[0])
    assert result['AbsRel'] == 0 and result['delta_1.03'] == 1
    result = depth_result(depth_sums(gt * 1.1, gt, gt.bool())[0])
    assert result['delta_1.03'] == 0 and result['delta_1.25'] == 1
    matrix = confusion_matrix(torch.tensor([0, 1, 2, 20]), torch.tensor([1, 1, 2, 0]))
    result = semantic_result(matrix)
    assert abs(result['pixel_accuracy'] - 2 / 3) < 1e-12
    assert result['class_iou']['wall'] == .5 and result['class_iou']['floor'] == 1
    assert result['class_iou']['bathtub'] is None
    camera = torch.eye(4)
    camera[:3, :3] = torch.tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    camera[:3, 3] = torch.tensor([2., 3., 4.])
    local = torch.tensor([[[1., 2., 3.]]])
    world = torch.einsum('ij,hwj->hwi', camera[:3, :3], local) + camera[:3, 3]
    assert torch.allclose(world_to_camera(world, camera), local)
    class DummyDistance:
        def __call__(self, x, y):
            return (x - y).square().mean((1, 2, 3))[:, None, None, None]
    zero = torch.zeros(1, 3, 16, 16)
    distances = dict(vgg=DummyDistance(), alex=DummyDistance())
    rgb = rgb_scores(zero, zero, distances)
    assert torch.allclose(rgb[0], torch.tensor([90., 1., 0., 0.], dtype=torch.float64))
    rgb = rgb_scores(-torch.ones_like(zero), torch.ones_like(zero), distances)
    assert abs(float(rgb[0, 0])) < 1e-12
    print('PASS: thresholds, invalid depth, scale, void, camera transform, RGB ranges, SSIM')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--self-test', action='store_true', required=True)
    parser.parse_args()
    self_test()
