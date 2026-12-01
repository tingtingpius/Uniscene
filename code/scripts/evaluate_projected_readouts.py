"""Observed-only VGGT/LSeg readouts extended with calibrated target reprojection."""
import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
import zipfile
import zlib

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def metric_gauge(predicted_depth, native_depth, predicted_c2w, supplied_c2w):
    """Calibrate a relative readout using predicted cameras, never GT depth."""
    good = torch.isfinite(predicted_depth) & (predicted_depth > 0)
    good &= torch.isfinite(native_depth) & (native_depth > 0)
    if not good.any():
        raise ValueError('No valid observed predicted depth for calibration')
    native_median = native_depth[good].median()
    gauge = native_median / predicted_depth[good].median()
    estimated = torch.linalg.vector_norm(predicted_c2w[1, :3, 3] - predicted_c2w[0, :3, 3])
    supplied = torch.linalg.vector_norm(supplied_c2w[1, :3, 3] - supplied_c2w[0, :3, 3])
    if not torch.isfinite(estimated + supplied):
        raise ValueError('Nonfinite observation camera baseline')
    if supplied <= 1e-6:
        camera_scale = supplied.new_tensor(1.)
        mode = 'pure_rotation_native_scale; metric scale is unobservable'
    elif estimated <= 1e-6:
        raise ValueError('Predicted baseline is degenerate for translated observations')
    else:
        camera_scale = supplied / estimated
        mode = 'predicted_to_supplied_observation_baseline'
    multiplier = gauge * camera_scale
    if not torch.isfinite(multiplier) or multiplier <= 0:
        raise ValueError('Invalid predicted-only scale calibration')
    out = torch.where(good, predicted_depth * multiplier, 0.)
    return out, dict(mode=mode, native_median=float(native_median),
                     readout_gauge_correction=float(gauge),
                     camera_baseline_multiplier=float(camera_scale),
                     total_depth_multiplier=float(multiplier),
                     supplied_baseline_m=float(supplied), predicted_baseline=float(estimated),
                     GT_depth_used=False)


def project_observations(depth, labels, intrinsics, c2w):
    """Nearest integer-pixel splat with a joint two-view z-buffer and categorical labels."""
    if depth.ndim != 3 or depth.shape[0] != 2 or labels.shape != depth.shape:
        raise ValueError('Exactly two observed depth/label maps are required')
    if intrinsics.shape != (3, 3, 3) or c2w.shape != (3, 4, 4):
        raise ValueError('Calibration must include two observations and one query')
    device = depth.device
    h, w = depth.shape[-2:]
    yy, xx = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device), indexing='ij')
    pix = torch.stack((xx, yy, torch.ones_like(xx))).float().reshape(1, 3, -1)
    local = (torch.linalg.inv(intrinsics[:2].float()) @ pix) * depth.reshape(2, 1, -1)
    homogeneous = torch.cat((local, torch.ones(2, 1, h*w, device=device)), 1)
    target = (torch.linalg.inv(c2w[2].float())[None] @ c2w[:2].float() @ homogeneous)[:, :3]
    projected = intrinsics[2].float()[None] @ target
    z = target[:, 2]
    uv = projected[:, :2] / z[:, None].clamp_min(1e-12)
    u, v = torch.round(uv[:, 0]).long(), torch.round(uv[:, 1]).long()
    good = torch.isfinite(depth.reshape(2, -1)) & (depth.reshape(2, -1) > 0)
    good &= torch.isfinite(target).all(1) & torch.isfinite(uv).all(1) & (z > 1e-4)
    good &= (u >= 0) & (u < w) & (v >= 0) & (v < h)
    pixel = (v*w+u).flatten()[good.flatten()]
    zs = z.flatten()[good.flatten()]
    ids = torch.arange(2*h*w, device=device)[good.flatten()]
    zbuffer = torch.full((h*w,), float('inf'), device=device)
    zbuffer.scatter_reduce_(0, pixel, zs, reduce='amin', include_self=True)
    # Exact nearest depth wins; ties keep the earlier observed pixel deterministically.
    front = zs == zbuffer[pixel]
    selected = torch.full((h*w,), 2*h*w, dtype=torch.long, device=device)
    selected.scatter_reduce_(0, pixel[front], ids[front], reduce='amin', include_self=True)
    hit = selected < 2*h*w
    out_depth = torch.where(hit, zbuffer, 0.).reshape(h, w)
    out_labels = torch.zeros(h*w, dtype=torch.long, device=device)
    out_labels[hit] = labels.flatten()[selected[hit]].long()
    return out_depth, out_labels.reshape(h, w), hit.reshape(h, w)


def self_test():
    h, w = 5, 7
    k = torch.tensor([[4., 0., 2.1], [0., 4., 1.3], [0., 0., 1.]]).expand(3, -1, -1).clone()
    poses = torch.eye(4).expand(3, -1, -1).clone()
    d = torch.ones(2, h, w)*2
    labels = torch.ones_like(d, dtype=torch.long)
    labels[1] = 2
    out, sem, hit = project_observations(d, labels, k, poses)
    assert torch.equal(out, d[0]) and torch.equal(sem, labels[0]) and hit.all()
    d[1] = 1
    out, sem, hit = project_observations(d, labels, k, poses)
    assert torch.equal(out, d[1]) and (sem == 2).all()
    d[:] = 2
    poses[2, 0, 3] = .5
    out, sem, hit = project_observations(d, labels, k, poses)
    assert hit[:, :-1].all() and not hit[:, -1].any() and (sem[:, -1] == 0).all()
    assert (out[:, :-1] == 2).all() and (out[:, -1] == 0).all()
    transform = torch.eye(4)
    transform[:3, :3] = torch.tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    transform[:3, 3] = torch.tensor([3., 1., -2.])
    out2, sem2, hit2 = project_observations(d, labels, k, transform[None] @ poses)
    assert torch.equal(out, out2) and torch.equal(sem, sem2) and torch.equal(hit, hit2)
    d[:] = float('nan')
    out, sem, hit = project_observations(d, labels, k, poses)
    assert not hit.any() and not out.any() and not sem.any()
    native = torch.ones(2, h, w)*2
    predicted_pose = torch.eye(4).expand(2, -1, -1).clone()
    predicted_pose[1, 0, 3] = .2
    supplied_pose = predicted_pose.clone()
    supplied_pose[1, 0, 3] = .6
    a, meta = metric_gauge(native/4, native, predicted_pose, supplied_pose)
    b, _ = metric_gauge(native*10, native, predicted_pose, supplied_pose)
    assert torch.allclose(a, b) and torch.allclose(a, torch.ones_like(a)*6) and meta['GT_depth_used'] is False
    try:
        metric_gauge(native, native, torch.eye(4).expand(2, -1, -1), supplied_pose)
        raise AssertionError('Missing baseline must not silently use GT depth')
    except ValueError:
        pass
    from scripts.unified_eval_metrics import depth_sums, depth_result, confusion_matrix, semantic_result
    gt = torch.ones(h, w)
    score = depth_result(depth_sums(torch.zeros_like(gt), gt, gt.bool(), True)[0])
    assert score['AbsRel'] == 1 and score['invalid_depth_fraction'] == 1 and score['delta_1.25'] == 0
    score = semantic_result(confusion_matrix(torch.zeros_like(gt).long(), gt.long()))
    assert score['mIoU'] == 0 and score['pixel_accuracy'] == 0
    print('PASS projection identity, occlusion, translation, gauge invariance, invalids, scale, degeneracy, hole penalties', flush=True)


def camera_readout(encoder, checkpoint, device):
    from safetensors import safe_open
    from vggt.heads.camera_head import CameraHead
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri
    camera = CameraHead(dim_in=2048).to(device).eval().requires_grad_(False)
    with safe_open(str(checkpoint), framework='pt', device='cpu') as weights:
        state = {key[len('camera_head.'):]: weights.get_tensor(key) for key in weights.keys() if key.startswith('camera_head.')}
        camera.load_state_dict(state, strict=True)
    captured = {}

    def hook(module, inputs, output):
        with torch.autocast('cuda', enabled=False):
            pose = camera([output[0][-1].float()])[-1]
            w2c, _ = pose_encoding_to_extri_intri(pose, (encoder.image_size, encoder.image_size), build_intrinsics=False)
        homogeneous = torch.eye(4, device=device).expand(2, -1, -1).clone()
        homogeneous[:, :3] = w2c[0]
        captured['c2w'] = torch.linalg.inv(homogeneous)
    handle = encoder.model.aggregator.register_forward_hook(hook)
    return camera, captured, handle


class TruthReader:
    """Decode scoring truth after prediction; never decode target RGB."""
    def __init__(self, base):
        self.base = base
        self.scene = None
        self.labels = None

    def calibration(self, index):
        sid, frames = self.base.frame_ids(index, epoch=0)
        scan = self.base.scans[sid]
        k = scan['K_color'][:3, :3].copy()
        cw, ch = scan['dimensions'][:2]
        k[0] *= 256/cw
        k[1] *= 256/ch
        poses = scan['poses'][list(frames)] @ scan['E_color']
        poses = np.linalg.inv(poses[0]) @ poses
        return scan, frames, torch.from_numpy(np.stack([k]*3).astype(np.float32)), torch.from_numpy(poses.astype(np.float32))

    def scoring_truth(self, scan, frames, obs_depth, intrinsics):
        import cv2
        from uni3r.datasets.scannet_sens import register_depth
        scene = scan['scene']
        folder = self.base.root / scene
        if self.scene != scene:
            if self.labels is not None:
                self.labels.close()
            self.labels = zipfile.ZipFile(folder/(scene+'_2d-label-filt.zip'))
            self.scene = scene
        labs = []
        for frame in frames:
            image = cv2.imdecode(np.frombuffer(self.labels.read(scan['labels'][frame]), np.uint8), cv2.IMREAD_UNCHANGED)
            if image is None or image.ndim != 2:
                raise ValueError(f'Invalid scoring label {scene}/{frame}')
            image = cv2.resize(image, (256, 256), interpolation=cv2.INTER_NEAREST)
            labs.append(self.base.lut[image].astype(np.int64))
        frame = frames[2]
        offset, nc, nd = map(int, scan['offsets'][frame])
        dw, dh = scan['dimensions'][2:]
        with (folder/(scene+'.sens')).open('rb') as stream:
            stream.seek(offset+nc)
            raw = np.frombuffer(zlib.decompress(stream.read(nd)), '<u2').reshape(dh, dw)
        target = register_depth(raw.astype(np.float32)/scan['depth_shift'], scan['K_depth'][:3, :3],
                                intrinsics[2].numpy(), np.linalg.inv(scan['E_color']) @ scan['E_depth'], 256)
        return torch.cat((obs_depth, torch.from_numpy(target)[None])), torch.from_numpy(np.stack(labs))


def summarize(totals, identity, expected, elapsed):
    from scripts.unified_eval_metrics import depth_result, semantic_result
    n = len(totals)
    ds = sum((torch.tensor(r['depth'], dtype=torch.float64) for r in totals), torch.zeros(2, 2, 6, dtype=torch.float64))
    cm = sum((torch.tensor(r['confusion'], dtype=torch.float64) for r in totals), torch.zeros(2, 21, 21, dtype=torch.float64))
    pc = sum((torch.tensor(r['pointcloud'], dtype=torch.float64) for r in totals), torch.zeros(2, 5, dtype=torch.float64))
    result = dict(backend=identity['geometry_source']+'_G_LSeg_decoder_S_target_reprojection', identity=identity,
                  samples=n, expected_samples=expected, status='complete' if n == expected else 'partial',
                  target_RGB_read=False, target_GT_in_conditions=False,
                  target_output=dict(semantics='two-observation nearest-pixel z-buffer reprojection',
                                     geometry='reprojection' if identity['geometry_source']=='VGGT' else 'unchanged native Wan target depth'),
                  scale_recovery='VGGT predicted camera baseline to supplied observed baseline; no GT depth',
                  target_rgb=None, unchanged_appearance_checkpoint=identity['wan_reference'],
                  holes='semantic void and depth zero; included in full valid-GT scoring',
                  wall_seconds=elapsed, failed_projection_samples=sum(r['projection_error'] is not None for r in totals))
    for group, role in enumerate(['observed', 'target']):
        result[role] = dict(geometry=dict(raw=depth_result(ds[group, 0]), median_aligned=depth_result(ds[group, 1])),
                            semantics=semantic_result(cm[group]))
    clouds = dict(alignment='one GT-observed scale after prediction; no target fitting or ICP',
                  distance='Euclidean metres; CD=(Accuracy+Completeness)/2', max_points=20000)
    for i, role in enumerate(['observed_reconstruction', 'target']):
        valid = int(pc[i, 4])
        clouds[role] = dict(valid_samples=valid, **{key: float(pc[i, j]/valid) if valid else None
                              for j, key in enumerate(['Accuracy_m', 'Completeness_m', 'CD_m', 'Fscore'])})
    result['aligned_pointcloud'] = clouds
    result['pointcloud_failures'] = [dict(index=r['index'], reason=r['pointcloud_error']) for r in totals if r['pointcloud_error']]
    result['target_projection_coverage'] = sum(r['target_hits'] for r in totals)/(n*256*256) if n else None
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--self-test', action='store_true')
    p.add_argument('--manifest', default='configs/evaluation_unified_v1.json')
    p.add_argument('--output-dir')
    p.add_argument('--max-new-samples', type=int, default=0)
    p.add_argument('--memory-budget-gib', type=float, default=16)
    p.add_argument('--geometry-source', choices=['vggt', 'wan'], default='vggt')
    p.add_argument('--wan-predictions', default='')
    p.add_argument('--wan-evaluation', default='')
    p.add_argument('--geometry-checkpoint', default='./runs/ablation_vggt_geometry_readout/geometry-best-cd.pt')
    p.add_argument('--semantic-checkpoint', default='./runs/ablation_wan16500_lseg_decoder/decoder-best-miou.pt')
    p.add_argument('--lseg-checkpoint', default='checkpoints/pretrained_models/demo_e200.ckpt')
    a = p.parse_args()
    torch.set_num_threads(2)
    if a.self_test:
        self_test()
        return
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '7', 'Use only authorized physical GPU 7'
    if not a.output_dir:
        p.error('--output-dir is required')
    from uni3r.vggt_geometry_ablation import ObservedGeometryData, FrozenVGGTGeometry, sha
    from uni3r.vggt_geometry_readout import VGGTGeometryReadout
    from uni3r.lseg_semantic_ablation import load_semantic_branch
    from scripts.unified_eval_metrics import SPEC_HASH, depth_sums, confusion_matrix, atomic_json
    device = torch.device('cuda:0')
    torch.cuda.set_device(device)
    torch.cuda.set_per_process_memory_fraction(a.memory_budget_gib*1024**3 / torch.cuda.get_device_properties(0).total_memory)
    out = Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    lock = (out/'.worker.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    manifest = json.loads(Path(a.manifest).read_text())
    assert manifest['protocol_sha256'] == SPEC_HASH
    gs = torch.load(a.geometry_checkpoint, map_location='cpu')
    ss = torch.load(a.semantic_checkpoint, map_location='cpu')
    assert gs['identity']['wan_reference'] == ss['identity']['wan_reference']
    wan_reference = None
    if a.geometry_source == 'wan':
        if not a.wan_predictions or not a.wan_evaluation:
            p.error('Wan geometry requires its matching cached predictions and evaluation JSON')
        wan_reference = json.loads(Path(a.wan_evaluation).read_text())
        reference_manifest = Path(wan_reference['manifest'])
        if not reference_manifest.is_absolute():
            reference_manifest = ROOT/reference_manifest
        assert sha(reference_manifest) == sha(a.manifest)
        assert wan_reference['samples'] == len(manifest['samples']) and wan_reference['global_step'] == 16500
        assert Path(wan_reference['checkpoint']).resolve() == Path(gs['identity']['wan_reference']).resolve()
    data = ObservedGeometryData('data/scannet/scans', str(ROOT/'configs/scannet_full_split.json'),
                                'test', 'cache/sens_index_full', str(ROOT/'configs/scannetv2-labels.combined.tsv'))
    for key, file in [('split_sha256', ROOT/'configs/scannet_full_split.json'), ('label_table_sha256', ROOT/'configs/scannetv2-labels.combined.tsv')]:
        assert sha(file) == manifest[key] == gs['identity'][key] == ss['identity'][key]
    scorer_path = 'external/pointcloud_completion/complete_pointcloud.py'
    identity = dict(protocol_sha256=SPEC_HASH, manifest_sha256=sha(a.manifest), source_sha256=sha(__file__),
                    geometry_checkpoint_sha256=sha(a.geometry_checkpoint), semantic_checkpoint_sha256=sha(a.semantic_checkpoint),
                    vggt_checkpoint_sha256=gs['identity']['vggt_sha256'], lseg_checkpoint_sha256=ss['identity']['lseg_sha256'],
                    geometry_source='VGGT' if a.geometry_source=='vggt' else 'Wan',
                    projection_scale_calibrator='frozen VGGT predicted observation cameras and native-depth median; one global scalar only',
                    wan_cache_evaluation_sha256=sha(a.wan_evaluation) if wan_reference is not None else None,
                    wan_reference=gs['identity']['wan_reference'], dataset_fingerprint=data.base.fingerprint,
                    metric_code_sha256=sha(ROOT/'scripts/unified_eval_metrics.py'), pointcloud_code_sha256=sha(scorer_path),
                    geometry_helper_sha256=sha(ROOT/'uni3r/vggt_geometry_ablation.py'),
                    readout_source_sha256=sha(ROOT/'uni3r/vggt_geometry_readout.py'),
                    semantic_helper_sha256=sha(ROOT/'uni3r/lseg_semantic_ablation.py'),
                    camera_head_sha256=sha(ROOT/'submodules/vggt/vggt/heads/camera_head.py'),
                    pose_conversion_sha256=sha(ROOT/'submodules/vggt/vggt/utils/pose_enc.py'),
                    inference_inputs='two observed RGBs, supplied observed/query calibration; no GT depths or labels',
                    target_RGB_read=False, projection='integer pixel centres; frontmost of both observed sources; exact depth ties use earlier pixel')
    if (out/'identity.json').exists():
        assert json.loads((out/'identity.json').read_text()) == identity, 'Existing projection evaluation identity differs'
    atomic_json(out/'identity.json', identity)
    identity_hash = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    encoder = FrozenVGGTGeometry(gs['identity']['vggt_metadata']['checkpoint'], device)
    assert encoder.metadata == gs['identity']['vggt_metadata']
    decoder = VGGTGeometryReadout(**gs['decoder_config']).to(device).eval().requires_grad_(False)
    decoder.load_state_dict(gs['decoder'], strict=True)
    camera, capture, handle = camera_readout(encoder, encoder.metadata['checkpoint'], device)
    semantic, semantic_decoder, _ = load_semantic_branch(a.lseg_checkpoint, a.semantic_checkpoint, device)
    reader = TruthReader(data.base)
    spec = importlib.util.spec_from_file_location('projected_readout_frozen_points', scorer_path)
    scorer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scorer)
    totals = []
    started = time.monotonic()
    new = 0
    for slot, sample in enumerate(manifest['samples']):
        assert data.sample(sample['index']) == sample
        record = out/f'sample-{slot:05d}.json'
        if record.exists():
            r = json.loads(record.read_text())
            assert r['identity_sha256'] == identity_hash and r['sample'] == sample
            totals.append(r['totals'])
            continue
        observed = data[sample['index']]
        scan, frames, intr, poses = reader.calibration(sample['index'])
        assert torch.equal(observed['intrinsics'], intr[:2]) and torch.equal(observed['extrinsics'], poses[:2])
        images = observed['images'].to(device)
        intr, poses = intr.to(device), poses.to(device)
        failure = None
        with torch.inference_mode():
            features, native = encoder(images[None])
            relative = decoder(features.flatten(0, 1), native.flatten(0, 1))
            wan_depth = None
            if wan_reference is not None:
                cached = torch.load(Path(a.wan_predictions)/f'prediction-{slot:05d}.pt', map_location='cpu')
                assert torch.equal(cached['intrinsics'][0], intr.cpu())
                assert torch.equal(cached['camera_to_world'][0], poses.cpu())
                assert torch.equal(cached['gt_rgb'][0, :2], images.cpu())
                wan_depth = cached['predicted_depth'][0].to(device)
                assert wan_depth.shape == (3, 256, 256)
                relative = wan_depth[:2]
            sem = semantic_decoder(semantic.extract_features(images), output_size=(256, 256)).argmax(1)+1
            try:
                metric, calibration = metric_gauge(relative, native[0], capture['c2w'], poses[:2])
                target_depth, target_labels, hit = project_observations(metric, sem, intr, poses)
            except ValueError as error:
                failure = str(error)
                metric, calibration = relative, dict(error=failure, GT_depth_used=False)
                target_depth = relative.new_zeros(256, 256)
                target_labels = sem.new_zeros(256, 256)
                hit = torch.zeros(256, 256, dtype=torch.bool, device=device)
            geometry_target = (wan_depth[2]*calibration['total_depth_multiplier']
                               if wan_depth is not None and failure is None else target_depth)
            prediction = torch.cat((metric, geometry_target[None]))
            predicted_labels = torch.cat((sem, target_labels[None]))
        # Scoring-only target truth is decoded strictly after target prediction exists.
        gt, gt_labels = reader.scoring_truth(scan, frames, observed['depth'], intr.cpu())
        gt, gt_labels = gt.to(device), gt_labels.to(device)
        valid = torch.isfinite(gt) & (gt > 0)
        ds = torch.zeros(2, 2, 6, dtype=torch.float64, device=device)
        cm = torch.zeros(2, 21, 21, dtype=torch.float64, device=device)
        for view in range(3):
            group = 0 if view < 2 else 1
            for aligned in range(2):
                ds[group, aligned] += depth_sums(prediction[view], gt[view], valid[view], bool(aligned))[0]
            cm[group] += confusion_matrix(predicted_labels[view], gt_labels[view])
        point_error = None
        try:
            pc, gt_scale = scorer.score_points(prediction, gt, valid, intr, poses, sample['index'])
        except scorer.PointcloudFailure as error:
            point_error = str(error)
            pc = torch.zeros(2, 5, dtype=torch.float64)
            try:
                pc[:1], gt_scale = scorer.score_points(prediction[:2], gt[:2], valid[:2], intr[:2], poses[:2], sample['index'])
            except scorer.PointcloudFailure:
                gt_scale = None
        row = dict(index=sample['index'], depth=ds.cpu().tolist(), confusion=cm.cpu().tolist(),
                   pointcloud=pc.tolist(), pointcloud_error=point_error, observed_gt_scale_scoring_only=gt_scale,
                   projection_error=failure, target_hits=int(hit.sum()), calibration=calibration)
        atomic_json(record, dict(sample=sample, identity_sha256=identity_hash, totals=row))
        totals.append(row)
        new += 1
        if slot < 3:
            np.savez_compressed(out/f'preview-{slot:05d}.npz', observed_rgb=images.cpu().numpy(),
                                predicted_depth=prediction.cpu().numpy(), predicted_labels=predicted_labels.cpu().numpy(),
                                gt_depth=gt.cpu().numpy(), gt_labels=gt_labels.cpu().numpy(),
                                intrinsics=intr.cpu().numpy(), camera_to_world=poses.cpu().numpy())
        if new == 1 or len(totals) % 20 == 0:
            print('PROJECTED_EVAL', len(totals), len(manifest['samples']), 'coverage', float(hit.float().mean()),
                  'calibration', calibration, 'seconds', round(time.monotonic()-started, 2), flush=True)
            atomic_json(out/'progress.json', dict(processed=len(totals), expected=len(manifest['samples']), pid=os.getpid(),
                        physical_gpu=7, wall_seconds=time.monotonic()-started))
        if a.max_new_samples and new >= a.max_new_samples:
            break
    result = summarize(totals, identity, len(manifest['samples']), time.monotonic()-started)
    if wan_reference is not None:
        result['target_rgb'] = wan_reference['target_rgb']
        result['unchanged_wan_reference'] = dict(evaluation=str(a.wan_evaluation),
                   checkpoint=wan_reference['checkpoint'], global_step=wan_reference['global_step'])
    atomic_json(out/'evaluation.json', result)
    print('PROJECTED_EVALUATION', result['status'], result['samples'], 'target_mIoU',
          result['target']['semantics']['mIoU'], 'target_CD', result['aligned_pointcloud']['target']['CD_m'], flush=True)


if __name__ == '__main__':
    main()
