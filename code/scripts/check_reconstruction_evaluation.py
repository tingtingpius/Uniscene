"""CPU-only scoring smoke on saved generated XYZ; no new model inference."""
import argparse
import hashlib
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.reconstruction_metrics import SPEC, SPEC_HASH, ROLES, reconstruction_sums, reconstruction_result
from scripts.unified_eval_metrics import atomic_json, world_to_camera
from scripts.evaluate_unified_models import load_progress, save_progress
from uni3r.geometry_registration import observed_anchors, metric_registration, transform_points


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cache-dir', default=str(ROOT / 'markdown/geometry-scale-cache-s30000'))
    parser.add_argument('--count', type=int, default=4)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    if args.count < 1:
        parser.error('--count must be positive')
    torch.set_num_threads(1)
    paths = sorted(Path(args.cache_dir).glob('*.npz'))[:args.count]
    if len(paths) != args.count:
        raise ValueError('Not enough cached real outputs')
    totals = {role: np.zeros(10) for role in ROLES}
    records = []
    for path in paths:
        with np.load(path) as cache:
            tensors = {name: torch.from_numpy(cache[name].copy()) for name in cache.files}
        points = tensors['points'].float()
        observed = tensors['images'][:, :2].float()
        intr = tensors['intrinsics'].float(); poses = tensors['poses'].float()
        anchors = observed_anchors(observed, intr[:, :2], poses[:, :2])
        registration = metric_registration(points, anchors, observed, intr[:, :2], poses[:, :2])
        depth = world_to_camera(transform_points(points, registration), poses)[..., 2]
        values = reconstruction_sums(depth[0], tensors['gt_depth'][0], tensors['valid'][0], intr[0], poses[0])
        for role, value in values.items():
            totals[role] += value
        records.append(dict(cache=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            scale=registration['scale'].tolist(), registration_valid=registration['valid'].tolist(),
            registration_method=registration['method'],
            reconstruction={role: reconstruction_result(value) for role, value in values.items()}))
    # Exercise the production progress format with all three extra metric tensors.
    import tempfile
    identity = {'reconstruction_protocol_sha256': SPEC_HASH}
    with tempfile.TemporaryDirectory() as folder:
        for rank in range(4):
            save_progress(folder, identity, 1, rank, [torch.from_numpy(totals[role]) for role in ROLES])
        iteration, restored = load_progress(folder, identity, 4, 0)
        assert iteration == 1 and len(restored) == len(ROLES)
        for role, value in zip(ROLES, restored):
            assert np.array_equal(totals[role], value)
    payload = dict(status='passed', test='real-generated-XYZ CPU scoring and resumable totals',
        fresh_model_inference=False, full_test_set=False, source='historical s30000 native XYZ cache',
        samples=len(paths), protocol=SPEC, protocol_sha256=SPEC_HASH,
        reconstruction={role: reconstruction_result(value) for role, value in totals.items()}, samples_detail=records)
    atomic_json(args.output, payload)
    print('PASS real-cache reconstruction evaluation:', args.output, flush=True)


if __name__ == '__main__':
    main()
