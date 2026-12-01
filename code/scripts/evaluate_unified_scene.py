"""Evaluate a phase-1 unified-scene checkpoint on ScanNet Frames 25K."""

import argparse
from contextlib import nullcontext
import json
import math
import os
import sys

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.train_unified_scene import collate, resize_targets, world_points
from uni3r.datasets.scannet25k import SCANNET20_NAMES, ScannetFrames25k
from uni3r.datasets.scannet_sens import ScannetSens
from uni3r.scene_encoder import load_scene_encoder
from uni3r.unified_scene_latent import UnifiedSceneAutoencoder, UnifiedSceneConfig


def rotation_6d_to_matrix(d6):
    a1, a2 = d6[..., :3], d6[..., 3:6]
    b1 = F.normalize(a1, dim=-1)
    b2 = F.normalize(a2 - (b1 * a2).sum(-1, keepdim=True) * b1, dim=-1)
    return torch.stack((b1, b2, torch.cross(b1, b2, dim=-1)), dim=-1)


def camera_depth(points, c2w):
    """World points [B,S,3,H,W] -> camera z [B,S,H,W]."""
    p = points.permute(0, 1, 3, 4, 2)
    return torch.einsum('bsij,bshwi->bshwj', c2w[..., :3, :3],
                        p - c2w[..., None, None, :3, 3])[..., 2]


def depth_totals(pred, target, valid):
    mask = valid & torch.isfinite(target) & (target > 0)
    pd, td = pred[mask], target[mask]
    good = torch.isfinite(pd) & (pd > 0)
    # Invalid predictions get zero depth: AbsRel penalty 1 and delta1 failure.
    safe = torch.where(good, pd, 0.)
    delta = good & (safe > td / 1.25) & (safe < td * 1.25)
    return dict(depth_abs=((safe - td).abs() / td).sum().item(),
                delta1=delta.sum().item(), depth_n=td.numel(),
                depth_invalid=(~good).sum().item())


def umeyama(pred, target):
    """Least-squares similarity mapping pred[N,3] onto target[N,3]."""
    px, tx = pred.mean(0), target.mean(0)
    p, t = pred - px, target - tx
    u, singular, vh = torch.linalg.svd(p.T @ t / pred.shape[0])
    sign = torch.ones(3, device=pred.device, dtype=pred.dtype)
    sign[-1] = torch.sign(torch.det(vh.T @ u.T))
    rotation = vh.T @ torch.diag(sign) @ u.T
    scale = (singular * sign).sum() / p.square().sum(1).mean().clamp_min(1e-12)
    translation = tx - scale * (rotation @ px)
    return scale * (pred @ rotation.T) + translation


def self_test():
    points = torch.randn(32, 3)
    angle = torch.tensor(0.3)
    rotation = torch.tensor([[torch.cos(angle), -torch.sin(angle), 0],
                             [torch.sin(angle), torch.cos(angle), 0],
                             [0, 0, 1.]])
    target = 1.7 * (points @ rotation.T) + torch.tensor([2., -1., .5])
    assert F.mse_loss(umeyama(points, target), target) < 1e-9
    identity6 = torch.tensor([[1., 0, 0, 0, 1, 0]])
    assert torch.allclose(rotation_6d_to_matrix(identity6), torch.eye(3)[None])
    pose = torch.eye(4).reshape(1, 1, 4, 4)
    pose[0, 0, :3, :3] = torch.tensor([[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]])
    pose[0, 0, :3, 3] = torch.tensor([.2, -.3, .4])
    depth = torch.full((1, 1, 2, 2), 2.)
    k = torch.eye(3).reshape(1, 1, 3, 3)
    points = world_points(depth, k, pose, (2, 2))
    assert torch.allclose(camera_depth(points, pose), depth, atol=1e-6)
    # Pixel (0,0) lies on the optical axis with identity intrinsics.
    expected = pose[0, 0, :3, :3] @ torch.tensor([0., 0., 2.]) + pose[0, 0, :3, 3]
    assert torch.allclose(points[0, 0, :, 0, 0], expected)
    stats = depth_totals(torch.tensor([2., -1., float('nan'), 0.]),
                         torch.full((4,), 2.), torch.ones(4, dtype=torch.bool))
    assert stats == dict(depth_abs=3., delta1=1, depth_n=4, depth_invalid=3)
    print('self-test passed')


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', default='')
    parser.add_argument('--data-root', default='')
    parser.add_argument('--dataset', choices=['sens', 'frames25k'], default=None)
    parser.add_argument('--split-file', default='')
    parser.add_argument('--split', choices=['train', 'test'], default='test')
    parser.add_argument('--encoder-ckpt', default='')
    parser.add_argument('--test-scenes-root', default='/data/scannet_scenes',
                        help='directory whose scene names define the held-out set')
    parser.add_argument('--scene-list', help='optional scene list; overrides --test-scenes-root')
    parser.add_argument('--max-samples', type=int, default=200)
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--trios-per-scene', type=int, default=4)
    parser.add_argument('--max-steps', type=int, default=0,
                        help='maximum batches per rank; 0 evaluates all batches')
    parser.add_argument('--output', default='')
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if not args.checkpoint:
        parser.error('--checkpoint is required')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    distributed = 'LOCAL_RANK' in os.environ
    rank, world_size = 0, 1
    if distributed:
        if device.type == 'cuda':
            local_rank = int(os.environ['LOCAL_RANK'])
            torch.cuda.set_device(local_rank)
            device = torch.device('cuda', local_rank)
        dist.init_process_group(backend='nccl' if device.type == 'cuda' else 'gloo')
        rank, world_size = dist.get_rank(), dist.get_world_size()
    checkpoint = torch.load(args.checkpoint, map_location='cpu')
    cfg = UnifiedSceneConfig(**checkpoint.get('config', {}))
    encoder_ckpt = args.encoder_ckpt or checkpoint.get('args', {}).get(
        'encoder_ckpt', '/nas/models/uni3r_official/arbitrary_views.pth')
    scenes = None
    if args.scene_list:
        with open(args.scene_list) as handle:
            scenes = [line.strip() for line in handle if line.strip()]
    elif args.test_scenes_root:
        scenes = sorted(name for name in os.listdir(args.test_scenes_root)
                        if name.startswith('scene'))
    training_args = checkpoint.get('args', {})
    dataset_type = args.dataset or training_args.get('dataset', 'frames25k')
    data_root = args.data_root or training_args.get('data_root',
                    '/data/scannet_frames_25k/scannet_frames_25k')
    if dataset_type == 'sens':
        if args.scene_list:
            raise ValueError('For sens data use the frozen --split-file and --split')
        split_file = args.split_file or training_args.get('split_file', 'configs/scannet_scenes_split.json')
        if not os.path.isfile(split_file):
            raise FileNotFoundError('Evaluation requires the saved scene split: ' + split_file)
        # Serialize cache creation if evaluation is the first reader of the test set.
        def build_sens():
            return ScannetSens(data_root, split_file, args.split,
                               training_args.get('index_dir', 'data/sens_index'),
                               training_args.get('label_table', 'configs/scannetv2-labels.combined.tsv'),
                               training_args.get('frame_stride', 10),
                               training_args.get('frame_gap', 20), seed=training_args.get('seed', 0))
        if rank == 0:
            full_dataset = build_sens()
        if distributed:
            dist.barrier()
        if rank != 0:
            full_dataset = build_sens()
    else:
        full_dataset = ScannetFrames25k(data_root, scene_names=scenes,
                                       trio_per_scene=args.trios_per_scene, seed=0)
    if args.max_samples and len(full_dataset) > args.max_samples:
        indices = np.random.default_rng(0).choice(
            len(full_dataset), args.max_samples, replace=False).tolist()
        dataset = Subset(full_dataset, indices)
    else:
        dataset = full_dataset
    # Strided shards avoid DistributedSampler's padding and duplicate samples.
    if distributed:
        dataset = Subset(dataset, range(rank, len(dataset), world_size))
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.workers, pin_memory=device.type == 'cuda',
                        prefetch_factor=1 if args.workers else None,
                        collate_fn=collate)
    dtype = torch.bfloat16 if device.type == 'cuda' else torch.float32
    encoder = load_scene_encoder(encoder_ckpt, device=device, dtype=dtype).eval()
    model = UnifiedSceneAutoencoder(cfg).to(device).eval()
    model.load_state_dict(checkpoint['model'])

    totals = dict(depth_abs=0., delta1=0., depth_n=0., point_sq=0., point_n=0.,
                  aligned_sq=0., aligned_n=0., chamfer=0., clouds=0.,
                  pose_rot=0., pose_trans=0., poses=0., samples=0., depth_invalid=0.)
    confusion = torch.zeros(cfg.num_classes, cfg.num_classes,
                            dtype=torch.int64, device=device)

    for step, batch in enumerate(loader):
        if args.max_steps and step >= args.max_steps:
            break
        batch = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
        totals['samples'] += batch['imgs'].shape[0]
        mixed_precision = (torch.autocast(device_type='cuda', dtype=dtype)
                           if device.type == 'cuda' else nullcontext())
        with mixed_precision:
            scene = encoder(batch['imgs'], batch['intrinsics'])
            output = model(scene, reconstruction_size=(cfg.latent_grid, cfg.latent_grid))
        size = output['xyz'].shape[-2:]
        _, target_depth_grid, labels, valid = resize_targets(batch, size)
        target_points = world_points(target_depth_grid, batch['intrinsics'],
                                     batch['extrinsics'], batch['imgs'].shape[-2:])
        pred_points = output['xyz'].float()
        target_points = target_points.float()
        pred_depth = camera_depth(pred_points, batch['extrinsics'].float())
        depth_stats = depth_totals(pred_depth, target_depth_grid, valid)
        for key, value in depth_stats.items():
            totals[key] += value

        for b in range(pred_points.shape[0]):
            for view in range(pred_points.shape[1]):
                mask = valid[b, view].flatten()
                pred = pred_points[b, view].permute(1, 2, 0).reshape(-1, 3)[mask]
                target = target_points[b, view].permute(1, 2, 0).reshape(-1, 3)[mask]
                if pred.shape[0] < 3:
                    continue
                totals['point_sq'] += (pred - target).square().sum().item()
                totals['point_n'] += pred.numel()
                aligned = umeyama(pred, target)
                totals['aligned_sq'] += (aligned - target).square().sum().item()
                totals['aligned_n'] += aligned.numel()
                distances = torch.cdist(aligned, target).square()
                totals['chamfer'] += (distances.min(1).values.mean()
                                      + distances.min(0).values.mean()).item() / 2
                totals['clouds'] += 1

        pred_camera = output['camera'].float()
        pred_rotation = rotation_6d_to_matrix(pred_camera[..., :6])
        true_rotation = batch['extrinsics'][..., :3, :3].float()
        trace = torch.einsum('...ij,...ij->...', pred_rotation, true_rotation)
        angle = torch.acos(((trace - 1) / 2).clamp(-1, 1)) * (180 / math.pi)
        totals['pose_rot'] += angle.sum().item()
        totals['pose_trans'] += (pred_camera[..., 6:9]
                                 - batch['extrinsics'][..., :3, 3]).norm(dim=-1).sum().item()
        totals['poses'] += angle.numel()

        pred_labels = output['semantic_logits'].argmax(2)
        semantic_mask = labels != 0
        encoded = labels[semantic_mask] * cfg.num_classes + pred_labels[semantic_mask]
        confusion += torch.bincount(encoded, minlength=cfg.num_classes ** 2).reshape(
            cfg.num_classes, cfg.num_classes)
        if step % 100 == 0:
            print(f'[rank {rank}] evaluated {step + 1}/{len(loader)} batches', flush=True)

    if distributed:
        values = torch.tensor(list(totals.values()), dtype=torch.float64, device=device)
        dist.all_reduce(values)
        dist.all_reduce(confusion)
        totals = dict(zip(totals, values.tolist()))
        dist.destroy_process_group()
    if rank != 0:
        return

    intersection = confusion.diag().float()[1:]
    union = (confusion.sum(0) + confusion.sum(1)).float()[1:] - intersection
    class_iou = intersection / union.clamp_min(1)
    valid_classes = union > 0
    result = {
        'checkpoint': os.path.abspath(args.checkpoint),
        'global_step': checkpoint.get('global_step'),
        'dataset': dataset_type,
        'split': args.split if dataset_type == 'sens' else 'scene_list',
        'evaluation_args': vars(args),
        'samples': int(totals['samples']),
        'coordinate_system': 'first_camera_metric',
        'geometry': {
            'invalid_depth_fraction': totals['depth_invalid'] / max(totals['depth_n'], 1),
            'AbsRel': totals['depth_abs'] / max(totals['depth_n'], 1),
            'delta1_1.25': totals['delta1'] / max(totals['depth_n'], 1),
            'point_mse': totals['point_sq'] / max(totals['point_n'], 1),
            'umeyama_aligned_point_mse': totals['aligned_sq'] / max(totals['aligned_n'], 1),
            'umeyama_aligned_chamfer_l2': totals['chamfer'] / max(totals['clouds'], 1),
            'pose_rotation_deg': totals['pose_rot'] / max(totals['poses'], 1),
            'pose_translation_l2': totals['pose_trans'] / max(totals['poses'], 1),
        },
        'semantics': {
            'mIoU': class_iou[valid_classes].mean().item() if valid_classes.any() else 0.,
            'pixel_accuracy': intersection.sum().div(confusion[1:].sum().clamp_min(1)).item(),
            'class_iou': {SCANNET20_NAMES[i]: class_iou[i].item()
                          for i in range(min(20, class_iou.numel()))},
        },
    }
    text = json.dumps(result, indent=2)
    print(text)
    output_path = args.output or os.path.join(os.path.dirname(args.checkpoint),
                                              'evaluation.json')
    with open(output_path, 'w') as handle:
        handle.write(text + '\n')
    print(f'saved {output_path}')


if __name__ == '__main__':
    main()
