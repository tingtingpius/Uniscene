"""Evaluate deterministic reconstruction through the complete A|G|S decoder."""

import argparse
import json
import math
import os
import sys
from contextlib import nullcontext

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.evaluate_unified_scene import (camera_depth, depth_totals,
                                            rotation_6d_to_matrix, umeyama)
from scripts.train_unified_scene import collate, resize_targets, world_points
from uni3r.asg_latent import (ASGConfig, GeometryAdapter, JointASGDecoder,
                              SemanticAdapter, pack_asg, vae_encode_views)
from uni3r.configs import WanConfig
from uni3r.datasets.scannet25k import SCANNET20_NAMES
from uni3r.datasets.scannet_sens import ScannetSens
from uni3r.lseg import LSegFeatureExtractor
from uni3r.scene_encoder import load_scene_encoder
from uni3r.wan_diffusion import load_wan_vae


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--split', choices=('val', 'test'), default='test')
    p.add_argument('--max-samples', type=int, default=0)
    p.add_argument('--batch-size', type=int, default=1)
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--output', default='')
    args = p.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dtype = torch.bfloat16 if device.type == 'cuda' else torch.float32
    checkpoint = torch.load(args.checkpoint, map_location='cpu')
    if checkpoint.get('architecture') != 'A|G|S-joint-decoder-wan1.3B':
        raise ValueError('checkpoint is not a joint-decoder A|G|S 1.3B model')
    train = checkpoint['config']

    data = ScannetSens(train['data_root'], train['split_file'], split=args.split,
                       cache_dir=train['index_dir'], label_table=train['label_table'],
                       frame_stride=train['frame_stride'], frame_gap=train['frame_gap'],
                       seed=train['seed'])
    if args.max_samples and len(data) > args.max_samples:
        data = Subset(data, range(args.max_samples))
    loader = DataLoader(data, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.workers, collate_fn=collate,
                        pin_memory=device.type == 'cuda')

    encoder = load_scene_encoder(train['encoder_ckpt'], device, dtype).eval()
    lseg = LSegFeatureExtractor.from_pretrained(
        train['lseg_ckpt'], half_res=True).requires_grad_(False).eval()
    lseg.to(device=device, dtype=dtype)
    cfg = ASGConfig()
    geometry = GeometryAdapter(cfg).to(device).eval()
    semantics = SemanticAdapter(cfg).to(device).eval()
    decoder = JointASGDecoder(cfg).to(device).eval()
    geometry.load_state_dict(checkpoint['geometry'])
    semantics.load_state_dict(checkpoint['semantics'])
    decoder.load_state_dict(checkpoint['decoder'])
    wan_cfg = WanConfig(model_size='1.3B', ckpt_dir_1_3b=train['wan_ckpt'],
                        vae_ckpt=train['vae_ckpt'], skip_t5=True)
    vae = load_wan_vae(wan_cfg)
    vae.model.to(device); vae.device = device
    vae.mean = vae.mean.to(device); vae.std = vae.std.to(device)
    vae.scale = [vae.mean, 1 / vae.std]

    totals = dict(depth_abs=0., delta1=0., depth_n=0., depth_invalid=0.,
                  point_sq=0., point_n=0., aligned_sq=0., aligned_n=0.,
                  chamfer=0., clouds=0., pose_rot=0., pose_trans=0.,
                  poses=0., samples=0.)
    confusion = torch.zeros(21, 21, dtype=torch.int64, device=device)
    for step, batch in enumerate(loader):
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        mixed = (torch.autocast('cuda', dtype=dtype)
                 if device.type == 'cuda' else nullcontext())
        with mixed:
            scene = encoder(batch['imgs'], batch['intrinsics']).float()
            b, v = batch['imgs'].shape[:2]
            clip = lseg.extract_features(
                batch['imgs'].reshape(b * v, *batch['imgs'].shape[2:]))
            clip = clip.reshape(b, v, *clip.shape[1:]).float()
            a = vae_encode_views(vae, batch['imgs'])
            output = decoder(pack_asg(a, geometry(scene), semantics(clip)))
        totals['samples'] += b
        size = output['xyz'].shape[-2:]
        _, target_depth, labels, valid = resize_targets(batch, size)
        target_points = world_points(target_depth, batch['intrinsics'],
                                     batch['extrinsics'], batch['imgs'].shape[-2:]).float()
        pred_points = output['xyz'].float()
        pred_depth = camera_depth(pred_points, batch['extrinsics'].float())
        for key, value in depth_totals(pred_depth, target_depth, valid).items():
            totals[key] += value

        for bi in range(b):
            for view in range(v):
                mask = valid[bi, view].flatten()
                pred = pred_points[bi, view].permute(1, 2, 0).reshape(-1, 3)[mask]
                target = target_points[bi, view].permute(1, 2, 0).reshape(-1, 3)[mask]
                if pred.shape[0] < 3:
                    continue
                totals['point_sq'] += (pred - target).square().sum().item()
                totals['point_n'] += pred.numel()
                aligned = umeyama(pred, target)
                totals['aligned_sq'] += (aligned - target).square().sum().item()
                totals['aligned_n'] += aligned.numel()
                distance = torch.cdist(aligned, target).square()
                totals['chamfer'] += float((distance.min(1).values.mean()
                                            + distance.min(0).values.mean()) / 2)
                totals['clouds'] += 1

        camera = output['camera'].float()
        pred_rotation = rotation_6d_to_matrix(camera[..., :6])
        true_rotation = batch['extrinsics'][..., :3, :3].float()
        trace = torch.einsum('...ij,...ij->...', pred_rotation, true_rotation)
        angle = torch.acos(((trace - 1) / 2).clamp(-1, 1)) * (180 / math.pi)
        totals['pose_rot'] += angle.sum().item()
        totals['pose_trans'] += (camera[..., 6:9]
                                 - batch['extrinsics'][..., :3, 3]).norm(dim=-1).sum().item()
        totals['poses'] += angle.numel()

        pred_labels = output['semantic_logits'].argmax(2)
        mask = labels != 0
        confusion += torch.bincount(labels[mask] * 21 + pred_labels[mask],
                                    minlength=441).reshape(21, 21)
        if step % 100 == 0:
            print(f'evaluated {step + 1}/{len(loader)} batches', flush=True)

    intersection = confusion.diag().float()[1:]
    union = (confusion.sum(0) + confusion.sum(1)).float()[1:] - intersection
    iou = intersection / union.clamp_min(1)
    present = union > 0
    result = dict(
        checkpoint=os.path.abspath(args.checkpoint),
        global_step=checkpoint.get('global_step'), dataset='sens', split=args.split,
        samples=int(totals['samples']), coordinate_system='first_camera_metric',
        geometry=dict(
            invalid_depth_fraction=totals['depth_invalid'] / max(totals['depth_n'], 1),
            AbsRel=totals['depth_abs'] / max(totals['depth_n'], 1),
            delta1_1_25=totals['delta1'] / max(totals['depth_n'], 1),
            point_mse=totals['point_sq'] / max(totals['point_n'], 1),
            umeyama_aligned_point_mse=totals['aligned_sq'] / max(totals['aligned_n'], 1),
            umeyama_aligned_chamfer_l2=totals['chamfer'] / max(totals['clouds'], 1),
            pose_rotation_deg=totals['pose_rot'] / max(totals['poses'], 1),
            pose_translation_l2=totals['pose_trans'] / max(totals['poses'], 1)),
        semantics=dict(
            mIoU=iou[present].mean().item() if present.any() else 0.,
            pixel_accuracy=(intersection.sum()
                            / confusion[1:].sum().clamp_min(1)).item(),
            class_iou={SCANNET20_NAMES[i]: iou[i].item()
                       for i in range(min(20, iou.numel()))}))
    output = args.output or os.path.join(
        os.path.dirname(args.checkpoint), f'evaluation-{args.split}.json')
    with open(output + '.tmp', 'w') as f:
        json.dump(result, f, indent=2)
    os.replace(output + '.tmp', output)
    print(json.dumps(result, indent=2))
    print('saved', output)


if __name__ == '__main__':
    main()
