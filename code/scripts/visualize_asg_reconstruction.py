"""Visualize random test samples reconstructed by the joint A|G|S decoder."""

import argparse
import json
import os
import sys
from contextlib import nullcontext

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.train_unified_scene import collate, resize_targets, world_points
from scripts.visualize_unified_scene import draw_report, image_metrics
from uni3r.asg_latent import (ASGConfig, GeometryAdapter, JointASGDecoder,
                              SemanticAdapter, pack_asg, vae_encode_views)
from uni3r.configs import WanConfig
from uni3r.datasets.scannet_sens import ScannetSens, atomic_json
from uni3r.lseg import LSegFeatureExtractor
from uni3r.scene_encoder import load_scene_encoder
from uni3r.wan_diffusion import load_wan_vae
from scripts.evaluate_unified_scene import camera_depth


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--count', type=int, default=10)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--output-dir', default='')
    p.add_argument('--device', default='cuda')
    args = p.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location='cpu')
    if checkpoint.get('architecture') != 'A|G|S-joint-decoder-wan1.3B':
        raise ValueError('checkpoint is not a joint-decoder A|G|S 1.3B model')
    train = checkpoint['config']
    data = ScannetSens(train['data_root'], train['split_file'], split='test',
                       cache_dir=train['index_dir'], label_table=train['label_table'],
                       frame_stride=train['frame_stride'], frame_gap=train['frame_gap'],
                       seed=train['seed'])
    if args.count < 1 or args.count > len(data):
        raise ValueError(f'count must be between 1 and {len(data)}')
    indices = np.random.default_rng(args.seed).choice(
        len(data), args.count, replace=False).tolist()
    output_dir = args.output_dir or os.path.join(
        os.path.dirname(args.checkpoint), 'visualizations-test')
    os.makedirs(output_dir, exist_ok=True)

    device = torch.device(args.device)
    dtype = torch.bfloat16 if device.type == 'cuda' else torch.float32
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

    records = []
    for number, index in enumerate(indices, 1):
        sample = data[index]
        batch = {k: v.to(device) for k, v in collate([sample]).items()}
        mixed = (torch.autocast('cuda', dtype=dtype)
                 if device.type == 'cuda' else nullcontext())
        with mixed:
            scene = encoder(batch['imgs'], batch['intrinsics']).float()
            b, v = batch['imgs'].shape[:2]
            semantic_features = lseg.extract_features(
                batch['imgs'].reshape(b * v, *batch['imgs'].shape[2:]))
            semantic_features = semantic_features.reshape(
                b, v, *semantic_features.shape[1:]).float()
            a = vae_encode_views(vae, batch['imgs'])
            output = decoder(pack_asg(
                a, geometry(scene), semantics(semantic_features)))

        size = output['xyz'].shape[-2:]
        _, target_depth, labels, valid = resize_targets(batch, size)
        target_points = world_points(target_depth, batch['intrinsics'],
                                     batch['extrinsics'], batch['imgs'].shape[-2:])
        pred_points = output['xyz'].float()
        pred_depth = camera_depth(pred_points, batch['extrinsics'].float())
        pred_labels = output['semantic_logits'].argmax(2)
        view = min(2, v - 1)
        metrics, _ = image_metrics(
            pred_points[0, view], target_points[0, view].float(),
            pred_depth[0, view], target_depth[0, view], valid[0, view],
            output['camera'][0, view].float(),
            batch['extrinsics'][0, view].float(), pred_labels[0, view],
            labels[0, view])
        scan, frames = data.frame_ids(index)
        scene_name, frame = data.scans[scan]['scene'], frames[view]
        filename = f'{number:02d}-{scene_name}-frame-{frame:06d}.png'
        rgb = ((sample['imgs'][view].permute(1, 2, 0).numpy() + 1)
               * 127.5).clip(0, 255).astype(np.uint8)
        report = draw_report(
            rgb, target_depth[0, view].cpu().numpy(),
            pred_depth[0, view].cpu().numpy(), valid[0, view].cpu().numpy(),
            labels[0, view].cpu().numpy(), pred_labels[0, view].cpu().numpy(),
            metrics, f'{scene_name} / frame {frame} / dataset index {index}')
        if not cv2.imwrite(os.path.join(output_dir, filename), report):
            raise OSError('failed to write ' + filename)
        records.append(dict(image=filename, dataset_index=index,
                            scene=scene_name, frame=frame, metrics=metrics))
        print(f'[{number}/{args.count}] saved {filename}', flush=True)

    atomic_json(os.path.join(output_dir, 'visualization-summary.json'), dict(
        checkpoint=os.path.abspath(args.checkpoint),
        global_step=checkpoint.get('global_step'), seed=args.seed,
        selected_images=records))
    print('saved', output_dir, flush=True)


if __name__ == '__main__':
    main()
