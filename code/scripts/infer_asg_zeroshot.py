"""Infer depth and semantic maps from a folder of RGB views."""

import argparse
import os
import re
import sys
from contextlib import nullcontext
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.evaluate_unified_scene import camera_depth, rotation_6d_to_matrix
from uni3r.asg_latent import (ASGConfig, GeometryAdapter, JointASGDecoder,
                              SemanticAdapter, pack_asg, vae_encode_views)
from uni3r.configs import WanConfig
from uni3r.datasets.semantic_prompt import SCANNET20_COLORS
from uni3r.lseg import LSegFeatureExtractor
from uni3r.scene_encoder import load_scene_encoder
from uni3r.wan_diffusion import load_wan_vae


PALETTE = np.array([(0, 0, 0), *SCANNET20_COLORS], dtype=np.uint8)


def natural_key(path):
    return [int(x) if x.isdigit() else x.lower()
            for x in re.split(r'(\d+)', path.name)]


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--images', required=True)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--device', default='cuda')
    p.add_argument('--resolution', type=int, default=256)
    args = p.parse_args()

    root = Path(args.images)
    paths = sorted((x for x in root.iterdir()
                    if x.suffix.lower() in {'.jpg', '.jpeg', '.png', '.webp'}
                    and not x.stem.endswith(('_depth', '_semantic', '_result'))),
                   key=natural_key)
    if not paths:
        raise ValueError(f'no RGB images found in {root}')
    frames, original_sizes = [], []
    for path in paths:
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f'unreadable image: {path}')
        original_sizes.append((bgr.shape[1], bgr.shape[0]))
        rgb = cv2.resize(bgr[:, :, ::-1], (args.resolution, args.resolution),
                         interpolation=cv2.INTER_AREA)
        frames.append((rgb.astype(np.float32) / 127.5 - 1).transpose(2, 0, 1))
    images = torch.from_numpy(np.stack(frames))[None]
    n = images.shape[1]
    k = torch.tensor([[args.resolution, 0., args.resolution / 2],
                      [0., args.resolution, args.resolution / 2],
                      [0., 0., 1.]])[None, None].repeat(1, n, 1, 1)

    checkpoint = torch.load(args.checkpoint, map_location='cpu')
    if checkpoint.get('architecture') != 'A|G|S-joint-decoder-wan1.3B':
        raise ValueError('checkpoint is not a joint-decoder A|G|S 1.3B model')
    train = checkpoint['config']
    device = torch.device(args.device)
    dtype = torch.bfloat16 if device.type == 'cuda' else torch.float32
    images, k = images.to(device), k.to(device)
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

    mixed = (torch.autocast('cuda', dtype=dtype)
             if device.type == 'cuda' else nullcontext())
    with mixed:
        scene = encoder(images, k).float()
        semantic_features = lseg.extract_features(
            images.reshape(n, *images.shape[2:]))
        semantic_features = semantic_features.reshape(
            1, n, *semantic_features.shape[1:]).float()
        a = vae_encode_views(vae, images)
        output = decoder(pack_asg(
            a, geometry(scene), semantics(semantic_features)))

    camera = output['camera'].float()
    c2w = torch.eye(4, device=device)[None, None].repeat(1, n, 1, 1)
    c2w[..., :3, :3] = rotation_6d_to_matrix(camera[..., :6])
    c2w[..., :3, 3] = camera[..., 6:9]
    depth = camera_depth(output['xyz'].float(), c2w)[0].cpu().numpy()
    labels = output['semantic_logits'].argmax(2)[0].cpu().numpy().astype(np.uint8)

    valid = np.isfinite(depth) & (depth > 0)
    all_valid = depth[valid]
    maximum = float(np.quantile(all_valid, .98)) if all_valid.size else 1.
    for i, (path, (width, height)) in enumerate(zip(paths, original_sizes)):
        raw_depth = np.nan_to_num(depth[i], nan=0., posinf=0., neginf=0.)
        normalized = np.clip(raw_depth / max(maximum, 1e-6), 0, 1)
        depth_rgb = cv2.applyColorMap(
            (normalized * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
        depth_rgb[~valid[i]] = (255, 0, 255)
        semantic_rgb = PALETTE[np.clip(labels[i], 0, 20)][:, :, ::-1]
        depth_rgb = cv2.resize(depth_rgb, (width, height), interpolation=cv2.INTER_LINEAR)
        semantic_rgb = cv2.resize(semantic_rgb, (width, height), interpolation=cv2.INTER_NEAREST)
        original = cv2.imread(str(path), cv2.IMREAD_COLOR)
        panel = np.concatenate((original, depth_rgb, semantic_rgb), axis=1)
        cv2.imwrite(str(root / f'{path.stem}_depth.png'), depth_rgb)
        cv2.imwrite(str(root / f'{path.stem}_semantic.png'), semantic_rgb)
        cv2.imwrite(str(root / f'{path.stem}_result.jpg'), panel,
                    [cv2.IMWRITE_JPEG_QUALITY, 92])
        np.save(root / f'{path.stem}_depth.npy', raw_depth.astype(np.float32))
        print(f'saved outputs for {path.name}', flush=True)
    print(f'depth visualization range: 0 to {maximum:.3f} model units', flush=True)


if __name__ == '__main__':
    main()
