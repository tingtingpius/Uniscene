#!/usr/bin/env python3
"""Render bullet-time (orbit) and free-roam (translate) demo videos for the V3 model
(UniScene). Mirrors scripts/eval_v3.py model assembly exactly and reuses
uni3r.v3_inference.generate() to synthesize one target view per camera on a trajectory.

Output: for each scene & trajectory, a set of PNG frames (RGB | relative-depth | semantic
side by side, 256x768) plus an assembled MP4.

Run under multi-rank FSDP (all ranks must call the same forwards):
  torch.distributed.run --nproc_per_node=4 --standalone \
    scripts/render_trajectory.py --resume <ckpt> --scene <scene> --split train --traj bullet,roam
"""
import argparse, json, os, sys, zipfile, zlib
from pathlib import Path

import numpy as np, cv2, torch
import torch.distributed as dist

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from scripts.train_asg_wan import make_dit, load_local_trainable_state
from scripts.train_v3 import validate_trainable_state
from uni3r.configs import WanConfig
from uni3r.datasets.scannet_sens import ScannetSens, register_depth
from uni3r.depth_colormap import DEPTH_CODEC, relative_depth_to_rgb
from uni3r.unified_v3 import UnifiedV3
from uni3r.v3_inference import ARCHITECTURE, generate, text_context
from uni3r.v3_selection import CAMERA_RAYS_CONTRACT
from uni3r.wan_diffusion import (FLOW_PARAMETERIZATION, load_wan_vae, load_wan_t5,
                                 load_wan_clip_i2v)
from uni3r.datasets.semantic_prompt import SCANNET20_COLORS


# ---------------------------------------------------------------- data -----
def read_frames(ds, scan_idx, frame_ids, resolution=256):
    """Read arbitrary frames of a scene as RGB ([-1,1],CHW) + depth (H,W)."""
    scan = ds.scans[scan_idx]
    scene = scan['scene']
    base = ds.root / scene
    cw, ch, dw, dh = scan['dimensions'].tolist()
    k = scan['K_color'][:3, :3].copy()
    k[0] *= resolution / cw
    k[1] *= resolution / ch
    transform = np.linalg.inv(scan['E_color']) @ scan['E_depth']
    imgs, depths = [], []
    with (base / (scene + '.sens')).open('rb') as f:
        for frame in frame_ids:
            off, nc, nd = map(int, scan['offsets'][frame])
            f.seek(off)
            rgb = cv2.imdecode(np.frombuffer(f.read(nc), np.uint8), cv2.IMREAD_COLOR)
            depth = np.frombuffer(zlib.decompress(f.read(nd)), '<u2').reshape(dh, dw)
            rgb = cv2.resize(rgb, (resolution, resolution), interpolation=cv2.INTER_AREA)
            imgs.append((rgb[:, :, ::-1].astype(np.float32) / 127.5 - 1).transpose(2, 0, 1))
            depths.append(register_depth(depth.astype(np.float32) / scan['depth_shift'],
                                         scan['K_depth'][:3, :3], k, transform, resolution))
    return np.stack(imgs), np.stack(depths), k


def find_scan(ds, scene):
    for i, s in enumerate(ds.scans):
        if s['scene'] == scene:
            return i
    raise ValueError(f'scene {scene} not found in split')


def backproject(depth, k, pose):
    """depth -> 3D points in the frame where `pose` is c2w."""
    H, W = depth.shape
    yy, xx = np.indices((H, W))
    pix = np.stack([xx, yy, np.ones_like(xx)], -1).astype(np.float32)
    local = np.einsum('hwi,ji->hwj', pix, np.linalg.inv(k)) * depth[..., None]
    return local @ pose[:3, :3].T + pose[:3, 3]


def look_at(eye, target, up=(0, 1, 0)):
    f = target - eye
    f = f / np.linalg.norm(f)
    s = np.cross(f, np.asarray(up, float))
    s = s / np.linalg.norm(s)
    u = np.cross(s, f)
    R = np.stack([s, u, f], axis=1)  # columns -> world basis
    c2w = np.eye(4)
    c2w[:3, :3] = R
    c2w[:3, 3] = eye
    return c2w


# ------------------------------------------------------------- trajectories --
def observed_geometry(obs0_img, obs0_dep, obs1_img, obs1_dep, k, pose0, pose1):
    pts = []
    for dep, pose in ((obs0_dep, pose0), (obs1_dep, pose1)):
        good = np.isfinite(dep) & (dep > 0)
        pts.append(backproject(dep, k, pose)[good])
    pts = np.concatenate(pts).reshape(-1, 3)
    center = pts.mean(0)
    radius = np.abs(pts - center).max()
    return center, radius


def bullet_time_cameras(center, radius, n, r_scale=0.62, height=None):
    r = max(r_scale * radius, 1e-3)
    cy = center[1] if height is None else height
    cams = []
    for i in range(n):
        th = 2 * np.pi * i / n
        eye = np.array([center[0] + r * np.cos(th), cy, center[2] + r * np.sin(th)])
        cams.append(look_at(eye, center))
    return cams


def free_roam_cameras(center, radius, n, span_scale=0.9, lookahead=0.42):
    eye0 = np.zeros(3)                      # obs0 camera centre (obs0 == identity)
    fwd = center - eye0
    fwd[1] = 0.0                            # keep the flight level
    nrm = np.linalg.norm(fwd)
    fwd = fwd / nrm if nrm > 1e-6 else np.array([0.0, 0.0, 1.0])
    span = max(span_scale * radius, 1e-3)
    start = center - fwd * (span / 2)
    cams = []
    for i in range(n):
        t = i / (n - 1)
        pos = start + fwd * (span * t)
        target = pos + fwd * (lookahead * span)
        cams.append(look_at(pos, target))
    return cams


# -------------------------------------------------------------- compose -----
def compose_frame(rgb, rel, labels, H=256):
    """rgb: (3,H,W) in [-1,1]; rel: (H,W); labels: (H,W) int 0..19 -> (H,3W)."""
    def to_u8(x01):
        return (np.clip(x01, 0, 1) * 255).round().astype(np.uint8)
    rgb_p = to_u8(((rgb.transpose(1, 2, 0) + 1) / 2))
    depth_p = to_u8(np.asarray(relative_depth_to_rgb(torch.from_numpy(rel))))
    table = np.asarray([(0, 0, 0), *SCANNET20_COLORS], np.float32) / 255.0
    sem_p = to_u8(table[labels.astype(np.int64).clip(0, 19)])
    return np.concatenate([rgb_p, depth_p, sem_p], axis=1)


# ----------------------------------------------------------------- main -----
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--resume', required=True)
    p.add_argument('--scene', required=True)
    p.add_argument('--split', choices=('train', 'test'), default='train')
    p.add_argument('--data-root', default='data/scannet/scans')
    p.add_argument('--split-file', default='configs/scannet_full_split.json')
    p.add_argument('--index-dir', default='cache/sens_index_full')
    p.add_argument('--label-table', default='configs/scannetv2-labels.combined.tsv')
    p.add_argument('--wan-size', choices=('1.3B', '14B'), default='14B')
    p.add_argument('--wan-ckpt', default='checkpoints/Wan2.1-I2V-14B-480P')
    p.add_argument('--vae-ckpt', default='checkpoints/wan/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth')
    p.add_argument('--lora-rank', type=int, default=32)
    p.add_argument('--lora-alpha', type=int, default=64)
    p.add_argument('--inference-steps', type=int, default=20)
    p.add_argument('--seed', type=int, default=123)
    p.add_argument('--obs-center', type=int, default=-1,
                   help='frame index used as trio centre; obs = centre-20, centre+20. '
                        '-1 picks a valid centre automatically.')
    p.add_argument('--n-frames', type=int, default=60)
    p.add_argument('--traj', type=str, default='bullet,roam')
    p.add_argument('--output-dir', default='./exp/demo_trajectory')
    p.add_argument('--make-video', action='store_true', default=True)
    return p.parse_args()


def main():
    args = parse_args()
    dist.init_process_group('nccl')
    rank, world = dist.get_rank(), dist.get_world_size()
    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    torch.cuda.set_device(device)

    saved = torch.load(args.resume, map_location='cpu')
    for key, value in dict(architecture=ARCHITECTURE, depth_codec=DEPTH_CODEC,
                           world_size=world, flow_parameterization=FLOW_PARAMETERIZATION,
                           camera_rays_contract=CAMERA_RAYS_CONTRACT).items():
        if saved.get(key) != value:
            raise ValueError(f'Incompatible evaluation checkpoint {key}')
    for key in ('wan_size', 'lora_rank', 'lora_alpha', 'frame_gap', 'frame_stride'):
        if saved['config'][key] != getattr(args, key):
            raise ValueError(f'Checkpoint/config mismatch: {key}')

    ds = ScannetSens(args.data_root, args.split_file, split=args.split,
                     cache_dir=args.index_dir, label_table=args.label_table,
                     frame_stride=saved['config']['frame_stride'],
                     frame_gap=saved['config']['frame_gap'],
                     seed=saved['config']['seed'])
    scan_idx = find_scan(ds, args.scene)
    centers = ds.scans[scan_idx]['centers']
    if args.obs_center < 0:
        args.obs_center = int(centers[len(centers) // 3])  # a stable, mid-scene view
    center = args.obs_center
    gap = saved['config']['frame_gap']
    obs_frames = [center - gap, center + gap]
    for f in obs_frames:
        if f < 0 or f >= len(ds.scans[scan_idx]['poses']):
            raise ValueError(f'obs frame {f} out of range for {args.scene}')

    cfg = WanConfig(model_size=args.wan_size, ckpt_dir_14b=args.wan_ckpt,
                    ckpt_dir_1_3b=args.wan_ckpt, vae_ckpt=args.vae_ckpt,
                    lora_rank=args.lora_rank, lora_alpha=args.lora_alpha)
    vae = load_wan_vae(cfg)
    vae.model.to(device); vae.device = device
    vae.mean = vae.mean.to(device); vae.std = vae.std.to(device)
    vae.scale = [vae.mean, 1 / vae.std]
    t5 = load_wan_t5(cfg)
    dit = make_dit(args, cfg, rank, device)
    with open(os.path.join(args.wan_ckpt, 'config.json')) as f:
        spec = json.load(f)
    v3 = UnifiedV3(spec['dim'], spec['num_layers'], device, max_obs=saved['config']['max_obs'])
    missing, unexpected = v3.load_state_dict(saved['v3'], strict=False)
    if [k for k in missing if not k.startswith('dino.')] or unexpected:
        raise RuntimeError('Evaluation V3 condition state mismatch')
    shard = torch.load(f'{args.resume}.rank{rank}', map_location='cpu')
    if shard.get('global_step') != saved['global_step']:
        raise ValueError('Checkpoint main file and rank shard steps differ')
    validate_trainable_state(dit, shard['dit'])
    load_local_trainable_state(dit, shard['dit'])
    clip = load_wan_clip_i2v(os.path.join(args.wan_ckpt,
        'models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth'), device)
    dit.eval(); v3.eval()

    imgs, depths, k = read_frames(ds, scan_idx, obs_frames)
    pose_w = ds.scans[scan_idx]['poses'][list(obs_frames)] @ ds.scans[scan_idx]['E_color']
    rel = np.linalg.inv(pose_w[0]) @ pose_w          # obs0 -> identity
    obs0_img, obs0_dep = imgs[0], depths[0]
    obs1_img, obs1_dep = imgs[1], depths[1]
    ctr, rad = observed_geometry(obs0_img, obs0_dep, obs1_img, obs1_dep, k,
                                 rel[0], rel[1])
    if rank == 0:
        print(f'SCENE {args.scene} split={args.split} obs={obs_frames} '
              f'centroid=({ctr[0]:.2f},{ctr[1]:.2f},{ctr[2]:.2f}) radius={rad:.2f}',
              flush=True)

    out = Path(args.output_dir)
    trajs = [t.strip() for t in args.traj.split(',') if t.strip()]
    for tr in trajs:
        if tr == 'bullet':
            cams = bullet_time_cameras(ctr, rad, args.n_frames)
            tag = f'{args.scene}_bullet'
        elif tr == 'roam':
            cams = free_roam_cameras(ctr, rad, args.n_frames)
            tag = f'{args.scene}_roam'
        else:
            raise ValueError(f'unknown trajectory {tr}')
        frames_dir = out / 'frames' / tag
        if rank == 0:
            frames_dir.mkdir(parents=True, exist_ok=True)
        dist.barrier()

        intr = np.stack([k, k, k]).astype(np.float32)           # (3,3,3)
        for i, cam in enumerate(cams):
            extr = np.stack([rel[0], rel[1], cam[:3, :4]])       # (3,4,4) c2w rel to obs0
            imgs_t = torch.from_numpy(np.stack([obs0_img, obs1_img, np.zeros_like(obs0_img)]))[None]
            intr_t = torch.from_numpy(intr)[None]
            extr_t = torch.from_numpy(extr)[None]
            mask = imgs_t.new_tensor([[[1., 1., 0.]]])
            with torch.no_grad():
                rgb, relative, labels, seg_rgb = generate(
                    v3, dit, vae, text_context(t5, device, 1), clip,
                    imgs_t, intr_t, extr_t, mask,
                    steps=args.inference_steps, seed=args.seed + i)
            if rank == 0:
                frame = compose_frame(rgb[0, 2].float().cpu().numpy(),
                                      relative[0, 2].float().cpu().numpy(),
                                      labels[0, 2].float().cpu().numpy())
                cv2.imwrite(str(frames_dir / f'frame_{i:04d}.png'), frame)
                if i % 10 == 0:
                    print(f'{tag} frame {i}/{args.n_frames}', flush=True)

        if rank == 0:
            video = out / f'{tag}.mp4'
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'mp4v'),
                                     24, (frame.shape[1], frame.shape[0]))
            for p in sorted(frames_dir.glob('frame_*.png')):
                writer.write(cv2.imread(str(p)))
            writer.release()
            print(f'SAVED {video} ({len(cams)} frames)', flush=True)
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
