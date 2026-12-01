#!/usr/bin/env python3
"""Render 18 separate demo videos for the V3 model (UniScene).

For each scene and trajectory (bullet-time / free-roam), emit THREE independent
modality videos instead of one side-by-side panel:
  {scene}_{traj}_appearance.mp4   (256x256 RGB)
  {scene}_{traj}_depth.mp4        (256x256 Banana-coloured relative depth)
  {scene}_{traj}_semantic.mp4     (256x256 palette semantic map)
3 scenes x 2 trajectories x 3 modalities = 18 videos.

Model assembly mirrors scripts/eval_v3.py and render_trajectory.py exactly.
Run on GPU 4-7:
  CUDA_VISIBLE_DEVICES=4,5,6,7 torch.distributed.run --nproc_per_node=4 --standalone \
    scripts/render_demo_18.py --resume <ckpt> --scenes sceneA,sceneB,sceneC \
    --splits train,train,test --traj bullet,roam
"""
import argparse, json, os, sys, zipfile, zlib
from functools import partial
from pathlib import Path

import numpy as np, cv2, torch
import torch.distributed as dist
from torch.distributed.fsdp import (FullyShardedDataParallel as FSDP,
                                    MixedPrecision, ShardingStrategy, CPUOffload)
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    CheckpointImpl, apply_activation_checkpointing, checkpoint_wrapper)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# Importing train_asg_wan runs init_all_submodules so the `wan` package resolves.
from scripts.train_asg_wan import make_dit, load_local_trainable_state
from scripts.train_v3 import validate_trainable_state
from uni3r.configs import WanConfig
from uni3r.datasets.scannet_sens import ScannetSens, register_depth
from uni3r.depth_colormap import DEPTH_CODEC, relative_depth_to_rgb
from uni3r.unified_v3 import UnifiedV3
from uni3r.v3_inference import ARCHITECTURE, generate, text_context
from uni3r.v3_selection import CAMERA_RAYS_CONTRACT
from uni3r.wan_diffusion import (FLOW_PARAMETERIZATION, load_wan_vae, load_wan_t5,
                                 load_wan_clip_i2v, load_pretrained_wan,
                                 inject_lora, freeze_non_lora)
from uni3r.datasets.semantic_prompt import SCANNET20_COLORS
from wan.modules.model import WanAttentionBlock, CameraConditionEncoder, rope_params

MODALITIES = ('appearance', 'depth', 'semantic')


# ---------------------------------------------------------------- data -----
def read_frames(ds, scan_idx, frame_ids, resolution=256):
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
    R = np.stack([s, u, f], axis=1)
    c2w = np.eye(4)
    c2w[:3, :3] = R
    c2w[:3, 3] = eye
    return c2w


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
    eye0 = np.zeros(3)
    fwd = center - eye0
    fwd[1] = 0.0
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
def to_u8(x01):
    return (np.clip(x01, 0, 1) * 255).round().astype(np.uint8)


def modality_tiles(rgb, rel, labels):
    """Return three separate 256x256 uint8 BGR frames for cv2."""
    rgb_p = to_u8(((rgb.transpose(1, 2, 0) + 1) / 2))
    depth_p = to_u8(np.asarray(relative_depth_to_rgb(torch.from_numpy(rel))))
    table = np.asarray([(0, 0, 0), *SCANNET20_COLORS], np.float32) / 255.0
    sem_p = to_u8(table[labels.astype(np.int64).clip(0, 19)])
    # cv2 expects BGR.
    return (rgb_p[:, :, ::-1], depth_p[:, :, ::-1], sem_p[:, :, ::-1])


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--resume', required=True)
    p.add_argument('--scenes', required=True, help='comma-separated scene ids')
    p.add_argument('--splits', required=True, help='comma-separated train/test per scene')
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
    p.add_argument('--obs-center', type=int, default=-1)
    p.add_argument('--n-frames', type=int, default=60)
    p.add_argument('--fps', type=int, default=24)
    p.add_argument('--traj', type=str, default='bullet,roam')
    p.add_argument('--output-dir', default='./exp/demo_18')
    p.add_argument('--cpu-offload', action='store_true', default=False,
                   help='keep DiT params on CPU between forwards to fit low GPU headroom')
    return p.parse_args()


def make_dit_offload(args, cfg, rank, device):
    """Same FSDP sharding as make_dit, but params live on CPU between forwards
    (CPUOffload) so the model fits in the small GPU headroom shared with another
    job. Inference-only, so no activation checkpointing is applied."""
    if rank == 0:
        dit = load_pretrained_wan(cfg, args.wan_ckpt, reinit_head=False,
                                  master_fp32=True)
    else:
        with torch.device('meta'):
            dit = load_pretrained_wan(cfg, args.wan_ckpt, load_weights=False,
                                      reinit_head=False, master_fp32=True)
    d = dit.dim // dit.num_heads
    dit.freqs = torch.cat((
        rope_params(1024, d - 4 * (d // 6)),
        rope_params(1024, 2 * (d // 6)),
        rope_params(1024, 2 * (d // 6)),
    ), dim=1)
    inject_lora(dit, args.lora_rank, args.lora_alpha)
    freeze_non_lora(dit)
    policy = partial(transformer_auto_wrap_policy,
                     transformer_layer_cls={WanAttentionBlock,
                                           CameraConditionEncoder})

    def materialize(module):
        if any(p.is_meta for p in module.parameters(recurse=False)):
            module.to_empty(device=device, recurse=False)

    sharded = FSDP(
        dit, auto_wrap_policy=policy, sharding_strategy=ShardingStrategy.FULL_SHARD,
        mixed_precision=MixedPrecision(param_dtype=torch.bfloat16,
                                       reduce_dtype=torch.float32,
                                       buffer_dtype=torch.bfloat16),
        cpu_offload=CPUOffload(offload_params=True),
        device_id=device, sync_module_states=True, use_orig_params=True,
        limit_all_gathers=True, backward_prefetch=None, forward_prefetch=False,
        param_init_fn=materialize)
    # Keep the identical module/parameter names as make_dit (checkpoint wrapper
    # adds a naming prefix), otherwise the saved trainable keys will not match.
    if os.environ.get("VB_NO_CKPT", "0") != "1":
        impl = (CheckpointImpl.NO_REENTRANT
                if os.environ.get("VB_CKPT_IMPL", "reentrant") == "non_reentrant"
                else CheckpointImpl.REENTRANT)
        wrapper = partial(checkpoint_wrapper, checkpoint_impl=impl)
        apply_activation_checkpointing(
            sharded, checkpoint_wrapper_fn=wrapper,
            check_fn=lambda m: isinstance(m, WanAttentionBlock))
    return sharded


def build_models(args, rank, world, device):
    saved = torch.load(args.resume, map_location='cpu')
    for key, value in dict(architecture=ARCHITECTURE, depth_codec=DEPTH_CODEC,
                           world_size=world, flow_parameterization=FLOW_PARAMETERIZATION,
                           camera_rays_contract=CAMERA_RAYS_CONTRACT).items():
        if saved.get(key) != value:
            raise ValueError(f'Incompatible checkpoint {key}')
    for key in ('wan_size', 'lora_rank', 'lora_alpha'):
        if saved['config'][key] != getattr(args, key):
            raise ValueError(f'Checkpoint/config mismatch: {key}')
    # frame_gap / frame_stride are defined by the checkpoint, not the CLI.
    args.frame_gap = saved['config']['frame_gap']
    args.frame_stride = saved['config']['frame_stride']

    cfg = WanConfig(model_size=args.wan_size, ckpt_dir_14b=args.wan_ckpt,
                    ckpt_dir_1_3b=args.wan_ckpt, vae_ckpt=args.vae_ckpt,
                    lora_rank=args.lora_rank, lora_alpha=args.lora_alpha)
    vae = load_wan_vae(cfg)
    vae.model.to(device); vae.device = device
    vae.mean = vae.mean.to(device); vae.std = vae.std.to(device)
    vae.scale = [vae.mean, 1 / vae.std]
    t5 = load_wan_t5(cfg)
    if args.cpu_offload:
        dit = make_dit_offload(args, cfg, rank, device)
    else:
        dit = make_dit(args, cfg, rank, device)
    with open(os.path.join(args.wan_ckpt, 'config.json')) as f:
        spec = json.load(f)
    v3 = UnifiedV3(spec['dim'], spec['num_layers'], device, max_obs=saved['config']['max_obs'])
    missing, unexpected = v3.load_state_dict(saved['v3'], strict=False)
    if [k for k in missing if not k.startswith('dino.')] or unexpected:
        raise RuntimeError('V3 condition state mismatch')
    shard = torch.load(f'{args.resume}.rank{rank}', map_location='cpu')
    if shard.get('global_step') != saved['global_step']:
        raise ValueError('main and rank shard steps differ')
    validate_trainable_state(dit, shard['dit'])
    load_local_trainable_state(dit, shard['dit'])
    clip = load_wan_clip_i2v(os.path.join(args.wan_ckpt,
        'models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth'), device)
    dit.eval(); v3.eval()
    return dict(saved=saved, vae=vae, t5=t5, dit=dit, v3=v3, clip=clip)


def render_scene(args, models, scene, split, rank, device):
    saved = models['saved']
    ds = ScannetSens(args.data_root, args.split_file, split=split,
                     cache_dir=args.index_dir, label_table=args.label_table,
                     frame_stride=saved['config']['frame_stride'],
                     frame_gap=saved['config']['frame_gap'],
                     seed=saved['config']['seed'])
    scan_idx = find_scan(ds, scene)
    centers = ds.scans[scan_idx]['centers']
    center = args.obs_center if args.obs_center >= 0 else int(centers[len(centers) // 3])
    gap = saved['config']['frame_gap']
    obs_frames = [center - gap, center + gap]
    for f in obs_frames:
        if f < 0 or f >= len(ds.scans[scan_idx]['poses']):
            raise ValueError(f'obs frame {f} out of range for {scene}')

    imgs, depths, k = read_frames(ds, scan_idx, obs_frames)
    pose_w = ds.scans[scan_idx]['poses'][list(obs_frames)] @ ds.scans[scan_idx]['E_color']
    rel = np.linalg.inv(pose_w[0]) @ pose_w
    obs0_img, obs0_dep = imgs[0], depths[0]
    obs1_img, obs1_dep = imgs[1], depths[1]
    ctr, rad = observed_geometry(obs0_img, obs0_dep, obs1_img, obs1_dep,
                                 k, rel[0], rel[1])
    if rank == 0:
        print(f'SCENE {scene} split={split} obs={obs_frames} radius={rad:.2f}', flush=True)

    out = Path(args.output_dir)
    trajs = [t.strip() for t in args.traj.split(',') if t.strip()]
    for tr in trajs:
        if tr == 'bullet':
            cams = bullet_time_cameras(ctr, rad, args.n_frames)
        elif tr == 'roam':
            cams = free_roam_cameras(ctr, rad, args.n_frames)
        else:
            raise ValueError(f'unknown trajectory {tr}')
        tag = f'{scene}_{tr}'

        frame_dirs = {}
        if rank == 0:
            for m in MODALITIES:
                d = out / 'frames' / f'{tag}_{m}'; d.mkdir(parents=True, exist_ok=True)
                frame_dirs[m] = d
        dist.barrier()

        intr = np.stack([k, k, k]).astype(np.float32)
        for i, cam in enumerate(cams):
            extr = np.stack([rel[0][:3, :4], rel[1][:3, :4], cam[:3, :4]])
            imgs_t = torch.from_numpy(
                np.stack([obs0_img, obs1_img, np.zeros_like(obs0_img)]))[None].to(device)
            intr_t = torch.from_numpy(intr)[None].to(device)
            extr_t = torch.from_numpy(extr)[None].to(device)
            mask = imgs_t.new_tensor([[1., 1., 0.]]).to(device)
            with torch.no_grad():
                rgb, relative, labels, _ = generate(
                    models['v3'], models['dit'], models['vae'],
                    text_context(models['t5'], device, 1), models['clip'],
                    imgs_t, intr_t, extr_t, mask,
                    steps=args.inference_steps, seed=args.seed + i)
            if rank == 0:
                tiles = modality_tiles(rgb[0, 2].float().cpu().numpy(),
                                       relative[0, 2].float().cpu().numpy(),
                                       labels[0, 2].float().cpu().numpy())
                for m, tile in zip(MODALITIES, tiles):
                    cv2.imwrite(str(frame_dirs[m] / f'frame_{i:04d}.png'), tile)
                if i % 10 == 0:
                    print(f'{tag} frame {i}/{args.n_frames}', flush=True)

        if rank == 0:
            for m in MODALITIES:
                video = out / f'{tag}_{m}.mp4'
                first = cv2.imread(str(sorted(frame_dirs[m].glob('frame_*.png'))[0]))
                writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'mp4v'),
                                         args.fps, (first.shape[1], first.shape[0]))
                for p in sorted(frame_dirs[m].glob('frame_*.png')):
                    writer.write(cv2.imread(str(p)))
                writer.release()
                print(f'SAVED {video}', flush=True)
        dist.barrier()


def main():
    args = parse_args()
    dist.init_process_group('nccl')
    rank, world = dist.get_rank(), dist.get_world_size()
    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    torch.cuda.set_device(device)

    scenes = [s.strip() for s in args.scenes.split(',') if s.strip()]
    splits = [s.strip() for s in args.splits.split(',') if s.strip()]
    if len(scenes) != len(splits):
        raise ValueError('scenes and splits must have same length')

    models = build_models(args, rank, world, device)
    if rank == 0:
        print(f'MODELS READY step={models["saved"]["global_step"]} '
              f'mem={torch.cuda.memory_allocated()/1e9:.1f}GB', flush=True)
    dist.barrier()

    for scene, split in zip(scenes, splits):
        render_scene(args, models, scene, split, rank, device)
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
