"""Shared ScanNet20 evaluation for Vision-Banana and official Uni3R.

Both backends consume the same frozen manifest and metric implementation.
Target RGB/depth/labels are never passed to either prediction function.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
import types

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.unified_eval_metrics import (
    SPEC, SPEC_HASH, CLASSES, atomic_json, confusion_matrix, depth_result,
    depth_sums, rgb_scores, semantic_result, world_to_camera,
)
from scripts.reconstruction_metrics import (
    SPEC as RECONSTRUCTION_SPEC, SPEC_HASH as RECONSTRUCTION_SPEC_HASH,
    ROLES as RECONSTRUCTION_ROLES, reconstruction_sums, reconstruction_result,
)


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_progress(folder, identity, world, rank):
    """Resume the newest generation written by every rank; ignore partial writes."""
    folder = Path(folder)
    common = None
    for worker in range(world):
        generations = {int(p.name.split('.')[0]) for p in folder.glob(f'*.rank{worker}.json')}
        common = generations if common is None else common & generations
    if not common:
        return 0, None
    generation = max(common)
    saved = json.loads((folder / f'{generation:08d}.rank{rank}.json').read_text())
    if saved['identity'] != identity:
        raise ValueError('Evaluation progress belongs to different weights, code, or manifest')
    return generation, saved['totals']


def save_progress(folder, identity, iteration, rank, totals):
    atomic_json(Path(folder) / f'{iteration:08d}.rank{rank}.json',
                dict(identity=identity, next_iteration=iteration,
                     totals=[value.tolist() for value in totals]))


def freeze_manifest(data, args):
    by_scene = {}
    for idx, entry in enumerate(data.entries):
        scene = data.scans[entry[0]]['scene'].split('_')[0]
        by_scene.setdefault(scene, []).append(idx)
    names = sorted(by_scene)
    if args.num_scenes:
        n = min(args.num_scenes, len(names))
        names = [names[int(i)] for i in np.linspace(0, len(names) - 1, n)]
        indices = [by_scene[name][len(by_scene[name]) // 2] for name in names]
        selection = 'fixed_middle_sample_per_physical_scene'
    else:
        indices = list(range(len(data)))
        selection = 'all_test_entries'
    samples = []
    for index in indices:
        scan_index, frames = data.frame_ids(index, epoch=0)
        samples.append(dict(index=index, scan=data.scans[scan_index]['scene'],
                            frames=list(map(int, frames))))
    payload = dict(protocol=SPEC, protocol_sha256=SPEC_HASH,
                   split=args.split, split_sha256=file_hash(args.split_file),
                   label_table_sha256=file_hash(args.label_table),
                   selection=selection, physical_scenes=names, samples=samples)
    path = Path(args.manifest)
    if path.exists():
        if json.loads(path.read_text(encoding='utf-8')) != payload:
            raise ValueError('Frozen manifest differs; use another manifest for a distinct evaluation set')
    else:
        atomic_json(path, payload)
    return payload


def warp_observed(a, depth, intr, poses, nobs=2):
    """Reuse native splatting; nearest target-camera z wins across sources."""
    from uni3r.geometry_warp import forward_warp
    b, channels, views, h, w = a.shape
    H, W = depth.shape[-2:]
    small = F.interpolate(depth[:, :nobs].reshape(b * nobs, 1, H, W),
                          (h, w), mode='nearest').reshape(b, nobs, 1, h, w)
    k = intr.float().clone()
    k[..., 0, :] *= w / W
    k[..., 1, :] *= h / H
    yy, xx = torch.meshgrid(torch.arange(h, device=a.device),
                            torch.arange(w, device=a.device), indexing='ij')
    pixels = torch.stack([xx, yy, torch.ones_like(xx)]).float().reshape(1, 3, -1)
    canvas, visibility = torch.zeros_like(a), torch.zeros(
        b, 1, views, h, w, device=a.device, dtype=torch.bool)
    canvas[:, :, :nobs] = a[:, :, :nobs]
    visibility[:, :, :nobs] = True
    for target in range(nobs, views):
        zbest = torch.full((b, 1, h, w), float('inf'), device=a.device)
        for source in range(nobs):
            xyz = torch.linalg.inv(k[:, source]) @ pixels.expand(b, -1, -1)
            xyz = xyz * small[:, source].reshape(b, 1, -1)
            homogeneous = torch.cat([xyz, torch.ones(b, 1, h * w, device=a.device)], 1)
            target_xyz = torch.linalg.inv(poses[:, target].float()) @ poses[:, source].float() @ homogeneous
            target_z = target_xyz[:, 2:3].reshape(b, 1, h, w)
            features = torch.cat([a[:, :, source].float(), target_z], 1)
            projected, hit = forward_warp(features, small[:, source],
                                         k[:, source], poses[:, source],
                                         k[:, target], poses[:, target])
            z = projected[:, -1:]
            take = hit & torch.isfinite(z) & (z > 0) & (z < zbest)
            canvas[:, :, target] = torch.where(take, projected[:, :channels], canvas[:, :, target])
            zbest = torch.where(take, z, zbest)
            visibility[:, :, target] |= take
    return canvas, visibility


class VisionBanana:
    joint_alignment_readout = False

    def __init__(self, args, device, rank, world):
        from uni3r.asg_v2 import AGSLocalAttention, ASGV2Config, GeometryAdapter, Uni3RGeometryBackbone
        from uni3r.configs import WanConfig
        from uni3r.wan_diffusion import WanFlowMatching
        from scripts.train_asg_wan import load_local_trainable_state, make_dit
        if world != 4:
            raise ValueError('This checkpoint has four FSDP shards; use torchrun --nproc_per_node=4')
        self.device = device
        main = torch.load(args.checkpoint, map_location='cpu')
        if main['world_size'] != world or main['model_size'] != '14B' or main['stage'] != '3':
            raise ValueError('Expected a four-rank 14B Stage3 checkpoint')
        saved_config = main['config']
        if saved_config.get('skip_t5') or saved_config.get('text_bank'):
            raise ValueError('This entry evaluates the current free-text I2V checkpoint, not a text-bank run')
        self.global_step = main['global_step']
        from uni3r.datasets.semantic_prompt import build_seg_prompt_colors, build_seg_prompt_nocolors
        self.prompt = (build_seg_prompt_colors() if saved_config['seg_prompt_mode'] == 'colorjson'
                       else build_seg_prompt_nocolors())
        self.backbone = Uni3RGeometryBackbone(args.uni3r_checkpoint, device, torch.bfloat16)
        self.geometry = GeometryAdapter(ASGV2Config()).to(device)
        self.geometry.load_state_dict(main['geometry'], strict=True)
        self.geometry.requires_grad_(False).eval()
        attention = None
        if not saved_config['disable_ags_attention']:
            attention = AGSLocalAttention().to(device)
            attention.load_state_dict(main['attention'], strict=True)
            attention.requires_grad_(False).eval()
        lora_rank, lora_alpha = saved_config['lora_rank'], saved_config['lora_alpha']
        cfg = WanConfig(model_size='14B', ckpt_dir_1_3b=args.wan_checkpoint,
                        ckpt_dir_14b=args.wan_checkpoint, vae_ckpt=args.vae_checkpoint,
                        latent_c=16, latent_grid_g=32, wan_latent_grid=32,
                        skip_t5=False, lora_rank=lora_rank, lora_alpha=lora_alpha)
        params = types.SimpleNamespace(wan_ckpt=args.wan_checkpoint, lora_rank=lora_rank, lora_alpha=lora_alpha)
        dit = make_dit(params, cfg, rank, device)
        self.flow = WanFlowMatching(cfg, dit=dit, latent_preprocessor=attention)
        vae = self.flow.vae
        vae.model.to(device); vae.device = device
        vae.mean = vae.mean.to(device); vae.std = vae.std.to(device)
        vae.scale = [vae.mean, 1.0 / vae.std]
        shard = torch.load(f'{args.checkpoint}.rank{rank}', map_location='cpu')
        expected = {name for name, value in dit.named_parameters() if value.requires_grad}
        if expected != set(shard['dit']):
            raise ValueError('Checkpoint trainable parameter names differ from the inference model')
        load_local_trainable_state(dit, shard['dit'])
        del shard
        if not main.get('camera_seg'):
            raise ValueError('Missing trained camera/semantic head state')
        self.flow.load_camera_seg_state(main['camera_seg'])
        self.flow.seg_head.to(device).eval()
        self.flow.dit.eval()
        del main

    @torch.no_grad()
    def predict(self, observed, intr, poses):
        from uni3r.asg_latent import vae_encode_views, vae_decode_views
        b, nobs, _, H, W = observed.shape
        views = intr.shape[1]
        assert nobs == 2 and views == 3
        a_obs = vae_encode_views(self.flow.vae, observed)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            tokens, patch_start = self.backbone.encode_tokens(observed.to(torch.bfloat16), intr[:, :nobs].to(torch.bfloat16))
            g_obs, _, layout = self.geometry.encoder(tokens, patch_start, sample=False)
            depth_obs, _ = self.backbone.vggt.depth_head(tokens, images=observed.to(torch.bfloat16), patch_start_idx=patch_start)
        # Targets have no encoded RGB/G; layout contains only sizes and layer count.
        a = torch.zeros(b, 16, views, 32, 32, device=self.device, dtype=a_obs.dtype)
        g = torch.zeros_like(a)
        a[:, :, :nobs] = a_obs; g[:, :, :nobs] = g_obs.to(a.dtype)
        canvas = torch.cat([a, g, torch.zeros_like(a)], -1)
        mask = torch.zeros(b, views, device=self.device); mask[:, :nobs] = 1
        condition_images = torch.zeros(b, views, 3, H, W, device=self.device)
        condition_images[:, :nobs] = observed
        if depth_obs.shape[-1] == 1:
            depth_obs = depth_obs[..., 0]
        warp, visible = warp_observed(a.float(), depth_obs.float(), intr, poses, nobs)
        out = self.flow.sample([self.prompt] * b, cond_imgs=condition_images,
                               cond_intr=intr, cond_extr=poses, steps=SPEC['inference_steps'],
                               S=views, canvas_parts=3, cond_mask=mask, cond_canvas=canvas,
                               seed=SPEC['generation_seed'], warp_a=warp, warp_vis=visible)
        rgb = vae_decode_views(self.flow.vae, out[..., :32].to(torch.bfloat16)).float()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            decoded = self.geometry.decoder(out[..., 32:64].to(torch.bfloat16), layout)
            points, _ = self.backbone.vggt.point_head(decoded, images=rgb.to(torch.bfloat16), patch_start_idx=layout.patch_start_idx)
        # Native VGGT XYZ is not automatically in the supplied metric world frame.
        from uni3r.geometry_registration import observed_anchors, metric_registration, transform_points
        anchors = observed_anchors(observed, intr[:, :nobs], poses[:, :nobs])
        registration = metric_registration(points.float(), anchors, observed, intr[:, :nobs], poses[:, :nobs])
        depth = world_to_camera(transform_points(points.float(), registration), poses)[..., 2]
        semantic = out[..., 64:96].permute(0, 2, 1, 3, 4).reshape(b * views, 16, 32, 32)
        logits = self.flow.seg_head(semantic.float())
        labels = F.interpolate(logits.argmax(1)[:, None].float(), (H, W), mode='nearest').reshape(b, views, H, W).long()
        return rgb, depth, labels


class Uni3RBaseline:
    """Official learned heads, without the training-only frozen distiller."""
    def __init__(self, args, device, rank, world):
        from uni3r.asg_v2 import Uni3RGeometryBackbone
        from uni3r.lseg import LSegFeatureExtractor
        # This project-local wheel leaves the active training environment intact.
        sys.path.insert(0, str(ROOT / 'eval_deps'))
        from gsplat import rasterization
        self.rasterization = rasterization
        self.device = device
        self.model = Uni3RGeometryBackbone(args.uni3r_checkpoint, device, torch.bfloat16)
        self.lseg = LSegFeatureExtractor.from_pretrained(
            pretrained_model_name_or_path=args.lseg_checkpoint, half_res=True).to(device).eval()
        self.lseg.requires_grad_(False)
        self.expansion = torch.nn.Sequential(torch.nn.Upsample(scale_factor=.5, mode='bilinear'),
                                              torch.nn.Conv2d(64, 512, 1)).to(device)
        state = torch.load(args.uni3r_checkpoint, map_location='cpu', mmap=True)['model']
        keys = {k.removeprefix('feature_expansion.'): value for k, value in state.items() if k.startswith('feature_expansion.')}
        self.expansion.load_state_dict(keys, strict=True)
        self.expansion.requires_grad_(False).eval()
        del state, keys

    @torch.no_grad()
    def predict(self, observed, intr, poses):
        from uni3r.utils.sh_utils import eval_sh
        b, nobs, _, H, W = observed.shape
        assert b == 1 and nobs == 2
        semantic = self.lseg.extract_features(observed.flatten(0, 1)).reshape(b, nobs, 512, H // 2, W // 2)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            tokens, patch_start = self.model.encode_tokens(observed.to(torch.bfloat16), intr[:, :nobs].to(torch.bfloat16))
            output = self.model.decode_heads(tokens, observed.to(torch.bfloat16), semantic.to(torch.bfloat16), patch_start)
        pred_w2c = output['extrinsics'][0].float()
        pred_c2w = torch.linalg.inv(pred_w2c)
        pred_baseline = torch.linalg.vector_norm(pred_c2w[1, :3, 3] - pred_c2w[0, :3, 3])
        gt_baseline = torch.linalg.vector_norm(poses[0, 1, :3, 3] - poses[0, 0, :3, 3])
        scale = (gt_baseline / pred_baseline if min(float(pred_baseline), float(gt_baseline)) >= 1e-8
                 else pred_baseline.new_tensor(1.0))
        rotation = poses[0, 0, :3, :3] @ pred_w2c[0, :3, :3]
        translation = poses[0, 0, :3, 3] + scale * (poses[0, 0, :3, :3] @ pred_w2c[0, :3, 3])
        gaussians = output['gaussians']
        means = torch.cat([v['means'][0] for v in gaussians]).reshape(-1, 3).float()
        scales = torch.cat([v['scales'][0] for v in gaussians]).reshape(-1, 3).float()
        quats = torch.cat([v['rotations'][0] for v in gaussians]).reshape(-1, 4).float()
        opacity = torch.cat([v['opacities'][0] for v in gaussians]).reshape(-1).float()
        sh = torch.cat([v['sh_coeffs'][0] for v in gaussians]).reshape(-1, 16, 3).float()
        features = torch.cat([v['gs_feats'][0] for v in gaussians]).reshape(-1, 64).float()
        # Render in the original predicted scene frame, transforming requested
        # cameras with the observed-only similarity. This also preserves SH axes.
        rgb, depth, labels = [], [], []
        for view in range(poses.shape[1]):
            requested = poses[0, view].float()
            camera = requested.clone()
            camera[:3, :3] = rotation.T @ requested[:3, :3]
            camera[:3, 3] = rotation.T @ (requested[:3, 3] - translation) / scale
            direction = F.normalize(means - camera[:3, 3], dim=-1)
            colors = (eval_sh(3, sh.transpose(1, 2), direction) + .5).clamp_min(0)
            rendered, alpha, _ = self.rasterization(
                means, quats, scales, opacity, torch.cat([features, colors], -1),
                torch.linalg.inv(camera)[None], intr[0, view:view+1].float(),
                width=W, height=H, near_plane=.1 / float(scale), far_plane=100 / float(scale),
                render_mode='RGB+ED', channel_chunk=32)
            feat, image, z = torch.split(rendered, [64, 3, 1], -1)
            decoded = self.expansion(feat.permute(0, 3, 1, 2).float())
            logits = self.lseg.decode_feature(decoded, labelset=CLASSES)
            lab = logits.argmax(1) + 1
            lab = F.interpolate(lab[:, None].float(), (H, W), mode='nearest')[:, 0].long()
            uncovered = alpha[0, :, :, 0] <= 1e-6
            lab[0, uncovered] = 0
            z = z[0, :, :, 0] * scale
            z[uncovered] = 0
            rgb.append(image[0].permute(2, 0, 1).clamp(0, 1) * 2 - 1)
            depth.append(z); labels.append(lab[0])
        return torch.stack(rgb)[None], torch.stack(depth)[None], torch.stack(labels)[None]


def panel(path, observed, gt, rgb, depth, labels, gt_depth, gt_labels, valid):
    from uni3r.datasets.semantic_prompt import SCANNET20_COLORS
    from matplotlib import colormaps
    palette = np.array([(0, 0, 0)] + list(SCANNET20_COLORS), dtype=np.uint8)
    size, header = 256, 26
    canvas = Image.new('RGB', (size * 6, (size + header) * 3), 'white')
    draw = ImageDraw.Draw(canvas)
    for view in range(3):
        g = gt_depth[view].cpu().numpy()
        p = depth[view].cpu().numpy()
        mask = valid[view].cpu().numpy() & np.isfinite(g) & (g > 0)
        lo, hi = np.percentile(g[mask], [2, 98]) if mask.any() else (0, 1)
        def depth_color(x):
            normalized = np.nan_to_num((x - lo) / max(hi - lo, 1e-6)).clip(0, 1)
            image = (colormaps['turbo'](normalized)[..., :3] * 255).astype(np.uint8)
            image[~mask | ~np.isfinite(x) | (x <= 0)] = 0
            return image
        image_rgb = lambda x: ((x.float().clamp(-1, 1).cpu().permute(1, 2, 0).numpy() + 1) * 127.5).astype(np.uint8)
        role = 'OBSERVED' if view < 2 else 'TARGET (NVS)'
        tiles = [(f'{role} {view} GT RGB', image_rgb(gt[view])),
                 (f'{role} {view} predicted RGB', image_rgb(rgb[view])),
                 ('GT depth [m]', depth_color(g)), ('Pred depth [m]: no GT fit', depth_color(p)),
                 ('GT ScanNet20 labels', palette[gt_labels[view].cpu().numpy()]),
                 ('Pred labels: mIoU / Accuracy', palette[labels[view].cpu().numpy()])]
        for column, (title, array) in enumerate(tiles):
            x, y = column * size, view * (size + header)
            draw.text((x + 4, y + 4), title, fill='black')
            canvas.paste(Image.fromarray(array), (x, y + header))
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def self_test_conditions():
    torch.set_num_threads(1)
    # Both observations must be used; where they overlap the nearer source wins.
    a = torch.zeros(1, 2, 3, 4, 4)
    a[:, :, 0] = 3; a[:, :, 1] = 9
    depth = torch.stack([torch.full((4, 4), 2.), torch.ones(4, 4)])[None]
    intr = torch.eye(3).repeat(1, 3, 1, 1)
    poses = torch.eye(4).repeat(1, 3, 1, 1)
    warped, hit = warp_observed(a, depth, intr, poses)
    assert torch.all(warped[:, :, 2] == 9) and hit.all()
    depth[:, 0] = 0
    warped, hit = warp_observed(a, depth, intr, poses)
    assert torch.all(warped[:, :, 2] == 9) and hit[:, :, 2].all()
    # Target latent values cannot influence the warp.
    a[:, :, 2] = 777
    changed, _ = warp_observed(a, depth, intr, poses)
    assert torch.equal(changed[:, :, 2], warped[:, :, 2])
    for cls in [VisionBanana, Uni3RBaseline]:
        import inspect
        assert list(inspect.signature(cls.predict).parameters) == ['self', 'observed', 'intr', 'poses']
    import tempfile
    with tempfile.TemporaryDirectory() as folder:
        original = [torch.tensor([1., 2.], dtype=torch.float64)]
        save_progress(folder, {'test': 1}, 10, 0, original)
        assert load_progress(folder, {'test': 1}, 2, 0) == (0, None)
        save_progress(folder, {'test': 1}, 10, 1, original)
        save_progress(folder, {'test': 1}, 20, 0, original)
        iteration, restored = load_progress(folder, {'test': 1}, 2, 0)
        assert iteration == 10 and torch.equal(original[0], torch.tensor(restored[0], dtype=torch.float64))
        try:
            load_progress(folder, {'test': 2}, 2, 0)
        except ValueError:
            pass
        else:
            raise AssertionError('Progress identity mismatch must fail')
    print('PASS: both observed sources, cross-source z-buffer, target latent isolation, inference boundary')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--backend', choices=['visionbanana', 'uni3r'], required=True)
    ap.add_argument('--checkpoint', default='')
    ap.add_argument('--manifest', default='configs/evaluation_unified_v1.json')
    ap.add_argument('--prepare-only', action='store_true')
    ap.add_argument('--self-test', action='store_true')
    ap.add_argument('--num-scenes', type=int, default=0, help='0=all entries; >0=one middle sample per selected physical scene')
    ap.add_argument('--split', choices=['val', 'test'], default='test')
    ap.add_argument('--split-file', default='configs/scannet_full_split.json')
    ap.add_argument('--data-root', default='data/scannet/scans')
    ap.add_argument('--index-dir', default='cache/sens_index_full')
    ap.add_argument('--label-table', default='configs/scannetv2-labels.combined.tsv')
    ap.add_argument('--uni3r-checkpoint', default='checkpoints/pretrained_models/arbitrary_views.pth')
    ap.add_argument('--lseg-checkpoint', default='checkpoints/pretrained_models/demo_e200.ckpt')
    ap.add_argument('--wan-checkpoint', default='checkpoints/Wan2.1-I2V-14B-480P')
    ap.add_argument('--vae-checkpoint', default='checkpoints/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth')
    ap.add_argument('--output', default='')
    ap.add_argument('--panel-dir', default='')
    ap.add_argument('--max-panels', type=int, default=16)
    ap.add_argument('--progress-dir', default='', help='Save rank totals every 25 iterations, resume common completed generations')
    ap.add_argument('--dump-dir', default='')
    args = ap.parse_args()
    if args.num_scenes < 0 or args.max_panels < 0:
        ap.error('Scene and panel counts must be nonnegative')
    if args.self_test:
        self_test_conditions()
        return
    if not args.prepare_only and not args.output:
        ap.error('--output is required for evaluation')
    if not args.prepare_only and args.backend == 'visionbanana' and not args.checkpoint:
        ap.error('--checkpoint is required for Vision-Banana')
    os.chdir(ROOT)
    from uni3r.datasets.scannet_sens import ScannetSens
    from scripts.train_unified_scene import collate
    data = ScannetSens(args.data_root, args.split_file, split=args.split,
                       cache_dir=args.index_dir, label_table=args.label_table,
                       frame_stride=10, frame_gap=20, seed=0)
    manifest = freeze_manifest(data, args)
    manifest_hash = file_hash(args.manifest)
    print('MANIFEST', len(manifest['samples']), 'samples', manifest_hash, flush=True)
    if args.prepare_only:
        return
    world = int(os.environ.get('WORLD_SIZE', '1'))
    rank = int(os.environ.get('RANK', '0'))
    local_rank = int(os.environ.get('LOCAL_RANK', '0'))
    device = torch.device('cuda', local_rank)
    torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group('nccl')
    model_class = VisionBanana if args.backend == 'visionbanana' else Uni3RBaseline
    aligned = False
    if args.backend == 'visionbanana':
        from uni3r.joint_alignment import CONTRACT
        saved = torch.load(args.checkpoint, map_location='cpu', mmap=True)
        aligned = saved.get('conditioning_contract') == CONTRACT
        del saved
        if aligned and not model_class.joint_alignment_readout:
            from scripts.evaluate_joint_alignment import AlignedVisionBanana
            model_class = AlignedVisionBanana
    model = model_class(args, device, rank, world)
    import lpips
    distances = {name: lpips.LPIPS(net=name).to(device).eval().requires_grad_(False) for name in ['vgg', 'alex']}
    sums = {role: {alignment: torch.zeros(6, device=device, dtype=torch.float64) for alignment in ['raw', 'median_aligned']} for role in ['observed', 'target']}
    matrices = {role: torch.zeros(21, 21, device=device, dtype=torch.float64) for role in sums}
    rgb_sum = torch.zeros(4, device=device, dtype=torch.float64)
    counts = torch.zeros(3, device=device, dtype=torch.float64)
    reconstruction = {role: torch.zeros(10, device=device, dtype=torch.float64) for role in RECONSTRUCTION_ROLES}
    totals = [rgb_sum, counts, *matrices.values(), *(value for group in sums.values() for value in group.values()), *reconstruction.values()]
    identity = dict(backend=args.backend, protocol_sha256=SPEC_HASH,
                    manifest_sha256=manifest_hash, world_size=world,
                    evaluator_sha256=file_hash(__file__),
                    metrics_sha256=file_hash(ROOT / 'scripts/unified_eval_metrics.py'),
                    geometry_source_sha256=file_hash(ROOT / 'uni3r/geometry_registration.py'),
                    joint_readout_sha256=file_hash(ROOT / 'uni3r/joint_alignment.py') if aligned else None,
                    aligned_entry_sha256=file_hash(ROOT / 'scripts/evaluate_joint_alignment.py') if aligned else None,
                    reconstruction_protocol_sha256=RECONSTRUCTION_SPEC_HASH,
                    reconstruction_metrics_sha256=file_hash(ROOT / 'scripts/reconstruction_metrics.py'))
    weights = [args.uni3r_checkpoint, args.vae_checkpoint] if args.backend == 'visionbanana' else [args.uni3r_checkpoint, args.lseg_checkpoint]
    if aligned:
        weights.append(args.lseg_checkpoint)
    if args.backend == 'visionbanana':
        weights += [args.checkpoint, *(f'{args.checkpoint}.rank{i}' for i in range(world))]
        weights += [str(p) for p in sorted(Path(args.wan_checkpoint).iterdir()) if p.is_file()]
    identity['weights'] = [dict(path=str(Path(p).resolve()), size=Path(p).stat().st_size,
                                mtime_ns=Path(p).stat().st_mtime_ns) for p in weights]
    start = 0
    if args.progress_dir:
        start, restored = load_progress(args.progress_dir, identity, world, rank)
        if restored is not None:
            if len(restored) != len(totals):
                raise ValueError('Evaluation progress has a different metric layout')
            for target, value in zip(totals, restored):
                target.copy_(target.new_tensor(value))
        print(f'RESUME rank={rank} next_iteration={start}', flush=True)
    samples = manifest['samples']
    if not samples:
        raise ValueError('Empty evaluation manifest')
    # Equal iteration counts are required by FSDP. Padding repeats are not scored.
    started = time.monotonic()
    iterations = math.ceil(len(samples) / world)
    for iteration in range(start, iterations):
        slot = iteration * world + rank
        padding = slot >= len(samples)
        sample = samples[0 if padding else slot]
        batch = collate([data[sample['index']]])
        images = batch['imgs'].to(device)
        intr = batch['intrinsics'].to(device); poses = batch['extrinsics'].to(device)
        with torch.no_grad():
            # Only observed images cross the inference boundary.
            predicted_rgb, predicted_depth, predicted_labels = model.predict(images[:, :2], intr, poses)
        if padding:
            continue
        gt_depth = batch['depth'].to(device); valid = batch['valid_mask'].to(device)
        gt_labels = batch['labelmap'].to(device).long()
        with torch.no_grad():
            scores = rgb_scores(predicted_rgb[:, 2], images[:, 2], distances)
        rgb_sum += scores.sum(0)
        for role, views in [('observed', [0, 1]), ('target', [2])]:
            for view in views:
                for alignment in sums[role]:
                    sums[role][alignment] += depth_sums(predicted_depth[0, view], gt_depth[0, view], valid[0, view], alignment != 'raw')[0]
                matrices[role] += confusion_matrix(predicted_labels[0, view], gt_labels[0, view])
        for role, value in reconstruction_sums(predicted_depth[0], gt_depth[0], valid[0], intr[0], poses[0]).items():
            reconstruction[role] += reconstruction[role].new_tensor(value)
        counts += counts.new_tensor([1, 2, 1])
        if args.dump_dir:
            out = Path(args.dump_dir); out.mkdir(parents=True, exist_ok=True)
            obs_ds = sum(depth_sums(predicted_depth[0, v], gt_depth[0, v], valid[0, v], True)[0] for v in [0, 1])
            tgt_ds = depth_sums(predicted_depth[0, 2], gt_depth[0, 2], valid[0, 2], True)[0]
            obs_cm = sum(confusion_matrix(predicted_labels[0, v], gt_labels[0, v]) for v in [0, 1])
            tgt_cm = confusion_matrix(predicted_labels[0, 2], gt_labels[0, 2])
            torch.save(dict(predicted_rgb=predicted_rgb.cpu(), predicted_depth=predicted_depth.cpu(),
                            predicted_labels=predicted_labels.cpu().to(torch.uint8),
                            gt_rgb=images.cpu(), gt_depth=gt_depth.cpu(),
                            gt_labels=gt_labels.cpu().to(torch.uint8),
                            intrinsics=intr.cpu(), camera_to_world=poses.cpu()),
                       out/f'prediction-{slot:05d}.pt')
            rec = dict(slot=int(slot),
                       rgb=dict(zip(['PSNR','SSIM','LPIPS-VGG','LPIPS-Alex'], [float(x) for x in scores[0]])),
                       depth=dict(observed=depth_result(obs_ds), target=depth_result(tgt_ds)),
                       semantics=dict(observed=semantic_result(obs_cm), target=semantic_result(tgt_cm)))
            (out/f'sample-{slot:05d}.json').write_text(json.dumps(rec, indent=2, allow_nan=False))
        if args.panel_dir and slot < args.max_panels:
            panel(Path(args.panel_dir) / f"{sample['scan']}_sample{sample['index']}.png",
                  images[0, :2], images[0], predicted_rgb[0], predicted_depth[0], predicted_labels[0],
                  gt_depth[0], gt_labels[0], valid[0])
        print(f'PROGRESS rank={rank} sample={slot+1}/{len(samples)} scan={sample["scan"]} '
              f'PSNR={float(scores[0,0]):.3f} LPIPS-VGG={float(scores[0,2]):.4f} LPIPS-Alex={float(scores[0,3]):.4f} '
              f'elapsed_s={time.monotonic()-started:.1f}', flush=True)
        if args.progress_dir and (iteration + 1) % 25 == 0:
            save_progress(args.progress_dir, identity, iteration + 1, rank, totals)
    if args.progress_dir:
        save_progress(args.progress_dir, identity, iterations, rank, totals)
    if world > 1:
        for tensor in totals:
            dist.all_reduce(tensor)
    if rank == 0:
        result = dict(protocol=SPEC, protocol_sha256=SPEC_HASH, manifest=str(Path(args.manifest).resolve()),
                      manifest_sha256=manifest_hash, backend=args.backend,
                      checkpoint=args.checkpoint if args.backend == 'visionbanana' else args.uni3r_checkpoint,
                      global_step=getattr(model, 'global_step', None),
                      samples=int(counts[0]), observed_views=int(counts[1]), target_views=int(counts[2]),
                      pretrained_training_scene_overlap='unknown for official Uni3R; same test manifest does not establish disjointness')
        result['target_rgb'] = {name: float(value / counts[2]) for name, value in zip(['PSNR', 'SSIM', 'LPIPS-VGG', 'LPIPS-Alex'], rgb_sum)}
        for role in sums:
            result[role] = dict(geometry={alignment: depth_result(value) for alignment, value in sums[role].items()}, semantics=semantic_result(matrices[role]))
        result['geometry_reporting'] = dict(primary_depth='raw metric depth after inference registration',
            auxiliary_depth='median_aligned: per-view GT fit; relative-shape diagnostic only',
            reconstruction_scale='same metric depth and supplied K/c2w; no additional GT fitting')
        if aligned:
            from uni3r.joint_alignment import GEOMETRY_CONTRACT
            result.update(semantic_readout='generated_RGB_nearest_palette21', conditioning_contract=CONTRACT,
                geometry_contract=GEOMETRY_CONTRACT,
                geometry_conditioning_contract=model.flow.geometry_source_contract)
        result['reconstruction'] = dict(protocol=RECONSTRUCTION_SPEC,
            protocol_sha256=RECONSTRUCTION_SPEC_HASH,
            **{role: reconstruction_result(value) for role, value in reconstruction.items()})
        atomic_json(args.output, result)
        print('SAVED', str(Path(args.output).resolve()), flush=True)
    if world > 1:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
