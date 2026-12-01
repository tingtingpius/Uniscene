"""Official Gen3R on the frozen RGB/depth protocol; no semantic metrics."""
import argparse
import inspect
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from scipy.spatial.transform import Rotation, Slerp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.evaluate_unified_models import file_hash, freeze_manifest, load_progress, save_progress, panel
from scripts.unified_eval_metrics import SPEC, SPEC_HASH, atomic_json, depth_sums, depth_result, rgb_scores, world_to_camera
from scripts.reconstruction_metrics import (
    SPEC as RECONSTRUCTION_SPEC, SPEC_HASH as RECONSTRUCTION_SPEC_HASH,
    ROLES as RECONSTRUCTION_ROLES, reconstruction_sums, reconstruction_result,
)


def camera_sequence(intr, poses, frames, resolution):
    """Only the three known/requested cameras; intermediate cameras are interpolated."""
    assert intr.shape[0] == poses.shape[0] == 1
    assert intr.shape[1] == poses.shape[1] == 3 and frames >= 5 and frames % 4 == 1
    mid = (frames - 1) // 2
    knots = np.array([0, mid, frames - 1])
    ordered = poses[0, [0, 2, 1]].float().cpu().numpy()
    times = np.arange(frames)
    camera = np.repeat(np.eye(4, dtype=np.float32)[None], frames, 0)
    camera[:, :3, :3] = Slerp(knots, Rotation.from_matrix(ordered[:, :3, :3]))(times).as_matrix()
    for axis in range(3):
        camera[:, axis, 3] = np.interp(times, knots, ordered[:, axis, 3])
    camera[knots] = ordered
    ordered_k = intr[0, [0, 2, 1]].float().cpu().numpy()
    k = np.stack([np.interp(times, knots, ordered_k[:, i, j]) for i in range(3) for j in range(3)], -1).reshape(frames, 3, 3)
    factor = resolution / SPEC['resolution'][0]
    k[:, :2] *= factor
    # Gen3R compute_rays uses pixel index + 0.5; our camera matrices use integer centers.
    k[:, 0, 2] += .5 * factor
    k[:, 1, 2] += .5 * factor
    return torch.from_numpy(camera).to(poses.device), torch.from_numpy(k).to(device=intr.device, dtype=torch.float32)


def register_observed(points, predicted_w2c, given_c2w):
    """Same observed-camera gauge as Uni3R; no target fitting or GT depth."""
    b, v = predicted_w2c.shape[:2]
    bottom = predicted_w2c.new_tensor([0, 0, 0, 1]).expand(b, v, 1, 4)
    w2c = torch.cat((predicted_w2c.float(), bottom.float()), -2)
    c2w = torch.linalg.inv(w2c)
    baseline = (c2w[:, 1, :3, 3] - c2w[:, 0, :3, 3]).norm(dim=-1)
    known = (given_c2w[:, 1, :3, 3] - given_c2w[:, 0, :3, 3]).norm(dim=-1)
    good = torch.isfinite(baseline) & torch.isfinite(known) & (baseline >= 1e-8) & (known >= 1e-8)
    scale = torch.where(good, known / baseline.clamp_min(1e-8), torch.ones_like(baseline))
    rotation = given_c2w[:, 0, :3, :3].float() @ w2c[:, 0, :3, :3]
    translation = given_c2w[:, 0, :3, 3].float() + scale[:, None] * (given_c2w[:, 0, :3, :3].float() @ w2c[:, 0, :3, 3:4])[:, :, 0]
    aligned = scale[:, None, None, None, None] * torch.einsum('bij,bvhwj->bvhwi', rotation, points.float())
    return aligned + translation[:, None, None, None], scale


class Gen3R:
    def __init__(self, args, device):
        sys.path.insert(0, args.source)
        from gen3r.pipeline import Gen3RPipeline
        status = json.loads((Path(args.checkpoint) / 'download_status.json').read_text())
        if status['state'] != 'complete':
            raise ValueError('Gen3R official weights have not finished downloading and verification')
        self.device, self.args = device, args
        # Load on CPU. The UMT5 text encoder is ~11 GB in bf16 but the prompt is
        # fixed across all samples, so we encode it once on CPU and keep the
        # text encoder off the GPU, leaving room for the transformer and geometry.
        self.pipe = Gen3RPipeline.from_pretrained(args.checkpoint, torch_dtype=torch.bfloat16, local_files_only=True)
        if self.pipe.vggt is None:
            raise ValueError('Official VGGT component failed to load')
        self.pipe.set_progress_bar_config(disable=True)
        # Move only the text encoder to the GPU, encode the fixed prompt once,
        # then return it to CPU. This keeps the ~11 GB encoder off the GPU while
        # avoiding a slow CPU forward on the overloaded host.
        self.pipe.text_encoder.to(device)
        with torch.no_grad():
            prompt_embeds, negative_embeds = self.pipe.encode_prompt(
                args.prompt, 'bad detailed', do_classifier_free_guidance=True,
                num_videos_per_prompt=1, device=device, dtype=torch.bfloat16)
        self.prompt_embeds = [item.to(device) for item in prompt_embeds]
        self.negative_embeds = [item.to(device) for item in negative_embeds]
        self.pipe.text_encoder.to('cpu')
        torch.cuda.empty_cache()
        # Cache the fixed embeddings and short-circuit the pipeline's encode_prompt
        # so the text encoder is never reloaded onto the GPU; callers still pass
        # the prompt strings (used for check_inputs and batch size only).
        self.pipe.encode_prompt = lambda *a, **k: (self.prompt_embeds, self.negative_embeds)
        # Now move the geometry and denoising components; peak ~14 GB.
        for name in ['transformer', 'vggt', 'clip_image_encoder', 'wan_vae', 'geo_adapter']:
            module = getattr(self.pipe, name, None)
            if module is not None:
                module.to(device)
        self.pipe.to(torch.bfloat16)

    @torch.no_grad()
    def predict(self, observed, intr, poses):
        from gen3r.utils.data_utils import compute_rays, preprocess_poses
        assert observed.shape[:2] == (1, 2)
        frames, resolution = self.args.num_frames, 560
        camera, k = camera_sequence(intr, poses, frames, resolution)
        camera = preprocess_poses(camera)  # Match official infer.py: first observation is the identity.
        origin, direction = compute_rays(camera, k, h=resolution, w=resolution, device=self.device)
        control = torch.cat((torch.cross(origin, direction, dim=1), direction), 1)[None].to(torch.bfloat16)
        images = F.interpolate((observed[0].float() + 1) / 2, (resolution, resolution), mode='bilinear', align_corners=False, antialias=True)[None].to(torch.bfloat16)
        # Official VAE conditioning samples its posterior using the global RNG.
        torch.manual_seed(SPEC['generation_seed']); torch.cuda.manual_seed_all(SPEC['generation_seed'])
        result = self.pipe(prompt=self.args.prompt, negative_prompt='bad detailed',
                           control_cameras=control,
                           control_images=images, num_frames=frames, height=resolution, width=resolution,
                           num_inference_steps=self.args.inference_steps, guidance_scale=5,
                           generator=torch.Generator(device=self.device).manual_seed(SPEC['generation_seed']),
                           return_dict=True, min_max_depth_mask=False)
        take = [0, frames - 1, (frames - 1) // 2]
        rgb = result.rgbs[:, take].float().permute(0, 1, 4, 2, 3)
        rgb = F.interpolate(rgb.flatten(0, 1), SPEC['resolution'], mode='bilinear', align_corners=False, antialias=True).reshape(1, 3, 3, *SPEC['resolution']) * 2 - 1
        points, scale = register_observed(result.point_maps[:, take], result.cameras[0][:, take], poses)
        points = F.interpolate(points.permute(0, 1, 4, 2, 3).flatten(0, 1), SPEC['resolution'], mode='bilinear', align_corners=False).reshape(1, 3, 3, *SPEC['resolution']).permute(0, 1, 3, 4, 2)
        return rgb, world_to_camera(points, poses)[..., 2], float(scale[0])


def self_test():
    poses = torch.eye(4).repeat(1, 3, 1, 1)
    poses[0, 1, 0, 3] = 2; poses[0, 2, 0, 3] = 1
    intr = torch.eye(3).repeat(1, 3, 1, 1)
    intr[..., 0, 0] = intr[..., 1, 1] = 200
    intr[..., 0, 2] = intr[..., 1, 2] = 128
    camera, k = camera_sequence(intr, poses, 49, 560)
    assert torch.allclose(camera[[0, 48, 24]], poses[0])
    assert torch.allclose(camera[12, :3, 3], torch.tensor([.5, 0., 0.]))
    assert torch.allclose(k[:, 0, 2], torch.full((49,), (128 + .5) * 560 / 256))
    predicted = poses.clone(); predicted[..., :3, 3] /= 2
    points = torch.ones(1, 3, 2, 2, 3)
    aligned, scale = register_observed(points, torch.linalg.inv(predicted)[..., :3, :], poses)
    assert float(scale[0]) == 2 and torch.allclose(aligned, points * 2)
    changed = poses.clone(); changed[0, 2, :3, 3] += 99
    other, _ = register_observed(points, torch.linalg.inv(predicted)[..., :3, :], changed)
    assert torch.equal(other, aligned), 'Target must not determine registration'
    assert list(inspect.signature(Gen3R.predict).parameters) == ['self', 'observed', 'intr', 'poses']
    assert SPEC['inference_steps'] == 20 and SPEC['depth_thresholds'] == [1.03, 1.25]
    print('PASS: exact requested cameras, pixel convention, observed-only scale registration, prediction boundary, frozen metrics')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--source', default='external/Gen3R')
    ap.add_argument('--checkpoint', default='checkpoints/Gen3R')
    ap.add_argument('--manifest', default='configs/evaluation_unified_v1.json')
    ap.add_argument('--num-scenes', type=int, default=0)
    ap.add_argument('--split', default='test', choices=['test', 'val'])
    ap.add_argument('--split-file', default='configs/scannet_full_split.json')
    ap.add_argument('--data-root', default='data/scannet/scans')
    ap.add_argument('--index-dir', default='cache/sens_index_full')
    ap.add_argument('--label-table', default='configs/scannetv2-labels.combined.tsv')
    ap.add_argument('--num-frames', type=int, default=49)
    ap.add_argument('--inference-steps', type=int, default=SPEC['inference_steps'])
    ap.add_argument('--prompt', default='A realistic indoor scene.')
    ap.add_argument('--output', default='')
    ap.add_argument('--panel-dir', default='')
    ap.add_argument('--max-panels', type=int, default=16)
    ap.add_argument('--progress-dir', default='')
    ap.add_argument('--slots', default='', help='comma-separated slot indices; overrides rank sharding')
    ap.add_argument('--self-test', action='store_true')
    ap.add_argument('--prepare-only', action='store_true')
    ap.add_argument('--dump-dir', default='')
    args = ap.parse_args()
    if args.self_test: self_test(); return
    if args.num_frames < 5 or args.num_frames % 4 != 1 or args.inference_steps < 1:
        ap.error('Gen3R needs 4k+1 frames >=5 and positive sampling steps')
    if args.num_scenes < 0 or args.max_panels < 0: ap.error('Counts must be nonnegative')
    if not args.prepare_only and not args.output: ap.error('--output is required')
    os.chdir(ROOT)
    from uni3r.datasets.scannet_sens import ScannetSens
    data = ScannetSens(args.data_root, args.split_file, split=args.split, cache_dir=args.index_dir,
                       label_table=args.label_table, frame_stride=10, frame_gap=20, seed=0)
    # External frozen manifest (e.g. five-method benchmark71): load directly and
    # validate each sample against this dataset instead of rebuilding it.
    manifest = json.loads(Path(args.manifest).read_text(encoding='utf-8'))
    for entry in manifest['samples']:
        scan_index, frames = data.frame_ids(int(entry['index']), epoch=0)
        if data.scans[scan_index]['scene'] != entry['scan'] or list(map(int, frames)) != list(map(int, entry['frames'])):
            raise ValueError('External manifest sample does not match this dataset')
    print('MANIFEST', len(manifest['samples']), file_hash(args.manifest), flush=True)
    if args.prepare_only: return
    if not manifest['samples']: raise ValueError('Empty manifest')
    rank, world = int(os.environ.get('RANK', 0)), int(os.environ.get('WORLD_SIZE', 1))
    device = torch.device('cuda', int(os.environ.get('LOCAL_RANK', 0)))
    torch.cuda.set_device(device)
    if world > 1: dist.init_process_group('nccl')
    model = Gen3R(args, device)
    import lpips
    distances = {name: lpips.LPIPS(net=name).to(device).eval().requires_grad_(False) for name in ['vgg', 'alex']}
    sums = {role: {alignment: torch.zeros(6, device=device, dtype=torch.float64) for alignment in ['raw', 'median_aligned']} for role in ['observed', 'target']}
    rgb_sum = torch.zeros(4, device=device, dtype=torch.float64)
    counts = torch.zeros(3, device=device, dtype=torch.float64)
    scales = torch.zeros(2, device=device, dtype=torch.float64)
    reconstruction = {role: torch.zeros(10, device=device, dtype=torch.float64) for role in RECONSTRUCTION_ROLES}
    totals = [rgb_sum, counts, scales, *(value for group in sums.values() for value in group.values()), *reconstruction.values()]
    inference = dict(native_resolution=[560, 560], frames=args.num_frames, scored_frames=[0, args.num_frames-1, (args.num_frames-1)//2],
                     steps=args.inference_steps, seed=SPEC['generation_seed'], guidance_scale=5, negative_prompt='bad detailed', prompt=args.prompt,
                     registration='first observed camera + observed baseline scale; no target fitting', depth_readout='registered world point map transformed into requested camera',
                     resampling='RGB bilinear antialias; XYZ bilinear; align_corners=False')
    identity = dict(backend='gen3r', protocol_sha256=SPEC_HASH, manifest_sha256=file_hash(args.manifest), world_size=world,
                    evaluator_sha256=file_hash(__file__), metrics_sha256=file_hash(ROOT/'scripts/unified_eval_metrics.py'), inference=inference,
                    reconstruction_protocol_sha256=RECONSTRUCTION_SPEC_HASH,
                    reconstruction_metrics_sha256=file_hash(ROOT/'scripts/reconstruction_metrics.py'),
                    source=json.loads((Path(args.source)/'SOURCE_REVISION.json').read_text()),
                    weights=json.loads((Path(args.checkpoint)/'download_status.json').read_text()))
    start = 0
    if args.progress_dir:
        start, restored = load_progress(args.progress_dir, identity, world, rank)
        if restored is not None:
            if len(restored) != len(totals):
                raise ValueError('Evaluation progress has a different metric layout')
            for target, value in zip(totals, restored): target.copy_(target.new_tensor(value))
    samples = manifest['samples']; iterations = math.ceil(len(samples)/world); started = time.monotonic()
    if args.slots:
        slot_list = [int(s) for s in args.slots.split(',') if s != '']
    else:
        slot_list = [iteration*world+rank for iteration in range(start, iterations)]
    for slot in slot_list:
        if slot >= len(samples): continue
        item = data[samples[slot]['index']]
        batch = {k: torch.as_tensor(item[k]).unsqueeze(0).to(device) for k in ['imgs', 'intrinsics', 'extrinsics', 'depth', 'valid_mask', 'labelmap']}
        with torch.no_grad():
            rgb, depth, scale = model.predict(batch['imgs'][:, :2], batch['intrinsics'], batch['extrinsics'])
            scores = rgb_scores(rgb[:, 2], batch['imgs'][:, 2], distances)
        rgb_sum += scores.sum(0); scales += scales.new_tensor([scale, 1]); counts += counts.new_tensor([1, 2, 1])
        for role, views in [('observed', [0, 1]), ('target', [2])]:
            for view in views:
                for alignment in sums[role]:
                    sums[role][alignment] += depth_sums(depth[0, view], batch['depth'][0, view], batch['valid_mask'][0, view], alignment != 'raw')[0]
        for role, value in reconstruction_sums(depth[0], batch['depth'][0], batch['valid_mask'][0], batch['intrinsics'][0], batch['extrinsics'][0]).items():
            reconstruction[role] += reconstruction[role].new_tensor(value)
        if args.dump_dir:
            out = Path(args.dump_dir); out.mkdir(parents=True, exist_ok=True)
            obs_ds = sum(depth_sums(depth[0, view], batch['depth'][0, view], batch['valid_mask'][0, view], True)[0] for view in [0, 1])
            tgt_ds = depth_sums(depth[0, 2], batch['depth'][0, 2], batch['valid_mask'][0, 2], True)[0]
            torch.save(dict(predicted_rgb=rgb.cpu(), predicted_depth=depth.cpu(),
                            gt_rgb=batch['imgs'].cpu(), gt_depth=batch['depth'].cpu(),
                            gt_labels=batch['labelmap'].cpu().to(torch.uint8),
                            intrinsics=batch['intrinsics'].cpu(),
                            camera_to_world=batch['extrinsics'].cpu()),
                       out/f'prediction-{slot:05d}.pt')
            rec = dict(slot=int(slot),
                       rgb=dict(zip(['PSNR','SSIM','LPIPS-VGG','LPIPS-Alex'], [float(x) for x in scores[0]])),
                       depth=dict(observed=depth_result(obs_ds), target=depth_result(tgt_ds)))
            (out/f'sample-{slot:05d}.json').write_text(json.dumps(rec, indent=2, allow_nan=False))
        if args.panel_dir and slot < args.max_panels:
            from PIL import Image
            path = Path(args.panel_dir)/f"{samples[slot]['scan']}_sample{samples[slot]['index']}.png"
            panel(path, batch['imgs'][0, :2], batch['imgs'][0], rgb[0], depth[0], torch.zeros_like(batch['labelmap'][0]),
                  batch['depth'][0], batch['labelmap'][0].long(), batch['valid_mask'][0])
            with Image.open(path) as image: cropped = image.crop((0, 0, 4*256, image.height))
            cropped.save(path)
        print(f'PROGRESS rank={rank} sample={slot+1}/{len(samples)} PSNR={float(scores[0,0]):.3f} scale={scale:.4f} elapsed_s={time.monotonic()-started:.1f}', flush=True)
        if args.progress_dir and (iteration+1)%25 == 0: save_progress(args.progress_dir, identity, iteration+1, rank, totals)
    if args.progress_dir: save_progress(args.progress_dir, identity, iterations, rank, totals)
    if world > 1:
        for tensor in totals: dist.all_reduce(tensor)
    if rank == 0:
        result = dict(protocol=SPEC, protocol_sha256=SPEC_HASH, manifest=str(Path(args.manifest).resolve()), manifest_sha256=identity['manifest_sha256'],
                      backend='gen3r', checkpoint=args.checkpoint, samples=int(counts[0]), observed_views=int(counts[1]), target_views=int(counts[2]),
                      evaluated_tasks=['rgb', 'geometry'], semantics='not supported; not evaluated', inference=inference, source=identity['source'],
                      sampling_matches_frozen_protocol=args.inference_steps == SPEC['inference_steps'],
                      weights_revision=identity['weights']['revision'], observed_registration_mean_scale=float(scales[0]/scales[1]),
                      pretraining_test_scene_overlap='unverified',
                      target_rgb={name:float(value/counts[2]) for name,value in zip(['PSNR','SSIM','LPIPS-VGG','LPIPS-Alex'],rgb_sum)})
        for role in sums: result[role] = dict(geometry={alignment:depth_result(value) for alignment,value in sums[role].items()})
        result['geometry_reporting'] = dict(primary_depth='raw metric depth after inference registration',
            auxiliary_depth='median_aligned: per-view GT fit; relative-shape diagnostic only',
            reconstruction_scale='same metric depth and supplied K/c2w; no additional GT fitting')
        result['reconstruction'] = dict(protocol=RECONSTRUCTION_SPEC,
            protocol_sha256=RECONSTRUCTION_SPEC_HASH,
            **{role: reconstruction_result(value) for role, value in reconstruction.items()})
        atomic_json(args.output,result); print('SAVED',args.output,flush=True)
    if world > 1: dist.destroy_process_group()


if __name__ == '__main__': main()
