"""Distributional and cross-modal evaluation for generated A|G|S views."""

import argparse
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

from scripts.evaluate_unified_scene import camera_depth, rotation_6d_to_matrix
from scripts.train_asg_wan import (collate, dataset, load_local_trainable_state,
                                   make_dit)
from uni3r.asg_latent import ASGConfig, JointASGDecoder, vae_decode_views
from uni3r.configs import WanConfig
from uni3r.generation_metrics import (cosine_diversity, edge_consistency,
                                      frechet_distance, generated_geometry_stats,
                                      polynomial_kid)
from uni3r.lseg import LSegFeatureExtractor
from uni3r.wan_diffusion import WanFlowMatching


def clip_features(lseg, images):
    b, v = images.shape[:2]
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        value = lseg.extract_features(images.reshape(b * v, *images.shape[2:]))
    return F.normalize(value.float().mean((-1, -2)), dim=1).cpu().numpy()


def predicted_depth(output):
    camera = output['camera'].float()
    c2w = torch.eye(4, device=camera.device).expand(*camera.shape[:2], 4, 4).clone()
    c2w[..., :3, :3] = rotation_6d_to_matrix(camera[..., :6])
    c2w[..., :3, 3] = camera[..., 6:9]
    return camera_depth(output['xyz'].float(), c2w)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--num-scenes', type=int, default=64)
    parser.add_argument('--sampling-steps', type=int, default=50)
    parser.add_argument('--output', default='')
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    dist.init_process_group('nccl')
    rank, world = dist.get_rank(), dist.get_world_size()
    local_rank = int(os.environ['LOCAL_RANK'])
    device = torch.device('cuda', local_rank); torch.cuda.set_device(device)

    checkpoint = torch.load(args.checkpoint, map_location='cpu')
    if checkpoint.get('architecture') != 'A|G|S-joint-decoder-wan1.3B':
        raise ValueError('checkpoint is not a joint-decoder A|G|S 1.3B model')
    if checkpoint['world_size'] != world:
        raise ValueError(f"evaluation needs {checkpoint['world_size']} GPUs")
    train_args = argparse.Namespace(**checkpoint['config'])
    decoder = JointASGDecoder(ASGConfig()).to(device).eval()
    decoder.load_state_dict(checkpoint['decoder'])
    lseg = LSegFeatureExtractor.from_pretrained(
        train_args.lseg_ckpt, half_res=True).requires_grad_(False).eval()
    lseg.to(device=device, dtype=torch.bfloat16)

    cfg = WanConfig(model_size='1.3B', ckpt_dir_1_3b=train_args.wan_ckpt,
                    vae_ckpt=train_args.vae_ckpt, latent_c=16,
                    latent_grid_g=32, wan_latent_grid=32, skip_t5=True,
                    lora_rank=train_args.lora_rank,
                    lora_alpha=train_args.lora_alpha)
    dit = make_dit(train_args, cfg, rank, device).eval()
    shard = torch.load(f'{args.checkpoint}.rank{rank}', map_location='cpu')
    load_local_trainable_state(dit, shard['dit'])
    flow = WanFlowMatching(cfg, dit=dit)
    flow.vae.model.to(device); flow.vae.device = device
    flow.vae.mean = flow.vae.mean.to(device); flow.vae.std = flow.vae.std.to(device)
    flow.vae.scale = [flow.vae.mean, 1 / flow.vae.std]

    test = dataset(train_args, 'test')
    indices = list(range(rank, min(len(test), args.num_scenes), world))
    real_loader = DataLoader(Subset(test, indices), batch_size=1, shuffle=False,
                             num_workers=train_args.workers, collate_fn=collate)
    real_features = []
    for batch in real_loader:
        real_features.append(clip_features(
            lseg, batch['imgs'].to(device, non_blocking=True)))

    count = math.ceil(args.num_scenes / world)
    fake_features, rgb_depth_edges, depth_instance_edges = [], [], []
    totals = dict(finite_xyz_fraction=0., valid_depth_fraction=0.,
                  positive_scale_fraction=0., mean_opacity=0.,
                  semantic_entropy=0., instance_boundary_density=0., samples=0.)
    class_hist = torch.zeros(21, device=device, dtype=torch.float64)
    for i in range(count):
        z = flow.sample_asg([''], steps=args.sampling_steps,
                            seed=args.seed + rank + i * world,
                            S=3, guide_scale=1.)
        with torch.no_grad():
            output = decoder(z)
            rgb = vae_decode_views(flow.vae, output['appearance_latent'])
            depth = predicted_depth(output)
            fake_features.append(clip_features(lseg, rgb))
            rgb_small = F.interpolate(rgb.flatten(0, 1), (32, 32),
                                      mode='bilinear', align_corners=False)
            rgb_small = rgb_small.reshape(1, 3, 3, 32, 32)
            rgb_depth_edges.append(edge_consistency(rgb_small, depth[:, :, None]))
            depth_instance_edges.append(edge_consistency(
                depth[:, :, None], output['instance_rgb']))
            stats = generated_geometry_stats(output, depth)
            for key, value in stats.items(): totals[key] += value
            prob = output['semantic_logits'].softmax(2)
            totals['semantic_entropy'] += float(
                -(prob * prob.clamp_min(1e-8).log()).sum(2).mean())
            instance_edge = (output['instance_rgb'][..., 1:] -
                             output['instance_rgb'][..., :-1]).abs().mean()
            totals['instance_boundary_density'] += float(instance_edge)
            class_hist += torch.bincount(prob.argmax(2).flatten(), minlength=21)
            totals['samples'] += 1

    values = torch.tensor(list(totals.values()), device=device, dtype=torch.float64)
    dist.all_reduce(values); dist.all_reduce(class_hist)
    totals = dict(zip(totals, values.tolist()))
    gathered_real, gathered_fake = [None] * world, [None] * world
    gathered_e1, gathered_e2 = [None] * world, [None] * world
    dist.all_gather_object(gathered_real, np.concatenate(real_features))
    dist.all_gather_object(gathered_fake, np.concatenate(fake_features))
    dist.all_gather_object(gathered_e1, rgb_depth_edges)
    dist.all_gather_object(gathered_e2, depth_instance_edges)
    dist.destroy_process_group()
    if rank:
        return

    real = np.concatenate(gathered_real)[:args.num_scenes * 3]
    fake = np.concatenate(gathered_fake)[:args.num_scenes * 3]
    n = totals.pop('samples')
    result = dict(
        checkpoint=os.path.abspath(args.checkpoint),
        global_step=checkpoint.get('global_step'),
        generation_mode='unconditional',
        generated_scenes=int(n), generated_views=int(len(fake)),
        generated_view_quality=dict(
            clip_frechet_distance=frechet_distance(real, fake),
            clip_kid=polynomial_kid(real, fake),
            clip_diversity=cosine_diversity(fake),
            real_clip_diversity=cosine_diversity(real)),
        generated_geometry={key: value / n for key, value in totals.items()
                            if key in ('finite_xyz_fraction', 'valid_depth_fraction',
                                       'positive_scale_fraction', 'mean_opacity')},
        generated_semantics=dict(
            entropy=totals['semantic_entropy'] / n,
            class_coverage=int((class_hist[1:] > 0).sum()),
            instance_boundary_density=totals['instance_boundary_density'] / n),
        cross_modal_consistency=dict(
            rgb_depth_edge_cosine=float(np.mean(sum(gathered_e1, []))),
            depth_instance_edge_cosine=float(np.mean(sum(gathered_e2, [])))),
        paired_view_metrics=None,
        paired_view_metrics_reason=(
            'PSNR/SSIM/LPIPS require a generated view paired with a specific '
            'ground-truth target; this checkpoint generates unconditionally.'))
    output = args.output or os.path.join(os.path.dirname(args.checkpoint),
                                         'generation-evaluation.json')
    with open(output + '.tmp', 'w') as f:
        json.dump(result, f, indent=2)
    os.replace(output + '.tmp', output)
    print(json.dumps(result, indent=2))
    print('saved', output)


if __name__ == '__main__':
    main()
