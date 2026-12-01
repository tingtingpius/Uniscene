"""Train a joint A|G|S decoder with a sharded Wan-2.1 1.3B DiT."""

import argparse
from contextlib import nullcontext
from functools import partial
import json
import math
import os
import random
import sys

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.distributed.fsdp import (FullyShardedDataParallel as FSDP,
                                    BackwardPrefetch, MixedPrecision,
                                    ShardingStrategy)
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    CheckpointImpl, apply_activation_checkpointing, checkpoint_wrapper)
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.evaluate_unified_scene import camera_depth, depth_totals
from scripts.train_unified_scene import (EpochBatches, collate, resize_targets,
                                         rotation_6d, world_points)
from uni3r.asg_latent import (ASGConfig, GeometryAdapter, JointASGDecoder,
                              SemanticAdapter, instance_ids_to_rgb,
                              latent_alignment_loss, pack_asg, vae_encode_views)
from uni3r.configs import WanConfig
from uni3r.datasets.scannet_sens import ScannetSens, atomic_json
from uni3r.lseg import LSegFeatureExtractor
from uni3r.scene_encoder import load_scene_encoder
from uni3r.wan_diffusion import (WanFlowMatching, freeze_non_lora, inject_lora,
                                 load_pretrained_wan)
from uni3r.utils.path_manager import init_all_submodules

init_all_submodules()
from wan.modules.model import (WanAttentionBlock, CameraConditionEncoder,
                               rope_params)


def args_parser():
    p = argparse.ArgumentParser()
    p.add_argument('--data-root', default='data/scannet')
    p.add_argument('--split-file', default='configs/scannet_full_split.json')
    p.add_argument('--index-dir', default='data/sens_index')
    p.add_argument('--label-table', default='configs/scannetv2-labels.combined.tsv')
    p.add_argument('--encoder-ckpt', default='checkpoints/pretrained_models/arbitrary_views.pth')
    p.add_argument('--lseg-ckpt', default='checkpoints/pretrained_models/demo_e200.ckpt')
    p.add_argument('--wan-ckpt', default='checkpoints/wan/Wan2.1-T2V-1.3B')
    p.add_argument('--vae-ckpt', default='checkpoints/wan/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth')
    p.add_argument('--output-dir', default='checkpoints/asg_wan1_3b_joint')
    p.add_argument('--resume', default='')
    p.add_argument('--epochs', type=int, default=60)
    p.add_argument('--batch-size', type=int, default=1)
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--trios-per-scene', type=int, default=4)
    p.add_argument('--frame-stride', type=int, default=10)
    p.add_argument('--frame-gap', type=int, default=20)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--log-every', type=int, default=20)
    p.add_argument('--latest-every', type=int, default=500)
    p.add_argument('--min-epochs', type=int, default=20)
    p.add_argument('--val-every', type=int, default=5)
    p.add_argument('--lr-patience', type=int, default=2)
    p.add_argument('--early-stop-patience', type=int, default=4)
    p.add_argument('--min-delta', type=float, default=.005)
    p.add_argument('--flow-weight', type=float, default=1.)
    p.add_argument('--appearance-weight', type=float, default=1.)
    p.add_argument('--geometry-weight', type=float, default=1.)
    p.add_argument('--semantic-weight', type=float, default=1.)
    p.add_argument('--feature-weight', type=float, default=.2)
    p.add_argument('--lora-rank', type=int, default=32)
    p.add_argument('--lora-alpha', type=int, default=64)
    return p.parse_args()


def dataset(args, split):
    return ScannetSens(args.data_root, args.split_file, split=split,
                       cache_dir=args.index_dir, label_table=args.label_table,
                       frame_stride=args.frame_stride, frame_gap=args.frame_gap,
                       seed=args.seed)


def frozen_features(scene_encoder, lseg, images, intrinsics):
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        scene = scene_encoder(images, intrinsics).float()
        b, v = images.shape[:2]
        clip = lseg.extract_features(images.reshape(b * v, *images.shape[2:]))
        clip = clip.reshape(b, v, *clip.shape[1:]).float()
    return scene, clip


def branch_losses(output, scene, clip, appearance_target, batch):
    size = output['xyz'].shape[-2:]
    _, depth, labels, valid = resize_targets(batch, size)
    points = world_points(depth, batch['intrinsics'], batch['extrinsics'],
                          batch['imgs'].shape[-2:])
    mask = valid[:, :, None]
    geometry = (F.smooth_l1_loss(output['xyz'], points, reduction='none') * mask).sum() \
        / (mask.sum().clamp_min(1) * 3)
    feature_target = F.adaptive_avg_pool2d(
        scene.flatten(0, 1), size).reshape_as(output['scene_features'])
    scene_recon = F.smooth_l1_loss(output['scene_features'], feature_target)
    clip_target = F.adaptive_avg_pool2d(clip.flatten(0, 1), size).reshape_as(
        output['semantic_features'])
    semantic_feature = F.smooth_l1_loss(output['semantic_features'], clip_target)
    semantic = F.cross_entropy(output['semantic_logits'].flatten(0, 1),
                               labels.flatten(0, 1), ignore_index=0)
    instances = F.interpolate(
        batch['instance_map'].flatten(0, 1)[:, None].float(), size,
        mode='nearest').long()[:, 0]
    instance_target = instance_ids_to_rgb(instances).permute(0, 3, 1, 2)
    instance = F.l1_loss(output['instance_rgb'].flatten(0, 1), instance_target)
    camera_target = torch.cat((rotation_6d(batch['extrinsics'][..., :3, :3]),
                               batch['extrinsics'][..., :3, 3]), dim=-1)
    camera = F.smooth_l1_loss(output['camera'], camera_target)
    opacity = F.binary_cross_entropy_with_logits(output['opacity_logits'], mask.float())
    appearance = F.smooth_l1_loss(output['appearance_latent'], appearance_target)
    return dict(appearance=appearance, geometry=geometry, scene_feature=scene_recon,
                semantic_feature=semantic_feature, semantic=semantic,
                instance=instance,
                camera=camera, opacity=opacity)


def make_dit(args, cfg, rank, device):
    if rank == 0:
        dit = load_pretrained_wan(cfg, args.wan_ckpt, reinit_head=False,
                                  master_fp32=True)
    else:
        with torch.device('meta'):
            dit = load_pretrained_wan(cfg, args.wan_ckpt, load_weights=False,
                                      reinit_head=False, master_fp32=True)
    # RoPE frequencies are a plain (non-registered) tensor; a meta build leaves
    # them meta on EVERY rank -> recompute real on all ranks.
    d = dit.dim // dit.num_heads
    dit.freqs = torch.cat((
        rope_params(1024, d - 4 * (d // 6)),
        rope_params(1024, 2 * (d // 6)),
        rope_params(1024, 2 * (d // 6)),
    ), dim=1)
    inject_lora(dit, args.lora_rank, args.lora_alpha)
    freeze_non_lora(dit)
    # Give CameraConditionEncoder its OWN FSDP unit. It is FP32 and lives at
    # the WanModel root; folding it into the root flat param (which is all bf16)
    # makes a mixed-dtype unit whose all-gather/unshard SIGSEGV'd (torch 2.1 +
    # use_orig_params). Its own unit is uniformly fp32; the root stays bf16.
    # (Block units already mix fp32 LoRA + bf16 base and are proven fine.)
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
        device_id=device, sync_module_states=True, use_orig_params=True,
        limit_all_gathers=True,
        # Backward prefetch (BACKWARD_POST) triggers a background unshard in the
        # post-backward hook; that path crashed with "SystemError: unknown
        # opcode" at storage resize (FSDP + activation checkpointing). Disable
        # prefetch for robust, synchronous reshards during backward.
        backward_prefetch=None,
        forward_prefetch=False, param_init_fn=materialize)
    if os.environ.get("VB_NO_CKPT", "0") != "1":
        impl = (CheckpointImpl.NO_REENTRANT
                if os.environ.get("VB_CKPT_IMPL", "reentrant") == "non_reentrant"
                else CheckpointImpl.REENTRANT)
        wrapper = partial(checkpoint_wrapper, checkpoint_impl=impl)
        apply_activation_checkpointing(
            sharded, checkpoint_wrapper_fn=wrapper,
            check_fn=lambda m: isinstance(m, WanAttentionBlock))
    return sharded


def local_trainable_state(module):
    return {n: p.detach().cpu().clone() for n, p in module.named_parameters()
            if p.requires_grad}


def load_local_trainable_state(module, state):
    params = dict(module.named_parameters())
    missing = set(params).intersection(state) - set(params)
    if missing:
        raise RuntimeError(f'missing local parameters: {sorted(missing)[:3]}')
    with torch.no_grad():
        for name, value in state.items():
            if name not in params:
                continue
            tgt = params[name]
            if value.numel() == 0:
                continue
            value = value.to(tgt.device)
            if value.shape != tgt.shape and value.numel() == tgt.numel():
                value = value.reshape(tgt.shape)
            tgt.copy_(value)


def rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(),
                torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state())


def restore_rng(state):
    random.setstate(state['python']); np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch']); torch.cuda.set_rng_state(state['cuda'])


def main():
    args = args_parser()
    dist.init_process_group('nccl')
    rank, world = dist.get_rank(), dist.get_world_size()
    local_rank = int(os.environ['LOCAL_RANK'])
    device = torch.device('cuda', local_rank)
    torch.cuda.set_device(device)
    random.seed(args.seed + rank); np.random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)
    os.makedirs(args.output_dir, exist_ok=True)
    last_path = os.path.join(args.output_dir, 'checkpoint-last.pt')
    if not args.resume and os.path.exists(last_path):
        raise ValueError(f'{last_path} exists; use --resume or a new output directory')

    train_set, val_set = dataset(args, 'train'), dataset(args, 'val')
    train_sampler = DistributedSampler(train_set, world, rank, shuffle=True,
                                       seed=args.seed)
    val_sampler = DistributedSampler(val_set, world, rank, shuffle=False)
    epoch_steps = math.ceil(len(train_sampler) / args.batch_size)
    val_loader = DataLoader(val_set, args.batch_size, sampler=val_sampler,
                            num_workers=args.workers, collate_fn=collate,
                            pin_memory=True)

    scene_encoder = load_scene_encoder(args.encoder_ckpt, device, torch.bfloat16)
    lseg = LSegFeatureExtractor.from_pretrained(args.lseg_ckpt, half_res=True)
    lseg.requires_grad_(False).eval().to(device=device, dtype=torch.bfloat16)
    model_cfg = ASGConfig()
    geometry = DDP(GeometryAdapter(model_cfg).to(device), device_ids=[local_rank])
    semantics = DDP(SemanticAdapter(model_cfg).to(device), device_ids=[local_rank])
    decoder = DDP(JointASGDecoder(model_cfg).to(device), device_ids=[local_rank])
    wan_cfg = WanConfig(model_size='1.3B', ckpt_dir_1_3b=args.wan_ckpt,
                        vae_ckpt=args.vae_ckpt, latent_c=16,
                        latent_grid_g=32, wan_latent_grid=32, skip_t5=True,
                        lora_rank=args.lora_rank, lora_alpha=args.lora_alpha)
    dit = make_dit(args, wan_cfg, rank, device)
    flow = WanFlowMatching(wan_cfg, dit=dit)
    flow.vae.model.to(device)
    flow.vae.device = device
    flow.vae.mean = flow.vae.mean.to(device)
    flow.vae.std = flow.vae.std.to(device)
    flow.vae.scale = [flow.vae.mean, 1 / flow.vae.std]

    params = [p for p in dit.parameters() if p.requires_grad]
    params += (list(geometry.parameters()) + list(semantics.parameters())
               + list(decoder.parameters()))
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=.01)
    start_epoch = step = 0
    early = dict(best_absrel=float('inf'), best_miou=-float('inf'),
                 best_score=-float('inf'), no_improve=0, lr_reduced=False)
    if args.resume:
        manifest = torch.load(args.resume, map_location='cpu')
        if manifest.get('world_size') != world:
            raise ValueError(f"resume needs {manifest.get('world_size')} GPUs, got {world}")
        immutable = ('data_root', 'split_file', 'frame_stride', 'frame_gap',
                     'batch_size', 'trios_per_scene', 'wan_ckpt', 'vae_ckpt',
                     'lseg_ckpt', 'lora_rank', 'lora_alpha')
        changed = [key for key in immutable
                   if manifest['config'].get(key) != getattr(args, key)]
        if changed:
            raise ValueError(f'resume changed immutable settings: {changed}')
        geometry.module.load_state_dict(manifest['geometry'])
        semantics.module.load_state_dict(manifest['semantics'])
        decoder.module.load_state_dict(manifest['decoder'])
        shard = torch.load(f"{args.resume}.rank{rank}", map_location='cpu')
        load_local_trainable_state(dit, shard['dit'])
        optimizer.load_state_dict(shard['optimizer'])
        start_epoch, step, early = manifest['epoch'], manifest['step'], manifest['early']
        restore_rng(shard['rng'])

    total_steps = args.epochs * epoch_steps
    milestone_every = math.ceil(total_steps / 10)
    global_step = start_epoch * epoch_steps + step

    def atomic_save(value, path):
        tmp = f'{path}.tmp-{os.getpid()}'
        torch.save(value, tmp)
        os.replace(tmp, path)

    def save(epoch, next_step, names=()):
        shard_path = last_path
        local = dict(dit=local_trainable_state(dit),
                     optimizer=optimizer.state_dict(), rng=rng_state())
        atomic_save(local, f'{shard_path}.rank{rank}')
        for name in names:
            atomic_save(local, os.path.join(args.output_dir,
                                            f'checkpoint-{name}.pt.rank{rank}'))
        dist.barrier()
        if rank == 0:
            state = dict(epoch=epoch, step=next_step, global_step=global_step,
                         world_size=world, architecture='A|G|S-joint-decoder-wan1.3B',
                         wan_checkpoint=os.path.realpath(args.wan_ckpt),
                         config=vars(args), early=early,
                         geometry=geometry.module.state_dict(),
                         semantics=semantics.module.state_dict(),
                         decoder=decoder.module.state_dict())
            atomic_save(state, shard_path)
            for name in names:
                atomic_save(state, os.path.join(args.output_dir,
                                                f'checkpoint-{name}.pt'))
        dist.barrier()

    def forward_batch(batch, train=True):
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        scene, clip = frozen_features(scene_encoder, lseg, batch['imgs'],
                                      batch['intrinsics'])
        g, s = geometry(scene), semantics(clip)
        with torch.no_grad():
            a = vae_encode_views(flow.vae, batch['imgs'])
        z = pack_asg(a, g, s)
        output = decoder(z)
        if train:
            flow_loss, _ = flow.training_loss_latent(z, [''] * z.shape[0])
            alignment = (latent_alignment_loss(a, g)
                         + latent_alignment_loss(a, s))
        else:
            flow_loss = g.sum() * 0
            alignment = flow_loss
        losses = branch_losses(output, scene, clip, a, batch)
        losses.update(flow=flow_loss, alignment=alignment)
        total = (args.flow_weight * flow_loss
                 + args.appearance_weight * losses['appearance']
                 + args.geometry_weight * (losses['geometry'] + .1 * losses['camera']
                                             + .1 * losses['opacity'])
                 + args.semantic_weight * losses['semantic']
                 + args.semantic_weight * losses['instance']
                 + args.feature_weight * (losses['scene_feature']
                                           + losses['semantic_feature'])
                 + args.feature_weight * alignment)
        return total, losses, output, batch

    def validate():
        geometry.eval(); semantics.eval(); dit.eval()
        totals = torch.zeros(3, device=device, dtype=torch.float64)
        confusion = torch.zeros(21, 21, device=device, dtype=torch.float64)
        with torch.no_grad():
            for batch in val_loader:
                _, _, output, batch = forward_batch(batch, False)
                _, depth, labels, valid = resize_targets(batch, output['xyz'].shape[-2:])
                d = depth_totals(camera_depth(output['xyz'], batch['extrinsics']),
                                 depth, valid)
                pred = output['semantic_logits'].argmax(2)
                mask = labels > 0
                confusion += torch.bincount(labels[mask] * 21 + pred[mask],
                                            minlength=441).reshape(21, 21)
                totals += torch.tensor([d['depth_abs'], d['delta1'], d['depth_n']],
                                       device=device)
        dist.all_reduce(totals); dist.all_reduce(confusion)
        geometry.train(); semantics.train(); dit.train()
        absrel = (totals[0] / totals[2]).item()
        delta1 = (totals[1] / totals[2]).item()
        inter = confusion.diag()[1:]
        union = confusion[1:, :].sum(1) + confusion[:, 1:].sum(0) - inter
        miou = (inter[union > 0] / union[union > 0]).mean().item()
        return absrel, delta1, miou

    stopped = False
    for epoch in range(start_epoch, args.epochs):
        train_sampler.set_epoch(epoch)
        batches = EpochBatches(train_sampler, args.batch_size, epoch, step,
                               epoch_steps, with_epoch=True)
        loader_generator = torch.Generator().manual_seed(args.seed + epoch)
        train_loader = DataLoader(train_set, batch_sampler=batches,
                                  num_workers=args.workers, collate_fn=collate,
                                  pin_memory=True, generator=loader_generator)
        for batch_step, batch in enumerate(train_loader):
            actual_step = step + batch_step
            optimizer.zero_grad(set_to_none=True)
            total, losses, _, _ = forward_batch(batch)
            total.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.)
            optimizer.step(); global_step += 1
            if rank == 0 and global_step % args.log_every == 0:
                print(json.dumps(dict(kind='step', epoch=epoch,
                                      global_step=global_step,
                                      loss=total.item(),
                                      losses={k: float(v.detach()) for k, v in losses.items()},
                                      lr=optimizer.param_groups[0]['lr'])),
                      flush=True)
            names = ([f'step-{global_step:08d}']
                     if global_step % milestone_every == 0 else [])
            if global_step % args.latest_every == 0 or names:
                save(epoch, actual_step + 1, names)
        step = 0
        names = []
        if epoch + 1 >= args.min_epochs and (epoch + 1) % args.val_every == 0:
            absrel, delta1, miou = validate()
            score = delta1 + miou - absrel
            if absrel < early['best_absrel']:
                early['best_absrel'] = absrel; names.append('best-absrel')
            if miou > early['best_miou']:
                early['best_miou'] = miou; names.append('best-miou')
            improved = score > early['best_score'] + args.min_delta
            if score > early['best_score']:
                early['best_score'] = score; names.append('best-score')
            early['no_improve'] = 0 if improved else early['no_improve'] + 1
            if early['no_improve'] == args.lr_patience and not early['lr_reduced']:
                for group in optimizer.param_groups: group['lr'] *= .5
                early['lr_reduced'] = True
            if rank == 0:
                print(json.dumps(dict(kind='validation', epoch=epoch + 1,
                                      AbsRel=absrel, delta1=delta1, mIoU=miou,
                                      score=score, no_improve=early['no_improve'])),
                      flush=True)
            stopped = early['no_improve'] >= args.early_stop_patience
        save(epoch + 1, 0, names)
        if stopped:
            break
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
