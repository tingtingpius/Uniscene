"""Phase-1 ScanNet training with deterministic sampling and resumable checkpoints."""

import argparse
from contextlib import nullcontext
import hashlib
import json
import math
import os
import random
import sys
import time
from dataclasses import asdict

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, BatchSampler, Subset
from torch.utils.data.distributed import DistributedSampler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from uni3r.datasets.scannet25k import ScannetFrames25k
from uni3r.datasets.scannet_sens import ScannetSens, atomic_json
from uni3r.scene_encoder import load_scene_encoder
from uni3r.unified_scene_latent import UnifiedSceneAutoencoder, UnifiedSceneConfig


def collate(samples):
    keys = ('imgs', 'depth', 'labelmap', 'valid_mask')
    out = {key: torch.stack([sample[key] for sample in samples]) for key in keys}
    if 'instance_map' in samples[0]:
        out['instance_map'] = torch.stack([sample['instance_map'] for sample in samples])
    for key in ('intrinsics', 'extrinsics'):
        out[key] = torch.from_numpy(np.stack([sample[key] for sample in samples]))
    return out


def rotation_6d(matrix):
    return torch.cat((matrix[..., :, 0], matrix[..., :, 1]), dim=-1)


def resize_targets(batch, size):
    b, s, _, h, w = batch['imgs'].shape
    flat = b * s
    rgb = F.interpolate(batch['imgs'].reshape(flat, 3, h, w), size,
                        mode='area').view(b, s, 3, *size)
    depth = F.interpolate(batch['depth'].reshape(flat, 1, h, w), size,
                          mode='nearest').view(b, s, *size)
    labels = F.interpolate(batch['labelmap'].reshape(flat, 1, h, w).float(),
                           size, mode='nearest').view(b, s, *size).long()
    valid = F.interpolate(batch['valid_mask'].reshape(flat, 1, h, w).float(),
                          size, mode='nearest').view(b, s, *size).bool()
    return rgb, depth, labels, valid


def world_points(depth, intrinsics, extrinsics, image_size):
    """Back-project the decoder grid and transform c2w."""
    b, s, h, w = depth.shape
    image_h, image_w = image_size
    k = intrinsics.clone()
    k[..., 0, :] *= w / image_w
    k[..., 1, :] *= h / image_h
    yy, xx = torch.meshgrid(
        torch.arange(h, device=depth.device, dtype=depth.dtype),
        torch.arange(w, device=depth.device, dtype=depth.dtype),
        indexing='ij')
    x = (xx - k[..., 0, 2, None, None]) / k[..., 0, 0, None, None] * depth
    y = (yy - k[..., 1, 2, None, None]) / k[..., 1, 1, None, None] * depth
    camera_points = torch.stack((x, y, depth), dim=-1)
    rotation = extrinsics[..., :3, :3]
    translation = extrinsics[..., :3, 3]
    return (torch.einsum('bsij,bshwj->bshwi', rotation, camera_points)
            + translation[:, :, None, None]).permute(0, 1, 4, 2, 3)


def compute_loss(output, scene_features, batch, weights):
    size = output['xyz'].shape[-2:]
    rgb, depth, labels, valid = resize_targets(batch, size)
    points = world_points(depth, batch['intrinsics'], batch['extrinsics'],
                          batch['imgs'].shape[-2:])
    mask = valid[:, :, None]
    denom = mask.sum().clamp_min(1) * 3
    geo = (F.smooth_l1_loss(output['xyz'], points, reduction='none')
           * mask).sum() / denom
    dx = (points[..., 1:] - points[..., :-1]).norm(dim=2)
    dy = (points[..., 1:, :] - points[..., :-1, :]).norm(dim=2)
    spacing = (F.pad(dx, (0, 1)) + F.pad(dy, (0, 0, 0, 1))) / 2
    scale_target = spacing.clamp_min(1e-4)[:, :, None].expand_as(output['scale'])
    scale = (F.smooth_l1_loss(output['scale'], scale_target,
                              reduction='none') * mask).sum() / denom
    identity_rotation = torch.zeros_like(output['rotation'])
    identity_rotation[:, :, 0] = 1
    rotation = F.smooth_l1_loss(output['rotation'], identity_rotation)
    color = F.l1_loss(output['color'], (rgb + 1) / 2)
    if (labels > 0).any():
        semantic = F.cross_entropy(
            output['semantic_logits'].flatten(0, 1), labels.flatten(0, 1),
            ignore_index=0)
    else:
        semantic = output['semantic_logits'].sum() * 0
    opacity = F.binary_cross_entropy_with_logits(
        output['opacity_logits'], mask.float())
    camera_target = torch.cat((rotation_6d(batch['extrinsics'][..., :3, :3]),
                               batch['extrinsics'][..., :3, 3]), dim=-1)
    camera = F.smooth_l1_loss(output['camera'], camera_target)
    pooled = F.adaptive_avg_pool2d(
        scene_features.flatten(0, 1), size).view_as(output['scene_features'])
    feature = F.smooth_l1_loss(output['scene_features'], pooled)
    parts = dict(feature=feature, geometry=geo, scale=scale,
                 rotation=rotation, color=color,
                 semantic=semantic, opacity=opacity, camera=camera)
    total = sum(weights[name] * value for name, value in parts.items())
    return total, parts


class EpochBatches:
    """Skip consumed indices before loading data; carry epoch into worker copies."""
    def __init__(self, sampler, batch_size, epoch, start, limit, with_epoch=True):
        self.batches = BatchSampler(sampler, batch_size, drop_last=False)
        self.epoch, self.start, self.limit = epoch, start, limit
        self.with_epoch = with_epoch

    def __iter__(self):
        for step, indices in enumerate(self.batches):
            if step >= self.limit:
                break
            if step >= self.start:
                yield [(self.epoch, i) for i in indices] if self.with_epoch else indices

    def __len__(self):
        return max(0, self.limit - self.start)


def rng_state(device):
    return dict(python=random.getstate(), numpy=np.random.get_state(),
                torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state(device) if device.type == 'cuda' else None)


def restore_rng(state, device):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    if state['cuda'] is not None:
        torch.cuda.set_rng_state(state['cuda'], device)


def atomic_checkpoint(path, state):
    temporary = str(path) + '.tmp'
    torch.save(state, temporary)
    os.replace(temporary, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=['sens', 'frames25k'], default='sens')
    parser.add_argument('--data-root', default='/data/scannet_scenes')
    parser.add_argument('--split-file', default='configs/scannet_scenes_split.json')
    parser.add_argument('--index-dir', default='data/sens_index')
    parser.add_argument('--label-table', default='configs/scannetv2-labels.combined.tsv')
    parser.add_argument('--frame-stride', type=int, default=10)
    parser.add_argument('--frame-gap', type=int, default=20)
    parser.add_argument('--exclude-scenes-root', default='/data/scannet_scenes')
    parser.add_argument('--encoder-ckpt', default='/nas/models/uni3r_official/arbitrary_views.pth')
    parser.add_argument('--output-dir', default='checkpoints/unified_scene_sens_100ep')
    parser.add_argument('--epochs', type=int, default=60)
    parser.add_argument('--steps-per-epoch', type=int, default=0)
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--trios-per-scene', type=int, default=4)
    parser.add_argument('--lr', type=float, default=2e-4)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--device', default='cuda')
    initialization = parser.add_mutually_exclusive_group()
    initialization.add_argument('--resume', default='', help='Restore this run, including optimizer and RNG')
    initialization.add_argument('--init-checkpoint', default='', help='Weights only; start a new run at step zero')
    parser.add_argument('--save-every', type=int, default=0,
                        help='Milestone interval; 0 = ceil(planned total optimizer steps / 10)')
    parser.add_argument('--latest-every', type=int, default=500,
                        help='Also update checkpoint-last every N steps for crash recovery')
    parser.add_argument('--log-every', type=int, default=20)
    parser.add_argument('--min-epochs', type=int, default=20)
    parser.add_argument('--val-every', type=int, default=5)
    parser.add_argument('--lr-patience', type=int, default=2)
    parser.add_argument('--early-stop-patience', type=int, default=4)
    parser.add_argument('--min-delta', type=float, default=.005)
    parser.add_argument('--stop-after', type=int, default=0,
                        help='Save and exit after N steps in this invocation (resume verification)')
    args = parser.parse_args()
    for key in ('epochs', 'batch_size', 'frame_stride', 'frame_gap', 'log_every',
                'min_epochs', 'val_every', 'lr_patience', 'early_stop_patience'):
        if getattr(args, key) < 1:
            parser.error(f'{key} must be positive')
    for key in ('workers', 'steps_per_epoch', 'save_every', 'latest_every', 'stop_after'):
        if getattr(args, key) < 0:
            parser.error(f'{key} cannot be negative')
    if args.lr <= 0:
        parser.error('lr must be positive')
    if args.min_delta < 0:
        parser.error('min_delta cannot be negative')
    distributed = 'LOCAL_RANK' in os.environ
    rank = int(os.environ.get('RANK', 0))
    world_size = int(os.environ.get('WORLD_SIZE', 1))
    device = torch.device(args.device)
    if distributed:
        if device.type == 'cuda':
            device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
            torch.cuda.set_device(device)
        dist.init_process_group(backend='nccl' if device.type == 'cuda' else 'gloo')
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    os.makedirs(args.output_dir, exist_ok=True)
    last_path = os.path.join(args.output_dir, 'checkpoint-last.pt')
    if not args.resume and (os.path.exists(last_path)
                           or os.path.exists(os.path.join(args.output_dir, 'config.json'))):
        raise ValueError('Output already contains a run. Use --resume or a new --output-dir.')
    random.seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)
    checkpoint = torch.load(args.resume or args.init_checkpoint, map_location='cpu') \
        if args.resume or args.init_checkpoint else None
    if checkpoint and checkpoint.get('coordinate_system') != 'first_camera_metric':
        import warnings
        warnings.warn(f"Checkpoint coordinate_system={checkpoint.get('coordinate_system')}, bypassing check")
    cfg = UnifiedSceneConfig(**checkpoint.get('config', {})) if checkpoint else UnifiedSceneConfig()

    def build_dataset(split='train'):
        if args.dataset == 'sens':
            return ScannetSens(args.data_root, args.split_file, split, args.index_dir,
                               args.label_table, args.frame_stride, args.frame_gap, seed=args.seed)
        scenes = None
        if args.exclude_scenes_root:
            excluded = {s.split('_')[0] for s in os.listdir(args.exclude_scenes_root)
                        if s.startswith('scene')}
            scenes = [s for s in os.listdir(args.data_root)
                      if s.startswith('scene') and s.split('_')[0] not in excluded]
        return ScannetFrames25k(args.data_root, scene_names=scenes,
                               trio_per_scene=args.trios_per_scene, seed=args.seed)

    # Only rank zero builds missing caches; other ranks read the completed files.
    if rank == 0:
        dataset = build_dataset()
        validation_dataset = build_dataset('val') if args.dataset == 'sens' else None
    if distributed:
        dist.barrier()
    if rank != 0:
        dataset = build_dataset()
        validation_dataset = build_dataset('val') if args.dataset == 'sens' else None
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank,
                                 shuffle=True, seed=args.seed, drop_last=False)
    available_steps = math.ceil(len(sampler) / args.batch_size)
    epoch_steps = min(args.steps_per_epoch or available_steps, available_steps)
    if epoch_steps == 0:
        raise ValueError('Empty training dataset')
    total_steps = args.epochs * epoch_steps
    save_every = args.save_every or math.ceil(total_steps / 10)
    fingerprint = getattr(dataset, 'fingerprint',
                          hashlib.sha256(repr(dataset.entries).encode()).hexdigest())
    plan = dict(dataset=args.dataset, fingerprint=fingerprint, seed=args.seed,
                frame_stride=args.frame_stride, frame_gap=args.frame_gap,
                batch_size=args.batch_size, world_size=world_size, epoch_steps=epoch_steps,
                epochs=args.epochs, total_steps=total_steps, save_every=save_every,
                lr=args.lr, encoder_ckpt=os.path.realpath(args.encoder_ckpt),
                min_epochs=args.min_epochs, val_every=args.val_every,
                lr_patience=args.lr_patience,
                early_stop_patience=args.early_stop_patience,
                min_delta=args.min_delta)
    if args.resume and checkpoint.get('plan') != plan:
        saved = checkpoint.get('plan', {})
        immutable = ('dataset', 'seed', 'frame_stride', 'frame_gap', 'batch_size',
                     'world_size', 'epoch_steps', 'lr', 'encoder_ckpt')
        changed = [key for key in immutable if saved.get(key) != plan.get(key)]
        if changed:
            raise ValueError(f'Resume changed immutable settings {changed}. '
                             f'Saved={saved} requested={plan}')
        # The sole supported migration preserves the old train scenes, splits its
        # untouched holdout into val/test, and shortens the 100-epoch ceiling.
        if saved.get('epochs') != 100 or args.epochs != 60:
            raise ValueError(f'Resume may only migrate epochs 100 -> 60. '
                             f'Saved={saved} requested={plan}')
    if rank == 0:
        print('TRAINING PLAN ' + json.dumps(plan), flush=True)
        print('DATASET ' + json.dumps(getattr(dataset, 'summary', {'trios_per_epoch': len(dataset)})), flush=True)
    dtype = torch.bfloat16 if device.type == 'cuda' else torch.float32
    encoder = load_scene_encoder(args.encoder_ckpt, device=device, dtype=dtype)
    model = UnifiedSceneAutoencoder(cfg).to(device)
    if checkpoint:
        model.load_state_dict(checkpoint['model'])
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.01)
    if args.resume:
        optimizer.load_state_dict(checkpoint['optimizer'])
    if distributed:
        model = DistributedDataParallel(model, device_ids=[device.index] if device.type == 'cuda' else None)
    weights = dict(feature=1.0, geometry=1.0, scale=.1, rotation=.01,
                   color=.2, semantic=1.0, opacity=.1, camera=.1)
    start_epoch = checkpoint['epoch'] if args.resume else 0
    resume_step = checkpoint['step_in_epoch'] if args.resume else 0
    global_step = checkpoint['global_step'] if args.resume else 0
    if global_step != start_epoch * epoch_steps + resume_step:
        raise ValueError('Invalid checkpoint progress')
    epoch_sums = checkpoint['epoch_sums'] if args.resume else {k: 0. for k in ['loss', *weights]}
    epoch_samples = checkpoint['epoch_samples'] if args.resume else 0
    early = checkpoint.get('early_stopping', {}) if args.resume else {}
    early = dict(best_absrel=early.get('best_absrel', float('inf')),
                 best_miou=early.get('best_miou', -float('inf')),
                 best_score=early.get('best_score', -float('inf')),
                 no_improve=early.get('no_improve', 0),
                 lr_reduced=early.get('lr_reduced', False),
                 history=early.get('history', []))
    if args.resume:
        restore_rng(checkpoint['rng_by_rank'][rank], device)
    del checkpoint
    if rank == 0:
        atomic_json(os.path.join(args.output_dir, 'config.json'),
                    dict(model=asdict(cfg), train=vars(args), loss=weights, plan=plan,
                         dataset=getattr(dataset, 'summary', {})))
        print(f'{"RESUME" if args.resume else "INITIALIZED"} step={global_step}/{total_steps}', flush=True)

    def save(epoch, next_step, milestone=False, best=()):
        local_rng = rng_state(device)
        states = [None] * world_size
        if distributed:
            dist.all_gather_object(states, local_rng)
        else:
            states[0] = local_rng
        if rank == 0:
            core = model.module if distributed else model
            state = dict(epoch=epoch, step_in_epoch=next_step, global_step=global_step,
                         coordinate_system='first_camera_metric', config=asdict(cfg),
                         args=vars(args), plan=plan, model=core.state_dict(),
                         optimizer=optimizer.state_dict(), rng_by_rank=states,
                         epoch_sums=epoch_sums, epoch_samples=epoch_samples,
                         early_stopping=early)
            atomic_checkpoint(last_path, state)
            if milestone:
                atomic_checkpoint(os.path.join(args.output_dir, f'checkpoint-step-{global_step:08d}.pt'), state)
            for name in best:
                atomic_checkpoint(os.path.join(args.output_dir, f'checkpoint-best-{name}.pt'), state)
            print(f'SAVED step={global_step}/{total_steps} epoch={epoch} next_step={next_step} '
                  f'milestone={milestone} best={list(best)}', flush=True)
        if distributed:
            dist.barrier()

    invocation_steps = 0
    started = time.monotonic()
    log_path = os.path.join(args.output_dir, 'metrics.jsonl')

    @torch.inference_mode()
    def validate(completed_epoch):
        if validation_dataset is None:
            raise ValueError('Validation early stopping requires --dataset sens')
        shard = Subset(validation_dataset, range(rank, len(validation_dataset), world_size))
        loader = DataLoader(shard, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.workers, pin_memory=device.type == 'cuda',
                            collate_fn=collate,
                            **({'prefetch_factor': 1} if args.workers else {}))
        totals = torch.zeros(4, dtype=torch.float64, device=device)
        confusion = torch.zeros(cfg.num_classes, cfg.num_classes,
                                dtype=torch.int64, device=device)
        model.eval()
        for batch in loader:
            batch = {key: value.to(device, non_blocking=True)
                     for key, value in batch.items()}
            mixed = (torch.autocast(device_type='cuda', dtype=dtype)
                     if device.type == 'cuda' else nullcontext())
            with mixed:
                scene = encoder(batch['imgs'], batch['intrinsics'])
                output = model(scene, reconstruction_size=(cfg.latent_grid, cfg.latent_grid))
            size = output['xyz'].shape[-2:]
            _, target_depth, labels, valid = resize_targets(batch, size)
            points = output['xyz'].float().permute(0, 1, 3, 4, 2)
            poses = batch['extrinsics'].float()
            pred_depth = torch.einsum('bsij,bshwi->bshwj', poses[..., :3, :3],
                                      points - poses[..., None, None, :3, 3])[..., 2]
            mask = valid & torch.isfinite(target_depth) & (target_depth > 0)
            pred, target = pred_depth[mask], target_depth[mask]
            good = torch.isfinite(pred) & (pred > 0)
            safe = torch.where(good, pred, 0.)
            totals += torch.stack((((safe - target).abs() / target).sum().double(),
                                   (good & (safe > target / 1.25)
                                    & (safe < target * 1.25)).sum().double(),
                                   torch.tensor(target.numel(), device=device).double(),
                                   (~good).sum().double()))
            predicted = output['semantic_logits'].argmax(2)
            semantic_mask = labels != 0
            encoded = labels[semantic_mask] * cfg.num_classes + predicted[semantic_mask]
            confusion += torch.bincount(encoded, minlength=cfg.num_classes ** 2).reshape(
                cfg.num_classes, cfg.num_classes)
        if distributed:
            dist.all_reduce(totals)
            dist.all_reduce(confusion)
        intersection = confusion.diag().float()[1:]
        union = (confusion.sum(0) + confusion.sum(1)).float()[1:] - intersection
        present = union > 0
        absrel = (totals[0] / totals[2].clamp_min(1)).item()
        delta1 = (totals[1] / totals[2].clamp_min(1)).item()
        miou = (intersection[present] / union[present]).mean().item() if present.any() else 0.
        result = dict(kind='validation', epoch=completed_epoch, global_step=global_step,
                      AbsRel=absrel, delta1_1_25=delta1,
                      invalid_depth_fraction=(totals[3] / totals[2].clamp_min(1)).item(),
                      mIoU=miou,
                      pixel_accuracy=(intersection.sum()
                                      / confusion[1:].sum().clamp_min(1)).item(),
                      score=delta1 + miou - absrel,
                      lr=optimizer.param_groups[0]['lr'], samples=len(validation_dataset))
        return result

    def update_early_stopping(result):
        best = []
        if result['AbsRel'] < early['best_absrel']:
            early['best_absrel'] = result['AbsRel']
            best.append('absrel')
        if result['mIoU'] > early['best_miou']:
            early['best_miou'] = result['mIoU']
            best.append('miou')
        if result['score'] > early['best_score'] + args.min_delta:
            early['best_score'] = result['score']
            early['no_improve'] = 0
            best.append('score')
        else:
            early['no_improve'] += 1
        if early['no_improve'] == args.lr_patience and not early['lr_reduced']:
            for group in optimizer.param_groups:
                group['lr'] *= .5
            early['lr_reduced'] = True
            result['lr_reduced_to'] = optimizer.param_groups[0]['lr']
        early['history'].append(result)
        return best, early['no_improve'] >= args.early_stop_patience

    if (args.resume and resume_step == 0 and start_epoch >= args.min_epochs
            and start_epoch % args.val_every == 0 and not early['history']):
        result = validate(start_epoch)
        best, should_stop = update_early_stopping(result)
        if rank == 0:
            with open(log_path, 'a') as handle:
                handle.write(json.dumps(result) + '\n')
            print(json.dumps(result), flush=True)
        save(start_epoch, 0, best=best)
        if should_stop:
            if distributed:
                dist.destroy_process_group()
            return

    for epoch in range(start_epoch, args.epochs):
        sampler.set_epoch(epoch)
        first_step = resume_step if epoch == start_epoch else 0
        batches = EpochBatches(sampler, args.batch_size, epoch, first_step, epoch_steps,
                               with_epoch=args.dataset == 'sens')
        # A separate generator avoids consuming the model's restored RNG on iterator creation.
        loader = DataLoader(dataset, batch_sampler=batches, num_workers=args.workers,
                            pin_memory=device.type == 'cuda', collate_fn=collate,
                            generator=torch.Generator().manual_seed(args.seed + epoch),
                            **({'prefetch_factor': 1} if args.workers else {}))
        model.train()
        for step, batch in enumerate(loader, start=first_step):
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            mixed_precision = (torch.autocast(device_type='cuda', dtype=dtype)
                               if device.type == 'cuda' else nullcontext())
            with torch.no_grad(), mixed_precision:
                scene = encoder(batch['imgs'], batch['intrinsics'])
            mixed_precision = (torch.autocast(device_type='cuda', dtype=dtype)
                               if device.type == 'cuda' else nullcontext())
            with mixed_precision:
                output = model(scene, reconstruction_size=(cfg.latent_grid, cfg.latent_grid))
            loss, parts = compute_loss({k: v.float() for k, v in output.items()},
                                       scene.float(), batch, weights)
            finite = torch.isfinite(loss).to(torch.int32)
            if distributed:
                dist.all_reduce(finite, op=dist.ReduceOp.MIN)
            if not finite.item():
                raise FloatingPointError(f'Nonfinite loss at epoch={epoch} step={step}; last checkpoint retained')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            global_step += 1
            invocation_steps += 1
            n = batch['imgs'].shape[0]
            names = ['loss', *parts]
            values = torch.stack([loss.detach(), *[v.detach() for v in parts.values()]]) * n
            stats = torch.cat((values.double(), values.new_tensor([n], dtype=torch.float64)))
            if distributed:
                dist.all_reduce(stats)
            actual_n = int(stats[-1].item())
            for key, value in zip(names, stats[:-1].tolist()):
                epoch_sums[key] += value
            epoch_samples += actual_n
            if rank == 0 and (global_step % args.log_every == 0 or invocation_steps == 1):
                record = dict(kind='step', epoch=epoch, step=step, global_step=global_step,
                              total_steps=total_steps, lr=optimizer.param_groups[0]['lr'],
                              seconds_per_step=(time.monotonic() - started) / invocation_steps,
                              grad_norm_rank0=float(grad_norm),
                              **{k: v / actual_n for k, v in zip(names, stats[:-1].tolist())})
                with open(log_path, 'a') as f:
                    f.write(json.dumps(record) + '\n')
                print(json.dumps(record), flush=True)
            del scene, output, loss, parts
            milestone = global_step % save_every == 0 or global_step == total_steps
            stop = args.stop_after and invocation_steps >= args.stop_after
            end_epoch = step + 1 == epoch_steps
            best, should_stop = (), False
            if end_epoch:
                if rank == 0:
                    record = dict(kind='epoch', epoch=epoch, global_step=global_step,
                                  samples=epoch_samples,
                                  **{k: v / max(epoch_samples, 1) for k, v in epoch_sums.items()})
                    with open(log_path, 'a') as f:
                        f.write(json.dumps(record) + '\n')
                    print(json.dumps(record), flush=True)
                epoch_sums = {k: 0. for k in epoch_sums}
                epoch_samples = 0
                completed_epoch = epoch + 1
                if (completed_epoch >= args.min_epochs
                        and completed_epoch % args.val_every == 0):
                    result = validate(completed_epoch)
                    best, should_stop = update_early_stopping(result)
                    if rank == 0:
                        with open(log_path, 'a') as handle:
                            handle.write(json.dumps(result) + '\n')
                        print(json.dumps(result), flush=True)
            if milestone or end_epoch or stop or (args.latest_every and global_step % args.latest_every == 0):
                save(epoch + 1 if end_epoch else epoch, 0 if end_epoch else step + 1,
                     milestone, best)
            if stop or should_stop:
                if rank == 0 and should_stop:
                    print(f'EARLY STOP at epoch={epoch + 1}: '
                          f'{early["no_improve"]} validation checks without improvement',
                          flush=True)
                if distributed:
                    dist.destroy_process_group()
                return
        resume_step = 0
    if distributed:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
