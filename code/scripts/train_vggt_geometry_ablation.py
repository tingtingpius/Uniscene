"""Train only the observed geometry readout; Wan A/S and official VGGT stay fixed."""
import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from uni3r.lseg_semantic_ablation import EpochOrder, atomic_torch, sha
from uni3r.vggt_geometry_ablation import (
    FrozenVGGTGeometry, ObservedGeometryData, geometry_result, geometry_sums,
)
from uni3r.vggt_geometry_readout import VGGTGeometryReadout, geometry_readout_loss
from scripts.unified_eval_metrics import SPEC_HASH, atomic_json

POINT_SCORER = Path('external/pointcloud_completion/complete_pointcloud.py')


def arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--resume', default='')
    parser.add_argument('--data-root', default='data/scannet/scans')
    parser.add_argument('--split-file', default=str(ROOT / 'configs/scannet_full_split.json'))
    parser.add_argument('--index-dir', default='cache/sens_index_full')
    parser.add_argument('--label-table', default=str(ROOT / 'configs/scannetv2-labels.combined.tsv'))
    parser.add_argument('--vggt-checkpoint', default=(
        'checkpoints/vggt/model.safetensors'))
    parser.add_argument('--wan-reference', default=(
        './runs/v3_appearance_lpips/v3-16500.pt'))
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--micro-batch-size', type=int, default=4)
    parser.add_argument('--val-samples', type=int, default=64)
    parser.add_argument('--max-steps', type=int, default=40000)
    parser.add_argument('--eval-every', type=int, default=500)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--lr-floor', type=float, default=6.25e-6)
    parser.add_argument('--min-delta', type=float, default=.0005)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--memory-budget-gb', type=float, default=16)
    parser.add_argument('--log-every', type=int, default=20)
    args = parser.parse_args()
    if (min(args.batch_size, args.micro_batch_size, args.val_samples, args.max_steps,
            args.eval_every, args.log_every) < 1 or args.micro_batch_size > args.batch_size
            or args.workers < 0):
        parser.error('Invalid batch, validation, step, logging, or worker setting')
    if (not all(math.isfinite(x) for x in
                (args.lr, args.lr_floor, args.min_delta, args.memory_budget_gb))
            or not 0 < args.lr_floor <= args.lr or args.min_delta < 0
            or not 0 < args.memory_budget_gb <= 16):
        parser.error('Invalid optimization setting or memory budget (maximum 16 GiB)')
    return args


def main():
    args = arguments()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '7':
        raise RuntimeError('This geometry ablation is assigned physical GPU7 only')
    device = torch.device('cuda:0')
    torch.cuda.set_device(device)
    torch.set_num_threads(2)
    fraction = args.memory_budget_gb * 1024 ** 3 / torch.cuda.get_device_properties(0).total_memory
    if fraction > 1:
        raise ValueError('Memory budget exceeds GPU7 capacity')
    torch.cuda.set_per_process_memory_fraction(fraction)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'geometry-last.pt').exists() and not args.resume:
        raise ValueError('Existing geometry head; use --resume')

    def dataset(split):
        return ObservedGeometryData(args.data_root, args.split_file, split,
                                    args.index_dir, args.label_table, args.seed)

    train, val = dataset('train'), dataset('val')
    train_scenes = {scan['scene'].split('_')[0] for scan in train.base.scans}
    val_scenes = {scan['scene'].split('_')[0] for scan in val.base.scans}
    if train_scenes & val_scenes:
        raise ValueError('Physical train/validation scene overlap')
    ids = np.linspace(0, len(val) - 1, min(args.val_samples, len(val)), dtype=int).tolist()
    backbone = FrozenVGGTGeometry(args.vggt_checkpoint, device).eval().requires_grad_(False)
    decoder = VGGTGeometryReadout().to(device)
    config = decoder.decoder_config
    identity = dict(
        kind='frozen_Wan16500_observed_geometry_branch_replacement', protocol_sha256=SPEC_HASH,
        split_sha256=sha(args.split_file), label_table_sha256=sha(args.label_table),
        vggt_sha256=backbone.metadata['checkpoint_sha256'], vggt_metadata=backbone.metadata,
        wan_reference=str(Path(args.wan_reference).resolve()), wan_reference_sha256=sha(args.wan_reference),
        wan_reference_shards={str(Path(str(args.wan_reference) + f'.rank{rank}').resolve()):
                              sha(str(args.wan_reference) + f'.rank{rank}') for rank in range(4)},
        train_fingerprint=train.base.fingerprint, val_fingerprint=val.base.fingerprint,
        validation_indices=ids, seed=args.seed, batch_size=args.batch_size,
        micro_batch_size=args.micro_batch_size, lr=args.lr, lr_floor=args.lr_floor,
        min_delta=args.min_delta, eval_every=args.eval_every, decoder_config=config,
        loss='shared-trio-median-scaled AbsRel + 0.1 log-gradient; global pixel/edge means',
        selection='minimum observed pointcloud CD_m; all cases valid; aligned AbsRel <= native * 1.10',
        decoder_source_sha256=sha(ROOT / 'uni3r/vggt_geometry_readout.py'),
        data_source_sha256=sha(ROOT / 'uni3r/vggt_geometry_ablation.py'),
        shared_source_sha256=sha(ROOT / 'uni3r/lseg_semantic_ablation.py'),
        scannet_source_sha256=sha(ROOT / 'uni3r/datasets/scannet_sens.py'),
        metrics_source_sha256=sha(ROOT / 'scripts/unified_eval_metrics.py'),
        evaluator_source_sha256=sha(ROOT / 'scripts/evaluate_vggt_geometry_ablation.py'),
        pointcloud_source_sha256=sha(POINT_SCORER), trainer_source_sha256=sha(__file__),
        encoder_inputs='two observed RGBs only', target_RGB_read=False, target_depth_read=False,
        target_geometry_supported=False,
    )
    identity_path = out / 'identity.json'
    if identity_path.exists() and json.loads(identity_path.read_text()) != identity:
        raise ValueError('Existing run identity differs; preserve it and select another directory')
    optimizer = torch.optim.AdamW(decoder.parameters(), lr=args.lr, weight_decay=.01)
    step = epoch = cursor = bad = lr_bad = best_step = 0
    best_cd = float('inf')
    baseline_absrel = baseline_metrics = best_metrics = None
    seconds_before = 0.
    began = time.monotonic()
    if args.resume:
        state = torch.load(str(args.resume), map_location='cpu', weights_only=False)
        if state['identity'] != identity:
            raise ValueError('Resume identity mismatch')
        decoder.load_state_dict(state['decoder'], strict=True)
        optimizer.load_state_dict(state['optimizer'])
        step, epoch, cursor, bad, lr_bad, best_step = [state[key] for key in
            ('step', 'epoch', 'cursor', 'bad_evaluations', 'lr_bad_evaluations', 'best_step')]
        best_cd = state['best_cd_m']
        baseline_absrel = state['native_baseline_aligned_absrel']
        baseline_metrics = state['native_baseline_metrics']
        best_metrics = state['best_validation_metrics']
        seconds_before = state['training_wall_seconds']
        random.setstate(state['rng']['python'])
        np.random.set_state(state['rng']['numpy'])
        torch.set_rng_state(state['rng']['torch'])
        torch.cuda.set_rng_state(state['rng']['cuda'])
        if not math.isfinite(best_cd) or baseline_absrel is None or not math.isfinite(baseline_absrel):
            raise ValueError('Resume checkpoint has no valid native baseline or best CD')
        del state
    atomic_json(identity_path, identity)
    atomic_json(out / 'validation-manifest.json', dict(split='val', samples=[val.sample(i) for i in ids]))

    # Cache unquantized frozen outputs and GT in host RAM; target frames are never decoded.
    cache = []
    with torch.no_grad():
        for number, index in enumerate(ids):
            item = val[index]
            observed = item['images'].unsqueeze(0).to(device)
            features, native = backbone(observed)
            if features.shape != (1, 2, 32, 256, 256) or native.shape != (1, 2, 256, 256):
                raise ValueError('Unexpected frozen VGGT feature/depth shape')
            cache.append(dict(features=features[0].detach().cpu(), native=native[0].detach().cpu(),
                              depth=item['depth'], valid=item['valid'], intrinsics=item['intrinsics'],
                              extrinsics=item['extrinsics'], index=int(index)))
            del features, native, observed, item
            if (number + 1) % 16 == 0 or number + 1 == len(ids):
                print('VAL_FEATURE_CACHE', number + 1, len(ids), flush=True)
    torch.cuda.empty_cache()

    @torch.no_grad()
    def evaluate():
        decoder.eval()
        rows = []
        for item in cache:
            prediction = decoder(item['features'].to(device), item['native'].to(device))
            rows.append(geometry_sums(prediction, item['depth'].to(device), item['valid'].to(device),
                                      item['intrinsics'].to(device), item['extrinsics'].to(device), item['index']))
        measured = geometry_result(rows)
        decoder.train()
        return measured, rows

    def save(path):
        atomic_torch(path, dict(
            identity=identity, decoder_config=config, decoder=decoder.state_dict(), optimizer=optimizer.state_dict(),
            step=step, epoch=epoch, cursor=cursor, bad_evaluations=bad, lr_bad_evaluations=lr_bad,
            best_cd_m=best_cd, best_step=best_step, best_validation_metrics=best_metrics,
            native_baseline_aligned_absrel=baseline_absrel, native_baseline_metrics=baseline_metrics,
            training_wall_seconds=seconds_before + time.monotonic() - began,
            rng=dict(python=random.getstate(), numpy=np.random.get_state(),
                     torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state()),
        ))

    def validate():
        nonlocal best_cd, best_step, best_metrics, baseline_absrel, baseline_metrics, bad, lr_bad
        measured, rows = evaluate()
        points = measured['aligned_pointcloud']['observed_reconstruction']
        cd = points['CD_m']
        absrel = measured['observed']['geometry']['median_aligned']['AbsRel']
        complete = (measured['failed_pointcloud_samples'] == 0
                    and points['valid_samples'] == len(cache) and measured['samples'] == len(cache))
        finite = (cd is not None and math.isfinite(cd)
                  and absrel is not None and math.isfinite(absrel))
        initial = baseline_absrel is None
        if initial:
            if not complete or not finite:
                raise RuntimeError(f'Native VGGT validation baseline is invalid: {measured}')
            baseline_absrel, baseline_metrics = absrel, measured
        guard = finite and absrel <= baseline_absrel * 1.10
        eligible = complete and finite and guard
        improved = eligible and cd < best_cd - args.min_delta
        if improved:
            best_cd, best_step, best_metrics = cd, step, measured
            bad = lr_bad = 0
        else:
            bad += 1
            lr_bad += 1
            if lr_bad >= 2:
                for group in optimizer.param_groups:
                    group['lr'] = max(args.lr_floor, group['lr'] * .5)
                lr_bad = 0
        row = dict(step=step, validation=measured, per_sample=rows, best_cd_m=best_cd, best_step=best_step,
                   native_baseline_aligned_absrel=baseline_absrel, depth_guard_passed=bool(guard),
                   all_pointcloud_cases_valid=bool(complete), selection_eligible=bool(eligible), improved=bool(improved),
                   no_improve=bad, lr_bad_evaluations=lr_bad, lr=optimizer.param_groups[0]['lr'],
                   training_wall_seconds=seconds_before + time.monotonic() - began,
                   peak_allocated_gib=torch.cuda.max_memory_allocated() / 1024 ** 3,
                   peak_reserved_gib=torch.cuda.max_memory_reserved() / 1024 ** 3)
        atomic_json(out / f'validation-{step:06d}.json', row)
        with (out / 'validation.jsonl').open('a') as stream:
            stream.write(json.dumps(row, allow_nan=False) + '\n')
        save(out / 'geometry-last.pt')
        if improved:
            save(out / 'geometry-best-cd.pt')
        print('VALIDATION', json.dumps({key: value for key, value in row.items() if key != 'per_sample'}), flush=True)

    if not args.resume:
        validate()
    decoder.train()
    last_log, last_log_step = time.monotonic(), step
    while step < args.max_steps and bad < 4:
        if cursor >= len(train):
            epoch += 1
            cursor = 0
        # Exhaust this chunk instead of breaking with prefetched workers still active.
        chunk_steps = min(args.max_steps - step, args.eval_every - step % args.eval_every)
        order = EpochOrder(len(train), args.seed, epoch, cursor, max_samples=chunk_steps * args.batch_size)
        loader = DataLoader(train, batch_size=args.batch_size, sampler=order, num_workers=args.workers,
                            pin_memory=True, persistent_workers=False,
                            **({'multiprocessing_context': 'spawn'} if args.workers else {}))
        for batch in loader:
            optimizer.zero_grad(set_to_none=True)
            images, gt, valid = batch['images'], batch['depth'], batch['valid']
            gt_valid = valid.bool() & torch.isfinite(gt) & (gt > 0)
            total_valid = int(gt_valid.sum())
            total_pairs = int((gt_valid[..., 1:] & gt_valid[..., :-1]).sum()
                              + (gt_valid[..., 1:, :] & gt_valid[..., :-1, :]).sum())
            cursor += len(images)
            if not total_valid:
                continue
            before = {name: parameter.detach().clone() for name, parameter in decoder.named_parameters()} if step == 0 else None
            total_loss = total_absrel = total_log_gradient = 0.
            for start in range(0, len(images), args.micro_batch_size):
                end = start + args.micro_batch_size
                if not gt_valid[start:end].any():
                    continue
                observed = images[start:end].to(device, non_blocking=True)
                with torch.no_grad():
                    features, native = backbone(observed)
                prediction = decoder(features.flatten(0, 1), native.flatten(0, 1)).reshape_as(native)
                _, details = geometry_readout_loss(prediction, gt[start:end].to(device, non_blocking=True),
                                                  valid[start:end].to(device, non_blocking=True))
                abs_term = details['abs_rel_term'] * details['valid_pixels'] / total_valid
                gradient_term = details['log_gradient_term'] * details['adjacent_pairs'] / max(total_pairs, 1)
                weighted = abs_term + .1 * gradient_term
                if not torch.isfinite(weighted):
                    raise FloatingPointError('Nonfinite geometry readout loss')
                weighted.backward()
                total_loss += float(weighted.detach())
                total_absrel += float(abs_term.detach())
                total_log_gradient += float(gradient_term.detach())
            norm = torch.nn.utils.clip_grad_norm_(decoder.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            step += 1
            if before is not None:
                if not all(parameter.grad is None for parameter in backbone.parameters()):
                    raise RuntimeError('Frozen VGGT received gradients')
                delta = max(float((parameter.detach() - before[name]).abs().max())
                            for name, parameter in decoder.named_parameters())
                if not delta > 0 or not float(norm) > 0:
                    raise RuntimeError('Geometry readout did not receive a nonzero gradient and update')
                print('GRADIENT_CHECK', json.dumps(dict(only_decoder_updated=True,
                      max_parameter_change=delta, gradient_norm=float(norm))), flush=True)
            if step == 1 or step % args.log_every == 0:
                torch.cuda.synchronize()
                now = time.monotonic()
                row = dict(step=step, loss=total_loss, aligned_absrel_loss=total_absrel,
                           log_gradient_loss=total_log_gradient, lr=optimizer.param_groups[0]['lr'],
                           epoch=epoch, cursor=cursor, valid_pixels=total_valid, adjacent_pairs=total_pairs,
                           seconds_per_step=(now - last_log) / max(1, step - last_log_step),
                           training_wall_seconds=seconds_before + now - began,
                           peak_allocated_gib=torch.cuda.max_memory_allocated() / 1024 ** 3,
                           peak_reserved_gib=torch.cuda.max_memory_reserved() / 1024 ** 3)
                print('TRAIN', json.dumps(row), flush=True)
                last_log, last_log_step = now, step
            if step % args.eval_every == 0:
                validate()
    if step % args.eval_every:
        validate()
    save(out / 'geometry-last.pt')
    atomic_json(out / 'finished.json', dict(
        status='early_stopped' if bad >= 4 else 'max_steps', step=step, best_cd_m=best_cd, best_step=best_step,
        best_validation_metrics=best_metrics, native_baseline_aligned_absrel=baseline_absrel,
        no_improve=bad, lr=optimizer.param_groups[0]['lr'],
        training_wall_seconds=seconds_before + time.monotonic() - began))
    print('TRAINING_FINISHED', step, 'best_cd_m', best_cd, flush=True)


if __name__ == '__main__':
    main()
