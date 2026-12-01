"""Visualize ten deterministic random target images from the ScanNet test split."""

import argparse
from contextlib import nullcontext
import json
import math
import os
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.evaluate_unified_scene import (
    camera_depth, depth_totals, rotation_6d_to_matrix, umeyama,
)
from scripts.train_unified_scene import collate, resize_targets, world_points
from uni3r.datasets.scannet_sens import ScannetSens, atomic_json
from uni3r.datasets.semantic_prompt import SCANNET20_COLORS, SCANNET20_NAMES
from uni3r.scene_encoder import load_scene_encoder
from uni3r.unified_scene_latent import UnifiedSceneAutoencoder, UnifiedSceneConfig


PALETTE = np.array([(0, 0, 0), *SCANNET20_COLORS], dtype=np.uint8)


def depth_image(depth, valid, maximum, size=256):
    depth = np.nan_to_num(depth, nan=0., posinf=0., neginf=0.)
    normalized = np.clip(depth / max(maximum, 1e-6), 0, 1)
    colored = cv2.applyColorMap((normalized * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    colored = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
    colored[~valid] = (255, 0, 255)
    return cv2.resize(colored, (size, size), interpolation=cv2.INTER_NEAREST)


def semantic_image(labels, size=256):
    return cv2.resize(PALETTE[np.clip(labels, 0, 20)], (size, size),
                      interpolation=cv2.INTER_NEAREST)


def image_metrics(pred_points, target_points, pred_depth, target_depth, valid,
                  pred_camera, true_camera, pred_labels, labels):
    depth = depth_totals(pred_depth, target_depth, valid)
    mask = valid.flatten()
    pred = pred_points.permute(1, 2, 0).reshape(-1, 3)[mask]
    target = target_points.permute(1, 2, 0).reshape(-1, 3)[mask]
    if len(pred) >= 3:
        point_mse = F.mse_loss(pred, target).item()
        aligned = umeyama(pred, target)
        aligned_mse = F.mse_loss(aligned, target).item()
        distances = torch.cdist(aligned, target).square()
        chamfer = ((distances.min(1).values.mean()
                    + distances.min(0).values.mean()) / 2).item()
    else:
        point_mse = aligned_mse = chamfer = float('nan')
    pred_rotation = rotation_6d_to_matrix(pred_camera[:6][None])[0]
    true_rotation = true_camera[:3, :3]
    trace = (pred_rotation * true_rotation).sum()
    rotation = (torch.acos(((trace - 1) / 2).clamp(-1, 1)) * 180 / math.pi).item()
    translation = (pred_camera[6:9] - true_camera[:3, 3]).norm().item()
    semantic_mask = labels != 0
    encoded = labels[semantic_mask] * 21 + pred_labels[semantic_mask]
    confusion = torch.bincount(encoded, minlength=21 ** 2).reshape(21, 21)
    intersection = confusion.diag().float()[1:]
    union = (confusion.sum(0) + confusion.sum(1)).float()[1:] - intersection
    present = union > 0
    class_iou = intersection / union.clamp_min(1)
    metrics = {
        'delta1_1.25': depth['delta1'] / max(depth['depth_n'], 1),
        'invalid_depth_fraction': depth['depth_invalid'] / max(depth['depth_n'], 1),
        'point_mse': point_mse,
        'umeyama_aligned_point_mse': aligned_mse,
        'umeyama_aligned_chamfer_l2': chamfer,
        'pose_rotation_deg': rotation,
        'pose_translation_l2': translation,
        'mIoU': class_iou[present].mean().item() if present.any() else 0.,
        'pixel_accuracy': (intersection.sum() / confusion[1:].sum().clamp_min(1)).item(),
        'class_iou': {name: (class_iou[i].item() if present[i] else None)
                      for i, name in enumerate(SCANNET20_NAMES)},
    }
    return metrics, confusion


def draw_report(rgb, target_depth, pred_depth, valid, labels, pred_labels,
                metrics, title):
    size, height, panel = 256, 700, 500
    canvas = np.full((height, size * 5 + panel, 3), 247, dtype=np.uint8)
    finite_target = target_depth[valid]
    maximum = float(np.quantile(finite_target, .98)) if finite_target.size else 1.
    panels = [rgb, depth_image(target_depth, valid, maximum),
              depth_image(pred_depth, np.isfinite(pred_depth) & (pred_depth > 0), maximum),
              semantic_image(labels), semantic_image(pred_labels)]
    names = ['RGB target', f'GT depth (0-{maximum:.2f}m)', 'Predicted depth',
             'GT semantics', 'Predicted semantics']
    for i, (name, image) in enumerate(zip(names, panels)):
        x = i * size
        canvas[45:45 + size, x:x + size] = image
        cv2.putText(canvas, name, (x + 8, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    .55, (20, 20, 20), 1, cv2.LINE_AA)
    cv2.putText(canvas, title, (12, 335), cv2.FONT_HERSHEY_SIMPLEX,
                .65, (10, 10, 10), 2, cv2.LINE_AA)
    lines = [
        f"delta1 (1.25): {metrics['delta1_1.25']:.4f}",
        f"invalid depth: {metrics['invalid_depth_fraction']:.4f}",
        f"point MSE: {metrics['point_mse']:.6f}",
        f"aligned point MSE: {metrics['umeyama_aligned_point_mse']:.6f}",
        f"aligned Chamfer L2: {metrics['umeyama_aligned_chamfer_l2']:.6f}",
        f"camera rotation: {metrics['pose_rotation_deg']:.3f} deg",
        f"camera translation: {metrics['pose_translation_l2']:.4f} m",
        f"semantic mIoU: {metrics['mIoU']:.4f}",
        f"pixel accuracy: {metrics['pixel_accuracy']:.4f}",
        "Magenta depth pixels are invalid predictions.",
    ]
    for i, line in enumerate(lines):
        cv2.putText(canvas, line, (12, 375 + 28 * i), cv2.FONT_HERSHEY_SIMPLEX,
                    .58, (25, 25, 25), 1, cv2.LINE_AA)
    x0 = size * 5 + 15
    cv2.putText(canvas, 'Per-class IoU (gray = absent)', (x0, 30),
                cv2.FONT_HERSHEY_SIMPLEX, .55, (20, 20, 20), 1, cv2.LINE_AA)
    for i, name in enumerate(SCANNET20_NAMES):
        y = 60 + i * 30
        value = metrics['class_iou'][name]
        color = tuple(int(x) for x in PALETTE[i + 1])
        cv2.rectangle(canvas, (x0, y - 12), (x0 + 14, y + 2), color, -1)
        cv2.putText(canvas, name[:18], (x0 + 22, y), cv2.FONT_HERSHEY_SIMPLEX,
                    .45, (45, 45, 45), 1, cv2.LINE_AA)
        text = 'absent' if value is None else f'{value:.3f}'
        cv2.putText(canvas, text, (x0 + 205, y), cv2.FONT_HERSHEY_SIMPLEX,
                    .45, (130, 130, 130) if value is None else (20, 20, 20), 1, cv2.LINE_AA)
        if value is not None:
            cv2.rectangle(canvas, (x0 + 270, y - 11),
                          (x0 + 270 + int(180 * value), y + 1), color, -1)
            cv2.rectangle(canvas, (x0 + 270, y - 11), (x0 + 450, y + 1),
                          (100, 100, 100), 1)
    return cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)


def self_test():
    depth = np.array([[1., 2.], [0., np.nan]], np.float32)
    assert depth_image(depth, np.isfinite(depth) & (depth > 0), 2., 8).shape == (8, 8, 3)
    assert semantic_image(np.array([[0, 20]], np.uint8), 8).shape == (8, 8, 3)
    metrics = {'delta1_1.25': .5, 'invalid_depth_fraction': .25, 'point_mse': 1.,
               'umeyama_aligned_point_mse': .5, 'umeyama_aligned_chamfer_l2': .2,
               'pose_rotation_deg': 10., 'pose_translation_l2': .1, 'mIoU': .3,
               'pixel_accuracy': .7,
               'class_iou': {name: None for name in SCANNET20_NAMES}}
    report = draw_report(np.zeros((256, 256, 3), np.uint8), depth, depth,
                         np.isfinite(depth) & (depth > 0),
                         np.zeros((2, 2), np.uint8), np.zeros((2, 2), np.uint8),
                         metrics, 'self-test')
    assert report.shape == (700, 1780, 3)
    print('self-test passed')


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=False, default='')
    parser.add_argument('--count', type=int, default=10)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--output-dir', default='')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if not args.checkpoint:
        parser.error('--checkpoint is required')
    if args.count < 1:
        parser.error('--count must be positive')
    checkpoint = torch.load(args.checkpoint, map_location='cpu')
    training = checkpoint.get('args', {})
    if training.get('dataset') != 'sens':
        raise ValueError('This visualizer expects a checkpoint trained with --dataset sens')
    dataset = ScannetSens(training['data_root'], training['split_file'], 'test',
                          training['index_dir'], training['label_table'],
                          training['frame_stride'], training['frame_gap'],
                          seed=training['seed'])
    if len(dataset) < args.count:
        raise ValueError(f'Test split has only {len(dataset)} samples')
    indices = np.random.default_rng(args.seed).choice(len(dataset), args.count,
                                                      replace=False).tolist()
    output_dir = args.output_dir or os.path.join(os.path.dirname(args.checkpoint),
                                                 'visualizations-test')
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device(args.device)
    dtype = torch.bfloat16 if device.type == 'cuda' else torch.float32
    cfg = UnifiedSceneConfig(**checkpoint.get('config', {}))
    encoder = load_scene_encoder(training['encoder_ckpt'], device=device, dtype=dtype).eval()
    model = UnifiedSceneAutoencoder(cfg).to(device).eval()
    model.load_state_dict(checkpoint['model'])
    records, total_confusion = [], torch.zeros(21, 21, dtype=torch.int64)
    for number, index in enumerate(indices, 1):
        sample = dataset[index]
        batch = {k: v.to(device) for k, v in collate([sample]).items()}
        mixed = torch.autocast('cuda', dtype=dtype) if device.type == 'cuda' else nullcontext()
        with mixed:
            scene = encoder(batch['imgs'], batch['intrinsics'])
            output = model(scene, reconstruction_size=(cfg.latent_grid, cfg.latent_grid))
        size = output['xyz'].shape[-2:]
        _, target_depth, labels, valid = resize_targets(batch, size)
        target_points = world_points(target_depth, batch['intrinsics'],
                                     batch['extrinsics'], batch['imgs'].shape[-2:])
        pred_points = output['xyz'].float()
        pred_depth = camera_depth(pred_points, batch['extrinsics'].float())
        pred_labels = output['semantic_logits'].argmax(2)
        view = 2
        metrics, confusion = image_metrics(
            pred_points[0, view], target_points[0, view].float(), pred_depth[0, view],
            target_depth[0, view], valid[0, view], output['camera'][0, view].float(),
            batch['extrinsics'][0, view].float(), pred_labels[0, view], labels[0, view])
        total_confusion += confusion.cpu()
        scan, frames = dataset.frame_ids(index)
        scene_name = dataset.scans[scan]['scene']
        frame = frames[view]
        filename = f'{number:02d}-{scene_name}-frame-{frame:06d}.png'
        rgb = ((sample['imgs'][view].permute(1, 2, 0).numpy() + 1) * 127.5).clip(0, 255).astype(np.uint8)
        report = draw_report(rgb, target_depth[0, view].cpu().numpy(),
                             pred_depth[0, view].cpu().numpy(), valid[0, view].cpu().numpy(),
                             labels[0, view].cpu().numpy(), pred_labels[0, view].cpu().numpy(),
                             metrics, f'{scene_name} / frame {frame} / dataset index {index}')
        if not cv2.imwrite(os.path.join(output_dir, filename), report):
            raise OSError('Failed to write ' + filename)
        records.append(dict(image=filename, dataset_index=index, scene=scene_name,
                            frame=frame, metrics=metrics))
        print(f'[{number}/{args.count}] saved {filename}', flush=True)
    intersection = total_confusion.diag().float()[1:]
    union = (total_confusion.sum(0) + total_confusion.sum(1)).float()[1:] - intersection
    class_iou = intersection / union.clamp_min(1)
    present = union > 0
    summary = dict(checkpoint=os.path.abspath(args.checkpoint), seed=args.seed,
                   selected_images=records,
                   selected_semantic_summary={
                       'mIoU': class_iou[present].mean().item() if present.any() else 0.,
                       'pixel_accuracy': (intersection.sum()
                                          / total_confusion[1:].sum().clamp_min(1)).item(),
                       'class_iou': {name: (class_iou[i].item() if present[i] else None)
                                     for i, name in enumerate(SCANNET20_NAMES)}})
    atomic_json(os.path.join(output_dir, 'visualization-summary.json'), summary)
    print('saved ' + output_dir, flush=True)


if __name__ == '__main__':
    main()
