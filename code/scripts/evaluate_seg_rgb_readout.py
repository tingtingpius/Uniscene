"""Compare generated SegRGB readouts on an existing frozen manifest.

This diagnostic leaves the running unified evaluator and its progress untouched.
No weights, prompts, sources, generation seeds, or metric formulas are changed.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.distributed as dist

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.evaluate_unified_models import VisionBanana, file_hash
from scripts.unified_eval_metrics import SPEC, SPEC_HASH, atomic_json, confusion_matrix, semantic_result
from uni3r.datasets.semantic_prompt import SCANNET20_COLORS, segrgb_to_labelmap

PALETTE = np.asarray([(0, 0, 0), *SCANNET20_COLORS], dtype=np.float32)


def decode_colors(seg, reject):
    """seg [...,H,W,3], floats in [-1,1]; invalid RGB always yields void."""
    a = seg.detach().float().cpu().numpy()
    invalid = ~np.isfinite(a).all(-1)
    a = np.nan_to_num(a, nan=-1, posinf=1, neginf=-1)
    if reject:
        labels = segrgb_to_labelmap(a, void_dist=48.0, black_dist=8.0)
    else:
        rgb = np.clip(a * 127.5 + 127.5, 0, 255)
        labels = ((rgb[..., None, :] - PALETTE) ** 2).sum(-1).argmin(-1).astype(np.uint8)
    labels[invalid] = 0
    return torch.from_numpy(labels).to(seg.device).long()


def self_test():
    exact = torch.from_numpy(PALETTE / 127.5 - 1).reshape(1, 21, 3)
    ids = torch.arange(21).reshape(1, 21)
    assert torch.equal(decode_colors(exact, False), ids)
    assert torch.equal(decode_colors(exact, True), ids)
    white = torch.ones(1, 1, 3)
    assert int(decode_colors(white, True)[0, 0]) == 0
    assert int(decode_colors(white, False)[0, 0]) > 0
    bad = torch.full((1, 1, 3), float('nan'))
    assert int(decode_colors(bad, False)[0, 0]) == int(decode_colors(bad, True)[0, 0]) == 0
    gt = torch.tensor([[1, 1]])
    pred = torch.tensor([[1, 0]])
    result = semantic_result(confusion_matrix(pred, gt))
    assert result['pixel_accuracy'] == .5 and result['predicted_void_fraction'] == .5
    print('PASS: fixed palette, rejection, invalid RGB, void penalties', flush=True)


class CaptureSegRGB(VisionBanana):
    @torch.no_grad()
    def predict_with_seg(self, observed, intr, poses):
        from uni3r.asg_latent import vae_decode_views
        saved = []
        sample = self.flow.sample

        def capture(*a, **kw):
            out = sample(*a, **kw)
            saved.append(out)
            return out

        self.flow.sample = capture
        try:
            rgb, depth, labels = self.predict(observed, intr, poses)
        finally:
            self.flow.sample = sample
        assert len(saved) == 1 and saved[0].shape[-1] == 96
        seg = vae_decode_views(self.flow.vae, saved[0][..., 64:96].to(torch.bfloat16)).float()
        return labels, seg


def rgb_array(x):
    return ((x.detach().float().cpu().clamp(-1, 1).permute(1, 2, 0).numpy() + 1) * 127.5).round().astype(np.uint8)


def panel(directory, sample, images, gt_labels, seg, nearest, rejected, head):
    directory.mkdir(parents=True, exist_ok=True)
    size, header = 256, 30
    image = Image.new('RGB', (6 * size, 3 * (size + header)), 'white')
    draw = ImageDraw.Draw(image)
    for view in range(3):
        role = 'OBS1' if view == 0 else 'OBS2' if view == 1 else 'TARGET'
        raw = rgb_array(seg[0, view])
        Image.fromarray(raw).save(directory / f'{sample}_{role}_generated_seg_rgb.png')
        items = [(f'{role}: scene RGB (GT)', rgb_array(images[0, view])),
                 ('GT semantic colors', PALETTE[gt_labels[0, view].cpu().numpy()].astype(np.uint8)),
                 ('RAW generated SegRGB', raw),
                 ('Nearest palette (including black)', PALETTE[nearest[view].cpu().numpy()].astype(np.uint8)),
                 ('Threshold decode (48 / 8)', PALETTE[rejected[view].cpu().numpy()].astype(np.uint8)),
                 ('Auxiliary head (old readout)', PALETTE[head[0, view].cpu().numpy()].astype(np.uint8))]
        for column, (label, pixels) in enumerate(items):
            x, y = column * size, view * (size + header)
            draw.text((x + 3, y + 5), label, fill='black')
            image.paste(Image.fromarray(pixels), (x, y + header))
    image.save(directory / f'{sample}_comparison.png')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', default='./runs/vb_fullscene_400k/checkpoint-stage3-step-00145000.pt')
    p.add_argument('--manifest', default='configs/evaluation_unified_v1_smoke.json')
    p.add_argument('--output', default='')
    p.add_argument('--panel-dir', default='')
    p.add_argument('--data-root', default='data/scannet/scans')
    p.add_argument('--index-dir', default='cache/sens_index_full')
    p.add_argument('--split-file', default='configs/scannet_full_split.json')
    p.add_argument('--label-table', default='configs/scannetv2-labels.combined.tsv')
    p.add_argument('--uni3r-checkpoint', default='checkpoints/pretrained_models/arbitrary_views.pth')
    p.add_argument('--wan-checkpoint', default='checkpoints/Wan2.1-I2V-14B-480P')
    p.add_argument('--vae-checkpoint', default='checkpoints/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth')
    p.add_argument('--self-test', action='store_true')
    args = p.parse_args()
    if args.self_test:
        self_test()
        return
    if not args.output:
        p.error('--output is required')
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '0,1,2,3':
        p.error('This diagnostic is authorized only on GPUs 0,1,2,3')
    os.chdir(ROOT)
    manifest = json.loads(Path(args.manifest).read_text(encoding='utf-8'))
    assert manifest['protocol'] == SPEC and manifest['protocol_sha256'] == SPEC_HASH
    assert manifest['split_sha256'] == file_hash(args.split_file)
    assert manifest['label_table_sha256'] == file_hash(args.label_table)
    from uni3r.datasets.scannet_sens import ScannetSens
    from scripts.train_unified_scene import collate
    from uni3r.asg_latent import vae_encode_views, vae_decode_views
    from uni3r.asg_v2 import semantic_labels_to_rgb
    data = ScannetSens(args.data_root, args.split_file, split=manifest['split'],
                       cache_dir=args.index_dir, label_table=args.label_table,
                       frame_stride=10, frame_gap=20, seed=0)
    world, rank = int(os.environ.get('WORLD_SIZE', '1')), int(os.environ.get('RANK', '0'))
    assert world == 4 and len(manifest['samples']) == 4, 'This bounded diagnostic requires four samples and four ranks'
    device = torch.device('cuda', int(os.environ.get('LOCAL_RANK', '0')))
    torch.cuda.set_device(device)
    dist.init_process_group('nccl')
    model = CaptureSegRGB(args, device, rank, world)
    print('MODEL_READY', rank, 'step', model.global_step, flush=True)
    sample = manifest['samples'][rank]
    scan, frames = data.frame_ids(sample['index'], epoch=0)
    assert data.scans[scan]['scene'] == sample['scan'] and list(frames) == sample['frames']
    batch = collate([data[sample['index']]])
    images = batch['imgs'].to(device)
    intr, poses = batch['intrinsics'].to(device), batch['extrinsics'].to(device)
    gt = batch['labelmap'].to(device).long()
    with torch.no_grad():
        head, seg = model.predict_with_seg(images[:, :2], intr, poses)
        nearest = decode_colors(seg[0].permute(0, 2, 3, 1), False)
        rejected = decode_colors(seg[0].permute(0, 2, 3, 1), True)
        gt_seg = semantic_labels_to_rgb(gt).float() / 127.5 - 1
        gt_latent = vae_encode_views(model.flow.vae, gt_seg)
        roundtrip = vae_decode_views(model.flow.vae, gt_latent.to(torch.bfloat16)).float()
        rt_nearest = decode_colors(roundtrip[0].permute(0, 2, 3, 1), False)
        rt_rejected = decode_colors(roundtrip[0].permute(0, 2, 3, 1), True)
    labels = dict(auxiliary_head=head[0], generated_rgb_nearest_palette=nearest,
                  generated_rgb_threshold_48_8=rejected,
                  gt_vae_roundtrip_nearest_palette=rt_nearest,
                  gt_vae_roundtrip_threshold_48_8=rt_rejected)
    stats = {name: {role: torch.zeros(21, 21, device=device, dtype=torch.float64)
                    for role in ['observed', 'target']} for name in labels}
    for name, prediction in labels.items():
        for role, views in [('observed', [0, 1]), ('target', [2])]:
            for view in views:
                stats[name][role] += confusion_matrix(prediction[view], gt[0, view])
    if args.panel_dir:
        panel(Path(args.panel_dir), f"{sample['scan']}_sample{sample['index']}", images, gt,
              seg, nearest, rejected, head)
    print('SAMPLE_COMPLETE', rank, sample['scan'], flush=True)
    for group in stats.values():
        for matrix in group.values():
            dist.all_reduce(matrix)
    if rank == 0:
        result = dict(protocol=SPEC, protocol_sha256=SPEC_HASH,
                      manifest=str(Path(args.manifest).resolve()), manifest_sha256=file_hash(args.manifest),
                      checkpoint=args.checkpoint, global_step=model.global_step,
                      samples=4, observed_views=8, target_views=4,
                      inference_steps=SPEC['inference_steps'], generation_seed=SPEC['generation_seed'],
                      evaluator_sha256=file_hash(__file__),
                      model_evaluator_sha256=file_hash(ROOT / 'scripts/evaluate_unified_models.py'),
                      metric_implementation_sha256=file_hash(ROOT / 'scripts/unified_eval_metrics.py'),
                      palette=PALETTE.astype(int).tolist(),
                      readout_rules=dict(generated_rgb_nearest_palette='RGB L2 nearest of 21 colors including black; no rejection threshold',
                                         generated_rgb_threshold_48_8='RGB L2 nearest of 20 classes; nearest distance>48 or black distance<8 yields void',
                                         invalid_rgb='any nonfinite component yields void',
                                         gt_vae_roundtrip='GT colors only diagnostic, not a model condition',
                                         role='bounded readout comparison, not the full test result'))
        result['readouts'] = {name: {role: semantic_result(matrix) for role, matrix in group.items()}
                              for name, group in stats.items()}
        atomic_json(args.output, result)
        print('READOUT_RESULTS', json.dumps(result['readouts'], ensure_ascii=False), flush=True)
        print('SAVED', args.output, flush=True)
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
