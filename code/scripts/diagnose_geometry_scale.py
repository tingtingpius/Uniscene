"""Observed-only scale candidates on real frozen geometry; GT is scoring only."""
import argparse
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.train_unified_scene import collate
from scripts.unified_eval_metrics import depth_sums, depth_result
from uni3r.asg_v2 import Uni3RGeometryBackbone, GeometryAdapter
from uni3r.datasets.scannet_sens import ScannetSens
from uni3r.joint_alignment import estimate_metric_scale
from uni3r.geometry_registration import observed_anchors, register_observed_geometry, transform_points


def registration(extrinsics, requested):
    c2w = torch.eye(4, device=requested.device).expand(*extrinsics.shape[:2], 4, 4).clone()
    c2w[..., :3, :] = extrinsics[..., :3, :].float()
    c2w = torch.linalg.inv(c2w)
    bp = (c2w[:, 1, :3, 3] - c2w[:, 0, :3, 3]).norm(dim=-1)
    bm = (requested[:, 1, :3, 3] - requested[:, 0, :3, 3]).norm(dim=-1)
    scale = bm / bp.clamp_min(1e-8)
    rot = requested[:, 0, :3, :3] @ c2w[:, 0, :3, :3].transpose(-1, -2)
    trans = requested[:, 0, :3, 3] - scale[:, None] * torch.einsum('bij,bj->bi', rot, c2w[:, 0, :3, 3])
    return scale, rot, trans


def camera_depth(points, poses):
    return torch.einsum('bvij,bvhwj->bvhwi', poses[..., :3, :3].transpose(-1, -2),
                        points - poses[..., :3, 3][:, :, None, None])[..., 2]


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--count', type=int, default=8)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    device = 'cuda'
    backbone = Uni3RGeometryBackbone('checkpoints/pretrained_models/arbitrary_views.pth', device, torch.bfloat16)
    geometry = GeometryAdapter().to(device).eval().requires_grad_(False)
    geometry.load_state_dict(torch.load('checkpoints/stage1g/checkpoint-stage1g-last.pt', map_location='cpu')['geometry'])
    data = ScannetSens('data/scannet/scans', 'configs/scannet_full_split.json', split='val',
                       cache_dir='cache/sens_index_full')
    indices = json.loads(Path('runs/vb_scalefix_from145k/validation_manifest.json').read_text())['indices']
    rows = []
    totals = {}
    for index in indices[:args.count]:
        batch = {k: v.to(device) for k, v in collate([data[index]]).items()}
        im, k, p = (batch[name] for name in ['imgs', 'intrinsics', 'extrinsics'])
        with torch.autocast('cuda', dtype=torch.bfloat16):
            tok2, start2 = backbone.encode_tokens(im[:, :2].to(torch.bfloat16), k[:, :2].to(torch.bfloat16))
            out2 = backbone.decode_heads(tok2, im[:, :2].to(torch.bfloat16), None, start2)
            tok3, start3 = backbone.encode_tokens(im.to(torch.bfloat16), k.to(torch.bfloat16))
            latent, _, layout = geometry.encoder(tok3, start3, sample=False)
            decoded = geometry.decoder(latent, layout)
            out3 = backbone.decode_heads(decoded, im.to(torch.bfloat16), None, start3)
        native_depth = out3['depth'][..., 0].float()
        s, rot, trans = registration(out3['extrinsics'], p)
        registered = s[:, None, None, None, None] * torch.einsum('bij,bvhwj->bvhwi', rot, out3['world_points'].float()) + trans[:, None, None, None]
        point_raw = camera_depth(out3['world_points'].float(), p)
        point_registered = camera_depth(registered, p)
        point_local = torch.einsum('bvij,bvhwj->bvhwi', out3['extrinsics'][..., :3, :3].float(), out3['world_points'].float())
        point_local += out3['extrinsics'][..., :3, 3].float()[:, :, None, None]
        ps_depth = estimate_metric_scale(native_depth[:, :2], im[:, :2], k, p)
        ps_point = estimate_metric_scale(point_local[..., 2][:, :2], im[:, :2], k, p)
        cases = dict(point_raw=point_raw, point_registered=point_registered,
                     depth_camera_scale=native_depth*s[:, None, None, None],
                     depth_photo_scale=native_depth*ps_depth,
                     point_local_photo=point_local[..., 2]*ps_point)
        anchors = observed_anchors(im[:, :2], k[:, :2], p[:, :2])
        fitted = register_observed_geometry(out3['world_points'].float(), anchors)
        cases['point_observed_sim3'] = camera_depth(transform_points(out3['world_points'], fitted), p)
        s2, _, _ = registration(out2['extrinsics'], p[:, :2])
        raw2 = out2['depth'][..., 0].float()
        ps2 = estimate_metric_scale(raw2, im[:, :2], k, p)
        cases['encoder2_depth_camera_scale'] = raw2*s2[:, None, None, None]
        cases['encoder2_depth_photo_scale'] = raw2*ps2
        row = dict(index=index, camera_scale=float(s), camera_scale_encoder2=float(s2),
                   photo_scale_depth=float(ps_depth), photo_scale_point=float(ps_point), photo_scale_encoder2=float(ps2))
        row.update(registered_scale=float(fitted['scale'][0]), matches=fitted['matches'][0],
                   registered_valid=bool(fitted['valid'][0]), residual_m=fitted['residual_m'][0])
        row['anchor_debug']={key:value for key,value in anchors[0].items() if key not in ['pixels','points']}
        for name, depth in cases.items():
            valid = batch['valid_mask'][:, :depth.shape[1]]
            gt = batch['depth'][:, :depth.shape[1]]
            sums = depth_sums(depth, gt, valid)[0]
            totals[name] = totals.get(name, torch.zeros_like(sums)) + sums
            row[name] = depth_result(sums)
        rows.append(row)
        print(json.dumps(row), flush=True)
    result = dict(samples=len(rows), source='posterior real G, not Wan generation',
                  aggregate={k:depth_result(v) for k,v in totals.items()}, rows=rows)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(result, indent=2)+'\n')
    print('FINISHED', json.dumps(result['aggregate']), flush=True)


if __name__ == '__main__':
    main()
