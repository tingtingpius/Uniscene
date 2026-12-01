"""Paired geometry readouts from exactly the same generated G, no GT fitting."""
from pathlib import Path
import argparse
import json
import os
import sys
import time
import numpy as np

import torch
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.evaluate_joint_alignment import AlignedVisionBanana
from scripts.train_unified_scene import collate
from scripts.unified_eval_metrics import depth_sums, depth_result
from uni3r.datasets.scannet_sens import ScannetSens
from uni3r.geometry_registration import observed_anchors, register_observed_geometry, transform_points
from uni3r import joint_alignment


def camera_depth(points, poses):
    return torch.einsum('bvij,bvhwj->bvhwi', poses[..., :3, :3].transpose(-1, -2),
                        points - poses[..., :3, 3][:, :, None, None])[..., 2]


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--count', type=int, default=16)
    parser.add_argument('--cache-dir', default='')
    args = parser.parse_args()
    args.uni3r_checkpoint = 'checkpoints/pretrained_models/arbitrary_views.pth'
    args.lseg_checkpoint = 'checkpoints/pretrained_models/demo_e200.ckpt'
    args.wan_checkpoint = 'checkpoints/Wan2.1-I2V-14B-480P'
    args.vae_checkpoint = 'checkpoints/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth'
    rank, world = int(os.environ['RANK']), int(os.environ['WORLD_SIZE'])
    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    torch.cuda.set_device(device)
    torch.set_num_threads(2)
    dist.init_process_group('nccl')
    model = AlignedVisionBanana(args, device, rank, world)
    data = ScannetSens('data/scannet/scans', 'configs/scannet_full_split.json', split='val',
                       cache_dir='cache/sens_index_full')
    indices = json.loads(Path('runs/vb_scalefix_from145k/validation_manifest.json').read_text())['indices'][:args.count]
    assert len(indices)%world == 0
    totals = {name:{role:torch.zeros(6, device=device, dtype=torch.float64) for role in ['observed','target']}
              for name in ['raw','raw_median_aligned','observed_sim3','observed_sim3_median_aligned']}
    rows = []
    original = joint_alignment.generated_geometry
    captured = {}
    def capture(*a, **kw):
        result = original(*a, **kw)
        captured['geometry'] = result
        return result
    joint_alignment.generated_geometry = capture
    start = time.monotonic()
    for index in indices[rank::world]:
        batch = {k:v.to(device) for k,v in collate([data[index]]).items()}
        im, k, p = (batch[n] for n in ['imgs','intrinsics','extrinsics'])
        # Only two observed images/cameras enter calibration.
        anchors = observed_anchors(im[:, :2], k[:, :2], p[:, :2])
        rgb, depth, labels = model.predict(im[:, :2], k, p)
        native = captured['geometry'].get('native_points',captured['geometry']['points'])
        if args.cache_dir:
            folder=Path(args.cache_dir);folder.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(folder/f'{index:06d}.npz',points=native.float().cpu().numpy(),
                                images=im.float().cpu().numpy(),intrinsics=k.float().cpu().numpy(),poses=p.float().cpu().numpy(),
                                gt_depth=batch['depth'].cpu().numpy(),valid=batch['valid_mask'].cpu().numpy())
        registration = register_observed_geometry(native, anchors)
        aligned = camera_depth(transform_points(native, registration), p)
        row = dict(index=index, matches=registration['matches'][0], valid=bool(registration['valid'][0]),
                   scale=float(registration['scale'][0]), residual_m=registration['residual_m'][0])
        for name, pred, median in [('raw',depth,False),('raw_median_aligned',depth,True),
                                  ('observed_sim3',aligned,False),('observed_sim3_median_aligned',aligned,True)]:
            for role, views in [('observed',[0,1]),('target',[2])]:
                sums = torch.zeros(6, device=device, dtype=torch.float64)
                for view in views:
                    sums += depth_sums(pred[:,view],batch['depth'][:,view],batch['valid_mask'][:,view],median)[0]
                totals[name][role] += sums
                row[f'{name}_{role}'] = depth_result(sums)
        rows.append(row)
        print('SCALE_DIAG',rank,json.dumps(row), 'seconds',time.monotonic()-start,flush=True)
    for values in totals.values():
        for value in values.values(): dist.all_reduce(value)
    gathered = [None]*world
    dist.all_gather_object(gathered, rows)
    if rank == 0:
        result = dict(checkpoint=args.checkpoint,samples=len(indices),split='val',
                      calibration='two observed RGB with known K/c2w; no target GT',
                      metrics={name:{role:depth_result(s) for role,s in values.items()} for name,values in totals.items()},
                      rows=sum(gathered,[]))
        Path(args.output).write_text(json.dumps(result,indent=2)+'\n')
        print('FINISHED',json.dumps(result['metrics']),flush=True)
    dist.destroy_process_group()


if __name__=='__main__': main()
