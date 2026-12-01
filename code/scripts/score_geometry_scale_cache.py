"""Evaluate observed-only calibration candidates on saved genuine predictions."""
from pathlib import Path
import sys
import argparse
import json
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from uni3r.geometry_registration import observed_anchors,register_observed_geometry,transform_points,photometric_scale,register_first_camera_scale
from scripts.unified_eval_metrics import depth_sums,depth_result


def local_depth(points,poses):
    return torch.einsum('bvij,bvhwj->bvhwi',poses[...,:3,:3].transpose(-1,-2),points-poses[...,:3,3][:,:,None,None])[...,2]


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--cache',required=True);ap.add_argument('--output',required=True)
    args=ap.parse_args();torch.set_num_threads(2)
    sums={};rows=[]
    for p in sorted(Path(args.cache).glob('*.npz')):
        with np.load(p) as f:
            batch={k:torch.from_numpy(f[k]).cuda() for k in f.files}
        cloud,images,k,poses=(batch[x] for x in ['points','images','intrinsics','poses'])
        anchors=observed_anchors(images[:,:2],k[:,:2],poses[:,:2])
        registration=register_observed_geometry(cloud,anchors)
        tri=transform_points(cloud,registration)
        scalar=register_first_camera_scale(cloud,anchors,poses[:,0])
        photo=photometric_scale(cloud,images[:,:2],k[:,:2],poses[:,:2])
        tri_photo=photometric_scale(tri,images[:,:2],k[:,:2],poses[:,:2])
        origin=poses[:,0,:3,3][:,None,None,None]
        cases=dict(raw=cloud,tri=tri,photo=origin+(cloud-origin)*photo['scale'][:,None,None,None,None],
                   tri_photo=origin+(tri-origin)*tri_photo['scale'][:,None,None,None,None],scalar=transform_points(cloud,scalar))
        row=dict(index=p.stem,tri_valid=bool(registration['valid'][0]),tri_scale=float(registration['scale'][0]),matches=registration['matches'][0],
                 photo_valid=bool(photo['valid'][0]),photo_scale=float(photo['scale'][0]),photo_error=photo['error'][0],
                 tri_photo_scale=float(tri_photo['scale'][0]),tri_photo_valid=bool(tri_photo['valid'][0]))
        row.update(scalar_scale=float(scalar['scale'][0]),scalar_valid=bool(scalar['valid'][0]),scalar_spread=scalar['residual_m'][0])
        for name,points in cases.items():
            depth=local_depth(points,poses)
            for role,views in [('observed',[0,1]),('target',[2])]:
                score=depth_sums(depth[:,views],batch['gt_depth'][:,views],batch['valid'][:,views])[0]
                key=name+'_'+role;sums[key]=sums.get(key,torch.zeros_like(score))+score
                row[key]=depth_result(score)
        rows.append(row);print(json.dumps(row),flush=True)
    result=dict(samples=len(rows),gt_used_only_for_scoring=True,metrics={key:depth_result(value) for key,value in sums.items()},rows=rows)
    Path(args.output).write_text(json.dumps(result,indent=2)+'\n')
    print('FINISHED',json.dumps(result['metrics']),flush=True)


if __name__=='__main__':main()
