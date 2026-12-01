"""CPU checks for camera rotations, all appearance metrics, and resume migration."""
import argparse
import ast
import copy
import importlib.util
import math
from pathlib import Path
from types import SimpleNamespace
import torch
import torch.nn.functional as F


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',required=True)
    args=parser.parse_args()
    root=Path(args.root)
    for relative in ['scripts/train_v3.py','uni3r/unified_v3.py','uni3r/v3_inference.py','uni3r/v3_selection.py']:
        compile((root/relative).read_text(),str(root/relative),'exec')
    tree=ast.parse((root/'uni3r/unified_v3.py').read_text())
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='UnifiedV3')
    fn=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='camera_rays')
    ns=dict(torch=torch,F=F,TILE_GRID=32)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[])),'camera_rays','exec'),ns)
    k=torch.tensor([[200.,0.,128.],[0.,180.,128.],[0.,0.,1.]]).repeat(2,3,1,1)
    yy,xx=torch.meshgrid(torch.arange(32)*8+4,torch.arange(32)*8+4,indexing='ij')
    pixels=torch.stack([xx,yy,torch.ones_like(xx)],-1).reshape(-1,3).float().T
    for angle in [0.,45.,90.,-35.]:
        a=math.radians(angle)
        rotation=torch.tensor([[math.cos(a),0.,math.sin(a)],[0.,1.,0.],[-math.sin(a),0.,math.cos(a)]])
        pose=torch.eye(4).repeat(2,3,1,1)
        pose[:,:,:3,:3]=rotation
        pose[:,:,:3,3]=torch.tensor([.5,-.25,1.2])
        actual=ns['camera_rays'](SimpleNamespace(),k,pose)
        cam=torch.linalg.inv(k)@pixels
        directions=F.normalize((rotation@cam).transpose(-1,-2).reshape(2,3,32,32,3),dim=-1)
        moments=torch.cross(pose[:,:,:3,3][:,:,None,None].expand_as(directions),directions,dim=-1)
        expected=torch.cat([directions,moments],-1).permute(0,4,1,2,3)
        expected=torch.cat([expected]*3,dim=-1)
        assert torch.allclose(actual,expected,atol=1e-6),angle
    spec=importlib.util.spec_from_file_location('candidate_selection',root/'uni3r/v3_selection.py')
    selection=importlib.util.module_from_spec(spec);spec.loader.exec_module(selection)
    result=dict(target=dict(geometry=dict(median_aligned={'delta_1.25':.9,'AbsRel':.1}),
                            semantics={'mIoU':.44}),
                target_rgb={'PSNR':17.,'SSIM':.58,'LPIPS-VGG':.4,'LPIPS-Alex':.32})
    untouched=copy.deepcopy(result)
    score,appearance,_=selection.validation_score(result)
    assert math.isclose(score,1.24+appearance)
    assert result==untouched
    for metric,delta in [('PSNR',1.),('SSIM',.03),('LPIPS-VGG',-.06),('LPIPS-Alex',-.06)]:
        better=copy.deepcopy(result);better['target_rgb'][metric]+=delta
        other,app,_=selection.validation_score(better)
        assert other>score and app>appearance,metric
    bad=copy.deepcopy(result);bad['target_rgb']['PSNR']=float('nan')
    try:selection.validation_score(bad)
    except ValueError:pass
    else:raise AssertionError('Nonfinite metric accepted')
    old=dict(early={'best_score':1.3,'best_miou':.4,'best_flow':.05,'significant':1.3,'no_improve':4})
    fresh,reset=selection.restored_early_state(old)
    assert reset and fresh['no_improve']==0 and fresh['significant']==-float('inf')
    updated=dict(early=dict(fresh,best_score=score,best_appearance=appearance,significant=score,no_improve=2),
                 camera_rays_contract=selection.CAMERA_RAYS_CONTRACT,selection_contract=selection.SELECTION_CONTRACT)
    restored,reset=selection.restored_early_state(updated)
    assert not reset and restored==updated['early']
    restored['no_improve']=0
    assert updated['early']['no_improve']==2
    print('PASS: rotated/translated cameras, multi-batch/multi-view layout, PSNR/SSIM/both LPIPS directions, unchanged metric units, finite guards, one-time early-state migration')


if __name__=='__main__':main()
