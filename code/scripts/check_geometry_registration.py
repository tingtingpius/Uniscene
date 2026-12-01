"""CPU checks: metric triangulation, Sim(3), degeneracy, and gradient paths."""
from pathlib import Path
import sys
import math
import warnings
from types import SimpleNamespace

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'submodules/vggt'))
from uni3r.geometry_registration import observed_anchors, register_observed_geometry, transform_points, photometric_scale
from uni3r.geometry_registration import transform_extrinsics


def main():
    torch.set_num_threads(1)
    rng = np.random.default_rng(123)
    frame = rng.integers(0, 255, (128,128,3), dtype=np.uint8)
    frame = cv2.GaussianBlur(frame,(3,3),.5)
    shifted = cv2.warpAffine(frame, np.array([[1,0,-8],[0,1,0]],np.float32), (128,128))
    images = torch.tensor(np.stack([frame,shifted]).transpose(0,3,1,2)).float()[None]/127.5-1
    k = torch.tensor([[100.,0,64],[0,100,64],[0,0,1]]).expand(1,2,3,3).clone()
    poses = torch.eye(4).expand(1,2,4,4).clone();poses[:,1,0,3]=.2
    anchors = observed_anchors(images,k,poses)
    assert len(anchors[0]['points'])>20
    assert np.abs(np.median(anchors[0]['points'][:,2])-2.5)<.05
    y,x = torch.meshgrid(torch.arange(128),torch.arange(128),indexing='ij')
    world = torch.stack([(x-64)/100*2.5,(y-64)/100*2.5,torch.full_like(x,2.5,dtype=torch.float)],-1)[None,None].expand(1,2,128,128,3).clone()
    world[:,1,...,0]+=.2
    theta=.2
    rotation=torch.tensor([[math.cos(theta),-math.sin(theta),0],[math.sin(theta),math.cos(theta),0],[0,0,1]])
    offset=torch.tensor([.1,.2,.3])
    native=((world-offset)@rotation/3).requires_grad_()
    fitted=register_observed_geometry(native,anchors)
    corrected=transform_points(native,fitted)
    assert bool(fitted['valid'][0])
    assert abs(float(fitted['scale'][0])-3)<.05
    assert (corrected-world).abs().mean()<.03
    corrected.square().mean().backward();assert torch.isfinite(native.grad).all() and native.grad.abs().max()>0
    same=poses.clone();same[:,1]=same[:,0]
    empty=observed_anchors(images,k,same)
    assert len(empty[0]['points'])==0
    invalid=register_observed_geometry(native,empty)
    assert not bool(invalid['valid'][0]) and float(invalid['scale'][0])==1
    assert torch.allclose(transform_points(native,invalid),native)
    photo=photometric_scale(world/3,images,k,poses)
    assert bool(photo['valid'][0]) and abs(float(photo['scale'][0])-3)<.12,photo
    unknown=photometric_scale(world,torch.zeros_like(images),k,same)
    assert not bool(unknown['valid'][0]) and float(unknown['scale'][0])==1
    try:
        observed_anchors(images.expand(1,3,3,128,128),k,poses)
    except (RuntimeError,ValueError): pass
    else: raise AssertionError('Target image input must be rejected')
    # Exercise the production readout with perfect native geometry in another gauge.
    from uni3r.joint_alignment import generated_geometry
    from vggt.utils.pose_enc import extri_intri_to_pose_encoding
    poses3=poses[:,0:1].expand(1,3,4,4).clone();poses3[:,1]=poses[:,1];poses3[:,2,0,3]=.1
    k3=k[:,0:1].expand(1,3,3,3).clone()
    plane=world[:,0:1].expand(1,3,128,128,3).clone()
    plane[:,1]=world[:,1];plane[:,2,...,0]+=.1
    native3=((plane-offset)@rotation/3).requires_grad_()
    native_c2w=poses3.clone();native_c2w[...,:3,:3]=rotation.T@poses3[...,:3,:3]
    native_c2w[...,:3,3]=(poses3[...,:3,3]-offset)@rotation/3
    enc=extri_intri_to_pose_encoding(torch.linalg.inv(native_c2w)[...,:3,:],k3,(128,128))
    bb=SimpleNamespace(vggt=SimpleNamespace(point_head=lambda *a,**kw:(native3,None),camera_head=lambda *a:[enc]))
    adapter=SimpleNamespace(decoder=lambda *a:None)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        output=generated_geometry(bb,adapter,torch.zeros(1,16,3,32,32),SimpleNamespace(patch_start_idx=5),
                                  (128,128),poses3,anchors,images,k3)
    assert bool(output['registration']['valid'][0])
    assert abs(float(output['depth'].mean())-2.5)<.05
    assert (output['points']-plane).abs().mean()<.03
    assert (output['extrinsics']-torch.linalg.inv(poses3)[...,:3,:]).abs().max()<.05
    output['depth'].mean().backward();assert native3.grad is not None and native3.grad.abs().max()>0
    print('PASS: calibrated observations recover metric scale; shared Sim(3), input gradients, explicit degenerate identity')


if __name__=='__main__': main()
