"""Metric units, CD convention and fused two-camera coordinate checks."""
import sys
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from uni3r.pointcloud_metrics import depth_to_points,chamfer_and_fscore

gt=torch.tensor([[0.,0.,0.],[1.,0.,0.]])
perfect=chamfer_and_fscore(gt,gt)
assert perfect['accuracy']==perfect['completeness']==perfect['chamfer']==0
assert perfect['fscore']==1
partial=chamfer_and_fscore(gt[:1],gt)
assert partial['accuracy']==0 and partial['completeness']==.5 and partial['chamfer']==.25
offset=chamfer_and_fscore(torch.tensor([[.25,0.,0.]]),torch.zeros(1,3))
assert offset['accuracy']==offset['completeness']==offset['chamfer']==.25

intr=torch.eye(3);pose1=torch.eye(4);pose2=torch.eye(4);pose2[0,3]=1
truth=torch.cat([depth_to_points(torch.tensor([[2.]]),intr,p) for p in (pose1,pose2)])
torch.testing.assert_close(truth,torch.tensor([[0.,0.,2.],[1.,0.,2.]]))
relative=torch.tensor([1.,2.]);gt_depth=torch.tensor([2.,2.])
common_scale=gt_depth.median()/relative.median()
pred=torch.cat([depth_to_points((relative[i]*common_scale).reshape(1,1),intr,p)
                for i,p in enumerate((pose1,pose2))])
drift=chamfer_and_fscore(pred,truth)
assert drift['chamfer']>0
assert abs(drift['chamfer']-.5*(drift['accuracy']+drift['completeness']))<1e-7
print('PASS Accuracy/Completeness/CD Euclidean metres, half-sum convention, c2w fusion and shared-scale drift')
