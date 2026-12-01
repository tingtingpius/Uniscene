"""Frozen official VGGT features and observation-only RGB/depth data."""
import sys,zlib
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from uni3r.datasets.scannet_sens import ScannetSens,register_depth
from uni3r.lseg_semantic_ablation import EpochOrder,sha,atomic_torch


class ObservedGeometryData(Dataset):
    def __init__(self,root,split_file,split,index_dir,label_table,seed=0):
        self.base=ScannetSens(root,split_file,split=split,cache_dir=index_dir,
            label_table=label_table,frame_stride=10,frame_gap=20,resolution=256,seed=seed,index_workers=4)
    def __len__(self):return len(self.base)
    def sample(self,index,epoch=0):
        sid,frames=self.base.frame_ids(index,epoch)
        return dict(index=int(index),scan=self.base.scans[sid]['scene'],frames=list(map(int,frames)))
    def __getitem__(self,key):
        epoch,index=key if isinstance(key,tuple) else (0,key)
        sid,frames=self.base.frame_ids(index,epoch);scan=self.base.scans[sid];scene=scan['scene']
        cw,ch,dw,dh=scan['dimensions'].tolist();k=scan['K_color'][:3,:3].copy()
        k[0]*=256/cw;k[1]*=256/ch
        transform=np.linalg.inv(scan['E_color'])@scan['E_depth'];images=[];depths=[]
        with (self.base.root/scene/(scene+'.sens')).open('rb') as stream:
            for frame in frames[:2]:
                offset,nc,nd=map(int,scan['offsets'][frame]);stream.seek(offset)
                rgb=cv2.imdecode(np.frombuffer(stream.read(nc),np.uint8),cv2.IMREAD_COLOR)
                raw=np.frombuffer(zlib.decompress(stream.read(nd)),'<u2').reshape(dh,dw)
                if rgb is None:raise ValueError(f'Unreadable observation {scene}/{frame}')
                rgb=cv2.resize(rgb,(256,256),interpolation=cv2.INTER_AREA)
                images.append((rgb[:,:,::-1].astype(np.float32)/127.5-1).transpose(2,0,1))
                depths.append(register_depth(raw.astype(np.float32)/scan['depth_shift'],scan['K_depth'][:3,:3],k,transform,256))
        poses=scan['poses'][list(frames[:2])]@scan['E_color'];poses=np.linalg.inv(poses[0])@poses
        depth=torch.from_numpy(np.stack(depths))
        return dict(images=torch.from_numpy(np.stack(images)),depth=depth,valid=depth>0,
            intrinsics=torch.from_numpy(np.stack([k]*2).astype(np.float32)),
            extrinsics=torch.from_numpy(poses.astype(np.float32)),index=int(index))


class FrozenVGGTGeometry(torch.nn.Module):
    """Retain official cross-view encoder and native depth decoder unchanged."""
    def __init__(self,checkpoint,device,image_size=518):
        super().__init__()
        if image_size%14:raise ValueError('VGGT input size must be divisible by its 14-pixel patch size')
        root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root/'submodules/vggt'))
        from vggt.models.vggt import VGGT
        from safetensors import safe_open
        print('VGGT_BUILD_FROZEN_MODEL',checkpoint,flush=True)
        self.model=VGGT(enable_camera=False,enable_point=False,enable_depth=True,enable_track=False)
        with safe_open(str(checkpoint),framework='pt',device='cpu') as f:
            selected={k:f.get_tensor(k) for k in f.keys() if k.startswith(('aggregator.','depth_head.'))}
            self.model.load_state_dict(selected,strict=True)
        del selected
        self.model.eval().requires_grad_(False).to(device)
        self.image_size=image_size;self.capture={}
        def capture(module,args):self.capture['features']=args[0]
        self.hook=self.model.depth_head.scratch.output_conv2[-1].register_forward_pre_hook(capture)
        self.metadata=dict(checkpoint=str(Path(checkpoint).resolve()),checkpoint_sha256=sha(checkpoint),
            image_size=image_size,feature_channels=32,official_hub_revision=('860abec7937da0a4c03c41d3c269c366e82abdf9' if Path(checkpoint).resolve().name=='f164acf60724910d8fe1578bb499d800850c7bb0948db7555c413f9fbe60467e' else None),
            source_sha256={str(p):sha(p) for p in [root/'submodules/vggt/vggt/models/vggt.py',root/'submodules/vggt/vggt/models/aggregator.py',root/'submodules/vggt/vggt/heads/dpt_head.py']})
        print('VGGT_FROZEN_MODEL_READY',flush=True)
    @torch.no_grad()
    def forward(self,observed):
        if observed.ndim!=5 or observed.shape[1:3]!=(2,3):raise ValueError('Only two observed RGBs may enter VGGT')
        b,v,_,h,w=observed.shape
        images=F.interpolate(((observed.float()+1)*.5).flatten(0,1),(self.image_size,self.image_size),
            mode='bilinear',align_corners=False,antialias=True).reshape(b,v,3,self.image_size,self.image_size)
        self.capture.clear()
        with torch.autocast('cuda',dtype=torch.bfloat16):tokens,patch_start=self.model.aggregator(images)
        layers=set(self.model.depth_head.intermediate_layer_idx)
        selected=[value.float() if i in layers else None for i,value in enumerate(tokens)]
        del tokens
        with torch.autocast('cuda',enabled=False):depth,_=self.model.depth_head(selected,images=images,patch_start_idx=patch_start,frames_chunk_size=None)
        feature=self.capture.pop('features').float()
        if feature.shape[1]!=32 or depth.shape!=(b,v,self.image_size,self.image_size,1):raise ValueError('Unexpected official VGGT head layout')
        feature=F.interpolate(feature,(h,w),mode='bilinear',align_corners=False).reshape(b,v,32,h,w)
        depth=F.interpolate(depth[...,0].flatten(0,1)[:,None],(h,w),mode='bilinear',align_corners=False).reshape(b,v,h,w)
        return feature,depth


_FROZEN_POINT_MODULE=None


def geometry_sums(pred,gt,valid,intrinsics,poses,index):
    """The same observation depth/point-cloud scorer used by the fixed baselines."""
    global _FROZEN_POINT_MODULE
    from scripts.unified_eval_metrics import depth_sums
    if _FROZEN_POINT_MODULE is None:
        import importlib.util
        spec=importlib.util.spec_from_file_location('vggt_readout_frozen_points','external/pointcloud_completion/complete_pointcloud.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);_FROZEN_POINT_MODULE=module
    depth=torch.zeros(2,6,dtype=torch.float64,device=pred.device)
    for view in range(2):
        for align in range(2):depth[align]+=depth_sums(pred[view],gt[view],valid[view],bool(align))[0]
    failure=None;scale=None
    try:pc,scale=_FROZEN_POINT_MODULE.score_points(pred,gt,valid,intrinsics,poses,int(index));pc=pc[0]
    except _FROZEN_POINT_MODULE.PointcloudFailure as error:
        failure=str(error);pc=torch.zeros(5,dtype=torch.float64)
    return dict(index=int(index),depth=depth.cpu().tolist(),pointcloud=pc.tolist(),observed_gt_scale=scale,pointcloud_error=failure)


def geometry_result(rows):
    from scripts.unified_eval_metrics import depth_result
    depth=sum((torch.tensor(r['depth'],dtype=torch.float64) for r in rows),torch.zeros(2,6,dtype=torch.float64))
    pc=sum((torch.tensor(r['pointcloud'],dtype=torch.float64) for r in rows),torch.zeros(5,dtype=torch.float64));n=int(pc[4])
    points=dict(valid_samples=n,**{key:float(pc[i]/n) if n else None for i,key in enumerate(['Accuracy_m','Completeness_m','CD_m','Fscore'])})
    failures=[dict(index=r['index'],reason=r['pointcloud_error']) for r in rows if r['pointcloud_error']]
    return dict(samples=len(rows),observed=dict(geometry=dict(raw=depth_result(depth[0]),median_aligned=depth_result(depth[1]))),target=None,
        aligned_pointcloud=dict(scope='partial observed visible-surface reconstruction',alignment='single GT-observed median scale; no target fitting or ICP',
            distance='Euclidean metres; CD=(Accuracy+Completeness)/2',max_points=20000,observed_reconstruction=points),
        failed_pointcloud_samples=len(failures),pointcloud_failures=failures)
