"""Observation-only input path shared by the frozen-LSeg decoder ablation."""
import hashlib,json,zipfile
from pathlib import Path
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset,Sampler
from uni3r.datasets.scannet_sens import ScannetSens


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def atomic_torch(path,value):
    path=Path(path);tmp=path.with_name(path.name+'.tmp')
    torch.save(value,tmp);tmp.replace(path)


class ObservedSemanticData(Dataset):
    """Reuse the frozen scene/frame index; decode ONLY observation RGB and labels."""
    def __init__(self,root,split_file,split,index_dir,label_table,seed=0):
        self.base=ScannetSens(root,split_file,split=split,cache_dir=index_dir,
            label_table=label_table,frame_stride=10,frame_gap=20,resolution=256,
            seed=seed,index_workers=4)
        self._scene=None;self._labels=None
    def __len__(self):return len(self.base)
    def sample(self,index,epoch=0):
        scan,frames=self.base.frame_ids(index,epoch)
        return dict(index=int(index),scan=self.base.scans[scan]['scene'],frames=list(map(int,frames)))
    def __getitem__(self,key):
        epoch,index=key if isinstance(key,tuple) else (0,key)
        sid,frames=self.base.frame_ids(index,epoch);scan=self.base.scans[sid];scene=scan['scene']
        folder=self.base.root/scene
        if self._scene!=scene:
            if self._labels is not None:self._labels.close()
            self._labels=zipfile.ZipFile(folder/(scene+'_2d-label-filt.zip'));self._scene=scene
        images=[];labels=[]
        with (folder/(scene+'.sens')).open('rb') as stream:
            for frame in frames[:2]:
                offset,nc,_=map(int,scan['offsets'][frame]);stream.seek(offset)
                rgb=cv2.imdecode(np.frombuffer(stream.read(nc),np.uint8),cv2.IMREAD_COLOR)
                lab=cv2.imdecode(np.frombuffer(self._labels.read(scan['labels'][frame]),np.uint8),cv2.IMREAD_UNCHANGED)
                if rgb is None or lab is None or lab.ndim!=2:raise ValueError(f'Unreadable observation: {scene}/{frame}')
                rgb=cv2.resize(rgb,(256,256),interpolation=cv2.INTER_AREA)
                lab=cv2.resize(lab,(256,256),interpolation=cv2.INTER_NEAREST)
                images.append((rgb[:,:,::-1].astype(np.float32)/127.5-1).transpose(2,0,1))
                labels.append(self.base.lut[lab].astype(np.int64))
        return dict(images=torch.from_numpy(np.stack(images)),labels=torch.from_numpy(np.stack(labels)),index=int(index))


class EpochOrder(Sampler):
    def __init__(self,size,seed,epoch,cursor,max_samples=None):
        self.size,self.seed,self.epoch,self.cursor=size,seed,epoch,cursor
        self.stop=size if max_samples is None else min(size,cursor+max_samples)
    def __iter__(self):
        order=torch.randperm(self.size,generator=torch.Generator().manual_seed(self.seed+self.epoch))
        return iter((self.epoch,int(i)) for i in order[self.cursor:self.stop])
    def __len__(self):return self.stop-self.cursor


def load_semantic_branch(backbone_path,checkpoint,device):
    from uni3r.lseg import LSegFeatureExtractor
    from uni3r.lseg_semantic_decoder import LSegSemanticDecoder
    state=torch.load(str(checkpoint),map_location='cpu')
    if state['identity']['lseg_sha256']!=sha(backbone_path):raise ValueError('LSeg weights differ from decoder training')
    model=LSegFeatureExtractor.from_pretrained(pretrained_model_name_or_path=backbone_path,half_res=True).to(device).eval().requires_grad_(False)
    decoder=LSegSemanticDecoder(**state['decoder_config']).to(device)
    decoder.load_state_dict(state['decoder'],strict=True);decoder.eval()
    return model,decoder,state
