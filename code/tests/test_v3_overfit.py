"""Check fixed sampling and cached-conditioning masking without loading GPU models."""
import ast
import sys
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from uni3r.v3_overfit import FixedTrios
from uni3r.v3_inference import conditions,decode_canvas


class Source:
    entries=[(0,i,i+1) for i in range(10)]+[(1,0,1)]
    scans=[dict(scene='room'),dict(scene='other')]
    fingerprint='source'
    def frame_ids(self,i,epoch=0):return 0,(i*3,i*3+2,i*3+1)
    def __getitem__(self,i):return dict(value=torch.tensor(i[1]))


data=FixedTrios(Source(),'room',4)
assert data.indices==[0,3,6,9]
assert all(torch.equal(data[(999,i)]['value'],data[i]['value']) for i in range(4))
assert data.fingerprint!=FixedTrios(Source(),'room',5).fingerprint
try:FixedTrios(Source(),'missing',1)
except ValueError:pass
else:raise AssertionError('Missing scene accepted')

tree=ast.parse((Path(__file__).resolve().parents[1]/'uni3r/unified_v3.py').read_text())
cls=next(x for x in tree.body if isinstance(x,ast.ClassDef) and x.name=='UnifiedV3')
fn=next(x for x in cls.body if isinstance(x,ast.FunctionDef) and x.name=='build_y')
namespace=dict(torch=torch)
exec(compile(ast.Module(body=[fn],type_ignores=[]),'build_y','exec'),namespace)
class Dummy:
    build_y=namespace['build_y']
    def encode_condition(self,*args):raise AssertionError('Unnecessary VAE encoding')
    def build_clip(self,*args):raise AssertionError('Unnecessary CLIP encoding')
    def camera_rays(self,*args):return None
    def cam_bias(self,*args):return None
    def cam_gains(self):return None
    def dino_semantic(self,imgs,mask,features):return features[:,:2],1

canvas=torch.randn(1,16,3,32,96);imgs=torch.randn(1,3,3,8,8)
mask=torch.tensor([[1.,1.,0.]]);teacher=torch.randn(1,3,2,2,4)
cached_clip=torch.randn(1,514,8)
before=conditions(Dummy(),None,None,imgs,None,None,mask,teacher,canvas,cached_clip)
changed=canvas.clone();changed[...,32:]=999;changed[:,:,2]=999
after=conditions(Dummy(),None,None,imgs,None,None,mask,teacher,changed,cached_clip)
assert torch.equal(before['y'][0],after['y'][0])
assert before['y'][0][4:,...,32:].count_nonzero()==0
assert before['semantic_fea'].shape[1]==2
assert before['clip_fea'] is cached_clip
print('PASS fixed frames, sample fingerprint, frozen-cache reuse and no target/G/S condition leakage')

class VAE:
    def __init__(self):self.calls=0
    def decode(self,frames):
        self.calls+=len(frames)
        return [x[:3].repeat_interleave(8,-1).repeat_interleave(8,-2) for x in frames]

x=torch.randn(1,16,3,2,6,requires_grad=True)
full_vae=VAE();full=decode_canvas(full_vae,x,with_grad=True)
requested=torch.tensor([[0.,0.,1.]])
loss=(full[0]*requested[:,:,None,None,None]).sum()+full[1].sum()+full[2].sum()
loss.backward();reference=x.grad.clone()
y=x.detach().clone().requires_grad_(True)
fast_vae=VAE();fast=decode_canvas(fast_vae,y,with_grad=True,appearance_mask=requested)
loss=(fast[0]*requested[:,:,None,None,None]).sum()+fast[1].sum()+fast[2].sum()
loss.backward()
torch.testing.assert_close(fast[0][:,2],full[0][:,2]);torch.testing.assert_close(y.grad,reference)
assert fast_vae.calls==14 and full_vae.calls==18
print('PASS skipping unused observed-RGB decode preserves target/depth/semantic gradients (9 to 7 VAE frames)')

import types
import uni3r.v3_overfit as fitting
class FrozenModels(Dummy):
    def encode_canvas(self,vae,imgs,relative,labels):
        z=imgs.mean((2,3,4))[:,None,:,None,None].expand(-1,16,-1,32,96).clone()
        return z,None
    def encode_condition(self,vae,imgs,mask):
        z,_=self.encode_canvas(vae,imgs,None,None)
        return self.build_y(z,mask)
    def dino(self,imgs):return imgs.mean().expand(len(imgs),32,32,1024)
    def build_clip(self,clip,imgs,mask):return imgs.new_ones(len(imgs),514,1280)

fixed=types.SimpleNamespace(items=[dict(imgs=torch.rand(3,3,8,8),depth=torch.ones(3,8,8),
                       valid_mask=torch.ones(3,8,8,dtype=torch.bool),labelmap=torch.ones(3,8,8))])
original_collate=fitting.fixed_collate
try:
    fitting.fixed_collate=lambda samples:{k:torch.stack([x[k] for x in samples]) for k in samples[0]}
    size=fitting.cache_frozen(fixed,FrozenModels(),None,None,torch.device('cpu'))
finally:fitting.fixed_collate=original_collate
assert size==sum(x.numel()*x.element_size() for k,x in fixed.items[0].items() if k.startswith('_'))
assert all(not fixed.items[0][k].requires_grad for k in ('_latent','_teacher','_clip'))
print('PASS actual frozen-cache initialization, consistency assertion and memory accounting')
