"""CPU regression checks: codec, gradients, RGB-only conditions and Gloo sync."""
import ast
import math
import sys
import tempfile
from pathlib import Path
import torch
import torch.nn as nn
import torch.multiprocessing as mp
import torch.distributed as dist
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from uni3r.depth_colormap import normalize_depth,relative_depth_to_rgb,rgb_to_relative_depth
from uni3r.dinov3_condition import DINOv3Condition
from uni3r.losses_v3 import palette_ce_loss,cross_view_consistency
from uni3r.v3_distributed import sync_trainable,average_gradients,assert_synced


def sync_worker(rank,path):
    dist.init_process_group("gloo",init_method="file://"+path,rank=rank,world_size=2)
    torch.manual_seed(rank)
    model=nn.Linear(3,2)
    sync_trainable(model);assert_synced(model)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.01)
    for _ in range(2):
        optimizer.zero_grad()
        model(torch.randn(2,3)).square().mean().backward()
        average_gradients(model.parameters());optimizer.step();assert_synced(model)
    check_pooled_evaluation()
    dist.destroy_process_group()


def model_method(name,namespace):
    source=Path(__file__).resolve().parents[1]/"uni3r/unified_v3.py"
    cls=next(x for x in ast.parse(source.read_text()).body
             if isinstance(x,ast.ClassDef) and x.name=="UnifiedV3")
    fn=next(x for x in cls.body if isinstance(x,ast.FunctionDef) and x.name==name)
    exec(compile(ast.Module(body=[fn],type_ignores=[]),str(source),"exec"),namespace)
    return namespace[name]


def main():
    depths=torch.tensor([[[[1.,2.],[0.,4.]],[[2.,3.],[5.,15.]],[[1.,3.],[4.,7.]]]])
    a,m=normalize_depth(depths)
    b,n=normalize_depth(depths*10)
    assert torch.allclose(a,b) and torch.allclose(n,m*10)
    d=torch.logspace(-3,1,80)
    rgb=relative_depth_to_rgb(d).detach().requires_grad_(True)
    back=rgb_to_relative_depth(rgb)
    assert torch.allclose(back,d,atol=2e-5)
    back.sum().backward()
    assert torch.isfinite(rgb.grad).all() and rgb.grad.abs().sum()>0
    assert abs((rgb_to_relative_depth(relative_depth_to_rgb(a))*m[:,None,None,None])[0,1,1,1]-15)<1e-4
    print("PASS relative scale invariance, 15m roundtrip, differentiable inverse")

    colors=[(20*i,8*i,3*i) for i in range(1,5)]
    image=torch.zeros(2,3,3,4,4,requires_grad=True)
    labels=torch.ones(2,3,4,4,dtype=torch.uint8)
    loss=palette_ce_loss(image,labels,colors);loss.backward()
    assert image.grad.abs().sum()>0
    for batch in (1,2):
        for views in (1,2):
            net=DINOv3Condition(dino_dim=4,clip_dim=8,grid=2)
            out,_=net.tokens(torch.randn(batch,views,2,2,4))
            assert out.shape==(batch,views*4,8)
    print("PASS palette CE batch/view shapes and DINO single/double observations")

    def fake_encode(vae,images):
        means=images.mean((2,3,4))[:,None,:,None,None]
        return means.expand(images.shape[0],16,images.shape[1],32,32)
    ns=dict(torch=torch,TILE_GRID=32,vae_encode_views=fake_encode)
    build=model_method("build_y",ns);encode=model_method("encode_condition",ns)
    class Dummy:
        max_obs=2
        def build_y(self,*args):return build(self,*args)
    imgs=torch.randn(1,3,3,8,8);mask=torch.tensor([[1.,1.,0.]])
    before=encode(Dummy(),None,imgs,mask)
    changed=imgs.clone();changed[:,2]=999
    after=encode(Dummy(),None,changed,mask)
    assert torch.equal(before[0],after[0])
    assert before[0][4:,...,32:].count_nonzero()==0
    print("PASS unknown RGB and all G/S excluded from I2V condition")

    h=w=5
    rgb0=torch.rand(1,1,3,h,w).expand(1,3,3,h,w).clone()
    seg=torch.rand(1,1,4,h,w).expand(1,3,4,h,w).clone()
    gt=torch.ones(1,3,h,w);valid=gt.bool()
    pose=torch.eye(4)[None,None].expand(1,3,4,4)
    intr=torch.eye(3)[None,None].expand(1,3,3,3)
    zero=cross_view_consistency(rgb0,gt,seg,gt,pose,intr,valid)
    assert zero.abs()<1e-6
    altered=gt.clone();altered[:,0,2,2]+=.5;altered.requires_grad_(True)
    error=cross_view_consistency(rgb0,altered,seg,gt,pose,intr,valid)
    error.backward();assert error>0 and altered.grad.abs().sum()>0
    print("PASS visible reprojection loss and predicted-depth gradients")
    with tempfile.TemporaryDirectory(prefix="v3-contract-") as directory:
        mp.spawn(sync_worker,args=(str(Path(directory)/"gloo"),),nprocs=2,join=True)
    print("PASS two-process initialization/gradient synchronization")


def check_pooled_evaluation():
    """Three tuples across two ranks: sampler padding must not change pooled results."""
    import types
    import uni3r.v3_inference as inference
    sys.modules["lpips"]=types.SimpleNamespace(LPIPS=lambda net:nn.Identity())
    flow=types.ModuleType("uni3r.wan_diffusion")
    flow.flow_match_path=lambda data,noise,t:((1-t)*data+t*noise,noise-data)
    flow.WanFlowMatching=types.SimpleNamespace(latent_seq_len=lambda z:1)
    sys.modules["uni3r.wan_diffusion"]=flow
    class Data:
        def __len__(self):return 3
        def __getitem__(self,index):
            return dict(imgs=torch.full((3,3,5,5),float(index)),
                        depth=torch.full((3,5,5),float(index+1)),
                        labelmap=torch.ones(3,5,5,dtype=torch.long),
                        valid_mask=torch.ones(3,5,5,dtype=torch.bool),
                        intrinsics=torch.eye(3).expand(3,3,3),
                        extrinsics=torch.eye(4).expand(3,4,4))
    class V3:
        def eval(self):return self
        def encode_canvas(self,vae,imgs,depth,labels):
            return torch.zeros(1,16,3,32,96),None
    class DiT:
        def eval(self):return self
        def __call__(self,x,*args,**kwargs):return [torch.zeros_like(v) for v in x]
    def fake_generate(v3,dit,vae,context,clip,imgs,intr,extr,mask,**kwargs):
        return imgs,torch.ones(1,3,5,5),torch.ones(1,3,5,5,dtype=torch.long),None
    inference.generate=fake_generate
    inference.conditions=lambda *args,**kwargs:{}
    inference.text_context=lambda *args:[torch.zeros(1,1)]
    inference.rgb_scores=lambda pred,gt,models:pred.mean().expand(1,4).double()
    collate=lambda samples:{k:torch.stack([x[k] for x in samples]) for k in samples[0]}
    result=inference.evaluate(V3(),DiT(),None,None,None,Data(),collate,
                              torch.device("cpu"),steps=1,workers=0,pointcloud=True)
    assert result["samples"]==3
    assert result["observed"]["geometry"]["median_aligned"]["valid_gt_pixels"]==150
    assert result["target"]["geometry"]["median_aligned"]["valid_gt_pixels"]==75
    assert result["target"]["semantics"]["mIoU"]==1
    assert result["target_rgb"]["PSNR"]==1
    for group in ('observed_reconstruction','target'):
        pc=result['aligned_pointcloud'][group]
        assert pc['valid_samples']==3
        assert pc['Accuracy_m']==pc['Completeness_m']==pc['CD_m']==0
        assert pc['Fscore']==1
    if dist.get_rank()==0:print("PASS pooled all-rank metrics and sampler-padding exclusion")


if __name__=="__main__":
    main()
