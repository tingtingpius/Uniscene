"""CPU checks for palette gradients, conditioning masks and 3D correspondences."""
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from uni3r.joint_alignment import (SemanticAuxiliary, palette_labels, palette_logits,
                                   palette_loss, reprojection_losses)
from uni3r.datasets.semantic_prompt import SCANNET20_COLORS
from uni3r.wan_diffusion import WanFlowMatching


def check_geometry_teacher_condition():
    """Exercise training conditioning independently of the three-view teacher."""
    from types import SimpleNamespace
    fake = WanFlowMatching.__new__(WanFlowMatching)
    fake.cfg = SimpleNamespace()
    fake.dtype = torch.bfloat16
    fake.i2v = True
    fake.semantic_slots_unknown = True
    fake.latent_preprocessor = None
    fake.geometry_flow_weight = .25
    fake.alignment_aux = SimpleNamespace(layer=0)
    fake._neutral_canvas = lambda x, device: torch.zeros(16,1,4,12,device=device)
    fake._build_context = lambda *args: [torch.zeros(1,4096)]*2
    fake._camera_rays = lambda *args: None
    fake._cam_bias = lambda *args: None
    fake._semantic_condition = lambda *args: (None,None)
    fake._build_clip = lambda *args: None
    captured = {}
    def model(latents, *args, **kw):
        captured['y'] = torch.stack(kw['y']).clone()
        return [torch.zeros_like(z) for z in latents], None, None
    fake.dit = model
    teacher = torch.randn(2,16,3,4,12)
    condition = torch.randn_like(teacher)
    condition[:,:,2] = 0
    condition[...,8:] = 0
    view_mask = torch.tensor([[1.,1.,0.]]).expand(2,-1)
    args = dict(cond_canvas=condition,cond_mask=view_mask,t=torch.full((2,),.5),
                geometry_flow_mask=torch.zeros(2))
    torch.manual_seed(123)
    loss, _ = fake.training_loss_latent(teacher,['a','b'],**args)
    expected = torch.stack(fake._build_y(condition,view_mask))
    assert torch.equal(captured['y'],expected)
    changed = teacher.clone(); changed[...,4:8] += 100
    torch.manual_seed(123)
    masked_loss, _ = fake.training_loss_latent(changed,['a','b'],**args)
    assert torch.equal(captured['y'],expected), 'Three-view G teacher entered I2V condition'
    assert torch.allclose(loss,masked_loss), 'Rejected geometry teacher still contributes flow loss'
    args['geometry_flow_mask'] = torch.ones(2)
    torch.manual_seed(123)
    accepted_loss, _ = fake.training_loss_latent(changed,['a','b'],**args)
    assert accepted_loss > masked_loss + 100
    args.pop('cond_canvas')
    try:
        fake.training_loss_latent(teacher,['a','b'],**args)
    except ValueError as error:
        assert 'observed-only' in str(error)
    else:
        raise AssertionError('Missing observed-only training condition was accepted')
    print('PASS: independent two-view training conditions; geometry teacher gating; no three-view condition leakage')


def main():
    torch.set_num_threads(1)
    check_geometry_teacher_condition()
    colors = torch.tensor([(0,0,0),*SCANNET20_COLORS]).float()/127.5-1
    rgb = colors.T.reshape(1,1,3,1,21)
    assert torch.equal(palette_labels(rgb),torch.arange(21).reshape(1,1,1,21))
    disturbed = (rgb+.03).detach().requires_grad_()
    loss = palette_loss(disturbed,torch.arange(21,dtype=torch.uint8).reshape(1,1,1,21))
    loss.backward(); assert disturbed.grad.abs().max()>0
    assert disturbed.grad[...,0].abs().max()==0, 'GT void must not be supervised as a class'
    empty = palette_loss(disturbed,torch.zeros(1,1,1,21,dtype=torch.long)); assert empty==0
    fake = WanFlowMatching.__new__(WanFlowMatching)
    fake._neutral_canvas = lambda x,device:torch.zeros(16,1,32,96,device=device)
    x = torch.randn(1,16,3,32,96); mask=torch.tensor([[1.,1.,0.]])
    warp = torch.randn(1,16,3,32,32); visible=torch.ones(1,1,3,32,32,dtype=torch.bool)
    fake.semantic_slots_unknown=True
    y = fake._build_y(x,mask,warp,visible)[0]
    assert y[:4,...,64:].sum()==0 and y[4:,...,64:].sum()==0
    altered=x.clone();altered[:,:,2]+=100;altered[...,64:]+=100
    assert torch.equal(y,fake._build_y(altered,mask,warp,visible)[0]), 'Target supervision leaked into I2V condition'
    fake.semantic_slots_unknown=False
    legacy=fake._build_y(x,mask,warp,visible)[0];assert legacy[:4,:2,...,64:].min()==1
    fake.semantic_slots_unknown=True
    plain=fake._build_y(x,mask)[0];assert plain[:4,...,64:].sum()==0
    aux=SemanticAuxiliary(32,0)
    features=torch.randn(1,2,512,16,16);intr=torch.eye(3).expand(1,2,3,3).clone()
    poses=torch.eye(4).expand(1,3,4,4).clone()
    tokens,gate=aux.tokens(features,intr,poses[:,:2],(256,256));assert tokens.shape==(1,128,1280)
    (tokens.square().mean()*gate).backward();assert aux.condition[-1].weight.grad.abs().max()>0
    hidden=torch.randn(1,3*2*6,32,requires_grad=True)
    target=torch.randn(1,3,512,8,8);labels=torch.ones(1,3,64,64,dtype=torch.long)
    aux.feature_loss(hidden,[3,2,6],target,labels).backward();assert hidden.grad.abs().max()>0
    image=torch.randn(1,1,3,64,64).expand(1,3,3,64,64).clone().requires_grad_()
    depth=torch.ones(1,3,64,64,requires_grad=True)
    probs=torch.ones(1,3,21,64,64)/21
    intr=torch.eye(3).expand(1,3,3,3).clone()
    losses=reprojection_losses(image,depth,probs,depth.detach(),depth.detach().bool(),labels,intr,poses)
    assert max(float(x) for x in losses.values())<1e-5, losses
    changed=image.detach().clone();changed[:,2]+=.1;changed.requires_grad_()
    losses=reprojection_losses(changed,depth,probs,depth.detach(),depth.detach().bool(),labels,intr,poses)
    assert losses['reproject_rgb']>0 and float(losses['reproject_semantic'])<1e-5 and float(losses['reproject_geometry'])<1e-5
    losses['reproject_rgb'].backward();assert changed.grad[:,2].abs().max()>0
    bad_depth=depth.detach().clone();bad_depth[:,2]+=.1;bad_depth.requires_grad_()
    losses=reprojection_losses(image,bad_depth,probs,depth.detach(),depth.detach().bool(),labels,intr,poses)
    assert losses['reproject_geometry']>.05 and float(losses['reproject_rgb'])<1e-5 and float(losses['reproject_semantic'])<1e-5
    losses['reproject_geometry'].backward();assert bad_depth.grad.abs().max()>0
    invisible=torch.zeros_like(depth,dtype=torch.bool)
    losses=reprojection_losses(image,depth,probs,depth.detach(),invisible,labels,intr,poses)
    assert all(float(x)==0 for x in losses.values())
    print('PASS: 21 colors, RGB gradients, ignored GT, semantic unknown masks, target leakage guard, 128 observed semantic tokens, Wan feature gradients, visible reprojection')


def distributed_check():
    """Exercise the actual FSDP/checkpoint/mid-feature graph with a small Wan."""
    import os
    from functools import partial
    import torch.distributed as dist
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, MixedPrecision
    from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
        apply_activation_checkpointing, checkpoint_wrapper, CheckpointImpl)
    from wan.modules.model import WanModel, WanAttentionBlock
    from uni3r.wan_diffusion import inject_lora, freeze_non_lora
    device=torch.device('cuda',int(os.environ['LOCAL_RANK']));torch.cuda.set_device(device)
    dist.init_process_group('nccl')
    model=WanModel(model_type='i2v',dim=64,ffn_dim=128,num_heads=4,num_layers=4,
                   in_dim=36,out_dim=16,freq_dim=64,text_dim=4096,text_len=512,
                   cross_attn_norm=True)
    torch.nn.init.xavier_uniform_(model.head.head.weight)
    inject_lora(model,2,4);freeze_non_lora(model)
    model=FSDP(model,auto_wrap_policy=partial(transformer_auto_wrap_policy,
                transformer_layer_cls={WanAttentionBlock}),device_id=device,
                sync_module_states=True,use_orig_params=True,backward_prefetch=None,
                mixed_precision=MixedPrecision(param_dtype=torch.bfloat16,reduce_dtype=torch.float32))
    apply_activation_checkpointing(model,checkpoint_wrapper_fn=partial(checkpoint_wrapper,
        checkpoint_impl=CheckpointImpl.REENTRANT),check_fn=lambda m:isinstance(m,WanAttentionBlock))
    student=torch.nn.Linear(64,512).to(device)
    for _ in range(2):
        model.zero_grad();student.zero_grad()
        latent=torch.randn(16,3,4,12,device=device,requires_grad=True)
        semantic=torch.randn(1,128,1280,device=device,requires_grad=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            pred,mid,grid=model([latent],torch.tensor([500.],device=device),
                [torch.randn(512,4096,device=device)],seq_len=36,
                clip_fea=torch.randn(1,4,1280,device=device),
                y=[torch.zeros(20,3,4,12,device=device)],semantic_fea=semantic,
                semantic_gain=torch.tensor(.01,device=device),return_feature_layer=1)
        mid.retain_grad()
        loss=pred[0].square().mean()+student(mid.float()).square().mean()
        loss.backward()
        assert mid.grad is not None and semantic.grad is not None
        assert torch.isfinite(mid.grad).all() and mid.grad.abs().max()>0
        assert torch.isfinite(semantic.grad).all() and semantic.grad.abs().max()>0
    print('PASS: FSDP + reentrant checkpoint + semantic attention + joint intermediate supervision',dist.get_rank(),flush=True)
    dist.destroy_process_group()


if __name__=='__main__':
    distributed_check() if '--distributed' in sys.argv else main()
