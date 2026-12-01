"""Small actual Wan blocks under production FSDP/checkpoint settings; no 14B weights loaded."""
import argparse,json,os,sys
from functools import partial
from pathlib import Path
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP,MixedPrecision,ShardingStrategy
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import CheckpointImpl,checkpoint_wrapper,apply_activation_checkpointing
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from uni3r.utils.path_manager import init_all_submodules
init_all_submodules()
from wan.modules.model import WanAttentionBlock,rope_params
from uni3r.wan_diffusion import inject_lora,freeze_non_lora
from uni3r.v3_training_monitor import lora_gradients,snapshot_lora_b,lora_updates

p=argparse.ArgumentParser();p.add_argument('--checkpoint-mode',choices=('reentrant','non_reentrant'),required=True)
p.add_argument('--output',required=True);args=p.parse_args()
dist.init_process_group('nccl');rank=dist.get_rank();world=dist.get_world_size()
device=torch.device('cuda',int(os.environ['LOCAL_RANK']));torch.cuda.set_device(device)
torch.cuda.set_per_process_memory_fraction(.04,device)
torch.manual_seed(0)

class SmallWan(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks=nn.ModuleList([WanAttentionBlock('i2v_cross_attn',128,256,4) for _ in range(2)])
        d=32
        self.freqs=torch.cat([rope_params(1024,d-4*(d//6)),rope_params(1024,2*(d//6)),rope_params(1024,2*(d//6))],1).to(device)
    def forward(self,x,e,context,semantic):
        e=e.float()  # WanModel restores FP32 time modulation after root FSDP input casting.
        seq=torch.full((len(x),),32,device=device,dtype=torch.long)
        grid=torch.tensor([[2,4,4]]*len(x),device=device)
        for block in self.blocks:
            x=block(x,e,seq,grid,self.freqs,context,None,semantic_context=semantic,
                    semantic_gain=torch.tensor(.05,device=device))
        return x

model=SmallWan();inject_lora(model,rank=4,alpha=8);freeze_non_lora(model)
model=FSDP(model,auto_wrap_policy=partial(transformer_auto_wrap_policy,transformer_layer_cls={WanAttentionBlock}),
    sharding_strategy=ShardingStrategy.FULL_SHARD,mixed_precision=MixedPrecision(param_dtype=torch.bfloat16,
    reduce_dtype=torch.float32,buffer_dtype=torch.bfloat16),device_id=device,sync_module_states=True,
    use_orig_params=True,limit_all_gathers=True,backward_prefetch=None,forward_prefetch=False)
impl=CheckpointImpl.REENTRANT if args.checkpoint_mode=='reentrant' else CheckpointImpl.NO_REENTRANT
apply_activation_checkpointing(model,checkpoint_wrapper_fn=partial(checkpoint_wrapper,checkpoint_impl=impl),
                              check_fn=lambda m:isinstance(m,WanAttentionBlock))
optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.001)
records=[]
for step in range(2):
    x=torch.randn(2,32,128,device=device,requires_grad=True)
    e=torch.randn(2,6,128,device=device,dtype=torch.float32)*.1
    context=torch.randn(2,544,128,device=device)
    semantic=torch.randn(2,64,128,device=device,requires_grad=True)
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast('cuda',dtype=torch.bfloat16):loss=model(x,e,context,semantic).float().square().mean()
    loss.backward();gradients,local=lora_gradients(model,device)
    owners=[None]*world;dist.all_gather_object(owners,local)
    before=snapshot_lora_b(model);optimizer.step();updates=lora_updates(model,before,device)
    records.append(dict(step=step+1,gradients=gradients,ownership=owners,updates=updates))
if rank==0:
    Path(args.output).parent.mkdir(parents=True,exist_ok=True)
    Path(args.output).write_text(json.dumps(dict(torch=torch.__version__,world=world,
        checkpoint_mode=args.checkpoint_mode,steps=records),indent=2))
    print('PASS_ACTUAL_WAN_BLOCK_FSDP',world,args.checkpoint_mode,flush=True)
dist.destroy_process_group()
