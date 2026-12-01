"""Shard-aware LoRA checks and resumable wall-clock accounting."""
import datetime
import math
import re
import time
import torch
import torch.distributed as dist

PATTERN=re.compile(r'(self_attn|cross_attn)\.(q|k|v|o)\.lora_(A|B)$')
GROUPS=[f'{kind}.{proj}.{factor}' for kind in ('self_attn','cross_attn')
        for proj in ('q','k','v','o') for factor in ('A','B')]


class CapacityBatches:
    """Only for disposable capacity probes; every requested batch is full-sized."""
    def __init__(self,sampler,cases,steps):
        self.indices=list(sampler);self.cases=cases;self.steps=steps
    def __len__(self):return len(self.cases)*self.steps
    def __iter__(self):
        cursor=0
        for batch,_ in self.cases:
            for _ in range(self.steps):
                yield [(0,self.indices[(cursor+i)%len(self.indices)]) for i in range(batch)]
                cursor+=batch


class StageTimer:
    """Optional CUDA stage measurements; read only after the logging sync."""
    def __init__(self,device):
        self.device=device;self.events=[];self.mark('start')
    def mark(self,name):
        event=torch.cuda.Event(enable_timing=True);event.record()
        self.events.append((name,event,torch.cuda.memory_allocated(self.device)/2**30))
    def result(self):
        return {name:dict(seconds=before.elapsed_time(event)/1000,allocated_gib=memory)
                for (_,before,_),(name,event,memory) in zip(self.events,self.events[1:])}


def group(name):
    match=PATTERN.search(name)
    return '.'.join(match.groups()) if match else None


def lora_gradients(module,device,require=True):
    stats=torch.zeros(len(GROUPS),4,device=device,dtype=torch.float64)
    for name,p in module.named_parameters():
        key=group(name)
        if key is None or not p.requires_grad or p.numel()==0:continue
        i=GROUPS.index(key);stats[i,0]+=p.numel()
        if p.grad is not None:
            g=p.grad.detach().float();stats[i,1]+=g.numel()
            stats[i,2]+=g.double().square().sum();stats[i,3]+=(~torch.isfinite(g)).sum()
    local=stats[:,:2].cpu().tolist()
    dist.all_reduce(stats)
    values=stats.cpu().tolist()
    report={key:dict(owned_elements=int(s[0]),gradient_elements=int(s[1]),
                     gradient_norm=math.sqrt(s[2]),nonfinite_elements=int(s[3]))
            for key,s in zip(GROUPS,values)}
    if require:
        for key in GROUPS:
            if not key.endswith('.B'):continue
            s=report[key]
            if s['owned_elements']==0 or s['gradient_elements']!=s['owned_elements'] or \
                    s['nonfinite_elements'] or not s['gradient_norm']>0:
                raise RuntimeError(f'Globally missing/nonfinite LoRA-B gradient: {key}: {s}')
    return report,{key:dict(owned_elements=int(s[0]),gradient_elements=int(s[1]))
                   for key,s in zip(GROUPS,local)}


def snapshot_lora_b(module):
    return {name:p.detach().clone() for name,p in module.named_parameters()
            if group(name) is not None and name.endswith('lora_B') and p.numel()}


def lora_updates(module,before,device):
    stats=torch.zeros(len(GROUPS),device=device,dtype=torch.float64)
    for name,p in module.named_parameters():
        if name in before:stats[GROUPS.index(group(name))]+=(p.detach().float()-before[name].float()).double().square().sum()
    dist.all_reduce(stats)
    report={key:math.sqrt(value) for key,value in zip(GROUPS,stats.cpu().tolist()) if key.endswith('.B')}
    if any(not math.isfinite(v) or v<=0 for v in report.values()):
        raise RuntimeError(f'LoRA-B optimizer updates missing/nonfinite: {report}')
    return report


class RunTiming:
    def __init__(self,previous=None,history_complete=True):
        self.prior=dict(previous or {})
        self.history_complete=self.prior.get('history_complete',history_complete)
        self.begin=time.perf_counter()
        self.train=self.evaluation=self.checkpoint=self.data=self.initialization=0.
        self.training_begin=self.begin
    def ready(self):
        self.training_begin=time.perf_counter()
        self.initialization=self.training_begin-self.begin
    def state(self):
        return dict(active_wall_seconds=self.prior.get('active_wall_seconds',0.)+time.perf_counter()-self.begin,
                    train_wall_seconds=self.prior.get('train_wall_seconds',0.)+self.train,
                    evaluation_wall_seconds=self.prior.get('evaluation_wall_seconds',0.)+self.evaluation,
                    checkpoint_wall_seconds=self.prior.get('checkpoint_wall_seconds',0.)+self.checkpoint,
                    data_wait_wall_seconds=self.prior.get('data_wait_wall_seconds',0.)+self.data,
                    initialization_wall_seconds=self.prior.get('initialization_wall_seconds',0.)+self.initialization,
                    history_complete=self.history_complete)
    def record(self,step,limit,start_step):
        elapsed=time.perf_counter()-self.begin
        progress=time.perf_counter()-self.training_begin
        rate=(step-start_step)/progress if step>start_step and progress else 0.
        now=datetime.datetime.now(datetime.timezone.utc)
        return dict(timestamp_utc=now.isoformat(),timestamp_beijing=now.astimezone(
                    datetime.timezone(datetime.timedelta(hours=8))).isoformat(),
                    run_elapsed_seconds=elapsed,estimated_remaining_seconds=(limit-step)/rate if rate else None,
                    **self.state())
