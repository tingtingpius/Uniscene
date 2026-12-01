import ast,statistics,sys,tempfile
from pathlib import Path
from unittest.mock import patch
import torch
import torch.nn as nn
import torch.distributed as dist
import torch.multiprocessing as mp
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from uni3r.v3_training_monitor import (RunTiming,CapacityBatches,lora_gradients,snapshot_lora_b,lora_updates)


def worker(rank,path):
    dist.init_process_group('gloo',init_method='file://'+path,rank=rank,world_size=2)
    model=nn.Module()
    for kind in ['self_attn','cross_attn']:
        attention=nn.Module();model.add_module(kind,attention)
        for proj in ['q','k','v','o']:
            layer=nn.Module();attention.add_module(proj,layer)
            for name in ['lora_A','lora_B']:
                p=nn.Parameter(torch.zeros(4 if rank else 0));layer.register_parameter(name,p)
                if rank and name=='lora_B':p.grad=torch.ones_like(p)
    report,local=lora_gradients(model,torch.device('cpu'))
    assert local['cross_attn.q.B']['owned_elements']==(4 if rank else 0)
    assert report['cross_attn.q.B']['gradient_norm']==2
    assert report['cross_attn.q.A']['gradient_norm']==0
    before=snapshot_lora_b(model)
    with torch.no_grad():
        for name,p in model.named_parameters():
            if name.endswith('lora_B'):p.add_(.01)
    updates=lora_updates(model,before,torch.device('cpu'))
    assert updates['cross_attn.q.B']>0
    model.cross_attn.q.lora_B.grad=None
    try:lora_gradients(model,torch.device('cpu'))
    except RuntimeError:pass
    else:raise AssertionError('Missing globally owned gradient was accepted')
    dist.destroy_process_group()


if __name__=='__main__':
    source=Path(__file__).resolve().parents[1]/'scripts/probe_v3_capacity.py'
    fn=next(x for x in ast.parse(source.read_text()).body if isinstance(x,ast.FunctionDef) and x.name=='summarize_cases')
    ns=dict(statistics=statistics);exec(compile(ast.Module(body=[fn],type_ignores=[]),str(source),'exec'),ns)
    record=dict(kind='step',actual_batch_size_per_gpu=8,observed_count=2,wall_seconds_per_step=10.,
                trios_per_second=3.2,all_rank_peak_allocated_gib=70.,all_rank_peak_reserved_gib=75.)
    assert ns['summarize_cases']([record]*3,[8],[2],3,80.,4.)['8:2']['safe']
    assert ns['summarize_cases']([record]*2,[8],[2],3,80.,4.)=={}
    assert ns['summarize_cases']([record]*3,[16],[2],3,80.,4.)=={}
    record['all_rank_peak_reserved_gib']=77.
    assert ns['summarize_cases']([record]*3,[8],[2],3,80.,4.)['8:2']['safe']
    record['all_rank_peak_allocated_gib']=77.
    assert not ns['summarize_cases']([record]*3,[8],[2],3,80.,4.)['8:2']['safe']
    batches=list(CapacityBatches([0,1,2],[(4,2),(5,1)],3))
    assert list(map(len,batches))==[4,4,4,5,5,5]
    assert all(epoch==0 and 0<=index<3 for b in batches for epoch,index in b)
    with patch('uni3r.v3_training_monitor.time.perf_counter',return_value=10):timer=RunTiming()
    with patch('uni3r.v3_training_monitor.time.perf_counter',return_value=13):timer.ready()
    timer.train=4;timer.evaluation=2;timer.checkpoint=1;timer.data=1
    with patch('uni3r.v3_training_monitor.time.perf_counter',return_value=21):
        state=timer.state();row=timer.record(4,8,0)
    assert state['active_wall_seconds']==11 and state['initialization_wall_seconds']==3
    assert row['estimated_remaining_seconds']==8 and row['timestamp_beijing'].endswith('+08:00')
    with patch('uni3r.v3_training_monitor.time.perf_counter',return_value=30):resumed=RunTiming(state)
    with patch('uni3r.v3_training_monitor.time.perf_counter',return_value=35):assert resumed.state()['active_wall_seconds']==16
    with tempfile.TemporaryDirectory() as d:mp.spawn(worker,args=(str(Path(d)/'gloo'),),nprocs=2,join=True)
    print('PASS shard ownership, genuine missing gradients, optimizer deltas, full capacity batches, timing and resume')
