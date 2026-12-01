"""Measure training batch capacity with short profiling runs."""
import argparse,datetime,json,os,signal,statistics,subprocess,time
import sys
from pathlib import Path


def summarize_cases(parsed,sizes,observations,steps,total_gib,reserve_gib):
    completed={}
    for b in sizes:
        for n in observations:
            stats=[r for r in parsed if r.get('kind')=='step' and r['actual_batch_size_per_gpu']==b and r['observed_count']==n]
            if len(stats)<steps:continue
            warm=stats[2:] if steps>3 else stats[1:]
            completed[f'{b}:{n}']=dict(batch_size=b,observed_count=n,
                steps=len(stats),wall_seconds_per_step=statistics.median(r['wall_seconds_per_step'] for r in warm),
                trios_per_second=statistics.median(r['trios_per_second'] for r in warm),
                peak_allocated_gib=max(r['all_rank_peak_allocated_gib'] for r in stats),
                peak_reserved_gib=max(r['all_rank_peak_reserved_gib'] for r in stats),
                safe=max(r['all_rank_peak_allocated_gib'] for r in stats)<=total_gib-reserve_gib)
    return completed

p=argparse.ArgumentParser()
p.add_argument('--training-dir',required=True);p.add_argument('--output-dir',required=True)
p.add_argument('--reserve-gib',type=float,default=4.)
p.add_argument('--timeout-seconds',type=int,default=1800)
p.add_argument('--resume-summary',action='store_true',help='Reuse completed probes and continue capacity search')
args=p.parse_args();root=Path(args.training_dir);out=Path(args.output_dir)
out.mkdir(parents=True,exist_ok=True)
project=Path(__file__).resolve().parents[1]
python=os.environ.get('PYTHON_BIN',sys.executable)
summary=dict(status='waiting_for_2000_steps',trials=[],reserve_gib=args.reserve_gib,
             selected_batch_size=None,formal_training_started=False)
if args.resume_summary:
    original=(out/'capacity-summary.json').read_text()
    (out/'capacity-summary-before-resume.json').write_text(original)
    summary=json.loads(original)
    summary.update(status='waiting_for_2000_steps',selected_batch_size=None,reserve_gib=args.reserve_gib)
    for item in summary['trials']:
        for r in item['completed'].values():r['safe']=r['peak_allocated_gib']<=summary['gpu_total_gib']-args.reserve_gib
summary['memory_rule']=f'peak active tensor allocation <= GPU capacity - {args.reserve_gib:g} GiB; caching reservation reported separately'


def write():
    tmp=out/'capacity-summary.json.tmp'
    tmp.write_text(json.dumps(summary,indent=2));tmp.replace(out/'capacity-summary.json')


def rows(path):
    found=[]
    for line in path.read_text(errors='replace').splitlines():
        if not line.startswith('{'):continue
        try:found.append(json.loads(line))
        except json.JSONDecodeError:continue
    return found


write()
while subprocess.run(['tmux','has-session','-t','v3_overfit'],capture_output=True).returncode==0:
    time.sleep(20)
done=[r for r in rows(root/'train.log') if r.get('kind')=='done']
if not done or done[-1]['global_step']!=2000:
    summary['status']='overfit_did_not_finish_2000_steps';write();raise SystemExit(1)
summary['overfit_final_step']=2000
for _ in range(60):
    gpu=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.total,memory.used','--format=csv,noheader,nounits'],text=True)
    selected=[tuple(map(int,line.split(','))) for line in gpu.splitlines() if int(line.split(',')[0]) in (4,5,6,7)]
    if len(selected)==4 and all(used<2048 for _,_,used in selected):break
    time.sleep(10)
else:
    summary['status']='training_cards_not_free';write();raise SystemExit(1)
total_gib=min(total for _,total,_ in selected)/1024
summary.update(status='probing',gpu_total_gib=total_gib);write()


def trial(sizes,observations=(2,),steps=3):
    existing=[int(p.name.split('-')[1]) for p in out.glob('trial-*') if p.is_dir() and p.name.split('-')[1].isdigit()]
    index=max(existing,default=-1)+1
    case=out/f'trial-{index:02d}'
    case.mkdir(exist_ok=False);log=case/'train.log'
    cmd=[python,'-m','torch.distributed.run','--nproc_per_node=4','--master_addr=127.0.0.1',
         '--master_port',str(25000+index),'scripts/train_v3.py','--benchmark-only',
         '--benchmark-batches',','.join(map(str,sizes)),'--benchmark-observations',','.join(map(str,observations)),
         '--benchmark-steps-per-case',str(steps),'--split-file','configs/scannet_5split.json',
         '--output-dir',str(case),'--workers','1','--eval-every','100000','--save-every','100000',
         '--wan-lr','0.00001','--v3-lr','0.0001']
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='4,5,6,7',OMP_NUM_THREADS='1')
    begin=time.monotonic();timed_out=False
    with log.open('w') as f:
        proc=subprocess.Popen(cmd,cwd=project,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        try:code=proc.wait(timeout=args.timeout_seconds)
        except subprocess.TimeoutExpired:
            timed_out=True;os.killpg(proc.pid,signal.SIGTERM)
            try:code=proc.wait(timeout=30)
            except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);code=proc.wait()
    parsed=rows(log);text=log.read_text(errors='replace')
    oom=('out of memory' in text.lower())
    completed=summarize_cases(parsed,sizes,observations,steps,total_gib,args.reserve_gib)
    item=dict(index=index,sizes=sizes,observations=observations,exit_code=code,oom=oom,timed_out=timed_out,
              elapsed_seconds=time.monotonic()-begin,completed=completed,command=cmd,log=str(log))
    summary['trials'].append(item);write()
    print(json.dumps(dict(kind='capacity_trial',**item)),flush=True)
    if code and not oom:
        summary['status']='functional_failure';write();raise RuntimeError(f'Trial failed for a reason other than CUDA OOM: {log}')
    if code==0 and not any(r.get('kind')=='done' and r.get('benchmark_only') for r in parsed):
        raise RuntimeError('Training did not finish normally')
    return completed,oom


sizes=[1,2,4,8,16,32,64]
if args.resume_summary and summary['trials']:
    coarse={key:r for item in summary['trials'] for key,r in item['completed'].items() if r['observed_count']==2}
    oom=any(item['oom'] for item in summary['trials'])
else:coarse,oom=trial(sizes)
safe=[v['batch_size'] for v in coarse.values() if v['safe']]
if not safe:
    summary['status']='no_safe_capacity';write();raise SystemExit(1)
lower=max(safe)
if lower==64:
    more,oom=trial([128]);coarse.update(more)
    if more.get('128:2',{}).get('safe'):
        summary['status']='upper_bound_not_reached';write();raise SystemExit(1)
    upper=128
else:
    upper=min(b for b in sizes if b>lower)
    # Reuse confirmed OOM bounds; an interrupted, truncated log is not OOM evidence.
    failed=[max(item['sizes']) for item in summary['trials'] if item['oom']]
    upper=min([upper]+[b for b in failed if b>lower])
while upper-lower>1:
    midpoint=(upper+lower)//2
    result,_=trial([midpoint])
    if result.get(f'{midpoint}:2',{}).get('safe'):lower=midpoint
    else:upper=midpoint
while lower>0:
    stable,_=trial([lower],observations=(1,2),steps=6)
    if all(stable.get(f'{lower}:{n}',{}).get('safe') for n in (1,2)):break
    lower-=1
if lower<1:
    summary['status']='stability_checks_failed';write();raise SystemExit(1)
summary.update(status='complete',selected_batch_size=lower,effective_global_batch=lower*4,
               validated_observation_counts=[1,2],stable_checks=stable,
               finished_at=datetime.datetime.now(datetime.timezone.utc).isoformat())
write();print(json.dumps(dict(kind='capacity_complete',**summary)),flush=True)
