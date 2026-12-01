"""Train only an observed-semantic decoder; Wan A/G remain fixed at step 16500."""
import argparse,datetime,json,math,os,random,sys,time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from uni3r.lseg_semantic_decoder import LSegSemanticDecoder,semantic_ce_loss
from uni3r.lseg_semantic_ablation import ObservedSemanticData,EpochOrder,sha,atomic_torch
from scripts.unified_eval_metrics import CLASSES,SPEC_HASH,atomic_json,confusion_matrix,semantic_result


def arguments():
    p=argparse.ArgumentParser()
    p.add_argument('--output-dir',required=True);p.add_argument('--resume',default='')
    p.add_argument('--data-root',default='data/scannet/scans')
    p.add_argument('--split-file',default=str(ROOT/'configs/scannet_full_split.json'))
    p.add_argument('--index-dir',default='cache/sens_index_full')
    p.add_argument('--label-table',default=str(ROOT/'configs/scannetv2-labels.combined.tsv'))
    p.add_argument('--lseg-checkpoint',default='checkpoints/pretrained_models/demo_e200.ckpt')
    p.add_argument('--wan-reference',default='./runs/v3_appearance_lpips/v3-16500.pt')
    p.add_argument('--max-steps',type=int,default=40000);p.add_argument('--eval-every',type=int,default=500)
    p.add_argument('--batch-size',type=int,default=32);p.add_argument('--micro-batch-size',type=int,default=4)
    p.add_argument('--val-samples',type=int,default=64);p.add_argument('--workers',type=int,default=2)
    p.add_argument('--lr',type=float,default=1e-4);p.add_argument('--lr-floor',type=float,default=6.25e-6)
    p.add_argument('--min-delta',type=float,default=.001);p.add_argument('--seed',type=int,default=0)
    p.add_argument('--memory-budget-gb',type=float,default=16);p.add_argument('--log-every',type=int,default=20)
    a=p.parse_args()
    if min(a.batch_size,a.micro_batch_size,a.max_steps,a.eval_every,a.val_samples)<1 or a.micro_batch_size>a.batch_size:p.error('Invalid batch, step or validation setting')
    if a.lr<=0 or not 0<a.lr_floor<=a.lr or not math.isfinite(a.min_delta) or a.min_delta<0:p.error('Invalid optimization settings')
    return a


def main():
    a=arguments();assert os.environ.get('CUDA_VISIBLE_DEVICES')=='7','This light ablation is assigned physical GPU7 only'
    device=torch.device('cuda:0');torch.cuda.set_device(device);torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(a.memory_budget_gb*1024**3/torch.cuda.get_device_properties(0).total_memory)
    random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed);torch.cuda.manual_seed_all(a.seed)
    out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True)
    if (out/'decoder-last.pt').exists() and not a.resume:raise ValueError('Existing decoder; use --resume')
    def dataset(split):return ObservedSemanticData(a.data_root,a.split_file,split,a.index_dir,a.label_table,a.seed)
    train=dataset('train');val=dataset('val')
    train_scenes={s['scene'].split('_')[0] for s in train.base.scans};val_scenes={s['scene'].split('_')[0] for s in val.base.scans}
    assert not train_scenes&val_scenes,'Physical train/validation scene overlap'
    ids=np.linspace(0,len(val)-1,min(a.val_samples,len(val)),dtype=int).tolist()
    config=dict(in_channels=512,hidden_channels=128,num_classes=20)
    identity=dict(kind='frozen_Wan16500_observed_semantic_branch_replacement',protocol_sha256=SPEC_HASH,
        split_sha256=sha(a.split_file),label_table_sha256=sha(a.label_table),lseg_sha256=sha(a.lseg_checkpoint),
        wan_reference=str(Path(a.wan_reference).resolve()),wan_reference_sha256=sha(a.wan_reference),
        wan_reference_shards={str(Path(str(a.wan_reference)+f'.rank{rank}').resolve()):sha(str(a.wan_reference)+f'.rank{rank}') for rank in range(4)},
        train_fingerprint=train.base.fingerprint,val_fingerprint=val.base.fingerprint,validation_indices=ids,
        seed=a.seed,batch_size=a.batch_size,micro_batch_size=a.micro_batch_size,lr=a.lr,lr_floor=a.lr_floor,
        min_delta=a.min_delta,eval_every=a.eval_every,decoder_config=config,
        decoder_source_sha256=sha(ROOT/'uni3r/lseg_semantic_decoder.py'),
        data_source_sha256=sha(ROOT/'uni3r/lseg_semantic_ablation.py'),
        trainer_source_sha256=sha(__file__),target_RGB_read=False,target_semantics_supported=False)
    if (out/'identity.json').exists() and json.loads((out/'identity.json').read_text())!=identity:
        raise ValueError('Existing run identity differs; preserve it and select another directory')
    atomic_json(out/'identity.json',identity)
    atomic_json(out/'validation-manifest.json',dict(split='val',samples=[val.sample(i) for i in ids]))
    from uni3r.lseg import LSegFeatureExtractor
    backbone=LSegFeatureExtractor.from_pretrained(pretrained_model_name_or_path=a.lseg_checkpoint,half_res=True).to(device).eval().requires_grad_(False)
    decoder=LSegSemanticDecoder(**config).to(device)
    optimizer=torch.optim.AdamW(decoder.parameters(),lr=a.lr,weight_decay=.01)
    step=epoch=cursor=bad=lr_bad=0;best=-float('inf');seconds_before=0.;began=time.monotonic()
    if a.resume:
        state=torch.load(str(a.resume),map_location='cpu')
        if state['identity']!=identity:raise ValueError('Resume identity mismatch')
        decoder.load_state_dict(state['decoder'],strict=True);optimizer.load_state_dict(state['optimizer'])
        step,epoch,cursor,bad,lr_bad=[state[k] for k in ['step','epoch','cursor','bad_evaluations','lr_bad_evaluations']]
        best=state['best_miou'];seconds_before=state['training_wall_seconds']
        random.setstate(state['rng']['python']);np.random.set_state(state['rng']['numpy']);torch.set_rng_state(state['rng']['torch']);torch.cuda.set_rng_state(state['rng']['cuda'])
    # Fixed validation features stay in host RAM, never on disk and never in training batches.
    cache=[]
    with torch.no_grad():
        for n,i in enumerate(ids):
            item=val[i];feature=backbone.extract_features(item['images'].to(device)).detach().cpu()
            assert feature.shape[0]==2 and feature.shape[1]==512
            cache.append((feature,item['labels']))
            if (n+1)%16==0 or n+1==len(ids):print('VAL_FEATURE_CACHE',n+1,len(ids),flush=True)
    torch.cuda.empty_cache()
    @torch.no_grad()
    def evaluate():
        decoder.eval();cm=torch.zeros(21,21,dtype=torch.float64)
        for features,labels in cache:
            logits=decoder(features.to(device),output_size=(256,256))
            cm+=confusion_matrix((logits.argmax(1)+1).cpu(),labels)
        result=semantic_result(cm);decoder.train();return result,cm
    def save(path):
        atomic_torch(path,dict(identity=identity,decoder_config=config,decoder=decoder.state_dict(),optimizer=optimizer.state_dict(),
            step=step,epoch=epoch,cursor=cursor,bad_evaluations=bad,lr_bad_evaluations=lr_bad,best_miou=best,
            training_wall_seconds=seconds_before+time.monotonic()-began,
            rng=dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state())))
    def validate():
        nonlocal best,bad,lr_bad
        measured,cm=evaluate();miou=measured['mIoU'];improved=miou>best+a.min_delta
        if improved:best=miou;bad=lr_bad=0
        else:
            bad+=1;lr_bad+=1
            if lr_bad>=2:
                for group in optimizer.param_groups:group['lr']=max(a.lr_floor,group['lr']*.5)
                lr_bad=0
        row=dict(step=step,validation_observed=measured,confusion=cm.tolist(),best_miou=best,no_improve=bad,
            lr=optimizer.param_groups[0]['lr'],training_wall_seconds=seconds_before+time.monotonic()-began,
            peak_allocated_gib=torch.cuda.max_memory_allocated()/1024**3,peak_reserved_gib=torch.cuda.max_memory_reserved()/1024**3)
        atomic_json(out/f'validation-{step:06d}.json',row)
        with (out/'validation.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        save(out/'decoder-last.pt')
        if improved:save(out/'decoder-best-miou.pt')
        print('VALIDATION',json.dumps({k:v for k,v in row.items() if k!='confusion'}),flush=True)
    if not a.resume:validate()
    decoder.train();last_log=time.monotonic();last_log_step=step
    while step<a.max_steps and bad<4:
        if cursor>=len(train):epoch+=1;cursor=0
        # Exhaust each validation-sized chunk so prefetched workers close before stopping.
        chunk_steps=min(a.max_steps-step,a.eval_every-step%a.eval_every)
        order=EpochOrder(len(train),a.seed,epoch,cursor,max_samples=chunk_steps*a.batch_size)
        loader=DataLoader(train,batch_size=a.batch_size,sampler=order,num_workers=a.workers,pin_memory=True,
            persistent_workers=False,**({'multiprocessing_context':'spawn'} if a.workers else {}))
        for batch in loader:
            optimizer.zero_grad(set_to_none=True);labels=batch['labels'];images=batch['images'];total_valid=int((labels>0).sum())
            cursor+=len(images)
            if not total_valid:continue
            total_loss=0.
            before=next(decoder.parameters()).detach().clone() if step==0 else None
            for start in range(0,len(images),a.micro_batch_size):
                image=images[start:start+a.micro_batch_size].flatten(0,1).to(device,non_blocking=True)
                label=labels[start:start+a.micro_batch_size].flatten(0,1).to(device,non_blocking=True)
                with torch.no_grad():feature=backbone.extract_features(image)
                logits=decoder(feature,output_size=(256,256));loss=semantic_ce_loss(logits,label)
                weighted=loss*int((label>0).sum())/total_valid
                if not torch.isfinite(weighted):raise FloatingPointError('Nonfinite semantic decoder loss')
                weighted.backward();total_loss+=float(weighted.detach())
            norm=torch.nn.utils.clip_grad_norm_(decoder.parameters(),1.,error_if_nonfinite=True)
            optimizer.step();step+=1
            if before is not None:
                assert all(p.grad is None for p in backbone.parameters()),'Frozen LSeg received gradients'
                delta=float((next(decoder.parameters()).detach()-before).abs().max())
                assert delta>0 and float(norm)>0,'Decoder did not update'
                print('GRADIENT_CHECK',json.dumps(dict(only_decoder_updated=True,max_parameter_change=delta,gradient_norm=float(norm))),flush=True)
            if step==1 or step%a.log_every==0:
                torch.cuda.synchronize();now=time.monotonic()
                row=dict(step=step,loss=total_loss,lr=optimizer.param_groups[0]['lr'],epoch=epoch,cursor=cursor,
                    seconds_per_step=(now-last_log)/max(1,step-last_log_step),training_wall_seconds=seconds_before+now-began,
                    peak_allocated_gib=torch.cuda.max_memory_allocated()/1024**3,peak_reserved_gib=torch.cuda.max_memory_reserved()/1024**3)
                print('TRAIN',json.dumps(row),flush=True);last_log=now;last_log_step=step
            if step%a.eval_every==0:validate()
    if step%a.eval_every:validate()
    save(out/'decoder-last.pt')
    atomic_json(out/'finished.json',dict(status='early_stopped' if bad>=4 else 'max_steps',step=step,best_validation_miou=best,
        training_wall_seconds=seconds_before+time.monotonic()-began))
    print('TRAINING_FINISHED',step,'best_miou',best,flush=True)


if __name__=='__main__':main()
