"""Engineering check for frozen VGGT geometry readout on real training observations."""
import gc,json,os,sys,time
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from uni3r.vggt_geometry_ablation import ObservedGeometryData,FrozenVGGTGeometry
from uni3r.vggt_geometry_readout import VGGTGeometryReadout,geometry_readout_loss
from scripts.unified_eval_metrics import atomic_json


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='7'
    torch.set_num_threads(2);device=torch.device('cuda:0');torch.cuda.set_device(device)
    torch.cuda.set_per_process_memory_fraction(16*1024**3/torch.cuda.get_device_properties(0).total_memory)
    torch.manual_seed(0)
    data=ObservedGeometryData('data/scannet/scans',ROOT/'configs/scannet_full_split.json','train','cache/sens_index_full',ROOT/'configs/scannetv2-labels.combined.tsv')
    a=data[0];b=data.base[0]
    assert torch.equal(a['images'],b['imgs'][:2]) and torch.equal(a['depth'],b['depth'][:2])
    assert torch.equal(a['valid'],b['valid_mask'][:2])
    torch.testing.assert_close(a['intrinsics'],torch.as_tensor(b['intrinsics'][:2]),rtol=0,atol=0)
    torch.testing.assert_close(a['extrinsics'],torch.as_tensor(b['extrinsics'][:2]),rtol=0,atol=0)
    print('CANONICAL_INPUT_CHECK_PASSED',flush=True)
    checkpoint='checkpoints/vggt/model.safetensors'
    encoder=FrozenVGGTGeometry(checkpoint,device);decoder=VGGTGeometryReadout().to(device)
    images=a['images'][None].to(device);gt=a['depth'][None].to(device);valid=a['valid'][None].to(device)
    feature,native=encoder(images)
    pred=decoder(feature.flatten(0,1),native.flatten(0,1)).reshape_as(native)
    assert torch.isfinite(native).all() and (native>0).all() and torch.equal(pred,native)
    loss,details=geometry_readout_loss(pred,gt,valid)
    loss.backward();assert all(p.grad is None for p in encoder.parameters())
    assert any(p.grad is not None and float(p.grad.abs().max())>0 for p in decoder.parameters())
    assert torch.isfinite(loss)
    print('NATIVE_IDENTITY_AND_REAL_BACKWARD_PASSED',float(loss),flush=True)
    del feature,native,pred,loss,details;decoder.zero_grad(set_to_none=True);gc.collect();torch.cuda.empty_cache()
    trials=[]
    for batch in [1,2,4]:
        try:
            trial_images=images.expand(batch,-1,-1,-1,-1).contiguous();trial_gt=gt.expand(batch,-1,-1,-1).contiguous();trial_valid=valid.expand(batch,-1,-1,-1).contiguous()
            optimizer=torch.optim.AdamW(decoder.parameters(),lr=1e-4)
            times=[];torch.cuda.reset_peak_memory_stats()
            for step in range(3):
                optimizer.zero_grad(set_to_none=True);torch.cuda.synchronize();began=time.perf_counter()
                feature,native=encoder(trial_images)
                pred=decoder(feature.flatten(0,1),native.flatten(0,1)).reshape_as(native)
                loss,details=geometry_readout_loss(pred,trial_gt,trial_valid)
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite real geometry loss')
                loss.backward();torch.nn.utils.clip_grad_norm_(decoder.parameters(),1.,error_if_nonfinite=True);optimizer.step()
                torch.cuda.synchronize()
                if step:times.append(time.perf_counter()-began)
                del feature,native,pred,loss,details
            seconds=sum(times)/len(times)
            row=dict(micro_batch_size=batch,seconds_per_micro=seconds,trios_per_second=batch/seconds,peak_allocated_gib=torch.cuda.max_memory_allocated()/1024**3,peak_reserved_gib=torch.cuda.max_memory_reserved()/1024**3,status='passed')
            trials.append(row);print('CAPACITY',json.dumps(row),flush=True)
            del optimizer,trial_images,trial_gt,trial_valid;decoder.zero_grad(set_to_none=True);gc.collect();torch.cuda.empty_cache()
        except torch.cuda.OutOfMemoryError:
            trials.append(dict(micro_batch_size=batch,status='OOM'));print('CAPACITY_OOM',batch,flush=True);break
    safe=[r for r in trials if r['status']=='passed' and r['peak_reserved_gib']<=14]
    if not safe:raise RuntimeError('No safe geometry microbatch found')
    best=max(safe,key=lambda r:r['trios_per_second'])
    result=dict(status='passed',canonical_observation_RGB_and_depth_exact=True,canonical_K_and_cameras_exact=True,native_initial_geometry_exact=True,only_readout_has_gradient=True,backbone=encoder.metadata,trials=trials,recommended_micro_batch=best['micro_batch_size'])
    atomic_json(ROOT/'exp/baseline-evaluation-audit/vggt-geometry-probe.json',result)
    print('PROBE_FINISHED',json.dumps(best),flush=True)


if __name__=='__main__':main()
