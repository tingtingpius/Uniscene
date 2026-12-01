"""Wan+DINOv3 joint RGB, GenCeption-relative depth and semantic color training."""
import argparse
import datetime
import json
import math
import os
import random
import sys
import time
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.data import DataLoader,Subset
from torch.utils.data.distributed import DistributedSampler
sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def microbatch_slices(size, micro_size):
    if size<1 or micro_size<0:raise ValueError("Invalid micro-batch size")
    micro_size=micro_size or size
    return [(start,min(start+micro_size,size)) for start in range(0,size,micro_size)]


def validate_trainable_state(module, state):
    expected={name:p for name,p in module.named_parameters() if p.requires_grad}
    if set(expected)!=set(state):
        raise ValueError("Checkpoint trainable parameter keys do not match this rank")
    if any(value.numel()!=expected[name].numel() for name,value in state.items()):
        raise ValueError("Checkpoint trainable parameter sizes do not match this rank")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", default=os.environ.get("SCANNET_ROOT", "data/scannet/scans"))
    p.add_argument("--split-file", default="configs/scannet_full_split.json")
    p.add_argument("--index-dir", default=os.environ.get("UNISCENE_INDEX_DIR", "cache/sens_index_full"))
    p.add_argument("--label-table",
                   default="configs/scannetv2-labels.combined.tsv")
    p.add_argument("--wan-size", choices=("1.3B", "14B"), default="14B")
    p.add_argument("--wan-ckpt",
                   default=os.environ.get("WAN_CKPT_DIR", "checkpoints/Wan2.1-I2V-14B-480P"))
    p.add_argument("--vae-ckpt",
                   default=os.environ.get("WAN_VAE_PATH", "checkpoints/wan/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth"))
    p.add_argument("--output-dir", default="./runs/v3")
    p.add_argument("--resume", default="")
    p.add_argument("--init-from", default="",help="Model weights only; start a new optimizer and step counter")
    p.add_argument("--appearance-recovery",action="store_true")
    p.add_argument("--micro-batch-size",type=int,default=0,
                   help="Split each per-rank batch for gradient accumulation; 0 uses the full batch")
    p.add_argument("--lpips-weight",type=float,default=0.)
    p.add_argument("--lpips-size",type=int,default=128)
    p.add_argument("--lpips-warmup-steps",type=int,default=200)
    p.add_argument("--appearance-min-delta",type=float,default=.001)
    p.add_argument("--wan-lr-floor",type=float,default=6.25e-7)
    p.add_argument("--v3-lr-floor",type=float,default=6.25e-6)
    p.add_argument("--epochs", type=int, default=2000)
    p.add_argument("--batch-size", type=int, default=1,help="Per-rank examples per optimizer update")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--frame-stride", type=int, default=10)
    p.add_argument("--frame-gap", type=int, default=20)
    p.add_argument("--wan-lr", type=float, default=1e-5)
    p.add_argument("--v3-lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save-every", type=int, default=5000)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--max-steps", type=int, default=400000)
    p.add_argument("--lora-rank", type=int, default=32)
    p.add_argument("--lora-alpha", type=int, default=64)
    p.add_argument("--camera-drop-prob", type=float, default=0.0)
    p.add_argument("--n-views", type=int, default=3)
    p.add_argument("--max-obs", type=int, default=2)
    p.add_argument("--flow-tile-weights",
                   default="1.0,1.0,1.0")
    p.add_argument("--log-every",type=int,default=20)
    p.add_argument("--val-samples",type=int,default=64)
    p.add_argument("--val-inference-steps",type=int,default=20)
    p.add_argument("--lr-patience",type=int,default=2)
    p.add_argument("--early-stop-patience",type=int,default=4)
    p.add_argument("--min-delta",type=float,default=.005)
    p.add_argument("--aux-warmup-steps",type=int,default=1000)
    p.add_argument("--feature-layer",type=int,default=9)
    p.add_argument("--teacher-weight",type=float,default=.1)
    p.add_argument("--semantic-ce-weight",type=float,default=.1)
    p.add_argument("--reprojection-weight",type=float,default=.1)
    p.add_argument("--overfit-scene",default="")
    p.add_argument("--overfit-samples",type=int,default=8)
    p.add_argument("--overfit-cache",action=argparse.BooleanOptionalAction,default=True)
    p.add_argument("--val-pointcloud",action=argparse.BooleanOptionalAction,default=True)
    p.add_argument("--pointcloud-points",type=int,default=20000)
    p.add_argument("--fixed-observed-count",type=int,choices=(0,1,2),default=0,
                   help="0 keeps random one/two observations; 1/2 fixes the count for capacity checks")
    p.add_argument("--benchmark-only",action="store_true",help="Run real training steps without writing model checkpoints")
    p.add_argument("--benchmark-batches",default="",help="Comma-separated batch capacities to try in one disposable process")
    p.add_argument("--benchmark-observations",default="2",help="Observation counts for disposable capacity cases")
    p.add_argument("--benchmark-steps-per-case",type=int,default=3)
    p.add_argument("--profile-steps",type=int,default=0,help="Measure CUDA stages for the first N steps")
    args=p.parse_args()
    if args.resume and args.init_from:p.error("Use resume or init-from, not both")
    if args.batch_size<1 or args.micro_batch_size<0:p.error("Batch sizes must be positive (micro-batch 0 disables splitting)")
    if args.micro_batch_size and (args.micro_batch_size>args.batch_size or args.batch_size%args.micro_batch_size):
        p.error("Micro-batch must divide the per-rank batch size")
    if (not math.isfinite(args.lpips_weight) or args.lpips_weight<0 or args.lpips_size<32
            or args.lpips_warmup_steps<0):p.error("Invalid perceptual loss settings")
    if min(args.lr_patience,args.early_stop_patience)<1:p.error("Patience must be positive")
    if args.appearance_recovery and args.lr_patience>=args.early_stop_patience:
        p.error("Appearance LR patience must be smaller than stopping patience")
    if not math.isfinite(args.appearance_min_delta) or args.appearance_min_delta<=0:
        p.error("Appearance minimum improvement must be positive")
    if args.appearance_recovery and not (0<args.wan_lr_floor<=args.wan_lr and 0<args.v3_lr_floor<=args.v3_lr):
        p.error("Appearance LR floors must be positive and no larger than initial learning rates")
    if args.micro_batch_size and (args.profile_steps or args.benchmark_batches):
        p.error("Stage profiling/capacity scans require unsplit batches")
    if args.profile_steps<0:p.error("profile-steps must be nonnegative")
    if args.profile_steps:args.log_every=1
    if args.n_views!=3 or not 1<=args.max_obs<=2:
        p.error("This dataset supplies three views, with one or two observed RGBs")
    if min(args.save_every,args.eval_every,args.log_every,args.val_samples)<=0:
        p.error("Save, validation and logging intervals/sample counts must be positive")
    if args.pointcloud_points<1:p.error("pointcloud-points must be positive")
    args.capacity_cases=[]
    if args.benchmark_batches:
        if not args.benchmark_only or args.resume or args.overfit_scene:
            p.error("Capacity cases require benchmark-only, fresh optimizer and uncached raw data")
        try:
            sizes=list(map(int,args.benchmark_batches.split(',')))
            counts=list(map(int,args.benchmark_observations.split(',')))
        except ValueError:p.error("Invalid capacity list")
        if min(sizes)<1 or not all(n in (1,2) for n in counts) or args.benchmark_steps_per_case<3:
            p.error("Positive capacities, one/two observations and at least three steps per case are required")
        args.capacity_cases=[(b,n) for b in sizes for n in counts]
        args.max_steps=len(args.capacity_cases)*args.benchmark_steps_per_case
        args.log_every=1
    return args


def main():
    launch_begin=time.perf_counter()
    args=parse_args()
    dist.init_process_group("nccl",timeout=datetime.timedelta(hours=2))
    rank,world=dist.get_rank(),dist.get_world_size()
    device=torch.device("cuda",int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    from scripts.train_asg_wan import make_dit,local_trainable_state,load_local_trainable_state
    from scripts.train_unified_scene import collate,EpochBatches,rng_state,restore_rng
    from uni3r.configs import WanConfig
    from uni3r.datasets.scannet_sens import ScannetSens
    from uni3r.datasets.semantic_prompt import SCANNET20_COLORS
    from uni3r.unified_v3 import UnifiedV3,sample_observed_mask,build_tile_rgb
    from uni3r.depth_colormap import DEPTH_CODEC,RELATIVE_DEPTH_MAX,normalize_depth,rgb_to_relative_depth
    from uni3r.losses_v3 import (flow_loss,masked_mean,appearance_pixel_loss,depth_pixel_loss,
                                palette_ce_loss,training_palette_logits,cross_view_consistency)
    from uni3r.v3_distributed import sync_trainable,average_gradients,assert_synced
    from uni3r.v3_overfit import FixedTrios,fixed_collate,cache_frozen
    from uni3r.v3_training_monitor import RunTiming,CapacityBatches,StageTimer,lora_gradients,snapshot_lora_b,lora_updates
    from uni3r.v3_inference import (ARCHITECTURE,text_context,conditions,decode_canvas,evaluate)
    from uni3r.v3_selection import (CAMERA_RAYS_CONTRACT,SELECTION_CONTRACT,
                                   initial_early_state,restored_early_state,validation_score)
    from uni3r.v3_appearance_policy import (APPEARANCE_POLICY_CONTRACT,new_state,
        restored_appearance_state,update_state,reduced_learning_rates)
    from uni3r.v3_perceptual import TargetPerceptualLoss
    from uni3r.wan_diffusion import (FLOW_PARAMETERIZATION,flow_match_path,load_wan_vae,
                                     load_wan_t5,load_wan_clip_i2v,WanFlowMatching)
    random.seed(args.seed+rank);np.random.seed(args.seed+rank);torch.manual_seed(args.seed+rank)
    os.makedirs(args.output_dir,exist_ok=True)
    last=os.path.join(args.output_dir,"v3-last.pt")
    if not args.resume and os.path.exists(last):
        raise ValueError("Existing checkpoint: supply --resume or a new output directory")
    if args.init_from and os.path.realpath(os.path.dirname(args.init_from))==os.path.realpath(args.output_dir):
        raise ValueError("Weight initialization requires a separate output directory")
    def dataset(split):
        return ScannetSens(args.data_root,args.split_file,split=split,
                           cache_dir=args.index_dir,label_table=args.label_table,
                           frame_stride=args.frame_stride,frame_gap=args.frame_gap,seed=args.seed)
    data=dataset("train")
    if args.overfit_scene:
        if args.max_obs!=2:raise ValueError("Fixed fitting uses exactly two observed RGBs")
        data=FixedTrios(data,args.overfit_scene,args.overfit_samples)
        validation=data
        train_collate=fixed_collate
    else:
        validation=dataset("val")
        ids=np.linspace(0,len(validation)-1,min(args.val_samples,len(validation)),dtype=int)
        validation=Subset(validation,ids.tolist())
        train_collate=collate
    sampler=DistributedSampler(data,world,rank,shuffle=True,seed=args.seed)
    epoch_steps=math.ceil(len(sampler)/args.batch_size)
    if rank==0:
        print(json.dumps(dict(kind="dataset",train=data.summary,validation_samples=len(validation))),flush=True)
    cfg=WanConfig(model_size=args.wan_size,ckpt_dir_14b=args.wan_ckpt,
                  ckpt_dir_1_3b=args.wan_ckpt,vae_ckpt=args.vae_ckpt,
                  lora_rank=args.lora_rank,lora_alpha=args.lora_alpha)
    with open(os.path.join(args.wan_ckpt,"config.json")) as f:spec=json.load(f)
    if spec.get("model_type")!="i2v" or args.feature_layer>=spec["num_layers"]:
        raise ValueError("V3 requires I2V weights and a valid feature layer")
    vae=load_wan_vae(cfg)
    vae.model.to(device);vae.device=device
    vae.mean=vae.mean.to(device);vae.std=vae.std.to(device);vae.scale=[vae.mean,1/vae.std]
    t5=load_wan_t5(cfg)
    dit=make_dit(args,cfg,rank,device)
    v3=UnifiedV3(spec["dim"],spec["num_layers"],device,max_obs=args.max_obs)
    sync_trainable(v3)
    clip=load_wan_clip_i2v(os.path.join(args.wan_ckpt,
                    "models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth"),device)
    auxiliary=[p for p in v3.parameters() if p.requires_grad]
    lora=[p for p in dit.parameters() if p.requires_grad]
    optimizer=torch.optim.AdamW([dict(params=auxiliary,lr=args.v3_lr),
                                 dict(params=lora,lr=args.wan_lr)],weight_decay=.01)
    perceptual=TargetPerceptualLoss(size=args.lpips_size).to(device) if args.lpips_weight else None
    global_step=start_epoch=start_step=0
    early=initial_early_state()
    appearance_state=None
    initialization=None
    selection_reset=False
    resume_rng=None
    previous_timing=None
    if args.resume or args.init_from:
        checkpoint_path=args.resume or args.init_from
        saved=torch.load(checkpoint_path,map_location="cpu")
        for key,value in dict(architecture=ARCHITECTURE,depth_codec=DEPTH_CODEC,
                              world_size=world,flow_parameterization=FLOW_PARAMETERIZATION,
                              dataset_fingerprint=data.fingerprint).items():
            if saved.get(key)!=value:
                raise ValueError(f"Incompatible resume {key}: {saved.get(key)!r} != {value!r}")
        for key in ("batch_size","frame_gap","frame_stride","max_obs","feature_layer","seed"):
            if saved["config"][key]!=getattr(args,key):
                raise ValueError(f"Resume changed sampling/architecture parameter: {key}")
        if args.resume:
            for key,default in (("appearance_recovery",False),("lpips_weight",0.),("lpips_size",128),
                                ("lpips_warmup_steps",200),("appearance_min_delta",.001),
                                ("wan_lr_floor",6.25e-7),("v3_lr_floor",6.25e-6),
                                ("teacher_weight",.1),("semantic_ce_weight",.1),("reprojection_weight",.1),
                                ("flow_tile_weights","1.0,1.0,1.0"),("aux_warmup_steps",1000),
                                ("camera_drop_prob",0.),("fixed_observed_count",0),
                                ("wan_lr",1e-5),("v3_lr",1e-4),
                                ("lr_patience",2),("early_stop_patience",4),("min_delta",.005)):
                if saved["config"].get(key,default)!=getattr(args,key):
                    raise ValueError(f"Resume changed objective/scheduler setting {key}; use init-from for a new experiment")
        missing,unexpected=v3.load_state_dict(saved["v3"],strict=False)
        if [k for k in missing if not k.startswith("dino.")] or unexpected:
            raise RuntimeError("V3 condition checkpoint mismatch")
        shard=torch.load(f"{checkpoint_path}.rank{rank}",map_location="cpu")
        if shard.get("global_step")!=saved["global_step"] or (args.resume and "optimizer" not in shard):
            raise ValueError("Resume requires matching full optimizer shards, not an eval-only snapshot")
        validate_trainable_state(dit,shard["dit"])
        load_local_trainable_state(dit,shard["dit"])
        if args.resume:
            optimizer.load_state_dict(shard["optimizer"])
            for p,state in optimizer.state.items():
                for key,value in state.items():
                    if torch.is_tensor(value):state[key]=value.to(p.device)
            global_step=saved["global_step"];start_epoch=saved["epoch"];start_step=saved["step"]
            early,selection_reset=restored_early_state(saved)
            resume_rng=shard["rng"]
            initialization=saved.get("initialization")
            if args.appearance_recovery:
                appearance_state,appearance_reset=restored_appearance_state(saved)
                if appearance_reset:raise ValueError("Appearance recovery resume requires its saved policy state")
        else:
            if saved.get("camera_rays_contract")!=CAMERA_RAYS_CONTRACT:
                raise ValueError("Appearance initialization requires camera-corrected weights")
            initialization=dict(checkpoint=os.path.realpath(checkpoint_path),global_step=saved["global_step"])
            selection_reset=True
            if rank==0:print(json.dumps(dict(kind="weight_initialization",source=initialization,
                optimizer="fresh",global_step=0,lr=[g['lr'] for g in optimizer.param_groups])),flush=True)
        if rank==0 and selection_reset:
            print(json.dumps(dict(kind="selection_state_reset",global_step=global_step,
                previous_camera_contract=saved.get("camera_rays_contract","legacy_incorrect_rotation"),
                camera_rays_contract=CAMERA_RAYS_CONTRACT,selection_contract=SELECTION_CONTRACT,
                previous_early=saved["early"],lr=[g["lr"] for g in optimizer.param_groups])),flush=True)
        previous_timing=saved.get('timing') if args.resume else None
        timing_file=os.path.join(os.path.dirname(args.resume),'timing-last.json')
        if args.resume and os.path.basename(args.resume)=='v3-last.pt' and os.path.isfile(timing_file):
            with open(timing_file) as f:timing_saved=json.load(f)
            if timing_saved['global_step']==global_step:previous_timing=timing_saved['timing']
        if rank==0 and args.resume:print(json.dumps(dict(kind="resume",global_step=global_step,
            lr=[g['lr'] for g in optimizer.param_groups])),flush=True)
    assert_synced(v3)
    clock=RunTiming(previous_timing,history_complete=(global_step==0 or previous_timing is not None))
    clock.begin=launch_begin

    def save_timing():
        if rank==0:
            path=os.path.join(args.output_dir,'timing-last.json')
            tmp=path+'.tmp'
            with open(tmp,'w') as f:json.dump(dict(global_step=global_step,timing=clock.state()),f,indent=2)
            os.replace(tmp,path)

    def save(epoch,step,tag=None,full=True):
        save_begin=time.perf_counter()
        path=last if tag is None else os.path.join(args.output_dir,f"v3-{tag}.pt")
        shard=dict(dit=local_trainable_state(dit),global_step=global_step)
        if full:shard.update(optimizer=optimizer.state_dict(),rng=rng_state(device))
        def atomic(value,dest):
            tmp=f"{dest}.tmp-{os.getpid()}";torch.save(value,tmp);os.replace(tmp,dest)
        atomic(shard,f"{path}.rank{rank}")
        dist.barrier()
        if rank==0:
            state=dict(architecture=ARCHITECTURE,depth_codec=DEPTH_CODEC,world_size=world,
                       camera_rays_contract=CAMERA_RAYS_CONTRACT,selection_contract=SELECTION_CONTRACT,
                       flow_parameterization=FLOW_PARAMETERIZATION,
                       dataset_fingerprint=data.fingerprint,global_step=global_step,
                       epoch=epoch,step=step,early=early,config=vars(args),timing=clock.state(),
                       initialization=initialization,
                       appearance_policy_contract=(APPEARANCE_POLICY_CONTRACT if args.appearance_recovery else None),
                       appearance_policy_state=appearance_state,
                       v3={k:v.detach().cpu() for k,v in v3.state_dict().items()
                           if not k.startswith("dino.")})
            atomic(state,path)
        dist.barrier()
        clock.checkpoint+=time.perf_counter()-save_begin

    if args.overfit_scene and args.overfit_cache:
        cache_begin=time.time()
        cache_bytes=cache_frozen(data,v3,vae,clip,device)
        dist.barrier()
        if rank==0:print(json.dumps(dict(kind="frozen_cache",host_bytes_per_rank=cache_bytes,
                                         elapsed=time.time()-cache_begin)),flush=True)
    # Warm frozen caches before restoring RNG, so resume preserves the training random path.
    text_context(t5,device,1)
    if resume_rng is not None:restore_rng(resume_rng,device)
    elif args.init_from:
        # Keep loss ablations on the same training RNG after frozen-model initialization.
        random.seed(args.seed+rank);np.random.seed(args.seed+rank);torch.manual_seed(args.seed+rank)
    clock.ready()
    initial_global_step=global_step
    torch.cuda.reset_peak_memory_stats(device)
    weights=tuple(map(float,args.flow_tile_weights.split(",")))
    if len(weights)!=3 or min(weights)<=0:raise ValueError("Three positive flow tile weights required")
    begin=time.time();stop=False
    timer_start=torch.cuda.Event(enable_timing=True);timer_end=torch.cuda.Event(enable_timing=True)
    timing=[]
    wall_times=[]
    if global_step>=args.max_steps:
        dist.destroy_process_group();return
    if selection_reset or (args.appearance_recovery and appearance_state is None):
        # Establish the new score under corrected camera conditions before updating weights.
        eval_begin=time.perf_counter()
        with torch.random.fork_rng(devices=[device.index]):
            baseline=evaluate(v3,dit,vae,t5,clip,validation,collate,device,
                steps=args.val_inference_steps,workers=args.workers,
                pointcloud=args.val_pointcloud,point_limit=args.pointcloud_points)
        score,appearance,components=validation_score(baseline)
        early.update(best_score=score,best_miou=baseline["target"]["semantics"]["mIoU"],
                     best_flow=baseline["flow"],best_appearance=appearance,significant=score,no_improve=0)
        if args.appearance_recovery:appearance_state=new_state(baseline,global_step)
        if rank==0:
            baseline.update(global_step=global_step,score=score,appearance_score=appearance,
                score_components=components,no_improve=0,selection_contract=SELECTION_CONTRACT,
                evaluation_phase=("appearance_initialization_baseline" if args.appearance_recovery else "corrected_camera_resume_baseline"),
                checkpoint_input=args.resume or args.init_from,
                appearance_policy_contract=(APPEARANCE_POLICY_CONTRACT if args.appearance_recovery else None))
            prefix="validation-appearance-baseline" if args.appearance_recovery else "validation-rayfix-baseline"
            filename=os.path.join(args.output_dir,f"{prefix}-step-{global_step:08d}.json")
            with open(filename,"w",encoding="utf-8") as f:json.dump(baseline,f,indent=2,allow_nan=False)
            print(json.dumps(dict(kind="corrected_resume_baseline",global_step=global_step,
                score=score,appearance_score=appearance,target_rgb=baseline["target_rgb"],
                no_improve=0,lr=[g["lr"] for g in optimizer.param_groups])),flush=True)
        dit.train();v3.train();torch.cuda.empty_cache()
        clock.evaluation+=time.perf_counter()-eval_begin
        if not args.benchmark_only:
            save(start_epoch,start_step)
            for tag in ("best-score","best-miou","best-flow","best-appearance"):
                save(start_epoch,start_step,tag,full=False)
            save_timing()
        del baseline
    for epoch in range(start_epoch,args.epochs):
        sampler.set_epoch(epoch)
        offset=start_step if epoch==start_epoch else 0
        batches=(CapacityBatches(sampler,args.capacity_cases,args.benchmark_steps_per_case) if args.capacity_cases else
                 EpochBatches(sampler,args.batch_size,epoch,offset,epoch_steps))
        loader=DataLoader(data,batch_sampler=batches,num_workers=args.workers,collate_fn=train_collate,
                          pin_memory=True,generator=torch.Generator().manual_seed(args.seed+epoch))
        dit.train();v3.train()
        boundary=time.perf_counter()
        for local_step,cpu_batch in enumerate(loader,start=offset):
            capacity_case=args.capacity_cases[global_step//args.benchmark_steps_per_case] if args.capacity_cases else None
            if capacity_case and global_step%args.benchmark_steps_per_case==0:
                torch.cuda.synchronize(device);torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats(device)
                if rank==0:print(json.dumps(dict(kind='capacity_case',batch_size=capacity_case[0],observed_count=capacity_case[1])),flush=True)
            step_begin=time.perf_counter()
            data_wait=step_begin-boundary;clock.data+=data_wait
            timer_start.record()
            # Release the previous step's FSDP gradient shards before forward.
            optimizer.zero_grad(set_to_none=True)
            profile=StageTimer(device) if global_step-initial_global_step<args.profile_steps else None
            profile_grad_gib=(sum(p.grad.numel()*p.grad.element_size() for p in auxiliary+lora if p.grad is not None)/2**30 if profile else None)
            effective_batch=len(cpu_batch["imgs"])
            micro_size=args.micro_batch_size or effective_batch
            micro_steps=math.ceil(effective_batch/micro_size)
            # Only latents/noise are kept for the effective batch; RGB and its graphs stay micro-sized.
            observed_mask=(sample_observed_mask(effective_batch,3,device,max_obs=args.max_obs)
                           if not (args.overfit_scene or capacity_case or args.fixed_observed_count) else None)
            batch_noise=torch.randn(effective_batch,16,3,32,96,device=device)
            batch_times=torch.rand(effective_batch,device=device)
            keep=torch.tensor([random.random()>=args.camera_drop_prob],device=device)
            dist.broadcast(keep,0)
            loss_totals={};total_loss=torch.zeros((),device=device);saturation=total_loss.clone()
            for micro_start,micro_end in microbatch_slices(effective_batch,micro_size):
                batch={k:v[micro_start:micro_end].to(device,non_blocking=True) for k,v in cpu_batch.items()}
                imgs,depth,labels=batch["imgs"],batch["depth"],batch["labelmap"]
                valid=batch["valid_mask"] & torch.isfinite(depth) & (depth>0)
                relative,median=normalize_depth(depth,valid)
                if args.overfit_scene:mask=imgs.new_tensor([[1.,1.,0.]]).expand(len(imgs),-1)
                elif capacity_case or args.fixed_observed_count:
                    count=capacity_case[1] if capacity_case else args.fixed_observed_count
                    mask=imgs.new_zeros(len(imgs),3);mask[:,:count]=1
                else:mask=observed_mask[micro_start:micro_end]
                if profile:profile.mark('inputs')
                if '_latent' in batch:x1=batch['_latent']
                else:x1,_=v3.encode_canvas(vae,imgs,relative,labels)
                if profile:profile.mark('vae_encode')
                noise=batch_noise[micro_start:micro_end];tn=batch_times[micro_start:micro_end]
                xt,velocity=flow_match_path(x1,noise,tn[:,None,None,None,None])
                xt.requires_grad_(True)
                if '_teacher' in batch:teacher=batch['_teacher']
                else:
                    with torch.no_grad(),torch.autocast(device.type,dtype=torch.bfloat16):
                        teacher=v3.dino(imgs.flatten(0,1)).reshape(len(imgs),3,32,32,1024)
                if profile:profile.mark('dino_encode')
                extra=conditions(v3,vae,clip,imgs,batch["intrinsics"],batch["extrinsics"],mask,teacher,
                                 known_canvas=x1,clip_features=batch.get('_clip'))
                if not keep.item():extra["cam_bias"]=None;extra["cam_gain"]=None
                if profile:profile.mark('conditions')
                with torch.autocast(device.type,dtype=torch.bfloat16):
                    prediction,hidden,grid=dit([x.to(torch.bfloat16) for x in xt],tn*1000,
                        text_context(t5,device,len(imgs)),seq_len=WanFlowMatching.latent_seq_len(xt),
                        return_feature_layer=args.feature_layer,**extra)
                flow,means=flow_loss(prediction,velocity,weights,observed=mask)
                clean=xt-tn[:,None,None,None,None]*torch.stack(prediction)
                if profile:profile.mark('dit')
                rgb,depth_rgb,seg_rgb=decode_canvas(vae,clean,with_grad=True,
                    appearance_mask=(1-mask if not args.overfit_scene or args.overfit_cache else None))
                if profile:profile.mark('vae_decode')
                _,gt_color,gt_seg=build_tile_rgb(imgs,relative,labels)
                pred_relative=rgb_to_relative_depth(((depth_rgb+1)/2).movedim(2,-1))
                appearance,gradient=appearance_pixel_loss(rgb,imgs,1-mask)
                color,relative_loss=depth_pixel_loss(depth_rgb,gt_color,pred_relative,relative,valid)
                palette=masked_mean((seg_rgb-gt_seg).abs(),(labels>0)[:,:,None])
                seg_logits=training_palette_logits(seg_rgb,SCANNET20_COLORS)
                semantic=palette_ce_loss(seg_rgb,labels,SCANNET20_COLORS,logits=seg_logits)
                g_match,s_match=v3.feature_loss(hidden,grid,teacher)
                anchored_rgb=torch.where(mask.bool()[:,:,None,None,None],imgs,rgb)
                reprojection=cross_view_consistency(anchored_rgb,pred_relative*median[:,None,None,None],
                    seg_logits.softmax(2),depth,
                    batch["extrinsics"],batch["intrinsics"],valid)
                objective_step=global_step+(initialization['global_step'] if initialization else 0)
                ramp=min(1.,(objective_step+1)/max(args.aux_warmup_steps,1))
                perceptual_loss=perceptual(rgb,imgs,1-mask) if perceptual is not None else appearance.new_zeros(())
                perceptual_ramp=min(1.,(global_step+1)/max(args.lpips_warmup_steps,1))
                total=flow+ramp*(appearance+.5*gradient+color+relative_loss+palette+args.semantic_ce_weight*semantic+
                                args.teacher_weight*(g_match+s_match)+args.reprojection_weight*reprojection+
                                args.lpips_weight*perceptual_ramp*perceptual_loss)
                if not torch.isfinite(total):raise FloatingPointError("Nonfinite V3 training loss")
                if profile:profile.mark('losses')
                fraction=len(imgs)/effective_batch
                (total*fraction).backward()
                if profile:profile.mark('backward')
                micro_losses=dict(flow=flow,rgb_l1=appearance,rgb_gradient=gradient,rgb_lpips=perceptual_loss,
                    depth_color=color,depth_relative=relative_loss,semantic_palette=palette,semantic_ce=semantic,
                    dino_g=g_match,dino_s=s_match,reprojection=reprojection)
                for key,value in micro_losses.items():
                    loss_totals[key]=loss_totals.get(key,0.)+value.detach()*fraction
                total_loss=total_loss+total.detach()*fraction
                saturation=saturation+masked_mean((relative>RELATIVE_DEPTH_MAX).float(),valid).detach()*fraction
                observed_count=int(mask[0].sum())
                del (batch,imgs,depth,labels,valid,relative,median,mask,x1,noise,xt,velocity,
                     teacher,extra,prediction,hidden,grid,clean,rgb,depth_rgb,seg_rgb,
                     gt_color,gt_seg,pred_relative,seg_logits,anchored_rgb,total,flow,means,
                     appearance,gradient,color,relative_loss,palette,semantic,g_match,s_match,reprojection,
                     perceptual_loss,micro_losses,value)
            average_gradients(auxiliary)
            wan_norm=dit.clip_grad_norm_(float("inf"))
            aux_norm=torch.nn.utils.clip_grad_norm_(auxiliary,float("inf"))
            norm=torch.sqrt(wan_norm.square()+aux_norm.square())
            if not torch.isfinite(norm):raise FloatingPointError("Nonfinite V3 gradient norm")
            audit=(global_step==initial_global_step or bool(capacity_case and global_step%args.benchmark_steps_per_case==0))
            if audit:
                gradient_report,local_report=lora_gradients(dit,device)
                ownership=[None]*world
                dist.all_gather_object(ownership,local_report)
                lora_before=snapshot_lora_b(dit)
                if rank==0:print(json.dumps(dict(kind='lora_gradient_audit',global_step=global_step,
                    world_size=world,global_gradients=gradient_report,rank_ownership=ownership)),flush=True)
                checked={}
                for name,module in (("dino_condition",v3.dino_condition),
                                    ("dino_g",v3.g_feature_proj),("dino_s",v3.s_feature_proj)):
                    strength=sum(float(p.grad.detach().float().norm()) for p in module.parameters()
                                 if p.grad is not None)
                    if not strength>0:
                        raise RuntimeError(f"Missing {name} gradient")
                    checked[name]=strength
                if not wan_norm.item()>0:
                    raise RuntimeError("Missing Wan LoRA gradient")
                checked["wan_lora"]=float(wan_norm)
                if rank==0:print(json.dumps(dict(kind="gradient_pass",**checked)),flush=True)
            if profile:profile.mark('gradient_reduce_clip')
            factor=(1/norm.clamp_min(1)).to(device)
            for p in auxiliary+lora:
                if p.grad is not None:p.grad.mul_(factor)
            optimizer.step();global_step+=1
            if audit:
                updates=lora_updates(dit,lora_before,device);del lora_before
                if rank==0:print(json.dumps(dict(kind='lora_update_audit',global_step=global_step,
                                                 delta_norms=updates)),flush=True)
            if global_step==1:assert_synced(v3)
            if profile:profile.mark('optimizer')
            timer_end.record()
            log_step=global_step%args.log_every==0 or global_step==initial_global_step+1
            if log_step:torch.cuda.synchronize(device)
            elapsed_step=time.perf_counter()-step_begin
            clock.train+=elapsed_step;wall_times.append(elapsed_step+data_wait)
            timing.append((timer_start,timer_end))
            timer_start=torch.cuda.Event(enable_timing=True);timer_end=torch.cuda.Event(enable_timing=True)
            if log_step:
                torch.cuda.synchronize(device)
                step_times=[a.elapsed_time(b)/1000 for a,b in timing]
                measured=torch.tensor([float(np.median(step_times)),float(np.mean(wall_times)),
                    torch.cuda.max_memory_allocated(device),torch.cuda.max_memory_reserved(device)],dtype=torch.float64,device=device)
                dist.all_reduce(measured,op=dist.ReduceOp.MAX)
            if rank==0 and log_step:
                print(json.dumps(dict(kind="step",global_step=global_step,loss=float(total_loss),
                    losses={k:float(v) for k,v in loss_totals.items()},
                    batch_size_per_gpu=effective_batch,depth_codec=DEPTH_CODEC,
                    micro_batch_size=min(micro_size,effective_batch),gradient_accumulation_steps=micro_steps,
                    effective_global_batch=world*effective_batch,
                    lr=[g['lr'] for g in optimizer.param_groups],
                    saturation_fraction=float(saturation),grad_norm=float(norm),
                    train_seconds_per_step=float(np.median(step_times)),
                    all_rank_max_gpu_seconds_per_step=float(measured[0]),
                    wall_seconds_per_step=float(measured[1]),
                    trios_per_second=world*effective_batch/float(measured[1]),
                    actual_batch_size_per_gpu=min(micro_size,effective_batch),observed_count=observed_count,
                    capacity_case_step=((global_step-1)%args.benchmark_steps_per_case+1 if capacity_case else None),
                    all_rank_peak_allocated_gib=float(measured[2])/2**30,
                    all_rank_peak_reserved_gib=float(measured[3])/2**30,
                    profile=profile.result() if profile else None,
                    forward_entry_gradient_gib=profile_grad_gib,
                    time=clock.record(global_step,args.max_steps,initial_global_step),
                    overfit_cache=bool(args.overfit_scene and args.overfit_cache),
                    peak_memory_gib=torch.cuda.max_memory_allocated(device)/2**30)),flush=True)
            del cpu_batch,loss_totals,total_loss,batch_noise,batch_times,observed_mask
            tags=[]
            if global_step%args.eval_every==0:
                optimizer.zero_grad(set_to_none=True)
                eval_begin=time.perf_counter()
                assert_synced(v3)
                with torch.random.fork_rng(devices=[device.index]):
                    result=evaluate(v3,dit,vae,t5,clip,validation,collate,device,
                        steps=args.val_inference_steps,workers=args.workers,
                        pointcloud=args.val_pointcloud,point_limit=args.pointcloud_points,
                        visualization_dir=(os.path.join(args.output_dir,f'previews-step-{global_step:08d}')
                                           if args.overfit_scene else None))
                geometry=result["target"]["geometry"]["median_aligned"]
                miou=result["target"]["semantics"]["mIoU"]
                score,appearance_score,score_components=validation_score(result)
                policy_action=None
                if args.appearance_recovery:
                    appearance_state,policy_action=update_state(appearance_state,result,global_step,
                        min_delta=args.appearance_min_delta,lr_patience=args.lr_patience,
                        stop_patience=args.early_stop_patience)
                    early["no_improve"]=policy_action["counters"]["appearance"]
                elif score>early["significant"]+args.min_delta:
                    early["significant"]=score;early["no_improve"]=0
                else:early["no_improve"]+=1
                for field,value,tag,maximize in [
                    ("best_score",score,"best-score",True),
                    ("best_appearance",appearance_score,"best-appearance",True),
                    ("best_miou",miou,"best-miou",True),
                    ("best_flow",result["flow"],"best-flow",False)]:
                    if (value>early[field] if maximize else value<early[field]):
                        early[field]=value
                        if not args.appearance_recovery or tag!="best-appearance":tags.append(tag)
                if args.appearance_recovery:
                    if policy_action["save_best_appearance"]:tags.append("best-appearance")
                    if policy_action["reduce_lr"]:
                        rates=reduced_learning_rates([g['lr'] for g in optimizer.param_groups],
                                                     [args.v3_lr_floor,args.wan_lr_floor])
                        for group,rate in zip(optimizer.param_groups,rates):group['lr']=rate
                    stop=policy_action["stop"]
                else:
                    if early["no_improve"] and early["no_improve"]%args.lr_patience==0:
                        for group in optimizer.param_groups:group["lr"]*=.5
                    stop=early["no_improve"]>=args.early_stop_patience
                if rank==0:
                    result.update(global_step=global_step,score=score,no_improve=early["no_improve"],
                                  appearance_score=appearance_score,score_components=score_components,
                                  selection_contract=SELECTION_CONTRACT,
                                  appearance_policy_contract=(APPEARANCE_POLICY_CONTRACT if args.appearance_recovery else None),
                                  appearance_policy=policy_action)
                    if args.overfit_scene:result['evaluation_scope']='overfit_training_trios'
                    filename=os.path.join(args.output_dir,f"validation-step-{global_step:08d}.json")
                    with open(filename,"w",encoding="utf-8") as f:json.dump(result,f,indent=2,allow_nan=False)
                    print(json.dumps(dict(kind="validation",global_step=global_step,score=score,
                                           appearance_score=appearance_score,target_rgb=result["target_rgb"],
                                           mIoU=miou,AbsRel=geometry["AbsRel"],
                                           no_improve=early["no_improve"],appearance_policy=policy_action,
                                           lr=[g["lr"] for g in optimizer.param_groups])),flush=True)
                dit.train();v3.train();torch.cuda.empty_cache()
                clock.evaluation+=time.perf_counter()-eval_begin
            if log_step:timing=[];wall_times=[]
            if not args.benchmark_only and (global_step%args.save_every==0 or tags or stop or global_step>=args.max_steps):
                assert_synced(v3)
                save(epoch,local_step+1)
                if global_step%args.save_every==0:save(epoch,local_step+1,str(global_step),full=False)
                for tag in tags:save(epoch,local_step+1,tag,full=False)
                save_timing()
            boundary=time.perf_counter()
            if stop or global_step>=args.max_steps:
                stop=True;break
        start_step=0
        if stop:break
    if not args.benchmark_only:save(epoch,local_step+1)
    save_timing()
    if rank==0:print(json.dumps(dict(kind="done",global_step=global_step,elapsed=time.time()-begin,
        benchmark_only=args.benchmark_only,time=clock.record(global_step,args.max_steps,initial_global_step))),flush=True)
    dist.destroy_process_group()


if __name__=="__main__":
    main()
