"""Two-observation V3 evaluation; relative depth scores are explicitly aligned."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
import torch
import torch.distributed as dist
from torch.utils.data import Subset
sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.train_asg_wan import make_dit,load_local_trainable_state
from scripts.train_v3 import validate_trainable_state
from scripts.train_unified_scene import collate
from uni3r.configs import WanConfig
from uni3r.datasets.scannet_sens import ScannetSens
from uni3r.depth_colormap import DEPTH_CODEC
from uni3r.unified_v3 import UnifiedV3
from uni3r.v3_overfit import FixedTrios
from uni3r.v3_inference import ARCHITECTURE,evaluate
from uni3r.v3_selection import CAMERA_RAYS_CONTRACT
from scripts.unified_eval_metrics import SPEC,SPEC_HASH
from uni3r.wan_diffusion import (FLOW_PARAMETERIZATION,load_wan_vae,load_wan_t5,
                                load_wan_clip_i2v)


def parse_args():
    p=argparse.ArgumentParser()
    p.add_argument("--data-root",default=os.environ.get("SCANNET_ROOT", "data/scannet/scans"))
    p.add_argument("--split-file",default="configs/scannet_full_split.json")
    p.add_argument("--split",choices=("val","test"),default="test")
    p.add_argument("--manifest",default="configs/evaluation_unified_v1.json")
    p.add_argument("--index-dir",default=os.environ.get("UNISCENE_INDEX_DIR", "cache/sens_index_full"))
    p.add_argument("--label-table",default="configs/scannetv2-labels.combined.tsv")
    p.add_argument("--wan-size",choices=("1.3B","14B"),default="14B")
    p.add_argument("--wan-ckpt",default=os.environ.get("WAN_CKPT_DIR", "checkpoints/Wan2.1-I2V-14B-480P"))
    p.add_argument("--vae-ckpt",default=os.environ.get("WAN_VAE_PATH", "checkpoints/wan/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth"))
    p.add_argument("--resume",required=True)
    p.add_argument("--output-dir",default="./exp/v3")
    p.add_argument("--max-samples","--max-scenes",dest="max_samples",type=int,default=0,
                   help="Limit test tuples (not scenes); 0 evaluates all")
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--inference-steps",type=int,default=20)
    p.add_argument("--n-views",type=int,choices=(3,),default=3)
    p.add_argument("--observed-count",type=int,choices=(2,),default=2)
    p.add_argument("--lora-rank",type=int,default=32)
    p.add_argument("--lora-alpha",type=int,default=64)
    p.add_argument("--frame-stride",type=int,default=10)
    p.add_argument("--frame-gap",type=int,default=20)
    p.add_argument("--seed",type=int,default=123)
    p.add_argument("--aligned-pointcloud",action="store_true",
                   help="Score point clouds using one GT-observed scale; not metric inference")
    p.add_argument("--pointcloud-points",type=int,default=20000)
    p.add_argument("--overfit-training-trios",action="store_true",
                   help="Replay the exact fixed training trios in an overfit checkpoint; not test evaluation")
    p.add_argument("--dump-dir",default="",
                   help="When set, save per-slot prediction tensors and metrics json")
    return p.parse_args()


def main():
    args=parse_args()
    dist.init_process_group("nccl")
    rank,world=dist.get_rank(),dist.get_world_size()
    device=torch.device("cuda",int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    saved=torch.load(args.resume,map_location="cpu")
    for key,value in dict(architecture=ARCHITECTURE,depth_codec=DEPTH_CODEC,
                          world_size=world,flow_parameterization=FLOW_PARAMETERIZATION,
                          camera_rays_contract=CAMERA_RAYS_CONTRACT).items():
        if saved.get(key)!=value:
            raise ValueError(f"Incompatible evaluation checkpoint {key}")
    for key in ("wan_size","lora_rank","lora_alpha","frame_gap","frame_stride"):
        if saved["config"][key]!=getattr(args,key):
            raise ValueError(f"Evaluation/checkpoint configuration mismatch: {key}")
    fixed=args.overfit_training_trios
    if fixed and not saved['config'].get('overfit_scene'):
        raise ValueError("Checkpoint does not identify a fixed overfit scene")
    data=ScannetSens(args.data_root,args.split_file,split='train' if fixed else args.split,
                     cache_dir=args.index_dir,label_table=args.label_table,
                     frame_stride=args.frame_stride,frame_gap=args.frame_gap,
                     seed=saved['config']['seed'] if fixed else 0)
    if fixed:
        data=FixedTrios(data,saved['config']['overfit_scene'],saved['config']['overfit_samples'])
        if data.fingerprint!=saved['dataset_fingerprint']:
            raise ValueError("Fixed overfit trios differ from the training checkpoint")
    manifest=None
    if not fixed and args.split=="test" and args.manifest:
        manifest=json.loads(Path(args.manifest).read_text(encoding="utf-8"))
        protocol=manifest["protocol"]
        if manifest["protocol_sha256"]!=SPEC_HASH or protocol!=SPEC:
            raise ValueError("Manifest differs from frozen metric protocol")
        for key,path in [("split_sha256",args.split_file),("label_table_sha256",args.label_table)]:
            if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=manifest[key]:
                raise ValueError("Manifest dataset/label-table identity mismatch")
        if protocol["observed_views"]!=[0,1] or protocol["target_views"]!=[2]:
            raise ValueError("Manifest observation/target protocol differs")
        indices=[]
        for item in manifest["samples"]:
            index=int(item["index"]);scan,frames=data.frame_ids(index,epoch=0)
            if data.scans[scan]["scene"]!=item["scan"] or list(map(int,frames))!=item["frames"]:
                raise ValueError("Frozen manifest differs from this dataset")
            indices.append(index)
        data=Subset(data,indices)
    if args.max_samples:
        data=Subset(data,list(range(min(len(data),args.max_samples))))
    cfg=WanConfig(model_size=args.wan_size,ckpt_dir_14b=args.wan_ckpt,
                  ckpt_dir_1_3b=args.wan_ckpt,vae_ckpt=args.vae_ckpt,
                  lora_rank=args.lora_rank,lora_alpha=args.lora_alpha)
    vae=load_wan_vae(cfg);vae.model.to(device);vae.device=device
    vae.mean=vae.mean.to(device);vae.std=vae.std.to(device);vae.scale=[vae.mean,1/vae.std]
    t5=load_wan_t5(cfg);dit=make_dit(args,cfg,rank,device)
    with open(os.path.join(args.wan_ckpt,"config.json")) as f:spec=json.load(f)
    v3=UnifiedV3(spec["dim"],spec["num_layers"],device,max_obs=saved["config"]["max_obs"])
    if v3.max_obs!=2:
        raise ValueError("Main comparison requires a checkpoint supporting two observations")
    missing,unexpected=v3.load_state_dict(saved["v3"],strict=False)
    if [k for k in missing if not k.startswith("dino.")] or unexpected:
        raise RuntimeError("Evaluation V3 condition state mismatch")
    shard=torch.load(f"{args.resume}.rank{rank}",map_location="cpu")
    if shard.get("global_step")!=saved["global_step"]:
        raise ValueError("Checkpoint main file and rank shard steps differ")
    validate_trainable_state(dit,shard["dit"])
    load_local_trainable_state(dit,shard["dit"])
    clip=load_wan_clip_i2v(os.path.join(args.wan_ckpt,
               "models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth"),device)
    result=evaluate(v3,dit,vae,t5,clip,data,collate,device,
                    steps=args.inference_steps,workers=args.workers,seed=args.seed,
                    visualization_dir=os.path.join(args.output_dir,'previews') if fixed else None,
                    pointcloud=args.aligned_pointcloud,point_limit=args.pointcloud_points,
                    dump_dir=args.dump_dir if args.dump_dir else None)
    result.update(checkpoint=os.path.realpath(args.resume),global_step=saved["global_step"],
                  split='overfit_train' if fixed else args.split,
                  evaluation_scope='overfit_training_trios' if fixed else args.split,
                  manifest=args.manifest if manifest is not None else None,
                  observed_indices=[0,1],target_indices=[2],camera_queries="supplied calibrated cameras",
                  inference_steps=args.inference_steps,seed=args.seed)
    if rank==0:
        Path(args.output_dir).mkdir(parents=True,exist_ok=True)
        out=Path(args.output_dir)/"evaluation.json"
        out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
        print("SAVED",out,flush=True)
    dist.destroy_process_group()


if __name__=="__main__":
    main()
