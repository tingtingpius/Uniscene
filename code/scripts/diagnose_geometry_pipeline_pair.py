"""Compare production pipelines on identical weights, cameras, seed and views."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import torch
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.evaluate_joint_alignment import AlignedVisionBanana
from scripts import evaluate_unified_models as evaluation
from scripts.train_unified_scene import collate
from scripts.unified_eval_metrics import depth_sums, depth_result, confusion_matrix, semantic_result, rgb_scores, atomic_json
from uni3r.datasets.scannet_sens import ScannetSens
from uni3r import joint_alignment
from uni3r.geometry_registration import observed_anchors


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--output-dir', required=True)
    ap.add_argument('--count', type=int, default=16)
    ap.add_argument('--readout-only', action='store_true')
    ap.add_argument('--production-source', action='store_true')
    args = ap.parse_args()
    args.uni3r_checkpoint = 'checkpoints/pretrained_models/arbitrary_views.pth'
    args.lseg_checkpoint = 'checkpoints/pretrained_models/demo_e200.ckpt'
    args.wan_checkpoint = 'checkpoints/Wan2.1-I2V-14B-480P'
    args.vae_checkpoint = 'checkpoints/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth'
    rank, world = int(os.environ['RANK']), int(os.environ['WORLD_SIZE'])
    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    torch.cuda.set_device(device); torch.set_num_threads(2)
    dist.init_process_group('nccl')
    model = AlignedVisionBanana(args, device, rank, world)
    if not args.readout_only:
        model.flow.geometry_source_contract=joint_alignment.GEOMETRY_CONTRACT
    backup = Path('markdown/geometry_scale_source_before_20261009/uni3r/joint_alignment.py')
    spec = importlib.util.spec_from_file_location('uni3r._before_metric_registration', backup)
    before = importlib.util.module_from_spec(spec); spec.loader.exec_module(before)
    if args.readout_only and not args.production_source:
        def legacy_conditions(flow,backbone,geometry,lseg,observed,intr,poses):
            condition=before.observed_conditions(flow,backbone,geometry,lseg,observed,intr,poses)
            condition['anchors']=observed_anchors(observed,intr[:,:2],poses[:,:2])
            return condition
        joint_alignment.observed_conditions=legacy_conditions
    import lpips
    distances = {name: lpips.LPIPS(net=name).to(device).eval().requires_grad_(False) for name in ['vgg','alex']}
    output = Path(args.output_dir); output.mkdir(parents=True, exist_ok=True)
    reports = {}
    for split in ['val','test']:
        data = ScannetSens('data/scannet/scans','configs/scannet_full_split.json',split=split,
                           cache_dir='cache/sens_index_full')
        manifest_args = SimpleNamespace(num_scenes=args.count,split=split,split_file='configs/scannet_full_split.json',
                          label_table='configs/scannetv2-labels.combined.tsv',manifest=str(output/f'manifest-{split}.json'))
        manifest = evaluation.freeze_manifest(data,manifest_args)
        samples = manifest['samples']; assert len(samples)%world == 0
        corrected='readout_only' if args.readout_only else 'after'
        modes = ['before',corrected] if split=='val' else [corrected]
        totals = {mode:{role:torch.zeros(6,dtype=torch.float64,device=device) for role in ['observed','target']} for mode in modes}
        matrices = {mode:{role:torch.zeros(21,21,dtype=torch.float64,device=device) for role in ['observed','target']} for mode in modes}
        rgbs = {mode:torch.zeros(4,dtype=torch.float64,device=device) for mode in modes}
        registrations = torch.zeros(3,dtype=torch.float64,device=device)
        for slot in range(rank,len(samples),world):
            sample=samples[slot]
            batch={k:v.to(device) for k,v in collate([data[sample['index']]]).items()}
            images,intr,poses=(batch[k] for k in ['imgs','intrinsics','extrinsics'])
            for mode in modes:
                if mode=='before':
                    rgb,depth,labels,_=before.predict_joint(model.flow,model.backbone,model.geometry,model.lseg,
                                          images[:,:2],intr,poses,[model.prompt],steps=20,seed=123)
                    before_rgb,before_labels=rgb.clone(),labels.clone()
                else:
                    rgb,depth,labels=model.predict(images[:,:2],intr,poses)
                    if args.readout_only and split=='val':
                        assert torch.equal(rgb,before_rgb), 'Readout correction changed generated RGB'
                        assert torch.equal(labels,before_labels), 'Readout correction changed generated semantics'
                    method=model.flow.geometry_registration['method'][0]
                    registrations[['triangulated_sim3','bidirectional_photometric_scale','model_metric_prior'].index(method)]+=1
                rgbs[mode]+=rgb_scores(rgb[:,2],images[:,2],distances).sum(0)
                for role,views in [('observed',[0,1]),('target',[2])]:
                    for view in views:
                        totals[mode][role]+=depth_sums(depth[:,view],batch['depth'][:,view],batch['valid_mask'][:,view],False)[0]
                        matrices[mode][role]+=confusion_matrix(labels[0,view],batch['labelmap'][0,view])
                if slot<4:
                    import numpy as np
                    np.savez_compressed(output/f'{split}-{mode}-{sample["scan"]}-raw-depth.npz',
                        depth=depth.float().cpu().numpy(),gt_depth=batch['depth'].cpu().numpy(),
                        valid=batch['valid_mask'].cpu().numpy())
                    evaluation.panel(output/f'panels-{split}-{mode}'/f"{sample['scan']}.png",images[0,:2],images[0],
                                     rgb[0],depth[0],labels[0],batch['depth'][0],batch['labelmap'][0],batch['valid_mask'][0])
                print('PAIRED_PROGRESS',split,mode,slot+1,len(samples),flush=True)
        for mode in modes:
            for tensor in [rgbs[mode],*totals[mode].values(),*matrices[mode].values()]:dist.all_reduce(tensor)
        dist.all_reduce(registrations)
        if rank==0:
            reports[split]=dict(samples=len(samples),manifest=manifest_args.manifest,
                methods={name:int(value) for name,value in zip(['triangulated_sim3','bidirectional_photometric_scale','model_metric_prior'],registrations)},
                results={mode:dict(geometry={role:depth_result(t) for role,t in totals[mode].items()},
                                 semantics={role:semantic_result(t) for role,t in matrices[mode].items()},
                                 target_rgb={name:float(value/len(samples)) for name,value in zip(['PSNR','SSIM','LPIPS-VGG','LPIPS-Alex'],rgbs[mode])}) for mode in modes})
            atomic_json(output/'pipeline-comparison.json',dict(checkpoint=args.checkpoint,global_step=model.global_step,
                protocol_sha256=evaluation.SPEC_HASH,calibration='two observed RGB + their calibrated K/c2w; no target GT',
                before_source=str(backup),splits=reports))
            print('SAVED_SPLIT',split,json.dumps({mode:reports[split]['results'][mode]['geometry'] for mode in modes}),flush=True)
    dist.destroy_process_group()


if __name__=='__main__':main()
