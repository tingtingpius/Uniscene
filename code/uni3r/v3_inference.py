"""Shared RGB-only prediction and pooled observed/target evaluation for V3."""
import math
import torch
import torch.distributed as dist
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from uni3r.depth_colormap import (DEPTH_CODEC, RELATIVE_DEPTH_MAX, normalize_depth,
                                 rgb_to_relative_depth)
from uni3r.datasets.semantic_prompt import SCANNET20_COLORS, build_seg_prompt_colors
from uni3r.losses_v3 import palette_logits, flow_loss
from uni3r.v3_selection import CAMERA_RAYS_CONTRACT
from scripts.unified_eval_metrics import (depth_sums, depth_result, confusion_matrix,
                                         semantic_result, rgb_scores)

ARCHITECTURE = "visionbanana_dinov3_relative_v4"


def prompt():
    return ("Three tiles in left-to-right order: a photorealistic indoor RGB image; "
            "a log-relative depth image encoded on the Banana color path "
            "black, red, yellow, green, cyan, blue, magenta, white; "
            "a semantic segmentation color map. " + build_seg_prompt_colors())


def text_context(t5, device, batch_size):
    if not hasattr(t5,"_v3_context"):
        t5.model.to(device)
        with torch.no_grad(), torch.autocast(device.type,dtype=torch.bfloat16):
            embedding = t5([prompt()],device)[0].detach().cpu()
        t5.model.to(t5.device)
        t5._v3_context = embedding
        torch.cuda.empty_cache()
    # The prompt is fixed; all samples can share one immutable device embedding.
    if not hasattr(t5,'_v3_device_contexts'):t5._v3_device_contexts={}
    key=str(torch.device(device))
    if key not in t5._v3_device_contexts:
        t5._v3_device_contexts[key]=t5._v3_context.to(device)
    return [t5._v3_device_contexts[key]]*batch_size


def conditions(v3,vae,clip,imgs,intr,extr,mask,teacher=None,known_canvas=None,clip_features=None):
    # The already encoded training canvas is safe only after build_y masks target A and every G/S.
    y = v3.encode_condition(vae,imgs,mask) if known_canvas is None else v3.build_y(known_canvas,mask)
    image = v3.build_clip(clip,imgs,mask) if clip_features is None else clip_features
    rays = v3.camera_rays(intr,extr)
    visual,gain = v3.dino_semantic(imgs,mask,features=teacher)
    return dict(y=y,clip_fea=image,cam_rays=rays,
                cam_bias=v3.cam_bias(rays,imgs.device),cam_gain=v3.cam_gains(),
                semantic_fea=visual,semantic_gain=gain)


def decode_canvas(vae,canvas,with_grad=False,appearance_mask=None):
    from uni3r.asg_latent import vae_decode_views
    result = []
    requested=None if appearance_mask is None else appearance_mask.detach().bool().flatten().cpu().tolist()
    for modality,latent in enumerate(canvas.chunk(3,-1)):
        if not with_grad:
            result.append(vae_decode_views(vae,latent).float())
            continue
        b,c,v,h,w = latent.shape
        frames = []
        def decode_one(frame):
            return vae.decode([frame.to(torch.bfloat16)[:,None]])[0][:,0]
        for i,frame in enumerate(latent.permute(0,2,1,3,4).reshape(b*v,c,h,w)):
            # Observed RGB uses the actual input in all losses, so its decoder graph is unused.
            if modality==0 and requested is not None and not requested[i]:
                frames.append(frame.new_zeros(3,h*8,w*8));continue
            frames.append(checkpoint(decode_one,frame,use_reentrant=True))
        result.append(torch.stack(frames).reshape(b,v,3,h*8,w*8).float())
    return result


@torch.no_grad()
def generate(v3,dit,vae,context,clip,imgs,intr,extr,mask,steps=20,shift=5.,seed=123):
    from wan.utils.fm_solvers_unipc import FlowUniPCMultistepScheduler
    from uni3r.wan_diffusion import WanFlowMatching
    b,v = imgs.shape[:2]
    rng = torch.Generator(device=imgs.device).manual_seed(seed)
    z = torch.randn(b,16,v,32,96,device=imgs.device,generator=rng)
    extra = conditions(v3,vae,clip,imgs,intr,extr,mask)
    known = torch.stack([y[4:] for y in extra["y"]]).float()
    known_mask = torch.stack([y[:1] for y in extra["y"]]).bool()
    initial_noise = z.clone()
    scheduler = FlowUniPCMultistepScheduler(num_train_timesteps=1000,shift=1,
                                           use_dynamic_shifting=False)
    scheduler.set_timesteps(steps,device=imgs.device,shift=shift)
    for t in scheduler.timesteps:
        sigma = t.float()/1000
        z = torch.where(known_mask,(1-sigma)*known+sigma*initial_noise,z)
        with torch.autocast(imgs.device.type,dtype=torch.bfloat16):
            output = dit([x.to(torch.bfloat16) for x in z],t.expand(b),context,
                         seq_len=WanFlowMatching.latent_seq_len(z),**extra)
        z = scheduler.step(torch.stack(output),t,z,return_dict=False)[0]
    z = torch.where(known_mask,known,z)
    rgb,depth_rgb,seg_rgb = decode_canvas(vae,z)
    rgb = torch.where(mask.bool()[:,:,None,None,None],imgs,rgb)
    relative = rgb_to_relative_depth(((depth_rgb+1)/2).movedim(2,-1))
    labels = palette_logits(seg_rgb,SCANNET20_COLORS).argmax(2)
    return rgb,relative,labels,seg_rgb


def _dump_per_sample(dump_dir,slot,batch,rgb,relative,labels,seg_rgb,
                     per_ds,per_conf,rgb_row):
    """Save one prediction tensor and one clean per-sample metrics json.

    Tensor keys match the five-method-suite prediction format so the same
    renderer can read every method. Slot maps to manifest samples[slot].
    """
    import json
    from pathlib import Path
    out = Path(dump_dir); out.mkdir(parents=True,exist_ok=True)
    torch.save(dict(predicted_rgb=rgb.cpu(),                          # (1,3,3,H,W)
                    predicted_depth=relative.cpu(),                   # (1,3,H,W)
                    predicted_labels=labels.cpu().to(torch.uint8),    # (1,3,H,W)
                    predicted_seg_rgb=seg_rgb.cpu(),                  # (1,3,3,H,W)
                    gt_rgb=batch["imgs"].cpu(),
                    gt_depth=batch["depth"].cpu(),
                    gt_labels=batch["labelmap"].cpu().to(torch.uint8),
                    intrinsics=batch["intrinsics"].cpu(),
                    camera_to_world=batch["extrinsics"].cpu()),
               out/f"prediction-{slot:05d}.pt")
    rec = dict(slot=int(slot),
               rgb=dict(PSNR=float(rgb_row[0]),SSIM=float(rgb_row[1]),
                        **{"LPIPS-VGG":float(rgb_row[2]),"LPIPS-Alex":float(rgb_row[3])}),
               depth=dict(observed=depth_result(sum(per_ds[0])),
                          target=depth_result(sum(per_ds[1]))),
               semantics=dict(observed=semantic_result(per_conf[0]),
                              target=semantic_result(per_conf[1])))
    (out/f"sample-{slot:05d}.json").write_text(json.dumps(rec,indent=2,allow_nan=False),
                                               encoding="utf-8")


@torch.no_grad()
def evaluate(v3,dit,vae,t5,clip,data,collate,device,steps=20,workers=1,
             seed=123,pointcloud=False,point_limit=20000,visualization_dir=None,
             dump_dir=None):
    """Two observed views (0,1), target (2); all ranks call identical FSDP forwards."""
    rank,world = dist.get_rank(),dist.get_world_size()
    sampler = DistributedSampler(data,world,rank,shuffle=False)
    loader = DataLoader(data,batch_size=1,sampler=sampler,collate_fn=collate,
                        num_workers=workers,pin_memory=True)
    depth_totals = torch.zeros(2,6,device=device,dtype=torch.float64)
    confusion = torch.zeros(2,21,21,device=device,dtype=torch.float64)
    rgb_total = torch.zeros(5,device=device,dtype=torch.float64)
    pc_total = torch.zeros(2,5,device=device,dtype=torch.float64)
    count = torch.zeros((),device=device,dtype=torch.float64)
    flows = torch.zeros(2,device=device,dtype=torch.float64)
    import lpips
    lpips_models = {k:lpips.LPIPS(net=k).to(device).eval().requires_grad_(False)
                    for k in ("vgg","alex")}
    from uni3r.wan_diffusion import flow_match_path,WanFlowMatching
    from uni3r.pointcloud_metrics import depth_to_points,chamfer_and_fscore
    context = text_context(t5,device,1)
    dit.eval();v3.eval()
    for local_step,batch in enumerate(loader):
        sample_id = rank + local_step*world
        batch = {k:x.to(device) for k,x in batch.items()}
        imgs,intr,extr = batch["imgs"],batch["intrinsics"],batch["extrinsics"]
        mask = imgs.new_tensor([[1.,1.,0.]])
        rgb,relative,labels,seg_rgb = generate(v3,dit,vae,context,clip,imgs,intr,extr,mask,
                                         steps=steps,seed=seed+sample_id)
        # The sampler pads when len(data)%world != 0. Score padded items zero times.
        relative_gt,median = normalize_depth(batch["depth"],batch["valid_mask"])
        x1,_ = v3.encode_canvas(vae,imgs,relative_gt,batch["labelmap"])
        noise = torch.randn(x1.shape,device=device,
                            generator=torch.Generator(device=device).manual_seed(seed+sample_id))
        xt,velocity = flow_match_path(x1,noise,x1.new_tensor(.5))
        extra = conditions(v3,vae,clip,imgs,intr,extr,mask)
        with torch.no_grad(),torch.autocast(device.type,dtype=torch.bfloat16):
            pred = dit([x.to(torch.bfloat16) for x in xt],xt.new_tensor([500.]),
                       context,seq_len=WanFlowMatching.latent_seq_len(xt),**extra)
        fl,_ = flow_loss(pred,velocity,observed=mask)
        if sample_id >= len(data):
            continue
        if visualization_dir:
            from uni3r.v3_overfit import save_preview
            save_preview(visualization_dir,sample_id,imgs[0],rgb[0],relative[0],relative_gt[0],
                         labels[0],batch['labelmap'][0],seg_rgb[0])
            # Preserve numeric geometry so future reconstruction checks need no second Wan inference.
            from pathlib import Path
            torch.save(dict(predicted_relative_depth=relative[0].cpu(),
                            gt_depth_m=batch['depth'][0].cpu(),valid_mask=batch['valid_mask'][0].cpu(),
                            intrinsics=intr[0].cpu(),camera_to_world_m=extr[0].cpu(),
                            observed_indices=[0,1],target_indices=[2],seed=seed+sample_id,
                            depth_units='relative',scale_recovery='not_implemented'),
                       Path(visualization_dir)/f'trio-{sample_id:05d}-geometry.pt')
        count += 1;flows += torch.stack((fl.double(),fl.new_tensor(1.).double()))
        per_ds = [[],[]]; per_conf = []
        for group,ids in enumerate(((0,1),(2,))):
            for view in ids:
                ds,_ = depth_sums(relative[:,view],batch["depth"][:,view],
                                  batch["valid_mask"][:,view],aligned=True)
                depth_totals[group] += ds
                per_ds[group].append(ds)
            cm = confusion_matrix(labels[:,ids],batch["labelmap"][:,ids])
            confusion[group] += cm
            per_conf.append(cm)
        row = rgb_scores(rgb[:,2],imgs[:,2],lpips_models)[0]
        rgb_total[:4] += row;rgb_total[4] += 1
        if dump_dir is not None:
            _dump_per_sample(dump_dir,sample_id,batch,rgb,relative,labels,seg_rgb,
                             per_ds,per_conf,row)
        if pointcloud:
            # One GT-derived observation scale for scoring only; never target fitting.
            good = batch["valid_mask"][:,:2] & torch.isfinite(relative[:,:2]) & (relative[:,:2]>0)
            if good.any():
                scale = batch["depth"][:,:2][good].median()/relative[:,:2][good].median()
                torch.manual_seed(seed+sample_id)
                for group,ids in enumerate(((0,1),(2,))):
                    pred_points=[];gt_points=[]
                    for view in ids:
                        valid = batch["valid_mask"][0,view]
                        pred_points.append(depth_to_points(torch.where(valid,relative[0,view]*scale,0),
                                                           intr[0,view],extr[0,view]))
                        gt_points.append(depth_to_points(batch["depth"][0,view],intr[0,view],extr[0,view]))
                    a,b = torch.cat(pred_points),torch.cat(gt_points)
                    if len(a) and len(b):
                        pc = chamfer_and_fscore(a,b,max_points=point_limit)
                        pc_total[group,:4] += pc_total.new_tensor([pc[k] for k in
                                                     ("accuracy","completeness","chamfer","fscore")])
                        pc_total[group,4] += 1
        if rank == 0:
            print(f"V3_EVAL sample={min((local_step+1)*world,len(data))}/{len(data)}",flush=True)
    for value in (depth_totals,confusion,rgb_total,pc_total,count,flows):
        dist.all_reduce(value)
    result = dict(camera_rays_contract=CAMERA_RAYS_CONTRACT,
                  samples=int(count.item()),observed_views=int(count.item())*2,
                  target_views=int(count.item()),depth_codec=DEPTH_CODEC,
                  depth_prediction_units="relative",scale_recovery="not_implemented",
                  depth_scoring="per_view_GT_median_alignment_only",
                  target_GT_in_conditions=False,
                  flow=float(flows[0]/flows[1].clamp_min(1)))
    for i,name in enumerate(("observed","target")):
        result[name] = dict(geometry=dict(median_aligned=depth_result(depth_totals[i])),
                            semantics=semantic_result(confusion[i]))
    result["target_rgb"] = {k:float(rgb_total[i]/rgb_total[4].clamp_min(1)) for i,k in
                            enumerate(("PSNR","SSIM","LPIPS-VGG","LPIPS-Alex"))}
    result["aligned_pointcloud"] = None
    if pointcloud:
        result["aligned_pointcloud"] = dict(
            scope="partial observed-surface reconstruction and target-view point cloud",
            alignment="single GT-observed median scale, no target fitting",
            validity="common GT-visible support; invalid predicted depth is excluded from predicted points",
            camera_source="supplied camera-to-world poses in metres",
            distance="Euclidean metres; CD=(Accuracy+Completeness)/2, no ICP or rotation fitting",
            threshold_m=.05,max_points=point_limit,
            **{name:dict(valid_samples=int(pc_total[i,4]),**{k:(
                float(pc_total[i,j]/pc_total[i,4]) if pc_total[i,4] else None)
                for j,k in enumerate(("Accuracy_m","Completeness_m","CD_m","Fscore"))})
               for i,name in enumerate(("observed_reconstruction","target"))})
    del lpips_models
    return result
