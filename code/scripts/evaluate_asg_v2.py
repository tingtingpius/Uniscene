"""Paired 1/2/all-view generation evaluation for ASG-v2."""

import argparse
import json
import os
import sys

import torch
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.train_asg_v2 import (move_vae, semantic_bank_weights,
                                  semantic_prompts)
from scripts.train_asg_wan import (load_local_trainable_state, make_dit)
from scripts.evaluate_unified_scene import umeyama
from scripts.train_unified_scene import collate, resize_targets, world_points
from uni3r.asg_latent import unpack_asg, vae_decode_views, vae_encode_views
from uni3r.asg_v2 import (ARCHITECTURE, ASGConditionEncoder, AGSLocalAttention,
                          ASGV2Config, GeometryAdapter, GeometryTokenLayout,
                          SemanticAdapter, Uni3RGeometryBackbone, WanSemanticHead,
                          semantic_labels_to_rgb)
from uni3r.configs import WanConfig
from uni3r.datasets.scannet_sens import ScannetSens, atomic_json
from uni3r.datasets.semantic_prompt import SCANNET20_NAMES
from uni3r.lseg import LSegFeatureExtractor
from uni3r.novel_view_metrics import (PairedImageMetrics, depth_sums,
                                      rotation_error_degrees)
from uni3r.wan_diffusion import FLOW_PARAMETERIZATION, WanFlowMatching


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data-root", default="")
    p.add_argument("--split-file", default="")
    p.add_argument("--index-dir", default="")
    p.add_argument("--conditions", default="1,2,3",
                   help="comma-separated number of observed views")
    p.add_argument("--num-scenes", type=int, default=32)
    p.add_argument("--sampling-steps", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", default="")
    p.add_argument("--visualization-dir", default="")
    p.add_argument("--visualization-count", type=int, default=0)
    p.add_argument("--lpips-net", choices=("alex", "vgg"), default="alex",
                   help="LPIPS trunk; alex is cached by the project environment")
    p.add_argument("--chamfer-max-points", type=int, default=2048,
                   help="deterministic cap per cloud to bound torch.cdist memory")
    return p.parse_args()


def condition_mask(batch_size, views, observed, device):
    mask = torch.zeros(batch_size, views, device=device)
    if observed == 1:
        mask[:, 0] = 1
    elif observed == 2:
        mask[:, 0] = mask[:, -1] = 1
    elif observed == views:
        mask[:] = 1
    else:
        raise ValueError(f"observed views must be 1, 2 or {views}; got {observed}")
    return mask


def target_views(observed, views):
    if observed == 1:
        return list(range(1, views))
    if observed == 2:
        return list(range(1, views - 1))
    return list(range(views))  # all-view conditional reconstruction


def depth_rgb(depth):
    value = depth.float().cpu()
    valid = torch.isfinite(value) & (value > 0)
    if valid.any():
        low, high = torch.quantile(value[valid], torch.tensor((0.02, 0.98)))
        value = ((value - low) / (high - low).clamp_min(1e-6)).clamp(0, 1)
    else:
        value.zero_()
    # Compact blue -> cyan -> yellow visualization without matplotlib.
    return torch.stack((value, 1 - (2 * value - 1).abs(), 1 - value)).mul(255).byte()


def save_panel(path, condition, target, prediction, target_depth, depth,
               target_semantic_rgb, semantic_rgb, annotations=None):
    """Save a labeled panel; metrics remain in the evaluation JSON."""
    size = target.shape[-2:]
    condition = F.interpolate(condition[None], size, mode="bilinear",
                              align_corners=False)[0]
    target_semantic_rgb = F.interpolate(
        target_semantic_rgb[None].float(), size, mode="nearest")[0].byte()
    semantic_rgb = F.interpolate(
        semantic_rgb[None].float(), size, mode="nearest")[0].byte()
    rows = [
        ((condition + 1) * 127.5).clamp(0, 255).byte(),
        ((target + 1) * 127.5).clamp(0, 255).byte(),
        ((prediction + 1) * 127.5).clamp(0, 255).byte(),
        F.interpolate(depth_rgb(target_depth)[None].float(), size,
                      mode="nearest")[0].byte(),
        F.interpolate(depth_rgb(depth)[None].float(), size,
                      mode="nearest")[0].byte(),
        target_semantic_rgb,
        semantic_rgb,
    ]
    labels = [
        "COND RGB (input)",
        "GT RGB",
        "PRED RGB (novel view)",
        "GT DEPTH",
        "PRED DEPTH",
        "GT SEMANTICS",
        "PRED SEMANTICS (mIoU)",
    ]
    rows = [row.cpu() for row in rows]
    panel = torch.cat(rows, dim=2).permute(1, 2, 0).numpy()
    width = panel.shape[1] // len(rows)
    strip = 34
    canvas = Image.new("RGB", (panel.shape[1], panel.shape[0] + strip), "white")
    canvas.paste(Image.fromarray(panel), (0, strip))
    draw = ImageDraw.Draw(canvas)
    for i, label in enumerate(labels):
        draw.text((i * width + 5, 8), label, fill=(15, 15, 15))
    if annotations:
        draw.text((5, canvas.height - 16), annotations, fill=(80, 80, 80))
    canvas.save(path)


def main():
    args = parse_args()
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    local_rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", local_rank); torch.cuda.set_device(device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    if checkpoint.get("architecture") != ARCHITECTURE or checkpoint.get("stage") != "3":
        raise ValueError("evaluation requires an ASG-v2 Stage 3 checkpoint")
    if checkpoint.get("flow_parameterization") != FLOW_PARAMETERIZATION:
        raise ValueError(
            "invalid Stage 3 checkpoint: it was trained with the reversed flow "
            "direction and cannot be evaluated as a generative model")
    source_world = int(checkpoint["world_size"])
    if world > source_world:
        raise ValueError(
            f"evaluation world size {world} exceeds checkpoint world size "
            f"{source_world}")
    train = argparse.Namespace(**checkpoint["config"])
    cfg = ASGV2Config()

    backbone = Uni3RGeometryBackbone(train.encoder_ckpt, device,
                                     torch.bfloat16).eval()
    geometry = GeometryAdapter(cfg).to(device).eval()
    semantic_head = WanSemanticHead().to(device).eval()
    geometry.load_state_dict(checkpoint["geometry"])
    semantic_head.load_state_dict(checkpoint["semantic_head"])
    lseg = LSegFeatureExtractor.from_pretrained(train.lseg_ckpt, half_res=True)
    lseg.requires_grad_(False).eval().to(device=device, dtype=torch.bfloat16)
    # P0-1: route semantics through the proven stage1s SemanticAdapter instead
    # of the under-trained WanSemanticHead. Feed LSeg features extracted from
    # the generated RGB through the frozen adapter (open-vocab + residual).
    sem_adapter = SemanticAdapter(cfg).to(device).eval()
    sem_ckpt = getattr(train, "semantic_ckpt", "") or \
        "checkpoints/stage1s/checkpoint-stage1s-best-miou.pt"
    sem_adapter.load_state_dict(torch.load(sem_ckpt, map_location="cpu")["semantics"])
    sem_route = os.environ.get("SEM_ROUTE", "adapter")
    wan_size = getattr(train, "wan_size", "1.3B")
    wan_cfg = WanConfig(model_size=wan_size,
                        ckpt_dir_1_3b=train.wan_ckpt,
                        ckpt_dir_14b=train.wan_ckpt,
                        vae_ckpt=train.vae_ckpt, latent_c=16,
                        latent_grid_g=32, wan_latent_grid=32, skip_t5=True,
                        lora_rank=train.lora_rank, lora_alpha=train.lora_alpha)
    dit = make_dit(train, wan_cfg, rank, device).eval()
    if world == source_world:
        shard = torch.load(f"{args.checkpoint}.rank{rank}", map_location="cpu")
        load_local_trainable_state(dit, shard["dit"])
    else:
        # Each trainable LoRA parameter is present in exactly one source-rank
        # file; merge those full parameters for a smaller evaluation world.
        merged = {}
        for source_rank in range(source_world):
            shard = torch.load(
                f"{args.checkpoint}.rank{source_rank}",
                map_location="cpu", weights_only=False)
            for name, value in shard["dit"].items():
                if value.numel():
                    if name in merged:
                        raise RuntimeError(
                            f"LoRA parameter appears in multiple shards: {name}")
                    merged[name] = value
        with FSDP.summon_full_params(
                dit, writeback=True, rank0_only=False):
            params = dict(dit.named_parameters())

            def canonical(name):
                return (name.replace("_fsdp_wrapped_module.", "")
                            .replace("_checkpoint_wrapped_module.", ""))

            by_canonical = {}
            for name, parameter in params.items():
                key = canonical(name)
                if key in by_canonical:
                    raise RuntimeError(
                        f"ambiguous FSDP parameter name after normalization: {key}")
                by_canonical[key] = (name, parameter)
            with torch.no_grad():
                for name, value in merged.items():
                    match = by_canonical.get(canonical(name))
                    if match is None:
                        raise RuntimeError(
                            f"cannot map merged LoRA parameter: {name}")
                    target_name, parameter = match
                    if parameter.numel() != value.numel():
                        raise RuntimeError(
                            f"LoRA size mismatch for {target_name}: "
                            f"model={tuple(parameter.shape)} "
                            f"checkpoint={tuple(value.shape)}")
                    parameter.copy_(value.reshape(parameter.shape).to(
                        parameter.device))
    flow = WanFlowMatching(wan_cfg, dit=dit)
    if getattr(train, "text_bank", ""):
        flow.text_bank = torch.load(train.text_bank, map_location="cpu")["embeddings"]
    move_vae(flow.vae, device)
    condition = ASGConditionEncoder(flow.vae).to(device).eval()
    condition.load_state_dict(checkpoint["condition"])
    attention = AGSLocalAttention().to(device).eval()
    attention.load_state_dict(checkpoint["attention"])
    flow.cond_encoder = condition
    flow.latent_preprocessor = attention
    image_metrics = PairedImageMetrics(device, args.lpips_net)

    data = ScannetSens(args.data_root or train.data_root,
                       args.split_file or train.split_file, split="test",
                       cache_dir=args.index_dir or train.index_dir,
                       label_table=train.label_table,
                       frame_stride=train.frame_stride, frame_gap=train.frame_gap,
                       seed=train.seed)
    indices = list(range(rank, min(len(data), args.num_scenes), world))
    loader = DataLoader(Subset(data, indices), batch_size=1, shuffle=False,
                        num_workers=train.workers, collate_fn=collate)
    modes = [int(value) for value in args.conditions.split(",")]
    if args.visualization_dir and rank == 0:
        os.makedirs(args.visualization_dir, exist_ok=True)
    results = {}
    layout = None
    for observed in modes:
        # image: psnr/ssim/lpips sums,count; depth: absrel,delta,count;
        # pose: rotation,translation,count; invalid,total
        totals = torch.zeros(18, device=device, dtype=torch.float64)
        confusion = torch.zeros(21, 21, device=device, dtype=torch.float64)
        for item, batch in enumerate(loader):
            batch = {key: value.to(device, non_blocking=True)
                     for key, value in batch.items()}
            b, views = batch["imgs"].shape[:2]
            layout = GeometryTokenLayout(5, (batch["imgs"].shape[-2] // 16, batch["imgs"].shape[-1] // 16), 24)
            mask = condition_mask(b, views, observed, device)
            with torch.no_grad(), torch.autocast(
                    "cuda", dtype=torch.bfloat16):
                source = lseg.extract_features(batch["imgs"].flatten(0, 1))
                source = source.reshape(b, views, *source.shape[1:])
            text_weights = semantic_bank_weights(
                source, lseg, getattr(train, "text_top_k", 5))
            prompts = semantic_prompts(source, lseg)
            a_true = vae_encode_views(flow.vae, batch["imgs"])
            z = flow.sample(
                prompts,
                cond_imgs=batch["imgs"] * mask[:, :, None, None, None],
                cond_intr=batch["intrinsics"], cond_extr=batch["extrinsics"],
                cond_mask=mask, cond_semantic=source,
                cond_text_weights=text_weights, steps=args.sampling_steps,
                seed=args.seed + indices[item], S=views, canvas_parts=2,
                guide_scale=1.0)
            if z.ndim != 5:
                raise RuntimeError(f"expected sampled [B,C,V,H,2W], got {z.shape}")
            if z.shape[1] == views and z.shape[2] == cfg.latent_channels:
                z = z.permute(0, 2, 1, 3, 4).contiguous()
            if z.shape[1] != cfg.latent_channels:
                raise RuntimeError(f"unexpected sampled latent layout: {z.shape}")
            if z.shape[-1] != 2 * z.shape[-2]:
                raise RuntimeError(f"expected A|G canvas width 2H, got {z.shape}")
            a, g = z.chunk(2, dim=-1)
            # Hard-set observed view A latent to ground-truth VAE encoding
            obs_mask = mask[:, None, :, None, None].to(a.dtype)
            a = a_true * obs_mask + a * (1.0 - obs_mask)
            rgb = vae_decode_views(flow.vae, a)
            tokens = geometry.decoder(g, layout)
            if sem_route == "adapter":
                with torch.no_grad(), torch.autocast(
                        "cuda", dtype=torch.bfloat16):
                    gen_feat = lseg.extract_features(rgb.flatten(0, 1))
                    gen_feat = gen_feat.reshape(b, views, *gen_feat.shape[1:])
                    sem_out = sem_adapter(gen_feat, lseg=lseg, sample=False)
                semantic_logits = sem_out["logits"]
            else:
                semantic_logits = semantic_head(z)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                geometric = backbone.decode_heads(
                    tokens, rgb.to(torch.bfloat16), None,
                    layout.patch_start_idx)
            # Derive metric depth from predicted world_points via predicted
            # c2w extrinsics. The VGGT depth head in this checkpoint is
            # near-flat/undertrained (output ~0.95 constant, AbsRel ~0.22);
            # the point head is accurate, so unproject its world points into
            # each camera frame and take the axial (z) component.
            pred_world = geometric["world_points"].float()   # [B,V,H,W,3]
            pred_extr = geometric["extrinsics"].float()     # [B,V,4,4], c2w
            Rmat = pred_extr[..., :3, :3]
            tvec = pred_extr[..., :3, 3]
            depth = torch.einsum(
                "bvij,bvhwj->bvhwi", Rmat.transpose(-1, -2),
                pred_world - tvec[..., None, None, :])[..., 2].clamp_min(1e-4)
            selected = target_views(observed, views)
            predicted_rgb = rgb[:, selected].flatten(0, 1)
            target_rgb = batch["imgs"][:, selected].flatten(0, 1)
            paired = image_metrics(predicted_rgb, target_rgb)
            count = predicted_rgb.shape[0]
            totals[0] += paired["psnr"].sum(); totals[1] += paired["ssim"].sum()
            totals[2] += paired["lpips"].sum(); totals[3] += count
            target_depth = F.interpolate(
                batch["depth"][:, selected].flatten(0, 1)[:, None],
                depth.shape[-2:], mode="nearest")[:, 0]
            valid = F.interpolate(
                batch["valid_mask"][:, selected].flatten(0, 1)[:, None].float(),
                depth.shape[-2:], mode="nearest")[:, 0].bool()
            totals[4:8] += depth_sums(depth[:, selected].flatten(0, 1),
                                      target_depth, valid)
            pred_extr = geometric["extrinsics"][:, selected].float()
            true_extr = batch["extrinsics"][:, selected].float()
            totals[8] += rotation_error_degrees(pred_extr, true_extr).sum()
            totals[9] += (pred_extr[..., :3, 3] - true_extr[..., :3, 3]).norm(dim=-1).sum()
            totals[10] += pred_extr.shape[0] * pred_extr.shape[1]

            predicted_points = geometric["world_points"][:, selected].float()
            _, target_depth_grid, _, point_valid = resize_targets(
                batch, predicted_points.shape[-3:-1])
            target_points = world_points(
                target_depth_grid, batch["intrinsics"], batch["extrinsics"],
                batch["imgs"].shape[-2:])[:, selected].float()
            point_valid = point_valid[:, selected]
            for bi in range(predicted_points.shape[0]):
                for vi in range(predicted_points.shape[1]):
                    keep = point_valid[bi, vi].flatten()
                    pred = predicted_points[bi, vi].reshape(-1, 3)[keep]
                    truth = target_points[bi, vi].permute(1, 2, 0).reshape(-1, 3)[keep]
                    finite = torch.isfinite(pred).all(1) & torch.isfinite(truth).all(1)
                    pred, truth = pred[finite], truth[finite]
                    if pred.shape[0] < 3:
                        continue
                    totals[11] += (pred - truth).square().sum()
                    totals[12] += pred.numel()
                    aligned = umeyama(pred, truth)
                    totals[13] += (aligned - truth).square().sum()
                    totals[14] += aligned.numel()
                    if pred.shape[0] > args.chamfer_max_points:
                        sample = torch.linspace(
                            0, pred.shape[0] - 1, args.chamfer_max_points,
                            device=device).long()
                        aligned, truth = aligned[sample], truth[sample]
                    distances = torch.cdist(aligned, truth).square()
                    totals[15] += (distances.min(1).values.mean()
                                   + distances.min(0).values.mean()) / 2
                    totals[16] += 1
            totals[17] += 1
            labels = F.interpolate(
                batch["labelmap"][:, selected].flatten(0, 1)[:, None].float(),
                semantic_logits.shape[-2:], mode="nearest")[:, 0].long()
            prediction = semantic_logits[:, selected].argmax(2).flatten(0, 1)
            valid_semantic = labels > 0
            confusion += torch.bincount(
                labels[valid_semantic] * 21 + prediction[valid_semantic],
                minlength=441).reshape(21, 21)
            if (rank == 0 and args.visualization_dir
                    and item < args.visualization_count):
                semantic_rgb = semantic_labels_to_rgb(
                    semantic_logits.argmax(2))
                for view in selected:
                    target_pos = list(selected).index(view)
                    save_panel(
                        os.path.join(args.visualization_dir,
                                     f"{observed}-view-scene-{indices[item]:05d}-target-{view}.png"),
                        batch["imgs"][0, 0], batch["imgs"][0, view],
                        rgb[0, view], target_depth[target_pos], depth[0, view],
                        semantic_labels_to_rgb(labels[target_pos][None, None])[0, 0],
                        semantic_rgb[0, view],
                        annotations=(
                            f"condition={observed} view | target={view} | "
                            "LPIPS/PSNR/SSIM: novel RGB; mIoU: predicted semantics; "
                            "depth/pose/point metrics: evaluation JSON"))
        dist.all_reduce(totals); dist.all_reduce(confusion)
        intersection = confusion.diag()[1:]
        union = confusion[1:, :].sum(1) + confusion[:, 1:].sum(0) - intersection
        present = union > 0
        results[f"{observed}-view"] = {
            "mode": ("novel_view" if observed < 3 else "all_view_reconstruction"),
            "target_views": int(totals[3]),
            "appearance": {"PSNR": float(totals[0] / totals[3].clamp_min(1)),
                           "SSIM": float(totals[1] / totals[3].clamp_min(1)),
                           "LPIPS": float(totals[2] / totals[3].clamp_min(1))},
            "geometry": {"AbsRel": float(totals[4] / totals[6].clamp_min(1)),
                         "delta1_1.25": float(totals[5] / totals[6].clamp_min(1)),
                         "invalid_depth_fraction": float(totals[7] /
                                                         totals[6].clamp_min(1)),
                         "point_mse": float(totals[11] / totals[12].clamp_min(1)),
                         "umeyama_aligned_point_mse": float(
                             totals[13] / totals[14].clamp_min(1)),
                         "umeyama_aligned_chamfer_l2": float(
                             totals[15] / totals[16].clamp_min(1)),
                         "chamfer_max_points_per_cloud": args.chamfer_max_points,
                         "pose_rotation_deg": float(totals[8] /
                                                    totals[10].clamp_min(1)),
                         "pose_translation_l2": float(totals[9] /
                                                      totals[10].clamp_min(1))},
            "semantics": {"mIoU": float((intersection[present] /
                                           union[present]).mean()),
                          "pixel_accuracy": float(intersection.sum() /
                                                  confusion[1:, :].sum().clamp_min(1)),
                          "class_iou": {
                              SCANNET20_NAMES[i]: float(intersection[i] /
                                                        union[i].clamp_min(1))
                              for i in range(20)}}}
    dist.destroy_process_group()
    if rank == 0:
        output = args.output or os.path.join(os.path.dirname(args.checkpoint),
                                             "evaluation-novel-view.json")
        report = {"checkpoint": os.path.realpath(args.checkpoint),
                  "global_step": checkpoint["global_step"],
                  "samples": min(len(data), args.num_scenes),
                  "sampling_steps": args.sampling_steps,
                  "metric_sources": {
                      "appearance": "Wan VAE decoded target-view A latent",
                      "geometry": "VGGT geometry heads decoded from generated G latent",
                      "semantics": "Wan semantic head decoded from generated A|G canvas"},
                  "visualization_legend": {
                      "COND RGB": "observed input image",
                      "GT RGB": "ground-truth target view",
                      "PRED RGB": "generated novel view; appearance PSNR/SSIM/LPIPS",
                      "GT/PRED DEPTH": "ground truth and predicted depth; AbsRel/delta1",
                      "GT/PRED SEMANTICS": "ground truth and predicted semantic RGB; mIoU/pixel accuracy",
                      "instance": "not enabled in current Stage 3"},
                  "visualization_dir": (os.path.realpath(args.visualization_dir)
                                        if args.visualization_dir else None),
                  "conditions": results}
        atomic_json(output, report)
        print(json.dumps(report, indent=2)); print("saved", output)


if __name__ == "__main__":
    main()
