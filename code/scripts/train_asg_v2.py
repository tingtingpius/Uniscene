"""Staged ASG-v2 adapter training on the fixed ScanNet scene split."""

import argparse
import json
import math
import os
import random
import sys

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Subset
from torch.utils.data.distributed import DistributedSampler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.train_unified_scene import EpochBatches, collate
from uni3r.asg_latent import pack_asg, vae_encode_views, vae_decode_views
from uni3r.geometry_warp import warp_latent_views
from uni3r.asg_v2 import (ARCHITECTURE, ASGConditionEncoder,
                          AGSLocalAttention, ASGV2Config, GeometryAdapter,
                          SemanticAdapter, WanSemanticHead,
                          Uni3RGeometryBackbone, diagonal_kl_to_reference,
                          discriminative_instance_loss, geometry_token_loss,
                          semantic_labels_to_rgb)
from uni3r.configs import WanConfig
from uni3r.datasets.scannet_sens import ScannetSens
from uni3r.lseg import LSegFeatureExtractor
from uni3r.datasets.semantic_prompt import (SCANNET20_NAMES,
                                            build_seg_prompt_colors,
                                            build_seg_prompt_nocolors)
from uni3r.wan_diffusion import (FLOW_PARAMETERIZATION, WanFlowMatching,
                                   load_wan_vae)

# Reuse the working, memory-safe Wan-1.3B FSDP loader from v1.
from scripts.train_asg_wan import (load_local_trainable_state,
                                   local_trainable_state, make_dit)


from uni3r.joint_alignment import (CONTRACT, GEOMETRY_CONTRACT, SemanticAuxiliary, observed_conditions,
                                  decode_train, palette_loss, palette_labels, palette_logits,
                                  masked_mean, generated_geometry, geometry_losses,
                                  reprojection_losses, predict_joint)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=("1g", "1s", "3"), required=True,
                   help="geometry adapter, semantic adapter, or Wan joint training")
    p.add_argument("--data-root", default="data/scannet/scans")
    p.add_argument("--split-file", default="configs/scannet_full_split.json")
    p.add_argument("--index-dir", default="cache/sens_index_full")
    p.add_argument("--label-table", default="configs/scannetv2-labels.combined.tsv")
    p.add_argument("--encoder-ckpt", default="checkpoints/pretrained_models/arbitrary_views.pth")
    p.add_argument("--lseg-ckpt", default="checkpoints/pretrained_models/demo_e200.ckpt")
    p.add_argument("--wan-size", choices=("1.3B", "14B"), default="14B")
    p.add_argument("--wan-ckpt", default="checkpoints/Wan2.1-I2V-14B-480P")
    p.add_argument("--vae-ckpt", default="checkpoints/wan/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth")
    p.add_argument("--geometry-ckpt", default="")
    p.add_argument("--semantic-ckpt", default="")
    p.add_argument("--output-dir", default="checkpoints/asg_v2_wan14b")
    p.add_argument("--resume", default="")
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--frame-stride", type=int, default=10)
    p.add_argument("--frame-gap", type=int, default=20)
    p.add_argument("--lr", type=float, default=1e-4,
                   help="learning rate for newly initialized ASG modules")
    p.add_argument("--wan-lr", type=float, default=5e-5,
                   help="learning rate for Wan LoRA parameters")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--max-steps", type=int, default=40000)
    p.add_argument("--min-epochs", type=int, default=2)
    p.add_argument("--val-every", type=int, default=2)
    p.add_argument("--val-every-steps", type=int, default=5000)
    p.add_argument("--lr-patience", type=int, default=2)
    p.add_argument("--early-stop-patience", type=int, default=4)
    p.add_argument("--min-delta", type=float, default=0.005)
    p.add_argument("--lora-rank", type=int, default=32)
    p.add_argument("--lora-alpha", type=int, default=64)
    p.add_argument("--disable-ags-attention", action="store_true")
    p.add_argument("--skip-t5", action="store_true", help="shape-only smoke test")
    p.add_argument("--text-bank", default="")
    p.add_argument("--text-top-k", type=int, default=5)
    p.add_argument("--seg-prompt-mode", choices=("lut", "colorjson"),
                   default="lut",
                   help="lut: fixed color LUT, no colors in prompt; "
                        "colorjson: Vision-Banana class->color map in prompt")
    p.add_argument("--seg-pixel-weight", type=float, default=1.0,
                   help="weight for decoded-SegRGB L1 loss (0 disables)")
    p.add_argument("--camera-drop-prob", type=float, default=0.5,
                   help="probability of omitting per-view camera conditions (Gen3R: 0.5)")
    p.add_argument("--pixel-weight", type=float, default=1.0, help="weight for pixel-space L1+gradient loss on decoded RGB")
    p.add_argument("--token-weight", type=float, default=1.0)
    p.add_argument("--head-weight", type=float, default=0.2)
    p.add_argument("--feature-weight", type=float, default=1.0)
    p.add_argument("--semantic-weight", type=float, default=1.0)
    p.add_argument("--focal-gamma", type=float, default=2.0)
    p.add_argument("--instance-weight", type=float, default=0.0)
    p.add_argument("--align-weight", type=float, default=0.05)
    p.add_argument("--flow-weight", type=float, default=1.0)
    p.add_argument("--joint-alignment", action="store_true")
    p.add_argument("--init-checkpoint", default="", help="model weights only, new optimizer and step counter")
    p.add_argument("--disable-lseg-condition", action="store_true")
    p.add_argument("--teacher-weight", type=float, default=.1)
    p.add_argument("--palette-weight", type=float, default=1.0)
    p.add_argument("--palette-temperature", type=float, default=.02)
    p.add_argument("--geometry-supervision-weight", type=float, default=.2)
    p.add_argument("--geometry-flow-weight", type=float, default=.25)
    p.add_argument("--reprojection-weight", type=float, default=.1)
    p.add_argument("--joint-val-samples", type=int, default=64)
    p.add_argument("--val-inference-steps", type=int, default=20)
    p.add_argument("--alignment-warmup-steps",type=int,default=1000)
    p.add_argument("--smoke-grad-check", action="store_true")
    args = p.parse_args()
    if args.joint_alignment:
        if args.stage != "3" or args.skip_t5 or args.text_bank:
            p.error("Joint alignment requires Stage3 and the real color prompt text encoder")
        if args.seg_prompt_mode != "colorjson" or args.camera_drop_prob != 0:
            p.error("Joint alignment requires --seg-prompt-mode colorjson --camera-drop-prob 0")
        if args.palette_temperature <= 0 or min(args.palette_weight, args.teacher_weight, args.geometry_supervision_weight, args.reprojection_weight) < 0:
            p.error("Invalid alignment loss configuration")
    if args.resume and args.init_checkpoint:
        p.error("Choose resume or weight initialization, not both")
    if args.save_every < 1 or args.val_every_steps < 1:
        p.error("Save/validation intervals must be positive")
    return args


def build_dataset(args, split):
    return ScannetSens(args.data_root, args.split_file, split=split,
                       cache_dir=args.index_dir, label_table=args.label_table,
                       frame_stride=args.frame_stride, frame_gap=args.frame_gap,
                       seed=args.seed)


def move_vae(vae, device):
    vae.model.to(device)
    vae.device = device
    vae.mean = vae.mean.to(device)
    vae.std = vae.std.to(device)
    vae.scale = [vae.mean, 1 / vae.std]


def load_component(path, key, module):
    if not path:
        return
    state = torch.load(path, map_location="cpu")
    if state.get("architecture") != ARCHITECTURE:
        raise ValueError(f"{path} is not an ASG-v2 checkpoint")
    module.load_state_dict(state[key])


def unwrap(module):
    return getattr(module, "module", module)


def semantic_prompts(source, lseg):
    """Turn observed RGB semantics into leakage-free UMT5 prompts."""
    b, v = source.shape[:2]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = lseg.decode_feature(source.flatten(0, 1), labelset=SCANNET20_NAMES)
    probs = logits.float().softmax(1).mean((-1, -2)).reshape(b, v, -1).mean(1)
    prompts = []
    for row in probs:
        ids = row.topk(min(6, row.numel())).indices.tolist()
        names = [SCANNET20_NAMES[i] for i in ids if row[i] > 0.03]
        prompts.append("an indoor scene with " + ", ".join(names or ["walls and floor"]))
    return prompts


def resize_labels(batch, size):
    labels = F.interpolate(batch["labelmap"].flatten(0, 1)[:, None].float(),
                           size, mode="nearest")[:, 0].long()
    instances = F.interpolate(batch["instance_map"].flatten(0, 1)[:, None].float(),
                              size, mode="nearest")[:, 0].long()
    return labels, instances


def safe_cross_entropy(logits, labels, weight=None, ignore_index=0):
    if not (labels != ignore_index).any():
        return logits.sum() * 0.0
    return F.cross_entropy(logits, labels, weight=weight, ignore_index=ignore_index)

def focal_cross_entropy(logits, labels, gamma=2.0, ignore_index=0):
    valid = labels != ignore_index
    if not valid.any():
        return logits.sum() * 0.0
    flat_logits = logits.permute(0, 2, 3, 1).reshape(-1, logits.shape[1])
    flat_labels = labels.reshape(-1)
    flat_logits = flat_logits[valid.reshape(-1)]
    flat_labels = flat_labels[valid.reshape(-1)]
    ce = F.cross_entropy(flat_logits, flat_labels, reduction="none")
    return ((1.0 - torch.exp(-ce)).pow(gamma) * ce).mean()

def semantic_bank_weights(source, lseg, top_k=5):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = lseg.decode_feature(source.flatten(0, 1), labelset=SCANNET20_NAMES)
    b, v = source.shape[:2]
    probs = logits.float().softmax(1).mean((-1, -2)).reshape(b, v, -1).mean(1)
    k = min(max(1, top_k), probs.shape[-1])
    values, indices = probs.topk(k, dim=-1)
    values = values / values.sum(-1, keepdim=True).clamp_min(1e-6)
    return torch.zeros_like(probs).scatter(1, indices, values)

def median_scale_align(prediction, target, valid):
    """Resolve the RGB-only depth scale ambiguity independently per view."""
    flat_valid = valid.flatten(0, 1).flatten(1)
    flat_prediction = prediction.flatten(0, 1).flatten(1)
    flat_target = target.flatten(0, 1).flatten(1)
    samples = torch.where(
        flat_valid, flat_target / flat_prediction.clamp_min(1e-4),
        torch.full_like(flat_target, torch.nan))
    scale = torch.nanmedian(samples, dim=1).values
    scale = torch.nan_to_num(scale, nan=1.0).reshape(
        *prediction.shape[:2], 1, 1)
    return prediction * scale


def main():
    args = parse_args()
    if os.environ.get("VB_FAULTHANDLER"):
        import faulthandler
        faulthandler.dump_traceback_later(
            int(os.environ.get("VB_DUMP_SEC", "90")), repeat=True, exit=False)
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    local_rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    random.seed(args.seed + rank); np.random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)
    os.makedirs(args.output_dir, exist_ok=True)
    if not args.resume:
        existing = os.path.join(
            args.output_dir, f"checkpoint-stage{args.stage}-last.pt")
        if os.path.exists(existing):
            raise FileExistsError(
                f"{existing} already exists; use --resume or a new output dir")

    data = build_dataset(args, "train")
    try:
        validation_data = build_dataset(args, "val")
    except ValueError as exc:
        if args.stage == "3" and "No valid trios" in str(exc):
            validation_data = None
        else:
            raise
    if rank == 0:
        print(json.dumps({"kind": "dataset", "train": data.summary,
                          "validation": (getattr(validation_data, "dataset", validation_data).summary
                                         if validation_data else None)}),
              flush=True)
    if args.joint_alignment:
        if validation_data is None:
            raise ValueError("Joint alignment requires an independent validation split")
        by_scene = {}
        for index, entry in enumerate(validation_data.entries):
            scene = validation_data.scans[entry[0]]["scene"].split("_")[0]
            by_scene.setdefault(scene, []).append(index)
        names = sorted(by_scene)
        count = min(args.joint_val_samples, len(names)) // world * world
        if count < world:
            raise ValueError("Validation needs at least one physical scene per rank")
        selected_names = [names[int(i)] for i in np.linspace(0, len(names)-1, count)]
        selected_indices = [by_scene[name][len(by_scene[name])//2] for name in selected_names]
        validation_data = Subset(validation_data, selected_indices)
        if rank == 0:
            with open(os.path.join(args.output_dir, "validation_manifest.json"), "w") as f:
                json.dump(dict(split="val", epoch=0, indices=selected_indices, physical_scenes=selected_names), f, indent=2)
    sampler = DistributedSampler(data, world, rank, shuffle=True, seed=args.seed)
    steps_per_epoch = math.ceil(len(sampler) / args.batch_size)
    validation_loader = None
    if validation_data is not None:
        validation_sampler = DistributedSampler(validation_data, world, rank,
                                                 shuffle=False)
        validation_loader = DataLoader(
            validation_data, batch_size=args.batch_size,
            sampler=validation_sampler, num_workers=args.workers,
            collate_fn=collate, pin_memory=True)
    cfg = ASGV2Config()
    need_geometry = args.stage in ("1g", "3")
    need_semantics = args.stage in ("1s",) or args.joint_alignment
    backbone = (Uni3RGeometryBackbone(args.encoder_ckpt, device,
                                      torch.bfloat16)
                if need_geometry else None)
    lseg = None
    if need_semantics:
        lseg = LSegFeatureExtractor.from_pretrained(args.lseg_ckpt, half_res=True)
        lseg.requires_grad_(False).eval().to(device=device, dtype=torch.bfloat16)

    geometry = GeometryAdapter(cfg).to(device) if need_geometry else None
    semantics = SemanticAdapter(cfg).to(device) if args.stage == "1s" else None
    # Removed WanSemanticHead: segmentation is now generated as an S canvas tile
    # (a color image), decoded/read back Vision-Banana style.
    semantic_head = None
    load_component(args.geometry_ckpt, "geometry", geometry)
    load_component(args.semantic_ckpt, "semantics", semantics)
    if args.stage == "3":
        if not args.geometry_ckpt:
            raise ValueError("stage 3 requires accepted --geometry-ckpt")
        geometry.requires_grad_(False).eval()
        if semantics is not None:
            semantics.requires_grad_(False).eval()
    if geometry is not None and world > 1 and any(p.requires_grad for p in geometry.parameters()):
        geometry = DDP(geometry, device_ids=[local_rank])
    if semantics is not None and world > 1 and any(p.requires_grad for p in semantics.parameters()):
        semantics = DDP(semantics, device_ids=[local_rank])

    wan_cfg = WanConfig(model_size=args.wan_size,
                        ckpt_dir_1_3b=args.wan_ckpt,
                        ckpt_dir_14b=args.wan_ckpt,
                        vae_ckpt=args.vae_ckpt, latent_c=16,
                        latent_grid_g=32, wan_latent_grid=32, skip_t5=(args.skip_t5 or bool(args.text_bank)),
                        lora_rank=args.lora_rank, lora_alpha=args.lora_alpha)
    vae = load_wan_vae(wan_cfg)
    move_vae(vae, device)
    attention = condition = flow = dit = None

    def _is_i2v(d):
        try:
            with open(os.path.join(d, "config.json")) as _f:
                return json.load(_f).get("model_type") == "i2v"
        except Exception:
            return False

    i2v = _is_i2v(args.wan_ckpt)
    if args.joint_alignment and not i2v:
        raise ValueError("Joint semantic conditions require the I2V Wan checkpoint")
    if args.stage == "3":
        if not i2v:
            # T2V path: custom encoder that prepends visual tokens to the text
            # context. I2V uses the native image branch -> not needed.
            condition = ASGConditionEncoder(vae).to(device)
            if world > 1:
                condition = DDP(condition, device_ids=[local_rank])
        attention = AGSLocalAttention().to(device)
        if args.disable_ags_attention:
            attention.requires_grad_(False)
            attention = None
        elif world > 1:
            attention = DDP(attention, device_ids=[local_rank])
        dit = make_dit(args, wan_cfg, rank, device)
        flow = WanFlowMatching(wan_cfg, dit=dit, cond_encoder=condition,
                               latent_preprocessor=attention)
        move_vae(flow.vae, device)
        if args.joint_alignment:
            with open(os.path.join(args.wan_ckpt, "config.json")) as f:
                model_spec = json.load(f)
            flow.alignment_aux = SemanticAuxiliary(model_spec["dim"], model_spec["num_layers"]//2-1,
                                                   not args.disable_lseg_condition).to(device)
            # The feature projection is auxiliary; final labels always come from SegRGB.
            flow.seg_head.requires_grad_(False)
            flow.semantic_slots_unknown = True
            flow.geometry_flow_weight = args.geometry_flow_weight
        if args.text_bank:
            flow.text_bank = torch.load(args.text_bank, map_location="cpu")["embeddings"]

    params = []
    for module in (geometry, semantics, attention, condition):
        if module is not None:
            params.extend(p for p in module.parameters() if p.requires_grad)
    alignment_params = (list(flow.alignment_aux.parameters()) if args.joint_alignment else [])
    params += alignment_params
    wan_params = ([p for p in dit.parameters() if p.requires_grad]
                  if dit is not None else [])
    # Standalone non-FSDP camera branch (Gen3R T_cam): trainable but outside the
    # FSDP-wrapped DiT; join the wan optimizer group and all-reduce its grads.
    cam_params = []
    if flow is not None:
        cam_params = [p for p in flow.cam_enc.parameters() if p.requires_grad] + \
                     [p for p in flow.cam_tok_norm.parameters() if p.requires_grad] + \
                     [flow.cam_proj_in.weight, flow.cam_proj_in.bias,
                      flow.cam_layer_raw]
        if not args.joint_alignment:
            cam_params += list(flow.seg_head.parameters())
    wan_params = wan_params + cam_params
    optimizer_groups = [{"params": params, "lr": args.lr}]
    if wan_params:
        optimizer_groups.append({"params": wan_params, "lr": args.wan_lr})
    optimizer = torch.optim.AdamW(optimizer_groups, weight_decay=0.01)
    last = os.path.join(args.output_dir, f"checkpoint-stage{args.stage}-last.pt")
    milestone_every = max(1, args.val_every_steps)
    start_epoch = start_step = global_step = 0
    early = {"best_score": -float("inf"), "best_absrel": float("inf"),
             "best_miou": -float("inf"), "best_flow": float("inf"),
             "last_significant_score": -float("inf"), "no_improve": 0}
    class_counts = torch.ones(cfg.num_classes, device=device,
                              dtype=torch.float64)
    if args.init_checkpoint:
        initialized = torch.load(args.init_checkpoint, map_location="cpu")
        if initialized.get("world_size") != world or initialized.get("model_size") != args.wan_size:
            raise ValueError("Weight initialization requires matching FSDP ranks/model size")
        if initialized.get("flow_parameterization") != FLOW_PARAMETERIZATION:
            raise ValueError("Initialization flow parameterization mismatch")
        geometry.load_state_dict(initialized["geometry"], strict=True)
        if attention is not None:
            unwrap(attention).load_state_dict(initialized["attention"], strict=True)
        initial_shard = torch.load(f"{args.init_checkpoint}.rank{rank}", map_location="cpu")
        expected = {n for n,p in dit.named_parameters() if p.requires_grad}
        if set(initial_shard["dit"]) != expected:
            raise ValueError("Initialization LoRA parameter names mismatch")
        load_local_trainable_state(dit, initial_shard["dit"])
        flow.load_camera_seg_state(initialized.get("camera_seg"))
        if "alignment_aux" in initialized and args.joint_alignment:
            flow.alignment_aux.load_state_dict(initialized["alignment_aux"], strict=True)
        if rank == 0:
            print(json.dumps(dict(kind="weight_initialization", source=args.init_checkpoint,
                                  source_step=initialized["global_step"], optimizer="new")), flush=True)
        del initialized, initial_shard
    if args.resume:
        saved = torch.load(args.resume, map_location="cpu")
        if saved.get("architecture") != ARCHITECTURE or saved.get("stage") != args.stage:
            raise ValueError("resume architecture/stage mismatch")
        if (saved.get("dataset_fingerprint") is not None
                and saved["dataset_fingerprint"] != data.fingerprint):
            raise ValueError("resume dataset/split mismatch")
        if (args.stage == "3"
                and saved.get("flow_parameterization") != FLOW_PARAMETERIZATION):
            raise ValueError(
                "incompatible Stage 3 checkpoint: the old flow direction was "
                "reversed; restart Stage 3 from the accepted adapters")
        if args.joint_alignment:
            if saved.get("conditioning_contract") != CONTRACT:
                raise ValueError("Legacy weights require --init-checkpoint; optimizer resume is unsafe")
            for key in ["disable_lseg_condition", "palette_temperature", "frame_gap", "frame_stride"]:
                if saved["config"][key] != getattr(args, key):
                    raise ValueError(f"Resume contract differs: {key}")
            flow.alignment_aux.load_state_dict(saved["alignment_aux"], strict=True)
        elif saved.get("conditioning_contract") == CONTRACT:
            raise ValueError("Aligned checkpoint requires --joint-alignment")
        if saved.get("world_size") != world:
            raise ValueError("Resume requires the original FSDP rank count")
        if geometry is not None: unwrap(geometry).load_state_dict(saved["geometry"])
        if semantics is not None: unwrap(semantics).load_state_dict(saved["semantics"])
        if attention is not None: unwrap(attention).load_state_dict(saved["attention"])
        if condition is not None: unwrap(condition).load_state_dict(saved["condition"])
        shard = torch.load(f"{args.resume}.rank{rank}", map_location="cpu")
        if dit is not None: load_local_trainable_state(dit, shard["dit"])
        if flow is not None:
            flow.load_camera_seg_state(saved.get("camera_seg"))
            # Move standalone (non-FSDP) modules to device BEFORE loading the
            # optimizer so its state lands on the correct device.
            flow.cam_enc.to(device=device, dtype=torch.float32)
            flow.cam_tok_norm.to(device=device, dtype=torch.float32)
            flow.cam_proj_in.to(device=device, dtype=torch.float32)
            flow.cam_layer_raw.data = flow.cam_layer_raw.data.to(device)
            flow.seg_head.to(device=device, dtype=torch.float32)
            flow._cam_on_dev = True
            flow._seg_on_dev = True
        optimizer.load_state_dict(shard["optimizer"])
        # Optimizer state tensors were saved on CPU; relocate each to its param.
        for _og in optimizer.param_groups:
            for _op in _og["params"]:
                _osd = optimizer.state.get(_op)
                if _osd:
                    for _ok, _ov in _osd.items():
                        if torch.is_tensor(_ov):
                            _osd[_ok] = _ov.to(_op.device)
        start_epoch, start_step = saved["epoch"], saved["step"]
        global_step = saved["global_step"]
        if "rng" in shard:
            random.setstate(shard["rng"]["python"]); np.random.set_state(shard["rng"]["numpy"])
            torch.set_rng_state(shard["rng"]["torch"]); torch.cuda.set_rng_state(shard["rng"]["cuda"], device)
        if args.joint_alignment and saved.get("geometry_contract") != GEOMETRY_CONTRACT:
            if rank == 0:
                print(json.dumps(dict(kind="geometry_contract_migration",old=saved.get("geometry_contract"),
                                      new=GEOMETRY_CONTRACT,optimizer="retained",best_metrics="reset")),flush=True)
        else:
            early = saved.get("early", early)
        early.setdefault("best_flow", float("inf"))
        early.setdefault("last_significant_score",
                         early.get("best_score", -float("inf")))
        if "class_counts" in saved:
            class_counts.copy_(saved["class_counts"].to(device))

    if args.joint_alignment:
        flow.cam_enc.to(device=device,dtype=torch.float32)
        flow.cam_tok_norm.to(device=device,dtype=torch.float32)
        flow.cam_proj_in.to(device=device,dtype=torch.float32)
        flow.cam_layer_raw.data = flow.cam_layer_raw.data.to(device)
        flow._cam_on_dev = True
        # Standalone modules must start identically, not merely average gradients.
        for parameter in cam_params+alignment_params:
            dist.broadcast(parameter.data,src=0)
    next_val_step = ((global_step // args.val_every_steps) + 1) * args.val_every_steps
    smoke_first_step=global_step

    def atomic_save(value, path):
        temporary = f"{path}.tmp-{os.getpid()}"
        torch.save(value, temporary); os.replace(temporary, path)

    def save(epoch, step, tag=None):
        path = (last if tag is None else os.path.join(
            args.output_dir, f"checkpoint-stage{args.stage}-{tag}.pt"))
        shard = {}
        if tag is None:
            shard["rng"] = dict(python=random.getstate(), numpy=np.random.get_state(),
                                torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state(device))
        # Only the resumable "last" needs the optimizer state; immutable
        # step-tagged snapshots are model-only to save disk.
        if tag is None:
            shard["optimizer"] = optimizer.state_dict()
        if dit is not None: shard["dit"] = local_trainable_state(dit)
        atomic_save(shard, f"{path}.rank{rank}")
        dist.barrier()
        if rank == 0:
            state = {"architecture": ARCHITECTURE, "stage": args.stage,
                     "flow_parameterization": (FLOW_PARAMETERIZATION
                                                if args.stage == "3" else None),
                     "epoch": epoch, "step": step, "global_step": global_step,
                     "world_size": world, "model_size": args.wan_size,
                     "config": vars(args), "early": early,
                     "class_counts": class_counts.cpu(),
                     "dataset_fingerprint": data.fingerprint,
                     "dataset_summary": data.summary}
            if geometry is not None: state["geometry"] = unwrap(geometry).state_dict()
            if semantics is not None: state["semantics"] = unwrap(semantics).state_dict()
            if attention is not None: state["attention"] = unwrap(attention).state_dict()
            if condition is not None: state["condition"] = unwrap(condition).state_dict()
            if flow is not None: state["camera_seg"] = flow.camera_seg_state()
            if args.joint_alignment:
                state["conditioning_contract"] = CONTRACT
                state["alignment_aux"] = flow.alignment_aux.state_dict()
                state["geometry_contract"] = GEOMETRY_CONTRACT
            atomic_save(state, path)
        dist.barrier()

    @torch.no_grad()
    def validate():
        if args.stage == "1g":
            totals = torch.zeros(5, device=device, dtype=torch.float64)
            unwrap(geometry).eval()
            for batch in validation_loader:
                batch = {key: value.to(device, non_blocking=True)
                         for key, value in batch.items()}
                tokens, patch_start = backbone.encode_tokens(
                    batch["imgs"].to(torch.bfloat16),
                    batch["intrinsics"].to(torch.bfloat16))
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    _, _, decoded, _ = geometry(tokens, patch_start, sample=False)
                    output = backbone.decode_heads(
                        decoded, batch["imgs"].to(torch.bfloat16),
                        None, patch_start)
                prediction = output["depth"].float()
                if prediction.shape[-1] == 1:
                    prediction = prediction[..., 0]
                target = F.interpolate(
                    batch["depth"].flatten(0, 1)[:, None],
                    prediction.shape[-2:], mode="nearest")[:, 0].reshape_as(prediction)
                valid = F.interpolate(
                    batch["valid_mask"].flatten(0, 1)[:, None].float(),
                    prediction.shape[-2:], mode="nearest")[:, 0].bool().reshape_as(prediction)
                valid &= target > 1e-4
                prediction = median_scale_align(prediction, target, valid)
                ratio = torch.maximum(
                    prediction.clamp_min(1e-4) / target.clamp_min(1e-4),
                    target.clamp_min(1e-4) / prediction.clamp_min(1e-4))
                count = valid.sum()
                totals[0] += ((prediction - target).abs() /
                              target.clamp_min(1e-4))[valid].sum()
                totals[1] += (ratio[valid] < 1.25).sum()
                totals[2] += count
                totals[3] += geometry_token_loss(decoded, tokens, cfg).double()
                totals[4] += 1
            dist.all_reduce(totals)
            unwrap(geometry).train()
            metrics = {"AbsRel": float(totals[0] / totals[2].clamp_min(1)),
                       "delta1": float(totals[1] / totals[2].clamp_min(1)),
                       "token_mse": float(totals[3] / totals[4].clamp_min(1))}
            metrics["score"] = -metrics["token_mse"]
            return metrics

        if args.stage == "3":
            if not args.joint_alignment:
                raise ValueError("Legacy Stage3 validation used training loss; use --joint-alignment for real validation")
            from scripts.unified_eval_metrics import confusion_matrix, semantic_result, depth_sums, depth_result, atomic_json
            confusion = torch.zeros(2, 21, 21, device=device, dtype=torch.float64)
            depth_totals = torch.zeros(2, 6, device=device, dtype=torch.float64)
            flow_totals = torch.zeros(2, device=device, dtype=torch.float64)
            cpu_rng, gpu_rng = torch.get_rng_state(), torch.cuda.get_rng_state(device)
            torch.manual_seed(123+rank)
            dit.eval()
            if attention is not None: attention.eval()
            flow.alignment_aux.eval()
            for batch in validation_loader:
                batch = {key:value.to(device) for key,value in batch.items()}
                rgb, depth, labels, _ = predict_joint(flow, backbone, unwrap(geometry), lseg,
                    batch["imgs"][:, :2], batch["intrinsics"], batch["extrinsics"],
                    [build_seg_prompt_colors()] * batch["imgs"].shape[0], steps=args.val_inference_steps)
                for role, views in [(0,[0,1]), (1,[2])]:
                    for view in views:
                        confusion[role] += confusion_matrix(labels[:,view], batch["labelmap"][:,view])
                        depth_totals[role] += depth_sums(depth[:,view], batch["depth"][:,view], batch["valid_mask"][:,view])[0]
                condition = observed_conditions(flow, backbone, unwrap(geometry), lseg,
                    batch["imgs"][:, :2], batch["intrinsics"], batch["extrinsics"])
                a = vae_encode_views(flow.vae, batch["imgs"])
                tokens, start = backbone.encode_tokens(batch["imgs"].to(torch.bfloat16), batch["intrinsics"].to(torch.bfloat16))
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    g = unwrap(geometry).encoder(tokens, start, sample=False)[0]
                teacher_geom=generated_geometry(backbone,unwrap(geometry),g,condition["layout"],
                    batch["imgs"].shape[-2:],batch["extrinsics"],condition["anchors"],batch["imgs"][:,:2],batch["intrinsics"])
                s = vae_encode_views(flow.vae, semantic_labels_to_rgb(batch["labelmap"]).float()/127.5-1)
                loss, _ = flow.training_loss_latent(torch.cat((a,g,s),-1), [build_seg_prompt_colors()]*a.shape[0],
                    condition["images"], batch["intrinsics"], batch["extrinsics"],
                    t=torch.full((a.shape[0],),.5,device=device), cond_mask=condition["mask"],
                    cond_semantic=condition["semantic"], warp_a=condition["warp"], warp_vis=condition["visibility"],
                    cond_canvas=condition["canvas"],geometry_flow_mask=teacher_geom["registration"]["valid"])
                flow_totals += flow_totals.new_tensor([float(loss)*a.shape[0], a.shape[0]])
            for tensor in [confusion, depth_totals, flow_totals]: dist.all_reduce(tensor)
            dit.train()
            if attention is not None: attention.train()
            flow.alignment_aux.train()
            torch.set_rng_state(cpu_rng); torch.cuda.set_rng_state(gpu_rng,device)
            observed, target = semantic_result(confusion[0]), semantic_result(confusion[1])
            geo_observed, geo_target = depth_result(depth_totals[0]), depth_result(depth_totals[1])
            metrics = dict(mIoU=target["mIoU"], AbsRel=geo_target["AbsRel"], delta1=geo_target["delta_1.25"],
                           flow=float(flow_totals[0]/flow_totals[1]), observed_semantics=observed,
                           target_semantics=target, observed_geometry=geo_observed, target_geometry=geo_target,
                           samples=int(flow_totals[1]), semantic_readout="generated_RGB_nearest_palette21")
            metrics["score"] = metrics["delta1"] + metrics["mIoU"] - metrics["AbsRel"]
            if rank == 0:
                atomic_json(os.path.join(args.output_dir,f"validation-step-{global_step:08d}.json"), metrics)
            return metrics

        totals = torch.zeros(2, device=device, dtype=torch.float64)
        confusion = torch.zeros(cfg.num_classes, cfg.num_classes, device=device, dtype=torch.float64)
        unwrap(semantics).eval()
        for batch in validation_loader:
            images = batch["imgs"].to(device, non_blocking=True)
            b, views = images.shape[:2]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                source = lseg.extract_features(images.flatten(0, 1))
                source = source.reshape(b, views, *source.shape[1:])
                output = semantics(source, lseg, sample=False)
            cosine = F.cosine_similarity(output["features"].float(),
                                         source.float(), dim=2)
            totals[0] += cosine.sum().double()
            totals[1] += cosine.numel()
            labels, _ = resize_labels(batch, output["logits"].shape[-2:])
            labels = labels.to(device)
            prediction = output["labels"].flatten(0, 1)
            mask = labels > 0
            confusion += torch.bincount(
                labels[mask] * cfg.num_classes + prediction[mask],
                minlength=cfg.num_classes ** 2).reshape(cfg.num_classes,
                                                        cfg.num_classes)
        dist.all_reduce(totals); dist.all_reduce(confusion)
        unwrap(semantics).train()
        intersection = confusion.diag()[1:]
        union = (confusion[1:, :].sum(1) + confusion[:, 1:].sum(0)
                 - intersection)
        valid = union > 0
        metrics = {"mIoU": float((intersection[valid] / union[valid]).mean()),
                   "pixel_accuracy": float(intersection.sum() /
                                           confusion[1:, :].sum().clamp_min(1)),
                   "feature_cosine": float(totals[0] / totals[1].clamp_min(1))}
        metrics["score"] = metrics["mIoU"]
        return metrics

    stop = False
    for epoch in range(start_epoch, args.epochs):
        sampler.set_epoch(epoch)
        batches = EpochBatches(sampler, args.batch_size, epoch,
                               start_step if epoch == start_epoch else 0,
                               steps_per_epoch, with_epoch=True)
        loader = DataLoader(data, batch_sampler=batches, num_workers=args.workers,
                            collate_fn=collate, pin_memory=True)
        for local_step, batch in enumerate(loader):
            batch = {key: value.to(device, non_blocking=True)
                     for key, value in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            losses = {}
            with torch.no_grad():
                a = vae_encode_views(vae, batch["imgs"])

            condition_bundle = None
            teacher_features = None
            if args.joint_alignment:
                condition_bundle = observed_conditions(flow, backbone, unwrap(geometry), lseg,
                    batch["imgs"][:, :2], batch["intrinsics"], batch["extrinsics"])
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    target_features = lseg.extract_features(batch["imgs"][:, 2].contiguous()).float()
                teacher_features = torch.cat((condition_bundle["semantic"], target_features[:,None]),1)
            g = s = None
            if geometry is not None:
                tokens, patch_start = backbone.encode_tokens(
                    batch["imgs"].to(torch.bfloat16),
                    batch["intrinsics"].to(torch.bfloat16))
                if args.stage == "3":
                    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                        g, _ = unwrap(geometry).encoder(tokens, patch_start,
                                                        sample=False)[:2]
                else:
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        g, g_stats, decoded, layout = geometry(tokens, patch_start)
                        losses["g_token"] = geometry_token_loss(decoded, tokens, cfg)
                        predicted = backbone.decode_heads(
                            decoded, batch["imgs"].to(torch.bfloat16),
                            None, patch_start)
                    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                        target = backbone.decode_heads(
                            tokens, batch["imgs"].to(torch.bfloat16),
                            None, patch_start)
                    losses["g_depth"] = F.smooth_l1_loss(predicted["depth"].float(),
                                                          target["depth"].float())
                    losses["g_point"] = F.smooth_l1_loss(predicted["world_points"].float(),
                                                          target["world_points"].float())
                    losses["g_camera"] = F.smooth_l1_loss(predicted["pose_enc"].float(),
                                                           target["pose_enc"].float())
                    losses["g_align"] = diagonal_kl_to_reference(g_stats, a)

            semantic_output = None
            if semantics is not None:
                b, v = batch["imgs"].shape[:2]
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    source = lseg.extract_features(batch["imgs"].flatten(0, 1))
                    source = source.reshape(b, v, *source.shape[1:])
                if args.stage == "3":
                    semantic_output = None
                    s = None
                else:
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        semantic_output = semantics(source, lseg)
                    s = semantic_output["latent"]
                    decoded_features = semantic_output["features"]
                    losses["s_feature"] = (1 - F.cosine_similarity(
                        decoded_features.float(), source.float(), dim=2)).mean()
                    labels, _ = resize_labels(batch,
                                              semantic_output["logits"].shape[-2:])
                    class_counts.add_(torch.bincount(
                        labels.reshape(-1), minlength=cfg.num_classes).double())
                    class_weights = class_counts.sum().div(
                        class_counts.clamp_min(1)).sqrt()
                    class_weights = (class_weights / class_weights[1:].mean()).float()
                    class_weights[0] = 0
                    losses["s_class"] = safe_cross_entropy(
                        semantic_output["logits"].flatten(0, 1), labels,
                        weight=class_weights, ignore_index=0)
                    if args.instance_weight:
                        _, embedding_instances = resize_labels(
                            batch,
                            semantic_output["instance_embeddings"].shape[-2:])
                        losses["s_instance"] = discriminative_instance_loss(
                            semantic_output["instance_embeddings"],
                            embedding_instances)
                    losses["s_align"] = diagonal_kl_to_reference(
                        semantic_output["stats"], a)

            if flow is not None:
                b, views = batch["imgs"].shape[:2]
                # GT segmentation color image [B,V,3,H,W] and its VAE S latent.
                seg_rgb_gt = semantic_labels_to_rgb(batch["labelmap"])
                seg_rgb_gt_f = seg_rgb_gt.float() / 127.5 - 1.0
                s_lat = vae_encode_views(vae, seg_rgb_gt_f)
                z = torch.cat((a, g, s_lat), dim=-1)
                view_mask = torch.zeros(b, views, device=device,
                                        dtype=batch["imgs"].dtype)
                view_mask[:, :2 if args.joint_alignment else 1] = 1.0
                condition_images = batch["imgs"] * view_mask[:, :, None, None, None]
                condition_intrinsics = batch["intrinsics"]
                condition_extrinsics = batch["extrinsics"]
                _drop_flag = (torch.rand((), device=device) < args.camera_drop_prob).float()
                dist.broadcast(_drop_flag, src=0)   # same drop decision on all ranks
                camera_dropped = bool(_drop_flag.item())
                if camera_dropped:
                    condition_intrinsics = torch.zeros_like(condition_intrinsics)
                    condition_extrinsics = torch.zeros_like(condition_extrinsics)
                # The two experiments differ ONLY by the color mapping in text.
                _p = (build_seg_prompt_colors() if args.seg_prompt_mode == "colorjson"
                      else build_seg_prompt_nocolors())
                seg_prompts = [_p for _ in range(b)]
                if not args.joint_alignment:
                    with torch.no_grad():
                        _dep = batch["depth"][:, None]
                        warp_a, warp_vis = warp_latent_views(
                            a.float(), _dep.float(),
                            batch["intrinsics"].float(),
                            batch["extrinsics"].float())
                if args.joint_alignment:
                    with torch.no_grad():
                        teacher_geom=generated_geometry(backbone,unwrap(geometry),g,condition_bundle["layout"],
                            batch["imgs"].shape[-2:],batch["extrinsics"],condition_bundle["anchors"],batch["imgs"][:,:2],batch["intrinsics"])
                    z = torch.cat((a,g,s_lat), dim=-1)
                    warp_a, warp_vis = condition_bundle["warp"], condition_bundle["visibility"]
                losses["flow"], flow_details = flow.training_loss_latent(
                    z, seg_prompts, condition_images,
                    condition_intrinsics, condition_extrinsics,
                    cond_mask=view_mask, cond_semantic=(condition_bundle["semantic"] if args.joint_alignment else None),
                    warp_a=warp_a, warp_vis=warp_vis,
                    cond_canvas=(condition_bundle["canvas"] if args.joint_alignment else None),
                    geometry_flow_mask=(teacher_geom["registration"]["valid"] if args.joint_alignment else None))
                clean = flow_details["x_t"] - flow_details["t"] * torch.stack(flow_details["pred"])
                _at, _gt, _st = clean.chunk(3, dim=-1)
                # Pixel-space L1 + gradient on decoded RGB (anti mode-collapse).
                a_clean = _at.to(device=device, dtype=torch.bfloat16)
                # Inline VAE decode WITHOUT @torch.no_grad so gradients flow to DiT
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    _b, _c, _v, _h, _w = a_clean.shape
                    _videos = [x[:, None] for x in a_clean.permute(0, 2, 1, 3, 4).reshape(_b * _v, _c, _h, _w)]
                    _frames = torch.stack(flow.vae.decode(_videos))[:, :, 0]
                    rgb_clean = _frames.reshape(_b, _v, *_frames.shape[1:])
                rgb_clean = rgb_clean.to(device=device, dtype=torch.float32)
                rgb_gt = batch["imgs"].to(device=device, dtype=rgb_clean.dtype)
                losses["pixel_l1"] = (rgb_clean - rgb_gt).abs().mean()
                _pdx = rgb_clean[..., 1:] - rgb_clean[..., :-1]
                _tdx = rgb_gt[..., 1:] - rgb_gt[..., :-1]
                _pdy = rgb_clean[..., 1:, :] - rgb_clean[..., :-1, :]
                _tdy = rgb_gt[..., 1:, :] - rgb_gt[..., :-1, :]
                losses["pixel_grad"] = (_pdx - _tdx).abs().mean() + (_pdy - _tdy).abs().mean()
                # Segmentation pixel L1: decode the generated S tile vs GT seg.
                if args.seg_pixel_weight > 0:
                    s_clean = _st.to(device=device, dtype=torch.bfloat16)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        sb, sc2, sv, sh2, sw2 = s_clean.shape
                        _sv = [x[:, None] for x in s_clean.permute(0, 2, 1, 3, 4).reshape(sb * sv, sc2, sh2, sw2)]
                        _sf = torch.stack(flow.vae.decode(_sv))[:, :, 0]
                        seg_pred = _sf.reshape(sb, sv, *_sf.shape[1:]).float()
                    if args.joint_alignment:
                        losses["seg_pixel_l1"] = masked_mean((seg_pred-seg_rgb_gt_f).abs().mean(2), batch["labelmap"]>0)
                    else:
                        losses["seg_pixel_l1"] = (seg_pred - seg_rgb_gt_f).abs().mean()
                if args.joint_alignment:
                    if args.seg_pixel_weight <= 0:
                        seg_pred = decode_train(flow.vae, _st)
                    counts = torch.bincount(batch["labelmap"].reshape(-1), minlength=21).double()
                    dist.all_reduce(counts); class_counts.add_(counts)
                    weights = (class_counts[1:].max()/class_counts.clamp_min(1)).sqrt().clamp(1,10)
                    weights = (weights / weights[1:].mean()).float(); weights[0] = 0
                    losses["palette_ce"] = palette_loss(seg_pred, batch["labelmap"], weights, args.palette_temperature)
                    losses["teacher_feature"] = flow.alignment_aux.feature_loss(
                        flow_details["hidden"], flow_details["grid"], teacher_features, batch["labelmap"])
                    geom = generated_geometry(backbone, unwrap(geometry), _gt, condition_bundle["layout"],
                                              batch["imgs"].shape[-2:], batch["extrinsics"],
                                              condition_bundle["anchors"],batch["imgs"][:,:2],batch["intrinsics"])
                    losses.update(geometry_losses(geom, batch["depth"], batch["valid_mask"],
                                                  batch["intrinsics"], batch["extrinsics"]))
                    losses.update(reprojection_losses(rgb_clean, geom["depth"], palette_logits(seg_pred,args.palette_temperature).softmax(2),
                        batch["depth"], batch["valid_mask"], batch["labelmap"], batch["intrinsics"], batch["extrinsics"]))
                    if args.smoke_grad_check and global_step == smoke_first_step:
                        for name,tensor in dict(A=rgb_clean,G=geom["depth"],S=seg_pred,mid=flow_details["hidden"]).items():
                            if not tensor.requires_grad:
                                raise RuntimeError(f"Detached supervision branch: {name}")
                        _st.retain_grad(); _gt.retain_grad(); flow_details["hidden"].retain_grad()
                        print(json.dumps(dict(kind="gradient_graph",rank=rank,branches=["A","G","S","Wan_mid"])),flush=True)
                else:
                    # Auxiliary palette classification CE on the S latent.
                    if not getattr(flow, "_seg_on_dev", False):
                        flow.seg_head.to(device=device, dtype=torch.float32)
                        flow._seg_on_dev = True
                    _sb, _sc, _sv, _sh, _sw = _st.shape
                    _sl = _st.permute(0, 2, 1, 3, 4).reshape(_sb * _sv, _sc, _sh, _sw)
                    _logits = flow.seg_head(_sl.float())
                    _gtl = batch["labelmap"].to(device).float()
                    _gts = F.interpolate(_gtl.reshape(-1, 1, *_gtl.shape[-2:]),
                                         size=(_sh, _sw), mode="nearest")
                    _gts = _gts.reshape(_sb, _sv, _sh, _sw).long()
                    losses["seg_ce"] = F.cross_entropy(
                        _logits.reshape(_sb * _sv, 21, _sh, _sw),
                        _gts.reshape(_sb * _sv, _sh, _sw))
                losses["condition_views"] = view_mask.sum(1).float().mean()

            total = a.sum() * 0
            total = total + args.token_weight * losses.get("g_token", 0)
            total = total + args.head_weight * sum(
                losses.get(name, 0) for name in ("g_depth", "g_point", "g_camera"))
            total = total + args.feature_weight * losses.get("s_feature", 0)
            total = total + args.semantic_weight * losses.get("s_class", 0)
            total = total + args.instance_weight * losses.get("s_instance", 0)
            total = total + args.align_weight * (
                losses.get("g_align", 0) + losses.get("s_align", 0))
            total = total + args.flow_weight * losses.get("flow", 0)
            total = total + args.seg_pixel_weight * losses.get("seg_pixel_l1", 0)
            total = total + 1.0 * losses.get("seg_ce", 0)
            alignment_scale = min(1.0,max(.1,global_step/max(1,args.alignment_warmup_steps)))
            total = total + alignment_scale * args.palette_weight * losses.get("palette_ce",0)
            total = total + alignment_scale * args.teacher_weight * losses.get("teacher_feature",0)
            total = total + alignment_scale * args.geometry_supervision_weight * sum(losses.get(k,0) for k in ["geometry_depth","geometry_xyz","geometry_camera"])
            total = total + alignment_scale * args.reprojection_weight * sum(losses.get(k,0) for k in ["reproject_rgb","reproject_semantic","reproject_geometry"])
            total = total + args.pixel_weight * (losses.get("pixel_l1", 0) + losses.get("pixel_grad", 0))
            if not torch.isfinite(total):
                raise FloatingPointError(f"non-finite loss on rank {rank}: {losses}")
            total.backward()
            for p in cam_params+alignment_params:
                if p.grad is not None:
                    dist.all_reduce(p.grad)
                    p.grad.div_(world)
            if args.joint_alignment:
                if args.smoke_grad_check and global_step == smoke_first_step:
                    gradients = dict(condition=flow.alignment_aux.condition[-1].weight.grad,
                                     gate=flow.alignment_aux.gate.grad, student=flow.alignment_aux.student.weight.grad,
                                     generated_S=_st.grad, generated_G=_gt.grad, Wan_mid=flow_details["hidden"].grad)
                    for name,grad in gradients.items():
                        if grad is None or not torch.isfinite(grad).all() or not grad.abs().max()>0:
                            raise RuntimeError(f"Missing/nonfinite/zero {name} gradient")
                    print(json.dumps(dict(kind="gradient_pass",rank=rank,**{k:float(v.norm()) for k,v in gradients.items()})),flush=True)
                wan_norm = dit.clip_grad_norm_(float("inf"))
                aux_norm = torch.nn.utils.clip_grad_norm_(params+cam_params,float("inf"))
                combined_norm = torch.sqrt(wan_norm.square()+aux_norm.square())
                if not torch.isfinite(combined_norm):
                    raise FloatingPointError("Nonfinite global gradient norm")
                clip = (1.0 / combined_norm.clamp_min(1.0)).to(device)
                for parameter in params+wan_params:
                    if parameter.grad is not None: parameter.grad.mul_(clip)
            else:
                torch.nn.utils.clip_grad_norm_(params + wan_params, 1.0)
            optimizer.step(); global_step += 1
            if rank == 0 and global_step % args.log_every == 0:
                print(json.dumps({"kind": "step", "stage": args.stage,
                                  "epoch": epoch, "global_step": global_step,
                                  "loss": float(total.detach()),
                                  "batch_size_per_gpu": args.batch_size,
                                  "peak_memory_gib": torch.cuda.max_memory_allocated(device) / 2**30,
                                  "losses": {key: float(value.detach())
                                             for key, value in losses.items()},
                                  "semantic_rgb": args.joint_alignment or semantic_output is not None,
                                  "conditioning_contract": CONTRACT if args.joint_alignment else "legacy",
                                  "alignment_scale": alignment_scale if args.joint_alignment else 0}),
                      flush=True)
            if global_step % args.save_every == 0:
                # resumable "last" + an immutable step-tagged snapshot
                save(epoch, local_step + 1)
                save(epoch, local_step + 1, f"step-{global_step:08d}")
            if (validation_loader is not None
                    and global_step >= next_val_step
                    and global_step % args.val_every_steps == 0):
                metrics = validate()
                score = metrics["score"]
                baseline = early["last_significant_score"]
                threshold = baseline + args.min_delta * max(abs(baseline), 1.0)
                improved = (not math.isfinite(baseline) or score > threshold)
                if improved:
                    early["last_significant_score"] = score
                early["no_improve"] = 0 if improved else early["no_improve"] + 1
                tags = []
                if score > early["best_score"]:
                    early["best_score"] = score; tags.append("best-score")
                if "flow" in metrics and metrics["flow"] < early["best_flow"]:
                    early["best_flow"] = metrics["flow"]; tags.append("best-flow")
                if "AbsRel" in metrics and metrics["AbsRel"] < early["best_absrel"]:
                    early["best_absrel"] = metrics["AbsRel"]; tags.append("best-absrel")
                if "mIoU" in metrics and metrics["mIoU"] > early["best_miou"]:
                    early["best_miou"] = metrics["mIoU"]; tags.append("best-miou")
                if early["no_improve"] > 0 and early["no_improve"] % args.lr_patience == 0:
                    for group in optimizer.param_groups:
                        group["lr"] *= 0.5
                save(epoch, local_step + 1)
                for tag in tags:
                    save(epoch, local_step + 1, tag)
                if rank == 0:
                    print(json.dumps({"kind": "validation", "stage": args.stage,
                                      "epoch": epoch, "global_step": global_step,
                                      **metrics, "no_improve": early["no_improve"],
                                      "lr": optimizer.param_groups[0]["lr"]}),
                          flush=True)
                next_val_step += args.val_every_steps
                stop = early["no_improve"] >= args.early_stop_patience
                if stop:
                    break
            if args.max_steps and global_step >= args.max_steps:
                stop = True; break
        start_step = 0
        if stop:
            save(epoch, local_step + 1)
        if stop:
            break
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
