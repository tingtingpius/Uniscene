"""Evaluate ASG-v2 semantics and write RGB segmentation masks."""

import argparse
import json
import os
import sys

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.train_unified_scene import collate
from uni3r.asg_v2 import (ARCHITECTURE, ASGV2Config, SemanticAdapter,
                          semantic_labels_to_rgb)
from uni3r.datasets.scannet_sens import ScannetSens, atomic_json
from uni3r.lseg import LSegFeatureExtractor


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data-root", default="/data/scannet_scenes")
    p.add_argument("--split-file", default="configs/scannet_scenes_split.json")
    p.add_argument("--index-dir", default="data/sens_index")
    p.add_argument("--label-table", default="configs/scannetv2-labels.combined.tsv")
    p.add_argument("--lseg-ckpt", default="checkpoints/pretrained_models/demo_e200.ckpt")
    p.add_argument("--split", choices=("val", "test"), default="val")
    p.add_argument("--count", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output-dir", default="")
    return p.parse_args()


def save_rgb(tensor, path):
    array = tensor.permute(1, 2, 0).cpu().numpy().astype(np.uint8)
    Image.fromarray(array).save(path)


def main():
    args = parse_args()
    device = torch.device("cuda")
    saved = torch.load(args.checkpoint, map_location="cpu")
    if saved.get("architecture") != ARCHITECTURE:
        raise ValueError("checkpoint is not ASG-v2")
    model = SemanticAdapter(ASGV2Config()).to(device)
    model.load_state_dict(saved["semantics"])
    model.eval()
    lseg = LSegFeatureExtractor.from_pretrained(args.lseg_ckpt, half_res=True)
    lseg.requires_grad_(False).eval().to(device=device, dtype=torch.bfloat16)
    data = ScannetSens(args.data_root, args.split_file, split=args.split,
                       cache_dir=args.index_dir, label_table=args.label_table,
                       seed=args.seed)
    loader = DataLoader(data, batch_size=1, shuffle=False, num_workers=0,
                        collate_fn=collate)
    output_dir = args.output_dir or os.path.join(
        os.path.dirname(args.checkpoint), f"semantic-rgb-{args.split}")
    os.makedirs(output_dir, exist_ok=True)
    confusion = torch.zeros(21, 21, dtype=torch.float64, device=device)
    written = 0
    with torch.no_grad():
        for batch_index, batch in enumerate(loader):
            images = batch["imgs"].to(device)
            b, views = images.shape[:2]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                features = lseg.extract_features(images.flatten(0, 1))
                features = features.reshape(b, views, *features.shape[1:])
                output = model(features, lseg, sample=False)
            prediction = output["labels"]
            labels = F.interpolate(batch["labelmap"].flatten(0, 1)[:, None].float(),
                                   prediction.shape[-2:], mode="nearest")
            labels = labels[:, 0].long().reshape_as(prediction).to(device)
            mask = labels > 0
            confusion += torch.bincount(
                labels[mask] * 21 + prediction[mask], minlength=441).reshape(21, 21)
            predicted_rgb = output["semantic_rgb"]
            target_rgb = semantic_labels_to_rgb(labels)
            inputs = ((F.interpolate(images.flatten(0, 1), prediction.shape[-2:],
                                     mode="bilinear", align_corners=False) + 1)
                      * 127.5).clamp(0, 255).to(torch.uint8).reshape(
                          b, views, 3, *prediction.shape[-2:])
            for view in range(views):
                stem = f"sample-{batch_index:05d}-view-{view}"
                save_rgb(predicted_rgb[0, view],
                         os.path.join(output_dir, f"{stem}-semantic-rgb.png"))
                save_rgb(target_rgb[0, view],
                         os.path.join(output_dir, f"{stem}-target-rgb.png"))
                comparison = torch.cat((inputs[0, view], predicted_rgb[0, view],
                                        target_rgb[0, view]), dim=2)
                save_rgb(comparison, os.path.join(output_dir,
                                                  f"{stem}-comparison.png"))
                written += 1
                if written >= args.count:
                    break
            if written >= args.count:
                break
    intersection = confusion.diag()[1:]
    union = confusion[1:, :].sum(1) + confusion[:, 1:].sum(0) - intersection
    valid = union > 0
    result = {"checkpoint": os.path.realpath(args.checkpoint),
              "split": args.split, "images": written,
              "mIoU": float((intersection[valid] / union[valid]).mean()),
              "pixel_accuracy": float(intersection.sum() /
                                      confusion[1:, :].sum().clamp_min(1)),
              "output_dir": os.path.realpath(output_dir)}
    atomic_json(os.path.join(output_dir, "evaluation.json"), result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
