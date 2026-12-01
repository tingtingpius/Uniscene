"""Compare clean LSeg predictions with a Stage1S adapter."""
import argparse
import json
import os
import sys

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.train_asg_v2 import resize_labels
from scripts.train_unified_scene import collate
from uni3r.asg_v2 import ASGV2Config, SemanticAdapter
from uni3r.datasets.scannet_sens import ScannetSens
from uni3r.datasets.semantic_prompt import SCANNET20_NAMES
from uni3r.lseg import LSegFeatureExtractor


def metrics(confusion):
    intersection = confusion.diag()[1:]
    union = confusion[1:, :].sum(1) + confusion[:, 1:].sum(0) - intersection
    valid = union > 0
    return {"mIoU": float((intersection[valid] / union[valid]).mean()),
            "pixel_accuracy": float(intersection.sum()
                                    / confusion[1:, :].sum().clamp_min(1))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--samples", type=int, default=16)
    args = parser.parse_args()
    device = torch.device("cuda")
    data = ScannetSens(
        "data/scannet/scans", "configs/scannet_full_split.json",
        split="val", cache_dir="cache/sens_index_full")
    data = Subset(data, range(min(args.samples, len(data))))
    loader = DataLoader(data, batch_size=1, collate_fn=collate)
    lseg = LSegFeatureExtractor.from_pretrained(
        "checkpoints/pretrained_models/demo_e200.ckpt", half_res=True)
    lseg.requires_grad_(False).eval().to(device=device, dtype=torch.bfloat16)
    adapter = SemanticAdapter().to(device)
    adapter.load_state_dict(torch.load(args.checkpoint, map_location="cpu")[
        "semantics"])
    adapter.eval()
    confusions = {name: torch.zeros(21, 21, device=device, dtype=torch.float64)
                  for name in ("teacher", "adapter")}
    cosine_sum = cosine_count = 0
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for batch in loader:
            images = batch["imgs"].to(device)
            b, views = images.shape[:2]
            source = lseg.extract_features(images.flatten(0, 1))
            source = source.reshape(b, views, *source.shape[1:])
            output = adapter(source, lseg, sample=False)
            teacher_logits = lseg.decode_feature(
                source.flatten(0, 1), labelset=SCANNET20_NAMES)
            teacher_logits = torch.cat(
                (torch.zeros_like(teacher_logits[:, :1]), teacher_logits), 1)
            labels, _ = resize_labels(batch, teacher_logits.shape[-2:])
            labels = labels.to(device)
            predictions = {
                "teacher": teacher_logits.argmax(1),
                "adapter": output["labels"].flatten(0, 1)}
            mask = labels > 0
            for name, prediction in predictions.items():
                confusions[name] += torch.bincount(
                    labels[mask] * 21 + prediction[mask],
                    minlength=21 * 21).reshape(21, 21)
            cosine = F.cosine_similarity(
                output["features"].float(), source.float(), dim=2)
            cosine_sum += cosine.sum().item()
            cosine_count += cosine.numel()
    result = {name: metrics(value) for name, value in confusions.items()}
    result["adapter"]["feature_cosine"] = cosine_sum / cosine_count
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
