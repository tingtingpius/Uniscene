"""Compare the frozen geometry teacher with a Stage1G adapter on one split."""
import argparse
import json
import os
import sys

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.train_unified_scene import collate
from uni3r.asg_v2 import (ASGV2Config, GeometryAdapter,
                          Uni3RGeometryBackbone, geometry_token_loss)
from uni3r.datasets.scannet_sens import ScannetSens


def median_scale_align(prediction, target, valid):
    """Resolve monocular depth's unknown scale independently per view."""
    aligned = prediction.clone()
    for pred, truth, mask, out in zip(
            prediction.flatten(0, 1), target.flatten(0, 1),
            valid.flatten(0, 1), aligned.flatten(0, 1)):
        if mask.any():
            out.mul_(truth[mask].median() / pred[mask].median().clamp_min(1e-6))
    return aligned


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--split", default="val")
    args = parser.parse_args()
    device = torch.device("cuda")
    data = ScannetSens(
        "data/scannet/scans", "configs/scannet_full_split.json",
        split=args.split, cache_dir="cache/sens_index_full")
    data = Subset(data, range(min(args.samples, len(data))))
    loader = DataLoader(data, batch_size=1, collate_fn=collate)
    backbone = Uni3RGeometryBackbone(
        "checkpoints/pretrained_models/arbitrary_views.pth", device,
        torch.bfloat16)
    adapter = GeometryAdapter().to(device)
    saved = torch.load(args.checkpoint, map_location="cpu")
    adapter.load_state_dict(saved["geometry"])
    adapter.eval()
    totals = {name: torch.zeros(4, device=device, dtype=torch.float64)
              for name in ("teacher", "adapter")}
    with torch.no_grad():
        for batch in loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            tokens, start = backbone.encode_tokens(
                batch["imgs"].to(torch.bfloat16),
                batch["intrinsics"].to(torch.bfloat16))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                teacher = backbone.decode_heads(
                    tokens, batch["imgs"].to(torch.bfloat16), None, start)
                _, _, decoded, _ = adapter(tokens, start, sample=False)
                student = backbone.decode_heads(
                    decoded, batch["imgs"].to(torch.bfloat16), None, start)
            for name, output in (("teacher", teacher), ("adapter", student)):
                prediction = output["depth"].float()
                if prediction.shape[-1] == 1:
                    prediction = prediction[..., 0]
                target = F.interpolate(
                    batch["depth"].flatten(0, 1)[:, None],
                    prediction.shape[-2:], mode="nearest")[:, 0].reshape_as(
                        prediction)
                valid = F.interpolate(
                    batch["valid_mask"].flatten(0, 1)[:, None].float(),
                    prediction.shape[-2:], mode="nearest")[:, 0].bool().reshape_as(
                        prediction)
                valid &= target > 1e-4
                prediction = median_scale_align(prediction, target, valid)
                ratio = torch.maximum(
                    prediction.clamp_min(1e-4) / target.clamp_min(1e-4),
                    target.clamp_min(1e-4) / prediction.clamp_min(1e-4))
                totals[name][0] += ((prediction - target).abs()
                                    / target.clamp_min(1e-4))[valid].sum()
                totals[name][1] += (ratio[valid] < 1.25).sum()
                totals[name][2] += valid.sum()
            totals["adapter"][3] += geometry_token_loss(
                decoded, tokens, ASGV2Config()).double()
    result = {}
    for name, value in totals.items():
        result[name] = {"AbsRel": float(value[0] / value[2]),
                        "delta1": float(value[1] / value[2])}
    result["adapter"]["token_mse"] = float(
        totals["adapter"][3] / len(data))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
