"""GenCeption log-relative depth, c=0.4, with continuous Banana RGB coding."""
import math
import torch

DEPTH_CODEC = "genception_banana_log_relative_c04_v1"
DEPTH_SCALE_FACTOR = 0.4
RELATIVE_DEPTH_MAX = math.expm1(1.0 / DEPTH_SCALE_FACTOR)
_VERTICES = ((0,0,0),(1,0,0),(1,1,0),(0,1,0),
             (0,1,1),(0,0,1),(1,0,1),(1,1,1))


def normalize_depth(depth, valid=None):
    """One GT median per example, shared across views; supervision only."""
    if depth.ndim != 4:
        raise ValueError("Expected depth [B,V,H,W]")
    good = torch.isfinite(depth) & (depth > 0)
    if valid is not None:
        good &= valid.bool()
    medians = []
    for d, m in zip(depth, good):
        if not m.any():
            raise ValueError("A training example has no valid depth")
        medians.append(d[m].float().median())
    median = torch.stack(medians)
    relative = torch.where(good, depth.float() / median[:,None,None,None], 0.)
    return relative, median


def relative_depth_to_rgb(depth):
    good = torch.isfinite(depth) & (depth > 0)
    q = (DEPTH_SCALE_FACTOR * torch.log1p(depth.float().clamp_min(0))).clamp(0,1)
    vertices = q.new_tensor(_VERTICES)
    position = q * 7
    segment = position.floor().long().clamp(0,6)
    fraction = (position - segment).unsqueeze(-1)
    rgb = vertices[segment] + fraction * (vertices[segment+1] - vertices[segment])
    return torch.where(good.unsqueeze(-1), rgb, torch.zeros_like(rgb))


def rgb_to_relative_depth(rgb):
    """Nearest continuous segment, with gradients to its projection coordinate."""
    if rgb.shape[-1] != 3:
        raise ValueError("Expected RGB channels last, in [0,1]")
    color = rgb.float()
    vertices = color.new_tensor(_VERTICES)
    start, direction = vertices[:-1], vertices[1:] - vertices[:-1]
    fraction = ((color.unsqueeze(-2) - start) * direction).sum(-1).clamp(0,1)
    closest = start + fraction.unsqueeze(-1) * direction
    segment = (color.unsqueeze(-2) - closest).square().sum(-1).argmin(-1)
    selected = fraction.gather(-1, segment.unsqueeze(-1)).squeeze(-1)
    return torch.expm1((segment.float() + selected) / (7 * DEPTH_SCALE_FACTOR))
