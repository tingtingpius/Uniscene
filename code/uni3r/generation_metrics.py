"""Metrics for unconditional generated A/G/S views."""

import numpy as np
import torch
import torch.nn.functional as F
from scipy.linalg import sqrtm


def frechet_distance(real, fake):
    """Frechet distance between two feature matrices ``[N,D]``."""
    real, fake = np.asarray(real, np.float64), np.asarray(fake, np.float64)
    mr, mf = real.mean(0), fake.mean(0)
    cr, cf = np.cov(real, rowvar=False), np.cov(fake, rowvar=False)
    middle = sqrtm(cr @ cf)
    if np.iscomplexobj(middle):
        middle = middle.real
    return float((mr - mf) @ (mr - mf) + np.trace(cr + cf - 2 * middle))


def polynomial_kid(real, fake):
    """Unbiased degree-3 polynomial MMD in an existing semantic feature space."""
    x = torch.as_tensor(real, dtype=torch.float64)
    y = torch.as_tensor(fake, dtype=torch.float64)
    d = x.shape[1]
    kxx = (x @ x.T / d + 1).pow(3)
    kyy = (y @ y.T / d + 1).pow(3)
    kxy = (x @ y.T / d + 1).pow(3)
    nx, ny = len(x), len(y)
    if nx < 2 or ny < 2:
        return float('nan')
    return float((kxx.sum() - kxx.diag().sum()) / (nx * (nx - 1))
                 + (kyy.sum() - kyy.diag().sum()) / (ny * (ny - 1))
                 - 2 * kxy.mean())


def cosine_diversity(features):
    x = F.normalize(torch.as_tensor(features, dtype=torch.float64), dim=1)
    if len(x) < 2:
        return 0.
    similarity = x @ x.T
    return float(1 - (similarity.sum() - similarity.diag().sum())
                 / (len(x) * (len(x) - 1)))


def gradient_magnitude(image):
    """Channel-averaged spatial gradient for ``[...,C,H,W]``."""
    x = image.float().mean(dim=-3)
    dx = F.pad((x[..., 1:] - x[..., :-1]).abs(), (0, 1))
    dy = F.pad((x[..., 1:, :] - x[..., :-1, :]).abs(), (0, 0, 0, 1))
    return dx + dy


def edge_consistency(left, right):
    a = gradient_magnitude(left).flatten(1)
    b = gradient_magnitude(right).flatten(1)
    return float(F.cosine_similarity(a, b, dim=1, eps=1e-8).mean())


def generated_geometry_stats(output, depth):
    xyz, scale, opacity = output['xyz'], output['scale'], output['opacity']
    return dict(
        finite_xyz_fraction=float(torch.isfinite(xyz).float().mean()),
        valid_depth_fraction=float((torch.isfinite(depth) & (depth > 0)).float().mean()),
        positive_scale_fraction=float((torch.isfinite(scale) & (scale > 0)).float().mean()),
        mean_opacity=float(opacity.nan_to_num().mean()))
