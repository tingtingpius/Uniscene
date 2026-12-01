"""Point cloud quality metrics from generated depth and camera poses.

Back-project generated depth (with camera intrinsics/extrinsics) into a point
cloud and compare against the GT point cloud:
  - Chamfer Distance (symmetric nearest-neighbour mean distance).
  - F-score at a distance threshold tau.
  - Accuracy: mean distance from generated points to GT.
  - Completeness: mean distance from GT points to generated points.
"""

import torch
import torch.nn.functional as F


def depth_to_points(depth, K, pose, max_points=20000, stride=1):
    """Back-project a depth map into world-frame points (N,3).

    Args:
        depth: (H,W) metric depth.
        K: (3,3) intrinsics.
        pose: (4,4) camera-to-world.
    """
    H, W = depth.shape
    ys = torch.arange(0, H, stride, device=depth.device)
    xs = torch.arange(0, W, stride, device=depth.device)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    valid = depth[gy, gx] > 0
    gx, gy = gx[valid], gy[valid]
    z = depth[gy, gx]
    pix = torch.stack([gx, gy, torch.ones_like(gx)], 0).float()
    cam = torch.linalg.inv(K.float()) @ pix
    cam = cam * z[None]
    pts = cam.reshape(3, -1)
    pts4 = torch.cat([pts, torch.ones(1, pts.shape[1], device=pts.device)])
    world = pose.float() @ pts4
    return world[:3].t()


def _subsample(points, n):
    if points.shape[0] <= n:
        return points
    idx = torch.randperm(points.shape[0], device=points.device)[:n]
    return points[idx]


def nearest_neighbour_distance(a, b, chunk=512):
    """Mean squared nearest-neighbour distance from each a point to b."""
    mins = []
    for i in range(0, a.shape[0], chunk):
        ai = a[i:i + chunk]
        d2 = torch.cdist(ai.float()[None], b.float()[None]).squeeze(0).square()
        mins.append(d2.min(-1)[0])
    return torch.cat(mins)


def chamfer_and_fscore(pred_pts, gt_pts, tau=0.05, max_points=20000):
    """Return Chamfer distance, F-score, accuracy, completeness.

    Args:
        pred_pts, gt_pts: (N,3) world-frame points.
        tau: F-score distance threshold (metres).
    """
    pred_pts = _subsample(pred_pts, max_points)
    gt_pts = _subsample(gt_pts, max_points)
    d_pred = nearest_neighbour_distance(pred_pts, gt_pts).sqrt()
    d_gt = nearest_neighbour_distance(gt_pts, pred_pts).sqrt()
    accuracy = d_pred.mean()
    completeness = d_gt.mean()
    chamfer = 0.5 * (accuracy + completeness)
    p = (d_pred < tau).float().mean()
    r = (d_gt < tau).float().mean()
    fscore = 2 * p * r / (p + r).clamp_min(1e-9)
    return {
        "chamfer": float(chamfer),
        "fscore": float(fscore),
        "accuracy": float(accuracy),
        "completeness": float(completeness),
    }
