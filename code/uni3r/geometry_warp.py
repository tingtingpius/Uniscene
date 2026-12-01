# -*- coding: utf-8 -*-
"""Geometry-guided forward warping (proven correct in earlier warp checks).

Maps an observed view's latent/image into each target view using the observed
depth and camera poses. This is the pixel-aligned camera condition: the warp is
a deterministic function of the target pose, so different poses necessarily
produce different warps (unlike a soft additive bias, whose pose-dependent part
collapsed to ~3%).
"""
import torch
import torch.nn.functional as F


def forward_warp(source, depth, k_source, c2w_source, k_target, c2w_target):
    """Forward-splat ``source`` from one view to another with a z-buffer.

    Args:
        source: [b, c, h, w].
        depth:  [b, 1, h, w] metric depth in the SAME units as poses.
        k_source / k_target: [b, 3, 3].
        c2w_source / c2w_target: [b, 4, 4].
    Returns:
        out [b, c, h, w], hit [b, 1, h, w] bool.
    """
    b, c, h, w = source.shape
    dev = source.device
    yy, xx = torch.meshgrid(torch.arange(h, device=dev),
                            torch.arange(w, device=dev), indexing='ij')
    pix = torch.stack([xx, yy, torch.ones_like(xx)], 0).float()
    pix = pix.reshape(1, 3, -1).expand(b, 3, -1)              # [b,3,h*w]

    kinv = torch.linalg.inv(k_source.float())
    xyz_s = torch.bmm(kinv, pix) * depth.reshape(b, 1, -1)   # [b,3,h*w]
    ones = torch.ones(b, 1, h * w, device=dev)
    world = torch.bmm(c2w_source.float(), torch.cat([xyz_s, ones], 1))
    xyz_t = torch.bmm(torch.linalg.inv(c2w_target.float()), world)[:, :3]
    proj = torch.bmm(k_target.float(), xyz_t)
    z = xyz_t[:, 2]
    u = torch.round(proj[:, 0] / z.clamp_min(1e-6)).long()
    v = torch.round(proj[:, 1] / z.clamp_min(1e-6)).long()

    valid = ((depth.reshape(b, -1) > 0) & (z > 1e-4)
             & (u >= 0) & (u < w) & (v >= 0) & (v < h))

    out = source.new_zeros(b, c, h * w)
    mask = source.new_zeros(b, 1, h * w)
    for i in range(b):
        idx = (v[i] * w + u[i]).clamp(0, h * w - 1)
        zbuf = z[i].new_full((h * w,), float('inf'))
        zbuf.scatter_reduce_(0, idx[valid[i]], z[i][valid[i]], reduce='amin',
                             include_self=True)
        front = valid[i] & (z[i] <= zbuf[idx] + 1e-4)
        ids = idx[front]
        out[i].scatter_add_(1, ids[None].expand(c, -1),
                            source[i].reshape(c, -1)[:, front])
        mask[i].scatter_add_(1, ids[None],
                             torch.ones(1, ids.numel(), device=dev))
    out = out / mask.clamp_min(1)
    return out.reshape(b, c, h, w), (mask.reshape(b, 1, h, w) > 0)


def warp_latent_views(a, depth, intr, extr):
    """Warp observed view0 latent ``a`` to every view.

    Args:
        a: [b, c, V, h, w] latents (only view0 is used as source).
        depth: [b, 1, V, H, W] metric depth at IMAGE resolution.
        intr: [b, V, 3, 3] image-resolution intrinsics.
        extr: [b, V, 4, 4] c2w.
    Returns:
        canvas [b, c, V, h, w] (view0 unchanged; targets warped),
        valid  [b, 1, V, h, w] bool per-pixel coverage.
    """
    b, c, V, h, w = a.shape
    scale = depth.shape[-1] / w                              # image->latent scale
    d0 = F.interpolate(depth[:, 0], size=(h, w), mode='nearest')
    k = intr.clone()
    k[..., 0, 0] /= scale
    k[..., 1, 1] /= scale
    k[..., 0, 2] /= scale
    k[..., 1, 2] /= scale

    canvas = torch.zeros_like(a)
    valid = torch.zeros(b, 1, V, h, w, dtype=torch.bool, device=a.device)
    canvas[:, :, 0] = a[:, :, 0]
    valid[:, :, 0] = True
    for j in range(1, V):
        wj, mj = forward_warp(a[:, :, 0], d0[:, 0],
                              k[:, 0], extr[:, 0],
                              k[:, j], extr[:, j])
        canvas[:, :, j] = wj
        valid[:, :, j] = mj
    return canvas, valid


def warp_observed(a, depth, intr, poses, nobs=2):
    """Reuse native splatting; nearest target-camera z wins across sources."""
    from uni3r.geometry_warp import forward_warp
    b, channels, views, h, w = a.shape
    H, W = depth.shape[-2:]
    small = F.interpolate(depth[:, :nobs].reshape(b * nobs, 1, H, W),
                          (h, w), mode='nearest').reshape(b, nobs, 1, h, w)
    k = intr.float().clone()
    k[..., 0, :] *= w / W
    k[..., 1, :] *= h / H
    yy, xx = torch.meshgrid(torch.arange(h, device=a.device),
                            torch.arange(w, device=a.device), indexing='ij')
    pixels = torch.stack([xx, yy, torch.ones_like(xx)]).float().reshape(1, 3, -1)
    canvas, visibility = torch.zeros_like(a), torch.zeros(
        b, 1, views, h, w, device=a.device, dtype=torch.bool)
    canvas[:, :, :nobs] = a[:, :, :nobs]
    visibility[:, :, :nobs] = True
    for target in range(nobs, views):
        zbest = torch.full((b, 1, h, w), float('inf'), device=a.device)
        for source in range(nobs):
            xyz = torch.linalg.inv(k[:, source]) @ pixels.expand(b, -1, -1)
            xyz = xyz * small[:, source].reshape(b, 1, -1)
            homogeneous = torch.cat([xyz, torch.ones(b, 1, h * w, device=a.device)], 1)
            target_xyz = torch.linalg.inv(poses[:, target].float()) @ poses[:, source].float() @ homogeneous
            target_z = target_xyz[:, 2:3].reshape(b, 1, h, w)
            features = torch.cat([a[:, :, source].float(), target_z], 1)
            projected, hit = forward_warp(features, small[:, source],
                                         k[:, source], poses[:, source],
                                         k[:, target], poses[:, target])
            z = projected[:, -1:]
            take = hit & torch.isfinite(z) & (z > 0) & (z < zbest)
            canvas[:, :, target] = torch.where(take, projected[:, :channels], canvas[:, :, target])
            zbest = torch.where(take, z, zbest)
            visibility[:, :, target] |= take
    return canvas, visibility
