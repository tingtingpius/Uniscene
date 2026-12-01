"""Trainable geometry readout for frozen VGGT features and camera-Z depth."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class VGGTGeometryReadout(nn.Module):
    """Predict a bounded log-depth residual while preserving VGGT at init.

    The caller resizes both inputs to the training resolution and detaches the
    frozen backbone outputs. Inputs and parameters are evaluated in FP32, even
    inside autocast. No target depth or target-derived scale enters this head.
    """

    def __init__(self, in_channels=32, hidden_channels=64, delta_bound=1.38629436112):
        super().__init__()
        if in_channels < 1 or hidden_channels < 1:
            raise ValueError("Channel counts must be positive.")
        if not math.isfinite(delta_bound) or delta_bound <= 0:
            raise ValueError("delta_bound must be finite and positive.")
        self.decoder_config = {
            "in_channels": in_channels,
            "hidden_channels": hidden_channels,
            "delta_bound": delta_bound,
        }
        self.in_channels = in_channels
        self.delta_bound = delta_bound
        groups = next(g for g in (8, 4, 2, 1) if hidden_channels % g == 0)
        self.adapter = nn.Sequential(
            nn.Conv2d(in_channels + 1, hidden_channels, 1),
            nn.GroupNorm(groups, hidden_channels),
            nn.GELU(),
        )
        self.refine = nn.Sequential(
            nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1),
            nn.GroupNorm(groups, hidden_channels),
            nn.GELU(),
        )
        self.log_depth_delta = nn.Conv2d(hidden_channels, 1, 1)
        nn.init.zeros_(self.log_depth_delta.weight)
        nn.init.zeros_(self.log_depth_delta.bias)
        self.float()

    def forward(self, features, native_depth):
        if features.ndim != 4 or features.shape[1] != self.in_channels:
            raise ValueError("features must have shape [N, in_channels, H, W].")
        expected = (features.shape[0], features.shape[2], features.shape[3])
        if native_depth.shape != expected:
            raise ValueError("native_depth must have shape [N, H, W] matching features.")
        if features.device != native_depth.device:
            raise ValueError("features and native_depth must be on the same device.")
        if not torch.isfinite(features).all():
            raise ValueError("features contain nonfinite values.")
        with torch.autocast(device_type=features.device.type, enabled=False):
            features = features.float()
            native_depth = native_depth.float()
            if not torch.isfinite(features).all():
                raise ValueError("features overflowed when converted to FP32.")
            native_valid = torch.isfinite(native_depth) & (native_depth > 0)
            base = torch.where(native_valid, native_depth, torch.zeros_like(native_depth))
            log_base = torch.where(
                native_valid, base.clamp_min(torch.finfo(base.dtype).tiny).log(), 0.0
            )
            inputs = torch.cat((F.normalize(features, dim=1), log_base[:, None]), dim=1)
            hidden = self.adapter(inputs)
            hidden = hidden + self.refine(hidden)
            delta = self.delta_bound * self.log_depth_delta(hidden)[:, 0].tanh()
            return torch.where(native_valid, base * delta.exp(), torch.zeros_like(base))


def geometry_readout_loss(pred, gt, valid):
    """AbsRel + 0.1 log-gradient error after one shared scale per trio.

    Both observed views are pooled for the detached ratio of medians. Only
    positive finite predictions can fit scale; every valid-GT pixel still
    contributes to the loss, including pixels with invalid predictions.
    All-void batches return a differentiable zero; callers skip their update.
    The two *_term entries retain gradients for accumulation weighted by
    valid_pixels and adjacent_pairs; other detail entries are detached.
    """
    if pred.ndim != 4 or pred.shape[1] != 2:
        raise ValueError("pred must have shape [B, 2, H, W].")
    if pred.shape != gt.shape or pred.shape != valid.shape:
        raise ValueError("pred, gt and valid must have identical shapes.")
    if pred.device != gt.device or pred.device != valid.device:
        raise ValueError("pred, gt and valid must be on the same device.")

    with torch.autocast(device_type=pred.device.type, enabled=False):
        pred = pred.float()
        gt = gt.detach().float()
        gt_valid = valid.bool() & torch.isfinite(gt) & (gt > 0)
        pred_valid = torch.isfinite(pred) & (pred > 0)
        fit_mask = gt_valid & pred_valid
        safe_pred = torch.where(pred_valid, pred, torch.zeros_like(pred))
        safe_gt = torch.where(gt_valid, gt, torch.ones_like(gt))
        scales = torch.ones(pred.shape[0], dtype=pred.dtype, device=pred.device)
        for sample in range(pred.shape[0]):
            mask = fit_mask[sample]
            if mask.any():
                scales[sample] = (
                    gt[sample][mask].median()
                    / pred[sample][mask].median().clamp_min(torch.finfo(pred.dtype).tiny)
                ).detach()

        # Multiplying before summing keeps this zero finite for invalid inputs.
        zero = safe_pred.mul(0).sum()
        valid_pixels = gt_valid.sum()
        valid_samples = gt_valid.flatten(1).any(dim=1).sum()
        valid_x = gt_valid[..., 1:] & gt_valid[..., :-1]
        valid_y = gt_valid[..., 1:, :] & gt_valid[..., :-1, :]
        adjacent_pairs = valid_x.sum() + valid_y.sum()
        if valid_pixels == 0:
            abs_rel = log_gradient = zero
        else:
            scaled_pred = torch.nan_to_num(
                safe_pred * scales[:, None, None, None],
                nan=0.0, posinf=torch.finfo(pred.dtype).max, neginf=0.0,
            )
            abs_rel = ((scaled_pred - safe_gt).abs() / safe_gt)[gt_valid].mean()
            log_error = scaled_pred.clamp_min(1e-6).log() - safe_gt.clamp_min(1e-6).log()
            error_x = (log_error[..., 1:] - log_error[..., :-1]).abs()
            error_y = (log_error[..., 1:, :] - log_error[..., :-1, :]).abs()
            log_gradient = (
                (error_x[valid_x].sum() + error_y[valid_y].sum())
                / adjacent_pairs.clamp_min(1)
            )
        loss = abs_rel + 0.1 * log_gradient
        details = {
            "abs_rel": abs_rel.detach(),
            "log_gradient": log_gradient.detach(),
            "abs_rel_term": abs_rel,
            "log_gradient_term": log_gradient,
            "valid_pixels": valid_pixels.detach(),
            "valid_samples": valid_samples.detach(),
            "adjacent_pairs": adjacent_pairs.detach(),
            "fit_pixels": fit_mask.sum().detach(),
            "invalid_pred_pixels": (gt_valid & ~pred_valid).sum().detach(),
            "scale": scales.detach(),
        }
        return loss, details
