"""A randomly initialized semantic head for frozen observed-image LSeg features.

This head needs convergence training. LSeg and the Wan generator are frozen by
the caller; no text-prototype or LSeg-internal API is used here.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class LSegSemanticDecoder(nn.Module):
    def __init__(
        self,
        in_channels: int = 512,
        hidden_channels: int = 128,
        num_classes: int = 20,
    ) -> None:
        super().__init__()
        if min(in_channels, hidden_channels, num_classes) < 1:
            raise ValueError("Decoder channel and class counts must be positive.")
        self.in_channels = in_channels
        self.decoder_config = {
            "in_channels": in_channels,
            "hidden_channels": hidden_channels,
            "num_classes": num_classes,
        }
        self.projection = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=1, bias=False),
            nn.GroupNorm(1, hidden_channels),
            nn.GELU(),
        )
        self.refinement = nn.Sequential(
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(1, hidden_channels),
            nn.GELU(),
        )
        self.classifier = nn.Conv2d(hidden_channels, num_classes, kernel_size=1)

    def forward(
        self,
        features: torch.Tensor,
        output_size: tuple[int, int] = (256, 256),
    ) -> torch.Tensor:
        """Return raw class logits from features shaped [N, C, Hf, Wf]."""
        if features.ndim != 4 or features.shape[1] != self.in_channels:
            raise ValueError(f"Expected [N, {self.in_channels}, Hf, Wf] LSeg features.")
        if not features.is_floating_point():
            raise TypeError("LSeg features must be floating point.")
        # Normalize in fp32 so zero vectors and reduced-precision caches stay stable.
        features = F.normalize(features.float(), p=2, dim=1, eps=1e-6)
        hidden = self.projection(features)
        hidden = hidden + self.refinement(hidden)
        logits = self.classifier(hidden)
        return F.interpolate(logits, size=output_size, mode="bilinear", align_corners=False)


def semantic_ce_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Mean CE over GT classes 1..C; GT 0 is void and contributes no gradient.

    An all-void batch returns a differentiable zero. The caller should skip its
    optimizer step to avoid updates from weight decay or optimizer momentum.
    """
    if logits.ndim != 4 or labels.ndim != 3:
        raise ValueError("Expected logits [N, C, H, W] and labels [N, H, W].")
    if labels.shape != (logits.shape[0], logits.shape[2], logits.shape[3]):
        raise ValueError("Logit and label batch/spatial shapes must match.")
    if labels.is_floating_point() or labels.is_complex() or labels.dtype == torch.bool:
        raise TypeError("Semantic labels must use an integer dtype.")
    if torch.any((labels < 0) | (labels > logits.shape[1])):
        raise ValueError(f"Semantic labels must be in [0, {logits.shape[1]}].")
    if not torch.any(labels != 0):
        return logits.float().sum() * 0.0
    return F.cross_entropy(logits.float(), labels.long() - 1, ignore_index=-1)
