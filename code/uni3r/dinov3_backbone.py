"""Frozen DINOv3 ViT-L/16 visual backbone.

Extracts patch-level features from observed RGB frames.  The patch grid is
bicubic-interpolated to the Wan latent resolution (32x32 for 256x256 input).
A learned 2D positional embedding is added so the condition tokens carry
spatial layout through the cross-attention.
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F


DINO_MODEL_NAME = "vit_large_patch16_dinov3.lvd1689m"
DINO_EMBED_DIM = 1024
DINO_PATCH = 16
LATENT_GRID = 32


def load_dinov3(device="cpu"):
    """Load a frozen DINOv3 ViT-L/16 encoder with timm."""
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    import timm
    model = timm.create_model(DINO_MODEL_NAME, pretrained=True,
                               num_classes=0, dynamic_img_size=True)
    model = model.to(device).eval().requires_grad_(False)
    return model


class DINOv3Backbone(nn.Module):
    """Wraps the frozen DINOv3 encoder; no trainable parameters here."""

    def __init__(self, device="cpu", img_size=256):
        super().__init__()
        self.img_size = img_size
        self.patch = DINO_PATCH
        self.embed_dim = DINO_EMBED_DIM
        self.encoder = load_dinov3(device)

    @torch.no_grad()
    def forward(self, images):
        """Extract patch features.

        Args:
            images: (B, 3, H, W) in [-1,1].
        Returns:
            (B, LATENT_GRID, LATENT_GRID, 1024) patch features on the Wan grid.
        """
        device = images.device
        x = (images + 1) * 0.5  # to [0,1]
        h, w = x.shape[-2:]
        # DINOv3 normalisation (ImageNet stats).
        mean = x.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = x.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        x = (x - mean) / std

        # Forward to get patch tokens; drop CLS + register prefix tokens.
        tokens = self.encoder.forward_features(x)
        # timm returns (B, n_prefix + npatch, C), where n_prefix = CLS (0/1)
        # plus register tokens. DINOv3 uses 4 register tokens, no separate CLS.
        if tokens.ndim == 3:
            n_prefix = getattr(self.encoder, "num_prefix_tokens", 1)
            tokens = tokens[:, n_prefix:]
        gh, gw = h // self.patch, w // self.patch
        tokens = tokens.reshape(x.shape[0], gh, gw, self.embed_dim)
        # Bicubic up to the Wan latent grid (16x16 -> 32x32).
        tokens = tokens.permute(0, 3, 1, 2)
        tokens = F.interpolate(tokens, size=(LATENT_GRID, LATENT_GRID),
                                mode="bicubic", align_corners=False)
        return tokens.permute(0, 2, 3, 1).contiguous()
