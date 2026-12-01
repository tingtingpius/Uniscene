"""Phase-1 unified scene bottleneck and Gaussian decoder.

The only encoder input is Uni3R's shared scene feature. Geometry, appearance,
semantics, and cameras are decoded from one latent; no LSeg or split latent is
part of the inference path.
"""

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class UnifiedSceneConfig:
    scene_channels: int = 256
    latent_channels: int = 64
    latent_grid: int = 16
    semantic_channels: int = 64
    num_classes: int = 21


class UnifiedSceneAutoencoder(nn.Module):
    """``F_scene -> Z_GS ->`` one set of semantic 3D Gaussians."""

    def __init__(self, cfg=None):
        super().__init__()
        cfg = cfg or UnifiedSceneConfig()
        self.cfg = cfg
        self.encoder = nn.Sequential(
            nn.Conv2d(cfg.scene_channels, 128, 3, padding=1), nn.GELU(),
            nn.Conv2d(128, cfg.latent_channels, 1),
        )
        self.feature_decoder = nn.Sequential(
            nn.Conv2d(cfg.latent_channels, 128, 3, padding=1), nn.GELU(),
            nn.Conv2d(128, cfg.scene_channels, 1),
        )
        # xyz, scale, rotation, opacity, rgb, semantic feature
        self.gaussian_head = nn.Conv2d(
            cfg.latent_channels, 3 + 3 + 4 + 1 + 3 + cfg.semantic_channels, 1)
        self.camera_head = nn.Sequential(
            nn.Linear(cfg.latent_channels, 64), nn.GELU(), nn.Linear(64, 9))
        self.semantic_classifier = nn.Conv2d(
            cfg.semantic_channels, cfg.num_classes, 1)

    def encode(self, scene_features):
        """Encode ``[B,S,C,H,W]`` to channel-last ``[B,S,16,16,Cz]``."""
        if scene_features.ndim != 5:
            raise ValueError(f'expected [B,S,C,H,W], got {scene_features.shape}')
        b, s, c, h, w = scene_features.shape
        if c != self.cfg.scene_channels:
            raise ValueError(f'expected {self.cfg.scene_channels} channels, got {c}')
        x = F.adaptive_avg_pool2d(
            scene_features.reshape(b * s, c, h, w), self.cfg.latent_grid)
        z = self.encoder(x).view(b, s, self.cfg.latent_channels,
                                self.cfg.latent_grid, self.cfg.latent_grid)
        return z.permute(0, 1, 3, 4, 2).contiguous()

    def decode(self, latent, feature_size=None):
        """Decode a single latent into shared Gaussian attributes and cameras."""
        b, s, h, w, c = latent.shape
        if (h, w, c) != (self.cfg.latent_grid, self.cfg.latent_grid,
                         self.cfg.latent_channels):
            raise ValueError(f'invalid latent shape {latent.shape}')
        x = latent.permute(0, 1, 4, 2, 3).reshape(b * s, c, h, w)
        raw = self.gaussian_head(x).view(b, s, -1, h, w)
        i = 0
        xyz = raw[:, :, i:i + 3]; i += 3
        scale = F.softplus(raw[:, :, i:i + 3]); i += 3
        rotation = F.normalize(raw[:, :, i:i + 4], dim=2); i += 4
        opacity_logits = raw[:, :, i:i + 1]; i += 1
        opacity = opacity_logits.sigmoid()
        color = raw[:, :, i:i + 3].sigmoid(); i += 3
        semantic = F.normalize(raw[:, :, i:], dim=2)
        semantic_logits = self.semantic_classifier(
            semantic.reshape(b * s, self.cfg.semantic_channels, h, w)
        ).view(b, s, self.cfg.num_classes, h, w)
        camera = self.camera_head(latent.mean(dim=(2, 3)))
        out = dict(xyz=xyz, scale=scale, rotation=rotation,
                   opacity_logits=opacity_logits, opacity=opacity,
                   color=color, semantic=semantic,
                   semantic_logits=semantic_logits, camera=camera)
        if feature_size is not None:
            recon = self.feature_decoder(x)
            recon = F.interpolate(recon, feature_size, mode='bilinear',
                                  align_corners=False)
            out['scene_features'] = recon.view(b, s, self.cfg.scene_channels,
                                                *feature_size)
        return out

    def forward(self, scene_features, reconstruction_size=None):
        z = self.encode(scene_features)
        out = self.decode(z, reconstruction_size or scene_features.shape[-2:])
        out['latent'] = z
        return out
