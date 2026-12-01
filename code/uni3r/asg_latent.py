"""Appearance/geometry/semantics latents for the Gen3R joint canvas."""

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ASGConfig:
    scene_channels: int = 256
    latent_channels: int = 16
    latent_grid: int = 32
    semantic_channels: int = 64
    num_classes: int = 21


def pack_asg(a, g, s):
    """Pack equal ``[B,C,V,H,W]`` latents as ``A|G|S`` along width."""
    if a.shape != g.shape or a.shape != s.shape:
        raise ValueError(f'A/G/S shapes differ: {a.shape}, {g.shape}, {s.shape}')
    return torch.cat((a, g, s), dim=-1)


def unpack_asg(z):
    """Undo :func:`pack_asg`; the canvas width must have three equal parts."""
    if z.ndim != 5 or z.shape[-1] % 3:
        raise ValueError(f'expected [B,C,V,H,3W], got {z.shape}')
    return z.chunk(3, dim=-1)


def latent_alignment_loss(reference, adapted):
    """Match adapter output statistics to frozen A without copying A content."""
    dims = (0, 2, 3, 4)
    ref_mean = reference.detach().mean(dims)
    ref_std = reference.detach().float().std(dims).to(reference.dtype)
    mean = adapted.mean(dims)
    std = adapted.float().std(dims).to(adapted.dtype)
    return F.mse_loss(mean, ref_mean) + F.mse_loss(std, ref_std)


def instance_ids_to_rgb(instance_ids):
    """Deterministic RGB visualization target for ScanNet instance ids."""
    ids = instance_ids.long()
    rgb = torch.stack(((ids * 37) % 255, (ids * 67) % 255,
                       (ids * 97) % 255), dim=-1).float() / 127.5 - 1
    return torch.where((ids > 0)[..., None], rgb, torch.full_like(rgb, -1))


@torch.no_grad()
def vae_encode_views(vae, images):
    """Encode each view independently, preserving the view axis."""
    b, v = images.shape[:2]
    videos = [frame[:, None] for frame in images.reshape(b * v, *images.shape[2:])]
    latent = torch.stack(vae.encode(videos))
    if latent.shape[2] != 1:
        raise RuntimeError(f'one-frame VAE returned temporal size {latent.shape[2]}')
    return latent[:, :, 0].reshape(b, v, latent.shape[1], *latent.shape[-2:]).permute(0, 2, 1, 3, 4)


@torch.no_grad()
def vae_decode_views(vae, latent):
    """Decode ``[B,16,V,H,W]`` to ``[B,V,3,H*8,W*8]``."""
    b, c, v, h, w = latent.shape
    videos = [x[:, None] for x in latent.permute(0, 2, 1, 3, 4).reshape(b * v, c, h, w)]
    frames = torch.stack(vae.decode(videos))[:, :, 0]
    return frames.reshape(b, v, *frames.shape[1:])


class GeometryAdapter(nn.Module):
    """Map frozen VGGT features to an A-aligned G latent."""

    def __init__(self, cfg=None):
        super().__init__()
        self.cfg = cfg or ASGConfig()
        c = self.cfg
        self.encoder = nn.Sequential(
            nn.Conv2d(c.scene_channels, 128, 3, padding=1), nn.GELU(),
            nn.Conv2d(128, c.latent_channels, 1))
    def forward(self, scene_features):
        b, v, c, h, w = scene_features.shape
        x = F.adaptive_avg_pool2d(scene_features.reshape(b * v, c, h, w),
                                  self.cfg.latent_grid)
        g = self.encoder(x).reshape(b, v, self.cfg.latent_channels,
                                    self.cfg.latent_grid, self.cfg.latent_grid)
        return g.permute(0, 2, 1, 3, 4).contiguous()


class SemanticAdapter(nn.Module):
    """Map frozen LSeg/CLIP features to an A-aligned S latent."""

    def __init__(self, cfg=None, clip_channels=512):
        super().__init__()
        self.cfg = cfg or ASGConfig()
        self.encoder = nn.Sequential(
            nn.Conv2d(clip_channels, 64, 3, padding=1), nn.GELU(),
            nn.Conv2d(64, self.cfg.latent_channels, 1))
    def forward(self, clip_features):
        b, v, c, h, w = clip_features.shape
        x = F.adaptive_avg_pool2d(clip_features.reshape(b * v, c, h, w),
                                  self.cfg.latent_grid)
        s = self.encoder(x).reshape(b, v, self.cfg.latent_channels,
                                    self.cfg.latent_grid, self.cfg.latent_grid)
        return s.permute(0, 2, 1, 3, 4).contiguous()


class JointASGDecoder(nn.Module):
    """Decode every output from the complete concatenated A|G|S latent."""

    def __init__(self, cfg=None, clip_channels=512):
        super().__init__()
        self.cfg = cfg or ASGConfig()
        c = self.cfg
        fused_channels = c.latent_channels * 3
        self.trunk = nn.Sequential(
            nn.Conv2d(fused_channels, 256, 3, padding=1), nn.GELU(),
            nn.Conv2d(256, 256, 3, padding=1), nn.GELU())
        self.appearance_head = nn.Conv2d(256, c.latent_channels, 1)
        self.scene_feature_head = nn.Conv2d(256, c.scene_channels, 1)
        self.gaussian_head = nn.Conv2d(256, 3 + 3 + 4 + 1, 1)
        self.camera_head = nn.Sequential(
            nn.Linear(256, 128), nn.GELU(), nn.Linear(128, 9))
        self.semantic_feature_head = nn.Conv2d(256, clip_channels, 1)
        self.semantic_head = nn.Conv2d(clip_channels, c.num_classes, 1)
        self.instance_head = nn.Sequential(
            nn.Conv2d(clip_channels, 3, 1), nn.Tanh())

    def forward(self, z):
        a, g, s = unpack_asg(z)
        b, c, v, h, w = a.shape
        # Aligned A/G/S pixels become channels so every head sees all of Z.
        x = torch.cat((a, g, s), dim=1)
        x = x.permute(0, 2, 1, 3, 4).reshape(b * v, c * 3, h, w)
        feature = self.trunk(x)
        appearance = self.appearance_head(feature)
        scene_feature = self.scene_feature_head(feature)
        raw = self.gaussian_head(feature)
        xyz, scale_raw, rotation_raw, opacity_logits = \
            torch.split(raw, (3, 3, 4, 1), dim=1)
        semantic_feature = self.semantic_feature_head(feature)
        semantic_logits = self.semantic_head(semantic_feature)
        instance_rgb = self.instance_head(semantic_feature)

        def views(value):
            return value.reshape(b, v, value.shape[1], h, w)

        return dict(
            appearance_latent=views(appearance).permute(0, 2, 1, 3, 4).contiguous(),
            scene_features=views(scene_feature), xyz=views(xyz),
            scale=views(F.softplus(scale_raw)),
            rotation=views(F.normalize(rotation_raw, dim=1)),
            opacity_logits=views(opacity_logits),
            opacity=views(opacity_logits.sigmoid()),
            camera=self.camera_head(feature.mean((-1, -2))).reshape(b, v, 9),
            semantic_features=views(semantic_feature),
            semantic_logits=views(semantic_logits),
            instance_rgb=views(instance_rgb))


@torch.no_grad()
def decode_asg(vae, decoder, z):
    """Decode RGB, geometry and semantics jointly from the complete Z."""
    out = decoder(z)
    out['rgb'] = vae_decode_views(vae, out['appearance_latent'])
    return out
