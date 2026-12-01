"""ASG-v2: separate appearance, geometry-token and semantic decoders.

The module intentionally contains only the trainable adapters.  Wan VAE,
Uni3R/VGGT/LSeg and their pretrained heads are owned by the training or
inference entry point and remain frozen.
"""

from collections import deque
from dataclasses import dataclass
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .asg_latent import (pack_asg, unpack_asg, vae_decode_views,
                         vae_encode_views)
from .datasets.semantic_prompt import SCANNET20_COLORS, SCANNET20_NAMES


ARCHITECTURE = "A|G|S-asymmetric-decoders-wan1.3B-v2"


@dataclass(frozen=True)
class ASGV2Config:
    latent_channels: int = 16
    latent_grid: int = 32
    token_channels: int = 2048
    token_bottleneck: int = 64
    token_layer_ids: tuple = (4, 11, 17, 23)
    semantic_channels: int = 512
    instance_channels: int = 16
    num_classes: int = 21  # background + ScanNet20


@dataclass(frozen=True)
class GeometryTokenLayout:
    patch_start_idx: int
    patch_hw: tuple
    source_layers: int


def _posterior(mu, logvar, sample):
    logvar = logvar.clamp(-10.0, 6.0)
    z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar) if sample else mu
    return z, {"mu": mu, "logvar": logvar}


def diagonal_kl_to_reference(stats, reference):
    """KL(q || N(mean(A), std(A))) averaged over the latent tensor."""
    mu, logvar = stats["mu"], stats["logvar"]
    dims = (0, 2, 3, 4)
    ref_mu = reference.detach().mean(dims, keepdim=True)
    ref_var = reference.detach().float().var(dims, keepdim=True).clamp_min(1e-6)
    var = logvar.float().exp()
    kl = 0.5 * ((var + (mu.float() - ref_mu.float()).square()) / ref_var
                - 1.0 + ref_var.log() - logvar.float())
    return kl.mean()


class GeometryTokenEncoder(nn.Module):
    """Compress four VGGT cross-view token levels into a Wan-shaped G latent."""

    def __init__(self, cfg=None):
        super().__init__()
        self.cfg = cfg or ASGV2Config()
        c = self.cfg
        self.patch_projections = nn.ModuleList([
            nn.Linear(c.token_channels, c.token_bottleneck)
            for _ in c.token_layer_ids
        ])
        self.special_projection = nn.Linear(c.token_channels,
                                            c.token_bottleneck)
        in_channels = c.token_bottleneck * (len(c.token_layer_ids) + 1)
        self.to_posterior = nn.Sequential(
            nn.Conv2d(in_channels, 128, 3, padding=1), nn.GELU(),
            nn.Conv2d(128, 2 * c.latent_channels, 1))

    def forward(self, tokens, patch_start_idx, sample=None):
        if len(tokens) <= max(self.cfg.token_layer_ids):
            raise ValueError(f"need token layer {max(self.cfg.token_layer_ids)}, "
                             f"got {len(tokens)} layers")
        first = tokens[self.cfg.token_layer_ids[0]]
        b, v, total, channels = first.shape
        if channels != self.cfg.token_channels:
            raise ValueError(f"expected token dim {self.cfg.token_channels}, got {channels}")
        patches = total - patch_start_idx
        side = math.isqrt(patches)
        if side * side != patches:
            raise ValueError(f"patch token count {patches} is not square")

        maps = []
        for projection, layer_id in zip(self.patch_projections,
                                        self.cfg.token_layer_ids):
            x = projection(tokens[layer_id][:, :, patch_start_idx:])
            x = x.reshape(b * v, side, side, -1).permute(0, 3, 1, 2)
            maps.append(x)
        # Camera/register tokens are required by the camera head.  The final
        # layer is sufficient because CameraHead consumes tokens[-1] only.
        special = self.special_projection(tokens[self.cfg.token_layer_ids[-1]][
            :, :, :patch_start_idx]).mean(2)
        special = special.reshape(b * v, -1, 1, 1).expand(
            -1, -1, side, side)
        x = torch.cat((*maps, special), dim=1)
        x = F.interpolate(x, (self.cfg.latent_grid,) * 2, mode="bilinear",
                          align_corners=False)
        mu, logvar = self.to_posterior(x).chunk(2, dim=1)
        mu = mu.reshape(b, v, -1, *mu.shape[-2:]).permute(0, 2, 1, 3, 4)
        logvar = logvar.reshape(b, v, -1, *logvar.shape[-2:]).permute(0, 2, 1, 3, 4)
        if sample is None:
            sample = self.training
        g, stats = _posterior(mu, logvar, sample)
        return g, stats, GeometryTokenLayout(patch_start_idx, (side, side),
                                              len(tokens))


class GeometryTokenDecoder(nn.Module):
    """Reconstruct VGGT tokens so its pretrained geometry heads stay usable."""

    def __init__(self, cfg=None):
        super().__init__()
        self.cfg = cfg or ASGV2Config()
        c = self.cfg
        groups = len(c.token_layer_ids) + 1
        self.from_latent = nn.Sequential(
            nn.Conv2d(c.latent_channels, 128, 3, padding=1), nn.GELU(),
            nn.Conv2d(128, groups * c.token_bottleneck, 1))
        self.patch_decoders = nn.ModuleList([
            nn.Linear(c.token_bottleneck, c.token_channels)
            for _ in c.token_layer_ids
        ])
        # patch_start_idx is 5 for VGGT (camera + four register tokens).
        self.special_decoder = nn.Linear(c.token_bottleneck,
                                         5 * c.token_channels)

    def forward(self, latent, layout):
        b, c, v, h, w = latent.shape
        x = latent.permute(0, 2, 1, 3, 4).reshape(b * v, c, h, w)
        x = self.from_latent(x)
        x = F.interpolate(x, layout.patch_hw, mode="bilinear",
                          align_corners=False)
        groups = x.chunk(len(self.cfg.token_layer_ids) + 1, dim=1)
        patches = []
        for decoder, group in zip(self.patch_decoders, groups[:-1]):
            patch = group.permute(0, 2, 3, 1).reshape(b, v, -1,
                                                       group.shape[1])
            patches.append(decoder(patch))
        pooled = groups[-1].mean((-1, -2))
        if layout.patch_start_idx != 5:
            raise ValueError("VGGT checkpoint contract changed: expected 5 special tokens, "
                             f"got {layout.patch_start_idx}")
        special = self.special_decoder(pooled).reshape(
            b, v, layout.patch_start_idx, self.cfg.token_channels)

        selected = [torch.cat((special, patch), dim=2) for patch in patches]
        # DPT/Depth/Point use [4,11,17,23]; Camera uses only the last item.
        full = [selected[0] for _ in range(layout.source_layers)]
        for layer_id, value in zip(self.cfg.token_layer_ids, selected):
            full[layer_id] = value
        return full


class GeometryAdapter(nn.Module):
    def __init__(self, cfg=None):
        super().__init__()
        self.encoder = GeometryTokenEncoder(cfg)
        self.decoder = GeometryTokenDecoder(cfg)

    def forward(self, tokens, patch_start_idx, sample=None):
        latent, stats, layout = self.encoder(tokens, patch_start_idx, sample)
        return latent, stats, self.decoder(latent, layout), layout


class Uni3RGeometryBackbone(nn.Module):
    """Frozen Uni3R Cross-View encoder and original geometry/Gaussian heads."""

    def __init__(self, checkpoint, device="cpu", dtype=torch.float32):
        super().__init__()
        from .gaussian_head import GaussianHead
        from .scene_encoder import load_scene_encoder

        base = load_scene_encoder(checkpoint, device="cpu", dtype=torch.float32)
        self.vggt = base.vggt
        self.dpt_head = base.dpt_head
        self.gs_attr_proj = nn.Sequential(
            nn.Conv2d(256, 256, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(256, 123, 1))
        self.gaussian_head = GaussianHead(d_gs_feats=64, rgb_residual=True)
        self.feature_reduction = nn.Sequential(
            nn.Conv2d(512, 64, 1),
            nn.Upsample(scale_factor=2, mode="bilinear"))

        try:
            saved = torch.load(checkpoint, map_location="cpu", mmap=True)
        except TypeError:
            saved = torch.load(checkpoint, map_location="cpu")
        state = saved.get("model", saved)
        own = self.state_dict()
        selected = {key: value for key, value in state.items() if key in own}
        missing, unexpected = self.load_state_dict(selected, strict=False)
        required = ("vggt.", "dpt_head.", "gs_attr_proj.",
                    "gaussian_head.", "feature_reduction.")
        missing = [key for key in missing if key.startswith(required)]
        if missing or unexpected:
            raise RuntimeError(f"Uni3R geometry checkpoint mismatch: "
                               f"missing={missing[:5]}, unexpected={unexpected[:5]}")
        del saved, state, selected, base
        self.requires_grad_(False).eval().to(device=device, dtype=dtype)

    @torch.no_grad()
    def encode_tokens(self, images, intrinsics):
        """Run the pretrained alternating frame/cross-view Transformer."""
        h, w = images.shape[-2:]
        normalized = intrinsics.clone()
        normalized[..., 0, :] /= w
        normalized[..., 1, :] /= h
        tokens, patch_start_idx = self.vggt.aggregator(
            (images + 1) / 2, normalized)
        if self.vggt.intrinsics_embed_type == "token":
            tokens = [value[:, :, :-1, :] for value in tokens]
        return tokens, patch_start_idx

    def decode_heads(self, tokens, images, semantic_features,
                     patch_start_idx=5):
        """Decode reconstructed tokens with the pretrained Uni3R heads."""
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri

        outputs = {"tokens": {"aggregated_tokens_list": tokens,
                              "patch_start_idx": patch_start_idx}}
        outputs["pose_enc"] = self.vggt.camera_head(tokens)[-1]
        outputs["depth"], outputs["depth_conf"] = self.vggt.depth_head(
            tokens, images=images, patch_start_idx=patch_start_idx)
        outputs["world_points"], outputs["world_points_conf"] = self.vggt.point_head(
            tokens, images=images, patch_start_idx=patch_start_idx)
        features = self.dpt_head(tokens, images=images,
                                 patch_start_idx=patch_start_idx)
        b, v = features.shape[:2]
        outputs["scene_features"] = features
        outputs["gs_attrs"] = self.gs_attr_proj(features.flatten(0, 1)).reshape(
            b, v, -1, *features.shape[-2:])
        if semantic_features is not None:
            sem = self.feature_reduction(semantic_features.flatten(0, 1))
            outputs["gaussians"] = self.gaussian_head(outputs, sem)
        extr, intr = pose_encoding_to_extri_intri(outputs["pose_enc"],
                                                  images.shape[-2:])
        extr = F.pad(extr, (0, 0, 0, 1), value=0)
        extr[..., 3, 3] = 1
        outputs["extrinsics"], outputs["intrinsics"] = extr, intr
        return outputs


def geometry_token_loss(decoded, target, cfg=None):
    cfg = cfg or ASGV2Config()
    losses = [F.mse_loss(decoded[i], target[i].detach())
              for i in cfg.token_layer_ids]
    return torch.stack(losses).mean()


class SemanticAdapter(nn.Module):
    """LSeg feature autoencoder with an open-vocabulary residual classifier."""

    def __init__(self, cfg=None):
        super().__init__()
        self.cfg = cfg or ASGV2Config()
        c = self.cfg
        self.encoder = nn.Sequential(
            nn.Conv2d(c.semantic_channels, 128, 3, padding=1), nn.GELU(),
            nn.Conv2d(128, 2 * c.latent_channels, 1))
        self.decoder = nn.Sequential(
            nn.Conv2d(c.latent_channels, 128, 3, padding=1), nn.GELU(),
            nn.Conv2d(128, c.semantic_channels, 1))
        self.residual_classifier = nn.Linear(c.semantic_channels,
                                             c.num_classes)
        nn.init.zeros_(self.residual_classifier.weight)
        nn.init.zeros_(self.residual_classifier.bias)
        self.instance_head = nn.Linear(c.semantic_channels,
                                       c.instance_channels)

    def encode(self, features, sample=None):
        b, v, c, h, w = features.shape
        x = F.interpolate(features.reshape(b * v, c, h, w),
                          (self.cfg.latent_grid,) * 2, mode="bilinear",
                          align_corners=False)
        mu, logvar = self.encoder(x).chunk(2, dim=1)
        mu = mu.reshape(b, v, -1, *mu.shape[-2:]).permute(0, 2, 1, 3, 4)
        logvar = logvar.reshape(b, v, -1, *logvar.shape[-2:]).permute(
            0, 2, 1, 3, 4)
        if sample is None:
            sample = self.training
        return _posterior(mu, logvar, sample)

    def decode(self, latent, output_size):
        b, c, v, h, w = latent.shape
        x = latent.permute(0, 2, 1, 3, 4).reshape(b * v, c, h, w)
        features = self.decoder(x)
        features = F.interpolate(features, output_size, mode="bilinear",
                                 align_corners=False)
        features = F.normalize(features.float(), dim=1)
        instances = self.instance_head(
            features.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        instances = F.normalize(instances, dim=1)
        return (features.reshape(b, v, *features.shape[1:]),
                instances.reshape(b, v, *instances.shape[1:]))

    def logits(self, decoded_features, lseg):
        b, v = decoded_features.shape[:2]
        flat = decoded_features.flatten(0, 1)
        open_vocab = lseg.decode_feature(flat, labelset=SCANNET20_NAMES)
        # LSeg has ScanNet20 channels; class 0 is the ignored/background label.
        background = torch.zeros_like(open_vocab[:, :1])
        open_vocab = torch.cat((background, open_vocab), dim=1)
        residual = self.residual_classifier(
            flat.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        if residual.shape[-2:] != open_vocab.shape[-2:]:
            residual = F.interpolate(residual, open_vocab.shape[-2:],
                                     mode="bilinear", align_corners=False)
        logits = open_vocab + residual
        return logits.reshape(b, v, *logits.shape[1:])

    def forward(self, features, lseg=None, sample=None):
        latent, stats = self.encode(features, sample)
        decoded, instances = self.decode(latent, features.shape[-2:])
        output = {"latent": latent, "stats": stats,
                  "features": decoded, "instance_embeddings": instances}
        if lseg is not None:
            output["logits"] = self.logits(decoded, lseg)
            output["labels"] = output["logits"].argmax(2)
            output["semantic_rgb"] = semantic_labels_to_rgb(output["labels"])
        return output


class WanSemanticHead(nn.Module):
    """Decode ScanNet20 logits from Wan's denoised appearance tile."""
    def __init__(self, channels=16, classes=21):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(channels, 64, 3, padding=1), nn.GELU(),
                                 nn.Conv2d(64, classes, 1))

    def forward(self, clean_canvas):
        b, c, v, h, w = clean_canvas.shape
        appearance = clean_canvas[..., :w // 2]
        logits = self.net(appearance.permute(0, 2, 1, 3, 4).reshape(b * v, c, h, w // 2))
        return logits.reshape(b, v, *logits.shape[1:])


class AGSLocalAttention(nn.Module):
    """Three-token A/G/S attention at each aligned view/pixel location."""

    def __init__(self, channels=16, hidden=64, heads=4):
        super().__init__()
        self.in_projection = nn.Linear(channels, hidden)
        self.norm = nn.LayerNorm(hidden)
        self.attention = nn.MultiheadAttention(hidden, heads, batch_first=True)
        self.out_projection = nn.Linear(hidden, channels)
        self.gate = nn.Parameter(torch.zeros(()))

    def forward(self, packed):
        if packed.shape[-1] % 3 == 0:
            modalities = unpack_asg(packed)
        elif packed.shape[-1] % 2 == 0:
            modalities = packed.chunk(2, dim=-1)
        else:
            raise ValueError(f"attention canvas must have 2 or 3 parts: {packed.shape}")
        b, c, v, h, part_w = modalities[0].shape
        n = len(modalities)
        x = torch.stack(modalities, dim=-1).permute(0, 2, 3, 4, 5, 1)
        x = x.reshape(b * v * h * part_w, n, c)
        hidden = self.in_projection(x)
        attended = self.attention(self.norm(hidden), self.norm(hidden),
                                  self.norm(hidden), need_weights=False)[0]
        x = x + self.gate.tanh() * self.out_projection(attended)
        x = x.reshape(b, v, h, part_w, n, c).permute(0, 5, 1, 2, 3, 4)
        return torch.cat(tuple(x[..., i] for i in range(n)), dim=-1)


class ASGConditionEncoder(nn.Module):
    """Frozen Wan-VAE appearance features projected to Wan cross-attention."""

    def __init__(self, vae, hidden=256, context_channels=4096,
                 tokens_per_side=4):
        super().__init__()
        self.vae = vae  # WanVAE is a plain frozen wrapper, not an nn.Module.
        self.tokens_per_side = tokens_per_side
        self.visual = nn.Sequential(
            nn.Conv2d(16, hidden, 3, padding=1), nn.GELU())
        self.visual_projection = nn.Linear(hidden, context_channels)
        self.semantic_projection = nn.Linear(512, context_channels)
        self.camera_projection = nn.Sequential(
            nn.Linear(9 + 16 + 1, hidden), nn.GELU(),
            nn.Linear(hidden, context_channels))

    def forward(self, images, intrinsics, extrinsics, view_mask=None, semantic_tokens=None):
        b, v = images.shape[:2]
        if view_mask is None:
            view_mask = torch.ones(b, v, device=images.device,
                                   dtype=images.dtype)
        with torch.no_grad():
            latent = vae_encode_views(self.vae, images)
        x = latent.permute(0, 2, 1, 3, 4).reshape(b * v, 16,
                                                  *latent.shape[-2:])
        x = self.visual(x)
        x = F.adaptive_avg_pool2d(x, (self.tokens_per_side,) * 2)
        x = x.flatten(2).transpose(1, 2)
        visual = self.visual_projection(x).reshape(b, v, x.shape[1], -1)
        visual = visual * view_mask[:, :, None, None]
        if semantic_tokens is not None:
            sc = semantic_tokens.shape[2]
            sem = semantic_tokens.flatten(0, 1)
            sem = F.adaptive_avg_pool2d(sem, (self.tokens_per_side,) * 2)
            sem = sem.flatten(2).transpose(1, 2)
            sem = self.semantic_projection(sem.to(self.semantic_projection.weight.dtype)).reshape(b, v, sem.shape[1], -1)
            sem = sem * view_mask[:, :, None, None]
            visual = torch.cat((visual, sem), dim=2)
        camera = torch.cat((intrinsics.flatten(2), extrinsics.flatten(2),
                            view_mask[:, :, None]), dim=-1)
        camera = self.camera_projection(camera)[:, :, None]
        return torch.cat((camera, visual), dim=2).flatten(1, 2)


def semantic_labels_to_rgb(labels):
    """Convert class ids ``[B,V,H,W]`` to a uint8 ScanNet RGB mask."""
    palette = torch.tensor([(0, 0, 0), *SCANNET20_COLORS],
                           dtype=torch.uint8, device=labels.device)
    return palette[labels.long().clamp(0, len(palette) - 1)].permute(0, 1, 4, 2, 3)


@torch.no_grad()
def instance_embeddings_to_ids(embeddings, semantic_labels,
                               cosine_threshold=0.75, min_pixels=16):
    """Connected-component clustering using class and neighboring embeddings.

    This post-process is intentionally outside the training graph.  It creates
    stable instance ids; RGB colors are assigned only after clustering.
    """
    emb = F.normalize(embeddings.float(), dim=2).cpu()
    labels = semantic_labels.cpu()
    result = torch.zeros_like(labels, dtype=torch.long)
    bsz, views, height, width = labels.shape
    for b in range(bsz):
        for v in range(views):
            visited = torch.zeros((height, width), dtype=torch.bool)
            next_id = 1
            for y in range(height):
                for x in range(width):
                    cls = int(labels[b, v, y, x])
                    if cls == 0 or visited[y, x]:
                        continue
                    queue, component = deque([(y, x)]), []
                    visited[y, x] = True
                    while queue:
                        cy, cx = queue.popleft(); component.append((cy, cx))
                        center = emb[b, v, :, cy, cx]
                        for ny, nx in ((cy - 1, cx), (cy + 1, cx),
                                       (cy, cx - 1), (cy, cx + 1)):
                            if not (0 <= ny < height and 0 <= nx < width):
                                continue
                            if visited[ny, nx] or int(labels[b, v, ny, nx]) != cls:
                                continue
                            if torch.dot(center, emb[b, v, :, ny, nx]) < cosine_threshold:
                                continue
                            visited[ny, nx] = True; queue.append((ny, nx))
                    if len(component) >= min_pixels:
                        yy, xx = zip(*component)
                        result[b, v, list(yy), list(xx)] = next_id
                        next_id += 1
    return result.to(semantic_labels.device)


def instance_ids_to_rgb(instance_ids):
    ids = instance_ids.long()
    rgb = torch.stack(((ids * 37) % 255, (ids * 67) % 255,
                       (ids * 97) % 255), dim=-1).to(torch.uint8)
    rgb[ids == 0] = 0
    return rgb.permute(0, 1, 4, 2, 3)


def discriminative_instance_loss(embeddings, instance_ids,
                                 pull_margin=0.5, push_margin=1.5):
    """Compact pull/push loss for instance embeddings; ignores id 0."""
    total = embeddings.sum() * 0.0
    count = 0
    flat_ids = (instance_ids.flatten(0, 1) if instance_ids.ndim == 4
                else instance_ids)
    for emb, ids in zip(embeddings.flatten(0, 1), flat_ids):
        centers = []
        for instance_id in ids.unique():
            if instance_id == 0:
                continue
            pixels = emb.reshape(emb.shape[0], -1).T[
                ids.reshape(-1) == instance_id]
            center = pixels.mean(0)
            centers.append(center)
            total = total + F.relu((pixels - center).norm(dim=1) - pull_margin).mean()
            count += 1
        if len(centers) > 1:
            centers = torch.stack(centers)
            distances = torch.pdist(centers)
            total = total + F.relu(push_margin - distances).mean()
            count += 1
    return total / max(count, 1)


@torch.no_grad()
def decode_asg_v2(vae, geometry_adapter, semantic_adapter,
                  geometry_backbone, lseg, z, semantic_size=(128, 128),
                  layout=None):
    """Decode a generated joint Z with three independent pretrained paths."""
    geometry_adapter = getattr(geometry_adapter, "module", geometry_adapter)
    semantic_adapter = getattr(semantic_adapter, "module", semantic_adapter)
    a, g, s = unpack_asg(z)
    if layout is None:
        layout = GeometryTokenLayout(5, (16, 16), 24)
    rgb = vae_decode_views(vae, a)
    tokens = geometry_adapter.decoder(g, layout)
    semantic_features, instance_embeddings = semantic_adapter.decode(
        s, semantic_size)
    semantic_logits = semantic_adapter.logits(semantic_features, lseg)
    semantic_labels = semantic_logits.argmax(2)
    semantic_rgb = semantic_labels_to_rgb(semantic_labels)
    embeddings_for_instances = F.interpolate(
        instance_embeddings.flatten(0, 1), semantic_labels.shape[-2:],
        mode="bilinear", align_corners=False).reshape(
            *instance_embeddings.shape[:3], *semantic_labels.shape[-2:])
    instance_ids = instance_embeddings_to_ids(embeddings_for_instances,
                                               semantic_labels)
    geometry = geometry_backbone.decode_heads(
        tokens, rgb.to(next(geometry_backbone.parameters()).dtype),
        semantic_features, layout.patch_start_idx)
    return {"rgb": rgb, "geometry": geometry,
            "semantic_features": semantic_features,
            "semantic_logits": semantic_logits,
            "semantic_labels": semantic_labels,
            "semantic_rgb": semantic_rgb,
            "instance_embeddings": instance_embeddings,
            "instance_ids": instance_ids,
            "instance_rgb": instance_ids_to_rgb(instance_ids)}
