"""Lean Uni3R scene encoder used by unified-latent training."""

import torch
import torch.nn as nn

from .utils.path_manager import init_all_submodules

init_all_submodules()

from .dpt_head import DPTHead
from .vggt_w_intr_emb import VGGT_IntrEmb


class Uni3RSceneEncoder(nn.Module):
    """RGB/intrinsics -> shared DPT scene feature, without LSeg/distiller."""

    def __init__(self):
        super().__init__()
        self.vggt = VGGT_IntrEmb(patch_size=16, img_size=256)
        self.dpt_head = DPTHead(dim_in=2048, feature_only=True,
                                input_identity=True, patch_size=16)

    def forward(self, images, intrinsics):
        h, w = images.shape[-2:]
        normalized_k = intrinsics.clone()
        normalized_k[..., 0, :] /= w
        normalized_k[..., 1, :] /= h
        tokens, patch_start_idx = self.vggt.aggregator(
            (images + 1) / 2, normalized_k)
        # Aggregator_IntrEmb appends the intrinsic token after image patches.
        # DPT consumes image patches only. Bypass VGGT camera/depth/point heads:
        # they are unrelated to F_scene and their forced-fp32 block conflicts
        # with the frozen bf16 encoder used here.
        if self.vggt.intrinsics_embed_type == 'token':
            tokens = [value[:, :, :-1, :] for value in tokens]
        return self.dpt_head(tokens, images=images,
                             patch_start_idx=patch_start_idx)


def load_scene_encoder(checkpoint, device='cpu', dtype=torch.float32):
    """Load only ``vggt`` and ``dpt_head`` from the official Uni3R checkpoint."""
    model = Uni3RSceneEncoder()
    try:
        checkpoint_data = torch.load(checkpoint, map_location='cpu', mmap=True)
    except TypeError:  # torch < 2.1
        checkpoint_data = torch.load(checkpoint, map_location='cpu')
    state = checkpoint_data.get('model', checkpoint_data)
    selected = {
        key: value for key, value in state.items()
        if key.startswith(('vggt.', 'dpt_head.'))
    }
    missing, unexpected = model.load_state_dict(selected, strict=False)
    missing = [key for key in missing
               if key.startswith(('vggt.', 'dpt_head.'))]
    if missing or unexpected:
        raise RuntimeError(f'scene encoder checkpoint mismatch: '
                           f'missing={missing[:5]}, unexpected={unexpected[:5]}')
    del checkpoint_data, state, selected
    model.requires_grad_(False).eval()
    return model.to(device=device, dtype=dtype)
