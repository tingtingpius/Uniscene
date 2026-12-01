"""DINOv3 -> Wan I2V semantic condition projection.

Frozen DINOv3 patch features (1024-dim) from observed views are projected to
the CLIP embedding dimension (1280), enriched with a learned 2D positional
embedding and a per-view embedding, then fed through the Wan native I2V
image branch (``img_emb`` -> per-block ``k_img``/``v_img`` cross-attention).
This is the ONLY trainable visual-condition path; there is no VGGT or LSeg.
"""

import torch
import torch.nn as nn

CLIP_DIM = 1280
LATENT_GRID = 32


class DINOv3Condition(nn.Module):
    """Project DINOv3 features to the Wan I2V dense context."""

    def __init__(self, dino_dim=1024, clip_dim=CLIP_DIM,
                 grid=LATENT_GRID, max_obs=2):
        super().__init__()
        self.grid = grid
        self.n_tokens = grid * grid
        self.clip_dim = clip_dim

        # 1024 -> 1280 (CLIP dim, so the native img_emb can be reused).
        self.proj = nn.Sequential(
            nn.LayerNorm(dino_dim),
            nn.Linear(dino_dim, dino_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(dino_dim, clip_dim),
            nn.LayerNorm(clip_dim),
        )

        # Learned 2D spatial positional embedding (shared across views).
        self.pos_embed = nn.Parameter(torch.zeros(1, self.n_tokens, clip_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        # Per-view embedding so observed views are distinguishable.
        self.view_embed = nn.Parameter(torch.zeros(max_obs, 1, 1, clip_dim))
        nn.init.trunc_normal_(self.view_embed, std=0.01)

        # Small positive gate; after tanh it controls the cross-attn gain.
        self.gate = nn.Parameter(torch.tensor(0.001))

    def tokens(self, dino_features):
        """
        Args:
            dino_features: (B, V, G, G, 1024) for observed views.
        Returns:
            sem tokens (B, V*G*G, 1280) and gain (scalar).
        """
        b, v, gh, gw, c = dino_features.shape
        assert gh == self.grid and gw == self.grid, \
            f"Expected {self.grid}x{self.grid}, got {gh}x{gw}"
        # (B, V, G*G, 1024)
        flat = dino_features.reshape(b, v, self.n_tokens, c)
        # Project each view.
        out = self.proj(flat)  # (B, V, G*G, 1280)
        # Add the same 2D positional embedding to every view.
        out = out + self.pos_embed.unsqueeze(0)
        # Add per-view embedding. view_embed[:v] is (v,1,1,C); reshape to
        # (1,v,1,C) to match the 4D output (a plain unsqueeze would over-add a
        # dimension and broadcast to 5D).
        out = out + self.view_embed[:v].reshape(1, v, 1, self.clip_dim)
        # Flatten views.
        out = out.reshape(b, v * self.n_tokens, self.clip_dim)
        return out, self.gate.tanh()
