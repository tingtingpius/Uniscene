"""Small CPU contract/gradient check for the Phase-1 unified bottleneck."""

import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from uni3r.unified_scene_latent import UnifiedSceneAutoencoder, UnifiedSceneConfig


def main():
    cfg = UnifiedSceneConfig(scene_channels=32, latent_channels=8,
                             latent_grid=4, semantic_channels=6)
    model = UnifiedSceneAutoencoder(cfg)
    source = torch.randn(2, 3, 32, 9, 11)
    out = model(source)
    assert out['latent'].shape == (2, 3, 4, 4, 8)
    assert out['xyz'].shape == (2, 3, 3, 4, 4)
    assert out['semantic'].shape == (2, 3, 6, 4, 4)
    assert out['camera'].shape == (2, 3, 9)
    assert out['scene_features'].shape == source.shape
    assert torch.all(out['scale'] > 0)
    assert torch.all((out['opacity'] >= 0) & (out['opacity'] <= 1))
    loss = F.mse_loss(out['scene_features'], source)
    loss = loss + sum(v.square().mean() for k, v in out.items()
                      if k not in {'latent', 'scene_features'})
    loss.backward()
    assert all(p.grad is not None for p in model.parameters())
    print('UNIFIED_SCENE_PASS')


if __name__ == '__main__':
    main()
