"""Small shape/gradient test; does not load the 14B checkpoint."""

import os
import sys
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from uni3r.asg_latent import (ASGConfig, GeometryCodec, SemanticCodec,
                              instance_ids_to_rgb, latent_alignment_loss,
                              pack_asg, unpack_asg)


def main():
    cfg = ASGConfig(scene_channels=8, latent_channels=16, latent_grid=32,
                    semantic_channels=4, num_classes=3)
    geometry, semantics = GeometryCodec(cfg), SemanticCodec(cfg, clip_channels=6)
    scene = torch.randn(2, 3, 8, 12, 12, requires_grad=True)
    clip = torch.randn(2, 3, 6, 16, 16, requires_grad=True)
    gout, sout = geometry(scene), semantics(clip)
    a = torch.randn_like(gout['g'])
    z = pack_asg(a, gout['g'], sout['s'])
    aa, gg, ss = unpack_asg(z)
    assert z.shape == (2, 16, 3, 32, 96)
    assert torch.equal(a, aa) and torch.equal(gout['g'], gg) and torch.equal(sout['s'], ss)
    assert gout['xyz'].shape == (2, 3, 3, 32, 32)
    assert sout['semantic_logits'].shape == (2, 3, 3, 32, 32)
    assert sout['instance_rgb'].shape == (2, 3, 3, 32, 32)
    instances = instance_ids_to_rgb(torch.tensor([[[0, 1], [2, 1]]]))
    assert instances.shape == (1, 2, 2, 3) and (instances[0, 0, 0] == -1).all()
    loss = (gout['xyz'].mean() + sout['semantic_logits'].mean()
            + latent_alignment_loss(a, gout['g'])
            + latent_alignment_loss(a, sout['s']))
    loss.backward()
    assert scene.grad is not None and clip.grad is not None
    print('PASS A|G|S width concat, geometry decode, CLIP-semantic decode and gradients')


if __name__ == '__main__':
    main()
