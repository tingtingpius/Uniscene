"""CPU contract tests for ASG-v2 adapters (no pretrained weights required)."""

import os
import sys
import io

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from uni3r.asg_v2 import (ASGConditionEncoder, AGSLocalAttention, ASGV2Config,
                          GeometryAdapter, SemanticAdapter, geometry_token_loss,
                          instance_embeddings_to_ids, instance_ids_to_rgb,
                          semantic_labels_to_rgb)
from uni3r.asg_latent import pack_asg
from uni3r.novel_view_metrics import psnr, ssim


class FakeLSeg(nn.Module):
    def decode_feature(self, features, labelset):
        assert len(labelset) == 20
        return features[:, :20]


class FakeVAE:
    def encode(self, videos):
        return [torch.zeros(16, 1, 8, 8, device=video.device)
                for video in videos]


def main():
    torch.manual_seed(0)
    cfg = ASGV2Config(latent_grid=8)
    token = torch.randn(1, 2, 5 + 16, 2048)
    tokens = [token for _ in range(24)]
    geometry = GeometryAdapter(cfg)
    g, stats, decoded, layout = geometry(tokens, 5, sample=False)
    assert g.shape == (1, 16, 2, 8, 8)
    assert layout.patch_hw == (4, 4)
    assert len(decoded) == 24 and decoded[23].shape == token.shape
    loss = geometry_token_loss(decoded, tokens, cfg)
    loss.backward()
    assert any(p.grad is not None for p in geometry.parameters())

    semantics = SemanticAdapter(cfg)
    source = torch.randn(1, 2, 512, 16, 16)
    result = semantics(source, FakeLSeg(), sample=False)
    assert result["latent"].shape == (1, 16, 2, 8, 8)
    assert result["features"].shape == source.shape
    assert result["logits"].shape == (1, 2, 21, 16, 16)
    assert result["semantic_rgb"].shape == (1, 2, 3, 16, 16)
    assert result["semantic_rgb"].dtype == torch.uint8

    a, g, s = (torch.randn(1, 16, 2, 8, 8) for _ in range(3))
    z = pack_asg(a, g, s)
    attention = AGSLocalAttention()
    assert torch.equal(attention(z), z), "zero gate must preserve the baseline"
    attention.gate.data.fill_(0.5)
    attention(z).sum().backward()
    assert attention.gate.grad is not None

    condition = ASGConditionEncoder(FakeVAE(), tokens_per_side=2)
    context = condition(torch.zeros(1, 2, 3, 64, 64),
                        torch.eye(3)[None, None].repeat(1, 2, 1, 1),
                        torch.eye(4)[None, None].repeat(1, 2, 1, 1),
                        torch.tensor([[1., 0.]]))
    assert context.shape == (1, 10, 4096)
    image = torch.zeros(2, 3, 32, 32)
    assert torch.all(psnr(image, image) > 100)
    assert torch.allclose(ssim(image, image), torch.ones(2), atol=1e-5)

    labels = torch.zeros(1, 1, 4, 4, dtype=torch.long)
    labels[:, :, :2] = 1
    emb = torch.ones(1, 1, cfg.instance_channels, 4, 4)
    ids = instance_embeddings_to_ids(emb, labels, min_pixels=2)
    assert ids.max() == 1
    assert instance_ids_to_rgb(ids).shape == (1, 1, 3, 4, 4)
    assert semantic_labels_to_rgb(labels).shape == (1, 1, 3, 4, 4)

    buffer = io.BytesIO()
    torch.save({"geometry": geometry.state_dict(),
                "semantics": semantics.state_dict()}, buffer)
    buffer.seek(0); round_trip = torch.load(buffer, map_location="cpu")
    GeometryAdapter(cfg).load_state_dict(round_trip["geometry"])
    SemanticAdapter(cfg).load_state_dict(round_trip["semantics"])
    print("ASG-v2 contracts: OK")


if __name__ == "__main__":
    main()
