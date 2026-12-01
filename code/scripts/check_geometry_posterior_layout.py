"""Regression: batch/view layout must agree for posterior mean and variance."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from torch import nn
from uni3r.asg_v2 import ASGV2Config, GeometryTokenEncoder, SemanticAdapter
from scripts.train_asg_v2 import median_scale_align
class Posterior(nn.Module):
    def forward(self, x):
        base = torch.arange(x.shape[0], dtype=x.dtype).reshape(-1, 1, 1, 1).expand(-1, 2, 2, 2)
        return torch.cat((base, base + 0.25), dim=1)
cfg = ASGV2Config(latent_channels=2, latent_grid=2, token_channels=4, token_bottleneck=2, token_layer_ids=(0,))
enc = GeometryTokenEncoder(cfg)
enc.to_posterior = Posterior()
z, stats, _ = enc([torch.zeros(2, 3, 9, 4)], 5, sample=False)
assert z.shape == (2, 2, 3, 2, 2)
assert torch.equal(stats['logvar'], stats['mu'] + .25)
semantics = SemanticAdapter(cfg)
semantics.encoder = Posterior()
z, stats = semantics.encode(torch.zeros(2, 3, 512, 2, 2), sample=False)
assert z.shape == (2, 2, 3, 2, 2)
assert torch.equal(stats['logvar'], stats['mu'] + .25)
prediction = torch.ones(2, 3, 2, 2)
target = prediction * torch.tensor([2., 4.])[:, None, None, None]
aligned = median_scale_align(prediction, target, torch.ones_like(target).bool())
assert torch.equal(aligned, target)
print('geometry and semantic posterior layout PASS')
