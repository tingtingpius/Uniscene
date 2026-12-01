import os
import sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from uni3r.generation_metrics import (cosine_diversity, edge_consistency,
                                      frechet_distance, polynomial_kid)

x = np.random.default_rng(0).normal(size=(16, 8))
assert abs(frechet_distance(x, x)) < 1e-8
assert np.isfinite(polynomial_kid(x, x))
assert polynomial_kid(x, x + 5) > polynomial_kid(x, x)
assert cosine_diversity(np.ones((3, 4))) < 1e-8
image = torch.randn(3, 3, 8, 8)
assert abs(edge_consistency(image, image) - 1) < 1e-6
print('PASS generation Frechet/KID/diversity and cross-modal edge metrics')
