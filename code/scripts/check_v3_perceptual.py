"""CPU engineering checks; the fake metric does not measure visual quality."""
import argparse
import importlib.util
from pathlib import Path
import torch
from torch import nn


class RecordingMetric(nn.Module):
    def __init__(self):
        super().__init__()
        self.gain = nn.Parameter(torch.tensor(2.))
        self.dropout = nn.Dropout(.5)
        self.seen = []

    def forward(self, prediction, target):
        assert not self.training and not self.dropout.training
        assert prediction.dtype == torch.float32
        assert target.dtype == torch.float32 and not target.requires_grad
        assert prediction.min() >= -1 and prediction.max() <= 1
        assert target.min() >= -1 and target.max() <= 1
        self.seen.append((prediction.detach().clone(), target.detach().clone()))
        return (self.dropout(prediction) - target).square().mean((1, 2, 3)) * self.gain


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
    args = parser.parse_args()
    path = Path(args.root) / "uni3r/v3_perceptual.py"
    spec = importlib.util.spec_from_file_location("candidate_perceptual", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    metric = RecordingMetric()
    loss = module.TargetPerceptualLoss(size=32, chunk_size=1, metric=metric)
    loss.train()
    assert not metric.training and all(not p.requires_grad for p in metric.parameters())
    prediction = torch.full((2, 3, 3, 40, 64), -.5, requires_grad=True)
    target = torch.full_like(prediction, .25, requires_grad=True)
    targets = torch.tensor([[False, False, True], [True, False, False]])
    with torch.no_grad():
        prediction[~targets] = .875
        target[~targets] = -.875
    result = loss(prediction, target, targets)
    assert torch.allclose(result, torch.tensor(1.125)), result
    result.backward()
    assert target.grad is None and metric.gain.grad is None
    assert prediction.grad[targets].abs().sum() > 0
    assert prediction.grad[~targets].abs().sum() == 0
    assert all(torch.allclose(p, torch.full_like(p, -.5), rtol=0, atol=1e-6) and
               torch.allclose(t, torch.full_like(t, .25), rtol=0, atol=1e-6)
               for p, t in metric.seen)
    assert all(p.shape == (1, 3, 32, 32) for p, _ in metric.seen)
    assert torch.equal(result.detach(), loss(prediction, target, targets).detach())
    before = len(metric.seen)
    zero = loss(prediction, target, torch.zeros_like(targets))
    assert zero.item() == 0 and len(metric.seen) == before
    zero.backward()
    with torch.no_grad():
        assert loss(prediction, prediction, targets).item() == 0
    # Full-resolution, multi-frame chunks must preserve the per-frame mean.
    full = module.TargetPerceptualLoss(size=0, chunk_size=3, checkpoint_features=False,
                                     metric=RecordingMetric())
    assert torch.allclose(full(prediction, target, targets), result.detach())
    assert full.metric.seen[0][0].shape == (2, 3, 40, 64)
    for kwargs in [dict(size=16), dict(chunk_size=0)]:
        try:
            module.TargetPerceptualLoss(metric=RecordingMetric(), **kwargs)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid LPIPS settings were accepted")
    try:
        loss(prediction, target, targets[:, :2])
    except ValueError:
        pass
    else:
        raise AssertionError("Wrong view mask shape was accepted")
    print("PASS: target-only gradients, detached GT, frozen eval metric, range, "
          "checkpoint, deterministic score, resize/chunks, empty mask and shape guards")


if __name__ == "__main__":
    main()
