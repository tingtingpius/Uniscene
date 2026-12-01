"""Paired image metrics for ASG-v2 novel-view synthesis."""

import math

import torch
import torch.nn.functional as F


def psnr(prediction, target):
    """Per-image PSNR for tensors in [-1, 1]."""
    mse = (prediction.float() - target.float()).square().flatten(1).mean(1)
    return 10 * torch.log10(4.0 / mse.clamp_min(1e-10))


def ssim(prediction, target, window=11):
    """Per-image SSIM using a local uniform window, input range [-1, 1]."""
    x = (prediction.float() + 1) / 2
    y = (target.float() + 1) / 2
    padding = window // 2
    mean_x = F.avg_pool2d(x, window, 1, padding)
    mean_y = F.avg_pool2d(y, window, 1, padding)
    var_x = F.avg_pool2d(x * x, window, 1, padding) - mean_x.square()
    var_y = F.avg_pool2d(y * y, window, 1, padding) - mean_y.square()
    covariance = F.avg_pool2d(x * y, window, 1, padding) - mean_x * mean_y
    value = ((2 * mean_x * mean_y + 0.01 ** 2) *
             (2 * covariance + 0.03 ** 2) /
             ((mean_x.square() + mean_y.square() + 0.01 ** 2) *
              (var_x + var_y + 0.03 ** 2)).clamp_min(1e-8))
    return value.flatten(1).mean(1)


class PairedImageMetrics:
    def __init__(self, device, net="alex"):
        import lpips
        self.lpips = lpips.LPIPS(net=net).requires_grad_(False).eval().to(device)

    @torch.no_grad()
    def __call__(self, prediction, target):
        if prediction.shape[-2:] != target.shape[-2:]:
            prediction = F.interpolate(prediction, target.shape[-2:],
                                       mode="bilinear", align_corners=False)
        return {"psnr": psnr(prediction, target),
                "ssim": ssim(prediction, target),
                "lpips": self.lpips(prediction.float(), target.float()).flatten()}


def depth_sums(prediction, target, valid):
    """Original evaluator's invalid-depth policy, returned as reducible sums."""
    prediction, target = prediction.float(), target.float()
    valid = valid & torch.isfinite(target) & (target > 0)
    predicted, target = prediction[valid], target[valid]
    good = torch.isfinite(predicted) & (predicted > 0)
    safe = torch.where(good, predicted, 0.)
    delta = good & (safe > target / 1.25) & (safe < target * 1.25)
    return torch.stack((((safe - target).abs() / target).sum(), delta.sum(),
                        target.new_tensor(target.numel()), (~good).sum())).double()


def rotation_error_degrees(prediction, target):
    relative = prediction[..., :3, :3].transpose(-1, -2) @ target[..., :3, :3]
    cosine = ((relative.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1)
    return torch.acos(cosine) * (180 / math.pi)
