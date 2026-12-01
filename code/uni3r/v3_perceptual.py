"""Optional target-view perceptual supervision; evaluation metrics stay unchanged."""
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


class TargetPerceptualLoss(nn.Module):
    """LPIPS-VGG for selected [B,V,3,H,W] RGBs in the existing [-1,1] range.

    The mask is True only for target/unobserved views. Construct this module only
    when the loss is enabled: LPIPS uses the same installed VGG weights as validation.
    ``metric`` is an injection point for dependency-free engineering checks.
    """

    def __init__(self, size=128, chunk_size=1, checkpoint_features=True, metric=None):
        super().__init__()
        if size != 0 and size < 32:
            raise ValueError("LPIPS size must be 0 (full resolution) or at least 32")
        if chunk_size < 1:
            raise ValueError("LPIPS chunk size must be positive")
        if metric is None:
            import lpips
            metric = lpips.LPIPS(net="vgg")
        self.metric = metric.float().eval().requires_grad_(False)
        self.size = size
        self.chunk_size = chunk_size
        self.checkpoint_features = checkpoint_features

    def train(self, mode=True):
        super().train(mode)
        self.metric.eval()
        return self

    def _score(self, prediction, target):
        # Keeping the network in float32 avoids mixed-precision feature distances.
        with torch.autocast(prediction.device.type, enabled=False):
            return self.metric(prediction, target).reshape(len(prediction), -1).mean(1)

    def forward(self, prediction, target, target_mask):
        if prediction.ndim != 5 or prediction.shape[2] != 3:
            raise ValueError("Expected RGB prediction with shape [B,V,3,H,W]")
        if prediction.shape != target.shape or target_mask.shape != prediction.shape[:2]:
            raise ValueError("RGB shapes and [B,V] target-view mask must agree")
        if prediction.device != target.device or prediction.device != target_mask.device:
            raise ValueError("RGBs and target-view mask must use the same device")
        selected = target_mask.detach().bool().flatten()
        frames = prediction.flatten(0, 1)[selected].float().clamp(-1, 1)
        truth = target.detach().flatten(0, 1)[selected].float().clamp(-1, 1)
        if len(frames) == 0:
            return prediction.sum() * 0
        h, w = frames.shape[-2:]
        if min(h, w) < 32:
            raise ValueError("LPIPS needs image dimensions of at least 32 pixels")
        if self.size and max(h, w) > self.size:
            scale = self.size / max(h, w)
            shape = (max(32, round(h * scale)), max(32, round(w * scale)))
            frames = F.interpolate(frames, size=shape, mode="bilinear", align_corners=False,
                                   antialias=True)
            truth = F.interpolate(truth, size=shape, mode="bilinear", align_corners=False,
                                  antialias=True)
        total = frames.new_zeros(())
        for begin in range(0, len(frames), self.chunk_size):
            predicted_chunk = frames[begin:begin + self.chunk_size]
            target_chunk = truth[begin:begin + self.chunk_size]
            if self.checkpoint_features and torch.is_grad_enabled() and frames.requires_grad:
                scores = checkpoint(self._score, predicted_chunk, target_chunk,
                                    use_reentrant=False)
            else:
                scores = self._score(predicted_chunk, target_chunk)
            total = total + scores.sum()
        return total / len(frames)
