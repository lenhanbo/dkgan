"""Frequency distribution loss on the picture itself, without a feature network.

Ni et al., "Misalignment-Robust Frequency Distribution Loss for Image Transformation",
CVPR 2024. Same steps and defaults as FDL_pytorch/FDL.py in github.com/eezkni/FDL,
with two changes for handwritten words: the picture replaces the CNN features, and every
word is cropped to its own width, because batch padding would change all its frequencies.
"""
import torch
from torch import nn
from torch.nn import functional as F


class ImageFDL(nn.Module):
    def __init__(self, patch_size=5, num_proj=256, phase_weight=1.0, seed=0):
        super().__init__()
        self.phase_weight = phase_weight
        # Own generator: turning the loss on must not change the noise of the run.
        rand = torch.randn(num_proj, 1, patch_size, patch_size, generator=torch.Generator().manual_seed(seed))
        self.register_buffer('rand', rand / rand.flatten(1).norm(dim=1)[:, None, None, None])

    def distance(self, x, y):
        """Sliced Wasserstein distance between the patches of two frequency maps, one value per word."""
        x, y = (F.conv2d(v, self.rand).flatten(2).sort(-1)[0] for v in (x, y))
        return (x - y).abs().mean((1, 2))

    def forward(self, pred, target, widths):
        """Mean over the words: amplitude distance + phase_weight * phase distance."""
        if pred.shape != target.shape or pred.size(1) != 1:
            raise ValueError("Expected the same text and width in both one-channel images")
        losses = []
        for width in widths.unique().tolist():
            rows = (widths == width).nonzero().flatten().to(pred.device)
            p, t = (torch.fft.fft2(v.index_select(0, rows)[..., :width].float()) for v in (pred, target.detach()))
            losses.append(self.distance(p.abs(), t.abs()) + self.phase_weight * self.distance(p.angle(), t.angle()))
        return torch.cat(losses).mean()
