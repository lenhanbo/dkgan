"""DKGAN local conditioning for the original three HiGAN residual blocks."""
import math

import torch
import torch.nn.functional as F
from torch import nn


class LocalStyleEncoder(nn.Module):
    def __init__(self, dim=256, tokens=4, heads=4):
        super().__init__()
        if tokens < 1:
            raise ValueError("local_tokens must be positive")
        self.norm1 = nn.LayerNorm(dim)
        self.spatial = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.queries = nn.Parameter(torch.randn(tokens, dim))
        self.norm2 = nn.LayerNorm(dim)
        self.interaction = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.gate = nn.Parameter(torch.tensor(0.1))

    def forward(self, features, image_lengths, trace=None):
        b, d, h, w = features.shape
        # Two horizontally padded pools, then one unpadded pool. The global
        # head has another stride-2 conv and its shorter mask cannot be reused.
        widths = image_lengths.long().to(features.device)
        for _ in range(2):
            widths = (widths + 3) // 2
        widths = ((widths - 1) // 2).clamp(1, w)
        valid = torch.arange(w, device=features.device)[None, :] < widths[:, None]
        valid = valid[:, None].expand(-1, h, -1).reshape(b, -1)
        x = features.flatten(2).transpose(1, 2)
        q = self.norm1(x)
        z = x + self.spatial(q, q, q, key_padding_mask=~valid, need_weights=False)[0]
        # Competition over K, then a masked weighted mean over spatial positions.
        scores = z @ self.queries.T / math.sqrt(d)
        a = scores.float().softmax(dim=-1).masked_fill(~valid[..., None], 0)
        weights = a / a.sum(dim=1, keepdim=True).clamp_min(1e-8)
        s = weights.transpose(1, 2).to(z.dtype) @ z
        q = self.norm2(s)
        out = s + self.gate * self.interaction(q, q, q, need_weights=False)[0]
        if trace is not None:
            trace.update(assignment=a.transpose(1, 2).reshape(b, -1, h, w).detach(),
                         tokens_before=s.detach(), tokens=out.detach())
        return out


def depthwise_bank(z, kernels):
    """Evaluate all per-example kernels in one grouped convolution, B,K,C,H,W."""
    b, c, h, w = z.shape
    k = kernels.size(1)
    # Group by example and input channel. K filters belong to each group.
    weight = kernels.transpose(1, 2).reshape(b * c * k, 1, 3, 3)
    y = F.conv2d(z.reshape(1, b * c, h, w), weight, padding=1, groups=b * c)
    return y.view(b, c, k, h, w).transpose(1, 2)


class LocalModulation(nn.Module):
    def __init__(self, channels, hidden=128, match_dim=32):
        super().__init__()
        self.kernel = nn.Sequential(nn.Linear(channels, hidden), nn.SiLU(),
                                    nn.Linear(hidden, channels * 9))
        self.query = nn.Conv2d(channels, match_dim, 1, bias=False)
        self.key = nn.Linear(channels, match_dim, bias=False)
        self.scale = nn.Parameter(torch.tensor(0.01))

    def forward(self, content, z, tokens, trace=None):
        b, c, h, w = z.shape
        kernels = self.kernel(tokens).reshape(b, -1, c, 3, 3)
        q = self.query(content).flatten(2)
        logits = self.key(tokens) @ q / math.sqrt(q.size(1))
        router = logits.softmax(dim=1).reshape(b, -1, h, w)
        delta = (depthwise_bank(z, kernels) * router.unsqueeze(2)).sum(dim=1)
        residual = self.scale * delta
        if trace is not None:
            trace.update(routing=router.detach(), kernels=kernels.detach(),
                         scale=self.scale.detach().clone(),
                         ratio=residual.detach().flatten(1).norm(dim=1) /
                         z.detach().flatten(1).norm(dim=1).clamp_min(1e-8))
        return z + residual
