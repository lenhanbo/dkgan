"""DKGAN local conditioning for the original three HiGAN residual blocks."""
import math
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import nn


class SpatialTokens(NamedTuple):
    """Keep the reference mask with the tokens through generation and sampling."""
    values: torch.Tensor  # B,N,C
    valid: torch.Tensor   # B,N

    def split(self, sizes, dim=-1):
        return tuple(SpatialTokens(chunk, self.valid) for chunk in self.values.split(sizes, dim))

    def repeat_interleave(self, repeats, dim=0):
        return SpatialTokens(self.values.repeat_interleave(repeats, dim),
                             self.valid.repeat_interleave(repeats, dim))


class LocalStyleEncoder(nn.Module):
    def __init__(self, dim=256, tokens=4, heads=4, mode='competitive', split_local=False):
        super().__init__()
        if mode not in ('direct', 'competitive'):
            raise ValueError(f'Unknown local_mode: {mode}')
        self.mode = mode
        self.split_local = split_local
        if mode == 'competitive' and tokens < 1:
            raise ValueError("local_tokens must be positive")
        self.norm1 = nn.LayerNorm(dim)
        self.spatial = nn.MultiheadAttention(dim, heads, batch_first=True)
        if mode == 'direct':
            return
        # Existing fixed-slot checkpoints keep their original parameter names.
        self.queries = nn.Parameter(torch.randn(tokens, dim))
        self.norm2 = nn.LayerNorm(dim)
        self.interaction = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.gate = nn.Parameter(torch.tensor(0.1))

    def forward(self, features, image_lengths, trace=None):
        b, d, h, w = features.shape
        # Both paths use two padded pools. Only the original path uses pool 3.
        widths = image_lengths.long().to(features.device)
        # calculate width after cnn backbone
        for _ in range(2):
            widths = (widths + 3) // 2
        if not self.split_local:
            widths = (widths - 1) // 2
        widths = widths.clamp(1, w)
        valid = torch.arange(w, device=features.device)[None, :] < widths[:, None]
        valid = valid[:, None].expand(-1, h, -1).reshape(b, -1)
        x = features.flatten(2).transpose(1, 2)
        q = self.norm1(x)
        z = x + self.spatial(q, q, q, key_padding_mask=~valid, need_weights=False)[0]
        if self.mode == 'direct':
            z = z.masked_fill(~valid[..., None], 0)
            if trace is not None:
                trace.update(reference_valid=valid.reshape(b, h, w).detach(),
                             tokens_before=x.detach(), tokens=z.detach())
            return SpatialTokens(z, valid)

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
    kh, kw = kernels.shape[-2:]
    weight = kernels.transpose(1, 2).reshape(b * c * k, 1, kh, kw)
    y = F.conv2d(z.reshape(1, b * c, h, w), weight, padding=(kh // 2, kw // 2), groups=b * c)
    return y.view(b, c, k, h, w).transpose(1, 2)


def configure_basis_checkpoint(cfg, checkpoint):
    """Keep old uniform basis runs loadable for evaluation and optimizer resume."""
    if not cfg.GenModel.get('basis_count'):
        return
    weights = torch.load(checkpoint, map_location='meta', weights_only=True)['Generator']
    prefix = 'blocks.0.0.basis1.'
    bank = weights.get(prefix + 'basis')
    if bank is None:
        raise ValueError("Expected a HiGAN basis checkpoint")
    if bank.ndim == 4:
        cfg.GenModel.pop('basis_sizes', None)
        cfg.GenModel.basis_count = bank.size(1)
        print(f"Using checkpoint architecture: {bank.size(1)} uniform 3x3 kernels per channel")
    elif not cfg.GenModel.get('basis_sizes'):
        raise ValueError("Mixed basis checkpoint requires its training config with basis_sizes")
    cfg.GenModel.basis_gain = prefix + 'gain.weight' in weights
    spatial = weights.get('blocks.1.0.basis1.spatial_gate.weight')
    cfg.GenModel.basis_spatial = spatial is not None
    if spatial is not None and spatial.shape[1:] == (1, 7, 7):
        cfg.GenModel.basis_spatial = 'dw7'
    cfg.GenModel.seed_from_style = 'seed_style.weight' in weights
    cfg.GenModel.word_cbn_blocks = sum(key.endswith('.0.word1.scale.weight') for key in weights)


class StyleBasis(nn.Module):
    """Chen et al., Dynamic Convolution (CVPR 2020), adapted to writer style.

    Mix before convolution. Each channel has its own learned basis, shared
    across writers. The identity residual keeps the initial filter near delta.
    """
    def __init__(self, channels, style_dim, count, sizes=None):
        super().__init__()
        self.router = nn.Linear(style_dim, channels * count)
        self.gain = None
        self.spatial_gate = None
        self.sizes = None
        if sizes is None:
            # Preserve the original uniform 3x3 checkpoint layout.
            self.basis = nn.Parameter(torch.empty(channels, count, 3, 3))
            nn.init.normal_(self.basis, std=0.1)
        else:
            self.sizes = tuple(tuple(size) for size in sizes)
            if len(self.sizes) != count or any(len(s) != 2 or any(
                    type(d) is not int or d < 1 or d % 2 == 0 for d in s) for s in self.sizes):
                raise ValueError("Expected one positive odd (height, width) per basis kernel")
            # Store only active taps. Padded borders can never become trainable.
            self.areas = tuple(h * w for h, w in self.sizes)
            self.basis = nn.Parameter(torch.empty(channels, sum(self.areas)))
            height, width = map(max, zip(*self.sizes))
            self.pads = []
            with torch.no_grad():
                for (h, w), taps in zip(self.sizes, self.basis.split(self.areas, dim=1)):
                    dy, dx = (height - h) // 2, (width - w) // 2
                    self.pads.append((dx, dx, dy, dy))
                    # Match the expected squared norm of the old 3x3 kernels.
                    nn.init.normal_(taps, std=0.3 / math.sqrt(h * w))

    def kernel_bank(self):
        if self.sizes is None:
            return self.basis
        parts = self.basis.split(self.areas, dim=1)
        return torch.stack([F.pad(taps.reshape(-1, h, w), pad)
                            for taps, (h, w), pad in zip(parts, self.sizes, self.pads)], dim=1)

    def enable_gain(self):
        # 2 * sigmoid(0) = 1, so only the learned residual changes over time.
        self.gain = nn.Linear(self.router.in_features, self.basis.size(0))
        nn.init.zeros_(self.gain.weight)
        nn.init.zeros_(self.gain.bias)

    def enable_spatial(self, mode=True):
        # Parallel gate as in gated convolution (Yu et al., ICCV 2019).
        c = self.basis.size(0)
        if mode is True:
            self.spatial_gate = nn.Conv2d(c, c, 3, padding=1)
        elif mode == 'dw7':
            self.spatial_gate = nn.Conv2d(c, c, 7, padding=3, groups=c)
        else:
            raise ValueError(f"Unknown basis_spatial mode: {mode}")
        self.legacy_dw7 = mode == 'dw7'
        nn.init.zeros_(self.spatial_gate.weight)
        nn.init.zeros_(self.spatial_gate.bias)

    def forward(self, x, style, valid):
        b, c = x.shape[:2]
        alpha = self.router(style).reshape(b, c, -1).softmax(-1)
        kernel = torch.einsum('bck,ckij->bcij', alpha, self.kernel_bank())
        if self.gain is not None:
            gain = 2 * torch.sigmoid(self.gain(style))
            kernel = kernel * gain[:, :, None, None]
        if valid is not None:
            x = x * valid
        delta = depthwise_bank(x, kernel.unsqueeze(1)).squeeze(1)
        if self.spatial_gate is not None:
            gate = torch.sigmoid(self.spatial_gate(x))
            if self.legacy_dw7:
                gate = 2 * gate
            delta = delta * gate
        out = x + delta
        return out if valid is None else out * valid


def routed_depthwise(z, kernels, routing):
    """Mix reference filters per output pixel without a B,N,C,H,W activation."""
    b, c, h, w = z.shape
    weights = routing.flatten(2)  # B,N,HW
    offsets = kernels.flatten(-2).permute(3, 0, 2, 1).contiguous()  # 9,B,C,N
    padded = F.pad(z, (1, 1, 1, 1))
    delta = torch.zeros_like(z)
    for i, filters in enumerate(offsets.unbind(0)):
        row, col = divmod(i, 3)
        coeff = torch.bmm(filters, weights).reshape(b, c, h, w)
        delta = torch.addcmul(delta, coeff, padded[:, :, row:row+h, col:col+w])
    return delta


class ChannelModulation(nn.Module):
    """One reference-conditioned filter per channel, shared by all pixels."""
    before_cbn = True

    def __init__(self, channels, hidden=128):
        super().__init__()
        self.kernel = nn.Sequential(nn.Linear(channels, hidden), nn.SiLU(),
                                    nn.Linear(hidden, channels * 9))
        self.token_scores = nn.Linear(channels, channels, bias=False)
        self.scale = nn.Parameter(torch.tensor(0.01))
        self.gate = nn.Sequential(nn.Linear(channels, channels // 4), nn.SiLU(),
                                  nn.Linear(channels // 4, channels), nn.Sigmoid())
        self.pointwise = nn.Conv2d(channels, channels, 1, bias=False)
        # Start close to the unconditioned path, which shares the following CBN.
        nn.init.dirac_(self.pointwise.weight)
        nn.init.normal_(self.gate[2].weight, std=0.01)
        nn.init.zeros_(self.gate[2].bias)

    def forward(self, content, tokens, valid=None, trace=None):
        b, c, h, w = content.shape
        mask = None
        if isinstance(tokens, SpatialTokens):
            tokens, mask = tokens
        logits = self.token_scores(tokens)  # B,N,C
        if mask is not None:
            logits = logits.masked_fill(~mask.unsqueeze(-1), -torch.inf)
        weights = logits.softmax(dim=1)
        kernels = self.kernel(tokens).reshape(b, -1, c, 3, 3)
        delta = (weights[..., None, None] * kernels).sum(1)
        # Parameterize each filter as identity + learned offsets.
        filters = self.scale * delta + F.pad(delta.new_ones(1, 1, 1, 1), (1, 1, 1, 1))
        if valid is None:
            pooled = content.mean((2, 3))
        else:
            content = content * valid
            count = valid.expand(-1, 1, h, w).sum((2, 3)).clamp_min(1)
            pooled = (content.float().sum((2, 3)) / count).to(content.dtype)
        filtered = F.conv2d(content.reshape(1, b*c, h, w),
                            filters.reshape(b*c, 1, 3, 3), padding=1, groups=b*c)
        gate = 2 * self.gate(pooled)
        out = self.pointwise(filtered.reshape(b, c, h, w) * gate[:, :, None, None])
        if valid is not None:
            out = out * valid
        if trace is not None:
            trace.update(routing=weights.detach(), kernels=kernels.detach(),
                         filters=filters.detach(), channel_gate=gate.detach(),
                         scale=self.scale.detach().clone(),
                         ratio=(out.detach()-content.detach()).flatten(1).norm(dim=1) /
                         content.detach().flatten(1).norm(dim=1).clamp_min(1e-8))
        return out


class LocalModulation(nn.Module):
    before_cbn = False

    def __init__(self, channels, hidden=128, match_dim=32):
        super().__init__()
        self.kernel = nn.Sequential(nn.Linear(channels, hidden), nn.SiLU(),
                                    nn.Linear(hidden, channels * 9))
        self.query = nn.Conv2d(channels, match_dim, 1, bias=False)
        self.key = nn.Linear(channels, match_dim, bias=False)
        self.scale = nn.Parameter(torch.tensor(0.01))

    def forward(self, content, z, tokens, trace=None):
        b, c, h, w = z.shape
        valid = None
        if isinstance(tokens, SpatialTokens):
            tokens, valid = tokens
        kernels = self.kernel(tokens).reshape(b, -1, c, 3, 3)
        q = self.query(content).flatten(2)
        logits = self.key(tokens) @ q / math.sqrt(q.size(1))
        if valid is not None:
            logits = logits.masked_fill(~valid.unsqueeze(-1), -torch.inf)
        router = logits.softmax(dim=1).reshape(b, -1, h, w)
        if valid is not None:
            delta = routed_depthwise(z, kernels, router)
        else:
            delta = (depthwise_bank(z, kernels) * router.unsqueeze(2)).sum(dim=1)
        residual = self.scale * delta
        if trace is not None:
            trace.update(routing=router.detach(), kernels=kernels.detach(),
                         scale=self.scale.detach().clone(),
                         ratio=residual.detach().flatten(1).norm(dim=1) /
                         z.detach().flatten(1).norm(dim=1).clamp_min(1e-8))
        return z + residual
