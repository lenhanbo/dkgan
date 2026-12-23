"""Spatial L1 on paired Kymatio scattering maps, averaged equally over words."""
import torch
from torch import nn


class ScatteringL1(nn.Module):
    def __init__(self, J=2, L=8):
        super().__init__()
        if J < 2 or L < 1:
            raise ValueError("Second-order scattering requires J >= 2 and L >= 1")
        self.J, self.L = J, L
        self.transforms = nn.ModuleDict()

    def features(self, images):
        from kymatio.torch import Scattering2D
        h, w = images.shape[-2:]
        key = f'{h}x{w}'
        if key not in self.transforms:
            self.transforms[key] = Scattering2D(
                J=self.J, L=self.L, shape=(h, w), max_order=2
            ).to(images.device)
        return self.transforms[key](images[:, 0].float().contiguous())

    def forward(self, real, recon, widths):
        if (real.ndim != 4 or real.shape != recon.shape or real.size(1) != 1
                or widths.shape != (real.size(0),) or real.size(0) == 0):
            raise ValueError("Expected paired grayscale words with one width per word")
        # Crop before Kymatio reflects the boundary, including for the final character.
        groups = {}
        for i, w in enumerate(widths.tolist()):
            if not isinstance(w, int) or min(w, real.size(2)) < 2 ** self.J or w > real.size(3):
                raise ValueError("Invalid word width or height for scattering")
            groups.setdefault(w, []).append(i)

        losses = []
        for w, indices in groups.items():
            idx = torch.tensor(indices, device=recon.device)
            target = self.features(real.detach()[..., :w].index_select(0, idx))
            pred = self.features(recon[..., :w].index_select(0, idx))
            # Kymatio 0.3 packs S0, J*L first-order paths, then all second-order paths.
            error = (pred[:, 1:] - target[:, 1:]).abs().mean((-2, -1))
            split = self.J * self.L
            losses.append(torch.stack((error[:, :split].mean(1), error[:, split:].mean(1)), dim=1))
        return torch.cat(losses).mean(0).unbind()
