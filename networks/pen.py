"""Neighbouring pixel relationship (NPR) along the pen stroke, an extra input for the discriminator.

NPR (Tan et al., CVPR 2024, "Rethinking the Up-Sampling Operations in CNN-based Generative Network
for Generalizable Deepfake Detection") subtracts a fixed neighbour in every 2x2 cell, so stroke edges
dominate the result. Here the neighbours lie on the stroke itself. The pen direction comes from the
structure tensor (Bigun and Granlund, 1987; same definition as skimage.feature.structure_tensor).
"""
import torch
import torch.nn.functional as F


@torch.no_grad()
def pen_direction(x, sigma=2.):
    """Unit vector (dx, dy) along the stroke at every pixel, both B,1,H,W. The sign is arbitrary."""
    r = int(3 * sigma + .5)
    # Extend the image, not its gradients: the result then does not depend on batch padding.
    x = F.pad(x, (r + 1,) * 4, mode='replicate')
    sobel = x.new_tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]) / 8
    gx, gy = F.conv2d(x, torch.stack((sobel, sobel.t()))[:, None]).chunk(2, 1)
    t = torch.arange(-r, r + 1, device=x.device, dtype=x.dtype)
    k = torch.exp(-t ** 2 / (2 * sigma ** 2))
    k = (k / k.sum()).expand(2, 1, -1)
    tensor = torch.cat((gx * gx - gy * gy, 2 * gx * gy), 1)
    tensor = F.conv2d(F.conv2d(tensor, k[:, :, None, :], groups=2), k[:, :, :, None], groups=2)
    across = torch.atan2(tensor[:, 1:], tensor[:, :1]) / 2
    return -across.sin(), across.cos()


def pen_npr(x, x_lens=None):
    """Next pixel + previous pixel along the stroke - 2 * this pixel, for x of shape B,1,H,W.

    A step reaches the next row or column. The direction is not differentiated, so the generator can
    only lower the map by evening out the ink. x_lens: valid widths. Padding is dark while paper is
    bright, so the last valid column is repeated first and invalid columns of the map are zero.
    """
    B, C, H, W = x.shape
    if C != 1:
        raise ValueError("pen_npr needs a grayscale image")
    cols = torch.arange(W, device=x.device)
    valid = None
    if x_lens is not None:
        last = x_lens.to(x.device).long().clamp(1, W)[:, None] - 1
        valid = (cols <= last)[:, None, None, :]
        x = x.gather(3, torch.minimum(cols.expand(B, W), last)[:, None, None, :].expand(B, C, H, W))
    dx, dy = (d[:, 0] for d in pen_direction(x))
    scale = torch.maximum(dx.abs(), dy.abs())
    dx, dy = dx / scale, dy / scale
    rows = torch.arange(H, device=x.device)[:, None]

    def neighbour(sign):
        grid = torch.stack(((2 * (cols + sign * dx) + 1) / W - 1, (2 * (rows + sign * dy) + 1) / H - 1), -1)
        return F.grid_sample(x, grid, padding_mode='border', align_corners=False)

    out = neighbour(1) + neighbour(-1) - 2 * x
    return out if valid is None else out * valid
