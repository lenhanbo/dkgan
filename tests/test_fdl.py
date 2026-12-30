"""Frequency distribution loss on the picture. No data or checkpoint needed."""
import unittest

import torch
from torch.nn import functional as F

from networks.fdl import ImageFDL


def official(x, y, rand, phase_weight=1.0):
    """FDL_loss.forward of github.com/eezkni/FDL for one feature map, here the picture."""
    def forward_once(x, y):
        projx, projy = (F.conv2d(v, rand, stride=1) for v in (x, y))
        projx, _ = torch.sort(projx.reshape(projx.shape[0], projx.shape[1], -1), dim=-1)
        projy, _ = torch.sort(projy.reshape(projy.shape[0], projy.shape[1], -1), dim=-1)
        return torch.abs(projx - projy).mean([1, 2])
    fft_x, fft_y = (torch.fft.fftn(v, dim=(-2, -1)) for v in (x, y))
    score = forward_once(torch.abs(fft_x), torch.abs(fft_y))
    return (score + forward_once(torch.angle(fft_x), torch.angle(fft_y)) * phase_weight).mean()


class ImageFDLTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(4)
        torch.set_num_threads(2)
        self.loss = ImageFDL(num_proj=32)

    def test_matches_the_official_steps(self):
        x, y = torch.rand(3, 1, 32, 48) * 2 - 1, torch.rand(3, 1, 32, 48) * 2 - 1
        torch.testing.assert_close(self.loss(x, y, torch.tensor([48] * 3)), official(x, y, self.loss.rand))
        self.assertEqual(self.loss(x, x, torch.tensor([48] * 3)).item(), 0)

    def test_mixed_widths_equal_single_words_and_ignore_padding(self):
        widths = torch.tensor([16, 48, 16, 32])
        x, y = torch.rand(4, 1, 32, 48) * 2 - 1, torch.rand(4, 1, 32, 48) * 2 - 1
        for i, width in enumerate(widths.tolist()):
            x[i, ..., width:] = y[i, ..., width:] = -1  # padding of the loader
        alone = torch.stack([self.loss(x[i:i + 1, ..., :w], y[i:i + 1, ..., :w], widths[i:i + 1])
                             for i, w in enumerate(widths.tolist())]).mean()
        torch.testing.assert_close(self.loss(x, y, widths), alone)
        x[0, ..., 16:] = 5
        x.requires_grad_(), y.requires_grad_()
        loss = self.loss(x, y, widths)
        torch.testing.assert_close(loss, alone)
        loss.backward()
        self.assertIsNone(y.grad)
        self.assertEqual(x.grad[0, ..., 16:].count_nonzero().item(), 0)
        self.assertTrue((x.grad.flatten(1).abs().sum(1) > 0).all())

    def test_blank_word_has_a_finite_gradient(self):
        # The angle of a zero frequency has no direction; it must not break training.
        blank = torch.ones(1, 1, 32, 32, requires_grad=True)
        self.loss(blank, torch.rand(1, 1, 32, 32), torch.tensor([32])).backward()
        self.assertTrue(torch.isfinite(blank.grad).all())

    def test_projections_are_fixed_and_do_not_use_the_random_state(self):
        torch.manual_seed(9)
        expected = torch.rand(3)
        torch.manual_seed(9)
        again = ImageFDL(num_proj=32)
        torch.testing.assert_close(torch.rand(3), expected)
        torch.testing.assert_close(again.rand, self.loss.rand)


if __name__ == '__main__':
    unittest.main()
