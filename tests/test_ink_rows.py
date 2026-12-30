"""Row ink loss: how far the ink of the rewritten word must move up or down. No data or checkpoint needed."""
import unittest

import numpy as np
import torch
from scipy.stats import wasserstein_distance

from networks.reconstruction import ink_row_loss, ink_rows


def word(top, bottom, width=32, height=32, ink=-1.):
    """White paper (1) with a block of ink between two rows."""
    image = torch.ones(1, 1, height, width)
    image[..., top:bottom, 4:-4] = ink
    return image


class InkRowTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(3)
        torch.set_num_threads(2)

    def test_example_with_five_rows(self):
        def columns(counts):
            image = torch.ones(1, 1, 5, 16)
            for row, count in enumerate(counts):
                image[..., row, :count] = -1
            return image
        real, small = columns([12, 12, 12, 12, 12]), columns([0, 9, 12, 9, 0])
        width = torch.tensor([16])
        torch.testing.assert_close(ink_rows(real, width), torch.full((1, 5), .2))
        torch.testing.assert_close(ink_rows(small, width), torch.tensor([[0, .3, .4, .3, 0]]))
        self.assertAlmostEqual(ink_row_loss(small, real, width).item(), 0.6, places=5)

    def test_matches_scipy(self):
        pred, target = torch.rand(4, 1, 32, 64) * 2 - 1, torch.rand(4, 1, 32, 64) * 2 - 1
        widths = torch.tensor([16, 64, 32, 48])
        rows, expected = np.arange(32), []
        for i, width in enumerate(widths.tolist()):
            ink = [((1 - x[i, 0, :, :width].double().numpy()) / 2) for x in (pred, target)]
            p, q = (np.where(v < 0.15, 0, v).sum(1) for v in ink)
            expected.append(wasserstein_distance(rows, rows, p, q))
        self.assertAlmostEqual(ink_row_loss(pred, target, widths).item(), np.mean(expected), places=4)

    def test_moving_a_word_costs_its_distance_and_darkness_costs_nothing(self):
        width = torch.tensor([32])
        self.assertAlmostEqual(ink_row_loss(word(10, 20), word(13, 23), width).item(), 3, places=4)
        self.assertAlmostEqual(ink_row_loss(word(10, 20, ink=0.), word(10, 20), width).item(), 0, places=5)

    def test_smaller_words_cost_more(self):
        width, full = torch.tensor([32]), word(0, 32)
        costs = [ink_row_loss(word(k, 32 - k), full, width).item() for k in (0, 2, 4, 8)]
        self.assertEqual(costs, sorted(costs))
        self.assertAlmostEqual(costs[0], 0, places=5)
        self.assertGreater(costs[1], 0.5)

    def test_batch_padding_and_grey_paper_do_not_count(self):
        # The loader fills short words with -1, the value of black ink.
        real = torch.cat((word(0, 32), word(0, 32)))
        pred = torch.cat((word(8, 24), word(8, 24)))
        widths = torch.tensor([16, 32])
        for image in (real, pred):
            image[0, ..., 16:] = -1
        pred.requires_grad_()
        alone = ink_row_loss(pred[:1, ..., :16], real[:1, ..., :16], widths[:1])
        torch.testing.assert_close(ink_row_loss(pred[:1], real[:1], widths[:1]), alone)
        ink_row_loss(pred, real, widths).backward()
        self.assertEqual(pred.grad[0, ..., 16:].count_nonzero().item(), 0)
        self.assertGreater(pred.grad[0, ..., :16].abs().sum().item(), 0)
        grey = torch.where(real == 1, 0.8, real)
        torch.testing.assert_close(ink_rows(grey, widths), ink_rows(real, widths))

    def test_gradient_spreads_the_ink_and_leaves_the_target_alone(self):
        real = word(0, 32).requires_grad_()
        pred = torch.full((1, 1, 32, 32), 0.5)
        pred[..., 10:22, :] = -0.5
        pred.requires_grad_()
        loss = ink_row_loss(pred, real, torch.tensor([32]))
        loss.backward()
        self.assertIsNone(real.grad)
        # A step against the gradient makes the outer rows darker and the middle lighter.
        self.assertGreater(pred.grad[..., 0, :].min().item(), 0)
        self.assertLess(pred.grad[..., 16, :].max().item(), 0)
        after = ink_row_loss((pred - pred.grad).detach(), real, torch.tensor([32]))
        self.assertLess(after.item(), loss.item())

    def test_empty_word_is_finite(self):
        blank = torch.ones(1, 1, 32, 32, requires_grad=True)
        loss = ink_row_loss(blank, word(0, 32), torch.tensor([32]))
        loss.backward()
        self.assertTrue(torch.isfinite(loss) and torch.isfinite(blank.grad).all())


if __name__ == '__main__':
    unittest.main()
