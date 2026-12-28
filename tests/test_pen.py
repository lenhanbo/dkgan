import math
import unittest

import torch
import torch.nn.functional as F

from lib.utils import yaml2config
from networks.BigGAN_networks import Discriminator
from networks.pen import pen_direction, pen_npr


def stroke(angle, size=32, stripes=0.):
    """Dark soft stroke through the center on bright paper; stripes lighten every other row."""
    y, x = torch.meshgrid(torch.arange(size) - 15.5, torch.arange(size) - 15.5, indexing='ij')
    distance = x * math.sin(angle) - y * math.cos(angle)
    ink = torch.sigmoid(2 * (2.5 - distance.abs()))
    ink[::2] *= 1 - stripes
    return (1 - 2 * ink)[None, None]


class PenTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(5)

    def discriminator(self, pen_npr):
        options = yaml2config('configs/higan_basis.yml').DiscModel
        options.pen_npr, options.D_ch = pen_npr, 8
        return Discriminator(**options).eval()

    def test_direction_follows_the_stroke(self):
        for degrees in range(0, 180, 15):
            angle = math.radians(degrees)
            dx, dy = pen_direction(stroke(angle))
            agreement = (dx * math.cos(angle) + dy * math.sin(angle)).abs()[..., 8:24, 8:24]
            self.assertGreater(agreement.min().item(), .99, degrees)

    def test_only_uneven_ink_lights_up(self):
        for degrees in (45, 70, 90, 110, 135):
            clean, striped = (pen_npr(stroke(math.radians(degrees), stripes=s)).abs()[..., 6:26, 6:26].mean()
                              for s in (0., .4))
            self.assertGreater(striped.item(), 5 * clean.item(), degrees)

    def test_independent_of_batch_padding(self):
        words = torch.rand(2, 1, 32, 48) * 2 - 1
        lens = torch.tensor([48, 32])
        words[1, ..., 32:] = -1
        padded = pen_npr(F.pad(words, (0, 40), value=-1.), lens)
        torch.testing.assert_close(padded[..., :48], pen_npr(words, lens), atol=1e-4, rtol=0)
        torch.testing.assert_close(padded[1:, ..., :32], pen_npr(words[1:, ..., :32]), atol=1e-4, rtol=0)
        self.assertEqual(padded[1, ..., 32:].abs().max().item(), 0)

    def test_blank_paper_and_gradient(self):
        blank = torch.ones(1, 1, 32, 32, requires_grad=True)
        out = pen_npr(blank)
        self.assertLess(out.abs().max().item(), 1e-5)
        out.pow(2).sum().backward()
        self.assertTrue(torch.isfinite(blank.grad).all())
        image = stroke(math.pi / 2, stripes=.4).requires_grad_()
        before = pen_npr(image).pow(2).sum()
        before.backward()
        self.assertLess(pen_npr(image.detach() - .01 * image.grad).pow(2).sum().item(), before.item())

    def test_old_checkpoint_keeps_its_scores(self):
        old, new = self.discriminator(False), self.discriminator(True)
        self.assertEqual(list(old.state_dict()), list(new.state_dict()))
        state = {k: v.clone() for k, v in old.state_dict().items()}
        new.load_state_dict(state)
        self.assertEqual(state['blocks.0.0.conv1.weight'].size(1), 1)
        images = torch.rand(2, 1, 32, 64) * 2 - 1
        args = torch.tensor([64, 48]), torch.tensor([4, 3])
        torch.testing.assert_close(new(images, *args), old(images, *args))
        new.load_state_dict(new.state_dict())

    def test_map_reaches_the_score(self):
        d = self.discriminator(True)
        images = (torch.rand(2, 1, 32, 64) * 2 - 1).requires_grad_()
        d(images, torch.tensor([64, 48]), torch.tensor([4, 3])).sum().backward()
        self.assertGreater(d.blocks[0][0].conv1.weight.grad[:, 1].abs().sum().item(), 0)
        self.assertGreater(images.grad.abs().sum().item(), 0)


if __name__ == '__main__':
    unittest.main()
