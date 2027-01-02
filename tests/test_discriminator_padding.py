"""D must score a word as if it were alone: the padding of the batch has no meaning."""
import unittest

import torch
import torch.nn.functional as F
import yaml

from networks.BigGAN_networks import Discriminator

CHAR = 16


class DiscriminatorPaddingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        torch.set_num_threads(2)
        with open('configs/higan_basis.yml', encoding='utf-8') as stream:
            self.options = yaml.safe_load(stream)['DiscModel']
        self.letters = torch.tensor([1, 3, 7])
        self.words = [torch.rand(1, 1, 32, n * CHAR) * 2 - 1 for n in self.letters.tolist()]

    def build(self, **changes):
        torch.manual_seed(11)
        return Discriminator(**{**self.options, **changes})

    def batch(self, width, fill=-1.):
        return torch.cat([F.pad(x, (0, width * CHAR - x.size(-1)), value=fill) for x in self.words])

    def alone(self, d):
        return torch.cat([d(x, n[None] * CHAR, n[None]) for x, n in zip(self.words, self.letters)])

    def test_same_score_alone_and_in_any_batch(self):
        for pen in (True, False):
            d = self.build(pen_npr=pen).double().eval()
            self.words = [x.double() for x in self.words]
            with torch.no_grad():
                expected = self.alone(d)
                for width, fill in ((7, -1.), (8, -1.), (12, -1.), (12, 1.), (12, .3)):
                    got = d(self.batch(width, fill), self.letters * CHAR, self.letters)
                    torch.testing.assert_close(got, expected, rtol=1e-9, atol=1e-9)

    def test_padding_gets_no_gradient_and_every_letter_does(self):
        d = self.build()
        images = self.batch(9).requires_grad_()
        d(images, self.letters * CHAR, self.letters).sum().backward()
        for grad, n in zip(images.grad, self.letters.tolist()):
            self.assertEqual(grad[..., n * CHAR:].count_nonzero().item(), 0)
            self.assertTrue((grad[..., :n * CHAR].abs().sum((0, 1)) > 0).all())

    def test_old_behaviour_stays_available(self):
        # Runs up to word_cbn have no mask_padding in their config: same weights, the padding leaks in.
        options = {k: v for k, v in self.options.items() if k != 'mask_padding'}
        torch.manual_seed(11)
        old, new = Discriminator(**options).eval(), self.build().eval()
        self.assertFalse(old.mask_padding)
        new.load_state_dict(old.state_dict())
        old.eval(), new.eval()
        with torch.no_grad():
            # The widest word has no padding: both agree. The others do not.
            a, b = (d(self.batch(7), self.letters * CHAR, self.letters) for d in (old, new))
            torch.testing.assert_close(a[2], b[2])
            self.assertGreater((a[:2] - b[:2]).abs().min().item(), 1e-4)


if __name__ == '__main__':
    unittest.main()
