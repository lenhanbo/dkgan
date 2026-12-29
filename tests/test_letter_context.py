import copy
import tempfile
import unittest
from pathlib import Path

import torch
from torch.nn import functional as F

from lib.utils import yaml2config
from networks.BigGAN_networks import Generator
from networks.letter_context import LetterContext
from networks.local_style import configure_basis_checkpoint


def generator(letter_context, trained=False):
    options = yaml2config('configs/higan_basis.yml').GenModel
    options.letter_context = letter_context
    torch.manual_seed(7)
    g = Generator(**options)
    if trained:
        with torch.no_grad():
            g.letter_context.out.weight.normal_(0, .02)
            g.letter_context.out.bias.normal_(0, .02)
    return g


class LetterContextTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(3)
        torch.set_num_threads(2)
        self.z, self.y = torch.randn(3, 128), torch.randint(1, 81, (3, 6))
        self.n = torch.tensor([4, 1, 6])

    def test_untrained_module_changes_nothing(self):
        off, on = generator(False), generator(True)
        for name, value in off.state_dict().items():
            torch.testing.assert_close(on.state_dict()[name], value, rtol=0, atol=0)
        torch.testing.assert_close(on(self.z, self.y, self.n), off(self.z, self.y, self.n), rtol=0, atol=0)

    @torch.no_grad()
    def test_only_direct_neighbors_and_their_order_count(self):
        context = LetterContext(81, 32)
        context.out.weight.normal_()
        word, n = torch.tensor([[5, 9, 20, 31, 40]]), torch.tensor([5])
        base = context(word, n)
        changed = word.clone()
        changed[0, 1] = 60
        difference = (context(changed, n) - base).abs().amax(-1)[0]
        self.assertTrue((difference[:3] > 0).all())
        self.assertEqual(difference[3:].max().item(), 0)
        swapped = context(torch.tensor([[20, 9, 5]]), torch.tensor([3]))[0, 1]
        self.assertGreater((swapped - context(torch.tensor([[5, 9, 20]]), torch.tensor([3]))[0, 1]).abs().max().item(), 0)

    def test_padding_and_gradients(self):
        g = generator(True, trained=True)
        longer = copy.deepcopy(g)
        a = g(self.z, self.y, self.n)
        # Whatever is written behind the word must not reach its last letter.
        b = longer(self.z, F.pad(self.y, (0, 4), value=33), self.n)
        torch.testing.assert_close(a, b[..., :96], atol=3e-5, rtol=3e-5)
        self.assertTrue((b[..., 96:] == -1).all())
        a.square().mean().backward()
        for name, p in g.letter_context.named_parameters():
            self.assertTrue(torch.isfinite(p.grad).all(), name)
            self.assertGreater(p.grad.norm().item(), 0, name)
        g.eval()
        with torch.no_grad():
            full = g(self.z, self.y, self.n)
            for i, n in enumerate(self.n.tolist()):
                alone = g(self.z[i:i+1], self.y[i:i+1, :n], self.n[i:i+1])
                torch.testing.assert_close(alone, full[i:i+1, ..., :16 * n], atol=2e-5, rtol=2e-5)

    def test_checkpoint_decides_the_switch(self):
        with tempfile.TemporaryDirectory() as folder:
            for trained in (False, True):
                path = Path(folder) / f'{trained}.pth'
                torch.save({'Generator': generator(trained).state_dict()}, path)
                cfg = yaml2config('configs/higan_basis.yml')
                configure_basis_checkpoint(cfg, path)
                self.assertIs(cfg.GenModel.letter_context, trained)
                Generator(**cfg.GenModel).load_state_dict(torch.load(path, weights_only=True)['Generator'])


if __name__ == '__main__':
    unittest.main()
