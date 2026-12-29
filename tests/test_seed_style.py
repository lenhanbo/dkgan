"""The writer style mixes the letter patterns of the first generator layer. No data or checkpoint needed."""
import copy
import os
import tempfile
import unittest

import torch
from lib.utils import yaml2config
from networks.BigGAN_networks import Generator
from networks.local_style import configure_basis_checkpoint
from tests import test_generator_padding


def generator(**changes):
    options = yaml2config('configs/higan_basis.yml').GenModel
    options.update(changes)
    return Generator(**options)


class SeedStyleTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(5)
        torch.set_num_threads(2)
        self.noise, self.style = torch.randn(2, 32), torch.randn(2, 96)
        self.letters, self.lengths = torch.tensor([[3, 7, 3], [3, 7, 9]]), torch.tensor([3, 3])

    def seed(self, g, noise, style):
        """Output of the first layer: (word, letter, features)."""
        out = {}
        hook = g.linear.register_forward_hook(lambda _, args, value: out.update(seed=value))
        g(torch.cat((noise, style), 1), self.letters, self.lengths)
        hook.remove()
        return out['seed']

    @torch.no_grad()
    def test_seed_is_patterns_times_style_plus_small_noise(self):
        g = generator().eval()
        seed = self.seed(g, self.noise, self.style)
        patterns = g.linear.W_().view(-1, 81, 32)
        mix = g.seed_style(self.style)
        for word in range(2):
            for k, letter in enumerate(self.letters[word] - 1):  # label 0 is the CTC blank
                expected = patterns[:, letter] @ mix[word] + 0.1 * patterns[:, letter] @ self.noise[word]
                torch.testing.assert_close(seed[word, k], expected + g.linear.bias, atol=1e-6, rtol=1e-4)

    @torch.no_grad()
    def test_zero_noise_keeps_the_letters_apart(self):
        zero = torch.zeros_like(self.noise)
        new, old = (self.seed(generator(seed_from_style=on).eval(), zero, self.style) for on in (True, False))
        self.assertGreater((new[0, 0] - new[0, 1]).abs().max().item(), 1e-3)
        torch.testing.assert_close(old[0, 0], old[0, 1])

    @torch.no_grad()
    def test_style_changes_the_seed_more_than_noise(self):
        g = generator().eval()
        base = self.seed(g, self.noise, self.style)
        by_noise = (self.seed(g, self.noise.flip(0), self.style) - base)[:, :2].norm()
        by_style = (self.seed(g, self.noise, self.style.flip(0)) - base)[:, :2].norm()
        self.assertGreater(by_noise.item(), 0)
        self.assertGreater(by_style.item(), 3 * by_noise.item())

    def test_padding_and_gradients(self):
        g = generator()
        with torch.no_grad():
            for name, module in g.named_modules():
                if name.endswith('.spatial_gate'):
                    module.weight.normal_(0, 0.02)
        test_generator_padding.PaddingTests._run_case(self, False, basis_count=7, model=g)
        self.assertGreater(g.seed_style.weight.grad.norm().item(), 0)

    def test_switch_keeps_the_other_weights_and_random_state(self):
        torch.manual_seed(9)
        old, after_old = generator(seed_from_style=False), torch.rand(1)
        torch.manual_seed(9)
        new, after_new = generator(), torch.rand(1)
        self.assertEqual(set(new.state_dict()) - set(old.state_dict()),
                         {k for k in new.state_dict() if k.startswith('seed_')})
        for key, value in old.state_dict().items():
            torch.testing.assert_close(new.state_dict()[key], value, rtol=0, atol=0)
        torch.testing.assert_close(after_old, after_new, rtol=0, atol=0)

    def test_checkpoint_restores_switch_and_noise_size(self):
        for on in (True, False):
            trained = generator(seed_from_style=on, seed_noise=0.3)
            cfg = yaml2config('configs/higan_basis.yml')
            with tempfile.TemporaryDirectory() as folder:
                path = os.path.join(folder, 'best.pth')
                torch.save({'Generator': trained.state_dict()}, path)
                configure_basis_checkpoint(cfg, path)
            self.assertIs(cfg.GenModel.seed_from_style, on)
            loaded = Generator(**cfg.GenModel)
            loaded.load_state_dict(copy.deepcopy(trained.state_dict()))
            if on:
                self.assertAlmostEqual(loaded.seed_noise.item(), 0.3, places=6)

    def test_wrong_settings(self):
        with self.assertRaises(ValueError):
            generator(seed_noise=-1.)
        with self.assertRaises(ValueError):
            generator(one_hot_k=2)


if __name__ == '__main__':
    unittest.main()
