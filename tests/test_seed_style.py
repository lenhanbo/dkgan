"""The writer style chooses the letter patterns of the first generator layer. No data or checkpoint needed."""
import copy
import os
import tempfile
import unittest

import torch
from lib.utils import yaml2config
from networks.BigGAN_networks import Generator, normalize_2nd_moment
from networks.local_style import configure_basis_checkpoint
from networks.model import ramped_share
from tests import test_generator_padding


def generator(**changes):
    options = yaml2config('configs/higan_basis.yml').GenModel
    options.update({'seed_from_style': True, **changes})  # off in the config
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
    def test_seed_is_patterns_times_normalized_choice(self):
        g = generator().eval()
        seed = self.seed(g, self.noise, self.style)
        patterns = g.linear.W_().view(-1, 81, 32)
        choice = g.seed_style(self.style)
        choice = choice / choice.square().mean(1, keepdim=True).sqrt()
        mix = 0.8 ** 0.5 * choice + 0.2 ** 0.5 * self.noise
        mix = mix / mix.square().mean(1, keepdim=True).sqrt()
        for word in range(2):
            for k, letter in enumerate(self.letters[word] - 1):  # label 0 is the CTC blank
                torch.testing.assert_close(seed[word, k], patterns[:, letter] @ mix[word] + g.linear.bias,
                                           atol=1e-6, rtol=1e-4)

    @torch.no_grad()
    def test_noise_share_does_not_depend_on_the_size_of_the_style(self):
        g = generator().eval()
        small, large = (self.seed(g, self.noise, size * self.style) for size in (0.1, 100.))
        torch.testing.assert_close(small, large, atol=1e-5, rtol=1e-3)

    @torch.no_grad()
    def test_share_moves_the_seed_from_noise_to_style(self):
        g = generator().eval()
        g.set_seed_share(0.)
        torch.testing.assert_close(self.seed(g, self.noise, self.style), self.seed(g, self.noise, self.style.flip(0)))
        g.set_seed_share(1.)
        torch.testing.assert_close(self.seed(g, self.noise, self.style), self.seed(g, self.noise.flip(0), self.style))

    def test_ramp(self):
        shares = [ramped_share(epoch, 3, 0.8) for epoch in range(1, 7)]
        for got, want in zip(shares, (0, .8 / 3, 1.6 / 3, .8, .8, .8)):
            self.assertAlmostEqual(got, want)
        self.assertEqual(ramped_share(1, 0, 0.8), 0.8)

    @torch.no_grad()
    def test_every_mix_has_full_size(self):
        mix = normalize_2nd_moment(torch.randn(50, 32) * torch.logspace(-2, 3, 50)[:, None])
        torch.testing.assert_close(mix.square().mean(1), torch.ones(50), atol=1e-2, rtol=0)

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
        self.assertGreater(by_style.item(), 1.4 * by_noise.item())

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

    def test_checkpoint_restores_switch_and_share(self):
        for on in (True, False):
            trained = generator(seed_from_style=on, seed_style_share=0.3)
            cfg = yaml2config('configs/higan_basis.yml')
            with tempfile.TemporaryDirectory() as folder:
                path = os.path.join(folder, 'best.pth')
                torch.save({'Generator': trained.state_dict()}, path)
                configure_basis_checkpoint(cfg, path)
            self.assertIs(cfg.GenModel.seed_from_style, on)
            loaded = Generator(**cfg.GenModel)
            loaded.load_state_dict(copy.deepcopy(trained.state_dict()))
            if on:
                self.assertAlmostEqual(loaded.seed_share.item(), 0.3, places=6)

    def test_wrong_settings(self):
        with self.assertRaises(ValueError):
            generator(seed_style_share=1.2)
        with self.assertRaises(ValueError):
            generator(one_hot_k=2)


if __name__ == '__main__':
    unittest.main()
