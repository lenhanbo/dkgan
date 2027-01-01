"""Conditional BatchNorm on the text of the whole word. No data or checkpoint needed."""
import copy
import os
import tempfile
import unittest

import torch
from lib.utils import yaml2config
from networks.BigGAN_networks import Generator
from networks.local_style import configure_basis_checkpoint
from networks.utils import make_one_hot
from networks.word_text import WordScale
from tests import test_generator_padding


def generator(**changes):
    options = yaml2config('configs/higan_basis.yml').GenModel
    options.update({'word_cbn_blocks': 2, **changes})
    return Generator(**options)


def as_if_trained(g):
    """The new layers start at zero, where padding mistakes would not show."""
    with torch.no_grad():
        for name, module in g.named_modules():
            if isinstance(module, WordScale):
                module.scale.weight.normal_(0, 0.05)
                module.scale.bias.normal_(0, 0.05)
            elif name.endswith('.spatial_gate'):
                module.weight.normal_(0, 0.02)
    return g


class WordTextTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        torch.set_num_threads(2)
        self.z = torch.randn(2, 128)
        self.letters = torch.randint(1, 79, (2, 16))
        self.lengths = torch.tensor([16, 16])

    def test_starts_as_the_generator_without_it(self):
        torch.manual_seed(9)
        old, after_old = generator(word_cbn_blocks=0), torch.rand(1)
        torch.manual_seed(9)
        new, after_new = generator(), torch.rand(1)
        torch.testing.assert_close(after_old, after_new, rtol=0, atol=0)
        added = set(new.state_dict()) - set(old.state_dict())
        self.assertTrue(added and all('word' in key for key in added))
        for key, value in old.state_dict().items():
            torch.testing.assert_close(new.state_dict()[key], value, rtol=0, atol=0)
        with torch.no_grad():
            torch.testing.assert_close(new(self.z, self.letters, self.lengths),
                                       old(self.z, self.letters, self.lengths), rtol=0, atol=0)

    @torch.no_grad()
    def test_first_letter_sees_the_last_one(self):
        other = self.letters.clone()
        other[:, -1] = other[:, -1] % 78 + 1
        for blocks, sees in ((0, False), (2, True)):
            g = as_if_trained(generator(word_cbn_blocks=blocks)).eval()
            change = (g(self.z, self.letters, self.lengths) - g(self.z, other, self.lengths))[..., :16].abs().max()
            self.assertEqual(change.item() > 1e-4, sees)

    @torch.no_grad()
    def test_word_vector_ignores_padding_and_has_unit_size(self):
        text = generator().word_text
        lengths = torch.tensor([3, 16])
        batch = text(make_one_hot(self.letters, lengths, 81), lengths)
        alone = text(make_one_hot(self.letters[:1, :3], lengths[:1], 81), lengths[:1])
        torch.testing.assert_close(batch[:1], alone)
        torch.testing.assert_close(batch.square().mean(1), torch.ones(2))
        self.assertGreater((batch[0] - batch[1]).abs().max().item(), 1e-2)

    @torch.no_grad()
    def test_all_letters_get_the_same_gain_and_bias(self):
        layer = WordScale(4, 8, 32)
        layer.scale.weight.normal_()
        layer.scale.bias.normal_()
        word, style = torch.randn(2, 8), torch.randn(2, 32)
        gain, bias = layer.scale(torch.cat((word, style), 1)).chunk(2, 1)
        x = torch.randn(2, 4, 3, 12)
        torch.testing.assert_close(layer(x, word, style),
                                   x * (1 + gain[:, :, None, None]) + bias[:, :, None, None])

    def test_padding_and_gradients(self):
        g = as_if_trained(generator())
        test_generator_padding.PaddingTests._run_case(self, False, basis_count=7, model=g)
        new = {name: param for name, param in g.named_parameters() if 'word' in name}
        self.assertEqual(len(new), 3 + 4 * 2)
        for name, param in new.items():
            self.assertTrue(torch.isfinite(param.grad).all(), name)
            self.assertGreater(param.grad.norm().item(), 0, name)

    def test_checkpoint_restores_the_switch(self):
        for blocks in (0, 1, 2, 3):
            trained = generator(word_cbn_blocks=blocks)
            cfg = yaml2config('configs/higan_basis.yml')
            with tempfile.TemporaryDirectory() as folder:
                path = os.path.join(folder, 'best.pth')
                torch.save({'Generator': trained.state_dict()}, path)
                configure_basis_checkpoint(cfg, path)
            self.assertEqual(cfg.GenModel.word_cbn_blocks, blocks)
            Generator(**cfg.GenModel).load_state_dict(copy.deepcopy(trained.state_dict()))

    def test_wrong_settings(self):
        for blocks in (-1, 4):
            with self.assertRaises(ValueError):
                generator(word_cbn_blocks=blocks)


if __name__ == '__main__':
    unittest.main()
