"""Rewritten words shown to D, the recognizer and the writer classifier. No data or checkpoint needed."""
import unittest

import torch
import torch.nn.functional as F
import yaml
from munch import munchify
from torch.nn import CTCLoss

from networks.BigGAN_networks import Discriminator
from networks.module import Recognizer, WriterIdentifier
from networks.utils import cat_words

CHAR = 16


class RecToCriticsTests(unittest.TestCase):
    """A batch of wide dictionary words followed by narrow rewritten ones must be judged as the parts are."""
    def setUp(self):
        torch.manual_seed(5)
        torch.set_num_threads(2)
        with open('configs/higan_basis.yml', encoding='utf-8') as stream:
            self.cfg = munchify(yaml.safe_load(stream))
        self.wide, self.narrow = torch.rand(3, 1, 32, 8 * CHAR) * 2 - 1, torch.rand(3, 1, 32, 4 * CHAR) * 2 - 1
        self.lens = torch.tensor([8, 6, 7]), torch.tensor([4, 2, 3])
        # The generator leaves -1 behind the last letter.
        for images, lens in zip((self.wide, self.narrow), self.lens):
            for image, n in zip(images, lens.tolist()):
                image[..., n * CHAR:] = -1

    def test_join_keeps_every_word_and_its_gradient(self):
        wide, narrow = self.wide.requires_grad_(), self.narrow.requires_grad_()
        joined = cat_words(wide, wide, narrow)
        self.assertEqual(joined.shape, (9, 1, 32, 8 * CHAR))
        torch.testing.assert_close(joined[6:, ..., :4 * CHAR], narrow)
        self.assertTrue((joined[6:, ..., 4 * CHAR:] == -1).all())
        grads = torch.autograd.grad(joined.sum(), (wide, narrow))
        self.assertTrue((grads[0] == 2).all() and (grads[1] == 1).all())
        # Without rewritten words nothing changes.
        torch.testing.assert_close(cat_words(wide, wide), torch.cat((wide, wide)), rtol=0, atol=0)

    def test_labels_are_filled_with_zero(self):
        rows = cat_words(torch.tensor([[5, 6, 7]]), torch.tensor([[8, 9]]), value=0)
        self.assertEqual(rows.tolist(), [[5, 6, 7], [8, 9, 0]])
        self.assertEqual(rows.dtype, torch.long)

    def test_scores_do_not_depend_on_the_longer_neighbours(self):
        images, letters = cat_words(self.wide, self.narrow), torch.cat(self.lens)
        d = Discriminator(**self.cfg.DiscModel).eval()
        w = WriterIdentifier(norm='bn').eval()
        with torch.no_grad():
            torch.testing.assert_close(d(images, letters * CHAR, letters)[3:],
                                       d(self.narrow, self.lens[1] * CHAR, self.lens[1]))
            # W only leaves the padding out of its average, so the widest word needs some padding here too.
            blank = F.pad(self.narrow, (0, 4 * CHAR), value=-1.)
            torch.testing.assert_close(w(images, letters * CHAR)[3:], w(blank, self.lens[1] * CHAR))

    def test_ctc_reads_each_word_with_its_own_text(self):
        r, ctc = Recognizer(self.cfg.training.n_class, rnn_depth=0, norm='bn').eval(), CTCLoss(reduction='none')
        texts = torch.randint(1, 80, (3, 8)), torch.randint(1, 80, (3, 4)).float()  # the loader gives floats
        rows = cat_words(*[t.long() for t in texts], value=0)
        letters = torch.cat(self.lens)
        images = cat_words(self.wide, self.narrow).requires_grad_()
        read = lambda x: r(x).transpose(0, 1).log_softmax(2)
        loss = ctc(read(images), rows, letters * CHAR // 8, letters)
        parts = ctc(read(cat_words(self.narrow, torch.empty(0, 1, 32, 8 * CHAR))), texts[1].long(),
                    self.lens[1] * CHAR // 8, self.lens[1])
        torch.testing.assert_close(loss[3:], parts, rtol=1e-3, atol=1e-3)
        loss[3:].sum().backward()
        self.assertEqual(images.grad[:3].abs().sum().item(), 0)
        self.assertGreater(images.grad[3:].abs().sum().item(), 0)


if __name__ == '__main__':
    unittest.main()
