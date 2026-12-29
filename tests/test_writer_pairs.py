"""Writer InfoNCE between different words by one writer, on real words (W) and generated words (G)."""
import unittest

import torch
from torch.nn import functional as F

from lib.pairs import WriterPairs
from networks.module import WriterIdentifier
from networks.reconstruction import other_word_nce, real_word_nce, word_features, writer_nce


class Words(list):
    def __init__(self, words):
        self.wids = [w for w, _ in words]
        text = ''.join(t for _, t in words)
        self.lbs = list(map(ord, text))
        self.lb_lens = [len(t) for _, t in words]
        self.lb_seek_idxs = [sum(self.lb_lens[:i]) for i in range(len(words))]
        # The grey level tells which word an image is.
        super().__init__((torch.full((1, 32, 16 * len(t)), i / 100), [1] * len(t), w)
                         for i, (w, t) in enumerate(words))


class WriterPairTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(5)
        torch.set_num_threads(2)

    def test_partner_is_another_clear_word_by_the_same_writer(self):
        words = [(0, 'house'), (0, 'House'), (0, 'garden'), (0, ','), (0, 'of'), (0, '"--'), (1, 'tree'), (1, 'the')]
        pairs = WriterPairs(Words(words))
        seen = {i: {pairs.partner(i) for _ in range(60)} for i in range(len(words))}
        self.assertEqual(seen, {0: {2}, 1: {2}, 2: {0, 1}, 3: {0, 1, 2}, 4: {0, 1, 2}, 5: {0, 1, 2}, 6: {7}, 7: {6}})
        with self.assertRaises(ValueError):
            WriterPairs(Words([(0, 'house'), (0, 'HOUSE'), (0, ',')]))

    def test_batch_keeps_the_pairs_together(self):
        pairs = WriterPairs(Words([(0, 'house'), (0, 'garden'), (1, 'tree'), (1, 'the')]))
        images, widths, labels, lengths, writers, others, other_widths = WriterPairs.collect_fn(
            [pairs[i] for i in (2, 0, 3)])
        self.assertEqual(writers.tolist(), [1, 0, 1])
        self.assertEqual(widths.tolist(), [64, 80, 48])
        self.assertEqual(other_widths.tolist(), [48, 96, 64])
        torch.testing.assert_close(others[:, 0, 0, 0], torch.tensor([.03, .01, .02]))
        self.assertTrue((others[0, ..., 48:] == -1).all())

    def test_keep_and_detach(self):
        x, y = torch.randn(4, 6, requires_grad=True), torch.randn(4, 6, requires_grad=True)
        ids, keep = torch.tensor([1, 2, 3, 3]), torch.tensor([True, False, True, False])
        loss = writer_nce(x, y, ids, .5, keep, detach=False)
        logits = F.normalize(x, dim=1) @ F.normalize(y, dim=1).T / .5
        expected = (F.cross_entropy(logits[:1], torch.tensor([0]))
                    + F.cross_entropy(logits[2:3, :3], torch.tensor([2]))) / 2
        torch.testing.assert_close(loss, expected)
        loss.backward()
        self.assertGreater(y.grad.abs().sum().item(), 0)
        self.assertEqual(x.grad[1].abs().sum().item(), 0)
        none = writer_nce(x, y, ids, .5, torch.zeros(4, dtype=torch.bool))
        self.assertEqual(none.item(), 0)
        none.backward()

    def test_real_words_train_w(self):
        w = WriterIdentifier(norm='bn')
        words = (torch.randn(3, 1, 32, 48), torch.tensor([48, 32, 48]))
        others = (torch.randn(3, 1, 32, 80), torch.tensor([64, 80, 48]))
        loss, features = real_word_nce(w, words, others, torch.tensor([0, 1, 2]), .1,
                                       torch.tensor([True, True, True]))
        self.assertEqual(len(features), 3)
        self.assertEqual(len(w.linear_wid(features)), 3)
        loss.backward()
        used = [p.grad.abs().sum().item() for n, p in w.named_parameters() if not n.startswith('linear_wid')]
        self.assertTrue(all(g > 0 for g in used))

    def test_generated_words_are_pulled_to_the_unseen_word(self):
        w = WriterIdentifier(norm='bn').requires_grad_(False)
        stats = [v.clone() for v in w.buffers()]
        others = (torch.randn(3, 1, 32, 80, requires_grad=True), torch.tensor([48, 80, 64]))
        new = (torch.randn(3, 1, 32, 64, requires_grad=True), torch.tensor([64, 48, 32]))
        rewritten = (torch.randn(3, 1, 32, 48, requires_grad=True), torch.tensor([16, 48, 48]))
        ids = torch.tensor([0, 1, 2])
        loss = other_word_nce(w, others, [new, rewritten], ids, .1, 48)
        w.eval()
        with torch.no_grad():
            def embed(images, widths):
                return torch.cat([w.writer_features(images[i:i + 1, ..., :n], widths[i:i + 1])
                                  for i, n in enumerate(widths.tolist())])
            expected = (writer_nce(embed(*new), embed(*others), ids, .1, torch.tensor([True, True, False]))
                        + writer_nce(embed(*rewritten), embed(*others), ids, .1, torch.tensor([False, True, True]))) / 2
            for got, words in zip(word_features(w, others, new), (others, new)):
                torch.testing.assert_close(got, embed(*words))
        w.train()
        torch.testing.assert_close(loss, expected)
        loss.backward()
        self.assertEqual(others[0].grad.count_nonzero().item(), 0)
        for images, widths in (new, rewritten):
            for grad, n in zip(images.grad, widths.tolist()):
                self.assertEqual(grad[..., n:].count_nonzero().item(), 0)
                (self.assertGreater if n >= 48 else self.assertEqual)(grad.abs().sum().item(), 0)
        for before, after in zip(stats, w.buffers()):
            torch.testing.assert_close(before, after)


if __name__ == '__main__':
    unittest.main()
