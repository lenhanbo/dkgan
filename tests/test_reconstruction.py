import itertools
import unittest

import torch
from networks.module import Recognizer, WriterIdentifier
from networks.reconstruction import ctc_weights, character_nce, reconstruction_losses


class ReconstructionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(123)
        torch.set_num_threads(2)

    def test_weights_match_exhaustive_ctc_paths(self):
        logits = torch.randn(2, 5, 3, requires_grad=True)
        labels = torch.tensor([[1, 1], [1, 2]])
        actual = ctc_weights(logits, labels)
        self.assertFalse(actual.requires_grad)
        probs = logits.detach().softmax(-1)
        for b, target in enumerate(labels.tolist()):
            expected = torch.zeros(2, 5)
            for path in itertools.product(range(3), repeat=5):
                collapsed, positions = [], []
                for t, token in enumerate(path):
                    if token:
                        if not t or token != path[t-1]:
                            collapsed.append(token)
                        positions.append((len(collapsed)-1, t))
                if collapsed == target:
                    p = probs[b, torch.arange(5), list(path)].prod()
                    for i, t in positions:
                        expected[i, t] += p
            torch.testing.assert_close(actual[b], expected / expected.sum(-1, keepdim=True))

    def test_identical_letters_are_not_negatives(self):
        x = torch.randn(3, 6, requires_grad=True)
        loss = character_nce(x, x, torch.ones(3), 0.1)
        self.assertEqual(loss.item(), 0)
        loss.backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        y = torch.eye(3)
        self.assertLess(character_nce(y, y, torch.arange(3), 0.1),
                        character_nce(y.roll(1, 0), y, torch.arange(3), 0.1))

    def test_losses_independent_padding_and_gradients(self):
        r = Recognizer(5, rnn_depth=0, norm='bn').requires_grad_(False)
        w = WriterIdentifier(norm='bn').requires_grad_(False)
        stats = [v.clone() for m in (r, w) for v in m.buffers()]
        real = torch.randn(3, 1, 32, 48, requires_grad=True)
        rec = torch.randn_like(real, requires_grad=True)
        args = (torch.tensor([16, 48, 16]), torch.tensor([[1, 0, 0], [2, 2, 3], [4, 0, 0]]),
                torch.tensor([1, 3, 1]), 16)
        both = reconstruction_losses(real, rec, *args, recognizer=r, writer=w)
        padded = rec.detach().clone()
        padded[0, ..., 16:] = 100
        for key, options in [('siamese', dict(writer=w)), ('ctc_contrast', dict(recognizer=r))]:
            single = reconstruction_losses(real, padded, *args, **options)
            self.assertEqual(list(single), [key])
            torch.testing.assert_close(single[key], both[key])
            grad, ref_grad = torch.autograd.grad(both[key], (rec, real), allow_unused=True, retain_graph=True)
            self.assertIsNone(ref_grad)
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(grad.abs().sum().item(), 0)
            self.assertEqual(grad[0, ..., 16:].count_nonzero().item(), 0)
        self.assertTrue(w.training and r.training)
        for before, after in zip(stats, (v for m in (r, w) for v in m.buffers())):
            torch.testing.assert_close(before, after)
