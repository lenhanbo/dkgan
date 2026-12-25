import itertools
import unittest

import torch
from networks.module import Recognizer, WriterIdentifier
from networks.reconstruction import ctc_weights, letter_cells, letter_style, writer_nce, reconstruction_losses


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

    def test_same_writers_are_not_negatives(self):
        x = torch.randn(3, 6, requires_grad=True)
        loss = writer_nce(x, x, torch.ones(3), 0.1)
        self.assertEqual(loss.item(), 0)
        loss.backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        y = torch.eye(3)
        self.assertLess(writer_nce(y, y, torch.arange(3), 0.1),
                        writer_nce(y.roll(1, 0), y, torch.arange(3), 0.1))

    def test_single_character_needs_no_negative(self):
        r = Recognizer(5, rnn_depth=0).requires_grad_(False)
        real = torch.randn(1, 1, 32, 16)
        rec = torch.randn_like(real, requires_grad=True)
        args = (torch.tensor([16]), torch.tensor([[2]]), torch.tensor([1]), 16)
        loss = reconstruction_losses(real, rec, *args, recognizer=r)['ctc_fm']
        loss.backward()
        self.assertGreater(rec.grad.abs().sum().item(), 0)
        same = reconstruction_losses(real, real, *args, recognizer=r)['ctc_fm']
        self.assertAlmostEqual(same.item(), 0, places=5)

    def test_writer_mask_and_stop_gradient(self):
        queries = torch.eye(3, requires_grad=True)
        keys = torch.eye(3, requires_grad=True)
        loss = writer_nce(queries, keys, torch.tensor([4, 4, 7]), 1.0)
        expected = torch.log1p(torch.tensor([1., 1., 2.]) / torch.e).mean()
        torch.testing.assert_close(loss, expected)
        loss.backward()
        self.assertIsNone(keys.grad)
        self.assertGreater(queries.grad.abs().sum().item(), 0)

    def test_losses_independent_padding_and_gradients(self):
        r = Recognizer(5, rnn_depth=0, norm='bn').requires_grad_(False)
        w = WriterIdentifier(norm='bn').requires_grad_(False)
        stats = [v.clone() for m in (r, w) for v in m.buffers()]
        real = torch.randn(3, 1, 32, 48, requires_grad=True)
        rec = torch.randn_like(real, requires_grad=True)
        args = (torch.tensor([16, 48, 16]), torch.tensor([[1, 0, 0], [2, 2, 3], [4, 0, 0]]),
                torch.tensor([1, 3, 1]), 16)
        ids = torch.tensor([1, 1, 2])
        both = reconstruction_losses(real, rec, *args, recognizer=r, writer=w, writer_ids=ids)
        # Only the two other-writer pairs are eligible for the third word.
        w.eval()
        with torch.no_grad():
            def embed(images):
                return torch.cat([w.writer_features(images[i:i+1, ..., :width], args[0][i:i+1])
                                  for i, width in enumerate(args[0].tolist())])
            expected = writer_nce(embed(rec), embed(real), ids, 0.1)
            torch.testing.assert_close(both['writer_nce'], expected)
        w.train()
        padded = rec.detach().clone()
        padded[0, ..., 16:] = 100
        for key, options in [('writer_nce', dict(writer=w, writer_ids=ids)), ('ctc_fm', dict(recognizer=r))]:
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

    def test_letter_cells_keep_order_and_repeats(self):
        columns = torch.arange(10.).view(1, 1, 1, 10).expand(2, 3, 2, 10)
        cells = letter_cells(columns, 5)  # h e l l o: two columns each
        self.assertEqual(cells.shape, (2, 5, 6))
        torch.testing.assert_close(cells[0, :, 0], torch.tensor([.5, 2.5, 4.5, 6.5, 8.5]))
        with self.assertRaises(ValueError):
            letter_cells(columns, 4)

    def test_letter_push_only_when_another_writer_is_closer(self):
        def unit(degrees):
            angle = torch.deg2rad(torch.tensor(degrees, dtype=torch.float))
            return torch.stack((angle.cos(), angle.sin()), -1)
        real = unit([0, 30]).requires_grad_()
        same, writers = torch.tensor([5, 5]), torch.tensor([1, 2])
        # A similar writer (30 degrees away) costs nothing while each letter is nearer its own.
        pull, push = letter_style(unit([10, 30]), real, same, writers)
        self.assertEqual(push.item(), 0)
        self.assertAlmostEqual(pull.item(), (1 - unit(10)[0].item()) / 2, places=5)
        # Now letter 0 is nearer the other writer: cos(10) - cos(20), averaged over two letters.
        generated = unit([20, 30]).requires_grad_()
        pull, push = letter_style(generated, real, same, writers)
        self.assertAlmostEqual(push.item(), (unit(10)[0] - unit(20)[0]).item() / 2, places=5)
        push.backward()
        self.assertGreater(generated.grad[0].abs().sum().item(), 0)
        self.assertEqual(generated.grad[1].abs().sum().item(), 0)
        self.assertIsNone(real.grad)
        # Another letter, or another word by the same writer, is never a reason to push.
        for labels, ids in ((torch.tensor([5, 6]), writers), (same, torch.tensor([1, 1]))):
            self.assertEqual(letter_style(unit([20, 30]), real, labels, ids)[1].item(), 0)

    def test_letter_losses_in_words(self):
        w = WriterIdentifier(norm='bn').requires_grad_(False)
        stats = [v.clone() for v in w.buffers()]
        real = torch.randn(3, 1, 32, 48)
        rec = torch.randn_like(real, requires_grad=True)
        labels = torch.tensor([[2, 0, 0], [2, 2, 3], [4, 0, 0]])
        args = (torch.tensor([16, 48, 16]), labels, torch.tensor([1, 3, 1]), 16)
        options = dict(writer=w, writer_ids=torch.tensor([1, 2, 3]))
        plain = reconstruction_losses(real, rec, *args, **options)
        self.assertEqual(list(plain), ['writer_nce'])
        both = reconstruction_losses(real, rec, *args, letters=True, **options)
        torch.testing.assert_close(both['writer_nce'], plain['writer_nce'])
        only = reconstruction_losses(real, rec, *args, letters=True, word_style=False, **options)
        self.assertEqual(set(only), {'letter_pull', 'letter_push'})
        # Reference: one word at a time, letter by letter.
        w.eval()
        with torch.no_grad():
            def embed(images):
                return torch.cat([letter_cells(w.cnn_backbone(images[i:i+1, ..., :16 * n]), n)[0]
                                  for i, n in enumerate((1, 3, 1))])
            pull, push = letter_style(embed(rec), embed(real), torch.tensor([2, 2, 2, 3, 4]),
                                      torch.tensor([1, 2, 2, 2, 3]))
        w.train()
        torch.testing.assert_close(only['letter_pull'], pull)
        torch.testing.assert_close(only['letter_push'], push)
        only['letter_pull'].backward()
        self.assertTrue(torch.isfinite(rec.grad).all())
        self.assertGreater(rec.grad[1].abs().sum().item(), 0)
        self.assertEqual(rec.grad[0, ..., 16:].count_nonzero().item(), 0)
        for before, after in zip(stats, w.buffers()):
            torch.testing.assert_close(before, after)
        same = reconstruction_losses(real, real, *args, letters=True, word_style=False, **options)
        self.assertAlmostEqual(same['letter_pull'].item(), 0, places=5)
        self.assertEqual(same['letter_push'].item(), 0)

    def test_ctc_positions_pair_shifted_letters(self):
        # Two letters, four columns. The second letter sits in column 3 of the
        # real word and in column 2 of the generated one.
        real = torch.tensor([[1., 0, 0, 5]]).view(1, 1, 1, 4)
        generated = torch.tensor([[1., 0, 5, 0]]).view(1, 1, 1, 4)
        def reads(columns):
            logits = torch.full((1, 4, 3), -20.)
            for t, token in enumerate(columns):
                logits[0, t, token] = 20.
            return ctc_weights(logits, torch.tensor([[1, 2]]))
        a = letter_cells(real, 2, reads([1, 0, 0, 2]))
        b = letter_cells(generated, 2, reads([1, 0, 2, 0]))
        torch.testing.assert_close(a, b)
        torch.testing.assert_close(a.flatten(), torch.tensor([1., 5.]))
        with self.assertRaises(ValueError):
            letter_cells(real, 2, torch.ones(1, 2, 3))

    def test_letter_loss_with_aligner(self):
        r = Recognizer(5, rnn_depth=0, norm='bn').requires_grad_(False)
        w = WriterIdentifier(norm='bn').requires_grad_(False)
        stats = [v.clone() for m in (r, w) for v in m.buffers()]
        real = torch.randn(2, 1, 32, 48)
        rec = torch.randn_like(real, requires_grad=True)
        labels = torch.tensor([[2, 0, 0], [2, 2, 3]])
        args = (torch.tensor([16, 48]), labels, torch.tensor([1, 3]), 16)
        loss = reconstruction_losses(real, rec, *args, writer=w, writer_ids=torch.tensor([1, 2]),
                                     word_style=False, letters=True, aligner=r)
        self.assertEqual(set(loss), {'letter_pull', 'letter_push'})
        r.eval(), w.eval()
        with torch.no_grad():
            def embed(images):
                out = []
                for i, n in enumerate((1, 3)):
                    x = images[i:i+1, ..., :16 * n]
                    where = ctc_weights(r(x, return_features=True)[0][:, :2 * n], labels[i:i+1, :n])
                    out.append(letter_cells(w.cnn_backbone(x), n, where)[0])
                return torch.cat(out)
            pull, _ = letter_style(embed(rec), embed(real), torch.tensor([2, 2, 2, 3]),
                                   torch.tensor([1, 2, 2, 2]))
        r.train(), w.train()
        torch.testing.assert_close(loss['letter_pull'], pull)
        loss['letter_pull'].backward()
        self.assertTrue(torch.isfinite(rec.grad).all())
        self.assertGreater(rec.grad.abs().sum().item(), 0)
        for before, after in zip(stats, (v for m in (r, w) for v in m.buffers())):
            torch.testing.assert_close(before, after)
