import unittest
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from evaluation import pairs_for
from lib.utils import yaml2config
from networks.BigGAN_layers import Attention
from networks.BigGAN_networks import Generator
from networks.local_style import LocalStyleEncoder, depthwise_bank
from networks.module import StyleEncoder, WriterIdentifier


class LocalBranchTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(82)
        torch.set_num_threads(2)

    def test_grouped_convolution_is_per_example_per_token(self):
        x = torch.randn(2, 5, 6, 7)
        k = torch.randn(2, 4, 5, 3, 3)
        ref = torch.stack([torch.stack([F.conv2d(x[b:b+1], filt[:, None],
                                                padding=1, groups=5)[0]
                                       for filt in k[b]]) for b in range(2)])
        torch.testing.assert_close(depthwise_bank(x, k), ref)

    def test_competition_excludes_padding(self):
        encoder = LocalStyleEncoder().eval()
        x = torch.randn(2, 256, 3, 16)
        lengths = torch.tensor([48, 128])
        trace = {}
        first = encoder(x, lengths, trace)
        x[0, :, :, 6:] = 900
        torch.testing.assert_close(first, encoder(x, lengths))
        a = trace['assignment']
        self.assertEqual(a[0, :, :, 6:].count_nonzero(), 0)
        torch.testing.assert_close(a[0, :, :, :6].sum(0), torch.ones(3, 6))
        torch.testing.assert_close(a[1].sum(0), torch.ones(3, 16))

    @torch.no_grad()
    def test_generator_attention_ignores_padded_keys(self):
        layer = Attention(16, which_conv=torch.nn.Conv2d).eval()
        layer.gamma.fill_(1)  # A zero gain would bypass attention entirely.
        x = torch.randn(2, 16, 8, 12)
        x[0, ..., 4:] = 100
        valid = torch.arange(12)[None, None, None, :] < torch.tensor([4, 12])[:, None, None, None]
        batch = layer(x, valid=valid)
        torch.testing.assert_close(batch[:1, ..., :4], layer(x[:1, ..., :4]))
        torch.testing.assert_close(batch[1:], layer(x[1:]))

    def test_three_stages_and_random_bypass(self):
        cfg = yaml2config('configs/configs.yml')
        g = Generator(**cfg.GenModel).eval()
        e = StyleEncoder(**cfg.EncModel).eval()
        w = WriterIdentifier(**cfg.WidModel).eval()
        params = [p for m in [g, e] for name, p in m.named_parameters() if 'local.' in name]
        k = cfg.EncModel.local_tokens
        # Only the learned query table depends on the number of tokens.
        self.assertEqual(sum(p.numel() for p in params), 874116 + k * 256)
        ref = torch.randn(2, 1, 32, 64)
        lengths = torch.tensor([32, 64])
        style, tokens = e(ref, lengths, w.cnn_backbone, return_local=True)
        self.assertEqual(tokens.shape, (2, k, 256))
        z = torch.cat([torch.randn(2, 32), style.detach()], dim=1)
        words, n = torch.tensor([[1, 2, 0], [4, 5, 6]]), torch.tensor([2, 3])
        with torch.no_grad():
            off = g(z, words, n)
            baseline = Generator(**yaml2config('configs/higan_spisgan.yml').GenModel).eval()
            baseline.load_state_dict({k: v for k, v in g.state_dict().items() if '.local.' not in k})
            torch.testing.assert_close(off, baseline(z, words, n), rtol=0, atol=0)
        trace = {}
        image = g(z, words, n, tokens, trace)
        self.assertEqual(image.shape, (2, 1, 32, 48))
        self.assertTrue((image[0, :, :, 32:] == -1).all())
        self.assertFalse(torch.equal(image, off))
        for i, c in enumerate([128, 64, 64], 1):
            t = trace[f'block{i}']
            self.assertEqual(t['kernels'].shape, (2, k, c, 3, 3))
            a = t['routing']
            torch.testing.assert_close(a.sum(1), torch.ones_like(a[:, 0]))
        image.square().mean().backward()
        for param in params:
            self.assertIsNotNone(param.grad)
            self.assertTrue(torch.isfinite(param.grad).all())
        self.assertGreater(e.local.queries.grad.norm().item(), 0)
        with torch.no_grad():
            shuffled = g(z, words, n, tokens.roll(1, dims=1))
            torch.testing.assert_close(image, shuffled, atol=2e-5, rtol=2e-5)

    def test_cross_pairs(self):
        class Words(SimpleNamespace):
            def __len__(self):
                return len(self.wids)
        d = Words(wids=[0, 0, 0, 1, 2, 2], lb_seek_idxs=range(6),
                  lb_lens=[1]*6, lbs=list(map(ord, "aabbcc")))
        pairs = pairs_for(d, 'cross', 18)
        self.assertEqual(pairs, pairs_for(d, 'cross', 18))
        self.assertEqual(len(pairs), 3)
        for i, j in pairs:
            self.assertEqual(d.wids[i], d.wids[j])
            self.assertNotEqual(d.lbs[i], d.lbs[j])
        self.assertEqual(pairs_for(d, 'replication', 18), [(i, i) for i in range(6)])
