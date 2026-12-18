import unittest
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from evaluation import pairs_for
from lib.utils import yaml2config
from networks.BigGAN_layers import Attention
from networks.BigGAN_networks import Generator
from networks.local_style import LocalStyleEncoder, SpatialTokens, depthwise_bank, routed_depthwise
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

    def test_routed_depthwise_matches_bank_and_gradients(self):
        z = torch.randn(2, 5, 6, 7, dtype=torch.double, requires_grad=True)
        kernels = torch.randn(2, 13, 5, 3, 3, dtype=torch.double, requires_grad=True)
        routing = torch.randn(2, 13, 6, 7, dtype=torch.double).softmax(1).requires_grad_()
        actual = routed_depthwise(z, kernels, routing)
        expected = (depthwise_bank(z, kernels) * routing.unsqueeze(2)).sum(1)
        torch.testing.assert_close(actual, expected)
        grad = torch.randn_like(z)
        inputs = z, kernels, routing
        torch.testing.assert_close(torch.autograd.grad(actual, inputs, grad),
                                   torch.autograd.grad(expected, inputs, grad))

    def test_direct_excludes_reference_padding(self):
        encoder = LocalStyleEncoder(mode='direct').eval()
        x = torch.randn(2, 256, 3, 16, requires_grad=True)
        lengths = torch.tensor([48, 128])
        batch = encoder(x, lengths)
        single = encoder(x[:1, :, :, :6], lengths[:1])
        torch.testing.assert_close(batch.values[0, batch.valid[0]], single.values[0])
        torch.testing.assert_close(batch.valid.sum(1), torch.tensor([18, 48]))
        batch.values.square().mean().backward()
        self.assertEqual(x.grad[0, :, :, 6:].count_nonzero(), 0)
        self.assertFalse(hasattr(encoder, 'queries'))
        self.assertFalse(hasattr(encoder, 'interaction'))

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
        self.assertEqual(sum(p.numel() for p in params), 655811)
        ref = torch.randn(2, 1, 32, 64)
        lengths = torch.tensor([32, 64])
        style, tokens = e(ref, lengths, w.cnn_backbone, return_local=True)
        k = 8 * 18
        self.assertEqual(tokens.values.shape, (2, k, 256))
        self.assertEqual(tokens.valid.sum(1).tolist(), [80, 144])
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
            self.assertEqual(a.shape, (2, k, c))
            self.assertEqual(t['filters'].shape, (2, c, 3, 3))
            self.assertEqual(t['channel_gate'].shape, (2, c))
            self.assertEqual(a[~tokens.valid].count_nonzero(), 0)
            torch.testing.assert_close(a.sum(1), torch.ones_like(a[:, 0]))
        image.square().mean().backward()
        for param in params:
            self.assertIsNotNone(param.grad)
            self.assertTrue(torch.isfinite(param.grad).all())
        self.assertGreater(e.local.spatial.in_proj_weight.grad.norm().item(), 0)
        self.assertGreater(next(e.local_backbone.parameters()).grad.norm().item(), 0)
        with torch.no_grad():
            shuffled = g(z, words, n, SpatialTokens(tokens.values.roll(1, 1), tokens.valid.roll(1, 1)))
            torch.testing.assert_close(image, shuffled, atol=2e-5, rtol=2e-5)
            one = tokens.values[0, tokens.valid[0]].unsqueeze(0)
            alone = g(z[:1], words[:1, :2], n[:1], one)
            torch.testing.assert_close(image[:1, ..., :32], alone, atol=2e-5, rtol=2e-5)

    def test_split_encoder_shares_only_first_stage(self):
        cfg = yaml2config('configs/configs.yml')
        e = StyleEncoder(**cfg.EncModel).eval()
        w = WriterIdentifier(**cfg.WidModel).eval().cnn_backbone
        images = torch.randn(3, 1, 32, 64)
        widths = torch.tensor([32, 64, 32])
        trace = {}
        style, tokens = e(images, widths, w, return_local=True, trace=trace)
        self.assertEqual(trace['reference_valid'].shape, (3, 8, 18))
        self.assertEqual(tokens.values[~tokens.valid].count_nonzero(), 0)
        with torch.no_grad():
            torch.testing.assert_close(style, e(images, widths, w))
            for i, width in enumerate(widths.tolist()):
                one, t = e(images[i:i+1, ..., :width], widths[i:i+1], w, return_local=True)
                torch.testing.assert_close(one[0], style[i])
                torch.testing.assert_close(t.values[0], tokens.values[i, tokens.valid[i]])
        tokens.values.square().mean().backward(retain_graph=True)
        self.assertIsNotNone(next(w.parameters()).grad)
        self.assertIsNotNone(next(e.local_backbone.parameters()).grad)
        self.assertTrue(all(p.grad is None for p in w[e.stem_end:].parameters()))
        e.zero_grad(set_to_none=True)
        style.square().mean().backward()
        self.assertTrue(all(p.grad is None for p in e.local_backbone.parameters()))
        self.assertIsNotNone(next(w[e.stem_end:].parameters()).grad)

    def test_channel_pipeline_before_second_cbn(self):
        cfg = yaml2config('configs/configs.yml')
        g = Generator(**cfg.GenModel).eval()
        calls = []
        def record(name):
            return lambda *args: calls.append(name)
        for stage in g.blocks:
            block = stage[0]
            for name, layer in [('cbn1', block.bn1), ('gate', block.local.gate),
                                ('mix', block.local.pointwise), ('cbn2', block.bn2),
                                ('conv2', block.conv2)]:
                layer.register_forward_hook(record(name))
        g(torch.randn(1, 128), torch.tensor([[1, 2]]), torch.tensor([2]), torch.randn(1, 5, 256))
        self.assertEqual(calls, ['cbn1', 'gate', 'mix', 'cbn2', 'conv2'] * 3)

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
