"""Regression tests for variable-width HiGAN words. No data or checkpoint needed."""
import copy
import inspect
import unittest

import torch
from torch.nn import functional as F
from networks.BigGAN_networks import Generator
from networks.BigGAN_layers import bn
from networks.module import StyleEncoder, WriterIdentifier

HAS_LOCAL = 'local_style' in inspect.signature(Generator).parameters


def generator(local=False, basis_count=0, basis_gain=False, basis_sizes=None):
    opts = dict(local_style=True, local_routing=local) if local else {}
    if basis_count:
        opts.update(basis_count=basis_count, basis_gain=basis_gain, basis_sizes=basis_sizes)
    return Generator(G_shared=False, style_dim=128, resolution=32, G_ch=64,
                     first_layer=True, one_hot=True, n_class=81, input_nc=1,
                     bn_linear='SN', init='N02', **opts)


class PaddingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(121)
        torch.set_num_threads(2)

    def test_masked_bn_matches_packed_pixels(self):
        layer = bn(4).train()
        ref = copy.deepcopy(layer)
        x = torch.randn(2, 4, 3, 6)
        valid = torch.arange(6)[None, None, None, :] < torch.tensor([2, 6])[:, None, None, None]
        def pack(t):
            return torch.cat([t[0:1, ..., :2], t[1:2]], dim=-1)
        y = layer(x, valid=valid)
        torch.testing.assert_close(pack(y), ref(pack(x)))
        torch.testing.assert_close(layer.stored_mean, ref.stored_mean)
        torch.testing.assert_close(layer.stored_var, ref.stored_var)

    def _run_case(self, local, basis_count=0, basis_gain=False, basis_sizes=None, model=None):
        g = model if model is not None else generator(local, basis_count, basis_gain, basis_sizes)
        z = torch.randn(3, 128)
        y = torch.randint(1, 79, (3, 10))
        lengths = torch.tensor([6, 1, 10])
        tokens = torch.randn(3, 4, 256) if local else None
        def kwargs(sl):
            return dict(local_tokens=tokens[sl]) if local else {}

        # Keep real items identical and add only invalid columns. Training BN
        # may depend on other valid words, but must ignore added padding.
        longer = copy.deepcopy(g)
        a = g(z, y, lengths, **kwargs(slice(None)))
        b = longer(z, F.pad(y, (0, 4)), lengths, **kwargs(slice(None)))
        torch.testing.assert_close(a, b[..., :160], atol=3e-5, rtol=3e-5)
        self.assertTrue((b[..., 160:] == -1).all())
        self.assertTrue((a[0, ..., 96:] == -1).all())
        for k, v in g.named_buffers():
            if 'stored_' in k:
                torch.testing.assert_close(v, longer.state_dict()[k], atol=2e-6, rtol=2e-5)
        a.square().mean().backward()
        self.assertTrue(torch.isfinite(g.linear.weight.grad).all())
        self.assertGreater(g.linear.weight.grad.norm().item(), 0)
        if local:
            self.assertTrue(torch.isfinite(g.blocks[0][0].local.scale.grad))

        if basis_count:
            from networks.BigGAN_layers import ccbn
            self.assertFalse(any(isinstance(m, ccbn) for m in g.modules()))
            for stage in g.blocks:
                for layer in (stage[0].basis1, stage[0].basis2):
                    for param in layer.parameters():
                        self.assertTrue(torch.isfinite(param.grad).all())
                        self.assertGreater(param.grad.norm().item(), 0)
        g.eval()
        with torch.no_grad():
            full = g(z, y, lengths, **kwargs(slice(None)))
            for i, n in enumerate(lengths.tolist()):
                sl = slice(i, i + 1)
                single = g(z[sl], y[sl, :n], lengths[sl], **kwargs(sl))
                torch.testing.assert_close(single, full[sl, ..., :16*n], atol=2e-5, rtol=2e-5)
                self.assertTrue((full[sl, ..., 16*n:] == -1).all())

    def test_mixed_basis_padding_and_gradients(self):
        from lib.utils import yaml2config
        cfg = yaml2config('configs/higan_basis.yml').GenModel
        self.assertEqual(cfg.basis_sizes, [[3, 3]] * 3 + [[5, 5], [7, 7], [3, 7], [7, 3]])
        self._run_case(False, cfg.basis_count, cfg.basis_gain, cfg.basis_sizes)

    def test_channel_spatial_gate(self):
        from lib.utils import yaml2config
        cfg = yaml2config('configs/higan_basis.yml').GenModel
        self.assertIs(cfg.basis_spatial, True)
        g = Generator(**cfg)
        gates = [m for name, m in g.named_modules() if name.endswith('.spatial_gate')]
        self.assertEqual([m.in_channels for m in gates], [128, 64, 64, 64])
        self.assertTrue(all(m.groups == 1 and m.kernel_size == (3, 3) for m in gates))
        self.assertEqual(sum(p.numel() for m in gates for p in m.parameters()), 258368)
        layer = g.blocks[1][0].basis1
        x, s = torch.randn(2, 128, 8, 16), torch.randn(2, 32)
        with torch.no_grad():
            baseline = copy.deepcopy(layer)
            baseline.spatial_gate = None
            delta = baseline(x, s, None) - x
            original = layer(x, s, None)
            torch.testing.assert_close(original, x + 0.5 * delta)
            # Input channel 1 controls output channel 0.
            layer.spatial_gate.weight[0, 1, 1, 1] = 1
            changed = layer(x, s, None)
            torch.testing.assert_close(changed[:, 1:], original[:, 1:])
            torch.testing.assert_close(changed[:, 0], x[:, 0] + delta[:, 0] * x[:, 1].sigmoid())
            for gate in gates:
                gate.weight.normal_(0, 0.02)
        self._run_case(False, basis_count=7, model=g)

    def test_mixed_basis_matches_seven_independent_convolutions(self):
        from networks.local_style import StyleBasis
        sizes = [(3, 3)] * 3 + [(5, 5), (7, 7), (3, 7), (7, 3)]
        layer = StyleBasis(3, 4, 7, sizes)
        layer.enable_gain()
        self.assertEqual(layer.basis.shape, (3, 143))
        x, style = torch.randn(2, 3, 8, 13), torch.randn(2, 4)
        alpha = layer.router(style).view(2, 3, 7).softmax(-1)
        expected = x
        start = 0
        for i, (h, w) in enumerate(sizes):
            kernel = layer.basis[:, start:start+h*w].reshape(3, 1, h, w)
            response = F.conv2d(x, kernel, padding=(h//2, w//2), groups=3)
            expected = expected + alpha[:, :, i, None, None] * response
            start += h*w
        actual = layer(x, style, None)
        torch.testing.assert_close(actual, expected)
        actual.square().mean().backward()
        self.assertTrue(torch.all(layer.basis.grad.abs() > 0))

    def test_basis_no_cbn(self):
        self._run_case(False, basis_count=8)

    def test_basis_gain_padding(self):
        self._run_case(False, basis_count=8, basis_gain=True)

    @torch.no_grad()
    def test_gain_scales_only_channel_residual(self):
        from networks.local_style import StyleBasis
        layer = StyleBasis(2, 1, 8)
        layer.basis.zero_()
        layer.basis[:, :, 1, 1] = 1
        x = torch.randn(2, 2, 3, 5)
        style = torch.tensor([[1.], [-1.]])
        original = layer(x, style, None)
        layer.enable_gain()
        torch.testing.assert_close(layer(x, style, None), original)
        layer.gain.weight.copy_(torch.tensor([[1.], [-1.]]) * torch.log(torch.tensor(3.)))
        expected = torch.tensor([[2.5, 1.5], [1.5, 2.5]])
        torch.testing.assert_close(layer(x, style, None), x * expected[:, :, None, None])

    def test_higan(self):
        self._run_case(False)

    @unittest.skipUnless(HAS_LOCAL, 'DKGAN only')
    def test_dkgan(self):
        for routing in ('channel', 'spatial'):
            with self.subTest(routing=routing):
                self._run_case(routing)

    @torch.no_grad()
    def test_reference_padding(self):
        opts = dict(local_style=True) if HAS_LOCAL else {}
        e = StyleEncoder(resolution=16, max_dim=256, style_dim=96, share_wid=True, **opts).eval()
        w = WriterIdentifier(resolution=16, max_dim=256).eval()
        x = torch.randn(4, 1, 32, 128)
        lengths = torch.tensor([32, 16, 128, 32])
        def encode(images, widths):
            if HAS_LOCAL:
                return e(images, widths, w.cnn_backbone, return_local=True)
            return (e(images, widths, w.cnn_backbone),)
        batched = encode(x, lengths)
        for i, width in enumerate(lengths.tolist()):
            alone = encode(x[i:i+1, ..., :width], lengths[i:i+1])
            for a, b in zip(batched, alone):
                torch.testing.assert_close(a[i], b[0], rtol=2e-5, atol=2e-5)


if __name__ == '__main__':
    unittest.main()
