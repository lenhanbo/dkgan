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


def generator(local=False):
    opts = dict(local_style=True, local_routing=local) if local else {}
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

    def _run_case(self, local):
        g = generator(local)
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

        g.eval()
        with torch.no_grad():
            full = g(z, y, lengths, **kwargs(slice(None)))
            for i, n in enumerate(lengths.tolist()):
                sl = slice(i, i + 1)
                single = g(z[sl], y[sl, :n], lengths[sl], **kwargs(sl))
                torch.testing.assert_close(single, full[sl, ..., :16*n], atol=2e-5, rtol=2e-5)
                self.assertTrue((full[sl, ..., 16*n:] == -1).all())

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
