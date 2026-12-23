import unittest

import torch

from networks.wst_loss import ScatteringL1


class ScatteringTests(unittest.TestCase):
    def setUp(self):
        self.loss = ScatteringL1(J=2, L=4)
        self.x = torch.randn(3, 1, 32, 48)
        self.widths = torch.tensor([16, 48, 16])

    def test_identity(self):
        for value in self.loss(self.x, self.x, self.widths):
            self.assertEqual(value.item(), 0)

    def test_matches_individual_order_maps(self):
        from kymatio.torch import Scattering2D
        y = torch.randn_like(self.x)
        actual = self.loss(self.x, y, self.widths)
        expected = []
        for i, w in enumerate(self.widths.tolist()):
            scattering = Scattering2D(J=2, L=4, shape=(32, w), out_type='list')
            maps = scattering(torch.stack([self.x[i, 0, :, :w], y[i, 0, :, :w]]))
            expected.append(torch.stack([
                torch.stack([(p['coef'][0] - p['coef'][1]).abs().mean()
                             for p in maps if len(p['j']) == order]).mean()
                for order in (1, 2)]))
        torch.testing.assert_close(torch.stack(actual), torch.stack(expected).mean(0))

    def test_gradient_and_padding(self):
        self.x.requires_grad_()
        y = torch.randn_like(self.x, requires_grad=True)
        loss = sum(self.loss(self.x, y, self.widths))
        loss.backward()
        self.assertIsNone(self.x.grad)
        self.assertTrue(torch.isfinite(y.grad).all())
        self.assertGreater(y.grad[0, :, :, :16].abs().sum().item(), 0)
        self.assertEqual(y.grad[0, :, :, 16:].count_nonzero().item(), 0)
        padded = y.detach().clone()
        padded[0, :, :, 16:] = 100
        padded.requires_grad_()
        other = sum(self.loss(self.x, padded, self.widths))
        other.backward()
        torch.testing.assert_close(loss, other)
        torch.testing.assert_close(y.grad, padded.grad)
