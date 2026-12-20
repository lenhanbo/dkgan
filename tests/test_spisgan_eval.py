"""CPU tests for the evaluation boundary between HiGAN and SpiS-GAN."""
import unittest

import torch

from fid_kid.fid_kid_pad import prepare_spisgan_images
from lib.datasets import Hdf5Dataset


def reference_preprocessing(images, widths):
    """Literal per-image version of the supplied SpiS-GAN preprocessing."""
    images = images.clone()
    for i, length in enumerate(widths.tolist()):
        tail = images[i, :, :, length:]
        if length < images.size(-1) and torch.all(tail == -1):
            tail.fill_(1)
    images = (images + 1) / 2
    if images.size(1) == 1:
        images = images.repeat(1, 3, 1, 1)
    target = 4 * images.size(-2)
    if images.size(-1) < target:
        return torch.nn.functional.pad(images, (0, target - images.size(-1)), value=1)
    return images[..., :target]


class EvaluationTests(unittest.TestCase):
    def test_metric_adapter_preserves_upstream_scores(self):
        from unittest.mock import patch
        from fid_kid import calculate_kid_fid
        with patch('fid_kid.fid_kid.calculate_kid_fid', return_value={'FID': 12.5, 'KID': 0.57}) as original:
            scores = calculate_kid_fid(None, [], [], None, 'cpu')
            original.assert_called_once_with(None, [], [], None, 'cpu')
            self.assertEqual(scores['FID'], 12.5)
            self.assertEqual(scores['KID'], 0.57)
            self.assertAlmostEqual(scores['KID_raw'], 0.0057)

    def test_black_ink_white_paper_and_padding(self):
        # The last valid black pixel must survive next to the -1 padding.
        image = torch.tensor([[[[1., 0., -1., -1.]]]])
        actual = prepare_spisgan_images(image, torch.tensor([3]))
        expected = torch.tensor([1., 0.5, 0., 1.]).expand(1, 3, 1, 4)
        self.assertTrue(torch.equal(actual, expected))

    def test_preprocessing(self):
        rng = torch.Generator().manual_seed(42)
        for h in (32, 64):
            for w in (2 * h, 4 * h, 5 * h):
                for c in (1, 3):
                    with self.subTest(height=h, width=w, channels=c):
                        x = torch.rand(3, c, h, w, generator=rng) * 2 - 1
                        lengths = torch.tensor([w, 21, 23])
                        x[1, :, :, 21:] = -1
                        x[2, :, :, 23:] = -1
                        x[2, 0, 0, -1] = 0  # mixed tail, possibly beyond crop
                        original = x.clone()
                        actual = prepare_spisgan_images(x, lengths)
                        expected = reference_preprocessing(x, lengths)
                        self.assertEqual(actual.shape, (3, 3, h, 4 * h))
                        self.assertTrue(torch.equal(actual, expected))
                        self.assertTrue(torch.equal(x, original))

    def test_training_keeps_rounded_widths(self):
        batch = [(torch.zeros(1, 32, w), [1, 2], 0) for w in (61, 96)]
        train = Hdf5Dataset.collect_fn(batch)
        real = Hdf5Dataset.metric_collect_fn(batch)
        self.assertEqual(train[1].tolist(), [64, 96])
        self.assertEqual(real[1].tolist(), [61, 96])
        self.assertTrue(torch.equal(train[0], real[0]))
        self.assertTrue(torch.all(prepare_spisgan_images(*real[:2])[0, :, :, 61:] == 1))


if __name__ == "__main__":
    unittest.main()
