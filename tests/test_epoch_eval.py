"""Exercise the training evaluation path without downloading IAM or Inception."""
import csv
import io
import json
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from lib.utils import yaml2config
from networks.model import AdversarialModel, BaseModel


class EpochEvaluationTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        cfg = yaml2config('configs/configs.yml')
        cfg.device = 'cpu'
        cfg.training.update(epochs=3, workers=0)
        cfg.valid.update(num_previews=5, batch_size=3)
        self.model = AdversarialModel.__new__(AdversarialModel)
        BaseModel.__init__(self.model, cfg, temp.name)
        self.model.max_valid_image_width = 320
        self.model.image_generator = lambda loader, guided: iter(loader)
        class TestData(list):
            wids = [i % 3 for i in range(11)]
            lb_seek_idxs = list(range(11))
            lb_lens = [1] * 11
            lbs = list(map(ord, 'abcdefghijk'))
        self.data = TestData((torch.zeros(1, 32, 17 + i), [1, 2], i) for i in range(11))
        self.model.noise_dim = 32
        self.seen = []

    def score(self, cfg, real, generated, width, device):
        ids = torch.cat([b[-1] for b in real]).tolist()
        self.assertEqual(ids, torch.cat([b[-1] for b in generated]).tolist())
        self.seen.append((ids, torch.rand(1).item(), np.random.rand()))
        kid = (4 - len(self.seen)) / len(ids)
        return dict(FID=2.5, KID=kid * 100, KID_raw=kid)

    def test_five_epoch_snapshots(self):
        folder = self.root / 'ckpts'
        for epoch in range(1, 12):
            self.model.save('last', epoch, evaluation={'epoch': epoch})
            self.model.save('resume', epoch, iteration=epoch * 20)
        self.assertEqual(sorted(p.name for p in folder.iterdir()),
                         ['epoch_005.pth', 'epoch_010.pth', 'last.pth', 'resume.pth'])
        for epoch in (5, 10):
            state = torch.load(folder / f'epoch_{epoch:03d}.pth', weights_only=True)
            self.assertEqual(state['Epoch'], epoch)
            self.assertEqual(state['evaluation'], {'epoch': epoch})
        self.assertEqual(torch.load(folder / 'last.pth', weights_only=True)['Epoch'], 11)

    def test_full_resume_and_final_preview(self):
        history = []
        rng = torch.get_rng_state()
        numpy_rng = np.random.get_state()
        with patch('networks.model.get_dataset', return_value=self.data), \
                patch('networks.model.calculate_kid_fid', self.score):
            self.model.evaluate_epoch(1, history)
            self.assertFalse(list(self.root.rglob("*.png")))
            self.model.save('resume', 1, eval_history=history)
            restored = self.model.load(self.root / 'ckpts/resume.pth')
            history = restored['eval_history']
            self.model.log_root = self.root / 'continued'
            self.model.log_root.mkdir()
            for epoch in (2, 3):
                self.model.evaluate_epoch(epoch, history)
                self.assertFalse(list(self.root.rglob("*.png")))
                if epoch == 3:
                    def fake(model, batch, labels, lengths, noise, local):
                        self.assertTrue(local)
                        return torch.ones(len(labels), 1, 32, 16)
                    with patch('evaluation.synthesize', fake):
                        self.model.export_best_test(history)
                with (self.model.log_root / 'eval_history.csv').open(newline='') as f:
                    rows = list(csv.DictReader(f))
                self.assertEqual(len(rows), epoch)
        self.assertEqual(self.seen[0], self.seen[1])
        self.assertEqual(len(set(self.seen[0][0])), 11)
        self.assertEqual(self.seen[2][0], list(range(11)))
        self.assertEqual([r['scope'] for r in rows], ['full'] * 3)
        self.assertEqual([r['samples'] for r in rows], ['11'] * 3)
        self.assertAlmostEqual(float(rows[-1]['KID_raw']), 1 / 11)
        from PIL import Image
        with Image.open(self.model.log_root / 'imgs/final_generated.png') as preview:
            self.assertEqual(preview.size, (3 * 286, 40 + 5 * 100))
        with Image.open(self.model.log_root / 'imgs/replication.png') as replication:
            self.assertEqual(replication.size, (2 * 286, 40 + 5 * 100))
            self.assertEqual(replication.getpixel((298, 70)), (128, 128, 128))
        with zipfile.ZipFile(self.model.log_root / 'imgs/best_comparisons.zip') as archive:
            pairs = list(csv.DictReader(io.StringIO(archive.read('pairs.csv').decode())))
            self.assertEqual(sorted(int(p['target_index']) for p in pairs), list(range(11)))
            self.assertEqual(len({p['page'] for p in pairs}), 3)
            for p in pairs:
                self.assertEqual(p['epoch'], '3')
                self.assertNotEqual(p['reference'], p['target'])
                self.assertEqual(self.data.wids[int(p['reference_index'])],
                                 self.data.wids[int(p['target_index'])])
            self.assertEqual(archive.read('page_0001.png'),
                             (self.model.log_root / 'imgs/final_generated.png').read_bytes())
        best = self.model.load(self.model.log_root / 'ckpts/best.pth')
        self.assertEqual(best['evaluation']['epoch'], 3)
        self.assertEqual(self.model._best_full_kid(
            [dict(scope='subset', samples=11, seed=self.model.opt.seed, KID=0)], 11), float('inf'))
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        np.testing.assert_equal(numpy_rng, np.random.get_state())

    def test_one_epoch_and_standalone_use_full_set(self):
        self.model.opt.training.epochs = 1
        with patch('networks.model.get_dataset', return_value=self.data), \
                patch('networks.model.calculate_kid_fid', self.score):
            self.model.evaluate_epoch(1, [])
            self.assertEqual(self.model.validate()['FID'], 2.5)
        self.assertEqual([s[0] for s in self.seen], [list(range(11))] * 2)

    def test_export_earlier_best_without_previews(self):
        self.model.opt.valid.num_previews = 0
        self.model.models.G = torch.nn.Linear(1, 1, bias=False)
        history = []
        samples = []

        def generate(loader, guided):
            pixels = []
            for images, widths, labels, lengths, writers in loader:
                widths = torch.arange(len(images)) + 12
                imgs = torch.rand_like(images) * 0.2 + self.model.models.G.weight.item()
                pixels.extend([img[..., :w] for img, w in zip(imgs, widths)])
                yield imgs, widths, labels, lengths, writers
            samples.append(pixels)

        self.model.image_generator = generate
        def score(*args):
            row = self.score(*args)
            row['KID'] = len(self.seen)
            return row

        with patch('networks.model.get_dataset', return_value=self.data), \
                patch('networks.model.calculate_kid_fid', score):
            for epoch in (1, 2, 3):
                self.model.models.G.weight.data.fill_(epoch / 5)
                self.model.evaluate_epoch(epoch, history)
                self.assertFalse(list(self.root.rglob('*.zip')))
            self.model.save('last', 3)
            self.model.export_best_test(history)
        self.assertFalse(list(self.root.rglob('*.png')))
        from PIL import Image
        with zipfile.ZipFile(self.root / 'imgs/best_test.zip') as archive:
            self.assertEqual(json.loads(archive.read('metrics.json'))['epoch'], 1)
            rows = list(csv.DictReader(io.StringIO(archive.read('manifest.csv').decode())))
            self.assertEqual([int(r['test_index']) for r in rows], list(range(11)))
            for i, row in enumerate(rows):
                with Image.open(io.BytesIO(archive.read(row['filename']))) as image:
                    expected = ((samples[0][i][0] + 1) * 127.5).round().byte().numpy()
                    np.testing.assert_array_equal(np.asarray(image), expected)
        self.assertEqual(self.model.load(self.root / 'ckpts/last.pth')['Epoch'], 3)
        self.assertAlmostEqual(self.model.models.G.weight.item(), 0.6)
