"""Exercise the training evaluation path without downloading IAM or Inception."""
import csv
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
        cfg.valid.update(epoch_samples=5, batch_size=3)
        self.model = AdversarialModel.__new__(AdversarialModel)
        BaseModel.__init__(self.model, cfg, temp.name)
        self.model.max_valid_image_width = 320
        self.model.image_generator = lambda loader, guided: iter(loader)
        self.data = [(torch.zeros(1, 32, 17 + i), [1, 2], i) for i in range(11)]
        self.seen = []

    def score(self, cfg, real, generated, width, device):
        ids = torch.cat([b[-1] for b in real]).tolist()
        self.assertEqual(ids, torch.cat([b[-1] for b in generated]).tolist())
        self.seen.append((ids, torch.rand(1).item(), np.random.rand()))
        kid = 1 / len(ids)
        return dict(FID=2.5, KID=kid * 100, KID_raw=kid)

    def test_subset_resume_full_and_no_previews(self):
        history = []
        rng = torch.get_rng_state()
        numpy_rng = np.random.get_state()
        with patch('networks.model.get_dataset', return_value=self.data), \
                patch('networks.model.calculate_kid_fid', self.score):
            self.model.evaluate_epoch(1, history)
            self.model.save('resume', 1, eval_history=history)
            restored = self.model.load(self.root / 'ckpts/resume.pth')
            history = restored['eval_history']
            self.model.log_root = self.root / 'continued'
            self.model.log_root.mkdir()
            for epoch in (2, 3):
                self.model.evaluate_epoch(epoch, history)
                with (self.model.log_root / 'eval_history.csv').open(newline='') as f:
                    rows = list(csv.DictReader(f))
                self.assertEqual(len(rows), epoch)
        self.assertEqual(self.seen[0], self.seen[1])
        self.assertEqual(len(set(self.seen[0][0])), 5)
        self.assertEqual(self.seen[2][0], list(range(11)))
        self.assertEqual([r['scope'] for r in rows], ['subset', 'subset', 'full'])
        self.assertEqual([r['samples'] for r in rows], ['5', '5', '11'])
        self.assertAlmostEqual(float(rows[-1]['KID_raw']), 1 / 11)
        self.assertEqual(list(self.root.rglob('*.png')), [])
        self.assertFalse((self.model.log_root / 'ckpts/best.pth').exists())
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        np.testing.assert_equal(numpy_rng, np.random.get_state())

    def test_one_epoch_and_standalone_use_full_set(self):
        self.model.opt.training.epochs = 1
        with patch('networks.model.get_dataset', return_value=self.data), \
                patch('networks.model.calculate_kid_fid', self.score):
            self.model.evaluate_epoch(1, [])
            self.assertEqual(self.model.validate()['FID'], 2.5)
        self.assertEqual([s[0] for s in self.seen], [list(range(11))] * 2)
