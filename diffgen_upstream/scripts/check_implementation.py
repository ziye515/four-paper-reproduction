#!/usr/bin/env python3
"""Ten deterministic correctness cases, not an exhaustive or fuzz campaign."""
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / 'src'))
from diffgen.classifier import features, normalize, classify
from diffgen.generators import statistical, histogram_markov
from diffgen.metrics import metrics
from diffgen.neural import Windows, Forecast
from diffgen.common import config


class Checks(unittest.TestCase):
    def test_windows_no_target_leak(self):
        ds = Windows(np.arange(250), 200, 10)
        self.assertEqual(len(ds), 41)
        x, y = ds[40]
        self.assertEqual(x[-1].item(), 239)
        self.assertEqual(y[0].item(), 240)
        self.assertEqual(y[-1].item(), 249)

    def test_normalize(self):
        z = normalize(np.array([1, 2, 4, 8]))
        self.assertAlmostEqual(float(z.mean()), 0)
        self.assertAlmostEqual(float(z.std()), 1)

    def test_constant_features(self):
        self.assertTrue(np.isfinite(features(np.ones(100))).all())

    def test_feature_size_independent_of_length(self):
        self.assertEqual(features(np.arange(256)).shape, features(np.arange(10000)).shape)
        self.assertEqual(features(np.arange(256)).shape, (77,))

    def test_markov_alternating(self):
        z, info = histogram_markov(np.tile([0, 1], 100), 200, 2026)
        self.assertTrue(np.all(z[:-1] != z[1:]))
        self.assertEqual(info['transition_edges'], 2)

    def test_markov_constant(self):
        z, _ = histogram_markov(np.full(100, 7), 200, 2026)
        np.testing.assert_array_equal(z, np.full(200, 7))

    def test_mle_normal_sampling(self):
        x = np.random.default_rng(1).normal(10, 2, 10000)
        y, _ = statistical(x, 10000, 'norm', 2)
        self.assertLess(abs(x.mean()-y.mean()), .1)
        self.assertLess(abs(x.std()-y.std()), .1)

    def test_metric_identity(self):
        x = np.arange(100, dtype=float)
        r = metrics(x, x)
        for key in ['MSE','MAE','ED','sorted_MSE']:
            self.assertEqual(r[key], 0)

    def test_metrics_no_independent_generated_rescaling(self):
        x = np.arange(100, dtype=float)
        r = metrics(x, x+10)
        self.assertGreater(r['MSE'], 0)
        self.assertAlmostEqual(r['ED']**2, 100*r['MSE'])

    def test_paper_transformer_shapes(self):
        cfg = config()['transformer']
        net = Forecast('Transformer', cfg).eval()
        with torch.inference_mode():
            y = net(torch.zeros(2, 200, 1))
        self.assertEqual(tuple(y.shape), (2, 10))
        self.assertEqual(len(net.core.layers), 3)
        self.assertTrue(torch.isfinite(y).all())


if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main(verbosity=2)
