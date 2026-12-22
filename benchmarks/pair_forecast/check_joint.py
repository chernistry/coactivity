"""Independent checks for temporal alignment and distribution fitting."""

import unittest

import numpy as np
import torch

from joint import blend, fit, prior, product, sequence


class Controls(unittest.TestCase):
    def test_current_measurements_cannot_enter_features(self):
        high, rain = np.full(70, 21.0), np.full(70, 2.0)
        high[63] = np.nan
        x = sequence(high, rain)
        self.assertEqual(x.shape, (6, 16, 8))
        self.assertEqual(tuple(x[0, -1, 1:4]), (0, 0, 1 / 16))
        self.assertEqual(tuple(x[0, -1, 5:8]), (1, 1, 0))
        high[64:], rain[64:] = 0, 0
        z = sequence(high, rain)
        np.testing.assert_equal(x[0], z[0])
        self.assertFalse(np.array_equal(z[1], x[1]))

    def test_independence_cannot_represent_both_signs(self):
        # Equal marginals, three incompatible probabilities of a joint event.
        p = product(np.array([0.5]), np.array([0.5]))
        np.testing.assert_equal(p, [[0.25] * 4])
        for rows, expected in [([0, 3], 0.5), ([1, 2], 0), ([0, 1, 2, 3], 0.25)]:
            self.assertEqual(np.mean(np.array(rows) == 3), expected)
        y = np.tile(np.arange(4), 12)
        months = np.repeat(np.arange(1, 13), 4)
        q = prior(y, np.zeros_like(y), months, np.ones(len(y), bool))
        np.testing.assert_equal(q, np.full_like(q, 0.25))

    def test_joint_weights_use_only_the_blend_period(self):
        r = np.random.default_rng(51)
        q = r.dirichlet([1] * 4, size=(450, 3))
        y = r.integers(0, 4, 450)
        keep = np.arange(len(y)) < 150
        probs, w = blend(q, y, keep)
        np.testing.assert_allclose(probs.sum(1), 1)
        self.assertTrue(min(w) >= 0)
        y[~keep] = 3
        q[~keep] = [1, 0, 0, 0]
        self.assertEqual(w, blend(q, y, keep)[1])

    def test_whole_pipeline_ignores_held_out_targets(self):
        torch.set_num_threads(2)
        rng = np.random.default_rng(141)
        n = 600
        hist = rng.normal(size=(n, 16, 8))
        x = rng.normal(size=(n, 5))
        y = rng.integers(0, 4, n)
        year = np.repeat([2015, 2016, 2018, 2020, 2022], n // 5)
        month = np.tile(np.arange(1, 13), n // 12)
        data = (hist, x, y, year, month, np.zeros(n, int))
        p, _, settings, best, _ = fit(data)
        y[year >= 2022] = (y[year >= 2022] + 1) % 4
        alt, _, info, winner, _ = fit(data)
        self.assertEqual(settings, info)
        self.assertEqual(winner, best)
        for k in p:
            np.testing.assert_equal(p[k], alt[k])


if __name__ == "__main__":
    unittest.main()
