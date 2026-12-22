"""Offline numerical controls for the synthetic specialist."""

import unittest

import numpy as np

from fit_rare import calibrate, simulate, SPLITS
from rare_metrics import metrics, paired
from rare_stress import CASES
from coactivity.rare import _features


class Controls(unittest.TestCase):
    def test_disjoint_streams_and_sufficient_observations(self):
        seeds = [v[0] for s in (SPLITS, CASES) for v in s.values()]
        self.assertEqual(len(seeds), len(set(seeds)))
        a, q, y = simulate(17, 500)
        np.testing.assert_equal(a, simulate(17, 500)[0])
        self.assertTrue(((0 < q) & (q < 1)).all())
        self.assertTrue(np.isin(y, [0, 1]).all())
        self.assertTrue((np.isfinite(a).sum(1) >= 32).all())
        self.assertTrue(np.isfinite(a[:, -8:]).any(1).all())
        np.testing.assert_equal(_features(a)[:4], _features(a[:4]))

    def test_calibration_controls(self):
        z = np.repeat([-4.0, -3.0], 50)
        self.assertEqual(calibrate(z, np.zeros(100)), (0.0, 1.0))
        self.assertEqual(calibrate(z, np.ones(100)), (0.0, 1.0))
        _, slope = calibrate(z, np.repeat([1.0, 0.0], 50))
        self.assertAlmostEqual(slope, 0, places=6)

    def test_edges_and_sparse_bins(self):
        m = metrics(np.array([0, 1, 0, 1]), np.array([0, 0.005, 0.009, 1]))
        self.assertEqual([b["n"] for b in m["reliability"]], [1, 2, 1])
        self.assertAlmostEqual(m["ece"], 0.986 / 4)
        self.assertTrue(np.isfinite(m["logloss"]))
        with self.assertRaises(ValueError):
            metrics([0, 1], [0.2, np.nan])

    def test_paired_block_means_weight_rows(self):
        y = np.zeros(3)
        p = np.array([1.0, 0, 0])
        row = paired(y, p, y, np.array([7, 11, 11]))
        self.assertEqual(row["interval95"], [0.0, 1.0])
        self.assertAlmostEqual(row["delta"], 1 / 3)


if __name__ == "__main__":
    unittest.main()
