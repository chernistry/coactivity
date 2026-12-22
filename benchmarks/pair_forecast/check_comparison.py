"""Synthetic protocol invariants. Requires the research dependencies."""

import unittest
import numpy as np
from comparison import design, split, select, simulation


class ComparisonControls(unittest.TestCase):
    def test_do_not_reuse_selection_seeds(self):
        streams = [
            split(name, case)[0]
            for name in ("train", "validation", "test")
            for case in ("stationary", "shift", "outage", "cycles")
        ]
        self.assertEqual(len(set(streams)), len(streams))
        with self.assertRaises(ValueError):
            select({"a": {"test": 0.1}})

    def test_period_change_only_affects_streams_from_first_clock_onward(self):
        # Later streams share RNG state. Compare the initial independent stream
        # and first shared clock only, before histories diverge downstream.
        a = simulation.generate(115, 2, 100, 48)
        b = simulation.generate(115, 2, 100, 48, periods=(7, 11, 13, 19))
        self.assertTrue((a[2] == 0).any())
        for field in (0, 1):
            np.testing.assert_equal(a[field][a[2] == 0], b[field][b[2] == 0])
        self.assertFalse(np.array_equal(a[1][a[2] == 1], b[1][b[2] == 1]))

    def test_support_filter_and_mask(self):
        x, *_ = simulation.generate(105, 80, 100, 6, selective_outage=True)
        self.assertTrue(np.all(np.isfinite(x).sum(1) >= 32))
        z = design(x)
        self.assertTrue(np.isfinite(z).all())
        np.testing.assert_allclose(z[:5], design(x[:5]), rtol=1e-11, atol=1e-11)


if __name__ == "__main__":
    unittest.main()
