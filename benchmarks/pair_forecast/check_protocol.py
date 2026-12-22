"""Controls needing optional benchmark dependencies. Run in the training environment."""

from datetime import date
import unittest
import numpy as np

from external import daily
from local_fit import fit_ridge
from missingness import matched
from train import paired_delta, generate


class TestProtocol(unittest.TestCase):
    def test_daily(self):
        site = "TEST0000001"

        def line(field, cells):
            parts = cells + ["-9999   "] * (31 - len(cells))
            return site + "200001" + field + "".join(parts)

        a = line(
            "TMAX",
            ["  200   ", "  199   ", "  200   ", "  200   ", "-9999   ", "  200   "],
        )
        b = line(
            "PRCP",
            ["   10   ", "-9999   ", "    0T  ", "   10 X ", "   10   ", "    0P  "],
        )
        days, ys = daily(a + "\n" + b, site, date(2000, 1, 7))
        self.assertEqual(len(days), 6)
        np.testing.assert_equal(ys, [1, 0, 0, np.nan, np.nan, np.nan])
        for bad in (a[:-1], a + "\n" + a, "X" + b[1:]):
            with self.assertRaises(ValueError):
                daily(bad, site)

    def test_aligned_mask_and_support(self):
        x, y, g, report = matched()
        self.assertEqual(len(g), len(set(g)))
        self.assertEqual(report["common"], len(y))
        self.assertTrue(
            np.all(np.nansum(x["positive"], 1) <= np.nansum(x["random"], 1))
        )
        for m in x.values():
            self.assertTrue(np.isfinite(m[:, -8:]).any(1).all())
            self.assertTrue((np.isfinite(m).sum(1) >= 32).all())

    def test_test_labels_cannot_change_fit(self):
        t = np.arange(250)
        x = np.column_stack((np.cos(t), t / 15))
        y = (t % 3 == 0).astype(float)
        p, info = fit_ridge(x, y, t < 150, (t >= 150) & (t < 200))
        y[t >= 200] = 1 - y[t >= 200]
        q, other = fit_ridge(x, y, t < 150, (t >= 150) & (t < 200))
        self.assertEqual(info, other)
        np.testing.assert_equal(p, q)

    def test_seeds_and_paired_null(self):
        x, y, g, _, _ = generate(51, 20, 100, 10)
        np.testing.assert_equal(x, generate(51, 20, 100, 10)[0])
        p = np.ones_like(y) * 0.4
        self.assertEqual(paired_delta(y, p, p, g)["interval95"], [0.0, 0.0])


if __name__ == "__main__":
    unittest.main()
