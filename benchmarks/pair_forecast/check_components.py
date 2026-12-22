"""Offline controls for the component-history weather comparison."""

from datetime import date
import unittest

import numpy as np

from components import GRID, fit, histories
from external import daily


class TestComponents(unittest.TestCase):
    def test_flags_units_and_unknown_labels(self):
        site = "TEST0000001"

        def line(field, cells):
            return (
                site
                + "200001"
                + field
                + "".join(cells + ["-9999   "] * (31 - len(cells)))
            )

        raw = "\n".join(
            (
                line(
                    "TMAX", ["  200   ", "  200   ", "  199   ", "  210 X ", "  200   "]
                ),
                line(
                    "PRCP", ["   10   ", "    0T  ", "-9999   ", "   15   ", "   10 P "]
                ),
            )
        )
        end = date(2000, 1, 6)
        dates, y, high, rain = daily(raw, site, end, return_channels=True)
        old_dates, old_y = daily(raw, site, end)
        self.assertEqual(dates, old_dates)
        np.testing.assert_equal(y, old_y)
        np.testing.assert_equal(y, [1, 0, 0, np.nan, np.nan])
        np.testing.assert_equal(high, [20, 20, 19.9, np.nan, 20])
        np.testing.assert_equal(rain, [1, 0, np.nan, 1.5, np.nan])

    def test_today_and_future_cannot_change_features(self):
        signal = (np.arange(100) % 3 == 0).astype(float)
        high = 15 + 10 * signal
        rain = 3 * signal
        before, ok = histories(signal, high, rain)
        t = 75
        for a in (signal, high, rain):
            a[t:] = np.nan
        after, ok2 = histories(signal, high, rain)
        # Include the forecast at t itself. The next origin may use t.
        n = t - 64 + 1
        np.testing.assert_equal(ok[:n], ok2[:n])
        self.assertTrue(ok2[n - 1])
        self.assertFalse(ok2[-1])
        for block, columns in before.items():
            for name, values in columns.items():
                np.testing.assert_equal(values[:n], after[block][name][:n])
        self.assertEqual(before["binary"]["tmax_support_1"][n], 1)
        self.assertEqual(after["binary"]["tmax_support_1"][n], 0)
        self.assertEqual(after["binary"]["prcp_rate_1"][n], 0.5)
        self.assertAlmostEqual(
            before["magnitude"]["log1p_prcp_mm_mean_1"][n], np.log(4)
        )

    def test_test_rows_do_not_affect_scaling_fits_or_selection(self):
        rng = np.random.default_rng(325)
        n = 240
        sites = ("dry", "wet")
        data = dict(
            year=np.repeat([2017, 2019, 2020], [144, 48, 48]),
            month=np.tile(np.arange(1, 13), n // 12),
            day=rng.integers(1, 365, n),
            site=np.tile(np.repeat(sites, 12), n // 24),
            y=rng.integers(0, 2, n).astype(float),
        )
        blocks = {k: [k] for k in ("joint", "binary", "magnitude")}
        for key in blocks:
            data[key] = rng.normal(size=n)
        p, fitted, chosen = fit(data, blocks, sites)
        test = data["year"] == 2020
        data["y"][test] = 1 - data["y"][test]
        for key in blocks:
            data[key][test] = 1e5
        q, other, selection = fit(data, blocks, sites)
        self.assertEqual(fitted, other)
        self.assertEqual(chosen, selection)
        for name in p:
            np.testing.assert_equal(p[name][~test], q[name][~test])
        for info in fitted.values():
            self.assertEqual(len(info["validation"]), 5)
            self.assertEqual(info["penalty"], GRID[int(np.argmin(info["validation"]))])


if __name__ == "__main__":
    unittest.main()
