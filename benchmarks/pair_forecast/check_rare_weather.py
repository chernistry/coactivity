"""Synthetic controls for the retrospective rare-event weather benchmark."""

from datetime import timedelta
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from rare_weather import ORIGIN, STATIONS, cases, joint, run


def days(before, after):
    return [ORIGIN + timedelta(days=i) for i in range(-before, after)]


class TestRareWeather(unittest.TestCase):
    def test_thresholds_and_partial_days(self):
        high = np.array([25, 24.9, 25, 24.9, np.nan, 25, np.nan, np.nan])
        rain = np.array([25, 25, 24.9, np.nan, 24.9, np.nan, 25, np.nan])
        np.testing.assert_equal(
            joint(high, rain), [1, 0, 0, 0, 0, np.nan, np.nan, np.nan]
        )
        with self.assertRaises(ValueError):
            joint(high, -rain)

    def test_target_and_future_cannot_enter_windows_or_month_reference(self):
        dates = days(365, 400)
        y = np.zeros(len(dates))
        y[0] = 1
        y[1] = np.nan
        _, before = cases(dates, y)
        y[365 + 9 :] = 1
        _, after = cases(dates, y)
        np.testing.assert_equal(before["x"][:10], after["x"][:10])
        self.assertEqual(after["x"][10, -1], 1)
        np.testing.assert_equal(before["month"], after["month"])
        site = 1.5 / 365
        self.assertAlmostEqual(after["month"][0], (1 + 30 * site) / (30 + 30))
        self.assertAlmostEqual(after["month"][31], 30 * site / (28 + 30))
        self.assertEqual(after["month"][0], after["month"][366])
        np.testing.assert_equal(after["groups"][[0, 31, 366]], [0, 1, 12])

    def test_elapsed_gaps_and_support_boundaries(self):
        # Day zero has exactly 32 resolved bins, one of which is day -8.
        y = np.full(64 + 3, np.nan)
        y[1:32] = 0
        y[56] = 1
        y[65:] = 1
        counts, rows = cases(days(64, 3), y)
        # Day zero's target is absent. Day one lacks recent history, day two
        # uses day one plus 31 older readings and preserves the day zero gap.
        self.assertEqual(
            counts, dict(total=3, missing_target=1, abstain=1, scored=1, positive=1)
        )
        np.testing.assert_equal(rows["x"][0], y[2:66])
        y[64] = 0
        self.assertEqual(cases(days(64, 3), y)[0]["scored"], 3)
        y[1] = np.nan
        self.assertEqual(cases(days(64, 3), y)[0]["abstain"], 1)

    def test_aligned_site_and_pooled_reports(self):
        # Only a few months have readings. The archive parser fills every other
        # reporting day, including the leap days, with missing channels.
        def archive(site):
            rows = []
            for month in ("201910", "201911", "201912", "202001"):
                for element in ("TMAX", "PRCP"):
                    v = 250 if month == "202001" or site == STATIONS[0] else 249
                    rows.append(site + month + element + f"{v:5}   " * 31)
            return "\n".join(rows).encode("ascii")

        calls = []

        def predict(x, calibrated=True):
            calls.append(calibrated)
            self.assertEqual(x.shape, (8 * 31, 64))
            return np.full(len(x), 0.2 if calibrated else 0.3)

        def metrics(y, p):
            self.assertEqual(y.shape, p.shape)
            return dict(n=len(y), mean=float(p.mean()), reliability=[])

        def paired(y, p, baseline, groups):
            self.assertEqual(y.shape, baseline.shape)
            np.testing.assert_equal(y, np.ones(8 * 31))
            np.testing.assert_equal(p, np.full(8 * 31, 0.2))
            np.testing.assert_equal(groups, np.zeros(8 * 31))
            return dict(delta=float(np.mean((p - y) ** 2 - (baseline - y) ** 2)))

        modules = {
            "coactivity.rare": SimpleNamespace(_predict=predict),
            "rare_metrics": SimpleNamespace(metrics=metrics, paired=paired),
        }

        class Archives:
            def __truediv__(self, filename):
                site = Path(filename).stem
                return SimpleNamespace(read_bytes=lambda: archive(site))

        with patch.dict(sys.modules, modules):
            report = run(Archives())
        json.dumps(report, allow_nan=False)
        self.assertEqual(calls, [False, True])
        self.assertEqual(report["counts"]["total"], 8 * 2192)
        self.assertEqual(report["counts"]["missing_target"], 8 * (2192 - 31))
        self.assertEqual(report["counts"]["scored"], 8 * 31)
        self.assertEqual(set(report["records"]), set(STATIONS))
        self.assertEqual(set(report["paired"]), set(report["models"]) - {"rare"})
        self.assertEqual(len(report["paired"]), 5)
        self.assertIn("reliability", report["models"]["rare"])
        for site in STATIONS:
            record = report["records"][site]
            self.assertEqual(
                record["file_sha256"], hashlib.sha256(archive(site)).hexdigest()
            )
            models = report["by_site"][site]
            self.assertNotIn("reliability", models["rare"])
            k = 92 if site == STATIONS[0] else 0
            self.assertAlmostEqual(models["month"]["mean"], (k + 0.5) / 93)
            # The other sites accumulate 0, 1, ..., 30 hits in January.
            mean_hits = 64 if site == STATIONS[0] else 15
            self.assertAlmostEqual(models["history"]["mean"], (mean_hits + 0.5) / 65)


if __name__ == "__main__":
    unittest.main()
