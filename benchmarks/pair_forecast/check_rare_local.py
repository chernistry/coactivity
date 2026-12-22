"""Synthetic controls for local calibration, with no archive access."""

from datetime import timedelta
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from rare_local import AS_OF, ORIGIN, STATIONS, cases, predictions, run


class Archives:
    """Mock .dly reads with one site wet only in January, all other sites dry."""

    def __truediv__(self, filename):
        site = Path(filename).stem
        rows = []
        for year, months in ((2018, [11, 12]), (2019, range(1, 13)), (2020, [1, 2])):
            for m in months:
                for field in ("TMAX", "PRCP"):
                    positive = m == 1 and site == STATIONS[0]
                    cell = "  250   " if positive else "  249   "
                    rows.append(f"{site}{year}{m:02}{field}" + cell * 31)
        return SimpleNamespace(read_bytes=lambda: "\n".join(rows).encode("ascii"))


class TestRareLocal(unittest.TestCase):
    def test_real_maps_at_minimum_support_with_no_events(self):
        months = np.repeat(np.arange(1, 13), 32)
        train = dict(
            month=months,
            x=np.zeros((len(months), 64)),
            y=np.zeros(len(months)),
        )
        cells, pred = predictions(train, np.zeros((12, 64)), np.arange(1, 13))
        self.assertEqual(cells["1"], dict(n=32, positive=0))
        # Constant inputs give zero centered logits. Only the intercept is fit.
        prior = 0.5 / (len(months) + 1)
        np.testing.assert_allclose(pred["site"], prior)
        np.testing.assert_allclose(pred["local"], 30 * prior / (32 + 30))
        np.testing.assert_allclose(pred["local"], pred["month"])

    def test_split_support_and_held_out_leakage(self):
        dates = [ORIGIN + timedelta(days=i) for i in range(-500, 400)]
        y = np.zeros(len(dates))
        y[0] = 1
        y[100:109] = np.nan
        counts, before = cases(dates, y)
        self.assertEqual(counts["train"]["total"], 500 - 64)
        self.assertEqual(counts["train"]["positive"], 0)
        self.assertEqual(counts["train"]["missing_target"], 9)
        self.assertEqual(counts["train"]["abstain"], 1)
        self.assertEqual(counts["train"]["scored"], 426)
        self.assertEqual(before["train"]["x"][0, 0], 1)
        self.assertEqual(counts["test"]["total"], 400)
        self.assertEqual(before["test"]["groups"][366], 12)
        y[500:] = 1
        _, after = cases(dates, y)
        for key in before["train"]:
            np.testing.assert_equal(before["train"][key], after["train"][key])
        np.testing.assert_equal(before["test"]["x"][0], after["test"]["x"][0])
        self.assertEqual(after["test"]["x"][1, -1], 1)

    def test_months_fit_only_their_own_training_rows(self):
        months = np.tile(np.arange(1, 13), 2)
        y = np.zeros(24)
        y[[0, 12, 2]] = 1
        x = np.zeros((24, 64))
        x[:, -1] = y
        train = dict(month=months, y=y, x=x)
        calls = []

        def fit(p, outcomes, **kwargs):
            np.testing.assert_equal(p, outcomes * 0.1)
            calls.append((outcomes.copy(), kwargs))
            return SimpleNamespace(calibrate=lambda q: np.full(len(q), outcomes.mean()))

        test_months = np.array([3, 1, 2, 1])
        with (
            patch("coactivity.rare._predict", lambda x: 0.1 * x[:, -1]),
            patch("coactivity.rare.fit_rare_calibration", fit, create=True),
        ):
            cells, pred = predictions(train, np.ones((4, 64)), test_months)
        self.assertEqual(len(calls), 13)
        self.assertEqual(AS_OF, "2020-01-01T00:00:00Z")
        self.assertEqual(calls[0][1], dict(as_of=AS_OF))
        np.testing.assert_equal(calls[0][0], y)
        prior = 3.5 / 25
        for m, (outcomes, kwargs) in enumerate(calls[1:], 1):
            self.assertEqual(kwargs, dict(as_of=AS_OF, prior_rate=prior))
            np.testing.assert_equal(outcomes, y[months == m])
        self.assertEqual(cells["2"], dict(n=2, positive=0))
        np.testing.assert_equal(pred["local"], [0.5, 1, 0, 1])
        np.testing.assert_equal(pred["site"], np.full(4, 3 / 24))
        np.testing.assert_equal(pred["rare"], np.full(4, 0.1))
        np.testing.assert_allclose(
            pred["month"], (np.array([1, 2, 0, 2]) + 30 * prior) / 32
        )

    def test_site_isolation_and_comparisons(self):
        def fit(p, y, *, as_of, prior_rate=None):
            self.assertEqual(as_of, AS_OF)
            self.assertEqual(p.shape, y.shape)
            rate = y.mean() if prior_rate is None else (y.mean() + prior_rate) / 2
            return SimpleNamespace(calibrate=lambda q: np.full(len(q), rate))

        with patch("coactivity.rare.fit_rare_calibration", fit, create=True):
            report = run(Archives())
        json.dumps(report, allow_nan=False)
        self.assertEqual(report["counts"]["train"]["total"], 8 * (7305 - 64))
        self.assertEqual(report["counts"]["test"]["total"], 8 * 2192)
        self.assertEqual(report["counts"]["test"]["scored"], 8 * 60)
        self.assertEqual(report["counts"]["test"]["positive"], 31)
        self.assertEqual(
            set(report["models"]), {"rare", "history", "month", "site", "local"}
        )
        self.assertEqual(set(report["paired"]), set(report["models"]) - {"local"})
        self.assertAlmostEqual(
            report["primary"]["brier"], report["paired"]["rare"]["delta"]
        )
        self.assertAlmostEqual(
            report["primary"]["ece"],
            report["models"]["local"]["ece"] - report["models"]["rare"]["ece"],
        )
        for site in STATIONS:
            record = report["records"][site]
            raw = (Archives() / (site + ".dly")).read_bytes()
            self.assertEqual(record["file_sha256"], hashlib.sha256(raw).hexdigest())
            models = report["by_site"][site]
            self.assertEqual(set(report["paired_by_site"][site]), set(report["paired"]))
            self.assertEqual(len(record["training_months"]), 12)
            self.assertEqual(record["training_months"]["2"], dict(n=28, positive=0))
            n = 61 + 365 - 32
            k = 31 if site == STATIONS[0] else 0
            self.assertEqual(record["counts"]["train"]["scored"], n)
            self.assertAlmostEqual(models["site"]["mean"], k / n)
            self.assertAlmostEqual(
                models["local"]["mean"], (k / 60 + (k + 0.5) / (n + 1)) / 2
            )
            self.assertIn("logloss", models["local"])
            self.assertNotIn("reliability", models["local"])


if __name__ == "__main__":
    unittest.main()
