"""Independent checks of the two causal binary forecasting rules."""

from datetime import datetime, timedelta, timezone
from itertools import product
import math
import unittest

import numpy as np

from coactivity.online import (
    _changepoint_path,
    _mixture_path,
    forecast_online,
    online_predictions,
)
from coactivity.schema import ContractError


def _enumerate_changes(history):
    """Sum over every possible partition, including a reset after the last bin."""
    total = numerator = 0.0
    for resets in product((False, True), repeat=len(history)):
        mass = (1 / 12) ** sum(resets) * (11 / 12) ** resets.count(False)
        one = zero = 0.5
        for y, reset in zip(history, resets):
            if not math.isnan(y):
                mass *= (one if y else zero) / (one + zero)
                one += y
                zero += 1 - y
            if reset:
                one = zero = 0.5
        total += mass
        numerator += mass * one / (one + zero)
    return numerator / total


def _scalar_mixture(history, cp):
    """Rescan each prefix directly, without incremental transition counters."""
    prior = [0.15, 0.1, 0.1, 0.1, 0.1, 0.1, 0.15] + [0.2 / 19] * 19
    weights = prior
    out = []
    for t in range(len(history) + 1):
        past = history[:t]
        known = [(t - j - 1, y) for j, y in enumerate(past) if not math.isnan(y)]
        rate = (sum(y for _, y in known) + 0.5) / (len(known) + 1)
        experts = [rate]
        for half in (1, 4):
            weighted = [(2 ** (-age / half), y) for age, y in known]
            experts.append(
                (sum(w * y for w, y in weighted) + rate)
                / (sum(w for w, _ in weighted) + 1)
            )
        experts.append(cp[t])
        if t and not math.isnan(past[-1]):
            experts.extend([0.8, 0.2] if past[-1] else [0.2, 0.8])
        else:
            experts.extend([rate, rate])
        for lag in range(1, 21):
            if lag > t or math.isnan(past[-lag]):
                experts.append(rate)
                continue
            targets = [
                y
                for source, y in zip(past, past[lag:])
                if source == past[-lag] and not math.isnan(y)
            ]
            experts.append((sum(targets) + 0.5) / (len(targets) + 1))
        out.append(sum(p * w for p, w in zip(experts, weights)))
        if t < len(history):
            y = history[t]
            if not math.isnan(y):
                weights = [w * (p if y else 1 - p) for p, w in zip(experts, weights)]
            total = sum(weights)
            weights = [0.975 * w / total + 0.025 * a for w, a in zip(weights, prior)]
    return out


def _payload(history):
    time = datetime(2000, 1, 1, tzinfo=timezone.utc)
    episodes = []
    for i, y in enumerate(history):
        end = time + timedelta(hours=1)
        interval = [time.isoformat(), end.isoformat()]
        covered = [] if math.isnan(y) else [interval]
        events = [interval] if y == 1 else []
        episodes.append(
            dict(
                episode_id=f"slot-{i}",
                window=interval,
                a=dict(covered=covered, events=events),
                b=dict(covered=covered, events=events),
            )
        )
        time = end
    return dict(
        episodes=episodes, actors=["clock-a", "clock-b"], as_of=time.isoformat()
    )


class TestOnline(unittest.TestCase):
    def test_changepoint_matches_partition_oracle_with_gaps(self):
        h = [1, 1, np.nan, 0, 0, 0, np.nan, 1]
        oracle = [_enumerate_changes(h[:t]) for t in range(len(h) + 1)]
        np.testing.assert_allclose(
            _changepoint_path(np.array([h]))[0], oracle, atol=1e-14, rtol=0
        )

    def test_all_lags_match_direct_prefix_recounts(self):
        h = ([0, 1, 0, np.nan, 1, np.nan, 0] * 10)[:64]
        x = np.array([h])
        cp = _changepoint_path(x)
        oracle = _scalar_mixture(h, cp[0])
        np.testing.assert_allclose(_mixture_path(x, cp)[0], oracle, atol=1e-14, rtol=0)

    def test_future_edits_never_change_prefix_predictions(self):
        x = np.tile(np.arange(64) % 2, (2, 1)).astype(float)
        x[1, 23:] = np.nan
        cp = _changepoint_path(x)
        for path in (cp, _mixture_path(x, cp)):
            np.testing.assert_array_equal(path[0, :24], path[1, :24])
            self.assertNotEqual(path[0, 24], path[1, 24])

    def test_batch_independence_symmetry_and_missingness(self):
        x = np.zeros((514, 64))
        x[1, ::3] = 1
        x[1, 1::5] = np.nan
        x[2] = 1 - x[1]
        x[512] = x[1]
        x[513] = np.nan
        for p in online_predictions(x).values():
            self.assertEqual(p.shape, (514,))
            self.assertTrue(((p > 0) & (p < 1)).all())
            self.assertAlmostEqual(p[1] + p[2], 1)
            self.assertAlmostEqual(p[1], p[512])
            self.assertAlmostEqual(p[513], 0.5)
            self.assertLess(p[0], 0.5)

    def test_invalid_inputs(self):
        for x in (
            np.zeros(64),
            np.zeros((1, 63)),
            [[2] * 64],
            [[np.inf] * 64],
            [["1"] * 64],
            np.ma.masked_all((1, 64)),
        ):
            with self.assertRaises(ContractError):
                online_predictions(x)
        with self.assertRaisesRegex(ContractError, "unknown_online_method"):
            forecast_online(**_payload([1] * 64), method="other")

    def test_public_receipts_support_and_cutoff(self):
        h = [1, np.nan, 0, np.nan] * 16
        data = _payload(h)
        estimates = online_predictions([h])
        records = []
        for method in ("mixture", "changepoint"):
            record = forecast_online(**data, method=method)
            self.assertEqual(record.observed, 32)
            self.assertAlmostEqual(record.probability, estimates[method][0])
            self.assertEqual(record, forecast_online(**data, method=method))
            records.append(record)
            for history, reason in (
                ([np.nan] * 33 + [1] * 31, "insufficient_observation"),
                ([1] * 56 + [np.nan] * 8, "stale_history"),
            ):
                abstain = forecast_online(**_payload(history), method=method)
                self.assertEqual(abstain.reason, reason)
                self.assertIsNone(abstain.probability)
        self.assertNotEqual(records[0].model_sha256, records[1].model_sha256)
        self.assertNotEqual(
            records[0].snapshot.provenance_id, records[1].snapshot.provenance_id
        )
        self.assertEqual(forecast_online(**data), records[0])
        data["as_of"] = data["episodes"][-1]["window"][0]
        with self.assertRaisesRegex(ContractError, "unaligned_or_future_window"):
            forecast_online(**data)
