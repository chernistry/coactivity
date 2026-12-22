"""Synthetic controls for the history-length study, with no archive access."""

import unittest

import numpy as np

from history_data import MONTH, NETWORK, PULSE, RATE, STARTS, between, contexts, stream, window
from history_methods import fit, month_rate, newton, predict
from history_sim import streams
from history_study import LADDER, LENGTHS, LOW, METHODS, Table, choose, count_ratio, summary
from rare_metrics import metrics


def simulated(name, count, seed=424242, start=2021):
    """Debug streams, never drawn from a seed used for results."""
    return [stream(x, mixture_from=start) for x, _, _ in streams(name, count, seed)]


def ladder_table(p_simple, p_complex, y, years=2, series=3):
    """A table whose month forecast differs from every later ladder method."""
    days = np.arange(STARTS[20], STARTS[20 + years])
    day = np.tile(days, series)
    p = {(m, k): p_simple if m == "month" else p_complex for m in LADDER for k in LENGTHS}
    names = [f"s{i}" for i in range(series)]
    return Table(y, np.repeat(np.arange(series), len(days)), day, np.zeros(series, int), names, p, {}, 2020)


class TestHistoryStudy(unittest.TestCase):
    def test_refusal_needs_32_resolved_days_and_a_recent_one(self):
        for resolved, recent, allowed in ((31, True, False), (32, True, True), (32, False, False)):
            y = np.full(65, np.nan)
            y[np.arange(resolved)] = 0  # days 0-31 of the 64 before day 64
            if recent:
                y[0], y[60] = np.nan, 0
            _, eligible = contexts(y)
            self.assertEqual(np.isfinite(y[:64]).sum(), resolved)
            self.assertEqual(bool(eligible[64]), allowed)
        self.assertFalse(contexts(np.zeros(100))[1][:64].any())

    def test_later_rows_never_change_earlier_forecasts(self):
        data = [x for x, _, _ in streams("bursts", 2, 424242)]
        cut = int(STARTS[21] + 200)  # a day in 2021
        changed = [x.copy() for x in data]
        for x in changed:
            x[cut:] = np.random.default_rng(5).integers(0, 2, len(x) - cut)
        rows = [np.arange(STARTS[21], STARTS[22])] * 2
        before = predict([stream(x, 2021) for x in data], 2021, 3, rows)
        after = predict([stream(x, 2021) for x in changed], 2021, 3, rows)
        self.assertEqual(set(before), set(METHODS))
        early = rows[0] <= cut  # the forecast for day `cut` was issued before it
        for m in METHODS:
            for a, b in zip(before[m], after[m]):
                np.testing.assert_array_equal(a[early], b[early], err_msg=m)
        moved = [m for m in METHODS if not np.array_equal(before[m][0], after[m][0])]
        for m in ("history", "mixture", "rare", "state", "pooled_state_network"):
            self.assertIn(m, moved)  # later contexts do read the changed days
        for m in ("month", "kernel", "season", "season_forget", "pooled_season"):
            self.assertNotIn(m, moved)  # fits stop on 31 December 2020

    def test_monthly_methods_equal_the_released_ones(self):
        from rare_local import cases, predictions
        from history_sites import FIRST
        from datetime import timedelta

        x = next(iter(streams("steady", 1, 424242)))[0]
        dates = [FIRST + timedelta(days=k) for k in range(len(x))]
        _, data = cases(dates, x)
        _, released = predictions(data["train"], data["test"]["x"], data["test"]["month"])
        ours = stream(x)
        rows = between(ours["usable"], 2020, 2026)
        got = predict([ours], 2020, 20, [rows])
        for m in ("rare", "history", "month", "local"):
            np.testing.assert_allclose(got[m][0], released[m], rtol=1e-12, atol=0, err_msg=m)

    def test_newton_reaches_a_stationary_point(self):
        rng = np.random.default_rng(3)
        n, count = 900, 3
        edges = np.array([0, 300, 600])
        x = np.column_stack([np.ones(n), rng.normal(size=(n, 3))])
        y = (rng.random(n) < 0.05).astype(float)
        shared, deviations = np.array([0.0, 0.5, 0.5, 1.0]), np.array([0.25, 4.0])
        w, d = newton(x, y, edges, shared, deviations)
        group = np.repeat(np.arange(count), 300)

        def objective(flat):
            a, b = flat[:4], flat[4:].reshape(count, 2)
            f = x @ a + (x[:, :2] * b[group]).sum(1)
            return (
                (np.logaddexp(0, f) - y * f).sum()
                + np.logaddexp(0, a[0]) - a[0] / 2
                + (shared * a**2).sum() / 2 + (deviations * b**2).sum() / 2
            )

        flat = np.concatenate([w, d.ravel()])
        steps = np.eye(len(flat)) * 1e-5
        slope = [(objective(flat + s) - objective(flat - s)) / 2e-5 for s in steps]
        np.testing.assert_allclose(slope, 0, atol=1e-4)

    def test_quiet_histories_keep_exposure_and_a_positive_rate(self):
        data = simulated("steady", 3)
        train = window(data[0], 2021, 1)
        quiet = data[0]["y"].copy()
        quiet[train] = 0
        rate = month_rate(train, quiet[train])
        self.assertTrue((rate > 0).all())
        self.assertAlmostEqual(rate.max(), 0.5 / (len(train) + 1) * 30 / (30 + 28), delta=1e-4)
        # A stream without events moves towards the group only through its exposure.
        busy = [d["y"][window(d, 2021, 1)] for d in data[1:]]
        days = [train, *[window(d, 2021, 1) for d in data[1:]]]
        inputs = [d["inputs"][t] for d, t in zip([data[0], *data[1:]], days)]
        fits = fit(days, inputs, [quiet[train], *busy], pooled=True)
        at = np.arange(STARTS[21], STARTS[22])
        p = [1 / (1 + np.exp(-f(at, inputs[0][:1].repeat(len(at), 0)))) for f in fits]
        self.assertGreater(p[0].min(), 0)
        self.assertLess(p[0].mean(), min(p[1].mean(), p[2].mean()))
        self.assertGreater(p[0].mean(), 0.5 / (len(train) + 1) / 3)

    def test_slopes_never_turn_negative(self):
        rng = np.random.default_rng(8)
        n = 3000
        inputs = np.column_stack([rng.normal(-4, 0.5, n), rng.random(n), rng.normal(-5, 1, n)])
        y = (rng.random(n) < np.where(inputs[:, RATE] > -4, 0.005, 0.05)).astype(float)
        f = fit([np.arange(n)], [inputs], [y], columns=(RATE, PULSE, NETWORK))[0]
        low, high = inputs.copy(), inputs.copy()
        high[:, RATE] += 1
        self.assertTrue((f(np.arange(n), high) >= f(np.arange(n), low) - 1e-12).all())

    def test_choice_keeps_the_simplest_unless_clearly_beaten(self):
        rng = np.random.default_rng(1)
        n = 3 * (STARTS[22] - STARTS[20])
        q = np.where(np.sin(np.arange(n) / 40) > 0, 0.08, 0.004)
        y = (rng.random(n) < q).astype(float)
        flat = np.full(n, q.mean())
        same = choose({"a": ladder_table(flat, flat, y), "b": ladder_table(flat, flat, y)})
        self.assertEqual(same["selected"], "month")
        better = choose({"a": ladder_table(flat, q, y), "b": ladder_table(flat, flat, y)})
        self.assertEqual(better["selected"], "season")
        # A gain on one dataset cannot excuse a clear loss on the other.
        mixed = choose({"a": ladder_table(flat, q, y), "b": ladder_table(q, flat, y)})
        self.assertEqual(mixed["selected"], "month")

    def test_summary_keeps_released_bins_and_counts(self):
        rng = np.random.default_rng(2)
        p = rng.beta(0.3, 30, 5000)
        y = (rng.random(5000) < p).astype(float)
        out = summary(y, p, tables=True)
        old = metrics(y, p)
        self.assertEqual(out["ece"], old["ece"])
        self.assertEqual(sum(r[2] for r in out["bins_low"]), 5000)
        self.assertEqual(sum(r[3] for r in out["bins_low"]), int(y.sum()))
        self.assertTrue((np.diff(LOW) > 0).all())
        self.assertEqual(count_ratio(0, 2.0)[:2], [0.0, 0.0])
        self.assertAlmostEqual(count_ratio(0, 1.0)[2], 3.6889, places=3)

    def test_simulator_reports_the_probability_it_used(self):
        for name in ("steady", "bursts", "shared_clock", "narrow_season"):
            total = np.zeros(3)
            for recorded, y, q in streams(name, 6, 424242):
                seen = np.isfinite(recorded)
                np.testing.assert_array_equal(recorded[seen], y[seen])
                total += y.sum(), q.sum(), (q * (1 - q)).sum()
            self.assertLess(abs(total[0] - total[1]), 5 * np.sqrt(total[2]), name)
        self.assertEqual(len(MONTH), STARTS[-1])


if __name__ == "__main__":
    unittest.main()
