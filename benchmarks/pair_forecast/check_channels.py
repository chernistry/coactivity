"""Synthetic controls for the two-signal study, with no archive access."""

from datetime import timedelta
import unittest

import numpy as np

from coactivity.channels import forecast_channels
import channel_sim
from channel_methods import METHODS, packaged, predict
from channel_study import CONTRASTS, LADDER, paired
from history_data import STARTS, between
from history_sites import FIRST
from history_study import tabulate

SEED = 424242  # a debug seed, never used for results


def data(name, places=3, first=2021):
    members = channel_sim.group(name, SEED, 0)[:places]
    return members, [paired(a, b, first) for a, b, *_ in members]


def episodes(a, b, day):
    """The 64 windows before `day` as public episodes."""
    rows = []
    for k in range(day - 64, day):
        window = [f"{FIRST + timedelta(days=int(j))}T00:00:00Z" for j in (k, k + 1)]

        def side(v):
            return dict(covered=[] if np.isnan(v) else [window], events=[window] if v == 1 else [])

        rows.append(dict(episode_id=f"day-{k}", window=window, a=side(a[k]), b=side(b[k])))
    return rows


class TestChannelStudy(unittest.TestCase):
    def test_future_outages_do_not_decide_group_membership(self):
        # A complete outage at B after the forecast date cannot change A's fit.
        def measure(missing):
            day = np.arange(STARTS[-1])
            records = {}
            for name in ("a", "b"):
                known = np.ones(len(day), dtype=bool)
                if missing and name == "b":
                    known[STARTS[20]:] = False
                records[name] = dict(y=np.where(known, 0.0, np.nan), usable=known, eligible=known)

            class Serial:
                map = staticmethod(map)

            def count_members(job):
                group, _, _, rows = job
                return {"month": np.full(sum(map(len, rows)), 1 / (len(group) + 1))}

            table, _ = tabulate({"group": records}, Serial, range(2020, 2021), count_members, ("month",))
            return {k: values[table.series == 0] for k, values in table.p.items()}

        former, latter = measure(False), measure(True)
        for k in former:
            self.assertEqual(len(former[k]), 366)
            np.testing.assert_array_equal(former[k], latter[k], err_msg=str(k))

    def test_later_rows_never_change_earlier_forecasts(self):
        members, before = data("persistent")
        cut = int(STARTS[21] + 200)
        rng = np.random.default_rng(6)
        after = []
        for a, b, *_ in members:
            a, b = a.copy(), b.copy()
            a[cut:], b[cut:] = rng.integers(0, 2, (2, len(a) - cut))
            after.append(paired(a, b, 2021))
        rows = [between(x["eligible"] & y["eligible"], 2021, 2022) for x, y in zip(before, after)]
        old, new = predict(before, 2021, 3, rows), predict(after, 2021, 3, rows)
        self.assertEqual(set(old), set(METHODS))
        for m in METHODS:
            for r, x, y in zip(rows, old[m], new[m]):
                self.assertGreater((r <= cut).sum(), 150)
                np.testing.assert_array_equal(x[r <= cut], y[r <= cut], err_msg=m)
        moved = [m for m in METHODS if not np.array_equal(old[m][0], new[m][0])]
        for m in ("channels", "channels_alone", "all_signals"):
            self.assertIn(m, moved)

    def test_study_equals_the_package_on_public_episodes(self):
        members, streams = data("hidden_gaps")
        group = packaged(streams, STARTS[18], STARTS[21], 2021)
        rows = [between(s["eligible"], 2021, 2022) for s in streams]
        ours = predict(streams, 2021, 3, rows)["all_signals"]
        compared = 0
        for i, (a, b, *_) in enumerate(members):
            for j in range(0, len(rows[i]), 40):
                day = int(rows[i][j])
                end = f"{FIRST + timedelta(days=day)}T00:00:00Z"
                result = forecast_channels(
                    episodes(a, b, day), actors=("a", "b"), as_of=end, model=group, place=str(i)
                )
                self.assertIsNone(result.reason)
                self.assertAlmostEqual(result.probability, ours[i][j], places=12)
                compared += 1
        self.assertGreater(compared, 15)

    def test_swapping_the_signals_changes_nothing(self):
        _, streams = data("common_cause")
        swapped = [paired(s["b"], s["a"], 2021) for s in streams]
        rows = [between(s["eligible"], 2021, 2022) for s in streams]
        one, two = predict(streams, 2021, 1, rows), predict(swapped, 2021, 1, rows)
        for m in ("channels", "channels_alone", "all_signals", "pooled_state"):
            for x, y in zip(one[m], two[m]):
                np.testing.assert_allclose(x, y, rtol=1e-4, err_msg=m)

    def test_simulator_reports_the_probability_it_used(self):
        for name in channel_sim.SCENARIOS:
            total = np.zeros(3)
            for a, b, true_a, true_b, both in channel_sim.group(name, SEED, 0):
                for recorded, x in ((a, true_a), (b, true_b)):
                    seen = np.isfinite(recorded)
                    np.testing.assert_array_equal(recorded[seen], x[seen])
                self.assertTrue(((both >= 0) & (both <= 1)).all())
                total += (true_a * true_b).sum(), both.sum(), (both * (1 - both)).sum()
            self.assertLess(abs(total[0] - total[1]), 5 * np.sqrt(total[2]), name)

    def test_plackett_table_has_the_requested_margins_and_odds_ratio(self):
        p, q = np.meshgrid(np.linspace(0.001, 0.9, 40), np.linspace(0.001, 0.9, 40))
        for tie in (0.05, 0.5, 1, 1 + 1e-9, 3, 20):
            both = channel_sim.plackett(p, q, tie)
            self.assertTrue((both >= np.maximum(0, p + q - 1) - 1e-12).all())
            self.assertTrue((both <= np.minimum(p, q) + 1e-12).all())
            odds = both * (1 - p - q + both) / ((p - both) * (q - both))
            np.testing.assert_allclose(odds, tie, rtol=1e-6)

    def test_ladder_and_contrasts_name_known_methods(self):
        self.assertLessEqual(set(LADDER), set(METHODS))
        self.assertLessEqual({m for pair in CONTRASTS.values() for m in pair}, set(METHODS))


if __name__ == "__main__":
    unittest.main()
