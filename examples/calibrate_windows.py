"""Run python -m examples.calibrate_windows for a fixed synthetic rotation check.

Each service occupies eight uniformly chosen distinct periods with a fixed
phase law. Under the global null these choices are mutually independent.
The probability of an occupied set and its phase marks is invariant under
each whole-period rotation, including the wrap. Mixed panels plant overlap
only in A/B. C/D remains independent. Truth is assigned by the generating
law before observing the scores, including when the planted overlap is weak.

All counts use the real elapsed-time API and one BY family per panel. This
checks these two laws only. The shared activity step is a counterexample
outside the null, never a calibration or recovery trial.
"""

from datetime import datetime, timedelta, timezone
import json
from math import log, sqrt
from random import Random

from scipy.stats import binomtest

from coactivity.schema import Event, TimeQuality
from coactivity.windows import window_run

SEED = 73519
PERIODS = 192
PERIOD_SECONDS = 60
ACTIVE = 8
PAIRS = (("A", "B"), ("C", "D"))
WINDOWS = (1, 4)
ALPHA = 0.05
PLANT_RATE = 0.6
START = datetime(2025, 1, 1, tzinfo=timezone.utc)
STOP = START + timedelta(seconds=PERIODS * PERIOD_SECONDS)


def _event(actor, period, phase):
    stamp = START + timedelta(seconds=period * PERIOD_SECONDS + phase)
    return Event(
        f"{actor}-{period}",
        actor,
        stamp,
        stamp,
        "service_tick",
        time_quality=TimeQuality("event", 1),
        provenance_id="synthetic_schedule",
    )


def _panel(replicate, planted):
    rng = Random(2 * (SEED + replicate) + int(planted))
    periods = range(PERIODS)
    rows = []
    for left, right in PAIRS:
        occupied = rng.sample(periods, ACTIVE)
        if planted and left == "A":
            shared = [k for k in occupied if rng.random() < PLANT_RATE]
            remaining = sorted(set(periods).difference(occupied))
            partner = shared + rng.sample(remaining, ACTIVE - len(shared))
        else:
            partner = rng.sample(periods, ACTIVE)
        rows.extend(_event(left, k, 10) for k in occupied)
        rows.extend(_event(right, k, rng.choice((11, 13))) for k in partner)
    return rows


def _run(rows, complete=True, *, period_seconds=PERIOD_SECONDS):
    return window_run(
        rows,
        PAIRS,
        start=START,
        stop=STOP,
        period_seconds=period_seconds,
        windows_seconds=WINDOWS,
        coverage_complete=complete,
    )


def _metrics(run, planted):
    cells = {
        (r.null_model.parameters["actors"], r.null_model.parameters["window_us"]): r
        for r in run.results
    }
    declared = {(pair, w * 1_000_000) for pair in PAIRS for w in WINDOWS}
    if (
        set(cells) != declared
        or len(run.results) != len(declared)
        or any(r.q_value is None for r in run.results)
    ):
        raise ValueError("calibration_requires_complete_declared_family")
    chosen = {key for key, r in cells.items() if r.q_value <= ALPHA}
    recovered = {key for key in chosen if planted and key[0] == PAIRS[0]}
    false = len(chosen) - len(recovered)
    return {
        "false": false,
        "selected": len(chosen),
        "fdp": false / max(1, len(chosen)),
        "recovered": bool(recovered),
    }


def _binary(hits, n):
    ci = binomtest(hits, n).proportion_ci(confidence_level=0.95, method="exact")
    return dict(
        hits=hits, panels=n, rate=hits / n, ci95=[float(ci.low), float(ci.high)]
    )


def _mixed_summary(panels):
    # Panels are independent. Correlated windows within a panel are never
    # counted as independent trials. FDP is in [0,1] and need not be binary.
    n = len(panels)
    mean = sum(m["fdp"] for m in panels) / n
    radius = sqrt(log(40) / (2 * n))
    return {
        "mean_fdp": {
            "value": mean,
            "hoeffding_ci95": [max(0.0, mean - radius), min(1.0, mean + radius)],
        },
        "any_false": _binary(sum(m["false"] > 0 for m in panels), n),
        "planted_pair_recovery": _binary(sum(m["recovered"] for m in panels), n),
    }


def _controls():
    # Holding support fixed, contrast an evenly repeating scheduler with a
    # shared late activity step. All 192 periods are observed in both cases.
    rng = Random(SEED + 1_000_000)

    def events(cycles):
        return [
            _event(actor, k, 10 + rng.randrange(2)) for actor in "ABCD" for k in cycles
        ]

    cadence = PERIODS // ACTIVE
    even = events(range(0, PERIODS, cadence))
    late = events(range(PERIODS - ACTIVE, PERIODS))
    # This separate control emits once per 24 minutes. Condition on that
    # known cadence. Rotating by single minutes would move the schedule.
    fixed = _run(even, period_seconds=cadence * PERIOD_SECONDS)
    drift = _run(late)
    incomplete = _run(
        even[:-1], complete=False, period_seconds=cadence * PERIOD_SECONDS
    )
    return {
        "periodic_scheduler_period_seconds": cadence * PERIOD_SECONDS,
        "periodic_scheduler_p": [r.p_value for r in fixed.results],
        "misspecified_minute_p": [r.p_value for r in _run(even).results],
        "incomplete_abstentions": sum(
            r.p_value is None
            and r.q_value is None
            and "incomplete_coverage" in r.warnings
            for r in incomplete.results
        ),
        "shared_activity_step": {
            "valid_rotation_null": False,
            "reason": "A fixed late activity interval moves under rotation.",
            "p": [r.p_value for r in drift.results],
            "by_selected": _metrics(drift, False)["selected"],
        },
    }


def calibrate(replicates=128):
    """Summarize panel-level error and recovery. Intervals are pointwise."""
    if type(replicates) is not int or not 1 <= replicates <= 10_000:
        raise ValueError("replicates must be an integer in [1, 10000]")
    null = [_metrics(_run(_panel(i, False)), False) for i in range(replicates)]
    mixed = [_metrics(_run(_panel(i, True)), True) for i in range(replicates)]
    return {
        "design": dict(
            seed=SEED,
            periods=PERIODS,
            period_seconds=PERIOD_SECONDS,
            active=ACTIVE,
            pairs=PAIRS,
            windows_seconds=WINDOWS,
            correction="by",
            alpha=ALPHA,
            planted_share_probability=PLANT_RATE,
        ),
        "global_null_fdr": _binary(sum(m["selected"] > 0 for m in null), replicates),
        "mixed": _mixed_summary(mixed),
        "controls": _controls(),
        "scope": "Synthetic laws only. Intervals concern independent panels, not individual windows. Drift violates invariance.",
    }


if __name__ == "__main__":
    print(json.dumps(calibrate(), sort_keys=True, indent=2, allow_nan=False))
