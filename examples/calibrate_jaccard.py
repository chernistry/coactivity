"""Calibrate circular-shift Jaccard inference on six synthetic activity laws.

Run the frozen 500-panel design with the installed package or with
`PYTHONPATH=.` from the repository root.

    python examples/calibrate_jaccard.py --output calibration.json

The command writes a summary and a sibling `calibration-panels.csv`. Use
`--replicates 10` for a smoke run over the first ten seeds of each case.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy.stats import binomtest

from coactivity import TemporalAnalyzer

SEED = 20261220
REPLICATES = 500
DAYS = 128
HOURS_PER_DAY = 24
STEPS = DAYS * HOURS_PER_DAY
ACCOUNTS = 3
DRAWS = 999
ALPHA = 0.05
FDR_METHOD = "by"
FREQUENCY = "1h"
GRID_START = "2026-01-01"
CONFIDENCE = 0.95
BOOTSTRAP_REPLICATES = 2000
COMPLETE_NULL_UPPER = 0.08
RECALL_LOWER = 0.80

DATA_STREAM, MASK_STREAM, SHIFT_STREAM, BOOTSTRAP_STREAM = range(4)
PAIRS = tuple(combinations(range(ACCOUNTS), 2))
PRESPECIFIED_PAIR = (0, 1)
PAIR_LABELS = {pair: f"{pair[0]}-{pair[1]}" for pair in PAIRS}

# The position in this tuple is the case ID used in SeedSequence.
CASES = (
    (
        "iid",
        "Independent Bernoulli(0.08) series",
        "Exchangeable complete null",
    ),
    (
        "circular_bursts",
        "Circular OR of independent Bernoulli(0.02) starts at lags 0 through 3, "
        "followed by independent uniform column rotations",
        "Group-invariant complete null",
    ),
    (
        "shared_schedule",
        "Independent hourly Bernoulli draws with probability 0.75 at UTC hours "
        "10 and 11 and 0.005 otherwise",
        "Flag frequency under a misspecified unrestricted shift null",
    ),
    (
        "shared_shock",
        "A common daily peak rate of 0.15 or 0.95 with equal probability at UTC "
        "hours 10 and 11, background rate 0.005, and conditionally independent draws",
        "Flag frequency under marginal dependence from the common daily rate",
    ),
    (
        "strong_pair",
        "The first two columns share Bernoulli(0.08) latent activity with "
        "independent Bernoulli(0.005) OR noise. The third is independent Bernoulli(0.08)",
        "Planted-pair recall and mixed-family false discovery proportion",
    ),
    (
        "missing",
        "Independent Bernoulli(0.08) series with 5% MCAR in the last column "
        "and its entire first UTC day masked",
        "Eligibility and joint support under missingness",
    ),
)

CSV_FIELDS = (
    "case_id",
    "case",
    "replicate",
    "shift_seed",
    "raw_pair_01_pvalue",
    "raw_pair_01_reject",
    "selected_by_pairs",
    "by_rejections",
    "false_discoveries",
    "true_hits",
    "eligible_pairs",
    "tested_pairs",
    "support_01",
    "support_02",
    "support_12",
)


def _rng(case_id: int, replicate: int, stream: int) -> np.random.Generator:
    entropy = np.random.SeedSequence([SEED, case_id, replicate, stream])
    return np.random.Generator(np.random.PCG64(entropy))


def _shift_seed(case_id: int, replicate: int) -> int:
    # Pack the four uint32 entropy words for the public integer seed argument.
    return SEED | (case_id << 32) | (replicate << 64) | (SHIFT_STREAM << 96)


def _activity_values(case_id: int, replicate: int) -> np.ndarray:
    case = CASES[case_id][0]
    rng = _rng(case_id, replicate, DATA_STREAM)
    if case == "circular_bursts":
        starts = rng.random((STEPS, ACCOUNTS)) < 0.02
        active = starts.copy()
        for lag in range(1, 4):
            active |= np.roll(starts, lag, axis=0)
        for column, shift in enumerate(rng.integers(0, STEPS, size=ACCOUNTS)):
            active[:, column] = np.roll(active[:, column], shift)
        return active
    if case in ("shared_schedule", "shared_shock"):
        rates = np.full((DAYS, HOURS_PER_DAY), 0.005)
        if case == "shared_schedule":
            rates[:, 10:12] = 0.75
        else:
            rates[:, 10:12] = rng.choice([0.15, 0.95], size=DAYS)[:, None]
        return rng.random((STEPS, ACCOUNTS)) < rates.reshape(-1, 1)
    if case == "strong_pair":
        latent = rng.random(STEPS) < 0.08
        pair_noise = rng.random((STEPS, 2)) < 0.005
        third = rng.random(STEPS) < 0.08
        return np.column_stack((latent[:, None] | pair_noise, third))

    active = rng.random((STEPS, ACCOUNTS)) < 0.08
    if case == "missing":
        missing = _rng(case_id, replicate, MASK_STREAM).random(STEPS) < 0.05
        missing[:HOURS_PER_DAY] = True
        values = active.astype(float)
        values[missing, -1] = np.nan
        return values
    return active


def _panel_metrics(
    case: str,
    pvalues: np.ndarray,
    qvalues: np.ndarray,
    support: np.ndarray,
    tested_pairs: int,
) -> dict:
    eligible = tuple(pair for pair in PAIRS if np.isfinite(pvalues[pair]))
    flagged = tuple(
        pair for pair in PAIRS if np.isfinite(qvalues[pair]) and qvalues[pair] <= ALPHA
    )
    if tested_pairs != len(eligible):
        raise ValueError("tested_pairs metadata differs from the finite p-value count")

    raw_pvalue = float(pvalues[PRESPECIFIED_PAIR])
    true_hits = int(case == "strong_pair" and PRESPECIFIED_PAIR in flagged)
    false_discoveries = (
        None
        if case in ("shared_schedule", "shared_shock")
        else len(flagged) - true_hits
    )
    return {
        "raw_pair_01_pvalue": raw_pvalue if np.isfinite(raw_pvalue) else None,
        "raw_pair_01_reject": int(np.isfinite(raw_pvalue) and raw_pvalue <= ALPHA),
        "selected_by_pairs": flagged,
        "by_rejections": len(flagged),
        "false_discoveries": false_discoveries,
        "true_hits": true_hits,
        "eligible_pairs": eligible,
        "tested_pairs": tested_pairs,
        "support_01": int(support[0, 1]),
        "support_02": int(support[0, 2]),
        "support_12": int(support[1, 2]),
    }


def _run_panel(case_id: int, replicate: int, index: pd.DatetimeIndex) -> dict:
    case = CASES[case_id][0]
    activity = pd.DataFrame(_activity_values(case_id, replicate), index=index)
    analyzer = TemporalAnalyzer(
        activity,
        resample_period=FREQUENCY,
        fill_missing="nan",
        max_lag_minutes=0,
        fdr_alpha=ALPHA,
    )
    seed = _shift_seed(case_id, replicate)
    result = analyzer.jaccard_perm_result(
        perms=DRAWS, fdr_method=FDR_METHOD, random_state=seed
    )
    return {
        "case_id": case_id,
        "case": case,
        "replicate": replicate,
        "shift_seed": seed,
        **_panel_metrics(
            case,
            result.pvalues.to_numpy(),
            result.qvalues.to_numpy(),
            result.support.to_numpy(),
            int(result.metadata["tested_pairs"]),
        ),
    }


def _binomial_summary(events: int, panels: int) -> dict:
    interval = binomtest(events, panels).proportion_ci(
        confidence_level=CONFIDENCE, method="exact"
    )
    return {
        "events": events,
        "panels": panels,
        "rate": events / panels,
        "ci95": [float(interval.low), float(interval.high)],
    }


def _mixed_family(case_id: int, rows: list[dict]) -> dict:
    false_discoveries = np.array([row["false_discoveries"] for row in rows])
    rejections = np.array([row["by_rejections"] for row in rows])
    fdp = false_discoveries / np.maximum(rejections, 1)
    any_false = _binomial_summary(int(np.count_nonzero(false_discoveries)), len(rows))
    if np.any(false_discoveries):
        rng = _rng(case_id, 0, BOOTSTRAP_STREAM)
        sample = rng.integers(0, len(rows), size=(BOOTSTRAP_REPLICATES, len(rows)))
        bootstrap_means = fdp[sample].mean(axis=1)
        tail = (1 - CONFIDENCE) / 2
        interval = np.quantile(bootstrap_means, [tail, 1 - tail]).tolist()
        interval_method = "panel bootstrap percentile"
    else:
        # E[FDP] is bounded above by P(V > 0).
        interval = [0.0, any_false["ci95"][1]]
        interval_method = "binomial upper bound on any false discovery"
    return {
        "planted_pair_recall": _binomial_summary(
            sum(row["true_hits"] for row in rows), len(rows)
        ),
        "any_false_discovery": any_false,
        "mean_fdp": {
            "value": float(fdp.mean()),
            "ci95": interval,
            "method": interval_method,
        },
    }


def _summarize_case(case_id: int, rows: list[dict]) -> dict:
    case, _, role = CASES[case_id]
    n = len(rows)
    raw_rejections = _binomial_summary(
        sum(row["raw_pair_01_reject"] for row in rows), n
    )
    by_flags = _binomial_summary(sum(row["by_rejections"] > 0 for row in rows), n)
    eligible = Counter(pair for row in rows for pair in row["eligible_pairs"])
    support = {}
    for pair, label in PAIR_LABELS.items():
        counts = [row[f"support_{pair[0]}{pair[1]}"] for row in rows]
        support[label] = {
            "min": min(counts),
            "median": float(np.median(counts)),
            "max": max(counts),
        }
    summary = {
        "case_id": case_id,
        "case": case,
        "role": role,
        "replicates": n,
        "raw_pair_01_rejection": raw_rejections,
        "any_by_rejection": by_flags,
        "tested_pairs_per_panel": dict(
            sorted(Counter(row["tested_pairs"] for row in rows).items())
        ),
        "eligible_panel_counts": {
            label: eligible[pair] for pair, label in PAIR_LABELS.items()
        },
        "joint_support_bins": support,
        "release_gates": {},
    }
    if case == "strong_pair":
        summary.update(_mixed_family(case_id, rows))
        if n == REPLICATES:
            summary["release_gates"]["planted_pair_recall"] = (
                summary["planted_pair_recall"]["ci95"][0] >= RECALL_LOWER
            )
    if n == REPLICATES and case in ("iid", "circular_bursts"):
        summary["release_gates"].update(
            raw_pair_01_rejection=raw_rejections["ci95"][1] <= COMPLETE_NULL_UPPER,
            any_by_rejection=by_flags["ci95"][1] <= COMPLETE_NULL_UPPER,
        )
    return summary


def _protocol() -> dict:
    return {
        "seed": SEED,
        "rng": "PCG64",
        "seed_sequence": "[seed, case_id, replicate, stream]",
        "streams": {
            "data": DATA_STREAM,
            "mask": MASK_STREAM,
            "shifts": SHIFT_STREAM,
            "case_bootstrap_at_replicate_0": BOOTSTRAP_STREAM,
        },
        "replicates_per_case": REPLICATES,
        "days": DAYS,
        "steps": STEPS,
        "accounts": ACCOUNTS,
        "grid": {"start": GRID_START, "timezone": "UTC", "frequency": FREQUENCY},
        "fill_missing": "nan",
        "draws": DRAWS,
        "permutation_null": "Uniform relative circular shifts with replacement, including identity",
        "pvalue": "(1 + inclusive exceedances) / (draws + 1)",
        "fdr_method": FDR_METHOD,
        "alpha": ALPHA,
        "raw_prespecified_pair": PRESPECIFIED_PAIR,
        "confidence": CONFIDENCE,
        "binomial_interval": "Clopper-Pearson",
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "release_gate_thresholds": {
            "iid_and_circular_bursts_upper95": COMPLETE_NULL_UPPER,
            "planted_pair_recall_lower95": RECALL_LOWER,
        },
        "cases": [
            {"case_id": i, "case": name, "law": law, "role": role}
            for i, (name, law, role) in enumerate(CASES)
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", required=True, type=Path, help="Summary JSON path")
    parser.add_argument(
        "--replicates", type=int, default=REPLICATES, help="Panels per case"
    )
    args = parser.parse_args()
    if not 1 <= args.replicates <= REPLICATES:
        parser.error(f"--replicates must be between 1 and {REPLICATES}")

    panels_path = args.output.with_name(f"{args.output.stem}-panels.csv")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "protocol": _protocol(),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "blas_threads": {
                key: os.environ.get(key)
                for key in (
                    "OPENBLAS_NUM_THREADS",
                    "OMP_NUM_THREADS",
                    "MKL_NUM_THREADS",
                )
            },
        },
        "replicates_per_case": args.replicates,
        "formal_gates": args.replicates == REPLICATES,
        "gates_passed": None,
        "panels_csv": panels_path.name,
        "cases": [],
    }
    index = pd.date_range(GRID_START, periods=STEPS, freq=FREQUENCY, tz="UTC")
    with panels_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for case_id in range(len(CASES)):
            rows = [
                _run_panel(case_id, replicate, index)
                for replicate in range(args.replicates)
            ]
            writer.writerows(
                {
                    **row,
                    "selected_by_pairs": json.dumps(row["selected_by_pairs"]),
                    "eligible_pairs": json.dumps(row["eligible_pairs"]),
                }
                for row in rows
            )
            stream.flush()
            case_summary = _summarize_case(case_id, rows)
            report["cases"].append(case_summary)
            if report["formal_gates"] and len(report["cases"]) == len(CASES):
                report["gates_passed"] = all(
                    passed
                    for case in report["cases"]
                    for passed in case["release_gates"].values()
                )
            args.output.write_text(
                json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
            print(json.dumps(case_summary, allow_nan=False), flush=True)

    return int(report["gates_passed"] is False)


if __name__ == "__main__":
    raise SystemExit(main())
