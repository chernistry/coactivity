"""Test of the onset correction on station panels that no earlier study had used.

    python benchmarks/onset_feedback/study.py --archive climateshift75.zip \\
        --sites research/onset-sites.json --out NEW_FOLDER

See research/onset-feedback.md for the question, the data and the rules.
"""

import argparse
from datetime import date, timedelta
from importlib.metadata import version
import json
from pathlib import Path
import platform

import numpy as np

from coactivity.calibration.onset import OnsetFeedback

from feedback_batch import conserved, onset, pooled
import onset_data
import onset_score
import upstream

ROOT = Path(__file__).resolve().parents[2]
CODE = (
    "benchmarks/onset_feedback/study.py",
    "benchmarks/onset_feedback/onset_data.py",
    "benchmarks/onset_feedback/upstream.py",
    "benchmarks/onset_feedback/feedback_batch.py",
    "benchmarks/onset_feedback/onset_score.py",
    "coactivity/calibration/onset.py",
    "coactivity/calibration/conserved.py",
    "coactivity/calibration/feedback.py",
    "coactivity/channels.py",
    "coactivity/continuation.py",
    "coactivity/forecast.py",
    "coactivity/coverage.py",
    "coactivity/provenance.py",
    "coactivity/schema.py",
)


def stream(p, y, observed, state, first_day):
    """The packaged class, one day at a time."""
    live = OnsetFeedback.start(p.shape[0])
    out = np.empty_like(p)
    for j in range(p.shape[1]):
        day = first_day + timedelta(days=j)
        out[:, j], pending = live.issue(day, p[:, j], state[:, j])
        live = pending.advance(day, y[:, j], observed[:, j])
    return out


def apply_methods(p, y, observed, state, first_day):
    """Every feedback method on the upstream probabilities of one panel."""
    first = pooled(p, y, observed)
    second = conserved(first, y, observed, state)
    out = dict(pooled=first, conserved=second)
    for name, constants in onset_score.CONSTANTS.items():
        out[name] = q = onset(second, y, observed, state, *constants)
        # Only start probabilities inside (0, 1) may differ from the conserved forecast.
        same = (state != 0) | (second == 0) | (second == 1) | np.isnan(second)
        if not np.array_equal(np.isfinite(q), np.isfinite(second)) or q[same].tobytes() != second[same].tobytes():
            raise AssertionError(f"{name} changed a forecast it must keep")
    packaged = stream(p, y, observed, state, first_day)
    if not np.allclose(packaged, out["slow"], rtol=0, atol=1e-12, equal_nan=True):
        raise AssertionError("the packaged class differs from the batch function")
    return out


def run_panel(panel):
    """Train the upstream model, issue every method for the scored years and sum up each year."""
    model = upstream.train(panel)
    years = range(onset_data.FIRST_SCORED, onset_data.LAST_SCORED + 1)
    folds = [upstream.forecast(panel, year, model) for year in years]

    def joined(name):
        return np.hstack([r[name] for _, r in folds])

    q = apply_methods(*(joined(k) for k in ("upstream", "target", "paired", "state")),
                      date(onset_data.FIRST_SCORED, 1, 1))
    rows, start = [], 0
    for year, (sites, r) in zip(years, folds):
        end = start + r["target"].shape[1]
        r.update({name: values[:, start:end] for name, values in q.items()})
        rows.append(onset_score.aggregate(r, year, sites))
        start = end
    return rows


def plain(x):
    """NumPy values as JSON types."""
    if isinstance(x, dict):
        return {k: plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    return x.item() if isinstance(x, np.generic) else x


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--archive", type=Path, required=True, help="ClimateShift-75 v1 zip file")
    parser.add_argument("--sites", type=Path, required=True, help="research/onset-sites.json")
    parser.add_argument("--out", type=Path, required=True, help="folder for public.json")
    args = parser.parse_args(argv)
    target = args.out / "public.json"
    if target.exists():
        parser.error(f"{target} exists")
    spec = json.loads(args.sites.read_text(encoding="utf-8"))
    runs = {}
    for key, panel in onset_data.read_panels(args.archive, spec).items():
        runs[key] = run_panel(panel)
        print(key, "done", flush=True)
    protocol = dict(
        archive_sha256=onset_data.ARCHIVE_SHA256,
        sites_sha256=onset_data.digest(args.sites),
        seeds=list(onset_score.SEEDS),
        draws=onset_score.REPS,
        block_years=onset_score.BLOCK,
        constants=onset_score.CONSTANTS,
        code_sha256={name: onset_data.digest(ROOT / name) for name in CODE},
        versions=dict(python=platform.python_version(),
                      **{name: version(name) for name in ("coactivity", "numpy", "pandas", "scipy")}),
    )
    report = plain(dict(protocol=protocol, **onset_score.decide(runs)))
    args.out.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=1, allow_nan=False) + "\n", encoding="utf-8")
    print(report["decision"], report["step1"], report["step2"], report.get("failed"))


if __name__ == "__main__":
    main()
