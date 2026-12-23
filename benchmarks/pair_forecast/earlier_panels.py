"""The six forecasts of the river study on the four panels that earlier studies had used.

    python benchmarks/pair_forecast/earlier_panels.py --archives DATA --out NEW_FOLDER

Descriptive. These panels shaped the released rule and spell, so they are no test. They show the simple rule where
the new data had no case: days of heavy rain, and large groups in which the peer conditions nearly always hold.
"""

import argparse
from datetime import date
import json
from pathlib import Path

import numpy as np

from benchmarks.fresh_rivers.river_methods import columns, losses, score_group
from channel_study import river, weather
from short_study import file_hash

FIRST, YEARS = date(2000, 1, 1), range(2020, 2026)
MODELS = ("direct", "g4e5", "mixture", "hybrid", "simple", "spell")
FOLDERS = {  # panel: (weather, rivers) below the archive folder
    "history": ("history", "rivers/confirmation"),
    "channel": ("channels/weather", "channels/rivers"),
    "short": ("short/weather", "short/rivers"),
    "verify": ("fourth/weather", "fourth/rivers"),
}


def checked(folder, names, digests, suffix):
    for name, expected in zip(names, digests):
        if file_hash(folder / f"{name}{suffix}") != expected:
            raise ValueError(f"file differs from the site list: {name}")


def load(archives, research, panel):
    """Fit groups of one panel: one per weather stratum, and one with all river pairs."""
    sites = json.loads((research / f"{panel}-sites.json").read_text(encoding="utf-8"))
    dry, wet = (archives / name for name in FOLDERS[panel])
    stations, pairs = [], {}
    for part in sites["weather"].values():
        chosen = [r for r in part["log"] if r["status"] == "chosen"]
        checked(dry, [r["station"] for r in chosen], [r["file_sha256"] for r in chosen], ".dly")
        stations.append({r["station"]: tuple(weather(dry, r["station"])) for r in chosen})
    for part in sites["rivers"].values():
        for r in [part["chosen"]["confirmation"]] if panel == "history" else part["chosen"]:
            checked(wet, r["pair"], r["file_sha256"], ".rdb")
            pairs["-".join(r["pair"])] = tuple(river(wet, r["pair"]))
    return dict(weather=[g for g in stations if g], rivers=[pairs])


def summary(tables, series):
    """Cold days: mean log loss, Brier score and expected events of each forecast, and the days it changes."""
    d = columns(np.concatenate(tables))
    cold = d["cold"] == 1
    y, out = d["y"][cold], dict(series=series, days=int(cold.sum()), events=int(d["y"][cold].sum()))
    for m in MODELS:
        p = d[m][cold]
        out[m] = dict(zip(("log_loss", "brier"), (float(v.mean()) for v in losses(y, p))),
                      expected=float(p.sum()), changed=int((p != d["direct"][cold]).sum()))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--archives", type=Path, required=True)
    parser.add_argument("--research", type=Path, default=Path("research"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report, every = {}, dict(weather=([], 0), rivers=([], 0))
    for panel in FOLDERS:
        for kind, groups in load(args.archives, args.research, panel).items():
            tables, series = [score_group(g, FIRST, YEARS)[0] for g in groups], sum(map(len, groups))
            report[f"{panel} {kind}"] = summary(tables, series)
            every[kind] = every[kind][0] + tables, every[kind][1] + series
    report.update({f"all {kind}": summary(*parts) for kind, parts in every.items()})
    args.out.mkdir(parents=True, exist_ok=True)
    body = dict(note="Panels used in earlier studies, 2020-2025, cold days. Descriptive, not a test.", panels=report)
    (args.out / "earlier-panels.json").write_text(json.dumps(body, indent=1, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
