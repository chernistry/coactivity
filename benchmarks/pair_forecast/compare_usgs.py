"""Compare daily values of the new USGS service with the preserved files of the older one.

    python benchmarks/pair_forecast/compare_usgs.py --archives DATA --cache NEW --out FILE

Takes the first three pairs of the first three panels and the three nested
pairs of the fourth. The services change, so a later run can differ.
"""

import argparse
from datetime import date
import json
from pathlib import Path

import numpy as np

from gain_split import NESTED
from history_data import digest, river
from history_sites import FIRST, STOP, flow
import usgs_daily

PANELS = {
    "history": "rivers/confirmation",
    "channel": "channels/rivers",
    "short": "short/rivers",
    "verify": "fourth/rivers",
}


def sample(research):
    for name, folder in PANELS.items():
        pairs = []
        for part in json.loads((research / f"{name}-sites.json").read_text(encoding="utf-8"))["rivers"].values():
            chosen = part["chosen"]
            rows = [chosen["confirmation"]] if isinstance(chosen, dict) else chosen
            pairs.extend(row["pair"] for row in rows)
        yield folder, [p for p in pairs if set(p) in NESTED] if name == "verify" else pairs[:3]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--archives", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--research", type=Path, default=Path("research"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    pairs = {}
    last = date.fromordinal(STOP.toordinal() - 1)
    for folder, rows in sample(args.research):
        for pair in rows:
            gauges = {}
            for site in pair:
                path = args.cache / f"{site}.rdb"
                if not path.exists():
                    path.write_bytes(usgs_daily.fetch(site, FIRST, last))
                old = flow((args.archives / folder / f"{site}.rdb").read_bytes(), STOP)
                new = flow(path.read_bytes(), STOP)
                days = np.flatnonzero(~((old == new) | (np.isnan(old) & np.isnan(new))))
                gauges[site] = dict(
                    days=int(np.isfinite(old).sum()),
                    different=[
                        dict(day=str(date.fromordinal(FIRST.toordinal() + int(k))), values=[
                            None if np.isnan(v[k]) else float(v[k]) for v in (old, new)])
                        for k in days
                    ],
                )
            labels = [digest(river(where, pair, STOP)) for where in (args.archives / folder, args.cache)]
            pairs["-".join(pair)] = dict(equal_labels=labels[0] == labels[1], gauges=gauges)
            print("-".join(pair), labels[0] == labels[1], flush=True)
    report = dict(
        note="[older service, new service] on every day where the two differ. null is a missing value.",
        compared_on=str(date.today()), first=str(FIRST), last=str(last), pairs=pairs,
    )
    args.out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
