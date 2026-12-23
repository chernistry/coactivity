"""Where the 0.7.0 river gain comes from: years, pairs, nested pairs, bootstrap seeds.

    python benchmarks/pair_forecast/gain_split.py --data DATA/fourth --out FILE

Computed after scoring, from the preserved inputs of the fourth panel. It
describes the published comparison on cold river days and tests nothing new.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from channel_study import river
from history_study import CALENDAR_YEAR, interval, losses
from repeat_confirm import selected, verify_inputs
from short_study import file_hash, score_group, series, table

# Pairs in which one gauge lies downstream of the other (nested.py), in any order.
NESTED = ({"09306200", "09306290"}, {"09485700", "09486520"}, {"14044000", "14046000"})
SEEDS = 200


def scored(research, folder):
    sites, expected = verify_inputs(research)
    data = {}
    for part in sites["rivers"].values():
        for row in part["chosen"]:
            name = "-".join(row["pair"])
            if [file_hash(folder / f"{s}.rdb") for s in row["pair"]] != expected["rivers"][name]:
                raise ValueError("Archive differs from selection")
            data[name] = series(*river(folder, row["pair"]))
    return table(score_group(data, selected), np.zeros(len(data)), list(data))


def split(t, masks, direct, corrected):
    cold, year = masks["cold"], CALENDAR_YEAR[t.day]
    before, after = losses(t.y, direct)[0], losses(t.y, corrected)[0]
    names = np.array(t.names)
    change = (after - before) * cold
    total = change.sum()
    by_pair = np.bincount(t.series, weights=change, minlength=len(names))
    top = np.argsort(by_pair)

    def case(rows=None, pairs=None):
        keep = cold if rows is None else cold & rows
        pairs = np.ones(len(names), bool) if pairs is None else pairs
        keep = keep & pairs[t.series]
        d, n = t.sums(change * keep)[pairs], t.sums(keep)[pairs]
        bounds = {f"{round(100 * v)}": interval(d, n, np.zeros(len(d)), level=v)[1:] for v in (0.95, 0.99)}
        a, b = before[keep].mean(), after[keep].mean()
        return dict(pairs=int(pairs.sum()), days=int(keep.sum()), direct=a, corrected=b,
                    relative=b / a - 1, difference=b - a, interval=bounds)

    nested = np.array([set(name.split("-")) in NESTED for name in names])
    if nested.sum() != len(NESTED):
        raise ValueError("A nested pair is missing from the panel")
    best = np.arange(len(names)) == top[0]
    d, n = t.sums(change), t.sums(cold)
    upper = [interval(d, n, np.zeros(len(d)), seed=s, level=0.99)[2] for s in range(SEEDS)]
    return dict(
        note="Post-hoc description of the 0.7.0 confirmation panel. Log loss on cold river days.",
        all=case(),
        share_by_year={str(y): change[year == y].sum() / total for y in np.unique(year)},
        without_2023=case(rows=year != 2023),
        share_by_pair={names[i]: by_pair[i] / total for i in top},
        without_largest_pair=case(pairs=~best),
        nested_pairs=names[nested].tolist(),
        nested_share=by_pair[nested].sum() / total,
        without_nested=case(pairs=~nested),
        without_nested_and_largest=case(pairs=~nested & ~best),
        seeds=SEEDS,
        seeds_with_upper_99_at_or_above_zero=int(np.sum(np.array(upper) >= 0)),
        upper_99_range=[min(upper), max(upper)],
    )


def rounded(value):
    if isinstance(value, dict):
        return {k: rounded(v) for k, v in value.items()}
    if isinstance(value, list):
        return [rounded(v) for v in value]
    return round(float(value), 8) if isinstance(value, (float, np.floating)) else value


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--research", type=Path, default=Path("research"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    t, masks, direct, corrected, _ = scored(args.research, args.data / "rivers")
    report = rounded(split(t, masks, direct, corrected))
    args.out.write_text(json.dumps(report, indent=1, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
