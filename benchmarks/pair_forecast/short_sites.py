"""Choose a third set of public series using the earlier coverage screens.

The two earlier selections (including development pairs) and all prior weather
stations are excluded with the same distance rules. The same catalog snapshots
are required. Only measurement coverage is used in selection.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import channel_sites as channels
import history_sites as rules
import nested

SALT = "coactivity-short-history-1"
QUOTA, PAIRS = 12, 2


def configure(first, second):
    for rule in rules.STRATA.values():
        if rule["country"] == rules.QUOTA:
            rule["country"] = QUOTA
    rules.SALT, rules.QUOTA = SALT, QUOTA
    channels.PAIRS = PAIRS
    rules.PRIOR = [
        *rules.PRIOR,
        *(s for part in first["weather"].values() for s in part["chosen"]),
        *(s for part in second["weather"].values() for s in part["chosen"]),
    ]


def prior_rivers(first, second):
    return [
        s for part in first["rivers"].values() for row in part["chosen"].values() for s in row["pair"]
    ] + [s for part in second["rivers"].values() for row in part["chosen"] for s in row["pair"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first", type=Path, required=True, help="report of history_sites.py")
    parser.add_argument("--second", type=Path, required=True, help="report of channel_sites.py")
    parser.add_argument("--catalogs", type=Path, required=True, help="original cached catalog folder")
    parser.add_argument("--weather", type=Path, required=True)
    parser.add_argument("--rivers", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--skip-nested", action="store_true", help="ask NLDI for gauges on one river")
    args = parser.parse_args()
    first_raw, second_raw = args.first.read_bytes(), args.second.read_bytes()
    first, second = json.loads(first_raw), json.loads(second_raw)
    first_hash, second_hash = (hashlib.sha256(raw).hexdigest() for raw in (first_raw, second_raw))
    if second["first_selection_sha256"] != first_hash:
        raise ValueError("The previous selections do not match")
    ghcn, usgs = args.catalogs / "ghcn", args.catalogs / "usgs"
    files = [*sorted(ghcn.glob("ghcnd-*.txt")), *sorted(usgs.glob("*.rdb"))]
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    if hashes != first["catalogs"] or hashes != second["catalogs"]:
        raise ValueError("Original catalog snapshots are required")
    configure(first, second)
    place, groups = rules.weather_catalog(ghcn)
    catalogs = {r: rules.river_catalog(usgs, r) for r in rules.REGIONS}
    where = {s: row["where"] for part in catalogs.values() for s, row in part.items()}
    used = prior_rivers(first, second)
    taken = [where[s] for s in used]
    relation = nested.relation if args.skip_nested else None
    with ThreadPoolExecutor(5) as pool:
        rivers = pool.submit(channels.choose_rivers, catalogs, taken, args.rivers, relation, used)
        weather = dict(
            zip(groups, pool.map(lambda k: rules.choose_weather(k, place, groups[k], args.weather), groups))
        )
        rivers = rivers.result()
    report = dict(
        salt=SALT,
        first_selection_sha256=first_hash,
        second_selection_sha256=second_hash,
        rule=dict(
            minimum_share=rules.SHARE,
            weather=dict(quota=QUOTA, km_apart=rules.APART_KM, highest_m=rules.HIGHEST_M, strata=rules.STRATA),
            rivers=dict(
                area_sq_mi=rules.AREA_SQ_MI, pair_km=rules.PAIR_KM, used_km=rules.DEV_KM, pairs_per_region=PAIRS
            ),
        ),
        catalogs=hashes,
        weather=weather,
        rivers=rivers,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1, allow_nan=False) + "\n", encoding="utf-8")
    for name, part in weather.items():
        print(name, part["candidates"], "tried", len(part["log"]), "chosen", len(part["chosen"]))


if __name__ == "__main__":
    main()
