"""Choose a fourth set of public series using the original coverage screens.

The three previous selections, including development pairs and prior stations,
are excluded with the same distances and catalog snapshots. Quotas are upper
bounds: exhausted strata or regions retain any qualifying series found.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import channel_sites as channels
import history_sites as rules
import nested
import short_sites as short

SALT = "coactivity-river-replication-1"
QUOTA, PAIRS = 8, 2


def configure(first, second, third):
    short.configure(first, second)
    for rule in rules.STRATA.values():
        if rule["country"] == rules.QUOTA:
            rule["country"] = QUOTA
    rules.SALT, rules.QUOTA = SALT, QUOTA
    channels.PAIRS = PAIRS
    rules.PRIOR.extend(s for part in third["weather"].values() for s in part["chosen"])


def prior_rivers(first, second, third):
    return short.prior_rivers(first, second) + [
        s for part in third["rivers"].values() for row in part["chosen"] for s in row["pair"]
    ]


def choose_weather(name, place, candidates, folder):
    """Apply the history weather screen, keeping a shortfall on exhaustion."""
    chosen, log = [], []
    for s in candidates:
        if len(chosen) == QUOTA:
            break
        near = min(rules.distance(place[s][:2], place[t][:2]) for t in [*rules.PRIOR, *chosen])
        if near < rules.APART_KM or sum(t[:2] == s[:2] for t in chosen) >= rules.STRATA[name]["country"]:
            log.append(dict(station=s, status="near_or_country_full"))
            continue
        raw = rules.download(f"{rules.NOAA}all/{s}.dly", folder / f"{s}.dly")
        if raw is None:
            log.append(dict(station=s, status="no_file"))
            continue
        share = rules.weather_share(raw, s)
        good = min(share) >= rules.SHARE
        row = dict(station=s, status="chosen" if good else "incomplete", share=share)
        if good:
            chosen.append(s)
            row["file_sha256"] = hashlib.sha256(raw).hexdigest()
        log.append(row)
    return dict(candidates=len(candidates), chosen=chosen, log=log)


def select(place, groups, catalogs, taken, weather_folder, rivers_folder, relation=None, used=()):
    with ThreadPoolExecutor(5) as pool:
        rivers = pool.submit(channels.choose_rivers, catalogs, taken, rivers_folder, relation, used)
        weather = dict(
            zip(groups, pool.map(lambda k: choose_weather(k, place, groups[k], weather_folder), groups))
        )
        return weather, rivers.result()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first", type=Path, required=True)
    parser.add_argument("--second", type=Path, required=True)
    parser.add_argument("--third", type=Path, required=True)
    parser.add_argument("--catalogs", type=Path, required=True, help="original cached catalog folder")
    parser.add_argument("--weather", type=Path, required=True)
    parser.add_argument("--rivers", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--skip-nested", action="store_true", help="ask NLDI for gauges on one river")
    args = parser.parse_args()
    raw = [p.read_bytes() for p in (args.first, args.second, args.third)]
    first, second, third = (json.loads(data) for data in raw)
    h1, h2, h3 = (hashlib.sha256(data).hexdigest() for data in raw)
    if second["first_selection_sha256"] != h1 or (
        third["first_selection_sha256"], third["second_selection_sha256"]
    ) != (h1, h2):
        raise ValueError("The previous selections do not match")
    ghcn, usgs = args.catalogs / "ghcn", args.catalogs / "usgs"
    files = [*sorted(ghcn.glob("ghcnd-*.txt")), *sorted(usgs.glob("*.rdb"))]
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    if any(hashes != panel["catalogs"] for panel in (first, second, third)):
        raise ValueError("Original catalog snapshots are required")
    configure(first, second, third)
    place, groups = rules.weather_catalog(ghcn)
    catalogs = {r: rules.river_catalog(usgs, r) for r in rules.REGIONS}
    where = {s: row["where"] for part in catalogs.values() for s, row in part.items()}
    used = prior_rivers(first, second, third)
    taken = [where[s] for s in used]
    relation = nested.relation if args.skip_nested else None
    weather, rivers = select(place, groups, catalogs, taken, args.weather, args.rivers, relation, used)
    report = dict(
        salt=SALT,
        first_selection_sha256=h1,
        second_selection_sha256=h2,
        third_selection_sha256=h3,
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
