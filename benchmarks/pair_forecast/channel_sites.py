"""Choose a second set of unused public series with the rules of history_sites.py.

The screens are the same: location, distance and the share of days on which both
measurements exist. Every series of the first selection, development pairs
included, is excluded and keeps its distance. No event count is computed here.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import history_sites as rules
import nested
from history_sites import DEV_KM, PAIR_KM, REGIONS, SHARE, STOP, distance

SALT = "coactivity-channel-study-1"
QUOTA, PAIRS = 16, 2  # stations per stratum, river pairs per hydrologic region


def configure(first):
    """Keep every rule of the first selection and exclude the stations it chose.

    A stratum of one country has no cap per country, so its cap follows the quota.
    """
    for rule in rules.STRATA.values():
        rule["country"] = QUOTA if rule["country"] == rules.QUOTA else rule["country"]
    rules.SALT, rules.QUOTA = SALT, QUOTA
    rules.PRIOR = [*rules.PRIOR, *(s for g in first["weather"].values() for s in g["chosen"])]


def choose_rivers(catalogs, taken, folder, relation=None, earlier=()):
    """Up to two pairs per region, each at least DEV_KM from every gauge used before.

    With `relation=nested.relation` a pair is kept only if neither gauge lies
    upstream or downstream of the other, of a gauge in `earlier` or of a pair
    already chosen here. The committed selections were made without it; the
    scripts turn it on with --skip-nested.
    """
    out, picked = {}, list(earlier)
    for region, catalog in catalogs.items():
        chosen, log = [], []
        for site in rules.order(catalog):
            if len(chosen) == PAIRS:
                break
            here = catalog[site]
            near = sorted(
                (distance(here["where"], other["where"]), k)
                for k, other in catalog.items()
                if other["basin"] != here["basin"]
            )
            if not near or near[0][0] > PAIR_KM:
                log.append(dict(pair=[site], status="no_neighbour"))
                continue
            pair = [site, near[0][1]]
            gap = min(distance(catalog[a]["where"], b) for a in pair for b in taken)
            if gap < DEV_KM:
                log.append(dict(pair=pair, status="near_used"))
                continue
            if relation:
                found = relation(*pair)
                if found == "separate" and any(relation(a, b) == "nested" for a in pair for b in picked):
                    found = "nested"
                if found != "separate":
                    log.append(dict(pair=pair, status=found))
                    continue
            share = rules.river_share(pair, folder, STOP)
            good = min(share) >= SHARE
            row = dict(
                pair=pair, km=round(near[0][0], 1), status="chosen" if good else "incomplete", share=share
            )
            if good:
                row["file_sha256"] = [
                    hashlib.sha256((folder / f"{s}.rdb").read_bytes()).hexdigest() for s in pair
                ]
                chosen.append(row)
                taken.extend(catalog[s]["where"] for s in pair)
                picked.extend(pair)
            log.append(row)
        out[region] = dict(candidates=len(catalog), chosen=chosen, log=log)
        print("rivers", region, len(catalog), "tried", len(log), "chosen", len(chosen), flush=True)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first", type=Path, required=True, help="report of history_sites.py")
    parser.add_argument("--catalogs", type=Path, required=True)
    parser.add_argument("--weather", type=Path, required=True)
    parser.add_argument("--rivers", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--skip-nested", action="store_true", help="ask NLDI for gauges on one river")
    args = parser.parse_args()
    first = json.loads(args.first.read_text(encoding="utf-8"))
    configure(first)
    ghcn, usgs = args.catalogs / "ghcn", args.catalogs / "usgs"
    rules.fetch_catalogs(args.catalogs)
    place, groups = rules.weather_catalog(ghcn)
    catalogs = {r: rules.river_catalog(usgs, r) for r in REGIONS}
    where = {s: row["where"] for part in catalogs.values() for s, row in part.items()}
    used = [s for part in first["rivers"].values() for row in part["chosen"].values() for s in row["pair"]]
    with ThreadPoolExecutor(5) as pool:
        relation = nested.relation if args.skip_nested else None
        rivers = pool.submit(choose_rivers, catalogs, [where[s] for s in used], args.rivers, relation, used)
        weather = dict(
            zip(
                groups,
                pool.map(lambda k: rules.choose_weather(k, place, groups[k], args.weather), groups),
            )
        )
        rivers = rivers.result()
    files = [*sorted(ghcn.glob("ghcnd-*.txt")), *sorted(usgs.glob("*.rdb"))]
    report = dict(
        salt=SALT,
        first_selection_sha256=hashlib.sha256(args.first.read_bytes()).hexdigest(),
        rule=dict(
            minimum_share=SHARE,
            weather=dict(
                quota=QUOTA, km_apart=rules.APART_KM, highest_m=rules.HIGHEST_M, strata=rules.STRATA
            ),
            rivers=dict(
                area_sq_mi=rules.AREA_SQ_MI, pair_km=PAIR_KM, used_km=DEV_KM, pairs_per_region=PAIRS
            ),
        ),
        catalogs={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        weather=weather,
        rivers=rivers,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1, allow_nan=False) + "\n", encoding="utf-8")
    for name, part in weather.items():
        print(name, part["candidates"], "tried", len(part["log"]), "chosen", len(part["chosen"]))


if __name__ == "__main__":
    main()
