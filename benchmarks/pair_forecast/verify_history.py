"""Check the two forecast studies using only their aggregate JSON and selection manifests."""

import argparse
import hashlib
import json
import math
import re
from datetime import date
from itertools import combinations
from pathlib import Path
from statistics import fmean


DOMAINS = ("weather", "rivers")
DISPOSITIONS = ("unresolved_target", "abstained", "thin_history", "scored")
PRIMARY = "both_signals_vs_pooled_state"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def selected_files(sites, first, used):
    expected = {kind: {} for kind in DOMAINS}
    for group, part in sites["weather"].items():
        rows = [r for r in part["log"] if r["status"] == "chosen"]
        stations = [r["station"] for r in rows]
        check(stations == part["chosen"], f"{group}: weather selection log")
        check(
            len(stations) == sites["rule"]["weather"]["quota"],
            f"{group}: station quota",
        )
        for row in rows:
            station = row["station"]
            check(station not in used, f"repeated station {station}")
            used.add(station)
            expected["weather"][station] = [row["file_sha256"]]
    for region, part in sites["rivers"].items():
        chosen = part["chosen"]
        rows = [chosen["confirmation"], chosen["development"]] if first else chosen
        roles = ["confirmation", "development"] if first else ["chosen"] * len(rows)
        for role, row in zip(roles, rows):
            pair = row["pair"]
            check(
                row["status"] == role
                and row in part["log"]
                and len(pair) == len(set(pair)) == 2,
                f"{region}: gauge pair",
            )
            check(used.isdisjoint(pair), f"{region}: repeated gauge")
            used.update(pair)
            if role != "development":
                check(
                    len(row["file_sha256"]) == 2, f"{region}: expected two gauge hashes"
                )
                expected["rivers"][region if first else "-".join(pair)] = row[
                    "file_sha256"
                ]
    return expected


def check_domain(report, expected, kind):
    streams, protocol = report["streams"], report["protocol"]
    check(streams and streams.keys() == expected.keys(), f"{kind}: scored stream set")
    start, end = protocol["scored_years"]
    days = (date(end + 1, 1, 1) - date(start, 1, 1)).days
    for name, row in streams.items():
        hashes = expected[name]
        check(row["file_sha256"] == hashes, f"{kind}/{name}: scored file hashes")
        check(
            all(
                re.fullmatch(r"[0-9a-f]{64}", h)
                for h in [*hashes, row["labels_sha256"]]
            ),
            f"{kind}/{name}: invalid digest",
        )
        check(
            all(
                type(row[k]) is int and row[k] >= 0 for k in (*DISPOSITIONS, "positive")
            ),
            f"{kind}/{name}: invalid count",
        )
        check(
            row["days"] == days == sum(row[k] for k in DISPOSITIONS)
            and row["positive"] <= row["scored"],
            f"{kind}/{name}: inconsistent counts",
        )
    totals = {k: sum(r[k] for r in streams.values()) for k in ("days", *DISPOSITIONS)}
    check(
        totals == report["refusals"]
        and totals["scored"] == report["rows"]
        and sum(r["positive"] for r in streams.values()) == report["positive"],
        f"{kind}: totals",
    )
    rolling = protocol["years_of_history"]
    for index, years in enumerate([*rolling, protocol["fixed_split_years"]]):
        models = report["models"][f"years_{years}"]
        for method in protocol["methods"]:
            cell = models[method]
            check(
                (cell["n"], cell["positive"]) == (report["rows"], report["positive"]),
                f"{kind}/{method}/{years}: model totals",
            )
            if years in rolling and method in protocol["ladder"]:
                total_loss = sum(
                    r["scored"] * r["logloss"][method][index]
                    for r in streams.values()
                    if r["scored"]
                )
                check(
                    math.isclose(total_loss, cell["logloss"] * cell["n"], rel_tol=1e-7),
                    f"{kind}/{method}/{years}: stream log losses",
                )
    check(
        protocol["contrasts"].keys() <= report["contrasts"].keys(),
        f"{kind}: missing contrast",
    )


def check_choice(selection, reports, ladder):
    beaten = {method: [] for method in ladder}
    pairs = selection["pairs"]
    check(len(beaten) == len(ladder) >= 2, "invalid selection ladder")
    check(
        len(pairs) == len(ladder) * (len(ladder) - 1) // 2, "incomplete selection pairs"
    )
    for base, method in combinations(ladder, 2):
        key = f"{method} vs {base}"
        pair = pairs[key]
        wins, harms = False, False
        for kind, report in reports.items():
            r = pair[kind]
            for metric in ("logloss_99", "logloss_95", "brier_95"):
                point, lo, hi = r[metric]
                check(
                    all(math.isfinite(x) for x in (point, lo, hi)) and lo <= hi,
                    f"{key}/{kind}: {metric}",
                )
            wins |= r["logloss_99"][2] < 0
            harms |= r["logloss_95"][1] > 0 or r["brier_95"][1] > 0
            check(
                r["logloss_99"][0] == r["logloss_95"][0],
                f"{key}/{kind}: log-loss estimates",
            )
            cells = [
                report["models"][f"years_{y}"]
                for y in report["protocol"]["years_of_history"]
            ]
            for loss in ("logloss", "brier"):
                a, b = (fmean(c[m][loss] for c in cells) for m in (method, base))
                # Aggregate scores and paired differences are rounded separately to eight digits.
                check(
                    abs(a - b - r[f"{loss}_95"][0]) <= 1e-7 * max(abs(a), abs(b)),
                    f"{key}/{kind}: {loss} mean",
                )
        better = wins and not harms
        check(pair["better"] is better, f"{key}: decision")
        if better:
            beaten[base].append(method)
    choice = next(m for m in ladder if not beaten[m])
    check(
        beaten == selection["clearly_better"] and choice == selection["selected"],
        "selection mismatch",
    )
    return choice


def verify_panel(folder, expected, first_choice=None):
    reports = {
        kind: json.loads((folder / f"{kind}.json").read_bytes()) for kind in DOMAINS
    }
    simulation = json.loads((folder / "simulation.json").read_bytes())
    spec = simulation["protocol"]
    offsets = spec["offsets"]
    per_offset = (
        spec["streams"] if "streams" in spec else spec["groups"] * spec["places"]
    )
    scenarios = simulation["scenarios"]
    check(
        scenarios
        and scenarios.keys() == spec["seeds"].keys()
        and offsets
        and per_offset > 0,
        "simulation coverage",
    )
    means = simulation["mean_excess_logloss"]
    for scenario, result in scenarios.items():
        check(
            result["streams"] == per_offset * len(offsets),
            f"{scenario}: simulation stream count",
        )
        check(
            spec["contrasts"].keys() <= result["contrasts"].keys(),
            f"{scenario}: missing contrast",
        )
        for m in spec["methods"]:
            cells = [
                result["methods"][f"years_{y}"][m] for y in spec["years_of_history"]
            ]
            check(
                all(len(c["excess_logloss_by_seed"]) == len(offsets) for c in cells),
                f"{scenario}/{m}: seeds",
            )
            check(
                math.isclose(
                    fmean(c["excess_logloss"] for c in cells),
                    means[scenario][m],
                    rel_tol=1e-7,
                ),
                f"{scenario}/{m}: simulation mean",
            )
    (macro,) = (key for key in means if key.endswith("_rare_scenarios"))
    for m in spec["methods"]:
        rare_mean = fmean(means[s][m] for s in scenarios if s != "common")
        check(
            math.isclose(rare_mean, means[macro][m], rel_tol=1e-7),
            f"{m}: rare scenario mean",
        )
    for kind, report in reports.items():
        check(
            all(
                report["protocol"][k] == spec[k]
                for k in ("ladder", "scored_years", "years_of_history")
            ),
            f"{kind}: inconsistent protocol",
        )
        check_domain(report, expected[kind], kind)
    selection = json.loads((folder / "selection.json").read_bytes())
    choice = check_choice(selection, reports, spec["ladder"])
    if first_choice is not None:
        for kind, report in reports.items():
            check(
                report["protocol"]["contrasts"][PRIMARY] == ["channels", "pooled_state"]
                and first_choice == "pooled_state",
                f"{kind}: primary comparator",
            )
            pair = selection["pairs"][f"channels vs {first_choice}"][kind]
            for loss in ("logloss", "brier"):
                check(
                    report["contrasts"][PRIMARY][loss]["mean"] == pair[f"{loss}_95"],
                    f"{kind}: primary {loss}",
                )
    return choice


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--research",
        type=Path,
        required=True,
        help="directory containing both site manifests",
    )
    parser.add_argument(
        "--history",
        type=Path,
        help="history results (default: RESEARCH/history-results)",
    )
    parser.add_argument(
        "--channels",
        type=Path,
        help="channel results (default: RESEARCH/channel-results)",
    )
    args = parser.parse_args()
    try:
        root = args.research
        raw = (root / "history-sites.json").read_bytes()
        channel = json.loads((root / "channel-sites.json").read_bytes())
        check(
            hashlib.sha256(raw).hexdigest() == channel["first_selection_sha256"],
            "history manifest reference",
        )
        used = set()
        first = verify_panel(
            args.history or root / "history-results",
            selected_files(json.loads(raw), True, used),
        )
        second = verify_panel(
            args.channels or root / "channel-results",
            selected_files(channel, False, used),
            first,
        )
    except (OSError, KeyError, IndexError, TypeError, ValueError) as error:
        parser.exit(1, f"Verification failed: {error}\n")
    print(
        f"Verified both panels. History selected {first}. The second panel selected {second}."
    )


if __name__ == "__main__":
    main()
