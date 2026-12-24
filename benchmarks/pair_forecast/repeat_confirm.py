"""One locked confirmation of G4E5 after a 30-candidate development screen."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from coactivity.continuation import _adjust
from history_sites import PRIOR
from history_study import write
from safeguard import report_weather
from short_study import decision, file_hash, protocol, public, simulations
from verify_history import selected_files


def selected(counts, site, months, lag, p, slot):
    # The earlier replay places its primary estimate in the middle slot.
    weight = None if slot == 8 else slot
    result = _adjust(counts, site, months, lag, p, weight)
    if weight is None:
        row = counts[site]
        eligible = (np.asarray(row.days) >= 14) & (np.asarray(row.hits) == 0)
        mask = eligible[months - 1] & (lag == 1)
        if mask.any():
            # A separate scalar calculation for the single frozen rule.
            others = [c for c in counts if c.name != row.name and c.opportunities > 0]
            trials = sum(c.opportunities for c in others)
            successes = sum(c.repeats for c in others)
            rate = (successes + 0.5) / (trials + 1)
            rare = (
                sum(sum(c.hits) for c in counts) / sum(sum(c.days) for c in counts)
                <= 0.05
            )
            if others:
                others.sort(key=lambda c: -c.opportunities)
            n = sum(c.opportunities for c in others[1:])
            k = sum(c.repeats for c in others[1:])
            oracle = p[mask]
            if rare and rate >= 1 / 3 and n >= 20 and (k + 0.5) / (n + 1) > 1 / 3:
                rates = [(c.repeats + 0.5) / (c.opportunities + 1) for c in others]
                mean = sum(rates) / len(rates)
                var = sum((r - mean) ** 2 for r in rates) / len(rates)
                strength = np.clip(rate * (1 - rate) / max(var, 1e-12) - 1, 2, 32)
                oracle = (row.repeats + strength * rate) / (
                    row.opportunities + strength
                )
            np.testing.assert_allclose(result[mask], oracle, rtol=1e-12, atol=1e-15)
    return result


def verify_inputs(root):
    used = set(PRIOR)
    sites = json.loads((root / "verify-sites.json").read_text())
    for key, title in zip(
        ("history", "channel", "short"), ("first", "second", "third")
    ):
        path = root / f"{key}-sites.json"
        earlier = json.loads(path.read_text())
        if (
            sites[title + "_selection_sha256"] != file_hash(path)
            or earlier["catalogs"] != sites["catalogs"]
        ):
            raise ValueError("Inconsistent site manifests")
        selected_files(earlier, key == "history", used)
    expected = {"weather": {}, "rivers": {}}
    for part in sites["weather"].values():
        rows = [row for row in part["log"] if row["status"] == "chosen"]
        if [row["station"] for row in rows] != part["chosen"] or not 0 < len(rows) <= 8:
            raise ValueError("Invalid selected stations")
        for row in rows:
            key = row["station"]
            if key in used:
                raise ValueError("Previously used station")
            used.add(key)
            expected["weather"][key] = [row["file_sha256"]]
    for part in sites["rivers"].values():
        if (
            part["chosen"] != [r for r in part["log"] if r["status"] == "chosen"]
            or len(part["chosen"]) > 2
        ):
            raise ValueError("Invalid selected pairs")
        for row in part["chosen"]:
            if len(set(row["pair"])) != 2 or not used.isdisjoint(row["pair"]):
                raise ValueError("Invalid or previously used gauge")
            used.update(row["pair"])
            expected["rivers"]["-".join(row["pair"])] = row["file_sha256"]
    return sites, expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=("public", "simulation"))
    parser.add_argument("--data", type=Path)
    parser.add_argument("--research", type=Path, default=Path("research"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    spec = protocol()
    spec["code_sha256"][Path(__file__).name] = file_hash(Path(__file__))
    del spec["selected_weight"], spec["prior_weights"]
    spec.update(selected="G4E5", sensitivity=[4, 16])
    if args.part == "simulation":
        with ProcessPoolExecutor(args.workers) as pool:
            body = simulations(pool, 90000, selected)
        write(args.out / "simulation.json", dict(protocol=spec, scenarios=body))
        return
    if not args.data:
        parser.error("--data required for public")
    sites, expected = verify_inputs(args.research)
    groups = {g: b["chosen"] for g, b in sites["weather"].items()}
    regions = {
        "-".join(v["pair"]): g for g, b in sites["rivers"].items() for v in b["chosen"]
    }
    spec.update(
        sites_sha256=file_hash(args.research / "verify-sites.json"),
        draws=2000,
        seed=3201,
    )
    w = public(
        "weather", groups, expected["weather"], args.data / "weather", None, selected
    )
    r = public(
        "rivers",
        {"us": list(regions)},
        expected["rivers"],
        args.data / "rivers",
        regions,
        selected,
    )
    checks = decision(r, w)
    write(args.out / "public.json", dict(protocol=spec, weather=w, rivers=r, checks=checks))
    report_weather(checks, w)


if __name__ == "__main__":
    main()
