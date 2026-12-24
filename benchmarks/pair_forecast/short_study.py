"""Replay the frozen one-year continuation comparison on a third panel or simulation."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import rel_entr

from coactivity import channels, continuation
import channel_sim
from channel_study import river, weather
from history_data import MONTH, STARTS
from history_sites import PRIOR
from history_study import Table, interval, losses, summary, write
from safeguard import report_weather
from verify_history import selected_files

YEARS = range(2020, 2026)
BASE, CANDIDATE = "all_signals", "continuation"
WEIGHTS = (4, 8, 16)


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def protocol():
    here = Path(__file__).parent
    files = [
        here / name
        for name in (
            "short_study.py",
            "channel_study.py",
            "channel_sim.py",
            "history_data.py",
            "history_sites.py",
            "history_study.py",
            "external.py",
            "ghcn.py",
            "rare_metrics.py",
        )
    ] + [Path(m.__file__) for m in (channels, continuation)]
    return dict(
        code_sha256={p.name: file_hash(p) for p in files},
        years=list(YEARS),
        prior_weights=WEIGHTS,
        selected_weight=8,
    )


def series(a, b, truth=None):
    y = channels._joint(a, b)
    eligible = channels._supported(channels._contexts(y))
    return dict(
        a=a, b=b, y=y, truth=truth, eligible=eligible, usable=eligible & np.isfinite(y)
    )


def historical(counts, site, month, previous, direct, weight=8):
    """Original fixed-prior rule, retained only for reproducing the failed study."""
    here = counts[site]
    peers = [c for i, c in enumerate(counts) if i != site and c.opportunities]
    total = sum(c.opportunities for c in peers)
    rate = (sum(c.repeats for c in peers) + 0.5) / (total + 1)
    if len(peers) < 2 or total < 20 or rate < 1 / 3:
        return direct
    eligible = (np.asarray(here.days) >= 14) & (np.asarray(here.hits) == 0)
    repeat = (here.repeats + weight * rate) / (here.opportunities + weight)
    return np.where(eligible[np.asarray(month) - 1] & (previous == 1), repeat, direct)


def score_group(data, adjust=historical):
    """Score only eligible days. Simulation has an oracle even on unresolved days."""
    names = list(data)
    out = []
    for year in YEARS:
        cut = datetime(year, 1, 1, tzinfo=timezone.utc)
        first, stop, end = STARTS[year - 2001 : year - 1998]
        start = cut - timedelta(days=int(stop - first + 64))
        some = sorted(
            n for n, s in data.items() if s["usable"][first:stop].sum() >= 180
        )
        if not some:
            continue
        train = {
            n: dict(
                start=start,
                a=data[n]["a"][first - 64 : stop],
                b=data[n]["b"][first - 64 : stop],
            )
            for n in some
        }
        fit = continuation.fit_continuation(train, as_of=cut)
        for i, place in enumerate(fit.base.places):
            s = data[place.name]
            truth = s["truth"]
            mask = s["usable"] if truth is None else s["eligible"]
            r = np.flatnonzero(mask[stop:end]) + stop
            if not len(r):
                continue
            target = (s["y"] if truth is None else truth)[r]
            contexts = [
                channels._contexts(s[key][stop - 64 : end])[r - stop + 64]
                for key in ("a", "b")
            ]
            u = channels._inputs(*contexts)
            p = channels._probability(
                place, r * (timedelta(days=1) / channels._YEAR), u
            )
            lag, mo = s["y"][r - 1], MONTH[r]
            alt = [adjust(fit.counts, i, mo, lag, p, w) for w in WEIGHTS]
            row = fit.counts[i]
            n, k = np.asarray(row.days)[mo - 1], np.asarray(row.hits)[mo - 1]
            cols = [
                np.full(len(r), names.index(place.name)),
                r,
                target,
                n,
                k,
                np.full(len(r), place.joint),
                lag,
                p,
                *alt,
            ]
            out.append(np.column_stack(cols))
    return np.concatenate(out)


def table(values, strata, names):
    sid, day, y, n, k, year_hits, lag, p, p4, q, p16 = values.T
    t = Table(
        y, sid.astype(int), day.astype(int), np.array(strata), names, {}, {}, YEARS[0]
    )
    cold = k == 0
    masks = dict(
        all_days=n >= 0,
        cold=cold,
        warm=~cold,
        zero_year=year_hits == 0,
        no_exposure=n == 0,
        after_event=cold & (lag == 1),
        after_absence=cold & (lag == 0),
        after_unknown=cold & ~np.isfinite(lag),
    )
    if not np.all(np.isfinite([p, q, p4, p16, y])):
        raise ValueError("Non-finite scored row")
    frozen = (k > 0) | (n < 14) | (lag != 1)
    if any(np.any(a[frozen] != p[frozen]) for a in (p4, q, p16)):
        raise ValueError("The correction changed an ineligible forecast")
    return t, masks, p, q, (p4, p16)


def contrast(t, p, q, mask, regions=None):
    """Series and calendar months share the same draws for both methods."""
    n = t.sums(mask)
    diff = losses(t.y, q) - losses(t.y, p)
    delta = [t.sums(row * mask) for row in diff]
    strata = t.strata
    if regions is not None:
        codes = np.unique([regions[s] for s in t.names], return_inverse=True)[1]
        combine = np.eye(codes.max() + 1)[codes].T
        strata = np.zeros(len(combine))
        n, *delta = [combine @ d for d in (n, *delta)]
    return dict(
        logloss_99=interval(delta[0], n, strata, level=0.99),
        logloss_95=interval(delta[0], n, strata),
        brier_95=interval(delta[1], n, strata),
    )


def describe(t, p, q, mask, full=False):
    if not mask.any():
        return dict(days=0)
    item = dict(
        days=mask.sum(), observed=int(t.y[mask].sum()), changed=((p != q) & mask).sum()
    )
    for name, probabilities in ((BASE, p), (CANDIDATE, q)):
        row = summary(t.y[mask], probabilities[mask], tables=full)
        item[name] = {
            k: row[k] for k in ("expected", "logloss", "brier", "ece", "ece_low")
        }
        if full:
            item[name]["bins"] = row["bins_060"]
    if full:
        item["difference"] = contrast(t, p, q, mask)
    return item


def public(kind, groups, expected, folder, regions, adjust=historical):
    blocks, strata, names, support = [], [], [], {}
    for g, sites in groups.items():
        data = {}
        for name in sites:
            if kind == "weather":
                paths = [folder / f"{name}.dly"]
            else:
                paths = [folder / f"{s}.rdb" for s in name.split("-")]
            hashes = [file_hash(path) for path in paths]
            if hashes != expected[name]:
                raise ValueError("Archive differs from selection")
            pair = (
                weather(folder, name)
                if kind == "weather"
                else river(folder, name.split("-"))
            )
            data[name] = s = series(*pair)
            support[name] = dict(file_sha256=hashes, unresolved=0, abstained=0, thin=0)
            for year in YEARS:
                lo, cut, stop = STARTS[year - 2001 : year - 1998]
                known = np.isfinite(s["y"][cut:stop])
                ok = s["eligible"][cut:stop]
                support[name]["unresolved"] += (~known).sum()
                support[name]["abstained"] += (known & ~ok).sum()
                if s["usable"][lo:cut].sum() < 180:
                    support[name]["thin"] += (known & ok).sum()
        if data:
            block = score_group(data, adjust)
            block[:, 0] += len(names)
            blocks.append(block)
            strata.extend([g] * len(sites))
            names.extend(sites)
    if set(names) != set(expected):
        raise ValueError("Different scored sites")
    t, masks, p, q, variants = table(np.concatenate(blocks), strata, names)
    out = {
        key: describe(t, p, q, mask, key in ("all_days", "cold"))
        for key, mask in masks.items()
    }
    cold = masks["cold"]
    out["sensitivity"] = {
        str(w): describe(t, p, u, cold, True) for w, u in zip((4, 16), variants)
    }
    if regions:
        out["region_difference"] = contrast(t, p, q, cold, regions)
    for index, site in enumerate(names):
        row = support[site]
        keep = t.series == index
        row["scored"] = keep.sum()
        if (
            sum(row[k] for k in ("scored", "unresolved", "abstained", "thin"))
            != STARTS[-1] - STARTS[20]
        ):
            raise ValueError("Incomplete support accounting")
        row["cold"] = describe(t, p, q, keep & cold)
    out["series"] = support
    return out


def decision(rivers, weather_panel):
    main = rivers["cold"]
    harm = weather_panel["cold"]["difference"]
    delta = main["difference"]
    return dict(
        logloss=bool(delta["logloss_99"][2] < 0),
        brier=bool(delta["brier_95"][2] < 0),
        absolute_gap=bool(
            abs(main[CANDIDATE]["expected"] - main["observed"])
            < abs(main[BASE]["expected"] - main["observed"])
        ),
        weather=bool(harm["logloss_95"][1] <= 0 and harm["brier_95"][1] <= 0),
    )


def simulated(job):
    name, index, offset, adjust = job
    members = channel_sim.group(name, channel_sim.SCENARIOS[name] + offset, index)
    data = {
        str(i): series(a, b, truth) for i, (a, b, _, _, truth) in enumerate(members)
    }
    t, masks, p, q, _ = table(score_group(data, adjust), [0] * len(data), list(data))
    out = {}
    for key in ("all_days", "cold", "zero_year"):
        mask = masks[key]
        row = [mask.sum(), ((p != q) & mask).sum(), t.y[mask].sum()]
        for pred in (p, q):
            kl = rel_entr(t.y, pred) + rel_entr(1 - t.y, 1 - pred)
            row.extend(
                [pred[mask].sum(), kl[mask].sum(), ((pred - t.y)[mask] ** 2).sum()]
            )
        out[key] = row
    return out


def simulations(pool, offset=70000, adjust=historical):
    out = {}
    for name, seed in channel_sim.SCENARIOS.items():
        rows = list(pool.map(simulated, [(name, i, offset, adjust) for i in range(6)]))
        panel = dict(
            seed=seed + offset, groups=len(rows), streams=len(rows) * channel_sim.GROUP
        )
        for key in rows[0]:
            data = np.array([r[key] for r in rows])
            n, changed, truth, *scores = data.sum(0)
            result = dict(days=int(n), changed=int(changed), true_mass=truth)
            if n:
                for model, (mass, kl, mse) in zip(
                    (BASE, CANDIDATE), (scores[:3], scores[3:])
                ):
                    result[model] = dict(
                        expected=mass, excess_logloss=kl / n, excess_brier=mse / n
                    )
                result["groups"] = data.tolist()
            panel[key] = result
        out[name] = panel
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=("public", "simulation"))
    parser.add_argument("--research", type=Path, default=Path("research"))
    parser.add_argument(
        "--data", type=Path, help="folder with weather and rivers subfolders"
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    meta = protocol()
    if args.part == "simulation":
        with ProcessPoolExecutor(args.workers) as pool:
            write(
                args.out / "simulation.json",
                dict(protocol=meta, scenarios=simulations(pool)),
            )
        return
    if args.data is None:
        parser.error("--data required for public panel")
    used = set(PRIOR)
    paths = [
        args.research / f"{prefix}-sites.json"
        for prefix in ("history", "channel", "short")
    ]
    first, second, sites = [json.loads(p.read_text()) for p in paths]
    if [file_hash(p) for p in paths[:2]] != [
        sites[k + "_selection_sha256"] for k in ("first", "second")
    ]:
        raise ValueError("Earlier manifests do not match")
    meta["sites_sha256"] = file_hash(paths[-1])
    selected_files(first, True, used)
    selected_files(second, False, used)
    expected = selected_files(sites, False, used)
    groups = {g: block["chosen"] for g, block in sites["weather"].items()}
    regions = {
        "-".join(row["pair"]): g
        for g, block in sites["rivers"].items()
        for row in block["chosen"]
    }
    w = public("weather", groups, expected["weather"], args.data / "weather", None)
    r = public(
        "rivers",
        {"us": list(regions)},
        expected["rivers"],
        args.data / "rivers",
        regions,
    )
    meta.update(draws=2000, seed=3201)
    checks = decision(r, w)
    write(args.out / "public.json", dict(protocol=meta, weather=w, rivers=r, checks=checks))
    report_weather(checks, w)


if __name__ == "__main__":
    main()
