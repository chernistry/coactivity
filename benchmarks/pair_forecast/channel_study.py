"""Compare forecasts from the joint record with forecasts from both recorded signals.

Rows, history lengths, refits, measures and the choice rule are those of
history_study.py. The series are new. The protocol was fixed in
research/two-signals.md before any outcome of the scored series was read.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import rel_entr

from coactivity import channels
import channel_sim
from channel_methods import METHODS, predict
from history_data import HIGH, STARTS, between, digest, stream
from history_sites import STOP, flow
import history_study
from history_study import LEAST, LENGTHS, OFFSETS, aggregate, choose, report_public, tabulate, write

CONTRASTS = {  # name: (method, baseline)
    "both_signals_vs_pooled_state": ("channels", "pooled_state"),
    "both_signals_vs_month": ("channels", "month"),
    "both_signals_vs_local": ("channels", "local"),
    "slopes_by_place": ("own_slopes", "pooled_state"),
    "second_signal": ("all_signals", "own_slopes"),
    "two_factors": ("channels", "all_signals"),
    "group": ("channels", "channels_alone"),
    "alone_both_signals_vs_state": ("channels_alone", "state"),
    "pooled_state_vs_month": ("pooled_state", "month"),
    "network_as_in_060": ("local", "month"),
    # Supplementary contrast after the frozen ladder chose the direct fit.
    "direct_vs_pooled_state": ("all_signals", "pooled_state"),
}
LADDER = ("month", "pooled_season", "pooled_state", "own_slopes", "all_signals", "channels")
TABLED = ("month", "local", "pooled_state", "all_signals", "channels_alone", "channels")
GROUPS = 4  # simulated groups per scenario and offset, ten places each


SLOPES = (3, 30)
PUBLIC = (*METHODS, *(f"slope_{s}" for s in SLOPES), *(f"direct_{s}" for s in SLOPES))
COMPARISONS = CONTRASTS | {
    f"slope_{s}_vs_default": (f"slope_{s}", "channels") for s in SLOPES
} | {
    f"direct_{s}_vs_default": (f"direct_{s}", "all_signals") for s in SLOPES
} | {"vs_default_mixture": ("channels", "mixture")} | {
    # Supplementary contrasts after the frozen rule selected the direct fit.
    "direct_vs_" + method: ("all_signals", method)
    for method in ("local", "month", "mixture", "rare")
}


def signals(x):
    """Rate, pulse and run of the 64 values before every day."""
    return channels._signals(channels._contexts(x))


def paired(a, b, first):
    """The joint record as in the first study, plus both signals behind it."""
    y = channels._joint(a, b)
    base = stream(y, mixture_from=first)
    if not np.array_equal(base["eligible"], channels._supported(channels._contexts(y))):
        raise ValueError("The package and the study disagree on supported days")
    return base | dict(a=a, b=b, sa=signals(a), sb=signals(b), run=signals(y)[:, 2])


def weather(folder, station):
    """Maximum temperature >= 25 C, and precipitation >= 25 mm."""
    from ghcn import daily

    raw = (folder / f"{station}.dly").read_bytes()
    _, _, high, rain = daily(raw.decode("ascii"), station, STOP, return_channels=True)
    return [np.where(np.isnan(x), np.nan, (x >= 25).astype(float)) for x in (high, rain)]


def river(folder, pair):
    """Daily mean flow at each gauge at or above its own 97.5% quantile for 2000-2009."""
    out = []
    for site in pair:
        level = flow((folder / f"{site}.rdb").read_bytes(), STOP)
        early = level[: STARTS[10]]
        cut = np.quantile(early[np.isfinite(early)], HIGH, method="higher")
        out.append(np.where(np.isnan(level), np.nan, (level >= cut).astype(float)))
    return out


def prepare(job):
    kind, name, folder, pair, first = job
    if kind == "weather":
        a, b = weather(folder, name)
        files = [folder / f"{name}.dly"]
    else:
        a, b = river(folder, pair)
        files = [folder / f"{s}.rdb" for s in pair]
    data = paired(a, b, first)
    hashes = [hashlib.sha256(f.read_bytes()).hexdigest() for f in files]
    return data, dict(file_sha256=hashes, labels_sha256=digest(data["y"]))


def forecast(job):
    """Fit one group before one year. Return forecasts aligned to the given rows."""
    return {m: np.concatenate(v) for m, v in predict(*job, sensitivity=SLOPES).items()}


def simulate(job):
    """Score one simulated group against the probability that drew each joint day."""
    name, offset, index, years = job
    members = channel_sim.group(name, channel_sim.SCENARIOS[name] + offset, index)
    data = [paired(a, b, years[0]) for a, b, *_ in members]
    out = {}
    for year in years:
        some = [i for i, d in enumerate(data) if len(between(d["usable"], year - 1, year)) >= LEAST]
        at = {i: between(data[i]["eligible"], year, year + 1) for i in some}
        for k in LENGTHS if some else ():
            past = {i: data[i]["y"][between(data[i]["usable"], year - k, year)].sum() for i in some}
            got = predict([data[i] for i in some], year, k, [at[i] for i in some])
            for m, ps in got.items():
                for i, p in zip(some, ps):
                    q = members[i][4][at[i]]
                    kl = rel_entr(q, p) + rel_entr(1 - q, 1 - p)
                    add = [len(q), kl.sum(), ((p - q) ** 2).sum(), p.sum(), q.sum()]
                    for key in [(m, k)] + ([(m, k, "zero")] if past[i] == 0 else []):
                        out.setdefault(key, np.zeros((len(members), 5)))[i] += add
    late = slice(STARTS[years[0] - 2000], STARTS[years[-1] - 1999])
    return name, offset, out, [d["eligible"][late].mean() for d in data]


def protocol(years):
    """Protocol of the first study with the methods, code and constants of this one."""
    base = history_study.protocol(years)
    here, package = Path(__file__).parent, Path(channels.__file__).parent
    files = [*here.glob("history_*.py"), *here.glob("channel_*.py"), package / "channels.py", package / "forecast.py"]
    files += [here / "external.py", here / "ghcn.py", here / "rare_metrics.py"]
    files += [package / n for n in ("rare_network.json", "rare.py", "online.py")]
    names = "_SHARED _PLACE _SLOPE".split()
    return base | dict(
        code_sha256={f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(files)},
        methods=list(METHODS),
        constants=dict(
            joint_record=base["constants"],
            direct_ridge=channels._RIDGE.tolist(),
            both_signals=dict(
                ridge=[1.0, 0.1, 1.0, 0.1],
                **{n.strip("_").lower(): np.asarray(getattr(channels, n)).tolist() for n in names},
            ),
        ),
        contrasts={k: list(v) for k, v in CONTRASTS.items()},
        ladder=list(LADDER),
    )


def support(data, years):
    """Count fits with missing conditional observations, including empty groups."""
    out = {}
    for k in LENGTHS:
        places = groups = empty_place = empty_group = 0
        for year in years:
            for streams in data.values():
                counts = []
                for d in streams.values():
                    if len(between(d["usable"], year - 1, year)) < LEAST:
                        continue
                    rows = between(d["eligible"], year - k, year)
                    a, b = d["a"][rows], d["b"][rows]
                    counts.append(((a == 1) & np.isfinite(b), (b == 1) & np.isfinite(a)))
                if counts:
                    seen = np.array([[x.any(), y.any()] for x, y in counts])
                    places += len(seen)
                    groups += 1
                    empty_place += (~seen).sum()
                    empty_group += (~seen.any(axis=0)).sum()
        out[f"years_{k}"] = dict(
            place_conditionals=2 * places, group_conditionals=2 * groups,
            empty_place=empty_place, empty_group=empty_group,
        )
    return out


def cluster_checks(t, kind, regions, method="channels"):
    """Secondary checks only. Do not change training membership or the choice."""
    from history_study import interval

    n = t.sums(np.ones(len(t.y)))
    if kind == "rivers":
        ids = np.unique([regions[name] for name in t.names], return_inverse=True)[1]
        def combine(a):
            out = np.zeros((ids.max() + 1, a.shape[1]))
            np.add.at(out, ids, a)
            return out
        blocks = {"hydrologic_regions": (combine, np.zeros(ids.max() + 1))}
    else:
        pair = ("USW00094008", "CAN04036844")
        blocks = {}
        for name in pair:
            keep = np.asarray(t.names) != name
            blocks["omit_" + name] = (lambda a, keep=keep: a[keep], t.strata[keep])
    out = {}
    for label, (reduce, strata) in blocks.items():
        out[label] = {}
        for i, measure in enumerate(("logloss", "brier")):
            d = t.sums(t.difference(method, "pooled_state", LENGTHS, i))
            out[label][measure] = interval(reduce(d), reduce(n), strata)
    return out


def public(plan, pool, years, out, regions=None):
    tables = {}
    for kind, groups in plan.items():
        flat = [(*job, years[0]) for g in groups.values() for job in g.values()]
        done = dict(zip([j[1] for j in flat], pool.map(prepare, flat)))
        data = {g: {n: done[n][0] for n in members} for g, members in groups.items()}
        files = {n: meta for n, (_, meta) in done.items()}
        tables[kind], counts = tabulate(data, pool, years, forecast, PUBLIC)
        body = report_public(
            tables[kind], counts, files, list(groups), years, PUBLIC, COMPARISONS, TABLED, LADDER
        )
        spec = protocol(years) | dict(methods=PUBLIC, contrasts=COMPARISONS, slope_sensitivity=SLOPES)
        body["training_support"] = support(data, years)
        if regions is not None:
            body["cluster_checks"] = cluster_checks(tables[kind], kind, regions)
            body["direct_cluster_checks"] = cluster_checks(tables[kind], kind, regions, "all_signals")
        write(out / f"{kind}.json", dict(protocol=spec, **body))
        print(kind, "rows", body["rows"], "events", body["positive"], flush=True)
    write(out / "selection.json", choose(tables, LADDER))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=("public", "simulation"))
    parser.add_argument("--sites", type=Path, help="selection report of channel_sites.py")
    parser.add_argument("--weather", type=Path)
    parser.add_argument("--rivers", type=Path)
    parser.add_argument("--offsets", type=int, nargs="+", default=list(OFFSETS))
    parser.add_argument("--groups", type=int, default=GROUPS)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    years = range(2020, 2026)
    with ProcessPoolExecutor(args.workers) as pool:
        if args.part == "simulation":
            jobs = [
                (n, o, i, years) for n in channel_sim.SCENARIOS for o in args.offsets for i in range(args.groups)
            ]
            seeds = dict(
                seeds=channel_sim.SCENARIOS, offsets=args.offsets, groups=args.groups, places=channel_sim.GROUP, simulation_resampling="whole group within offset"
            )
            body = aggregate(
                pool.map(simulate, jobs), args.offsets, METHODS, CONTRASTS, "eight_rare_scenarios", cluster=True
            )
            spec = protocol(years) | seeds
            spec["bootstrap"]["unit"] = "whole group within offset"
            del spec["fixed_split_years"]
            write(args.out / "simulation.json", dict(protocol=spec, **body))
            return
        sites = json.loads(args.sites.read_text(encoding="utf-8"))
        plan = {"weather": {}, "rivers": {"united_states": {}}}
        for g, part in sites["weather"].items():
            plan["weather"][g] = {s: ("weather", s, args.weather, None) for s in part["chosen"]}
        regions = {}
        for r, part in sites["rivers"].items():
            for row in part["chosen"]:
                name = "-".join(row["pair"])
                regions[name] = r
                plan["rivers"]["united_states"][name] = ("river", name, args.rivers, row["pair"])
        public(plan, pool, years, args.out, regions)


if __name__ == "__main__":
    main()
