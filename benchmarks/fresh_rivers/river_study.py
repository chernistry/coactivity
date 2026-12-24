"""Test of the continuation forecasts on rivers and heat stations that no earlier study used.

    python -m pip install -e .
    python benchmarks/fresh_rivers/river_data.py DATA
    python benchmarks/fresh_rivers/river_study.py --data DATA --out NEW_FOLDER

Question, data and rules: research/fresh-rivers.md. PANEL_WORKERS sets the number of
processes and does not change the result.
"""

import argparse
import json
import os
import platform
import sys
from concurrent.futures import Future, ProcessPoolExecutor
from datetime import date
from multiprocessing import get_context
from pathlib import Path

# parallelism is by process; one thread each keeps sums bit-identical
os.environ.update(OMP_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", OPENBLAS_NUM_THREADS="1")

import numpy as np
import scipy

import river_data
import river_intervals as I
import river_methods as E
from coactivity._version import __version__
from river_data import FIRST

sys.dont_write_bytecode = True
DECADE = (1990, 1999)
FIRST_SCORED = 2000
SITES = river_data.SITES["rivers"]
LAST_YEAR = dict({c: v["last_year"] for c, v in SITES.items()}, heat=2025)
STRATUM = {c: v["stratum"] for c, v in SITES.items()}  # regions are resampled within a stratum
WORKERS = int(os.environ.get("PANEL_WORKERS", min(8, os.cpu_count() or 1)))
MUST_HAVE = 10     # a country with this many selected pairs and none usable means a broken reader: stop
SHARE = 0.9
MAX_TIED = 0.05    # largest share of 1990-1999 days at or above a series' own 97.5% level
MIN_CHANGED, MIN_REGIONS, MIN_HEAT_CHANGED = 200, 10, 100
SEEDS = (20261223, 1, 2, 3, 4)
MODELS = ("direct", "g4e5", "mixture", "hybrid", "simple", "spell")
# On changed rows a 95% (99%) interval passes a true null too often in simulation on the seen US panels, so these two
# comparisons use wider levels, fixed before any new value was read.
S3_LEVEL, I_LEVEL = 0.975, 0.999
MIN_GAIN = 0.05    # S1: smallest relative drop in cold log loss that counts as a gain
MIN_BETTER = 0.01  # S2: smallest relative drop against 0.7.0 that counts as "better"
MARGIN = 0.01      # S2: largest relative rise against 0.7.0 that still counts as "not worse"
OUT_DRAWS = 100_000  # leave-one-out intervals
NAMES = []  # region and pair names; the tables hold positions in this list, because text on millions of rows needs gigabytes


def code_of(names):
    """Positions in NAMES. New names are added in sorted order, so codes of one call sort like the names."""
    at = {n: i for i, n in enumerate(NAMES)}
    for n in sorted(set(names) - set(at)):
        at[n] = len(NAMES)
        NAMES.append(n)
    return np.array([at[n] for n in names], dtype=np.int32)


def text(value):
    """The name behind a code; a name stays as it is."""
    return value if isinstance(value, str) else NAMES[value]


# ---------- processes: every job has its own data and seed, so the order of execution does not matter ----------
_POOL = []


def submit(function, *args):
    if WORKERS <= 1:
        done = Future()
        done.set_result(function(*args))
        return done
    if not _POOL:
        _POOL.append(ProcessPoolExecutor(WORKERS, mp_context=get_context("spawn")))
    return _POOL[0].submit(function, *args)


# ---------- screen: missingness and thresholds only; no forecast, no replacement ----------
def covered(a, b, last):
    both = np.isfinite(a) & np.isfinite(b)
    edges = [(date(y, 1, 1) - FIRST).days for y in (DECADE[0], FIRST_SCORED, last + 1)]
    return all(both[i:j].mean() >= SHARE for i, j in zip(edges, edges[1:]))


def usable_threshold(level, positive):
    """Ties can make every day an event (an often dry river): the share at or above the level must stay small."""
    a, b = ((date(y, 1, 1) - FIRST).days for y in (DECADE[0], DECADE[1] + 1))
    early = level[a:b][np.isfinite(level[a:b])]
    cut = np.quantile(early, E.HIGH, method="higher")
    return (cut > 0 or not positive) and (early >= cut).mean() <= MAX_TIED


def screen(groups, last_years, positive=False):
    """groups: name -> {"pairs": {key: (level_a, level_b)}, "region": {key: region}}."""
    kept, report = {}, {}
    for name, g in groups.items():
        complete = {k: v for k, v in g["pairs"].items() if covered(*v, last_years[name])}
        kept[name] = {k: v for k, v in complete.items() if all(usable_threshold(x, positive) for x in v)}
        report[name] = dict(selected=len(g["pairs"]), covered=len(complete), threshold_usable=len(kept[name]))
    return kept, report


def score_panel(groups, last_years, positive=False, screened=None):
    kept, report = screened or screen(groups, last_years, positive)
    tables, jobs = {}, {}
    for name, keep in kept.items():
        if not keep:
            continue
        end = (date(last_years[name] + 1, 1, 1) - FIRST).days
        binary = {k: tuple(E.binary_high(x[:end], FIRST, DECADE) for x in v) for k, v in keep.items()}
        # the years of one group do not depend on each other
        jobs[name] = [submit(E.score_group, binary, FIRST, [year]) for year in range(FIRST_SCORED, last_years[name] + 1)]
    # all names at once: the order of codes is then the order of names, across groups too
    code_of([f"{n}:{groups[n]['region'][k]}" for n, keep in kept.items() for k in keep] + [k for keep in kept.values() for k in keep])
    for name in list(jobs):
        done = [f.result() for f in jobs.pop(name)]  # popped: the yearly results are freed after use
        rows, names = np.concatenate([r for r, _, _ in done]), done[0][1]
        gates = [g for _, _, some in done for g in some]
        if not len(rows):
            continue
        d = E.columns(rows)
        place = d["place"].astype(int)
        d["region"] = code_of([f"{name}:{groups[name]['region'][n]}" for n in names])[place]
        d["pair"] = code_of(names)[place]
        d["quarter"] = d["year"].astype(int) * 4 + (d["month"].astype(int) - 1) // 3
        tables[name] = d
        report[name].update(site_years=len(gates), g4e5_gate_open=sum(x["open"] for x in gates), spell_gate_open=sum(x["spell_open"] for x in gates),
                            largest_spell_gradient=max((x["spell_gradient"] for x in gates), default=0.0))
    return tables, report


# ---------- intervals ----------
def strata(tables):
    """Stratum -> its countries, in the order of the tables."""
    out = {}
    for name in tables:
        out.setdefault(STRATUM.get(name, name), []).append(name)
    return out


def parts(tables, a, b, rows, metric, keep=None):
    """One region x quarter table per stratum."""
    out = []
    for countries in strata(tables).values():
        region, quarter, diff = [], [], []
        for name in countries:
            d = tables[name]
            mask = d[rows] == 1
            if keep is not None:
                mask &= keep(name, d)
            if mask.any():
                region.append(d["region"][mask])
                quarter.append(d["quarter"][mask])
                diff.append(E.losses(d["y"][mask], d[a][mask])[metric] - E.losses(d["y"][mask], d[b][mask])[metric])
        if region:
            out.append(I.table(np.concatenate(region), np.concatenate(quarter), np.concatenate(diff)))
    return out


def region_names(tables, rows):
    """Region names of each table of `parts`, in its row order."""
    out = []
    for countries in strata(tables).values():
        found = [tables[n]["region"][tables[n][rows] == 1] for n in countries]
        found = [x for x in found if len(x)]
        if found:
            out.append([text(v) for v in np.unique(np.concatenate(found)).tolist()])
    return out


def without(chosen, names, country=None, region=None, year=None):
    """`parts` as if the rows of one country, region or year had never existed. names: `region_names`, "country:region"."""
    out = []
    for (v, n, quarters), regions in zip(chosen, names):
        r = np.array([x != region and x.split(":")[0] != country for x in regions])
        q = quarters // 4 != year if year is not None else np.ones(len(quarters), bool)
        r &= n[:, q].sum(1) > 0
        q &= n[r].sum(0) > 0
        if r.any():
            out.append((v[np.ix_(r, q)], n[np.ix_(r, q)], quarters[q]))
    return out


def interval(tables, a, b, rows, metric=0, level=0.99, seed=SEEDS[0], draws=None, keep=None):
    return I.stratified(parts(tables, a, b, rows, metric, keep), level, n_draws=draws or I.DRAWS, seed=seed)


def stable(tables, a, b, rows, metric, level):
    """`met`: the gain holds in all seeds. `harm`: at least one seed puts the whole interval above zero."""
    chosen = parts(tables, a, b, rows, metric)
    results = [f.result() for f in [submit(I.stratified, chosen, level, I.DRAWS, s) for s in SEEDS]]
    lows, highs = [r["low"] for r in results], [r["high"] for r in results]
    below, above = {h < 0 for h in highs}, {v > 0 for v in lows}
    return dict(results[0], met=below == {True}, harm=True in above, marginal=len(below) > 1 or len(above) > 1, lows=lows, highs=highs)


def count(tables, column):
    return int(sum(d[column].sum() for d in tables.values()))


def acted(d, model):
    """Cold rows on which this forecast differs from direct."""
    return (d["cold"] == 1) & (d[model] != d["direct"])


def changed_by(tables, model):
    return int(sum(acted(d, model).sum() for d in tables.values()))


def underpowered(tables, model):
    regions = {r for d in tables.values() for r in d["region"][acted(d, model)]}
    return changed_by(tables, model) < MIN_CHANGED or len(regions) < MIN_REGIONS


def level_of(tables, model, rows, metric=0):
    """Mean loss of one forecast over the chosen rows, pooled over countries."""
    total = days = 0.0
    for d in tables.values():
        mask = d[rows] == 1
        total += E.losses(d["y"][mask], d[model][mask])[metric].sum()
        days += mask.sum()
    return float(total / days)


# ---------- rules ----------
def gain(tables, model):
    """The S1 rule for any forecast: log loss at 99%, Brier at 95%, and at least MIN_GAIN lower log loss."""
    n = changed_by(tables, model)
    if n == 0:
        return dict(changed=0, met=False, verdict="not tested")
    out = dict(changed=n, logloss=stable(tables, model, "direct", "cold", 0, 0.99),
               brier=stable(tables, model, "direct", "cold", 1, 0.95))
    out["relative"] = out["logloss"]["mean"] / level_of(tables, "direct", "cold")
    out["met"] = out["logloss"]["met"] and out["brier"]["met"] and out["relative"] <= -MIN_GAIN
    out["verdict"] = "underpowered" if underpowered(tables, model) else ("met" if out["met"] else "not met")
    return out


def safety(tables, model):
    """Heat: harm is a 95% interval of model minus direct above zero, for either loss, in any seed."""
    n = changed_by(tables, model)
    if n < MIN_HEAT_CHANGED:
        return dict(changed=n, harms=False, verdict="not tested")
    res = {m: stable(tables, model, "direct", "cold", i, 0.95) for i, m in enumerate(("logloss", "brier"))}
    harms = any(r["harm"] for r in res.values())
    verdict = "harm detected" if harms else ("gain on heat" if all(r["met"] for r in res.values()) else "no harm detected")
    return dict(res, changed=n, harms=harms, verdict=verdict)


def verdict_heat(tables):
    out = {m: safety(tables, m) for m in ("spell", "g4e5", "simple")}
    if count(tables, "cold"):  # reported only
        out["versus"] = {f"{a} - {b}": interval(tables, a, b, "cold", 0, 0.95)
                         for a, b in (("spell", "g4e5"), ("spell", "simple"), ("spell", "hybrid"), ("g4e5", "simple"))}
    return out


def verdict_s(tables, heat):
    """Family S: does `spell` become the recommended opt-in continuation method?"""
    s1 = gain(tables, "spell")
    if s1["changed"] == 0:
        return dict(changed=0, S1=s1, verdict="not tested")
    shipped = level_of(tables, "g4e5", "cold")
    s2 = stable(tables, "spell", "g4e5", "cold", 0, 0.95)
    s2.update(relative=s2["mean"] / shipped, relative_low=s2["low"] / shipped, relative_high=s2["high"] / shipped, line=0.0)
    if s2["met"] and s2["relative"] <= -MIN_BETTER:
        s2["grade"] = "better"
    elif s2["harm"]:
        s2["grade"] = "worse"
    else:
        s2["grade"] = "not worse" if max(s2["highs"]) < MARGIN * shipped else "not shown"
        s2["line"] = MARGIN * shipped
    s3 = stable(tables, "spell", "mixture", "spell_changed", 0, S3_LEVEL)
    s4 = stable(tables, "spell", "simple", "cold", 0, 0.95)
    s5 = heat["spell"]["verdict"]
    failed = [k for k, ok in (("S2", s2["grade"] in ("better", "not worse")), ("S3", s3["met"]), ("S4", s4["met"])) if not ok]
    if underpowered(tables, "spell"):
        verdict = "underpowered"
    elif not s1["met"]:
        verdict = "S1 not met: no continuation gain established for spell"
    elif failed:
        verdict = "gain established, but spell is not adopted: " + ", ".join(failed)
    elif s5 == "harm detected":
        verdict = f"adopt spell for river floods only ({s2['grade']} against 0.7.0; heat: {s5})"
    else:
        verdict = f"adopt spell ({s2['grade']} against 0.7.0; heat: {s5})"
    return dict(changed=s1["changed"], S1=s1, S2=s2, S3=s3, S4=s4, S5=s5, verdict=verdict,
                strict_99={k: stable(tables, "spell", b, rows, 0, 0.99)["met"]
                           for k, b, rows in (("S2", "g4e5", "cold"), ("S3", "mixture", "spell_changed"), ("S4", "simple", "cold"))})


def verdict_i(tables):
    n = changed_by(tables, "g4e5")
    if n == 0:
        return dict(changed=0, verdict="not tested")
    # on changed rows the hybrid equals the mixture by construction
    out = {m: stable(tables, m, "mixture", "changed", 0, I_LEVEL) for m in ("g4e5", "simple")}
    verdict = "underpowered" if underpowered(tables, "g4e5") else ("met" if out["g4e5"]["met"] else "not met: withdraw or narrow")
    return dict(out, changed=n, verdict=verdict)


def verdict_ii(tables, heat):
    out = dict(changed=changed_by(tables, "g4e5"), simple_gain=gain(tables, "simple"), simple_on_heat=heat["simple"]["verdict"])
    if out["changed"] == 0:
        return dict(out, verdict="not tested")
    wins = stable(tables, "g4e5", "simple", "cold", 0, 0.99)
    weather = heat["simple"]["harms"] and not heat["g4e5"]["harms"]
    if underpowered(tables, "g4e5"):
        verdict = "underpowered"
    elif wins["met"] or weather:
        verdict = "gate justified"
    elif out["simple_gain"]["verdict"] == "met":
        verdict = "gate not shown to be needed: recommend the simple model over G4E5"
        if heat["simple"]["harms"]:
            verdict += ", for river floods only (harm on heat)"
    else:
        verdict = "gate not shown to be needed, and the simple model has no established gain over direct"
    return dict(out, wins=wins, weather_clause=weather, verdict=verdict)


def verdict_iii(tables):
    n = changed_by(tables, "g4e5")
    if n == 0:
        return dict(changed=0, verdict="not tested")
    ll = stable(tables, "g4e5", "direct", "cold", 0, 0.99)
    brier = stable(tables, "g4e5", "direct", "cold", 1, 0.95)
    verdict = "underpowered" if underpowered(tables, "g4e5") else ("met" if ll["met"] and brier["met"] else "not established")
    return dict(changed=n, logloss=ll, brier=brier, relative=ll["mean"] / level_of(tables, "direct", "cold"), verdict=verdict)


def decide(rivers, heat):
    on_heat = verdict_heat(heat)
    return dict(spell=verdict_s(rivers, on_heat), endpoint_i=verdict_i(rivers), endpoint_ii=verdict_ii(rivers, on_heat),
                endpoint_iii=verdict_iii(rivers), heat=on_heat)


# ---------- reported beside the verdicts; none of it changes them ----------
def sensitivities(tables, a, b, rows, level, full, metric=0, line=0.0, side="high", least=None, draws=None):
    return prepare(tables, a, b, rows, level, full, metric, line, side, least, draws)()


def prepare(tables, a, b, rows, level, full, metric=0, line=0.0, side="high", least=None, draws=None):
    """Send the resampling jobs of one bound and return a function that collects them.

    Other resampling units, years, and leave-one-out results.

    full: the deciding bound on all data, on `side`. least: the relative change that the rule asks for, if any.
    """
    draws = draws or I.DRAWS
    kept = {n: d for n, d in tables.items() if (d[rows] == 1).any()}
    if not kept:
        return dict
    mask = {n: d[rows] == 1 for n, d in kept.items()}
    pooled = {k: np.concatenate([d[k][mask[n]] for n, d in kept.items()]) for k in ("region", "quarter", "year", "month", "pair")}
    countries = sorted(mask)
    country = np.concatenate([np.full(int(m.sum()), countries.index(n), np.int32) for n, m in mask.items()])
    say = dict(year=int, region=text, country=countries.__getitem__)
    ref = np.concatenate([E.losses(d["y"][mask[n]], d[b][mask[n]])[metric] for n, d in kept.items()])
    x = np.concatenate([E.losses(d["y"][mask[n]], d[a][mask[n]])[metric] for n, d in kept.items()]) - ref
    year, whole = pooled["year"].astype(int), float(x.sum() / ref.sum())
    out = dict(rows=len(x), line=line, side=side, level=level, relative=whole, least=least)
    for label, unit, block, kind in (
        ("countries_pooled", "region", pooled["quarter"], "crossed"),
        ("region_x_year", "region", year, "crossed"),
        ("region_quarter_cells", "region", pooled["quarter"], "cells"),
        ("regions_only", "region", pooled["quarter"], "regions"),
        ("pair_x_month", "pair", year * 12 + pooled["month"].astype(int), "crossed"),
    ):
        out[label] = submit(I.summary, *I.cells(pooled[unit], block, x), level, kind, draws)
    total = x.sum()
    out["per_year"] = {str(y): dict(mean=float(x[year == y].mean()), share_of_sum=float(x[year == y].sum() / total) if total else 0.0,
                                    rows=int((year == y).sum())) for y in np.unique(year).tolist()}
    flips, chosen = [], parts(kept, a, b, rows, metric)
    names, later = region_names(kept, rows), []
    for unit, column in (("year", year), ("region", pooled["region"]), ("country", country)):
        label = f"leave_one_{unit}_out"
        (values, where), out[label] = np.unique(column, return_inverse=True), {}
        change, level_sum = np.bincount(where, weights=x), np.bincount(where, weights=ref)
        for i, v in enumerate(map(say[unit], values.tolist()) if len(values) > 1 else ()):
            job = submit(I.stratified, without(chosen, names, **{unit: v}), level, min(draws, OUT_DRAWS), SEEDS[0])
            later.append((label, v, job, float((total - change[i]) / (level_sum.sum() - level_sum[i]))))

    def finish():
        for key, value in out.items():
            if isinstance(value, Future):
                out[key] = value.result()
        for label, v, job, relative in later:
            r = job.result()
            out[label][str(v)] = dict(mean=r["mean"], low=r["low"], high=r["high"], relative=relative)
            if (r[side] < line) != (full < line):
                flips.append(f"{label}: {v}")
            if least is not None and (relative <= least) != (whole <= least):
                flips.append(f"{label}: {v} (relative change {relative:+.1%})")
        return dict(out, fragile=bool(flips), flips=flips)

    return finish


def all_sensitivities(rivers, result, draws=None):
    """One entry per deciding bound, at its own level, side, line and required relative change."""
    jobs, s = {}, result["spell"]

    def add(name, a, b, rows, r, metric=0, line=0.0, side="high", least=None):
        # a gain needs every seed and harm needs one, so the largest bound over the seeds decides in both cases
        jobs[name] = (rivers, a, b, rows, r["level"], max(r[side + "s"]), metric, line, side, least, draws)

    if s["changed"]:
        grade = s["S2"]["grade"]
        add("S1 log loss", "spell", "direct", "cold", s["S1"]["logloss"], least=-MIN_GAIN)
        add("S1 Brier", "spell", "direct", "cold", s["S1"]["brier"], metric=1)
        add("S2", "spell", "g4e5", "cold", s["S2"], line=s["S2"]["line"], side="low" if grade == "worse" else "high",
            least=-MIN_BETTER if grade == "better" else None)
        add("S3", "spell", "mixture", "spell_changed", s["S3"])
        add("S4", "spell", "simple", "cold", s["S4"])
    if result["endpoint_iii"]["changed"]:
        add("i", "g4e5", "mixture", "changed", result["endpoint_i"]["g4e5"])
        add("ii", "g4e5", "simple", "cold", result["endpoint_ii"]["wins"])
        add("iii log loss", "g4e5", "direct", "cold", result["endpoint_iii"]["logloss"])
        add("iii Brier", "g4e5", "direct", "cold", result["endpoint_iii"]["brier"], metric=1)
    g = result["endpoint_ii"]["simple_gain"]
    if g["changed"]:
        add("simple log loss", "simple", "direct", "cold", g["logloss"], least=-MIN_GAIN)
        add("simple Brier", "simple", "direct", "cold", g["brier"], metric=1)
    waiting = {name: prepare(*job) for name, job in jobs.items()}
    return {name: collect() for name, collect in waiting.items()}


def by_run(tables):
    """Calibration by the length of the joint spell."""
    if not tables:
        return {}
    d = {k: np.concatenate([t[k] for t in tables.values()]) for k in ("spell_changed", "run", "y") + MODELS}
    fired, run, out = d["spell_changed"] == 1, d["run"].astype(int), {}
    for r in range(1, 9):
        k = fired & (run == r if r < 8 else run >= 8)
        if k.any():
            out[str(r) if r < 8 else "8+"] = dict(rows=int(k.sum()), seen=float(d["y"][k].mean()), **{m: float(d[m][k].mean()) for m in MODELS})
    return out


def losses_on(d, mask):
    """Days, events, and for each forecast the mean log loss, the Brier score and the expected number of events."""
    return dict(days=int(mask.sum()), events=int(d["y"][mask].sum()), **{
        m: [float(v.mean()) for v in E.losses(d["y"][mask], d[m][mask])] + [float(d[m][mask].sum())] for m in MODELS})


def levels(tables):
    """Per country and pooled: log loss, Brier and expected counts of all six forecasts."""
    if not tables:
        return {}
    out, pooled = {}, {k: np.concatenate([d[k] for d in tables.values()]) for k in ("y", "cold", "changed", "spell_changed") + MODELS}
    for name, d in [*tables.items(), ("all", pooled)]:
        for rows in ("cold", "changed", "spell_changed"):
            mask = d[rows] == 1
            if mask.any():
                out[f"{name}|{rows}"] = losses_on(d, mask)
    return out


def splits(tables):
    """Added after scoring; no rule uses it.

    days: the days that `simple` changes, by whether g4e5 and spell act there. The interval compares `simple` with
    the mixture on all of them. gain: on how many pairs and years cold log loss is better or worse than direct, and,
    if it is better overall, the largest share of one pair or year.
    """
    tables = {n: dict(d, simple_changed=acted(d, "simple") * 1.0) for n, d in tables.items()}
    if not count(tables, "simple_changed"):
        return {}
    d = {k: np.concatenate([t[k] for t in tables.values()])
         for k in ("y", "cold", "pair", "year", "changed", "spell_changed", "simple_changed") + MODELS}
    on, cold, days, gains = d["simple_changed"] == 1, d["cold"] == 1, {}, {}
    for label, column in (("g4e5", "changed"), ("spell", "spell_changed")):
        for state, mask in (("acts", on & (d[column] == 1)), ("idle", on & (d[column] != 1))):
            if mask.any():
                days[f"{label} {state}"] = losses_on(d, mask)
    base = E.losses(d["y"][cold], d["direct"][cold])[0]
    for m in ("g4e5", "simple", "spell"):
        change, gains[m] = E.losses(d["y"][cold], d[m][cold])[0] - base, {}
        for unit, say in (("pair", text), ("year", int)):
            values, where = np.unique(d[unit][cold], return_inverse=True)
            sums = np.bincount(where, weights=change)
            gains[m][unit] = dict(better=int((sums < 0).sum()), equal=int((sums == 0).sum()), worse=int((sums > 0).sum()))
            if sums.sum() < 0:
                top = int(np.argmin(sums))
                gains[m][unit].update(largest=say(values[top]), share_of_largest=float(sums[top] / sums.sum()))
    return dict(days=dict(all=losses_on(d, on), **days), gain=gains,
                simple_minus_mixture=interval(tables, "simple", "mixture", "simple_changed", 0, 0.95))


def compact(extra):
    """Leave-one-region-out results are many; keep the lowest and the highest deciding bound."""
    out = {}
    for name, e in extra.items():
        e, regions = dict(e), e.get("leave_one_region_out", {})
        if regions:
            bound = sorted((r[e["side"]], region) for region, r in regions.items())
            e["leave_one_region_out"] = dict(regions=len(regions), lowest=bound[0], highest=bound[-1])
        out[name] = e
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True, help="folder filled by river_data.py")
    parser.add_argument("--out", type=Path, required=True, help="folder for public.json")
    args = parser.parse_args(argv)
    target = args.out / "public.json"
    if target.exists():
        parser.error(f"{target} exists")
    args.out.mkdir(parents=True, exist_ok=True)
    code = [river_data.HERE / f"{name}.py" for name in ("river_study", "river_methods", "river_intervals", "river_data", "remote_zip")]
    protocol = dict(sites_sha256=river_data.digest(river_data.SITE_FILE), seeds=SEEDS, draws=I.DRAWS, leave_one_out_draws=OUT_DRAWS,
                    code_sha256={p.name: river_data.digest(p) for p in code},
                    versions=dict(python=platform.python_version(), coactivity=__version__, numpy=np.__version__, scipy=scipy.__version__))
    river_groups, heat_groups, absent = river_data.load(args.data)
    heat_years = {k: LAST_YEAR["heat"] for k in heat_groups}
    kept, heat_kept = screen(river_groups, LAST_YEAR, positive=True), screen(heat_groups, heat_years)
    empty = [name for name, pairs in kept[0].items() if not pairs and kept[1][name]["selected"] >= MUST_HAVE]
    if empty or not any(kept[0].values()) or not any(heat_kept[0].values()):
        raise SystemExit(f"no usable pair {empty}: check the reader; nothing was scored")
    rivers, river_report = score_panel(river_groups, LAST_YEAR, screened=kept)
    heat, heat_report = score_panel(heat_groups, heat_years, screened=heat_kept)
    result = decide(rivers, heat)
    result.update(protocol=protocol, coverage=dict(rivers=river_report, heat=heat_report, absent_at_source=absent),
                  levels=dict(rivers=levels(rivers), heat=levels(heat)), by_run=dict(rivers=by_run(rivers), heat=by_run(heat)),
                  splits=dict(rivers=splits(rivers), heat=splits(heat)),
                  sensitivity=compact(all_sensitivities(rivers, result)))
    target.write_text(json.dumps(result, indent=1, default=lambda v: v.item(), allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({**{k: result[k]["verdict"] for k in ("spell", "endpoint_i", "endpoint_ii", "endpoint_iii")},
                      "heat": {m: result["heat"][m]["verdict"] for m in ("spell", "g4e5", "simple")}}, indent=1))


if __name__ == "__main__":
    main()
