"""Compare frozen estimators when 1, 3, 5 or 10 earlier years are available.

Every method and history length scores the same resolved days. Models are
refitted each 1 January on the preceding years only. The protocol was fixed
in research/history-length.md before any outcome of the scored series was read.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import platform

import numpy as np
import scipy
from scipy.special import rel_entr
from scipy.stats import chi2

import history_methods
from history_data import MONTH, STARTS, between, digest, river, stream, weather
from history_methods import POOLED, SINGLE, predict
from history_sim import SCENARIOS, STREAMS, streams
from rare_metrics import EDGES, metrics

LENGTHS = (1, 3, 5, 10)
LEAST = 180  # resolved, supported days in the year before a scored year
METHODS = ("history", "mixture", "rare", "month", "kernel", "local", *SINGLE, *POOLED)
LOW = np.array(
    [0, 0.0005, 0.001, 0.002, 0.003, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.03, 0.05, 0.1, 1]
)
CONTRASTS = {  # name: (method, baseline)
    "network_on_season": ("season_network", "season"),
    "network_on_state": ("state_network", "state"),
    "network_on_pooled_state": ("pooled_state_network", "pooled_state"),
    "network_as_in_060": ("local", "month"),
    "smooth_season": ("season", "month"),
    "window_season": ("kernel", "month"),
    "partial_pooling": ("pooled_season", "season"),
    "recent_state": ("pooled_state", "pooled_season"),
    "forgetting": ("season_forget", "season"),
    "pooled_state_vs_month": ("pooled_state", "month"),
    "pooled_state_vs_local": ("pooled_state", "local"),
    "local_years_vs_frozen": ("month", "rare"),
}
LADDER = (  # from the simplest to the most complex
    "month",
    "season",
    "pooled_season",
    "state",
    "pooled_state",
    "state_network",
    "pooled_state_network",
)
TABLED = ("rare", "month", "local", "season", "pooled_season", "pooled_state", "pooled_state_network")
SEEDS, DRAWS, OFFSETS, BLOCK = (3201, 3202, 3203), 2000, (0, 1000, 2000), 10
CALENDAR_YEAR = np.searchsorted(STARTS, np.arange(STARTS[-1]), side="right") + 1999


def write(path, value):
    """Strict JSON with eight significant digits and one line per flat list."""

    def text(v, pad):
        if isinstance(v, dict):
            inner = pad + " "
            rows = [f"{inner}{json.dumps(str(k))}: {text(a, inner)}" for k, a in v.items()]
            return "{\n" + ",\n".join(rows) + f"\n{pad}}}" if rows else "{}"
        if isinstance(v, (list, tuple)):
            if any(isinstance(a, dict) for a in v):
                return "[\n" + ",\n".join(f"{pad} {text(a, pad + ' ')}" for a in v) + f"\n{pad}]"
            return "[" + ", ".join(text(a, pad) for a in v) + "]"
        if isinstance(v, (float, np.floating)):
            v = float(f"{v:.8g}")
        elif isinstance(v, np.integer):
            v = int(v)
        return json.dumps(v, allow_nan=False)

    path.write_text(text(value, "") + "\n", encoding="utf-8")


def losses(y, p):
    q = np.clip(p, 1e-12, 1 - 1e-12)
    return np.stack([-(y * np.log(q) + (1 - y) * np.log1p(-q)), (p - y) ** 2])


def count_ratio(k, expected):
    """Observed over expected, with an exact Poisson interval for the count."""
    low = chi2.ppf(0.025, 2 * k) / 2 if k else 0.0
    return [float(v / expected) for v in (k, low, chi2.ppf(0.975, 2 * k + 2) / 2)]


def summary(y, p, *, tables=False):
    """0.6.0 metrics with its bin edges, then narrow low-risk bins and counts."""
    out = metrics(y, p)
    old = out.pop("reliability")
    bins = np.searchsorted(LOW[1:-1], p, side="right")
    n, hits, mass = (np.bincount(bins, weights=w, minlength=len(LOW) - 1) for w in (None, y, p))
    rank = np.argsort(p, kind="stable")
    last = np.append(np.diff(p[rank]) > 0, True)  # tied forecasts form one step
    out |= dict(
        expected=p.sum(),
        observed_over_expected=count_ratio(int(y.sum()), p.sum()),
        ece_low=abs(mass - hits).sum() / len(y),
        largest_cumulative_gap=abs(np.cumsum((y - p)[rank])[last]).max() / len(y),
    )
    if tables:  # lower edge, upper edge, days, events, expected events
        out["bins_060"] = [[r[k] for k in ("lower", "upper", "n", "positive", "expected")] for r in old]
        out["bins_low"] = [list(r) for r in zip(LOW, LOW[1:], n, hits.astype(int), mass) if r[2]]
    return out


def resample(shape, strata, seed, over):
    """Counts of streams, drawn within strata, and of calendar blocks."""
    rng = np.random.default_rng(seed)
    s, b = shape
    ws, wb = np.ones((DRAWS, s)), np.ones((DRAWS, b))
    if "streams" in over:
        for g in np.unique(strata):
            k = np.flatnonzero(strata == g)
            ws[:, k] = rng.multinomial(len(k), np.full(len(k), 1 / len(k)), DRAWS)
    if "blocks" in over:
        wb = rng.multinomial(b, np.full(b, 1 / b), DRAWS).astype(float)
    return ws, wb


def interval(d, n, strata, *, seed=SEEDS[0], over=("streams", "blocks"), level=0.95):
    """Paired mean and percentile interval. Streams in rows, blocks in columns."""
    ws, wb = resample(n.shape, strata, seed, over)
    draws = ((ws @ d) * wb).sum(1) / ((ws @ n) * wb).sum(1)
    return [d.sum() / n.sum(), *np.quantile(draws, [(1 - level) / 2, (1 + level) / 2])]


class Table:
    """Aligned rows of one dataset. p maps (method, years of history) to forecasts."""

    def __init__(self, y, series, day, strata, names, p, zero, first):
        self.y, self.series, self.day, self.strata, self.names = y, series, day, strata, names
        self.p, self.zero = p, zero
        self.block = 12 * (CALENDAR_YEAR[day] - first) + MONTH[day] - 1
        self.blocks = 12 * (int(CALENDAR_YEAR[day].max()) - first + 1)

    def sums(self, values, width=1):
        """Totals by stream and block of `width` calendar months."""
        shape = len(self.names), self.blocks // width
        index = self.series * shape[1] + self.block // width
        return np.bincount(index, weights=values, minlength=shape[0] * shape[1]).reshape(shape)

    def difference(self, method, base, lengths, which):
        return np.mean(
            [
                losses(self.y, self.p[method, k])[which] - losses(self.y, self.p[base, k])[which]
                for k in lengths
            ],
            0,
        )


def ece_contrast(t, method, base):
    """Difference in the 0.6.0 calibration error under the same resampling."""
    n = t.sums(np.ones(len(t.y)))
    ws, wb = resample(n.shape, t.strata, SEEDS[0], ("streams", "blocks"))
    total = ((ws @ n) * wb).sum(1)

    def error(m, k):
        p = t.p[m, k]
        bins = np.searchsorted(EDGES[1:-1], p, side="right")
        gaps = [t.sums((p - t.y) * (bins == b)) for b in range(len(EDGES) - 1)]
        draws = sum(abs(((ws @ g) * wb).sum(1)) for g in gaps) / total
        return sum(abs(g.sum()) for g in gaps) / n.sum(), draws

    out, every = {}, []
    for k in LENGTHS:
        (a, da), (b, db) = error(method, k), error(base, k)
        every.append((a - b, da - db))
        out[f"years_{k}"] = [a - b, *np.quantile(da - db, [0.025, 0.975])]
    mean = np.mean([d for _, d in every], 0)
    out["mean"] = [np.mean([d for d, _ in every]), *np.quantile(mean, [0.025, 0.975])]
    return out


def contrast(t, method, base, fixed):
    """Differences method minus baseline. Negative values favour the method."""
    out = {}
    n = t.sums(np.ones(len(t.y)))
    for which, loss in enumerate(("logloss", "brier")):
        part = {
            f"years_{k}": interval(t.sums(t.difference(method, base, [k], which)), n, t.strata)
            for k in (*LENGTHS, fixed)
        }
        values = t.difference(method, base, LENGTHS, which)
        d = t.sums(values)
        part["mean"] = interval(d, n, t.strata)
        wide = {w: (t.sums(values, w), t.sums(np.ones(len(values)), w)) for w in (3, 12)}
        yearly, size = wide[12]
        part["mean_other_blocks"] = dict(
            quarters=interval(*wide[3], t.strata),
            years=interval(*wide[12], t.strata),
            streams_only=interval(d, n, t.strata, over=("streams",)),
            months_only=interval(d, n, t.strata, over=("blocks",)),
            **{f"seed_{s}": interval(d, n, t.strata, seed=s) for s in SEEDS[1:]},
        )
        part["mean_by_year"] = list(yearly.sum(0) / size.sum(0))
        part["mean_by_stratum"] = {
            str(g): interval(d[t.strata == g], n[t.strata == g], np.zeros((t.strata == g).sum()))
            for g in np.unique(t.strata)
        }
        by = d.sum(1) / np.maximum(n.sum(1), 1)
        part["streams_worse"] = [int((by > 0).sum()), len(by)]
        part["worst_streams"] = {t.names[i]: by[i] for i in np.argsort(-by)[:5]}
        out[loss] = part
    out["ece_060"] = ece_contrast(t, method, base)
    return out


def choose(tables, ladder=LADDER):
    """Keep the simplest method unless a more complex one is clearly better.

    Clearly better means a 99% interval of the mean log-loss difference below
    zero on at least one dataset, and no dataset on which a 95% interval of the
    log-loss or Brier difference lies above zero. These intervals are pairwise,
    without family-wise error control.
    """
    pairs, beaten = {}, {m: [] for m in ladder}
    for k, base in enumerate(ladder):
        for method in ladder[k + 1 :]:
            row = {}
            for kind, t in tables.items():
                n = t.sums(np.ones(len(t.y)))
                log, brier = (t.sums(t.difference(method, base, LENGTHS, w)) for w in (0, 1))
                row[kind] = dict(
                    logloss_99=interval(log, n, t.strata, level=0.99),
                    logloss_95=interval(log, n, t.strata),
                    brier_95=interval(brier, n, t.strata),
                )
            wins = any(r["logloss_99"][2] < 0 for r in row.values())
            harms = any(r[a][1] > 0 for r in row.values() for a in ("logloss_95", "brier_95"))
            pairs[f"{method} vs {base}"] = row | dict(better=wins and not harms)
            if wins and not harms:
                beaten[base].append(method)
    return dict(
        selected=next(m for m in ladder if not beaten[m]), clearly_better=beaten, pairs=pairs
    )


def prepare(job):
    kind, name, folder, pair, first = job
    if kind == "weather":
        y, files = weather(folder, name), [folder / f"{name}.dly"]
    else:
        y, files = river(folder, pair), [folder / f"{s}.rdb" for s in pair]
    hashes = [hashlib.sha256(f.read_bytes()).hexdigest() for f in files]
    return stream(y, mixture_from=first), dict(file_sha256=hashes, labels_sha256=digest(y))


def forecast(job):
    """Fit one group before one year. Return forecasts aligned to the given rows."""
    return {m: np.concatenate(v) for m, v in predict(*job).items()}


def tabulate(groups, pool, years, forecast=forecast, methods=METHODS):
    """Forecast every scored row. groups maps a stratum to {stream name: data}."""
    fixed = years[0] - 2000
    names = [n for g in groups.values() for n in g]
    data = [d for g in groups.values() for d in g.values()]
    strata = np.repeat(np.arange(len(groups)), [len(g) for g in groups.values()])
    rows, allowed, thin = {}, {}, dict.fromkeys(names, 0)
    for n, d in zip(names, data):
        for year in years:
            rows[n, year] = between(d["usable"], year, year + 1)
            allowed[n, year] = len(between(d["usable"], year - 1, year)) >= LEAST
            if not allowed[n, year]:
                thin[n] += len(rows[n, year])
                rows[n, year] = rows[n, year][:0]
    span, position = int(STARTS[-1]), {n: i for i, n in enumerate(names)}
    jobs, keys = [], []
    for g in groups.values():
        for year in years:
            # An outage during the scoring year must not change a sibling's fit.
            some = [n for n in g if allowed[n, year]]
            at = [rows[n, year] for n in some]
            for k in LENGTHS if some else ():
                jobs.append(([g[n] for n in some], year, k, at))
                keys.append((k, some, at))
        some = [n for n in g if len(between(g[n]["usable"], 2000, years[0])) >= LEAST]
        at = [np.concatenate([rows[n, y] for y in years]) for n in some]
        if some:
            jobs.append(([g[n] for n in some], years[0], fixed, at))
            keys.append((fixed, some, at))
    full = {(m, k): np.full(len(names) * span, np.nan) for m in methods for k in (*LENGTHS, fixed)}
    for (k, some, at), got in zip(keys, pool.map(forecast, jobs)):
        where = np.concatenate([position[n] * span + a for n, a in zip(some, at)])
        for m, p in got.items():
            full[m, k][where] = p
    # Derive the mask from observed support, independent of any method.
    where = np.concatenate([position[n] * span + rows[n, y] for n in names for y in years])
    if any(np.count_nonzero(np.isfinite(v)) != len(where) for v in full.values()):
        raise ValueError("Unequal scored row counts")
    series, day = where // span, where % span
    zero = {}
    for k in LENGTHS:  # calendar months without an event in the available history
        flag, exposure = np.zeros(len(where), bool), np.zeros(len(where))
        for i, d in enumerate(data):
            for year in years:
                sel = (series == i) & (CALENDAR_YEAR[day] == year)
                train = between(d["usable"], year - k, year)
                n = np.bincount(MONTH[train], minlength=13)
                hits = np.bincount(MONTH[train], weights=d["y"][train], minlength=13)
                flag[sel], exposure[sel] = hits[MONTH[day[sel]]] == 0, n[MONTH[day[sel]]]
        zero[k] = flag, exposure
    counts = {}
    for n, d in zip(names, data):
        late = np.zeros(len(d["y"]), bool)
        late[STARTS[years[0] - 2000] : STARTS[years[-1] - 1999]] = True
        known = np.isfinite(d["y"])
        used = np.concatenate([rows[n, y] for y in years])
        counts[n] = dict(
            days=late.sum(),
            unresolved_target=(late & ~known).sum(),
            abstained=(late & known & ~d["eligible"]).sum(),
            thin_history=thin[n],
            scored=len(used),
            positive=int(d["y"][used].sum()),
        )
    y = np.concatenate([d["y"] for d in data])[where]
    p = {k: v[where] for k, v in full.items()}
    if not all(np.isfinite(v).all() for v in p.values()):
        raise ValueError("Unequal scored rows")
    return Table(y, series, day, strata, names, p, zero, years[0]), counts


def zero_months(t, methods=METHODS):
    """Score station months whose available history holds no event."""
    out = {}
    for k in LENGTHS:
        flag, exposure = t.zero[k]
        y = t.y[flag]
        block = dict(
            months=len(np.unique(t.series[flag] * 1000 + t.block[flag])),
            days=len(y),
            positive=int(y.sum()),
            mean_training_days=exposure[flag].mean() if len(y) else None,
        )
        if len(y):
            block["methods"] = {
                m: dict(
                    expected=p.sum(),
                    observed_over_expected=count_ratio(block["positive"], p.sum()),
                    logloss=losses(y, p)[0].mean(),
                    brier=losses(y, p)[1].mean(),
                )
                for m in methods
                for p in [t.p[m, k][flag]]
            }
        out[f"years_{k}"] = block
    return out


def report_public(
    t, counts, files, groups, years, methods=METHODS, contrasts=CONTRASTS, tabled=TABLED, ladder=LADDER
):
    fixed = years[0] - 2000
    keys = ("n", "positive", "expected", "bias", "brier", "logloss", "ece")
    by_stratum = {}
    for i, g in enumerate(groups):
        sel = t.strata[t.series] == i
        by_stratum[g] = {
            f"years_{k}": {
                m: {a: summary(t.y[sel], t.p[m, k][sel])[a] for a in keys} for m in methods
            }
            for k in LENGTHS
        }
    return dict(
        rows=len(t.y),
        positive=int(t.y.sum()),
        refusals={
            a: sum(int(c[a]) for c in counts.values())
            for a in ("days", "unresolved_target", "abstained", "thin_history", "scored")
        },
        strata=list(groups),
        models={
            f"years_{k}": {m: summary(t.y, t.p[m, k], tables=m in tabled) for m in methods}
            for k in (*LENGTHS, fixed)
        },
        contrasts={name: contrast(t, *pair, fixed) for name, pair in contrasts.items()},
        months_without_events=zero_months(t, methods),
        by_stratum=by_stratum,
        streams={
            n: counts[n] | files.get(n, {}) | dict(logloss=by_stream(t, i, ladder))
            for i, n in enumerate(t.names)
        },
    )


def by_stream(t, i, ladder):
    """Mean log loss of one stream after 1, 3, 5 and 10 years of history."""
    row = t.series == i
    if not row.any():
        return {}
    return {
        m: [losses(t.y[row], t.p[m, k][row])[0].mean() for k in LENGTHS]
        for m in dict.fromkeys(("month", "local", *ladder))
    }


def simulate(job):
    """Score every eligible day against the probability that drew its outcome."""
    name, offset, part, count, years = job
    rows = list(streams(name, count, SCENARIOS[name] + offset))[part : part + BLOCK]
    data = [stream(x, mixture_from=years[0]) for x, _, _ in rows]
    out = {}
    for year in years:
        some = [i for i, d in enumerate(data) if len(between(d["usable"], year - 1, year)) >= LEAST]
        at = {i: between(data[i]["eligible"], year, year + 1) for i in some}
        for k in LENGTHS if some else ():
            past = {i: data[i]["y"][between(data[i]["usable"], year - k, year)].sum() for i in some}
            got = predict([data[i] for i in some], year, k, [at[i] for i in some])
            for m, ps in got.items():
                for i, p in zip(some, ps):
                    q = rows[i][2][at[i]]
                    kl = rel_entr(q, p) + rel_entr(1 - q, 1 - p)
                    add = [len(q), kl.sum(), ((p - q) ** 2).sum(), p.sum(), q.sum()]
                    for key in [(m, k)] + ([(m, k, "zero")] if past[i] == 0 else []):
                        out.setdefault(key, np.zeros((len(rows), 5)))[i] += add
    late = slice(STARTS[years[0] - 2000], STARTS[years[-1] - 1999])
    return name, offset, out, [d["eligible"][late].mean() for d in data]


def report_simulation(pool, offsets, count, years):
    jobs = [
        (n, o, part, count, years)
        for n in SCENARIOS
        for o in offsets
        for part in range(0, count, BLOCK)
    ]
    return aggregate(pool.map(simulate, jobs), offsets)


def aggregate(parts, offsets, methods=METHODS, contrasts=CONTRASTS, label="seven_rare_scenarios", *, cluster=False):
    """Excess losses over the drawing probability by scenario, seed and contrast."""
    raw = {}
    for name, offset, out, eligible in parts:
        raw.setdefault(name, []).append((offset, out, eligible))
    names, pairs, result, means = methods, contrasts, {}, {}
    for name, parts in raw.items():
        strata = np.concatenate([np.full(len(e), offsets.index(o)) for o, _, e in parts])
        get = {
            key: np.concatenate([out.get(key, np.zeros((len(e), 5))) for _, out, e in parts])
            for key in set().union(*(out for _, out, _ in parts))
        }

        def ratios(a):
            n, kl, sq, p, q = a.sum(0)
            return dict(excess_logloss=kl / n, excess_brier=sq / n, mean=p / n, expected_over_true=p / q)

        methods = {f"years_{k}": {m: ratios(get[m, k]) for m in names} for k in LENGTHS}
        for k in LENGTHS:
            for m in names:
                a = get[m, k]
                methods[f"years_{k}"][m]["excess_logloss_by_seed"] = [
                    a[strata == s, 1].sum() / a[strata == s, 0].sum() for s in range(len(offsets))
                ]
        # Two-signal groups share parameters and fitted coefficients.
        units = np.array([offsets.index(o) for o, _, _ in parts]) if cluster else strata

        def paired(d, n):
            if cluster:
                d, n = (v.reshape(len(parts), -1).sum(1, keepdims=True) for v in (d, n))
            return interval(d, n, units, over=("streams",))

        contrasts = {}
        for key, (method, base) in pairs.items():
            contrasts[key] = {}
            for which, loss in ((1, "logloss"), (2, "brier")):
                d = {k: (get[method, k] - get[base, k])[:, which, None] for k in LENGTHS}
                n = get[base, 1][:, :1]
                contrasts[key][loss] = {
                    f"years_{k}": paired(d[k], n) for k in LENGTHS
                } | {"mean": paired(np.mean(list(d.values()), 0), n)}
        quiet = {}
        for k in LENGTHS:
            if ("month", k, "zero") in get and get["month", k, "zero"][:, 0].sum():
                quiet[f"years_{k}"] = {
                    m: dict(days=int(get[m, k, "zero"][:, 0].sum())) | ratios(get[m, k, "zero"])
                    for m in names
                }
        n, _, _, _, q = get["month", 10].sum(0)
        result[name] = dict(
            streams=len(strata),
            true_mean_probability=q / n,
            eligible_share=np.mean([v for _, _, e in parts for v in e]),
            methods=methods,
            contrasts=contrasts,
            streams_without_events=quiet,
        )
        means[name] = {
            m: np.mean([methods[f"years_{k}"][m]["excess_logloss"] for k in LENGTHS]) for m in names
        }
    rare = [n for n in result if n != "common"]
    return dict(
        mean_excess_logloss={
            label: {m: np.mean([means[n][m] for n in rare]) for m in names},
            **means,
        },
        scenarios=result,
    )


def protocol(years):
    names = "ORDER SEASON LEVEL SHIFT HALF_LIFE WIDTH PSEUDO".split()
    here = Path(__file__).parent
    return dict(
        versions=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__),
        code_sha256={
            f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(here.glob("history_*.py"))
        },
        years_of_history=list(LENGTHS),
        fixed_split_years=years[0] - 2000,
        scored_years=[years[0], years[-1]],
        least_resolved_days_in_previous_year=LEAST,
        methods=list(METHODS),
        constants={n.lower(): getattr(history_methods, n) for n in names}
        | dict(ridge=history_methods.RIDGE.tolist()),
        contrasts={k: list(v) for k, v in CONTRASTS.items()},
        ladder=list(LADDER),
        bootstrap=dict(draws=DRAWS, seeds=list(SEEDS), unit="stream within stratum x calendar month"),
        low_risk_edges=LOW.tolist(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=("public", "simulation"))
    parser.add_argument("--sites", type=Path, help="selection report of history_sites.py")
    parser.add_argument("--weather", type=Path)
    parser.add_argument("--rivers", type=Path)
    parser.add_argument("--offsets", type=int, nargs="+", default=list(OFFSETS))
    parser.add_argument("--streams", type=int, default=STREAMS)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    years = range(2020, 2026)
    with ProcessPoolExecutor(args.workers) as pool:
        if args.part == "simulation":
            seeds = dict(seeds=SCENARIOS, offsets=args.offsets, streams=args.streams, block=BLOCK)
            body = report_simulation(pool, args.offsets, args.streams, years)
            write(args.out / "simulation.json", dict(protocol=protocol(years) | seeds, **body))
            return
        sites = json.loads(args.sites.read_text(encoding="utf-8"))
        plan = {"weather": {}, "rivers": {"united_states": {}}}
        for g, part in sites["weather"].items():
            plan["weather"][g] = {s: ("weather", s, args.weather, None) for s in part["chosen"]}
        for r, part in sites["rivers"].items():
            pair = part["chosen"]["confirmation"]["pair"]
            plan["rivers"]["united_states"][r] = ("river", r, args.rivers, pair)
        study(plan, pool, years, args.out)


def study(plan, pool, years, out):
    tables = {}
    for kind, groups in plan.items():
        flat = [(*job, years[0]) for g in groups.values() for job in g.values()]
        done = dict(zip([j[1] for j in flat], pool.map(prepare, flat)))
        data = {g: {n: done[n][0] for n in members} for g, members in groups.items()}
        files = {n: meta for n, (_, meta) in done.items()}
        tables[kind], counts = tabulate(data, pool, years)
        body = report_public(tables[kind], counts, files, list(groups), years)
        write(out / f"{kind}.json", dict(protocol=protocol(years), **body))
        print(kind, "rows", body["rows"], "events", body["positive"])
    write(out / "selection.json", choose(tables))


if __name__ == "__main__":
    main()
