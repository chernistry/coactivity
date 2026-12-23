"""The six forecasts compared in research/fresh-rivers.md, on any daily calendar.

direct  : channels all_signals fit on the previous calendar year
g4e5    : forecast_continuation, rule "peers" (the rule of 0.7.0)
mixture : online_predictions(...)["mixture"] on the 64 earlier joint labels
hybrid  : direct, mixture only on cold rows that g4e5 changes
simple  : forecast_continuation, rule "simple"
spell   : candidate. Chance that the current joint spell lasts one more day,
          given its length (beta-geometric), fit per group on the training
          year; one gate, no peers
"""

from calendar import monthrange
from datetime import date, datetime, timedelta, timezone

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import beta

from coactivity import channels, continuation
from coactivity.online import online_predictions

MIN_TRAIN_DAYS = 180     # usable days of a pair in the training year
EPOCH = date(2000, 1, 1)
DAY_IN_YEARS = timedelta(days=1) / channels._YEAR
HIGH = 0.975
COLS = "place day year month y cold changed eligible lag direct g4e5 mixture hybrid simple spell spell_changed run".split()
SPELL = dict(wide=2.0, s0=5.0, tight=0.35, place=0.5)  # priors
SPELL_GATE = 0.25  # the group's training repeat rate must exceed this at its lower 10% bound


def index(first, day):
    return (day - first).days


def binary_high(level, first, decade):
    """Daily values -> 0/1/NaN against the series' own 97.5% level of the decade."""
    a, b = index(first, date(decade[0], 1, 1)), index(first, date(decade[1] + 1, 1, 1))
    early = level[a:b]
    cut = np.quantile(early[np.isfinite(early)], HIGH, method="higher")
    return np.where(np.isnan(level), np.nan, (level >= cut).astype(float))


def runs(window):
    """Length of the joint spell that ends on the last day of each row (capped at the window)."""
    back = (window == 1)[:, ::-1]
    return np.where(back.all(1), window.shape[1], np.argmin(back, 1))


def spell_objective(t, run, y, place, h=SPELL):
    """Penalised negative log likelihood of the spell model and its gradient."""
    s0 = np.log(h["s0"])
    q, s = expit(t[0]), np.exp(t[1])
    m = q * s + run - 1
    f = np.log(m) - np.log1p(-q) - t[1] + t[2:][place]
    e = expit(f) - y
    value = (np.logaddexp(0, f) - y * f).sum() + t[0] ** 2 / (2 * h["wide"] ** 2)
    value += (t[1] - s0) ** 2 / (2 * h["tight"] ** 2) + (t[2:] ** 2).sum() / (2 * h["place"] ** 2)
    d0 = q * (1 - q) * s / m + q
    d1 = q * s / m - 1
    grad = np.concatenate([
        [(e * d0).sum() + t[0] / h["wide"] ** 2, (e * d1).sum() + (t[1] - s0) / h["tight"] ** 2],
        np.bincount(place, weights=e, minlength=len(t) - 2) + t[2:] / h["place"] ** 2,
    ])
    return value, grad


def fit_spell(run, y, place, n_places, h=SPELL):
    """MAP of a beta-geometric spell model.

    P(one more day | spell of r days) has log odds
    log(q s + r - 1) - log((1 - q) s) + u_place, where q is the chance after
    one day and s sets how fast it rises with r.
    Priors: logit q ~ N(0, wide^2), log s ~ N(log s0, tight^2), u ~ N(0, place^2).
    """
    start = np.concatenate([[0.0, np.log(h["s0"])], np.zeros(n_places)])
    bounds = [(-8, 8), (-3, 8)] + [(-8, 8)] * n_places
    return minimize(spell_objective, start, args=(run, y, place, h), jac=True, method="L-BFGS-B", bounds=bounds,
                    options=dict(maxiter=500, ftol=1e-13, gtol=1e-8)).x


def predict_spell(t, run, place):
    q, s = expit(t[0]), np.exp(t[1])
    return expit(np.log(q * s + run - 1) - np.log1p(-q) - t[1] + t[2:][place])


def spell_gate(y):
    """One rule: lower 10% Jeffreys bound of the group's training repeat rate."""
    return bool(beta.ppf(0.1, y.sum() + 0.5, len(y) - y.sum() + 0.5) > SPELL_GATE)


def gate_open(counts, site):
    """Peer rules of G4E5 from training counts only (independent of any forecast)."""
    peers = [c for j, c in enumerate(counts) if j != site and c.opportunities]
    if len(peers) < 2 or 20 * sum(sum(c.hits) for c in counts) > sum(sum(c.days) for c in counts):
        return False
    total = sum(c.opportunities for c in peers)
    events = sum(c.repeats for c in peers)
    peers.sort(key=lambda c: c.name)
    busiest = max(peers, key=lambda c: c.opportunities)
    rest = total - busiest.opportunities
    return not (
        rest < 20
        or (events + 0.5) / (total + 1) < 1 / 3
        or (events - busiest.repeats + 0.5) / (rest + 1) <= 1 / 3
    )


def score_group(data, first, years):
    """data: name -> (a, b) daily 0/1/NaN arrays starting at `first`.

    Returns (table with columns COLS, names, gate records per place-year).
    """
    names = sorted(data)
    series = {}
    for n in names:
        a, b = data[n]
        y = channels._joint(a, b)
        usable = channels._supported(channels._contexts(y)) & np.isfinite(y)
        series[n] = dict(a=a, b=b, y=y, usable=usable, x=channels._contexts(y))
    size = len(series[names[0]]["y"])
    months = np.array([(first + timedelta(days=k)).month for k in range(size)])
    rows, gates = [], []
    for year in years:
        cut_time = datetime(year, 1, 1, tzinfo=timezone.utc)
        lo = index(first, date(year - 1, 1, 1))
        cut = index(first, date(year, 1, 1))
        end = min(index(first, date(year + 1, 1, 1)), size)
        if lo < 64 or cut >= size:
            continue
        length = sum(monthrange(year - 1, m)[1] for m in range(1, 13))
        start = cut_time - timedelta(days=length + 64)
        train = {
            n: dict(start=start, a=s["a"][lo - 64 : cut], b=s["b"][lo - 64 : cut])
            for n, s in series.items()
            if s["usable"][lo:cut].sum() >= MIN_TRAIN_DAYS
            and all(np.isfinite(s[k][lo:cut][s["usable"][lo:cut]]).any() for k in ("a", "b"))
        }
        if not train:
            continue
        model = continuation.fit_continuation(train, as_of=cut_time)
        after_y, after_place, after_run = [], [], []
        for i, c in enumerate(model.counts):
            s = series[c.name]
            r = np.flatnonzero(s["usable"][lo:cut]) + lo
            r = r[s["y"][r - 1] == 1]
            after_y.append(s["y"][r])
            after_place.append(np.full(len(r), i))
            after_run.append(runs(s["x"][r]))
        simple_rate = continuation._simple_rates(model.counts)
        repeats, where = np.concatenate(after_y), np.concatenate(after_place).astype(int)
        spell_open = spell_gate(repeats)
        spell_fit, slope = None, 0.0
        if spell_open:
            lengths = np.concatenate(after_run)
            spell_fit = fit_spell(lengths, repeats, where, len(model.counts))
            slope = float(np.abs(spell_objective(spell_fit, lengths, repeats, where)[1]).max())
        for i, place in enumerate(model.base.places):
            s = series[place.name]
            row = model.counts[i]
            gates.append(dict(place=place.name, year=year, open=gate_open(model.counts, i), spell_open=spell_open, spell_gradient=slope))
            r = np.flatnonzero(s["usable"][cut:end]) + cut
            if not len(r):
                continue
            u = channels._inputs(
                *(channels._contexts(s[k][cut - 64 : end])[r - cut + 64] for k in ("a", "b"))
            )
            times = (index(EPOCH, first) + r) * DAY_IN_YEARS
            direct = channels._probability(place, times, u)
            month, lag = months[r], s["y"][r - 1]
            g4e5 = continuation._adjust(model.counts, i, month, lag, direct)
            days, hits = np.asarray(row.days)[month - 1], np.asarray(row.hits)[month - 1]
            cold = hits == 0
            eligible = cold & (days >= 14) & (lag == 1)
            changed = cold & (direct != g4e5)
            mixture = online_predictions(s["x"][r])["mixture"]
            hybrid = np.where(changed, mixture, direct)
            simple = continuation._replace(row, month, lag, simple_rate[place.name], direct)
            run = np.where(lag == 1, runs(s["x"][r]), 0)
            spell = direct.copy()
            if spell_open and eligible.any():
                spell[eligible] = predict_spell(spell_fit, run[eligible], np.full(int(eligible.sum()), i))
            spell_changed = eligible & (spell != direct)
            cols = [
                np.full(len(r), names.index(place.name)), r, np.full(len(r), year), month,
                s["y"][r], cold, changed, eligible, lag, direct, g4e5, mixture, hybrid, simple,
                spell, spell_changed, run,
            ]
            rows.append(np.column_stack(cols))
    table = np.concatenate(rows) if rows else np.empty((0, len(COLS)))
    return table, names, gates


def columns(table):
    return {c: table[:, i] for i, c in enumerate(COLS)}


def losses(y, p):
    q = np.clip(p, 1e-12, 1 - 1e-12)
    return -(y * np.log(q) + (1 - y) * np.log1p(-q)), (p - y) ** 2
