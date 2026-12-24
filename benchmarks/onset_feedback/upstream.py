"""The upstream forecaster whose probabilities every method receives. It is not part of the package.

For each calendar year, a local estimator of starts and repeats is fitted on the year before and blended
with the release 0.7.0 continuation forecast. Two ridge logistic models, fitted once on 1952-1978, then
combine the two forecasts with recent station history.
"""

from calendar import isleap, monthrange
from datetime import datetime, timedelta, timezone

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

from coactivity import channels, continuation
from coactivity.forecast import LENGTH

from onset_data import FIRST_TRAIN, LAST_TRAIN, year_data

DAY = timedelta(days=1)
# Fixed regularisation constants of the local estimator.
SEASON_MASS = 12.0
ONSET_SEASON_STRENGTH = 120.0
REPEAT_SEASON_STRENGTH = 24.0
SINGLE_PEER_LIMIT = 16.0
BASELINE_MASS = 16.0
BASELINE_BLEND_LIMIT = 0.90
DURATION_MASS = 8.0
# Feature count and ridge penalty of the two logistic models.
WIDTH, PENALTY = 34, 120.0


def _months(year):
    return np.repeat(np.arange(12), [monthrange(year, m)[1] for m in range(1, 13)])


def _states(joint, start, stop):
    """State known before each day: -1 unknown, 0 start possible, 1 or 2 days in an episode, 3 unknown length."""
    previous = joint[:, start - 1:stop - 1]
    penultimate = joint[:, start - 2:stop - 2]
    return np.where(previous == 0, 0, np.where(previous == 1,
        np.where(penultimate == 0, 1, np.where(penultimate == 1, 2, 3)), -1)).astype(np.int8)


def _monthly(mask, month):
    """Station by month count of a daily indicator."""
    return np.column_stack([mask[:, month == m].sum(axis=1) for m in range(12)]).astype(float)


def _neighborhood(counts):
    """A month with half of each calendar neighbour."""
    return counts + 0.5 * (np.roll(counts, 1, axis=1) + np.roll(counts, -1, axis=1))


def _without_self(values):
    return values.sum(axis=0, keepdims=True) - values


def _peer_rate(n, k, effective, prior, mass):
    """Pooled rate of the other stations, weighted as one observation per calendar day."""
    rate = np.divide(k, n, out=np.zeros_like(k), where=n > 0)
    return (effective * rate + mass * prior) / (effective + mass)


def _peer_strength(n, k, effective, mean):
    """Prior concentration from the spread of rates between the other stations (method of moments)."""
    n_peers = _without_self(n)
    k_peers = _without_self(k)
    groups = _without_self((n > 0).astype(float))
    raw = np.divide(k_peers, n_peers, out=np.zeros_like(k_peers), where=n_peers > 0)
    second = np.divide(k * k, n, out=np.zeros_like(k), where=n > 0)
    spread = _without_self(second) - n_peers * raw**2
    noise = np.maximum(groups - 1, 0) * raw * (1 - raw)
    excess = np.divide(np.maximum(spread - noise, 0), n_peers,
                       out=np.zeros_like(spread), where=n_peers > 0)
    concentration = np.maximum(1.0, mean * (1 - mean) / np.maximum(excess, 1e-12) - 1)
    cap = np.where(groups < 2, np.minimum(effective, SINGLE_PEER_LIMIT), effective)
    return np.minimum(concentration, cap)


def _estimate(opportunity, hit, month, cap):
    """Monthly posterior mean and the evidence behind it, for one kind of day.

    The other stations give the seasonal shape. The station's days outside the season set its level,
    which is moved to the season on the odds scale and updated with the station's days in the season.
    """
    n = _monthly(opportunity, month)
    k = _monthly(opportunity & hit, month)
    n_year, k_year = n.sum(axis=1, keepdims=True), k.sum(axis=1, keepdims=True)
    n_season, k_season = _neighborhood(n), _neighborhood(k)
    n_other, k_other = n_year - n_season, k_year - k_season

    peer_days = (opportunity.sum(axis=0, keepdims=True) - opportunity) > 0
    effective = _monthly(peer_days, month)
    eff_year = effective.sum(axis=1, keepdims=True)
    eff_season = _neighborhood(effective)
    eff_other = eff_year - eff_season
    peer_annual = _peer_rate(_without_self(n_year), _without_self(k_year), eff_year, 0.5, 1.0)
    peer_season = _peer_rate(_without_self(n_season), _without_self(k_season),
                             eff_season, peer_annual, SEASON_MASS)
    peer_other = _peer_rate(_without_self(n_other), _without_self(k_other),
                            eff_other, peer_annual, SEASON_MASS)
    strength = _peer_strength(n_year, k_year, eff_year, peer_annual)

    outside = (k_other + strength * peer_other + 0.5) / (n_other + strength + 1)
    seasonal_prior = expit(logit(outside) + logit(peer_season) - logit(peer_other))
    prior_weight = np.minimum(cap, n_other + strength + 1)
    posterior = (k_season + prior_weight * seasonal_prior) / (n_season + prior_weight)
    information = n_season + prior_weight - 1
    return posterior, information


def _transition_rates(joint, support, state, month):
    """Rates and blend weights for starts, one and two days of an episode, and any repeat."""
    resolved = support & np.isfinite(joint)
    hit = joint == 1
    onset, onset_information = _estimate(resolved & (state == 0), hit, month, ONSET_SEASON_STRENGTH)
    repeat, repeat_information = _estimate(resolved & (state > 0), hit, month, REPEAT_SEASON_STRENGTH)
    duration = []
    for length in (1, 2):
        rate, evidence = _estimate(resolved & (state == length), hit, month, REPEAT_SEASON_STRENGTH)
        weight = evidence / (evidence + DURATION_MASS)
        duration.append(weight * rate + (1 - weight) * repeat)
    information = np.stack([onset_information, *[repeat_information] * 3], axis=1)
    return (
        np.stack([onset, *duration, repeat], axis=1),
        np.minimum(BASELINE_BLEND_LIMIT, information / (information + BASELINE_MASS)),
    )


def predict(a, b, year):
    """Forecast each day of ``year`` from the year before it.

    ``a`` and ``b`` are station by day indicators (0, 1 or NaN) from 64 days before January 1 of the
    prior year through December 31 of ``year``. A forecast uses data through the previous day only.
    ``baseline`` is the release 0.7.0 forecast and ``candidate`` the blend with the local rates.
    Both are NaN where the release does not support a forecast.
    """
    cut = LENGTH + 365 + isleap(year - 1)
    train_month, test_month = _months(year - 1), _months(year)
    joint = channels._joint(a, b)
    if len(a):
        support = np.stack([channels._supported(channels._contexts(y)) for y in joint])
    else:
        support = np.empty(a.shape, dtype=bool)
    train_joint = joint[:, LENGTH:cut]
    train_support = support[:, LENGTH:cut]
    train_state = _states(joint, LENGTH, cut)
    resolved = train_support & np.isfinite(train_joint)
    days = _monthly(resolved, train_month)
    hits = _monthly(resolved & (train_joint == 1), train_month)
    eligible = ((days.sum(axis=1) >= channels._LEAST)
                & (resolved & np.isfinite(a[:, LENGTH:cut])).any(axis=1)
                & (resolved & np.isfinite(b[:, LENGTH:cut])).any(axis=1))
    state = _states(joint, cut, joint.shape[1])
    target = joint[:, cut:].copy()
    baseline = np.full(target.shape, np.nan)
    candidate = baseline.copy()
    cold = (days[:, test_month] >= 14) & (hits[:, test_month] == 0)
    zero_year = np.broadcast_to(hits.sum(axis=1, keepdims=True) == 0, target.shape).copy()
    result = dict(baseline=baseline, candidate=candidate, state=state,
                  cold=cold, zero_year=zero_year, target=target)
    sites = np.flatnonzero(eligible)
    if not len(sites):
        return result

    cutoff = datetime(year, 1, 1, tzinfo=timezone.utc)
    start = cutoff - cut * DAY
    histories = {f"site-{i:08d}": dict(start=start, a=a[i, :cut], b=b[i, :cut]) for i in sites}
    fit_ = continuation.fit_continuation(histories, as_of=cutoff)
    rates, weight = _transition_rates(train_joint[sites], train_support[sites], train_state[sites], train_month)
    times = np.array([(cutoff + int(day) * DAY - channels._EPOCH) / channels._YEAR
                      for day in range(len(test_month))])
    for position, site in enumerate(sites):
        observed = np.flatnonzero(support[site, cut:])
        rows = cut + observed
        month = test_month[observed]
        inputs = channels._inputs(channels._contexts(a[site])[rows], channels._contexts(b[site])[rows])
        direct = channels._probability(fit_.base.places[position], times[observed], inputs)
        release = continuation._adjust(fit_.counts, position, month + 1, joint[site, rows - 1], direct)
        baseline[site, observed] = release
        candidate[site, observed] = release
        known = state[site, observed] >= 0
        dest, category, season = observed[known], state[site, observed[known]], month[known]
        blend = weight[position, category, season]
        candidate[site, dest] = (1 - blend) * release[known] + blend * rates[position, category, season]
    return result


def fold(panel, year):
    """Stations of one year and their forecasts, inputs and complete-pair mask."""
    use, (a, b) = year_data(panel, year)
    r = predict(a, b, year)
    width = r["target"].shape[1]
    paired = np.isfinite(a[:, -width:]) & np.isfinite(b[:, -width:])
    return use, dict(r, a=a, b=b, paired=paired)


def _odds(p):
    return logit(np.clip(p, 1.e-7, 1. - 1.e-7))


def _rate(arr, start, end):
    """Log odds of the smoothed rate over [start, end)."""
    def counts(x):
        cum = np.pad(np.cumsum(x, axis=1, dtype=float), ((0, 0), (1, 0)))
        return cum[:, end] - cum[:, start]
    return _odds((counts(arr == 1) + .5) / (counts(np.isfinite(arr)) + 1.))


def basis(r):
    """The 34 features of every station and day. The first is the release forecast's log odds."""
    p, q, state = r["baseline"], r["candidate"], r["state"]
    n, d = p.shape
    a, b = r["a"], r["b"]
    cut = a.shape[1] - d
    joint = np.where((a == 0) | (b == 0), 0., np.where((a == 1) & (b == 1), 1., np.nan))
    t = np.arange(d)
    current = t + cut
    angle = np.broadcast_to(2 * np.pi * (t + .5) / d, (n, d))
    fields = [_odds(p), _odds(q) - _odds(p), r["cold"], r["zero_year"], state == 2, state == 3,
              np.cos(angle), np.sin(angle), np.cos(2 * angle), np.sin(2 * angle)]
    reference = t * (cut - 64) // d
    for x in (a, b, joint):
        prior = x[:, 64:cut]
        local = np.tile(prior, (1, 3))
        at = reference + prior.shape[1]
        year_rate = _rate(prior, 0, prior.shape[1])
        near = _rate(local, at - 45, at + 46)
        fields.extend([x[:, current - 1] == 1, ~np.isfinite(x[:, current - 1]),
                       x[:, current - 2] == 1, _rate(x, current - 7, current),
                       _rate(x, current - 45, current), year_rate[:, None] + np.zeros_like(angle),
                       near, near - year_rate[:, None]])
    return np.stack(fields, axis=-1).astype(float)


def _days_of(state, kind):
    return state == 0 if kind == "onset" else state >= 1


def fit(features, state, outcome):
    """One ridge logistic model for starts and one for repeats, on top of the release log odds."""
    model = {}
    for kind in ("onset", "continuation"):
        selected = _days_of(state, kind)
        x = features[selected]
        y = outcome[selected]
        if min(y.sum(), len(y) - y.sum()) < 20:
            model[kind] = None
            continue
        offset = x[:, 0].copy()
        center = x.mean(0)
        scale = np.maximum(x.std(0), .15)
        z = np.column_stack([np.ones(len(y)), np.clip((x - center) / scale, -5, 5)])
        ridge = np.r_[2., np.full(WIDTH, PENALTY)]

        def objective(w):
            u = offset + z @ w
            loss = np.sum(np.logaddexp(0, u) - y * u) + .5 * (w * ridge) @ w
            return loss, z.T @ (expit(u) - y) + ridge * w

        best = minimize(objective, np.zeros(WIDTH + 1), method="L-BFGS-B", jac=True,
                        options={"maxiter": 250, "ftol": 1.e-12, "gtol": 1.e-7})
        if not best.success:
            raise ArithmeticError("the logistic model did not converge")
        model[kind] = (best.x, center, scale)
    return model


def train(panel):
    pieces = []
    for year in range(FIRST_TRAIN, LAST_TRAIN + 1):
        use, r = fold(panel, year)
        if len(use):
            keep = np.isfinite(r["baseline"]) & r["paired"] & (r["state"] != -1)
            pieces.append((basis(r)[keep], r["state"][keep], r["target"][keep]))
    return fit(*(np.concatenate(v) for v in zip(*pieces)))


def apply(r, model):
    features = basis(r)
    p = r["baseline"].copy()
    for kind, fitted in model.items():
        if fitted is None:
            continue
        weights, center, scale = fitted
        selected = _days_of(r["state"], kind) & np.isfinite(p)
        x = features[selected]
        z = np.clip((x - center) / scale, -5, 5)
        p[selected] = expit(x[:, 0] + weights[0] + z @ weights[1:])
    return p


def forecast(panel, year, model):
    """One scored year on the full station list; stations that do not take part are NaN."""
    use, r = fold(panel, year)
    values = dict(
        baseline=r["baseline"], upstream=apply(r, model),
        target=r["target"], paired=r["paired"], state=r["state"],
    )
    fill = dict(baseline=np.nan, upstream=np.nan, target=np.nan, paired=False, state=-1)
    full = {}
    for name, x in values.items():
        full[name] = np.full((panel[0].shape[1], x.shape[1]), fill[name], dtype=x.dtype)
        full[name][use] = x
    return len(use), full
