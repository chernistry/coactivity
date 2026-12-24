"""Whole-history array forms of the feedback stages.

All arrays are station by calendar day. ``y`` is 0, 1 or NaN, ``observed`` marks complete pairs and
``state`` is the state before the day (-1 unknown, 0 start possible, positive inside an episode).
Each stage issues the whole day before it reads that day's outcomes.
"""

import math

import numpy as np

LOW = np.nextafter(0.0, 1.0)
HIGH = np.nextafter(1.0, 0.0)


def _bound(value, limit):
    return max(-limit, min(value, limit))


def pooled(p, y, observed):
    """One bounded odds multiplier for the whole panel, with a 180-day response."""
    out = np.empty_like(p)
    retain = math.exp(-1.0 / 180.0)
    bound = math.log(1.5)
    offset = daily_information = 0.0
    for day in range(p.shape[1]):
        base = p[:, day]
        adjustable = (base > 0) & (base < 1)
        out[:, day] = base
        if offset != 0.0:
            raw = base[adjustable]
            scaled = math.exp(offset) * raw
            out[adjustable, day] = np.clip(scaled / (1.0 - raw + scaled), LOW, HIGH)
        supported = adjustable & observed[:, day]
        known = base[supported]
        information = np.sum(known * (1.0 - known))
        error = np.sum(y[supported, day] - out[supported, day])
        daily_information = retain * daily_information + (1.0 - retain) * information
        penalty = (100.0 / 180.0) * offset
        denominator = 180.0 * daily_information + 100.0
        offset = float(np.clip(offset + (error - penalty) / denominator, -bound, bound))
    return out


def conserved(base, y, observed, state):
    """Move probability between starts and repeats of the pooled forecast, keeping each day's sum."""
    out = base.copy()
    variance = base * (1.0 - base)
    interior = (base > 0) & (base < 1)
    onsets = interior & (state == 0)
    repeats = interior & (state >= 1)
    retain = math.exp(-1.0 / 365.0)
    contrast = daily_information = 0.0
    for day in range(base.shape[1]):
        onset, repeat = onsets[:, day], repeats[:, day]
        previous = base[:, day]
        v = variance[:, day]
        vo = float(v[onset].sum())
        vr = float(v[repeat].sum())
        score = information = 0.0
        if vo > 0.0 and vr > 0.0:
            repeat_weight = vo / (vo + vr)
            onset_weight = vr / (vo + vr)
            if contrast != 0.0:
                out[repeat, day] = np.clip(previous[repeat] + contrast * repeat_weight * v[repeat], LOW, HIGH)
                out[onset, day] = np.clip(previous[onset] - contrast * onset_weight * v[onset], LOW, HIGH)
            seen = repeat & observed[:, day]
            information = repeat_weight * float(v[seen].sum())
            score = float((y[seen, day] - out[seen, day]).sum())
        daily_information = retain * daily_information + (1.0 - retain) * information
        penalty = (100.0 / 365.0) * contrast
        denominator = 365.0 * daily_information + 100.0
        contrast = _bound(contrast + (score - penalty) / denominator, 1.0 / 3.0)
    return out


def onset(base, y, observed, state, persistent, recent_scale, memory_days):
    """Shift the start probabilities of the conserved forecast by a persistent and a decaying memory."""
    out = base.copy()
    eligible = (base > 0.0) & (base < 1.0)
    starts = eligible & (state == 0)
    variance = base * (1.0 - base)
    decay = math.exp(-1.0 / memory_days)
    gain = 1.0 / persistent + 1.0 / recent_scale
    integral = recent = 0.0
    for day in range(base.shape[1]):
        shift = _bound(integral + recent, 1.0 / 3.0)
        active = starts[:, day]
        if shift:
            out[active, day] = np.clip(base[active, day] + shift * variance[active, day], LOW, HIGH)
        paired = eligible[:, day] & observed[:, day]
        first = active & paired
        total_error = float((y[paired, day] - out[paired, day]).sum())
        first_error = float((y[first, day] - out[first, day]).sum())
        error = 0.625 * total_error + 0.375 * first_error
        # The divisor limits the step on days with many stations.
        step = error / max(1.0, gain * float(variance[first, day].sum()))
        integral = _bound(integral + step / persistent, 2.0)
        recent = _bound(decay * recent + step / recent_scale, 2.0)
    return out
