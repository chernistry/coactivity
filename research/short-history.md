# Continuing a rare event after a quiet month

## Decision recorded before scoring

In the earlier [two-signal study](two-signals.md), 518 of 774 river
events in months with zero joint hits in the previous year followed a
joint event the day before. The direct fit expected 251.11 repeats.
On the other days it expected 252.64 events and observed 256. Development
used the two old panels, including 2011–19 and previously reported 2020–25
results, to explore blending and peer thresholds.

Use the same archive screens, targets, thresholds and groupings, salt
`coactivity-short-history-1`, excluding the prior weather list, both panels
and development gauges. Keep up to 12 stations per stratum and two pairs per
region. No outcome-based replacement. Archive completeness into the test
period is a retrospective selection criterion. Test years overlap.

Each January 1 in 2020–25 refit daily UTC `all_signals` on the preceding
calendar year plus 64 context days. Include places on past support alone
(180 usable training targets). Update the past 64 days chronologically.
Freeze annual coefficients and historical flags. Score identical supported,
resolved days. Weather strata are separate groups, rivers one group.

A cold month has no joint events among supported, resolved training targets
in the corresponding month. Change only if there were at least 14 such
targets and yesterday was a confirmed joint event. Count n usable training
targets following confirmed joint events and k joint events on those
targets. The first target may use the last context day. Sum N, K over
**other** places. With at least two contributing peers, N at least 20 and
r = (K + 0.5)/(N + 1) at least one third, use (k + 8r)/(n + 8). Otherwise
retain the direct fit. The same rule covers a fully eventless year.
Unknown observations never imply absence.

### Acceptance and checks

The primary population is all cold river days, even those with no change
or no training exposure. Require lower average log loss (upper paired
99% bound below zero), lower Brier score (upper 95% bound below zero)
and a smaller absolute observed minus expected total. Do not enable
by default. A detectable log-loss or Brier increase on cold weather
days (lower 95% bound above zero) also blocks promotion. No tuning,
substitution or alternative if the check fails. Keep negative findings.

Use the earlier 2,000 paired series-within-stratum and calendar-month
bootstrap draws, seed 3201. Report mean differences, count calibration,
ECE with the earlier bins, all days, whole-year zero, warm months,
places with no monthly exposure, worst series, river region resampling
and prior weights 4 and 16 as diagnostics. Intervals are pointwise.
Repeat the nine two-signal generators with new seeds (original + 70000),
six groups of ten per scenario, same years, scoring against known
conditional probabilities on supported days. Simulations cannot select
the rule. A small number of groups limits precision. No inference about
causes, people or other domains follows.

## Held-out results

[Site manifest](short-sites.json) · [Paired scores](short-results/public.json)
· [Simulation](short-results/simulation.json) · [Replay](history-replay.md#reproduce-the-one-year-experiment)

**The general correction failed the weather safeguard.** The original
decision stands. Both proper scores improved for rivers and worsened
for weather. These data cannot justify applying the rule across domains.

There were 31 new river pairs and 48 new weather stations. Of the 67,952
river days, seven had unresolved outcomes. Of 105,216 weather days, 836
were unresolved and 69 lacked recent support. No additional days were
lost to the previous-year rule. All methods scored the same days.

### Months without events in the preceding year

| Domain | Days | Observed | Expected, direct → corrected | Log loss | Brier score | ECE |
|---|---:|---:|---:|---:|---:|---:|
| Rivers | 61,290 | 417 | 294.64 → 425.27 | .020691 → .017627 | .004996 → .003804 | .002731 → .000998 |
| Weather | 95,799 | 252 | 218.05 → 224.00 | .014507 → .014586 | .002575 → .002605 | .000585 → .000650 |

The paired river log-loss difference was −.003063 (99% interval
[−.009161, −.000163]). Brier changed by −.001193 (95% interval
[−.002797, −.000163]). Resampling hydrologic regions instead of
individual pairs retained the log-loss improvement at 99%.
Weather log loss increased by .000078 (95% interval [.000004, .000221])
and Brier by .000030 (95% interval [.000001, .000083]). The 99% weather
log-loss interval includes zero. The safety check used 95% as specified.

Only 415 river forecasts changed. They followed a confirmed event, with
275 actual repeats and expectations of 136.44 and 267.07. Of 23 changed
weather forecasts, the additional predicted mass increased error despite
a closer total count across all cold days. Neither method predicts an
onset better than the other by construction. No forecasts changed for
months with earlier events or the 89 weather days with no training
exposure. There were no such river days.

With no event in the **entire training year**, the 25,933 river days had
174 events, compared with expectations of 53.07 and 135.52. Weather had
44 events in 58,652 days against 33.87 and 35.65. Remaining shortfalls
and the variability of sparse counts limit interpretation.

Seven river pairs worsened, most for 01667500-01673800 (+.001768).
Six weather stations worsened, most for ASN00015666 (+.001550).
Prior weights 4 and 16 gave river differences of −.003100 and −.003011
and weather differences of +.000071 and +.000084. Neither diagnostic
changed the decision or the weight.

### Known probabilities

On the 540 simulated series, the cold-day mean excess log loss fell from
.005404 to .004748 for persistent events and from .022087 to .021611
with selective gaps. Large error remained with selective gaps. In the
frequent-event control it rose from .002834 to .008040. The other six
scenarios, including near-zero rates and unrelated groups, triggered no
changes. The correction relies on comparable, persistent processes and
can be harmful outside that setting.
