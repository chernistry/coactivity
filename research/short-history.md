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
