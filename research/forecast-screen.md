# Testing repeat forecasts with stronger evidence from peers

## Development design

The [prior cross-domain test](short-history.md) failed. It changed only
23 cold weather predictions and all six affected stations worsened.
This new experiment treats **all three** prior panels as development
data. Its question is whether stronger evidence that peers share a
persistent process can prevent needless overrides. Labels and site
type are unavailable to the method at forecast time.

Use the full factorial of six eligibility rules and five estimators.
Each combination is one competing hypothesis about the appropriate
evidence and amount of sharing. Compare on the same supported cold
months as before, using 2020–25 rolling years. All require a confirmed
joint event yesterday and at least 14 usable days in the matching
month of the preceding year. Use the annual repeat counts n, k at a site
and N, K from all other sites as defined previously. Require two contributing
peers, N at least 20, smoothed rate r = (K + 0.5)/(N + 1) at least one
third, and joint incidence across all training targets at most 5%.

| Rule | Additional evidence required |
|---|---|
| G1 | None beyond the shared rules |
| G2 | Wilson lower endpoint for K/N at z=1.96 exceeds one third |
| G3 | Median peer repeat rate with half-count smoothing exceeds one third |
| G4 | After excluding the busiest peer, at least 20 trials and r above one third |
| G5 | At least five peers with three trials and at least 40% observed repeats each |
| G6 | At least 50 peer trials with at least half repeated |

| Estimate | How a repeat probability is obtained |
|---|---|
| E1 | Peer rate r |
| E2 | Add eight prior observations at rate r to local counts |
| E3 | Combine E2 and direct log odds with weights 3/4 and 1/4 |
| E4 | Cap each peer at ten trials before computing the prior mean for E2 |
| E5 | Choose prior strength from the variance of smoothed peer rates, clipped to 2–32 |

Select among rules that leave all three development weather panels
unchanged and reduce cold river log loss and Brier separately in each
panel. Rank by smallest worst ratio of candidate to direct river log loss,
then average ratio, then identifier. Development scores are descriptive.
Do not test individual variants for significance or claim 30 independent
discoveries. If none qualify retain the baseline.

## Independent confirmation

Use a fourth selection from the same catalogs, all previous sites
excluded, salt `coactivity-river-replication-1`, up to eight stations per
stratum and two pairs per region, no replacements after scoring. Use
the same 2,000 paired site and month draws, years, groups, outcomes,
cutoffs and support rules. Freeze the selected method before scoring.
Apply the [agreed decision](validation-07.md) once. No parameter or
method changes on the final data. Simulations with nine generators,
original seeds plus 90000, six groups each, test behavior including
high incidence and missing observations. They do not affect selection.

## Frozen choice for confirmation

[Development results](repeat-results/development.json) retained 15 of 30
rules. G4E5 had the smallest worst ratio, 0.85081437. Use it unchanged.
Exclude the peer with most opportunities only for the additional evidence
check, breaking ties by sorted place name. Retain all eligible peers for
estimation. Write v for the unweighted population variance of the smoothed
site rates (k + 0.5)/(n + 1) among contributing peers. The prior strength
is r(1 − r)/max(v, 10⁻¹²) − 1, clipped to [2, 32]. With strength s the
estimate is (k + sr)/(n + s). This is a heuristic shrinkage rule.
The dispersion includes sampling noise and differences between processes.
The two sensitivity runs use fixed strengths 4 and 16.
