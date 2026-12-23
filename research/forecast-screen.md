# Testing repeat forecasts with stronger evidence from peers

This is the first test of the continuation forecast released in 0.7.0. A
[second test](fresh-rivers.md) used 396 river pairs in 20 other countries.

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

## Independent results

The [fourth selection](verify-sites.json) included 25 new river pairs
and 26 weather stations. Only two Canadian stations qualified. Earlier
sites were excluded. The years overlap and archive completeness is
retrospective. The test measures transfer to new sites in the same years.
A cold month has zero supported joint events in that calendar month of
the preceding year. Both methods use identical observation support.

| Cold days, 2020–25 | Days | Observed | Expected, direct → G4E5 | Log loss, direct → G4E5 |
|---|---:|---:|---:|---:|
| River pairs | 48,543 | 458 | 294.60 → 413.21 | 0.029107 → 0.025098 |
| Weather | 49,268 | 170 | 156.18 → 156.18 | 0.019391 → 0.019391 |

All four [prespecified checks](validation-07.md) passed as written. The log
loss check passed only marginally: the 99% upper bound is −0.000016, and with
69 of 200 other bootstrap seeds it is zero or above. The weather check passed
with no changed prediction, so it was not tested in substance. Against
`all_signals`, the only baseline compared, river log loss fell by 13.8%. The
years overlap development, and the 99% interval includes zero when river
regions are resampled. About 73% of the gain comes from 2023; without that
year it is about 5%, and the 95% interval includes zero. One pair
(11136800, 11140000) carries 47% of the gain and three pairs carry 82%.
Without the largest pair the gain is 8.4%, and the 99% interval includes
zero. These splits were computed after scoring
([script](../benchmarks/pair_forecast/gain_split.py), [values](gain-split.json)).
Brier score fell from 0.007009 to 0.005592. The paired
99% interval for the log loss change was [−0.014187, −0.000016] and
the 95% Brier interval was [−0.003987, −0.000105]. Binned calibration
error fell from 0.003848 to 0.002572. The correction changed 460 river
predictions and zero weather predictions. Neither benefit nor harm on
weather is tested where the rule would actually trigger. Later runs print
the weather safeguard as "not tested" in that case; the recorded report keeps
its boolean.

**Limits.** Cold log loss improved on 19 pairs, tied on one and worsened
on five, with a worst increase of 0.001547. For 20,819 days after a whole
training year with no joint events, expected counts rose from 44.77 to
126.04 against 184 observed. Underprediction remains substantial. Fixed
prior strengths 4 and 16 produced log losses of 0.025091 and 0.025251.
Resampling whole hydrologic regions instead of pairs widened the 99%
interval to [−0.013633, +0.000149]. The evidence is sensitive to geographic
dependence. Keep the correction optional.

**Not all pairs are on separate rivers.** The selection rule asked for
different HUC8 codes. USGS NLDI downstream navigation, checked after scoring,
shows one gauge downstream of the other in three of the 25 pairs
(09306200 → 09306290, 09485700 → 09486520, 14044000 → 14046000). They carry
23.6% of the gain. Without them cold log loss goes from 0.027567 to 0.024075
(−12.7%), with a paired 99% interval that includes zero. Without them and the
largest pair the gain is 5.8%, and the 99% interval includes zero again.
Shared confluences further downstream were not checked. Two other pairs are
also linked: gauge 01567000 of one lies downstream of gauge 01560000 of the
other. Earlier panels have nested pairs too: 10319900/10321000 in the first (development),
08382830/08384500 and 09413700/09408150 in the second, and
09426000/09424450 in the third, where gauge 10265150 is unknown to the service.
With `--skip-nested` the selection scripts for later panels exclude such
gauges, also against earlier panels. The committed selections were made
without it. `python benchmarks/pair_forecast/nested.py MANIFEST` reports them.

Across 540 synthetic streams, excess log loss against the known process
fell from 0.006110 to 0.005449 under persistence and from 0.019151 to
0.019039 with hidden gaps on cold days. The rule made no changes in the
other seven scenarios. These results do not validate extrapolation to
other processes or prove a cause.

[Per-site scores and intervals](repeat-results/public.json) ·
[Simulation groups](repeat-results/simulation.json) ·
[Usage and model format](../docs/pair-forecast.md)

## Replay

From the checkout root, set DATA to an archive directory and OUT to
a new results folder. Keep the original catalogs in catalogs/ghcn and
catalogs/usgs, first panel in history and rivers/confirmation, and each
later panel in weather and rivers under channels, short or fourth.
Use the [archive rules](history-length.md) and manifest file digests.
The selection tool can request missing public measurements. To replay
scores from existing files skip selection and use the committed manifest.
These commands need the package dependencies only, without the training
requirements.

```sh
export PYTHONPATH=.
mkdir -p "$OUT"
python benchmarks/pair_forecast/repeat_screen.py --archives "$DATA" --third "$DATA/short" --out "$OUT/development.json"
python benchmarks/pair_forecast/verify_sites.py --first research/history-sites.json --second research/channel-sites.json --third research/short-sites.json --catalogs "$DATA/catalogs" --weather "$DATA/fourth/weather" --rivers "$DATA/fourth/rivers" --out "$OUT/verify-sites.json"
cmp "$OUT/verify-sites.json" research/verify-sites.json
python benchmarks/pair_forecast/repeat_confirm.py public --data "$DATA/fourth" --out "$OUT"
python benchmarks/pair_forecast/repeat_confirm.py simulation --workers 4 --out "$OUT"
```

### Serialization check

A review of [the original receipts](https://github.com/chernistry/coactivity/tree/477a5effac27c629434f85933e99185f380708c8/research)
found that a manually reordered JSON file could change the tie-break.
The runtime now puts eligible peers in name order before breaking ties.
Fitted models already used this ordering. Replaying the earlier failed
study and the confirmation changed only the continuation source digest
in all four public and simulation reports. The selection and scores
are unchanged.
