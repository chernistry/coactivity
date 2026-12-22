# Rare joint events

A forecast of 11.57% for an event with a true probability of 0.64% exposed
a problem in the [earlier tree experiment](joint-outcomes.md). We trained a
small network specifically for low-incidence signals. In a new simulation
at the same rate it averaged **0.615%**. In the field, calibration on earlier
local outcomes helped. A simple seasonal rate was competitive with the network.

Use `coactivity forecast --method rare examples/rare.json` only when there
is independent reason to expect low incidence. On the 25% control the model
averaged **6.50%**. A quiet history alone cannot justify this choice.
The general CLI default remains the online mixture.

## Training and calibration

[Training code](../benchmarks/pair_forecast/fit_rare.py) · [Training record](rare-training.json)

Each stream contributes one forecast from 64 previous bins. We simulated
constant rates, periodic risk, persistent bursts and changes of level with
probabilities .45, .20, .20 and .15 respectively. The initial rate is
log-uniform from .0005 to .075. Simulated recording losses include random
dropout, selective loss of positives and contiguous gaps. Unknown outcomes
stay in their time slots. We require at least 32 resolved outcomes including
one in the last eight. Only eligible histories enter the scored samples.

| Split | Seed | Streams | Eligible | Positive outcomes |
|---|---:|---:|---:|---:|
| Training | 860601 | 131,072 | 126,823 | 1,898 |
| Checkpoint selection | 860602 | 32,768 | 31,715 | 472 |
| Logit calibration | 860603 | 131,072 | 126,858 | 968 |

The network has 33 history features, 20 tanh units and 701 parameters.
It receives counts, recent rates expressed through counts and support,
gaps, time since a hit and lag recurrence features. AdamW fits cross entropy
against the simulator's conditional probabilities. These soft labels use
information unavailable to the forecaster. Model inputs contain only observed
history. Selection minimized mean squared distance to the simulator
probability, choosing epoch 10 of 18.

The separate calibration population has a lower base-rate ceiling (.035).
We fit an intercept and nonnegative slope to **realized binary labels** using
a regularized logistic likelihood. The transformation of the original logit
is approximately −0.58636 + 0.96925 × logit. This adjustment assumes that
the calibration population is informative for the deployment population.
We test this assumption below. The packaged network includes this fixed
adjustment. No additional training library is required at inference.

## Independent synthetic controls

[Stress generator](../benchmarks/pair_forecast/rare_stress.py) · [Per-case metrics and intervals](rare-stress.json)

The earlier study informed the scenarios. New seeds 930101–930106 produced
4,096 independent streams per case. The main measure is expected excess Brier
loss, the average squared difference between a prediction and the simulator's
true conditional probability. A hidden rate or phase gives the oracle more
information than any history-only estimator. Smaller values are better.

| Case | Eligible | Positives | Smoothed history | Mixture | Previous trees | Raw network | Rare |
|---|---:|---:|---:|---:|---:|---:|---:|
| Constant .0064 | 4,096 | 32 | .000152 | .001811 | .013304 | .000123 | .000046 |
| Heterogeneous rates | 4,096 | 39 | .000174 | .001383 | .012185 | .000177 | .000105 |
| Seasonal | 4,096 | 33 | .000406 | .001450 | .012541 | .000352 | .000297 |
| Markov bursts | 4,096 | 19 | .002258 | .000769 | .011969 | .000410 | .000589 |
| Selective gaps | 2,734 | 37 | .000070 | .000875 | .021838 | .000044 | .000049 |
| **Mean, equal weight** | | | **.000612** | **.001258** | **.014368** | **.000221** | **.000217** |
| Common .25, excluded from mean | 4,096 | 1,040 | .002882 | .007895 | .016588 | .039127 | .042271 |

The difference from smoothed history was −.000395 with a paired 95% interval
[−.000509, −.000297]. The gain over the raw network was uncertain
[−.000030, +.000024]. Logit calibration hurt on bursts and selective gaps.
Average observed Brier across the five rare cases was .008336 for the
adjusted model and .008318 for the raw network. Do not attribute the gain
over the old trees solely to recalibration. We resampled streams within each
case for 2,000 draws, holding the scenario weights fixed.

## Transfer without local tuning

[First eight sites](rare-weather.json) · [Evaluation code](../benchmarks/pair_forecast/rare_weather.py)

The target is a reporting day with maximum temperature ≥25 °C **and**
precipitation ≥25 mm at a single site. Both thresholds differ from the
earlier six-site study. Measurements come from public
[NOAA NCEI GHCN-Daily archives](https://www.ncei.noaa.gov/pub/data/ghcn/daily/readme.txt).
A measured failure of either condition resolves the joint outcome to zero.
Otherwise a missing component leaves the target unresolved. We applied all
methods to identical eligible dates in 2020–2025. One unresolved day left
17,535 station days with 215 positives. No supported target was lost to
history abstention.

| Estimate | Mean probability | Brier | Log loss | ECE |
|---|---:|---:|---:|---:|
| Earlier trees | .116087 | .023878 | .147655 | .103826 |
| Mixture | .028771 | .013236 | .065765 | .016510 |
| Smoothed history | .019768 | .012021 | .060552 | .007507 |
| Raw network | .012192 | .012007 | .059204 | .004012 |
| Rare | .007784 | .011977 | .060342 | .005088 |
| Site and month | .011279 | .011663 | .052771 | .001713 |

The frozen rare model underestimated the observed .012261 rate. The synthetic
calibration worsened ECE and log loss relative to the raw network. The Brier
difference from smoothed history was uncertain. The seasonal reference,
using 2000–2019 at each site and calendar month, was better than the frozen
model on Brier at all eight sites. It has years of extra history.

## A separate test of local calibration

[Eight additional sites](rare-local.json) · [Local experiment](../benchmarks/pair_forecast/rare_local.py)

The first transfer result motivated this follow-up. We fixed the local
procedure before scoring a different set of sites. The neural parameters
remained frozen. No day from the first eight sites enters this second
comparison. The sites share calendar years and may share weather systems.

After a 64-day warm-up, 57,926 eligible days in 2000–2019 provided prior
forecasts and resolved labels. The target for each day was withheld from its
own features. Fit one logistic adjustment per site, then separately one per
site and calendar month. The latter uses 30 pseudo-days at the site's
Jeffreys-smoothed training frequency. A ridge penalty of 5 on the slope
shrinks estimates toward the intercept-only rate. We retained all 36 of
96 monthly training cells with zero positives. Each fit requires at least
32 resolved pairs. Local maps are frozen through 2020–2025.

The test had 17,535 resolved days and 243 positives. One target was unknown.
This is a different sample from the preceding table.

| Estimate | Brier | Log loss | ECE |
|---|---:|---:|---:|
| Smoothed history | .013625 | .068247 | .007478 |
| Frozen rare | .013591 | .069225 | .006137 |
| Site adjustment | .013451 | .065415 | .002043 |
| Site and month adjustment | .013328 | .060961 | .002379 |
| Site and month rate | .013317 | .060792 | .001855 |

Local monthly adjustment reduced pooled ECE by **61.2%** and Brier by
**1.94%** relative to frozen rare. The Brier difference was −.000263
[−.000426, −.000109]. ECE worsened at three of the eight sites.
The simple seasonal rate had the lowest pooled ECE and Brier. The adjusted
network's Brier difference from this rate was +.000011 [−.000005, +.000026].
There is no clear evidence here that adding the network to a strong seasonal
reference improves the forecast.

### Reading the estimates

[Scoring code](../benchmarks/pair_forecast/rare_metrics.py) uses fixed
probability boundaries 0, .0025, .005, .01, .02, .04, .08, .16, .32, .64
and 1. Expected calibration error (ECE) is the count-weighted absolute
difference between mean prediction and observed rate within bins. Sparse
bins are noisy. The ECE changes are descriptive, with no significance claim.
The reports include positive counts and expected counts. Log loss clips
only for numeric evaluation at 10⁻¹² and 1 − 10⁻¹². For calibration concepts
see [Van Calster et al.](https://doi.org/10.1186/s12916-019-1466-7).

Weather intervals use 2,000 paired resamples of the 72 calendar months,
keeping sites together. They omit serial dependence across months, training
variability and multiplicity. Archives can be revised. These results concern
later dates at the same sites. They do not establish real-time performance,
generalization to new locations or accuracy for people. Next, test whether
partial pooling improves on seasonal rates with fewer years of history.

## Reproduce

Use the Python 3.12 [research environment](../docs/pair-forecast.md).
Place the sixteen original station files named by `STATIONS` in
`rare_weather.py` and `rare_local.py` under `climate/`. Keep their original
`.dly` names from the [NOAA archive](https://www.ncei.noaa.gov/pub/data/ghcn/daily/all/).
Compare the reported label hashes if archived files have been updated.

```sh
B=benchmarks/pair_forecast
mkdir -p replay
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python "$B/check_rare_fit.py"
python "$B/check_rare_stress.py"
python "$B/check_rare_weather.py"
python "$B/check_rare_local.py"
python "$B/fit_rare.py" --asset replay/network.json --report replay/training.json
cmp coactivity/rare_network.json replay/network.json
python "$B/rare_stress.py" --out replay/stress.json
python "$B/rare_weather.py" --noaa climate --out replay/weather.json
python "$B/rare_local.py" --noaa climate --out replay/local.json
```

The three comparisons use the packaged asset. The training command writes
a separate candidate and checks its NumPy outputs against PyTorch. Numerical
differences across platforms can change the exported bytes. Do not replace
the packaged model to force a byte match.
