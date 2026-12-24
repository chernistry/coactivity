# Joint event forecasting

**Question.** Given 64 completed windows, how likely is it that two process
signals will both occur in the next one? The output is a probability, with an
explicit abstention when too little history is observed. It cannot identify a
cause, a person or an intent. All experiments use synthetic processes or public
weather and streamflow measurements.

[Reproduction guide](../docs/pair-forecast.md) · [Aggregate results](metrics.json) ·
[Experiments](../benchmarks/pair_forecast/)

## Latest experiments

[Method search](method-search.md) · [Decision rules](validation-07.md)

[Repeat forecasts outside the United States](fresh-rivers.md) is the second
test of the continuation forecast, on 396 river pairs in 20 countries. On
days in months without a joint event the year before, log loss with the
default rule was 10.2% lower than with `all_signals`. A simpler rule without
conditions on other places lowered it by 13.8% and was added because of this
result. Neither rule was shown to beat the default online `mixture` on the
days it changes. A third rule failed one of its four checks and is not
shipped.

[Correcting daily forecasts](onset-feedback.md) tests a feedback step on 74
weather stations in four regions. Its constants were proposed on six other
weather panels, but these stations decided between two sets of them. The
annual gap between expected and observed event starts fell by 44% against the
same forecasts without that step. In the eastern United States log loss and
Brier score of starts got worse, log loss by 0.15%. The upstream forecaster is
part of the benchmark and is not shipped.

[Repeat forecasts](forecast-screen.md) screened 30 alternatives. The
selected rule lowered cold-month log loss on 25 new river pairs by 13.8%
against `all_signals`, the only baseline compared. Three pairs have one gauge
downstream of the other. The years 2020–25 overlap development, and the 99%
interval includes zero when resampling entire river regions. About 73% of the
gain comes from 2023 (about 5% without it, with a 95% interval that includes
zero) and 47% from one pair. No weather prediction changed, so harm on
weather was not tested.
[Community recovery](community-selection.md)
screened 20 alternatives. Consensus improved mean adjusted Rand index
by 0.046 on 800 new synthetic graphs but split random graphs too.

[How much history?](history-length.md) compares 1, 3, 5 and 10 years on
48 weather stations, 18 river pairs and 960 synthetic streams. Recent
joint history and shared seasonality helped. The network had no clear
incremental advantage over recent-state features.

[Do both signals help?](two-signals.md) tests 64 other weather stations,
35 other pairs and 1,080 synthetic streams. The selection rule chose
`all_signals`, a direct logistic model. The strongest evidence for improvement
over the previous selection was on river pairs. The four-factor comparator
had lower mean loss but did not displace the direct fit at the declared
threshold. The next question is how to recognize groups that should not
share a fit when observation gaps depend on the event.

[Fit and use the model](../docs/pair-forecast.md#two-separately-observed-signals)
· [Repeat both studies](history-replay.md)

[A repeat after a quiet month](short-history.md) examines the case with
one training year and no earlier joint events in the matching month.
On 31 further river pairs the correction reduced log loss by 14.8%.
It worsened both proper scores on 48 further weather stations, so it
failed the prespecified cross-domain check. Onsets were unchanged.

## The 0.6.0 reference

[Training and calibrating a rare-event network](rare-events.md) compares
a 701-parameter specialist against previous estimators and seasonal rates.
On 17,535 held-out station days local calibration reduced ECE by 61.2%
relative to the frozen network. The seasonal rate alone had the lowest
observed Brier score. The rare model severely underestimates common events.

## Earlier experiments

[Four joint outcomes, two neural networks and a new stress test](joint-outcomes.md)
reports a Brier score of .09201 for a validation-selected blend on six further
weather stations. A simple average was close. The packaged synthetic trees
overpredicted rare pairs. See the [joint results](joint.json) and
[stress controls](stress.json) before choosing an estimator.

## What worked on synthetic streams

Lower Brier score is better. We selected the tree model and iteration count by
the **unweighted mean across four validation scenarios**. Each test scenario
uses 480 fresh streams and 16 later origins per stream. Training and test
streams are distinct. The scenario families, including the alternative periods,
are represented in training. These are simulations of known kinds of change.

| Test case | Scored / 7,680 | Recent rate | Tuned Bolt | Reset filter | Online mixture | Trees with online features |
|---|---:|---:|---:|---:|---:|---:|
| Original regimes | 7,628 | .21675 | .18810 | .21264 | .18280 | **.18143** |
| Changed dynamics and gaps | 7,084 | .24574 | .26979 | .22556 | .23575 | **.21181** |
| Positive outcomes hidden more often | 6,932 | .22988 | .20671 | .21857 | .20220 | **.19562** |
| Alternative periods | 7,648 | .22733 | .21767 | .21946 | **.19056** | .19311 |
| Mean of scenario scores | | .22992 | .22057 | .21906 | .20283 | **.19549** |

The strongest mean came from 96 rounds of histogram gradient boosting with
two additional features computed from the observed prefix. The equal-budget
tree baselines scored .21191 with ordinary training and .20993 with varied
training alone. The selected synthetic trees ship as numeric data. Both these trees and
the online mixture run without training or downloaded weights.

The gain over the mixture depends on the scenario. Paired 95% intervals for
the Brier difference (trees minus mixture) were [−.02906, −.01866] on changed
dynamics and [−.01001, −.00336] with selective outages. The difference was
uncertain on the original regimes [−.00372, +.00104]. **The mixture won on
alternative periods** [+.00063, +.00448]. Windows of the same stream stay
together in each bootstrap draw. These intervals describe these runs only.

## What we tried first

An earlier test scored 4,777 of 4,800 windows. The recent-rate baseline scored
.22576, a linear head .20829 and a small network trained from scratch .21065.
A frozen [Chronos-Bolt Tiny encoder](https://huggingface.co/amazon/chronos-bolt-tiny/tree/b2a474ce261ca45f27a2113e01fc731cf34f9095)
with a learned binary head scored .19409. Updating the last encoder block
scored .19384. The paired interval for that small difference included zero.
Under a combined change of dynamics and missingness, the tuned model fell
to .28195 and the linear model scored .24308. These early tests used different
streams from the four-scenario comparison above. The matched masking control
kept 1,105 of 1,200 streams. No method can infer arbitrary missing outcomes
from the observed history alone.

## Transfer to station records

The [NOAA GHCN-Daily](https://www.ncei.noaa.gov/pub/data/ghcn/daily/readme.txt)
target is a reporting day with both maximum temperature ≥20 °C and precipitation
≥1 mm. Dates advance in order. Only the station and calendar are known for
the target day. This is a retrospective benchmark with revisable observations.

* **Two stations, 2010–2019.** On 7,304 days, a station/month baseline
  scored .05789 versus .19401 for the synthetic tuned model. Transfer failed.
* **Same stations, 2020–2024.** After local training, seasonal logistic
  regression scored .05494 versus .05522 for the month reference on 3,654
  days. The difference was inconclusive. Frozen Bolt features scored .05599.
* **Four additional stations, 2020–2024.** We fit on 2000–2017 and chose
  penalties and the model on 2018–2019. The 7,308 test days gave .09238 for
  station/month, .08910 for seasonal regression with joint history and
  **.08889 for the validation choice**, adding separate binary histories.
  Its improvement over joint history alone was uncertain (paired difference
  −.00021, interval [−.00045, +.00004]). Adding continuous values scored
  .08800, the lowest observed test score. This model has extra information
  and was not the validation winner. Test results did not change the choice.

Intervals resample calendar months with all sites together. Adjacent months
may still be dependent. The tests do not establish accuracy at new locations,
operational forecast skill, or superiority to weather forecasting systems.
The aggregate file includes log loss, ten-bin calibration error and support.
The full run also records reliability bins and regime breakdowns.

## Methods and next tests

The reset filter integrates over run lengths with a beta-Bernoulli observation
model following [Adams and MacKay](https://arxiv.org/abs/0710.3742). It predicts
the next outcome, not a changepoint label. The mixture adapts the
[fixed-share method](https://doi.org/10.1023/A:1007424614876) to 26 predictors
with a nonuniform restart prior. Gaps advance time without inventing a label.
The family of pretrained baselines builds on [Chronos](https://arxiv.org/abs/2403.07815).

The [follow-up](joint-outcomes.md) tests nonlinear estimates on additional
sites. Calibration under further changes remains an open question. Event-time
models such as [EventFM](https://arxiv.org/abs/2612.08454) and
[dynamic graph models](https://arxiv.org/abs/2611.03246) are related research.
Their targets differ from a binary joint outcome in a fixed window. We have
not evaluated them here.

## Data of third parties

Site lists in this folder hold station numbers, names and areas from public
catalogues. These details keep the terms of their sources and are not offered
under Apache-2.0. Belgian gauge names are free for non-commercial use only,
and Czech gauge names are under CC BY-NC-ND 3.0 CZ. The river study lists the
[terms by source](fresh-rivers.md#data-licences).
