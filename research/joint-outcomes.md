# Predicting a joint outcome from two histories

The question is whether separately observed channels help forecast tomorrow's
joint event. We fit four-class models on public weather series and compare them
with a direct binary forecast. No weather model, raw observations or site
parameters run in the package. The package's boosted option uses **only
synthetic training data**. [Metrics](joint.json) · [Code](../benchmarks/pair_forecast/joint.py)

## Frozen comparison

The event requires daily maximum temperature ≥20 °C and precipitation ≥1 mm
at one site. With these two bits A and B, the class index is 2A + B. The
probability of class 3 is the forecast of interest. Product probabilities
assume conditional independence. A joint softmax allows dependence, following
the general comparison of [Martin et al.](https://doi.org/10.1002/sim.8787).
Their application differs from this one.

We used six further [GHCN-Daily archives](https://www.ncei.noaa.gov/pub/data/ghcn/daily/readme.txt)
and kept all stations in each time block. The experiment tests later years at
known sites. No future temperatures or precipitation measurements enter a
forecast. Training periods were fixed before scoring. Earlier studies informed
the methods but used different stations.

| Period | Eligible station days | Role |
|---|---:|---|
| 2000–2015 | 34,680 | Learn preprocessing and model parameters |
| 2016–2017 | 4,386 | Select neural checkpoints and the binary penalty |
| 2018–2019 | 4,360 | Fit nonnegative mixture weights that sum to one |
| 2020–2021 | 4,386 | Choose one method by joint-event Brier |
| 2022–2025 | 8,764 | Report test results without refitting |

Each method uses the same origins. The four-class target requires both
measurements. Two test days lacked one or both measurements and were excluded.
There were 1,052 joint positives. Prior windows can contain gaps. We require
32 resolved joint outcomes among the last 64 and one among the last eight.

## How much did the models improve?

Lower is better. Brier, binary log loss and ten-bin expected calibration error
(ECE) refer to the event 11. The last column scores the full distribution.

| Method | Brier | Log loss | ECE | Four-class log loss |
|---|---:|---:|---:|---:|
| Site/month | .097432 | .32194 | .01398 | .80122 |
| Direct binary logistic | .093334 | .30542 | .00611 | — |
| Product of marginals | .092810 | .30350 | .01129 | .70262 |
| Multinomial logistic | .092736 | .30216 | .00621 | .69965 |
| Boosted trees | .092331 | .30004 | .00564 | .69386 |
| GRU | .092406 | .29986 | .01022 | .68652 |
| Temporal convolution | .093031 | .30271 | .01614 | .69441 |
| Equal average | .092102 | .29912 | **.00518** | .68696 |
| **Validation choice, fitted blend** | **.092008** | **.29857** | .00769 | **.68572** |

The fitted blend weighted trees about 49.2%, GRU 45.2%, temporal convolution
5.6% and multinomial logistic effectively zero. Its Brier improvement was about
5.6% relative to the site/month reference and 1.4% relative to direct binary
regression. Against the latter the paired difference was −.001325 with a
95% interval [−.001964, −.000666]. The difference from equal averaging was
−.000094 [−.000248, +.000061]. The simpler average had lower observed ECE.
These comparisons do not establish a unique winner.

The intervals use 2,000 paired draws of calendar months, keeping sites together.
There are only 48 test months. Dependence between months, training randomness
and multiple comparisons add uncertainty. Different event rates make raw
Brier scores across studies hard to compare. Weather archives can be revised.
This is a retrospective method comparison with no operational accuracy claim.

## What the networks see

All learned methods get calendar harmonics by station, history rates, support
and magnitude features computed over 1, 7, 30 and 64 days. The networks also
receive the last 16 days in order, with values, threshold indicators,
observation masks and elapsed gaps. This gives them richer time information.
The comparison cannot isolate the effect of network architecture alone.

A 16-unit GRU and a 16-channel [temporal convolutional network](https://arxiv.org/abs/1803.01271)
with dilations 1, 2, 4 and 8 learn from scratch using cross entropy. They have
2,580 and 3,588 parameters respectively. The chosen epochs were 8 and 9 out
of 10. Mask and gap features draw on [Che et al.](https://pubmed.ncbi.nlm.nih.gov/29666385/).
We use ordinary recurrent updates without a learned decay term. The blend
combines the entire four-class probability vector using one set of weights.
Calibration and discrimination need separate checks, as illustrated by
[Gupta and Ramdas](https://proceedings.mlr.press/v202/gupta23c.html).

## Where the packaged estimator fails

A separate [stress test](stress.json) compares the **packaged synthetic**
model with the online mixture, reset filter and smoothed history. Each case
has 1,024 independent streams and one held-out origin per stream. We know
the true joint probability at that origin. The mean squared distance to
that probability is the expected excess Brier loss over an oracle.

| Scenario | Eligible | History | Online mixture | Synthetic trees |
|---|---:|---:|---:|---:|
| Independent rare events | 1,024 | **.00015** | .00214 | .01414 |
| Shared clock, conditionally independent | 1,024 | .05722 | **.05579** | .05717 |
| Positive dependence | 1,024 | .05301 | .05158 | **.05092** |
| Negative dependence | 1,024 | .05639 | **.05209** | .05879 |
| Fourteen consecutive missing bins | 999 | .05350 | **.05281** | .06143 |

With independent 8% marginals the true joint probability is 0.64%. The
synthetic trees averaged 11.57%, the online mixture 2.47% and the smoothed
history 1.39%. Only four positives were realized. The oracle comparison
uses the known probability instead of estimating it from those four hits.
**Do not assume calibration for sparse streams.** The mixture remains the
CLI default. The history estimate is an explicit reference. No automatic
model switch is learned from these test outcomes.

The [next study](rare-events.md) asks whether training on rarer processes and validating
calibration on fresh regimes can reduce this bias without losing accuracy
on changing dynamics. A rolling comparison should also test genuinely new
sites and more than one training seed.
