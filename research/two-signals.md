# Do the two separate signals improve a rare joint forecast?

## Protocol for a second panel

The [first study](history-length.md) selected `pooled_state` from the joint
record. It is the primary comparator here. Both methods see the same dates,
sites, eligible targets and refit schedule. The candidate sees separate past
observations of A and B as well. This is additional information. Its score
cannot establish the value of a neural network or a causal mechanism.

**Development.** The first panel has already been scored. Its choice informs
this question. Prototype screens used earlier stations and development
river pairs through 2019 and separate simulated streams. These screens
explored direct logistic fits, two conditional factorizations, sharing and
place-specific slopes. Some prototypes omitted fits without conditional
observations. The confirmation fit keeps those cases. No second-panel
score has been computed for this protocol at the time of this local commit.

**Panel.** Use the [fixed selection](channel-sites.json), SHA-256
`5009c2d17d916f54ea8069478711821a58534a3220a3c6c82d397849da31f395`.
No replacements. The same sources, targets, coverage screen and river
thresholds as the first study yield 16 weather stations per stratum and 35
pairs in 18 US hydrologic regions (one pair in region 13, two elsewhere).
The 64 stations and 70 gauges are disjoint from earlier selections. The
150 km station rule applies within each stratum and against prior sites.
The nearest cross-border pair is 116.93 km apart. In separate checks omit
each member from scoring, retaining the trained group. Repeat river
uncertainty by resampling whole hydrologic regions. Coverage screens use
archive completeness into the test period. This is retrospective evaluation.

**Time.** Score 2020–25 as in the first study. Require 180 usable days in
the previous calendar year before including a place in a rolling fit, even
if it subsequently has no targets. Use 1, 3, 5 or 10 calendar years plus
64 earlier context days. The 2000–19 fixed fit uses all eligible training
sites and is a diagnostic only. Its later years exceed the API's 366-day
freshness limit. A recorded zero in either channel resolves a joint
absence. Otherwise both observations must be available to resolve the
outcome. Apply the same 32-of-64 and last-eight support rules to all methods.

**Model.** The [four logistic fits](../benchmarks/pair_forecast/channel_methods.py) estimate
A, B given A, B, and A given B. Combine the two products by averaging
their log odds. Terms include two annual harmonics, own smoothed frequency,
pulse, log run length and the other pulse. Group weather by stratum and
rivers together. Learn from observed margins and complete conditional
trials. Empty place factors borrow from the group. With zero trials in
the entire group the conditional probability is 0.5. Count both cases.
Keep the fixed coefficient precision of six decimals for scoring.
Use place slope penalty multiplier 10. Check 3 and 30 on the public panels
without selecting either. All other constants, contrasts and seeds are in
the [runner](../benchmarks/pair_forecast/channel_study.py) and its reports.
Stop on unequal score masks or a failed fit.

**Decision.** The primary difference is `channels − pooled_state` in daily
log loss, equally averaged over the four rolling lengths in each domain.
Use the original 2,000 paired stream-within-stratum and month draws.
Require an upper 99% bound below zero on at least one domain and no lower
95% log-loss or Brier bound above zero on either. Name the domains that
pass. Keep the candidate as an opt-in method only if it also survives the
original simplest-undisplaced rule in the sequence month, pooled_season,
pooled_state, own_slopes, all_signals, channels. No other method replaces
the package default. These intervals are pairwise. The harm check cannot
establish equivalence. Secondary comparisons include the 0.6.0 methods,
a single-place variant and direct joint fits. Several features and the
training observations change together in the direct vs factored comparison.

**Stress tests.** [Nine generators](../benchmarks/pair_forecast/channel_sim.py)
use seeds 990201–990209 with offsets 0, 1000 and 2000. For each offset draw
four groups of ten places per scenario. Resample groups within offset for
paired intervals against the known drawing probability. Exclude the frequent
control from the macro average. Simulation, worst cases, zero-event cells,
calibration diagnostics, alternative blocks, seeds and sensitivity checks
cannot change the choice.

## Results

[Weather](channel-results/weather.json) · [Rivers](channel-results/rivers.json) ·
[Selection](channel-results/selection.json) · [Simulation](channel-results/simulation.json)
· [Reproduction](history-replay.md)

**The rule selected `all_signals`.** This direct fit uses one joint
outcome, nine predictors from the previous 64 windows and five seasonal
terms including the intercept. The nine predictors are the smoothed log
odds, pulse and log run length for each of the joint record, A and B.
The conditional factorization in the original proposal is called
`channels` in the tables. It remains a research comparison.

Weather contributed 138,785 scored days with 907 joint outcomes. Another
1,417 targets were unresolved and 86 lacked support. River pairs contributed
76,714 days with 1,097 events, six unresolved targets and zero abstentions.
The previous-year rule removed no further days. All methods scored the
same days within each panel.

### Mean daily log loss

Lower is better. `local` uses the 0.6.0 network with the historical
calibration procedure, which falls back to the whole site for every
one-year fit. The 20-year rows use a single fit before 2020.

| Panel | Years | Month | Local | Pooled state | Direct | Four factors |
|---|---:|---:|---:|---:|---:|---:|
| Weather | 1 | 0.033540 | 0.033664 | 0.030629 | 0.030255 | 0.029829 |
| Weather | 3 | 0.031449 | 0.031327 | 0.029318 | 0.028900 | 0.028685 |
| Weather | 5 | 0.030638 | 0.030521 | 0.029084 | 0.028669 | 0.028559 |
| Weather | 10 | 0.030034 | 0.029833 | 0.028894 | 0.028517 | 0.028398 |
| Weather | 20 (fixed) | 0.029453 | 0.029258 | 0.028799 | 0.028394 | 0.028326 |
| Rivers | 1 | 0.091804 | 0.070914 | 0.045850 | 0.039905 | 0.038447 |
| Rivers | 3 | 0.090519 | 0.076880 | 0.042617 | 0.037286 | 0.035994 |
| Rivers | 5 | 0.077108 | 0.058267 | 0.038858 | 0.033252 | 0.033153 |
| Rivers | 10 | 0.071014 | 0.048809 | 0.037922 | 0.032295 | 0.032418 |
| Rivers | 20 (fixed) | 0.065189 | 0.042222 | 0.037438 | 0.031872 | 0.031841 |

### Decision and calibration

The primary comparison passed in both domains. Below are paired differences
in log loss averaged equally over the four rolling lengths, with 99%
intervals. These are individual intervals in a ladder of comparisons.

| Difference | Weather | Rivers |
|---|---:|---:|
| Four factors − pooled state | −.000613 [−.001181, −.000131] | −.006309 [−.009384, −.003565] |
| Direct − pooled state | −.000396 [−.000938, +.000100] | −.005628 [−.008437, −.003150] |
| Four factors − direct | −.000217 [−.000530, +.000013] | −.000681 [−.001731, +.000091] |

The four-factor method had the lowest mean of the three. Its advantage
over the direct model cleared 95% in both domains but missed the required
99% in both. The direct model beat pooled state by 13.6% on river log loss
and 1.3% on weather. Only the river reduction cleared 99%. None of these
contrasts triggered the adverse Brier or log-loss rule. The direct model
also beat `local` by .002251 in weather and .028033 on rivers (95% intervals
for the reductions [.001470, .003147] and [.015726, .046790]).

The next diagnostics supplement the fixed decision. Negative differences
favor the direct fit. The paired 95% Brier differences versus pooled state
were −.000008 [−.000045, +.000023] for weather and −.000548
[−.000916, −.000240] for rivers. The respective ECE changes in the
0.6.0 bins were +.000088 [−.000359, +.000460] and −.000360
[−.001600, +.000139]. There is no clear across-panel calibration gain.
For rivers with ten years of history ECE fell from .001224 to .001065,
while low-risk ECE rose from .000857 to .001119.

### Where the fit fails

For site and calendar-month cells with no earlier events, compare observed
outcomes with the sum of the direct probabilities. This includes cells with
little historical exposure. A zero count does not imply zero risk.

| Years | Weather cells | Observed / expected | River cells | Observed / expected |
|---:|---:|---:|---:|---:|
| 1 | 4,101 | 367 / 309.47 | 2,176 | 774 / 503.76 |
| 3 | 3,715 | 138 / 125.72 | 1,744 | 488 / 326.92 |
| 5 | 3,518 | 73 / 81.76 | 1,482 | 257 / 260.36 |
| 10 | 3,228 | 38 / 48.28 | 1,158 | 112 / 132.43 |

The one-year river case materially underpredicts events across 66,255
days. The accompanying Poisson intervals describe a count model. They can
be too narrow for clustered floods. The four-factor estimator had 39, 8,
0 and 0 empty place conditionals in weather and 64, 9, 3 and 0 in rivers.
Every group had conditional data.

Mean log loss worsened against pooled state at 21 of 64 weather stations
(worst ROE00108895, +.001758) and one of 35 river pairs
(09413700-09408150, +.000595). Europe had a slight loss (+.000008).
The weakest year for the direct comparison was 2021 in both domains.
All six alternative block and seed checks retained negative upper 95%
log-loss bounds. Resampling by hydrologic region gave a 95% interval of
[−.007897, −.003669]. Leaving each cross-border station out of scoring
gave weather differences of −.000398 and −.000403.

Changing the four-factor slope multiplier from 10 to 3 raised mean log
loss by .000045 on weather and .000169 on rivers. At 30 the changes were
−.000018 and +.000028. A supplementary check of the selected direct model
at 3 gave +.000218 and +.000447. At 30 the differences were −.000072 and
+.000008, with both 95% intervals crossing zero. All reported candidate
fits retain 10. No results were used to retune.

### Known probabilities

Across 1,080 synthetic streams, the macro average of excess log loss over
the eight rare scenarios and four lengths was .005333 for pooled state,
.004465 for the direct fit and .003262 for the four-factor model. The
direct method lost to pooled state for independent signals, a shared cause,
mutual avoidance and near-zero rates. Hidden gaps left a large error
(.022581 for direct). The frequent control was excluded. The paired
intervals use 12 independent groups per scenario, resampled within seed
offset. With only four groups per offset the tails are imprecise.

These are retrospective associations on physical processes. Distinct
sites can experience the same storm. The common scoring period, coverage
screen and shared fits limit generalization. No method identifies a person,
attributes an event or establishes a cause.
