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

**Model.** The [four logistic fits](../coactivity/channels.py) estimate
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
