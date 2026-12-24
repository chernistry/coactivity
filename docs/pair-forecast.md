# Joint presence in the next window

This local experiment estimates the probability of both process signals occurring
at least once in the next equal-duration window. A positive may be an ordinary
consequence of a shared clock. It cannot establish causality, coordination,
identity or intent. Use synthetic or authorized non-personal process signals.
There is no decision threshold or automatic action. Do not use these experimental
scores for decisions about people or as evidence about historical events.

[Research results and limitations](../research/README.md)

## Run a forecast

From the source root, install the package in an isolated Python environment
with `python -m pip install .`. The following methods run entirely offline.

```sh
coactivity forecast benchmarks/pair_forecast/example.json
coactivity forecast --method history benchmarks/pair_forecast/example.json
coactivity forecast --method boosted - < benchmarks/pair_forecast/example.json
```

Use `mixture` (default), `changepoint`, `history`, `boosted`, `rare` or a fitted
[`all_signals`](#two-separately-observed-signals) or
[`continuation`](#a-repeat-after-a-quiet-month) model. History gives
the smoothed reference rate below. The boosted option reads a fixed numeric
asset trained on synthetic streams. It overpredicted in the
[rare-pair test](../research/joint-outcomes.md). No threshold is implied.

```python
from pathlib import Path
import json
from coactivity.online import forecast_online
from coactivity.boost import forecast_boosted

payload = json.loads(Path("benchmarks/pair_forecast/example.json").read_text())
print(forecast_boosted(**payload).probability)
for method in ("mixture", "changepoint", "history"):
    result = forecast_online(method=method, **payload)
    print(result.probability, result.reason, result.reference_rate)
```

Each forecast starts from the 64 supplied windows. Missing outcomes do not
update expert accuracy. The reset hazard and weight sharing still advance.
A model digest records the method, constants and history length.

The small linear estimator and the neural network trained from scratch work
with the ordinary Coactivity dependencies. The research folder contains
the training code. Supply the fitted JSON coefficients separately.

```sh
python -m pip install -r benchmarks/pair_forecast/requirements.txt
python benchmarks/pair_forecast/train.py --out weights
python benchmarks/pair_forecast/predict.py benchmarks/pair_forecast/example.json weights/linear.json
python benchmarks/pair_forecast/predict.py benchmarks/pair_forecast/example.json weights/scratch.json
```

```python
from pathlib import Path
import json
from coactivity.forecast import forecast_next, read_model

payload = json.loads(Path("benchmarks/pair_forecast/example.json").read_text())
result = forecast_next(model=read_model("weights/linear.json"), **payload)
print(result.probability, result.reason, result.reference_rate)
```

Supply 64 contiguous, nonoverlapping half-open intervals ending exactly at
`as_of`. Each episode has a unique `episode_id`, a `window` and channels
`a` and `b`, with lists of `covered` and `events` spans in the same interval.
Use explicit UTC offsets. Include quiet windows and outages. The caller is
responsible for freezing an as-of snapshot, including corrections available at
the time. Later revisions cannot be detected from event intervals alone.

The coverage audit assigns one if both channels are seen, zero if at least
one is definitely absent, and unknown otherwise. A known absence is sufficient
even if the other channel has a gap. Fewer than 32 resolved outcomes or no
resolved outcome in the latest eight causes abstention. `observed` counts
resolved joint outcomes. The reference rate is (positives + 0.5) / (observed + 1).
It differs from the exponentially weighted benchmark. The receipt binds the
input audit, horizon, model content and output. Verify artifact digests before
loading coefficients. The scope states the intended use. It does not authenticate
training data. A valid shape alone says nothing about model quality.

## Rare pairs and local calibration

Select `rare` only if independent knowledge suggests a low underlying rate.
It averaged 6.50% on a 25% control. Read the [rare-event study](../research/rare-events.md)
for the training population and failures. This method uses bundled numeric
parameters. Neither PyTorch nor a network connection is needed.

```sh
coactivity forecast --method rare examples/rare.json
```

The example has one positive in 62 resolved windows and two gaps. The
unadjusted local call below uses the network with its built-in synthetic
calibration. Local calibration is optional. Use previous out-of-sample
probabilities from this same frozen model and corresponding resolved labels.
The example below uses invented values to exercise the API.

```python
import json
from pathlib import Path
from coactivity.rare import fit_rare_calibration, fit_rare_rate, forecast_rare

sample = json.loads(Path("examples/rare.json").read_text())
print(forecast_rare(**sample).probability)

past = [.003, .006, .009, .015] * 25
observed = [0] * 99 + [1]
cutoff = "1999-12-31T00:00:00Z"
mapping = fit_rare_calibration(past, observed, as_of=cutoff, prior_rate=.01)
reference = fit_rare_rate(observed, as_of=cutoff, prior_rate=.01)
for adjustment in (mapping, reference):
    result = forecast_rare(**sample, calibration=adjustment)
    print(result.probability, result.reason)
Path("local-rate.json").write_text(json.dumps(reference.to_dict()))
```

Use either fitted object with the Python API or its numeric JSON with the CLI.

```sh
coactivity forecast --method rare --calibration local-rate.json examples/rare.json
```

A fit needs 32 or more resolved examples. `fit_rare_calibration` estimates a
nondecreasing logistic adjustment. Supply finite probabilities strictly
between zero and one. `fit_rare_rate` gives a constant smoothed probability
for one prespecified group. With `prior_rate`, both methods add 30
pseudo-observations at that historical rate. Without it, the reference adds
half a positive and half a negative. Zero observed events remain valid.

Use only labels and prior estimates that were available by the calibration
cutoff. Apply a map only to its intended group, for example one station
and calendar month. Do not use model outputs already adjusted by another
local map. A future cutoff or mismatched model digest fails validation.
The caller must verify the dates, source, group and provenance of any
calibration records. The supplied timestamp and parameter hash alone cannot
establish this. Keep calibration files local and protect aggregate counts.

## Two separately observed signals

Use `all_signals` for non-personal processes with local training data.
One logistic model predicts **both** events in the next window. It uses
seasonal terms and the smoothed frequency, recency and run length of A,
B and their joint occurrence. Group only comparable places. Each has its
own coefficients, regularized towards a common fit.

This fictional hourly example exercises the interface. The
[public evaluation](../research/two-signals.md) used daily measurements.

```python
from datetime import datetime, timedelta, timezone
from pathlib import Path
import json
from coactivity.channels import ChannelModel, fit_channels, forecast_channels

payload = json.loads(Path("examples/rare.json").read_text())
cut = datetime(2000, 1, 1, tzinfo=timezone.utc)  # first example window
width = timedelta(hours=1)
past = {
    "demo": {
        "start": cut - 512 * width,
        "a": [int(i % 13 == 0) for i in range(512)],
        "b": [None if i % 41 == 0 else int(i % 17 == 0) for i in range(512)],
    }
}
model = fit_channels(past, as_of=cut, window=width)
path = Path("signals.json")
path.write_text(json.dumps(model.to_dict(), allow_nan=False))
loaded = ChannelModel(**json.loads(path.read_text()))
print(forecast_channels(**payload, model=loaded, place="demo").probability)
```

```sh
coactivity forecast --method all_signals --model signals.json --place demo examples/rare.json
```

Use aligned windows of one width ending at the fit cutoff. Keep channel
order. Use 1 for an event, 0 for a covered absence and `None` for an unknown
reading. A zero on either side resolves a joint absence. After 64 initial
context windows each place needs 180 supported, resolved outcomes and some
observations on both sides. Check fitted counts for sparsity.

Forecast from 64 windows ending at `as_of` on the fitted grid. The same
abstention rules as for `rare` apply. Refit at least annually. Future models
and models older than 366 days are rejected. Specify a place for grouped
models. The data-only JSON format is `pair-all-signals-v1`. The digest
binds the model to its receipt without authenticating its author.
The four-factor research comparator `channels` remains a benchmark.

## A repeat after a quiet month

Use `continuation` only for rare, persistent events across comparable
daily processes. On river floods it was more accurate than `all_signals`
[in the United States](../research/forecast-screen.md#independent-results)
and [in 20 other countries](../research/fresh-rivers.md). It was not shown to
beat the default mixture on the days it changes.
It estimates recurrence after an observed joint event.
It leaves the first event in a run to the direct model. **Avoid this
option for common events**. The frequent-event control in the
[one-year study](../research/short-history.md) got worse.

Fit on one calendar year ending at January 1, 00:00 UTC, with 64 preceding
days of context. Forecast within the year starting at that cutoff. Use
the daily equivalent of the input format above. Keep both signals in
the same order. The model stores aggregate counts and a direct fit in
`pair-continuation-v1` JSON. Both are included in the forecast digest.

This synthetic example gives two peers runs of twenty days each.
The third process was quiet throughout the training year. On January 1
a joint event occurs there. The forecast is for January 2.

```python
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from coactivity.continuation import (
    ContinuationModel, fit_continuation, forecast_continuation,
)

cut = datetime(2021, 1, 1, tzinfo=timezone.utc)
day = timedelta(days=1)
past = {}
for name, run in [("one", 20), ("two", 20), ("quiet", 0)]:
    values = [int(0 <= i < run) for i in range(-64, 366)]
    past[name] = dict(start=cut - 430 * day, a=values, b=values)
trained = fit_continuation(past, as_of=cut)
path = Path("continuation.json")
path.write_text(json.dumps(trained.to_dict(), allow_nan=False))
fitted = ContinuationModel(**json.loads(path.read_text()))

rows = []
for i in range(-63, 1):
    window = [cut + i * day, cut + (i + 1) * day]
    status = dict(covered=[window], events=[window] if i == 0 else [])
    rows.append(dict(episode_id=f"w{i}", window=window, a=status, b=status))
daily = dict(actors=["a", "b"], episodes=rows, as_of=cut + day)
Path("daily.json").write_text(json.dumps(daily, default=lambda d: d.isoformat()))
result = forecast_continuation(**daily, model=fitted, place="quiet")
print(result.probability)  # 38.5 / 41 in this constructed group
```

```sh
coactivity forecast --method continuation --model continuation.json --place quiet daily.json
```

For a correction, the matching month last year needs at least 14 usable
days and no joint hits. Yesterday must be a confirmed joint hit. The default
rule, `rule="peers"`, also sets conditions on the other places. At least two
must contribute at least 20 opportunities in total with a smoothed repeat rate of
at least one third. After omitting the busiest peer there must still be 20
trials with a smoothed repeat rate above one third. Group incidence must not
exceed 5%. The full peer rate contributes 2 to 32 prior trials, with less
weight when the peer rates vary more. Peers supply training counts only.
Without these conditions the direct forecast stands. Insufficient or stale
recent coverage still causes abstention.

### The simple rule

`rule="simple"` sets no condition on other places and works with a single
place. It takes the repeat rate of the place and pulls it toward the average of
all places in the model. That average starts at one half, with the weight of
one day. If the model holds no day after a joint event, every forecast that
this rule corrects is 0.5, whatever the direct forecast says. So check first
that some place in `fitted.counts` has `opportunities` above 0. The saved
model is the same for both rules.

```python
result = forecast_continuation(**daily, model=fitted, place="quiet", rule="simple")
print(round(result.probability, 3))  # 0.926
```

```sh
coactivity forecast --method continuation --rule simple --model continuation.json --place quiet daily.json
```

This rule was added because of the
[test on river pairs in 20 countries](../research/fresh-rivers.md), where it
was more accurate than `peers` over all pairs together. The gain came from
days on which the conditions above failed. They fail more often in groups with
few places or few events. Where they held, `peers` was slightly more accurate.
Choose the simple rule only for rare events that are known to persist. It does
not check how often events happen. In all other cases keep `peers`. On four
earlier weather panels, where an event is a day with at least 25 °C and 25 mm
of rain, the simple rule made the Brier score 0.6% worse, and `peers` changed
no forecast.

## Reproduce the experiments

The optional training environment used Python 3.12 and CPU inference. Direct
dependency versions are in the benchmark folder. Use a separate environment.
A run without `--bolt` trains both small models and the reference methods.
A full run also needs the two files `config.json` and `model.safetensors` from
[Chronos-Bolt Tiny at the pinned revision](https://huggingface.co/amazon/chronos-bolt-tiny/tree/b2a474ce261ca45f27a2113e01fc731cf34f9095)
in the same local directory. Hashes are checked by `bolt.py`. The loader uses
local files, safe tensors and no remote code. Never load untrusted adapters.

```sh
B=benchmarks/pair_forecast
python -m pip install -r "$B/requirements.txt"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python "$B/train.py" --out replay --bolt bolt
python "$B/missingness.py" --weights replay --bolt bolt --out replay/missingness.json
python "$B/external.py" --weights replay --noaa climate --bolt bolt --out replay/public.json
python "$B/local_fit.py" --noaa climate --bolt bolt --out replay/local.json
```

The [recorded results](../research/metrics.json) and the scores quoted in
the [research notes](../research/README.md) were made with `transformers`
4.57.6. The requirements now name 5.27.1, because the older version has known
vulnerabilities. We repeated the commands of this section and the next one with
both versions on the same machine (Python 3.12.15, macOS on arm64). With 4.57.6
every recorded value was reproduced exactly. With 5.27.1 the scores of all
methods that do not use Chronos-Bolt were the same. Brier scores with the frozen
encoder changed by less than 0.0000001 and those with the tuned encoder by less
than 0.00005. Calibration errors of the tuned encoder changed by less than
0.001. No recorded interval end changed its sign. So the last digits of the
tuned scores can differ from the recorded ones. To match them exactly, install
`transformers==4.57.6` in a separate environment and load only the checkpoint
named above.

For the last two commands place the public daily files
[USW00094728](https://www.ncei.noaa.gov/pub/data/ghcn/daily/all/USW00094728.dly)
and [USW00024233](https://www.ncei.noaa.gov/pub/data/ghcn/daily/all/USW00024233.dly)
under `climate/` with their original filenames. These retrospective
[NOAA NCEI GHCN-Daily](https://www.ncei.noaa.gov/pub/data/ghcn/daily/readme.txt)
archives can be revised. The parser accepts ordinary quality-unflagged readings
and zero-coded precipitation traces. It excludes other measurement flags and
the missing sentinel. Compare label digests in the output before comparing
scores. A reporting day may differ from a UTC day. We compare temperature
and precipitation on the same station reporting date. We cannot infer the
ordering or precise overlap of those measurements.

## Additional comparisons

With `B`, `replay` and `bolt` from the complete run above, place four more
[public station files](https://www.ncei.noaa.gov/pub/data/ghcn/daily/all/)
under `climate/` using filenames `USW00012839.dly`, `USW00023174.dly`,
`USW00094846.dly` and `USW00014739.dly`. Then run

```sh
python "$B/check_protocol.py"
python "$B/check_comparison.py"
python "$B/check_components.py"
python "$B/comparison.py" --weights replay --bolt bolt --out replay/comparison.json
python "$B/components.py" --noaa climate --out replay/components.json
python "$B/summarize.py" replay > replay/metrics.json
```

The tree and online comparison can also run alone with
`python benchmarks/pair_forecast/comparison.py --out comparison.json`.
It then omits the earlier learned baselines. The summary command needs all
six complete result files. Compare aggregate scores to the
[recorded run](../research/metrics.json) with a numerical tolerance. File hashes
of public station archives may change after the observation period.

For each tree arm, training uses 1,200 streams with up to 12 origins per
stream. The varied arms use 300 streams per scenario. Validation uses 180
independent streams per scenario. Two candidate iteration counts (32 and 96)
are compared by mean validation Brier. Training uses simulator truth even if
an outcome is later hidden from the observed history. Alternative periods
are 7, 11, 13 and 19. The component study adds histories of 1, 7, 30 and
64 days, in order from joint rates to separate binary rates to temperature
and log-transformed precipitation means. It uses no pretrained weights.

## Reproduce the packaged trees and the four-outcome experiment

Under the same pinned research environment, download the six original
`.dly` files named by `SITES` in [joint.py](../benchmarks/pair_forecast/joint.py)
from the [NOAA archive](https://www.ncei.noaa.gov/pub/data/ghcn/daily/all/)
into `climate/`. The tree export, controls and stress test need no weather data.

```sh
python "$B/export_trees.py" --out replay/trees.json
cmp coactivity/synthetic_trees.json replay/trees.json
python "$B/check_neural.py"
python "$B/check_joint.py"
python "$B/stress.py" --out replay/stress.json
python "$B/joint.py" --noaa climate --out replay/joint.json
```

The exporter checks 29,292 synthetic predictions against the fitted learner
before writing the data-only model. Floating point and library differences
can change the exported bytes across machines. The runtime checks the
bundled digest and does not accept replacement trees. See the
[time splits, uncertainty and limitations](../research/joint-outcomes.md).

## Protocol and limitations

* The simulator creates six families of binary outcome histories with two
  channels. In the independent family the joint outcome has no temporal
  dependence conditional on its stream parameters. The channels can still
  share an event. Other families use a clock, bursts, switching, refractory
  intervals or echoes. Outcomes are scored against simulator truth, including
  outcomes hidden when they enter a later context. Streams and seeds are
  disjoint across training, validation, test and shift. Windows in one stream
  are correlated. Training uses 480 streams and validation uses 144.
* There are 46 rates, supports and lag contrasts. The linear model has 47
  coefficients. The small network has one 24-unit tanh layer. The other
  two models append the final Chronos encoder embedding, one with frozen
  weights and one with the final encoder block updated. Both include the
  same handcrafted inputs. AdamW minimizes binary cross entropy. Validation
  Brier score selects checkpoints and the best of nine reference formulas.
  The models never see actor IDs, absolute timestamps or future bins.
* A separate shift test changes periods, reverses some transition rules
  and selectively hides positives. It cannot isolate any single effect.
  The matched removal test uses one origin per independent stream. It hides
  extra positives or an equal count of randomly selected observations and
  compares all methods on common eligible histories.
* The first external exercise tests untouched synthetic estimators for joint
  daily maximum temperature of at least 20 °C and precipitation of at least
  1 mm. A station/month reference uses 2000–2009, with scoring in 2010–2019.
  The exploratory follow-up trains on 2000–2017 and selects ridge penalties
  on 2018–2019. Both windows reuse dates from the exploratory analysis.
  The 2020–2024 comparison is held apart. Prior observations update as time
  passes. Seasonal harmonics by station, observed fractions and lagged rates
  with or without a frozen embedding are compared at the same origins.
  Pretraining data overlap is unknown. These are retrospective checks,
  with no evidence of operational availability or generalization to new sites.
* Report Brier score, log loss and ten-bin calibration error, with coverage.
  Lower values are preferable. The paired 95% intervals use 2,000 bootstrap
  draws by stream or calendar month with both stations grouped together.
  These intervals are descriptive. Adjacent months can still be correlated.
  They omit training variability and adjustments for multiple comparisons.
  Numerically close models should be treated as tied. Serialized weight files
  can differ across systems even when forecasts match.

The fine-tuned checkpoint stores a modified final encoder block from
[Amazon Chronos-Bolt Tiny](https://huggingface.co/amazon/chronos-bolt-tiny)
and a new binary head. Its upstream terms are Apache-2.0.
The base checkpoint is obtained separately. Adapters only run in the benchmark
environment and never replace descriptive statistics or drive the public CLI.
