# Choosing an observation unit

Keep `TemporalAnalyzer` for regular grids. Existing imports, tuple returns,
lag orientation and fill defaults remain available. A positive row lag means
the row follows the column. An inactive bin and an unobserved bin have
different meanings. See the [method](method.md) and [compatibility checks](compatibility.md).
The [native Jaccard implementation](native.md) is optional. Measure it with
conversion costs included on your own workloads.

For event logs install Coactivity 0.3.0 in a separate environment. No service,
account or hosted model is required for analysis. Use timezone-aware clocks
with explicit UTC offsets to disambiguate repeated local times. Map names
explicitly and check rejected rows before reading results. Keep the bundle
local. It contains input event labels, accepted records and evidence IDs.
A replay checks those accepted records with the recorded code and runtime.
It cannot establish completeness of the source or independence of episodes.

| Question | Where to start | Limit |
| --- | --- | --- |
| Which events are usable? | [Clocks, receipts and duplicates](ingestion.md) | A missing occurrence stays missing. |
| Which pairs recur? | [Order and ties](order.md), [count margins](margins.md) | A singleton offers no order evidence. |
| Does timing survive a schedule control? | [Whole-period rotations](windows.md), [seasonal split scan](seasonal-change.md) | Validate the observation period and exchangeability first. |
| What if all services see the same broadcast? | [Exposure forecast comparison](exposure.md) | Predictive error cannot establish causality. |
| Which groups merit review? | [Recurrence](recurrence.md), [synthetic recovery](discovery-validation.md) | Do not confirm a selected group on the selection episodes. |
| Is a repeated text an independent observation? | [Content and traces](content-and-process.md) | Keep syndicated copies under one reviewed origin. |
| Can later evidence change a result? | [Revision ledger and exploratory views](experimental-workflows.md) | Sealing a snapshot conveys no sequential error guarantee. |
| How do I inspect an explicit reward reversal? | [Synthetic flows](flows.md) | A real financial system is outside this example. |
| Which fields leave the analysis? | [Exports, local plugins and manual review](interchange.md) | CSV loses types. The HTML and GraphML files carry evidence. |

The CLI uses public inputs by default. Protected events require explicitly
authorized, separate Python workflows. Keep source maps and any permitted
nonpublic records in their original access boundary. Use pseudonymous local
labels. Never send an unreviewed bundle to a spreadsheet or a workflow.

## Rollback

Keep the original source and a record of preprocessing choices. Return to
the earlier environment to repeat an older grid analysis. Uninstalling
`coactivity-native` leaves Python available. New event manifests require their
original code and runtime for exact replay. Do not relabel development builds
as published artifacts.

## Method references

- [Phipson and Smyth](https://arxiv.org/abs/1603.05766) explain the positive
  Monte Carlo tail correction. Exhaustive orbit proportions include identity.
- [Time-shift testing under stationarity](https://pmc.ncbi.nlm.nih.gov/articles/PMC11398661/)
  discusses a truncated shift design. The package's cyclic design needs its
  own invariance assumption.
- [Temporal window selection](https://arxiv.org/abs/2609.21959),
  [conditional reference models](https://arxiv.org/abs/2610.17533) and
  [detectability](https://arxiv.org/abs/2610.37970) motivate sensitivity
  analysis and separate evaluation of group recovery. These papers report
  other methods and datasets.
- [OCEL 2.0](https://www.ocel-standard.org/specification/overview/) describes
  object-centric logs. The local process format is package-specific.
