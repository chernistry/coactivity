# Raw events to explained results

Coactivity finds recurring patterns in event data. Compare timelines, trace
sequences and explore graphs while accounting for shared schedules and missing
observations. Each test states which schedules or other alternatives it
actually accounts for; a small p-value is not evidence of intent.

With Coactivity 0.7.0 installed, run the entirely offline service example:

```sh
coactivity demo --output service-review
coactivity replay service-review/manifest.json
```

The same engine is available from Python:

```python
from coactivity import analyze_events

rows = [
    dict(event_id=f"{day}-{service}", actor_id=service,
         event_time=f"2031-02-0{day}T10:0{minute}:00Z",
         observed_time=f"2031-02-0{day}T11:00:00Z",
         event_type="acknowledge", object_id=f"alert-{day}",
         episode_id=f"incident-{day}")
    for day in (1, 2, 3)
    for service, minute in (("dispatch", 0), ("queue", 4))
]
bundle = analyze_events(rows, window_seconds=300, seed=7)
order = next(r for r in bundle.results if r.capability_id == "CAP-ORDER")
assert order.estimate == 1.0
assert order.p_value == 0.25
print(bundle.evidence_table())
graph = bundle.to_graph()
source_rows = bundle.explain(order.result_id)["events"]
bundle.write("python-review")
```

Dispatch precedes queue in three of three incidents. Consistency is perfect,
but the exact two-sided probability of a perfect order is 2/8. Typical response
speed could also explain the order. The package reports the measured pattern,
support and limitations; it does not declare coordination or establish intent.

Use `coactivity analyze input.csv --output review` or the corresponding JSONL
file. Pass `--mapping '{"actor_id":"service","event_time":"occurred"}'` when
column names differ. File contents never become a command, download or plugin.
The output directory must be new. Quarantined row numbers appear in
`diagnostics.json`; original rejected cells stay in the source file.

## What the bundle contains

- Versioned accepted events and evidence in JSONL, with a replay manifest.
- A spreadsheet-safe evidence table and a GraphML graph with full result JSON.
- A self-contained HTML review page with edge-to-event disclosure controls.
- Local ingestion diagnostics and duplicate observation/import receipts.

All eligible episode-order pairs enter one BY family. Shared-object candidate
windows do not filter that family. Graph edges are inferred associations,
including exploratory candidates; an edge is not a significance decision.
Events without usable occurrence times produce coverage warnings and no
event-time burst estimate. Shared import times can be described separately.

Replay checks the accepted-event snapshot, parameters, method version and
complete results. It does not prove that a producer recorded the source
correctly or that quarantined source rows were harmless. Keep the raw source
and local row receipts for those checks. The deterministic result timestamp is
the last input observation time, not a claim about the time the analysis ran.
First-party inputs taint the entire bundle's access tier; default exports fail
rather than silently include protected observations.

Existing time-series imports, default preprocessing and tuple returns remain
available. This additive event path can be rolled back independently. Keep the
original Python environment and package version for replay.

The default manifest read and write limit is 64 MiB, including the final LF
and multi-byte UTF-8 labels. The analysis stops if the evidence alone exceeds
this budget. Oversized output fails before creating a review directory.
Choose a smaller, prespecified family or interval for a new analysis and
record that decision. Splitting a study changes the search family.
