# Local interchange and review

The default export limit is `AccessTier.PUBLIC`. Choose a higher `max_access`
only for an authorized local destination. The limit checks existing labels.
It cannot determine whether an upstream source was correctly classified.
Supply local aliases and minimize attributes before creating an artifact.

## Event tables

On Python 3.10 or later install `coactivity[arrow]` for event transport.
This adapter requires a stable PyArrow release at least 23.0.1.
Python 3.9 supports the base library and the CSV and JSONL workflows.
The optional dependency is omitted on 3.9. See the
[Arrow IPC advisory](https://github.com/advisories/GHSA-rgxp-2hwp-jwgg).
 The in-memory functions
`events_to_arrow` and `events_from_arrow` share a versioned schema with the
file adapters. Both formats retain UTC timestamps at microsecond resolution,
missing occurrence times, time quality, access labels and parent IDs.
Heterogeneous scalar attributes use one canonical JSON string per event.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

from coactivity.interchange import read_events, write_events
from coactivity.schema import Event, TimeQuality

time = "2025-04-01T12:00:00.000123Z"
events = [
    Event("e1", "unit-a", time, time, "sample", time_quality=TimeQuality("event", 1)),
    Event("e2", "unit-b", None, time, "receipt", parent_event_ids=("e1",)),
]
with TemporaryDirectory() as directory:
    for suffix in (".parquet", ".arrow"):
        path = Path(directory) / ("events" + suffix)
        write_events(events, path)
        assert read_events(path) == tuple(events)
```

These are full-fidelity local snapshots of already normalized records.
They include all attributes. The reader accepts one trusted regular file at
a time, with a default 64 MiB file limit, one million rows and a 256 MiB
decoded-data budget. Set `max_bytes`, `max_rows` and `max_decoded_bytes`
explicitly for larger inputs. It checks Parquet metadata before reading row
groups and checks each decoded batch before converting it to Python records.
The Arrow reader must decode an IPC batch to measure its size. These checks
cannot bound native decoder allocations or total Python memory. An `.arrow` file uses the Arrow IPC file format.
The writers replace the destination atomically with a private temporary
file. Keep the parent directory private as well.

The [DuckDB example](../examples/duckdb_events.py) also needs `duckdb`.
It registers the in-memory table, disables external access and binds the
event type as a parameter. Aggregation keeps namespaces separate.

## Review projections

`coactivity.exports.event_csv(events, columns=["event_id", "event_type"])`
emits a quoted presentation CSV. Choose columns explicitly. The allowlist
excludes attributes, fingerprints and raw source fields. Formula-like labels
receive an apostrophe prefix, including after leading whitespace.
Spreadsheet tools may change text on reimport. Use typed tables for replay.

Bind the two endpoints explicitly for every result. The graph has one
namespace and retains parallel results. Choose `directed=True` only if the
method defines a direction. Nested evidence travels as a canonical JSON
string in the `evidence_json` edge attribute. Its `event_ids` can be resolved
in the local source table. Only parse XML from trusted sources.

```python
from coactivity.exports import EvidenceEdge, evidence_graph, offline_html, write_graph

def inspect_pair(result, events, destination):
    edges = [EvidenceEdge("unit-a", "unit-b", result)]
    graph = evidence_graph(edges)
    assert graph.number_of_edges() == 1
    write_graph(edges, destination)  # .graphml or .gexf
    return offline_html(edges, events)
```

The HTML string contains a self-contained association graph, UTC timeline
and expandable evidence records. The graph groups parallel results by actor
pair. It shows up to 32 actors and 200 results. The timeline shows up to 200
events with usable clocks. Larger views switch to explicit summaries. Complete
event tables and edge records remain available, with unknown and batch clocks
listed separately. The report requires no scripts or external assets. It rejects missing
references, duplicate event keys and evidence that understates an event's
access tier. The report omits event attributes but includes the full evidence
record. Review null parameters, warnings and local labels before sharing.

## Manual queue

`coactivity.review` builds a request body in memory. It accepts public
evidence only. Missing event or provenance links, absent support, warnings
or contradictions route a record to `hold`. A `review` row requests a human
decision. Neither route grants approval.

```python
from coactivity.review import REVIEW_COLUMNS, ReviewRow, sheets_plan

def check_replay(result):
    row = ReviewRow.from_result(result)
    snapshot = [REVIEW_COLUMNS + ("human_decision",)]
    plan = sheets_plan([row, row], snapshot)
    assert plan["valueInputOption"] == "RAW"
    snapshot.append(row.cells() + ("pending",))
    assert sheets_plan([row], snapshot) is None
    return plan
```

A snapshot starts at A1 of the `Review` tab and covers its complete,
contiguous rows. Keep the following six machine fields in A–F. Leave G
onward to reviewers.

| Column | Field | Meaning |
| --- | --- | --- |
| A | review_id | Stable digest of namespace and immutable result ID |
| B | evidence_hash | Digest of the entire evidence revision |
| C | capability_id | Short method identifier |
| D | claim_ceiling | Strongest claim allowed by the result |
| E | event_count | Event support as a decimal string |
| F | route | review or hold |

Identical rows collapse before planning. A conflicting revision or duplicate
destination key stops the batch. A changed finding needs a new result ID
and fresh review. The body uses [Sheets values.batchUpdate](https://developers.google.com/workspace/sheets/api/reference/rest/v4/spreadsheets.values/batchUpdate)
with [RAW](https://developers.google.com/workspace/sheets/api/reference/rest/v4/ValueInputOption)
to preserve literal strings. The empty plan is `None`. Safe replay assumes
a single writer and a fresh snapshot. Concurrent writers, reordered rows
or a stale read can invalidate the selected range. After an uncertain outcome,
reconcile the destination before planning again.

The [inactive n8n example](../examples/n8n-review.json) contains one manual
trigger and two JavaScript Code nodes. Its fixture models a review, a hold and
a duplicate. The final node returns a mock batch and `approved: false`.
It has no external connector, credentials or automatic trigger. The Node
test executes the embedded code with a mock input and compares its plan
against Python. This check covers payloads and replay. An import into a live
n8n instance was outside the test.

## Extensions

Implement `Reader.read`, `Feature.compute`, `Rule.evaluate` or
`Exporter.export` from `coactivity.plugins` in trusted local code.
Declare a `PluginSpec` with a name, version, schema version, assumptions
and license. Supply the implementation explicitly. The package performs no
plugin discovery. A declaration documents assumptions and confers no access.
[The feature test](../tests/test_plugins.py) demonstrates a minimal implementation.
