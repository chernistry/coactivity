# Offline event ingestion

`normalize_events(rows)` accepts unsorted mappings. `read_csv(path)` and
`read_jsonl(path)` use the same normalizer. Optional `column_mapping` maps
canonical field names to source column names. Dotted CSV columns
`time_quality.kind` and `time_quality.precision_ms` are supported; multiple
objects and parent links use JSON arrays in CSV cells.

Mapping targets must be Event fields or the two dotted clock fields above.
An unknown target or blank source name raises `invalid_column_mapping` before
normalization. Each explicit source must exist in every input row. A missing
source quarantines that row with `missing_mapped_source`, even when a canonical
field or default exists. When both names are present, their input values must
agree before conversion. Disagreement yields `conflicting_mapped_values` in
either direction, including any attempt to replace a restricted `access_tier`
with `public`. A supplied dotted clock must also agree with nested time quality.

Observation time is required. Event time remains nullable. No clock is silently
substituted for event time. Event IDs should come from the producer; generated
IDs are deterministic but identical records can represent distinct unknown
actions, so generated IDs carry a warning. Missing event times make generated
IDs observation-sensitive.

All copies of a conflicting event ID are quarantined. Exact duplicates retain
observation times and source receipt references, and contribute one event.
The result contains accepted immutable events, duplicate lineage and rejected
row numbers/error codes. It never prints rejected cell contents. Attributes
are dropped unless named in `attribute_allowlist`.

File readers default to a 64 MiB byte limit and a million input rows. Limits
fail explicitly; they never return a silently truncated candidate sample.
Only UTF-8 regular files are read. Symlink input and duplicate CSV/JSON keys
are rejected. A strict CSV parser error in a header or record raises the
redacted `invalid_csv` error for the whole file. After broken quoting, later
record boundaries may be unreliable. A syntactically valid record with the
wrong column count is quarantined individually as `csv_column_count_mismatch`.
JSONL accepts LF and CRLF line endings and a final record without a newline.
U+0085, U+2028 and U+2029 inside JSON strings remain part of the value.
The original source file and row mapping should remain local.

`from_pandas(frame, observed_time=...)` is a loss-aware bridge for aware,
uniquely indexed wide numeric frames. Active bins become events. It cannot
recover repeated actions, within-bin order or missing coverage and says so.
Keep the original frame for those observation policies and legacy inference.

This is an additive interface; existing `TemporalAnalyzer` data preparation
and numerical defaults are unchanged. Rollback removes the new normalizer
without altering the time-series engine.
