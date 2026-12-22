"""Bounded offline normalization with redacted quarantine and dedup lineage."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import io
import json
from pathlib import Path
from typing import Iterable, Optional

from coactivity.provenance import canonical_json, stable_id
from coactivity.schema import ContractError, Event, Record, TimeQuality


_MAPPING_TARGETS = frozenset(Event.__dataclass_fields__) | {
    "time_quality.kind", "time_quality.precision_ms",
}


class InputLimitError(ContractError):
    pass


@dataclass(frozen=True)
class RowDiagnostic(Record):
    row_number: int
    code: str


@dataclass(frozen=True)
class DuplicateObservation(Record):
    event_id: str
    namespace: str
    row_numbers: tuple[int, ...]
    observed_times: tuple[str, ...]
    provenance_ids: tuple[str, ...]
    imported_times: tuple[str, ...] = ()
    observation_receipts: tuple[tuple, ...] = ()


@dataclass(frozen=True)
class IngestResult(Record):
    events: tuple[Event, ...]
    rejected: tuple[RowDiagnostic, ...]
    duplicates: tuple[DuplicateObservation, ...]
    warnings: tuple[str, ...]
    input_rows: int


def _semantic(event: Event) -> dict:
    data = event.to_dict()
    for field in ("observed_time", "imported_time", "provenance_id"):
        data.pop(field)
    return data


def _row_event(row, column_mapping, attribute_allowlist):
    if not isinstance(row, Mapping):
        raise ContractError("row_must_be_mapping")
    mapped = dict(row)
    for canonical, source in column_mapping.items():
        if source not in row:
            raise ContractError("missing_mapped_source")
        if canonical != source and canonical in row and row[canonical] != row[source]:
            raise ContractError("conflicting_mapped_values")
        mapped[canonical] = row[source]
    fields = set(Event.__dataclass_fields__)
    data = {key: value for key, value in mapped.items() if key in fields}
    # Empty optional CSV cells are missing values, not literal empty IDs.
    for key in ("object_id", "target_id", "episode_id", "payload_fingerprint", "event_time", "imported_time"):
        if data.get(key) == "":
            data[key] = None
    warnings = set()
    for key in ("attributes", "object_ids", "parent_event_ids", "time_quality"):
        if key in data and isinstance(data[key], str):
            if not data[key]:
                data.pop(key)
                continue
            try:
                data[key] = json.loads(data[key], object_pairs_hook=_unique_object)
            except (ValueError, RecursionError):
                raise ContractError("invalid_nested_json") from None
    attrs = data.get("attributes", {})
    if not isinstance(attrs, Mapping):
        raise ContractError("attributes_must_be_mapping")
    data["attributes"] = {key: value for key, value in attrs.items() if key in attribute_allowlist}
    if set(attrs) - set(data["attributes"]):
        warnings.add("attributes_dropped_by_allowlist")
    quality = data.get("time_quality")
    kind = mapped.get("time_quality.kind")
    precision = mapped.get("time_quality.precision_ms")
    if precision in (None, ""):
        precision = None
    elif isinstance(precision, str):
        try:
            precision = int(precision)
        except ValueError:
            raise ContractError("invalid_time_precision") from None
    if quality is None:
        if kind is None or kind == "":
            kind = "event" if data.get("event_time") else "unknown"
        quality = TimeQuality(kind, precision)
    elif kind not in (None, "") or precision is not None:
        # A dotted source cannot silently override or be ignored by a nested clock.
        if isinstance(quality, Mapping):
            quality = TimeQuality(**quality)
        if not isinstance(quality, TimeQuality):
            raise ContractError("invalid_time_quality")
        if ((kind not in (None, "") and kind != quality.kind)
                or (precision is not None and precision != quality.precision_ms)):
            raise ContractError("conflicting_mapped_values")
    data["time_quality"] = quality
    data.setdefault("event_time", None)
    data.setdefault("event_type", "event")
    identifier = data.get("event_id")
    generated = identifier is None or identifier == ""
    if generated:
        placeholder = "generated"
        parents = data.get("parent_event_ids", ())
        while isinstance(parents, (list, tuple)) and placeholder in parents:
            placeholder += "_"
        data["event_id"] = placeholder
    event = Event.from_dict(data)
    if generated:
        identity = _semantic(event)
        identity.pop("event_id")
        if event.event_time is None:
            identity["observed_time"] = event.to_dict()["observed_time"]
            warnings.add("generated_id_uses_observation_time")
        data["event_id"] = stable_id("event", identity)
        event = Event.from_dict(data)
        warnings.add("generated_event_id_may_collapse_indistinguishable_rows")
    return event, warnings


def normalize_events(rows: Iterable[Mapping], *, column_mapping: Optional[Mapping[str, str]] = None,
                     attribute_allowlist=(), max_rows: int = 1_000_000) -> IngestResult:
    """Normalize raw mappings. `column_mapping` maps canonical to input names.

    Duplicate IDs with different event semantics quarantine every conflicting
    row. Exact repetitions retain their observation receipts, not extra support.
    Quarantine stores row numbers and error codes, never source cell contents.
    """
    if type(max_rows) is not int or max_rows < 1:
        raise ContractError("invalid_max_rows")
    if column_mapping is not None and not isinstance(column_mapping, Mapping):
        raise ContractError("invalid_column_mapping")
    column_mapping = {} if column_mapping is None else dict(column_mapping)
    if any(
        not isinstance(target, str) or target not in _MAPPING_TARGETS
        or not isinstance(source, str) or not source.strip()
        for target, source in column_mapping.items()
    ):
        raise ContractError("invalid_column_mapping")
    if isinstance(attribute_allowlist, (str, bytes, Mapping)):
        raise ContractError("invalid_attribute_allowlist")
    try:
        attribute_allowlist = tuple(attribute_allowlist)
    except TypeError:
        raise ContractError("invalid_attribute_allowlist") from None
    if not all(isinstance(key, str) for key in attribute_allowlist):
        raise ContractError("invalid_attribute_allowlist")
    groups, rejected, warnings = defaultdict(list), [], set()
    input_rows = 0
    for number, row in enumerate(rows, 1):
        input_rows = number
        if number > max_rows:
            raise InputLimitError("input_row_limit_exceeded")
        if isinstance(row, RowDiagnostic):
            rejected.append(RowDiagnostic(number, row.code))
            continue
        try:
            event, notices = _row_event(row, column_mapping, attribute_allowlist)
        except (ContractError, TypeError, ValueError, OverflowError, RecursionError) as error:
            code = str(error) if isinstance(error, ContractError) else "invalid_row"
            rejected.append(RowDiagnostic(number, code))
            continue
        warnings.update(notices)
        groups[(event.namespace, event.event_id)].append((number, event))
    events, duplicates = [], []
    for key, group in sorted(groups.items()):
        semantics = {canonical_json(_semantic(event)) for _, event in group}
        if len(semantics) != 1:
            rejected.extend(RowDiagnostic(number, "conflicting_event_id") for number, _ in group)
            continue
        chosen = min((event for _, event in group), key=lambda event: (
            event.observed_time, event.imported_time or datetime.min.replace(tzinfo=timezone.utc), event.provenance_id))
        events.append(chosen)
        if len(group) > 1:
            duplicates.append(DuplicateObservation(
                key[1], key[0], tuple(number for number, _ in group),
                tuple(sorted({event.to_dict()["observed_time"] for _, event in group})),
                tuple(sorted({event.provenance_id for _, event in group})),
                tuple(sorted({event.to_dict()["imported_time"] for _, event in group if event.imported_time is not None})),
                tuple((number, event.to_dict()["observed_time"], event.to_dict()["imported_time"], event.provenance_id) for number, event in group)))
    events.sort(key=lambda event: (event.namespace, event.event_time or datetime.max.replace(tzinfo=timezone.utc), event.event_id))
    if rejected:
        warnings.add("rejected_rows")
    if duplicates:
        warnings.add("duplicate_observations")
    if any(event.event_time is None for event in events):
        warnings.add("missing_event_time")
    if any(event.time_quality.kind == "batch" for event in events):
        warnings.add("batch_timestamps_excluded_from_temporal_inference")
    if any(event.time_quality.kind == "inferred" for event in events):
        warnings.add("inferred_event_times")
    return IngestResult(tuple(events), tuple(sorted(rejected, key=lambda item: item.row_number)),
                        tuple(duplicates), tuple(sorted(warnings)), input_rows)


def _read_text(path, max_bytes):
    if type(max_bytes) is not int or max_bytes < 1:
        raise ContractError("invalid_max_bytes")
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ContractError("input_must_be_regular_file")
    with path.open("rb") as source:
        payload = source.read(max_bytes + 1)
    if len(payload) > max_bytes:
        raise InputLimitError("input_byte_limit_exceeded")
    try:
        return payload.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise ContractError("input_requires_utf8") from None


def read_csv(path, *, max_bytes=64 * 1024 * 1024, **kwargs) -> IngestResult:
    text = _read_text(path, max_bytes)
    reader = csv.DictReader(io.StringIO(text, newline=""), strict=True)

    def rows():
        for row in reader:
            if None in row or None in row.values():
                yield RowDiagnostic(0, "csv_column_count_mismatch")
            else:
                yield row

    try:
        headers = reader.fieldnames
        if not headers or any(not h.strip() for h in headers) or len(headers) != len(set(headers)):
            raise ContractError("missing_or_duplicate_csv_headers")
        return normalize_events(rows(), **kwargs)
    except csv.Error:
        # The parser may have consumed later records. Reject the entire file.
        raise ContractError("invalid_csv") from None


def _unique_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ContractError("duplicate_json_key")
    return result


def read_jsonl(path, *, max_bytes=64 * 1024 * 1024, **kwargs) -> IngestResult:
    text = _read_text(path, max_bytes)

    def rows():
        # JSON Lines uses LF, possibly preceded by CR. Other Unicode line
        # separators are legal string content and must reach the JSON parser.
        for line in io.StringIO(text, newline="\n"):
            try:
                yield json.loads(line, object_pairs_hook=_unique_object)
            except (ValueError, RecursionError):
                yield RowDiagnostic(0, "invalid_json_row")
    return normalize_events(rows(), **kwargs)


def from_pandas(frame, *, observed_time, namespace="local") -> IngestResult:
    """Loss-aware wide-bin adapter. Nonzero observed values become events.

    This cannot reconstruct within-bin order, repeated actions or exposure.
    NaN bins remain absent, never explicit inactivity. The caller supplies the
    observation clock and must already have a timezone-aware index.
    """
    import numpy as np
    import pandas as pd
    if not isinstance(frame, pd.DataFrame) or not isinstance(frame.index, pd.DatetimeIndex):
        raise ContractError("expected_datetime_dataframe")
    if frame.index.tz is None or not frame.index.is_unique or not frame.columns.is_unique or frame.index.hasnans:
        raise ContractError("adapter_requires_aware_unique_axes")
    if any(pd.api.types.is_complex_dtype(dtype) for dtype in frame.dtypes):
        raise ContractError("adapter_rejects_complex_values")
    if any(timestamp.nanosecond != 0 for timestamp in frame.index):
        raise ContractError("adapter_requires_microsecond_precision")
    if any(not isinstance(label, str) or not label for label in frame.columns):
        raise ContractError("adapter_requires_string_labels")
    try:
        values = frame.to_numpy(dtype=float)
    except (TypeError, ValueError):
        raise ContractError("adapter_requires_numeric_values") from None
    if np.isinf(values).any():
        raise ContractError("adapter_rejects_infinity")
    rows = []
    for i, j in zip(*np.where(np.isfinite(values) & (values != 0))):
        rows.append(dict(actor_id=frame.columns[j], event_time=frame.index[i].to_pydatetime(),
                         observed_time=observed_time, event_type="active_bin", namespace=namespace,
                         attributes={"bin_value": float(values[i, j])}))
    result = normalize_events(rows, attribute_allowlist=("bin_value",))
    return IngestResult(result.events, result.rejected, result.duplicates,
                        tuple(sorted(set(result.warnings) | {"binned_input_loses_event_multiplicity_and_order", "adapter_missingness_requires_original_frame"})), result.input_rows)
