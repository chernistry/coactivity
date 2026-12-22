"""Local, versioned transports for event records. Optional dependencies load on use."""

from __future__ import annotations

from collections.abc import Iterable
from contextlib import contextmanager
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from coactivity.provenance import canonical_json
from coactivity.schema import SCHEMA_VERSION, AccessTier, ContractError, Event


def _check_access(record, max_access: AccessTier) -> None:
    tiers = (
        AccessTier.PUBLIC,
        AccessTier.ENRICHED_PUBLIC,
        AccessTier.AUTHORIZED_FIRST_PARTY,
    )
    try:
        limit = AccessTier(max_access)
    except ValueError:
        raise ContractError("invalid_access_limit") from None
    if tiers.index(record.access_tier) > tiers.index(limit):
        raise ContractError("export_access_denied")


@contextmanager
def _private_output(path: Path):
    # Atomic replacement also avoids copying the old file's permissive mode.
    with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        try:
            yield temporary
            temporary.close()
            os.replace(temporary.name, path)
        except BaseException:
            temporary.close()
            Path(temporary.name).unlink(missing_ok=True)
            raise


def _arrow():
    try:
        import pyarrow as pa
    except ImportError:
        raise ImportError("Event tables require the optional pyarrow package") from None
    return pa


def _schema(pa):
    text = pa.string()
    instant = pa.timestamp("us", tz="UTC")
    identifiers = pa.list_(text)
    return pa.schema(
        [
            ("event_id", text),
            ("actor_id", text),
            ("event_time", instant),
            ("observed_time", instant),
            ("event_type", text),
            ("object_id", text),
            ("target_id", text),
            ("episode_id", text),
            ("layer", text),
            ("source_system", text),
            ("payload_fingerprint", text),
            ("attributes_json", text),
            ("provenance_id", text),
            ("time_quality", pa.struct([("kind", text), ("precision_ms", pa.int64())])),
            ("access_tier", text),
            ("namespace", text),
            ("object_ids", identifiers),
            ("parent_event_ids", identifiers),
            ("imported_time", instant),
            ("schema_version", text),
        ],
        metadata={b"coactivity.schema_version": SCHEMA_VERSION.encode()},
    )


def events_to_arrow(events: Iterable[Event], *, max_access=AccessTier.PUBLIC):
    """Return a PyArrow table with UTC clocks and lossless scalar attributes."""
    pa = _arrow()
    rows = []
    for event in events:
        _check_access(event, max_access)
        row = event.to_dict()
        for key in ("event_time", "observed_time", "imported_time"):
            row[key] = getattr(event, key)
        row["attributes_json"] = canonical_json(row.pop("attributes"))
        rows.append(row)
    try:
        return pa.Table.from_pylist(rows, schema=_schema(pa))
    except (ValueError, TypeError, OverflowError):
        raise ContractError("invalid_arrow_value") from None


def events_from_arrow(table, *, max_access=AccessTier.PUBLIC) -> tuple[Event, ...]:
    """Read the exact transport schema. Revalidate each row as an Event."""
    pa = _arrow()
    expected = _schema(pa)
    if (
        not isinstance(table, pa.Table)
        or not table.schema.equals(expected)
        or (table.schema.metadata or {}).get(b"coactivity.schema_version")
        != SCHEMA_VERSION.encode()
    ):
        raise ContractError("unsupported_arrow_schema")
    events = []
    try:
        for row in table.to_pylist():
            row["attributes"] = json.loads(row.pop("attributes_json"))
            event = Event.from_dict(row)
            _check_access(event, max_access)
            events.append(event)
    except ContractError:
        raise
    except (ValueError, TypeError, OverflowError):
        raise ContractError("invalid_arrow_row") from None
    return tuple(events)


def _format(path: Path) -> str:
    if path.suffix not in {".arrow", ".parquet"}:
        raise ContractError("expected_arrow_or_parquet")
    return path.suffix


def write_events(
    events: Iterable[Event], path, *, max_access=AccessTier.PUBLIC
) -> None:
    """Write an Arrow IPC file (.arrow) or a single Parquet file (.parquet)."""
    path = Path(path)
    format_name = _format(path)
    table = events_to_arrow(events, max_access=max_access)
    pa = _arrow()
    try:
        with _private_output(path) as stream:
            if format_name == ".parquet":
                import pyarrow.parquet as pq

                pq.write_table(table, stream)
            else:
                with pa.ipc.new_file(stream, table.schema) as writer:
                    writer.write_table(table)
    except (ValueError, OSError, OverflowError, pa.ArrowException):
        raise ContractError("event_write_failed") from None


def read_events(path, *, max_access=AccessTier.PUBLIC) -> tuple[Event, ...]:
    """Read one local file. No dataset discovery, partition inference or URI access."""
    path = Path(path)
    format_name = _format(path)
    pa = _arrow()
    try:
        with path.open("rb") as stream:
            if format_name == ".parquet":
                import pyarrow.parquet as pq

                table = pq.ParquetFile(stream).read()
            else:
                table = pa.ipc.open_file(stream).read_all()
    except (ValueError, OSError, OverflowError, pa.ArrowException):
        raise ContractError("event_read_failed") from None
    return events_from_arrow(table, max_access=max_access)
