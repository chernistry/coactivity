"""Local, versioned transports for event records. Optional dependencies load on use."""

from __future__ import annotations

from collections.abc import Iterable
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import stat
from tempfile import NamedTemporaryFile

from coactivity.ingest import InputLimitError, _unique_object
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
    import re
    import sys

    message = "Event tables require Python 3.10+ and PyArrow 23.0.1+"
    if sys.version_info < (3, 10):
        raise ImportError(message)
    try:
        import pyarrow as pa
    except ImportError:
        raise ImportError(message) from None
    version = re.fullmatch(r"([0-9]+)[.]([0-9]+)[.]([0-9]+)", pa.__version__)
    if not version or tuple(map(int, version.groups())) < (23, 0, 1):
        raise ImportError(message)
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


def _check_schema(schema, pa):
    if (
        not schema.equals(_schema(pa))
        or (schema.metadata or {}).get(b"coactivity.schema_version")
        != SCHEMA_VERSION.encode()
    ):
        raise ContractError("unsupported_arrow_schema")


def _limits(*limits):
    if any(type(value) is not int or value < 1 for value in limits):
        raise ContractError("invalid_event_read_limit")


def _decode(batches, max_access, max_rows, max_decoded_bytes):
    events = []
    decoded = 0
    try:
        for batch in batches:
            if len(events) + batch.num_rows > max_rows:
                raise InputLimitError("input_row_limit_exceeded")
            decoded += batch.nbytes
            if decoded > max_decoded_bytes:
                raise InputLimitError("decoded_byte_limit_exceeded")
            for row in batch.to_pylist():
                row["attributes"] = json.loads(
                    row.pop("attributes_json"), object_pairs_hook=_unique_object
                )
                event = Event.from_dict(row)
                _check_access(event, max_access)
                events.append(event)
    except ContractError:
        raise
    except (ValueError, TypeError, OverflowError, RecursionError):
        raise ContractError("invalid_arrow_row") from None
    return tuple(events)


def events_from_arrow(
    table,
    *,
    max_access=AccessTier.PUBLIC,
    max_rows=1_000_000,
    max_decoded_bytes=256 * 1024 * 1024,
) -> tuple[Event, ...]:
    """Read the exact transport schema. Revalidate each row as an Event."""
    _limits(max_rows, max_decoded_bytes)
    pa = _arrow()
    if not isinstance(table, pa.Table):
        raise ContractError("unsupported_arrow_schema")
    _check_schema(table.schema, pa)
    if table.num_rows > max_rows:
        raise InputLimitError("input_row_limit_exceeded")
    return _decode(
        table.to_batches(max_chunksize=4096), max_access, max_rows, max_decoded_bytes
    )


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


def _regular_file(name, flags):
    return os.open(
        name, flags | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    )


def read_events(
    path,
    *,
    max_access=AccessTier.PUBLIC,
    max_bytes=64 * 1024 * 1024,
    max_rows=1_000_000,
    max_decoded_bytes=256 * 1024 * 1024,
) -> tuple[Event, ...]:
    """Read one trusted local file, checking each decoded batch before row conversion."""
    _limits(max_bytes, max_rows, max_decoded_bytes)
    pa = _arrow()
    try:
        location = os.fspath(path)
        path = Path(location)
        if (
            location.startswith(("//", "\\"))
            or (not path.drive and re.match(r"^[A-Za-z][A-Za-z0-9+.-]*:", location))
            or path.is_symlink()
            or not path.is_file()
        ):
            raise ContractError("input_must_be_regular_file")
        format_name = _format(path)
        with open(path, "rb", opener=_regular_file) as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode):
                raise ContractError("input_must_be_regular_file")
            if info.st_size > max_bytes:
                raise InputLimitError("input_byte_limit_exceeded")
            if format_name == ".parquet":
                import pyarrow.parquet as pq

                reader = pq.ParquetFile(stream)
                _check_schema(reader.schema_arrow, pa)
                meta = reader.metadata
                if meta.num_rows > max_rows:
                    raise InputLimitError("input_row_limit_exceeded")
                if (
                    sum(
                        meta.row_group(i).total_byte_size
                        for i in range(meta.num_row_groups)
                    )
                    > max_decoded_bytes
                ):
                    raise InputLimitError("decoded_byte_limit_exceeded")
                batches = reader.iter_batches(batch_size=4096, use_threads=False)
            else:
                reader = pa.ipc.open_file(stream)
                _check_schema(reader.schema, pa)
                batches = (
                    reader.get_batch(i) for i in range(reader.num_record_batches)
                )
            return _decode(batches, max_access, max_rows, max_decoded_bytes)
    except ContractError:
        raise
    except (TypeError, ValueError, OSError, OverflowError, pa.ArrowException):
        raise ContractError("event_read_failed") from None
