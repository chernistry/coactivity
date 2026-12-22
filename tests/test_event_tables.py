from __future__ import annotations

from dataclasses import replace
import os
import stat

import pytest

from coactivity.interchange import (
    events_from_arrow,
    events_to_arrow,
    read_events,
    write_events,
)
from coactivity.schema import AccessTier, ContractError, Event, TimeQuality

pa = pytest.importorskip("pyarrow")


@pytest.fixture
def batch():
    when = "2025-03-31T00:01:02.000123+03:00"
    return (
        Event(
            "a",
            "unit-a",
            when,
            when,
            "sample",
            object_id="rack",
            object_ids=("x", "y"),
            target_id="unit-b",
            episode_id="run",
            provenance_id="sensor-1",
            imported_time=when,
            attributes={
                "temperature": 2.5,
                "count": 42,
                "new": True,
                "tag": "λ",
                "gap": None,
            },
            time_quality=TimeQuality("event", 1),
        ),
        Event("b", "unit-b", None, when, "receive", parent_event_ids=("a",)),
    )


@pytest.mark.parametrize("suffix", [".parquet", ".arrow"])
def test_file_round_trip_including_empty(tmp_path, batch, suffix):
    path = tmp_path / ("events" + suffix)
    path.write_bytes(b"old")
    path.chmod(0o644)
    write_events(batch, path)
    if os.name == "posix":
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert read_events(path) == batch
    write_events([], path)
    assert read_events(path) == ()


def test_table_types_and_schema(batch):
    table = events_to_arrow(batch)
    assert table.schema.field("event_time").type == pa.timestamp("us", tz="UTC")
    assert table.column("event_time").to_pylist()[0].microsecond == 123
    assert events_from_arrow(table) == batch
    for changed in (table.replace_schema_metadata(None), table.drop(["namespace"])):
        with pytest.raises(ContractError, match="unsupported_arrow_schema"):
            events_from_arrow(changed)


def test_no_silent_tier_downgrade(tmp_path, batch):
    path = tmp_path / "events.parquet"
    high = AccessTier.AUTHORIZED_FIRST_PARTY
    restricted = replace(batch[0], access_tier=high, namespace="first_party")
    with pytest.raises(ContractError, match="access_denied"):
        write_events([*batch, restricted], path)
    assert not path.exists()
    write_events([restricted], path, max_access=high)
    with pytest.raises(ContractError, match="access_denied"):
        read_events(path)
    assert read_events(path, max_access=high) == (restricted,)


def test_error_omits_filename_and_values(tmp_path, batch):
    path = tmp_path / "secret.arrow"
    path.write_bytes(b"invalid secret data")
    with pytest.raises(ContractError, match="^event_read_failed$"):
        read_events(path)
    with pytest.raises(ContractError, match="^expected_arrow_or_parquet$"):
        write_events(batch, path.with_suffix(".unknown"))


def test_parameterized_duckdb_example(batch):
    pytest.importorskip("duckdb")
    from examples.duckdb_events import counts_by_actor

    assert counts_by_actor(batch, "sample") == [("local", "unit-a", 1)]
    assert counts_by_actor(batch, "sample' OR 1=1 --") == []


@pytest.mark.parametrize("suffix", [".arrow", ".parquet"])
def test_reader_rejects_symlinks_and_oversized_inputs(tmp_path, batch, suffix):
    from coactivity.ingest import InputLimitError

    path = tmp_path / ("data" + suffix)
    write_events(batch, path)
    with pytest.raises(InputLimitError, match="input_byte_limit_exceeded"):
        read_events(path, max_bytes=path.stat().st_size - 1)
    with pytest.raises(InputLimitError, match="row_limit"):
        read_events(path, max_rows=1)
    with pytest.raises(InputLimitError, match="decoded_byte_limit"):
        read_events(path, max_decoded_bytes=1)
    with pytest.raises(ContractError, match="invalid_event_read_limit"):
        read_events(path, max_bytes=True)
    with pytest.raises(ContractError, match="regular_file"):
        read_events(path.as_uri())
    with pytest.raises(ContractError, match="regular_file"):
        read_events(tmp_path)
    link = tmp_path / ("link" + suffix)
    link.symlink_to(path)
    with pytest.raises(ContractError, match="regular_file"):
        read_events(link)


def test_cumulative_ipc_limits_across_record_batches(tmp_path, batch):
    table = events_to_arrow(batch)
    path = tmp_path / "two.arrow"
    with pa.ipc.new_file(str(path), table.schema) as writer:
        writer.write_table(table, max_chunksize=1)
    with pytest.raises(ContractError, match="row_limit"):
        read_events(path, max_rows=1)
    with pytest.raises(ContractError, match="decoded_byte_limit"):
        read_events(path, max_decoded_bytes=table.nbytes - 1)
    assert read_events(path, max_rows=2) == batch


def test_arrow_duplicate_attribute_keys_and_table_limit(batch):
    table = events_to_arrow(batch)
    with pytest.raises(ContractError, match="row_limit"):
        events_from_arrow(table, max_rows=1)
    position = table.schema.get_field_index("attributes_json")
    malformed = table.set_column(
        position, "attributes_json", pa.array(['{"k":1,"k":2}', "{}"])
    )
    with pytest.raises(ContractError, match="^duplicate_json_key$"):
        events_from_arrow(malformed)
