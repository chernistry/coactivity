import json

import pandas as pd
import pytest

from coactivity.ingest import InputLimitError, from_pandas, normalize_events, read_csv, read_jsonl
from coactivity.schema import ContractError


def row(**changes):
    value = dict(event_id="e1", actor_id="a", event_time="2031-01-01T10:00:00Z",
                 observed_time="2031-01-01T10:00:01Z", event_type="step")
    value.update(changes)
    return value


def test_unsorted_duplicates_preserve_lineage():
    rows = [row(observed_time="2031-01-01T11:00:00Z", provenance_id="copy"), row(), row(event_id="e2", actor_id="b")]
    a = normalize_events(rows)
    b = normalize_events(reversed(rows))
    assert len(a.events) == 2 and len(a.duplicates) == 1
    assert a.events == b.events
    assert a.duplicates[0].observed_times == ("2031-01-01T10:00:01Z", "2031-01-01T11:00:00Z")
    assert a.duplicates[0].provenance_ids == ("copy", "local")


def test_conflicting_ids_quarantine_every_version():
    result = normalize_events([row(), row(actor_id="b"), row()])
    assert not result.events
    assert [item.code for item in result.rejected] == ["conflicting_event_id"]*3


def test_missing_and_batch_clocks_never_substituted():
    result = normalize_events([row(event_time=None, time_quality={"kind": "batch"})])
    assert result.events[0].event_time is None
    assert not result.events[0].usable_event_time
    assert "missing_event_time" in result.warnings


def test_stable_generated_ids_and_column_mapping():
    source = dict(who="a", when="2031-01-01T12:00:00+02:00", observed_time="2031-01-01T10:00:01Z")
    a = normalize_events([source], column_mapping={"actor_id": "who", "event_time": "when"})
    source["when"] = "2031-01-01T10:00:00Z"
    source["observed_time"] = "2031-01-01T11:00:00Z"
    b = normalize_events([source], column_mapping={"actor_id": "who", "event_time": "when"})
    assert a.events[0].event_id == b.events[0].event_id
    assert "generated_event_id_may_collapse_indistinguishable_rows" in a.warnings


def test_malformed_quarantine_redacts_values():
    result = normalize_events([row(actor_id="secret\nactor"), row(event_time="credential-like-private-input")])
    assert len(result.rejected) == 2
    assert "secret" not in repr(result) and "credential" not in repr(result)


def test_attributes_require_allowlist():
    source = row(attributes={"retry": 2, "extra": "drop"})
    result = normalize_events([source], attribute_allowlist=("retry",))
    assert dict(result.events[0].attributes) == {"retry": 2}


def test_jsonl_csv_and_malformed_rows(tmp_path):
    path = tmp_path / "events.jsonl"
    path.write_text(json.dumps(row())+'\n{"secret":\n'+json.dumps(row(event_id="e2"))+"\n")
    result = read_jsonl(path)
    assert len(result.events) == 2 and result.rejected[0].row_number == 2
    path = tmp_path / "events.csv"
    path.write_text("event_id,actor_id,event_time,observed_time,time_quality.kind\ne1,a,,2031-01-01T00:00:00Z,batch\n")
    assert read_csv(path).events[0].event_time is None
    path.write_text("event_id,event_id\ne1,e2\n")
    with pytest.raises(ContractError):
        read_csv(path)


def test_limits_symlinks_and_duplicate_keys(tmp_path):
    with pytest.raises(InputLimitError):
        normalize_events([row(), row()], max_rows=1)
    path = tmp_path / "events.jsonl"
    path.write_text('{"actor_id":"a","actor_id":"b"}\n')
    assert read_jsonl(path).rejected[0].code == "invalid_json_row"
    with pytest.raises(InputLimitError):
        read_jsonl(path, max_bytes=2)
    link = tmp_path / "alias.jsonl"
    link.symlink_to(path)
    with pytest.raises(ContractError):
        read_jsonl(link)


def test_pandas_adapter_discloses_losses():
    frame = pd.DataFrame({"service": [1.0, float("nan"), 0.0, 2.0]},
                         index=pd.date_range("2031-01-01", periods=4, freq="h", tz="UTC"))
    result = from_pandas(frame, observed_time="2031-01-02T00:00:00Z")
    assert len(result.events) == 2
    assert "binned_input_loses_event_multiplicity_and_order" in result.warnings
    frame.index = frame.index.tz_localize(None)
    with pytest.raises(ContractError):
        from_pandas(frame, observed_time="2031-01-02T00:00:00Z")


@pytest.mark.parametrize("bad", [False, 0, [], {}])
def test_invalid_explicit_event_id_does_not_generate(bad):
    result = normalize_events([row(event_id=bad)])
    assert not result.events and result.rejected[0].code == "invalid_event_id"


def test_nested_duplicates_short_csv_and_allowlist_generator(tmp_path):
    result = normalize_events([row(attributes='{"a":1,"a":2}')])
    assert not result.events
    result = normalize_events([row(attributes={"retry": 2})], attribute_allowlist=iter(["retry"]))
    assert result.events[0].attributes["retry"] == 2
    path = tmp_path / "short.csv"
    path.write_text("actor_id,observed_time\na\n")
    assert read_csv(path).rejected[0].code == "csv_column_count_mismatch"


def test_import_receipts_keep_per_observation_association():
    result = normalize_events([row(imported_time="2031-01-02T00:00:00Z", provenance_id="source1"),
                               row(imported_time="2031-01-03T00:00:00Z", provenance_id="source2")])
    lineage = result.duplicates[0]
    assert lineage.observation_receipts[1] == (2, "2031-01-01T10:00:01Z", "2031-01-03T00:00:00Z", "source2")
    assert len(lineage.imported_times) == 2


def test_generated_placeholder_cannot_conflict_with_parent():
    result = normalize_events([row(event_id=None, parent_event_ids=("pending", "generated", "generated_"))])
    assert len(result.events) == 1


def test_pandas_submicrosecond_and_complex_rejected():
    frame = pd.DataFrame({"a": [1+2j]}, index=pd.date_range("2031-01-01", periods=1, tz="UTC"))
    with pytest.raises(ContractError):
        from_pandas(frame, observed_time="2031-01-02T00:00:00Z")
    frame["a"] = 1
    frame.index = frame.index + pd.Timedelta(1, "ns")
    with pytest.raises(ContractError):
        from_pandas(frame, observed_time="2031-01-02T00:00:00Z")
