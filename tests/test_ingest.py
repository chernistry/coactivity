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


@pytest.mark.parametrize("mapping", [
    {"access_teir": "level"}, {"time_quality.unit": "clock"}, {"actor_id": " "},
    {"actor_id": None}, {3: "name"},
])
def test_invalid_mapping_fails_before_reading_rows(mapping):
    with pytest.raises(ContractError, match="^invalid_column_mapping$"):
        normalize_events([], column_mapping=mapping)


def test_explicit_source_never_falls_back_to_a_canonical_field_or_default():
    result = normalize_events(
        [row(), row(access_tier="authorized_first_party"), row(level="authorized_first_party")],
        column_mapping={"access_tier": "level"},
    )
    assert [(x.row_number, x.code) for x in result.rejected] == [
        (1, "missing_mapped_source"), (2, "missing_mapped_source"),
    ]
    assert len(result.events) == 1
    assert result.events[0].access_tier == "authorized_first_party"


@pytest.mark.parametrize("canonical, alias", [
    ("authorized_first_party", "public"),
    ("public", "authorized_first_party"),
    ("enriched_public", "public"),
])
def test_access_disagreement_is_quarantined_regardless_of_direction(canonical, alias):
    result = normalize_events(
        [row(access_tier=canonical, level=alias)], column_mapping={"access_tier": "level"}
    )
    assert not result.events
    assert result.rejected[0].code == "conflicting_mapped_values"
    assert "public" not in repr(result) and "authorized_first_party" not in repr(result)


def test_matching_aliases_are_allowed_and_other_conflicts_are_redacted():
    result = normalize_events(
        [row(name="a"), row(event_id="e2", name="unreported-value")],
        column_mapping={"actor_id": "name", "event_id": "event_id"},
    )
    assert [e.event_id for e in result.events] == ["e1"]
    assert result.rejected[0].code == "conflicting_mapped_values"
    assert "unreported-value" not in repr(result)


def test_dotted_clock_mapping_cannot_override_nested_quality():
    quality = {"kind": "batch", "precision_ms": 1000}
    result = normalize_events(
        [row(time_quality=quality, clock="batch", tick="1000"),
         row(time_quality=quality, clock="event", tick="1000"),
         row(time_quality=quality, clock="batch", tick="1"),
         row(event_id="e2", clock="event", tick="2000")],
        column_mapping={"time_quality.kind": "clock", "time_quality.precision_ms": "tick"},
    )
    assert [e.time_quality.precision_ms for e in result.events] == [1000, 2000]
    assert not result.events[0].usable_event_time
    assert result.events[1].usable_event_time
    assert [d.code for d in result.rejected] == ["conflicting_mapped_values"] * 2


@pytest.mark.parametrize("malformed", [
    '"unreported-value"suffix,observed_time\n',
    'actor_id,observed_time\na,2031-01-01T10:00:01Z\n"unreported-value"suffix,x\n',
    'actor_id,observed_time\na,2031-01-01T10:00:01Z\n"unreported-value,x\n',
])
def test_csv_parser_errors_in_header_or_body_abort_the_entire_file(tmp_path, malformed):
    path = tmp_path / "malformed.csv"
    path.write_text(malformed + "b,2031-01-01T10:00:01Z\n", encoding="utf-8")
    with pytest.raises(ContractError, match="^invalid_csv$") as caught:
        read_csv(path)
    assert caught.value.__suppress_context__


def test_strict_csv_preserves_quoted_newlines_and_quarantines_width_errors(tmp_path):
    path = tmp_path / "quoted.csv"
    path.write_text(
        'actor_id,observed_time,note\na,2031-01-01T10:00:01Z,"first\nsecond"\n'
        'b,2031-01-01T10:00:01Z\nc,2031-01-01T10:00:01Z,ok\n', encoding="utf-8"
    )
    result = read_csv(path)
    assert result.input_rows == 3
    assert {e.actor_id for e in result.events} == {"a", "c"}
    assert [(d.row_number, d.code) for d in result.rejected] == [(2, "csv_column_count_mismatch")]


@pytest.mark.parametrize("separator", ["\u2028", "\u2029", "\u0085"])
def test_jsonl_uses_lf_without_splitting_legal_unicode(tmp_path, separator):
    path = tmp_path / "lines.jsonl"
    actor = "one" + separator + "two"
    first = json.dumps(row(actor_id=actor), ensure_ascii=False)
    last = json.dumps(row(event_id="e2", actor_id="last"))
    path.write_bytes((first + "\r\n{bad}\n" + last).encode("utf-8"))
    result = read_jsonl(path)
    assert result.input_rows == 3
    assert [e.actor_id for e in result.events] == [actor, "last"]
    assert [(d.row_number, d.code) for d in result.rejected] == [(2, "invalid_json_row")]
