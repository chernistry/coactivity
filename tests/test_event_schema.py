"""Independent schema invariants and replay receipts."""
from dataclasses import replace
from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from coactivity.provenance import content_hash, make_record, validate_dag, verify_record
from coactivity.schema import (
    ContractError, Event, EvidenceResult, NullModel, ObjectRelation,
    SearchContext, Support, TimeQuality, utc_timestamp,
)


def event(**changes):
    data = dict(event_id="e1", actor_id="service-a", event_time="2031-02-01T10:00:00Z",
                observed_time="2031-02-01T10:00:01Z", event_type="acknowledge",
                time_quality=TimeQuality("event"))
    data.update(changes)
    return Event(**data)


def evidence(**changes):
    data = dict(result_id="r1", capability_id="CAP-ORDER", candidate_id="pair1",
                claim_ceiling="alignment", support=Support(episodes=3, actors=2, events=6),
                null_model=NullModel("fair_order", preserves=("episode_membership",), assumptions=("independent_fair_signs",)),
                search_context=SearchContext(correction="by"), created_at="2031-02-01T12:00:00Z",
                software_version="0.2.0", estimate=1.0, p_value=0.25)
    data.update(changes)
    return EvidenceResult(**data)


def test_event_roundtrip_and_utc_offset():
    a = event(event_time="2031-02-01T12:00:00+02:00", object_ids=("b", "a", "b"), object_id="c")
    assert a.to_dict()["event_time"] == "2031-02-01T10:00:00Z"
    assert a.objects == ("a", "b", "c")
    assert Event.from_dict(a.to_dict()) == a


def test_no_substitution_and_immutable_owned_attributes():
    attrs = {"retry": 2}
    a = event(event_time=None, time_quality=TimeQuality("batch"), attributes=attrs)
    attrs["retry"] = 3
    assert a.event_time is None and not a.usable_event_time
    assert a.attributes["retry"] == 2
    with pytest.raises(TypeError):
        a.attributes["retry"] = 4


@pytest.mark.parametrize("bad", ["2031-02-01T10:00:00", "secret-invalid-timestamp", 123, float("nan")])
def test_bad_clock_redacted(bad):
    with pytest.raises(ContractError) as error:
        event(event_time=bad)
    assert "secret" not in str(error.value)


def test_submicrosecond_timestamps_rejected_explicitly():
    import pandas as pd
    for value in ("2031-02-01T10:00:00.000000999Z", "2031-02-01T10:00:00,000000999Z", pd.Timestamp("2031-02-01T10:00:00.000000999Z")):
        with pytest.raises(ContractError, match="microsecond"):
            event(event_time=value)


@pytest.mark.parametrize("label", ["  ", "\ud800", "\uffff", "\ufdef"])
def test_invalid_export_labels_are_quarantined_at_schema(label):
    with pytest.raises(ContractError):
        event(actor_id=label)


def test_dst_gap_and_repeated_hour():
    with pytest.raises(ContractError):
        utc_timestamp(datetime(2031, 3, 9, 2, 30, tzinfo=ZoneInfo("America/New_York")))
    a = utc_timestamp("2031-11-02T01:30:00-04:00")
    b = utc_timestamp("2031-11-02T01:30:00-05:00")
    assert (b-a).total_seconds() == 3600


@pytest.mark.parametrize("kwargs", [
    {"event_time": None}, {"time_quality": {"kind": "invalid"}},
    {"attributes": {"nested": {}}}, {"attributes": {"bad": float("inf")}},
    {"parent_event_ids": ("e1",)}, {"access_tier": "unspecified"},
    {"schema_version": "v999"}, {"object_ids": "not-a-list"},
])
def test_event_contract_rejections(kwargs):
    with pytest.raises(ContractError):
        event(**kwargs)


def test_relation_interval_and_access():
    relation = ObjectRelation("r", "event", "e1", "uses", "object", "o1", "p1")
    assert relation.to_dict()["access_tier"] == "public"
    with pytest.raises(ContractError):
        replace(relation, valid_from="2031-01-02T00:00:00Z", valid_to="2031-01-01T00:00:00Z")


def test_result_roundtrip_null_and_claims():
    result = evidence()
    assert EvidenceResult.from_dict(result.to_dict()) == result
    for change in (
        {"null_model": NullModel("unspecified")},
        {"p_value": None, "q_value": 0.1},
        {"claim_ceiling": "common_management_candidate"},
        {"claim_ceiling": "responsibility"},
        {"claim_ceiling": "coordination_supported"},
        {"p_value": float("nan")},
    ):
        with pytest.raises(ContractError):
            evidence(**change)


def test_monte_carlo_receipt_checks_add_one():
    null = NullModel("permutation", {"draws": 400, "exceedances": 0}, ("membership",), ("exchangeability",))
    result = evidence(null_model=null, p_value=1/401, deterministic_seed=8)
    assert result.p_value > 0
    with pytest.raises(ContractError):
        replace(result, p_value=0)
    with pytest.raises(ContractError):
        replace(result, deterministic_seed=None)


def test_search_context_is_explicit():
    with pytest.raises(ContractError):
        SearchContext(discovery_or_confirmation="confirmation")
    assert SearchContext(discovery_or_confirmation="confirmation", correction="by")
    with pytest.raises(ContractError):
        SearchContext(windows_tested=(float("inf"),))
    for bad in (True, 1, {}, ("train",)):
        with pytest.raises(ContractError):
            SearchContext(discovery_or_confirmation="confirmation", held_out_partition=bad)
    with pytest.raises(ContractError):
        SearchContext(features_tested="order")
    with pytest.raises(ContractError):
        NullModel("bad", parameters=("draws",))
    with pytest.raises(ContractError):
        NullModel("bad", preserves="membership")
    with pytest.raises(ContractError):
        evidence(event_ids="event")
    with pytest.raises(ContractError):
        evidence(schema_version="v999")


def test_provenance_roundtrip_and_changed_fact():
    inp = [event().to_dict()]
    root = make_record("normalize", {"version": 1}, [], inp)
    output = {"count": 1}
    child = make_record("count", {}, [inp], output, parents=(root.provenance_id,))
    assert validate_dag((child, root)) == (root, child)
    assert verify_record(child, parameters={}, inputs=[inp], output=output)
    assert not verify_record(child, parameters={}, inputs=[inp], output={"count": 2})
    assert not verify_record(replace(child, operation="another"), parameters={}, inputs=[inp], output=output)
    assert content_hash({"b": 1, "a": 2}) == content_hash({"a": 2, "b": 1})
    with pytest.raises(ContractError):
        validate_dag((child,))
    with pytest.raises(ContractError):
        validate_dag((root, root))


@pytest.mark.parametrize("tier", ["public", "enriched_public"])
def test_first_party_namespace_requires_protected_tier_across_records(tier):
    relation = ObjectRelation("r", "event", "e1", "uses", "object", "o1", "p1")
    for record in (event(), relation, evidence()):
        with pytest.raises(ContractError, match="first_party_namespace"):
            replace(record, namespace="first_party", access_tier=tier)
        protected = replace(record, namespace="first_party", access_tier="authorized_first_party")
        assert replace(protected, namespace="lab").access_tier == "authorized_first_party"
        if not isinstance(record, ObjectRelation):
            data = protected.to_dict()
            data["access_tier"] = tier
            with pytest.raises(ContractError, match="first_party_namespace"):
                type(record).from_dict(data)


@pytest.mark.parametrize("field", ["object_ids", "parent_event_ids"])
@pytest.mark.parametrize("mapping", [{}, {"label": "ignored"}])
def test_mapping_keys_cannot_silently_become_event_links(field, mapping):
    with pytest.raises(ContractError, match=f"invalid_{field}"):
        event(**{field: mapping})
    with pytest.raises(ContractError, match=f"invalid_{field}"):
        Event.from_dict({**event().to_dict(), field: mapping})
    assert getattr(event(**{field: ["b", "a", "a"]}), field) == ("a", "b")


@pytest.mark.parametrize("model_id,parameters", [
    ("monte_carlo", {}),
    ("Monte Carlo", {"exceedances": 3}),
    ("schedule_monte-carlo_shift", {"method": "exact"}),
    ("permutation", {"method": "monte_carlo", "exceedances": 0}),
    ("permutation", {"sampling": "MC"}),
])
def test_declared_monte_carlo_cannot_omit_draw_count(model_id, parameters):
    data = evidence(deterministic_seed=17).to_dict()
    data["null_model"].update(id=model_id, parameters=parameters)
    with pytest.raises(ContractError, match="monte_carlo_metadata"):
        EvidenceResult.from_dict(data)


@pytest.mark.parametrize("changes", [
    {"draws": 0}, {"draws": True}, {"draws": None},
    {"exceedances": -1}, {"exceedances": True}, {"exceedances": 4},
    {"exceedances": None}, {"deterministic_seed": 2}, {"deterministic_seed": True},
])
def test_monte_carlo_receipt_rejects_invalid_fields_and_seed_disagreement(changes):
    params = dict(method="monte_carlo", draws=3, exceedances=0, deterministic_seed=1)
    params.update(changes)
    model = replace(evidence().null_model, parameters=params)
    with pytest.raises(ContractError, match="monte_carlo"):
        evidence(null_model=model, deterministic_seed=1)


def test_monte_carlo_result_requires_seed_hits_and_positive_add_one_probability():
    params = dict(method="monte_carlo", draws=3, exceedances=0, deterministic_seed=1)
    model = replace(evidence().null_model, parameters=params)
    result = evidence(null_model=model, deterministic_seed=1, p_value=0.25)
    assert EvidenceResult.from_dict(result.to_dict()) == result
    for change in (dict(p_value=None), dict(p_value=0), dict(p_value=1/3), dict(deterministic_seed=None)):
        with pytest.raises(ContractError, match="monte_carlo"):
            replace(result, **change)
    with pytest.raises(ContractError, match="add_one"):
        huge = replace(model, parameters=dict(params, draws=10**400))
        replace(result, null_model=huge, p_value=0)
    del params["exceedances"]
    with pytest.raises(ContractError, match="monte_carlo"):
        replace(result, null_model=replace(model, parameters=params))
    exact = replace(model, parameters={"method": "exact", "enumeration_size": 4, "exceedances": 1})
    assert evidence(null_model=exact, deterministic_seed=None).p_value == 0.25


@pytest.mark.parametrize("p,q,correction,reason", [
    (None, 0.5, "by", "q_value_requires_p_value"),
    (0.5, 0.49, "bh", "q_value_below_p_value"),
    (0.25, 0.5, "none", "q_value_requires_correction"),
    (0.25, 0.5, "holdout", "q_value_requires_correction"),
])
def test_q_value_requires_raw_probability_and_adjustment(p, q, correction, reason):
    with pytest.raises(ContractError, match=reason):
        evidence(p_value=p, q_value=q, search_context=SearchContext(correction=correction))
    assert evidence(p_value=0.25, q_value=0.25).q_value == 0.25
    assert evidence(search_context=SearchContext()).q_value is None
