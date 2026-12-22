from dataclasses import replace

import pytest

from coactivity.review import REVIEW_COLUMNS, ReviewRow, sheets_plan
from coactivity.schema import (
    AccessTier,
    ContractError,
    EvidenceResult,
    NullModel,
    SearchContext,
    Support,
)


@pytest.fixture
def result():
    return EvidenceResult(
        result_id="result-1",
        capability_id="overlap",
        candidate_id="not-a-sheet-column",
        claim_ceiling="alignment",
        support=Support(events=3),
        null_model=NullModel("descriptive"),
        search_context=SearchContext(),
        created_at="2025-01-01T00:00:00Z",
        software_version="v1",
        event_ids=("a", "b", "c"),
        provenance_ids=("sensor",),
    )


def test_plans_are_literal_repeatable_and_leave_human_columns_alone(result):
    row = ReviewRow.from_result(result)
    held = ReviewRow.from_result(
        replace(result, result_id="result-2", warnings=("gap",))
    )
    header = REVIEW_COLUMNS + ("reviewer", "decision")
    body = sheets_plan([row, held, row], [header])
    assert body == sheets_plan([held, row], [header])
    assert body["valueInputOption"] == "RAW"
    assert "not-a-sheet-column" not in str(body)
    assert row.route == "review" and held.route == "hold"
    (update,) = body["data"]
    assert update["range"] == "'Review'!A2:F3"
    assert update["majorDimension"] == "ROWS"
    snapshot = [header, *(cells + ["analyst", "checked"] for cells in update["values"])]
    assert sheets_plan([row, held], snapshot) is None
    assert snapshot[1][-2:] == ["analyst", "checked"]


def test_snapshot_rejects_missing_duplicate_or_conflicting_keys(result):
    row = ReviewRow.from_result(result)
    cells = row.cells()
    for bad in ([], [("wrong",)], [REVIEW_COLUMNS, ()], [REVIEW_COLUMNS, cells, cells]):
        with pytest.raises(ContractError):
            sheets_plan([row], bad)
    changed = ReviewRow.from_result(replace(result, warnings=("new evidence",)))
    assert (
        row.review_id == changed.review_id
        and row.evidence_hash != changed.evidence_hash
    )
    with pytest.raises(ContractError, match="conflict"):
        sheets_plan([row, changed], [REVIEW_COLUMNS])
    with pytest.raises(ContractError, match="conflict"):
        sheets_plan([changed], [REVIEW_COLUMNS, cells])


def test_only_public_projections_and_no_machine_approval(result):
    row = ReviewRow.from_result(result)
    for tier in (AccessTier.AUTHORIZED_FIRST_PARTY, AccessTier.ENRICHED_PUBLIC):
        with pytest.raises(ContractError, match="public_evidence"):
            ReviewRow.from_result(replace(result, access_tier=tier))
    for changes in [{"review_id": ""}, {"route": "approved"}, {"capability_id": "=A1"}]:
        with pytest.raises(ContractError, match="invalid_review_row"):
            replace(row, **changes)
    for changes in [
        {"provenance_ids": ()},
        {"event_ids": ()},
        {"contradictions": ("gap",)},
    ]:
        assert ReviewRow.from_result(replace(result, **changes)).route == "hold"
