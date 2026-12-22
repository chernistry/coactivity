"""Pure planning for a manual review queue. No credentials, clients or writes."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, fields
import re
from typing import Optional

from coactivity.provenance import content_hash, stable_id
from coactivity.schema import AccessTier, ClaimCeiling, ContractError, EvidenceResult


@dataclass(frozen=True)
class ReviewRow:
    """Minimal projection of public evidence. The final decision belongs to a human."""

    review_id: str
    evidence_hash: str
    capability_id: str
    claim_ceiling: str
    event_count: str
    route: str

    def __post_init__(self):
        if not all(isinstance(value, str) for value in self.cells()):
            raise ContractError("invalid_review_row")
        if (
            not re.fullmatch(r"review:[a-f0-9]{64}", self.review_id)
            or not re.fullmatch(r"[a-f0-9]{64}", self.evidence_hash)
            or not re.fullmatch(
                r"[A-Za-z0-9][A-Za-z0-9_.:/-]{0,127}", self.capability_id
            )
            or self.claim_ceiling
            not in {
                ClaimCeiling.NONE.value,
                ClaimCeiling.ALIGNMENT.value,
                ClaimCeiling.REPEATED_INTERACTION.value,
                ClaimCeiling.COORDINATION_CANDIDATE.value,
            }
            or not re.fullmatch(r"0|[1-9][0-9]*", self.event_count)
            or self.route not in ("review", "hold")
            or (self.event_count == "0" and self.route != "hold")
        ):
            raise ContractError("invalid_review_row")

    def cells(self) -> tuple[str, ...]:
        return tuple(getattr(self, field.name) for field in fields(self))

    @classmethod
    def from_result(cls, result: EvidenceResult) -> ReviewRow:
        if result.access_tier != AccessTier.PUBLIC or result.namespace == "first_party":
            raise ContractError("review_requires_public_evidence")
        incomplete = (
            not result.event_ids
            or not result.provenance_ids
            or not result.support.events
        )
        hold = incomplete or result.warnings or result.contradictions
        return cls(
            stable_id("review", [result.namespace, result.result_id]),
            content_hash(result),
            result.capability_id,
            result.claim_ceiling.value,
            str(result.support.events),
            "hold" if hold else "review",
        )


REVIEW_COLUMNS = tuple(field.name for field in fields(ReviewRow))


def sheets_plan(
    rows: Iterable[ReviewRow], snapshot: Sequence[Sequence[str]]
) -> Optional[dict]:
    """Plan a Sheets values.batchUpdate body, or None for a replay.

    Use a fresh contiguous snapshot of the Review tab starting at A1. Columns
    A–F are immutable machine records. Everything to their right is human-owned.
    Serialize writers and refresh the snapshot after any uncertain outcome.
    """
    width = len(REVIEW_COLUMNS)
    if not snapshot or tuple(snapshot[0][:width]) != REVIEW_COLUMNS:
        raise ContractError("invalid_review_header")
    known = {}
    for cells in snapshot[1:]:
        if len(cells) < width:
            raise ContractError("incomplete_review_snapshot")
        current = ReviewRow(*cells[:width])
        if current.review_id in known:
            raise ContractError("duplicate_review_key")
        known[current.review_id] = current

    additions = {}
    for row in rows:
        if not isinstance(row, ReviewRow):
            raise ContractError("invalid_review_row")
        previous = known.get(row.review_id)
        if previous is not None and previous != row:
            raise ContractError("review_revision_conflict")
        if previous is None:
            known[row.review_id] = row
            additions[row.review_id] = row
    if not additions:
        return None
    start = len(snapshot) + 1
    return {
        "valueInputOption": "RAW",
        "data": [
            {
                "range": f"'Review'!A{start}:F{start + len(additions) - 1}",
                "majorDimension": "ROWS",
                "values": [list(additions[key].cells()) for key in sorted(additions)],
            }
        ],
    }
