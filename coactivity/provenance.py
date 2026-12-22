"""Canonical content receipts and acyclic transformations, with no network I/O."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Mapping, Optional

from coactivity.schema import AccessTier, ContractError, Record, json_value


def canonical_json(value) -> str:
    return json.dumps(json_value(value), sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def content_hash(value) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def stable_id(namespace: str, value) -> str:
    if not isinstance(namespace, str) or not namespace or any(ord(x) < 32 for x in namespace):
        raise ContractError("invalid_id_namespace")
    return f"{namespace}:{content_hash(value)}"


@dataclass(frozen=True)
class ProvenanceRecord(Record):
    provenance_id: str
    parent_ids: tuple[str, ...]
    operation: str
    operation_version: str
    parameters_hash: str
    input_hashes: tuple[str, ...]
    output_hash: str
    source_uri_or_local_ref: Optional[str] = None
    source_license: Optional[str] = None
    access_tier: AccessTier = AccessTier.PUBLIC
    analyst_note: Optional[str] = None

    def __post_init__(self):
        for name in ("parent_ids", "input_hashes"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        for digest in (self.parameters_hash, self.output_hash, *self.input_hashes):
            if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                raise ContractError("invalid_provenance_hash")
        if self.provenance_id in self.parent_ids:
            raise ContractError("provenance_cycle")
        try:
            object.__setattr__(self, "access_tier", AccessTier(self.access_tier))
        except ValueError:
            raise ContractError("invalid_access_tier") from None


def make_record(operation: str, parameters: Mapping, inputs, output, *, parents=(), access_tier="public", source_ref=None) -> ProvenanceRecord:
    """Source references should be local aliases, never credentials or paths."""
    from coactivity._version import __version__
    data = dict(parent_ids=tuple(sorted(parents)), operation=operation,
                operation_version=__version__, parameters_hash=content_hash(parameters),
                input_hashes=tuple(content_hash(item) for item in inputs),
                output_hash=content_hash(output), access_tier=access_tier,
                source_uri_or_local_ref=source_ref, source_license=None, analyst_note=None)
    return ProvenanceRecord(provenance_id=stable_id("provenance", data), **data)


def validate_dag(records) -> tuple[ProvenanceRecord, ...]:
    """Topologically order a closed DAG; reject duplicate or missing records."""
    records = tuple(records)
    by_id = {record.provenance_id: record for record in records}
    if len(by_id) != len(records):
        raise ContractError("duplicate_provenance_id")
    complete, visiting, ordered = set(), set(), []

    def visit(identifier):
        if identifier in complete:
            return
        if identifier in visiting:
            raise ContractError("provenance_cycle")
        if identifier not in by_id:
            raise ContractError("missing_parent_provenance")
        visiting.add(identifier)
        for parent in sorted(by_id[identifier].parent_ids):
            visit(parent)
        visiting.remove(identifier)
        complete.add(identifier)
        ordered.append(by_id[identifier])

    for identifier in sorted(by_id):
        visit(identifier)
    return tuple(ordered)


def verify_record(record: ProvenanceRecord, *, parameters, inputs, output) -> bool:
    identity = record.to_dict()
    identity.pop("provenance_id")
    return (record.provenance_id == stable_id("provenance", identity)
            and record.parameters_hash == content_hash(parameters)
            and record.input_hashes == tuple(content_hash(item) for item in inputs)
            and record.output_hash == content_hash(output))
