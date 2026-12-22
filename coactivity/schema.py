"""Versioned, purpose-limited records for local event analytics.

Occurrence and observation clocks are distinct. Identifiers are local labels,
not assertions about an actor's identity. No record authorizes an action.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from datetime import datetime, timezone
from enum import Enum
import math
import re
from types import MappingProxyType
from typing import Any, Optional

SCHEMA_VERSION = "coactivity.events/v1"


class ContractError(ValueError):
    """A redacted contract error; messages do not contain input values."""


class AccessTier(str, Enum):
    PUBLIC = "public"
    ENRICHED_PUBLIC = "enriched_public"
    AUTHORIZED_FIRST_PARTY = "authorized_first_party"


def _check_namespace_tier(namespace: str, tier: AccessTier) -> None:
    if namespace == "first_party" and tier != AccessTier.AUTHORIZED_FIRST_PARTY:
        raise ContractError("first_party_namespace_requires_authorized_access")


class TimeKind(str, Enum):
    EVENT = "event"
    INFERRED = "inferred"
    BATCH = "batch"
    UNKNOWN = "unknown"


class ClaimCeiling(str, Enum):
    NONE = "none"
    ALIGNMENT = "alignment"
    REPEATED_INTERACTION = "repeated_interaction"
    COORDINATION_CANDIDATE = "coordination_candidate"
    COORDINATION_SUPPORTED = "coordination_supported"
    COMMON_MANAGEMENT_CANDIDATE = "common_management_candidate"


def _unicode_scalar(value: str) -> str:
    if any(0xD800 <= ord(char) <= 0xDFFF or 0xFDD0 <= ord(char) <= 0xFDEF or ord(char) & 0xFFFF in (0xFFFE, 0xFFFF) for char in value):
        raise ContractError("invalid_unicode_scalar")
    return value


def _label(value: Any, field_name: str, optional: bool = False) -> Optional[str]:
    if optional and value is None:
        return None
    if not isinstance(value, str) or not value.strip() or len(value) > 4096:
        raise ContractError(f"invalid_{field_name}")
    _unicode_scalar(value)
    if any(ord(char) < 32 for char in value):
        raise ContractError(f"invalid_{field_name}")
    return value


def _labels(value: Any, field_name: str) -> tuple[str, ...]:
    if not isinstance(value, (tuple, list)):
        raise ContractError(f"invalid_{field_name}")
    return tuple(_label(item, field_name) for item in value)


def utc_timestamp(value: Any, *, nullable: bool = False) -> Optional[datetime]:
    """Parse an ISO timestamp with an explicit offset; never assume a zone.

    Ambiguous wall-clock times need the caller's explicit UTC offset. This
    also avoids guessing across daylight-saving gaps and repeated hours.
    """
    if value is None or value == "":
        if nullable:
            return None
        raise ContractError("missing_timestamp")
    if isinstance(value, str):
        if any(len(part) > 6 and any(char != "0" for char in part[6:]) for part in re.findall(r"[.,](\d+)", value)):
            raise ContractError("timestamp_requires_microsecond_precision")
        try:
            value = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except (ValueError, OverflowError):
            raise ContractError("invalid_timestamp") from None
    if not isinstance(value, datetime) or value.tzinfo is None:
        raise ContractError("timestamp_requires_offset")
    if getattr(value, "nanosecond", 0):
        raise ContractError("timestamp_requires_microsecond_precision")
    try:
        if value.utcoffset() is None:
            raise ContractError("timestamp_requires_offset")
        converted = value.astimezone(timezone.utc)
        if converted.astimezone(value.tzinfo).replace(tzinfo=None) != value.replace(tzinfo=None):
            raise ContractError("nonexistent_local_timestamp")
        return converted
    except (ValueError, OverflowError):
        raise ContractError("invalid_timestamp") from None


def _freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        if not all(isinstance(key, str) for key in value):
            raise ContractError("mapping_keys_must_be_strings")
        return MappingProxyType({_unicode_scalar(key): _freeze(item) for key, item in value.items()})
    if isinstance(value, (tuple, list)):
        return tuple(_freeze(item) for item in value)
    if type(value) is str:
        return _unicode_scalar(value)
    if value is None or type(value) in (bool, int):
        return value
    if type(value) is float and math.isfinite(value):
        return value
    raise ContractError("unsupported_record_value")


def json_value(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, datetime):
        return utc_timestamp(value).isoformat().replace("+00:00", "Z")
    if isinstance(value, Mapping):
        if not all(isinstance(key, str) for key in value):
            raise ContractError("mapping_keys_must_be_strings")
        return {_unicode_scalar(key): json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_value(item) for item in value]
    if hasattr(value, "__dataclass_fields__"):
        return {item.name: json_value(getattr(value, item.name)) for item in fields(value)}
    if type(value) is str:
        return _unicode_scalar(value)
    if value is None or type(value) in (bool, int):
        return value
    if type(value) is float and math.isfinite(value):
        return value
    raise ContractError("non_json_record_value")


class Record:
    def to_dict(self) -> dict:
        return json_value(self)


@dataclass(frozen=True)
class TimeQuality(Record):
    kind: TimeKind = TimeKind.UNKNOWN
    precision_ms: Optional[int] = None

    def __post_init__(self):
        try:
            object.__setattr__(self, "kind", TimeKind(self.kind))
        except ValueError:
            raise ContractError("invalid_time_kind") from None
        if self.precision_ms is not None and (
            type(self.precision_ms) is not int or self.precision_ms < 0
        ):
            raise ContractError("invalid_time_precision")


@dataclass(frozen=True)
class Event(Record):
    event_id: str
    actor_id: str
    event_time: Optional[datetime]
    observed_time: datetime
    event_type: str
    object_id: Optional[str] = None
    target_id: Optional[str] = None
    episode_id: Optional[str] = None
    layer: str = "events"
    source_system: str = "local"
    payload_fingerprint: Optional[str] = None
    attributes: Mapping = field(default_factory=dict)
    provenance_id: str = "local"
    time_quality: TimeQuality = field(default_factory=TimeQuality)
    access_tier: AccessTier = AccessTier.PUBLIC
    namespace: str = "local"
    object_ids: tuple[str, ...] = ()
    parent_event_ids: tuple[str, ...] = ()
    imported_time: Optional[datetime] = None
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self):
        for name in ("event_id", "actor_id", "event_type", "layer", "source_system", "provenance_id", "namespace"):
            _label(getattr(self, name), name)
        for name in ("object_id", "target_id", "episode_id", "payload_fingerprint"):
            _label(getattr(self, name), name, optional=True)
        if self.schema_version != SCHEMA_VERSION:
            raise ContractError("unsupported_schema_version")
        for name in ("event_time", "observed_time", "imported_time"):
            object.__setattr__(self, name, utc_timestamp(getattr(self, name), nullable=name != "observed_time"))
        quality = self.time_quality
        if isinstance(quality, Mapping):
            quality = TimeQuality(**quality)
        if not isinstance(quality, TimeQuality):
            raise ContractError("invalid_time_quality")
        if self.event_time is None and quality.kind == TimeKind.EVENT:
            raise ContractError("event_quality_requires_event_time")
        object.__setattr__(self, "time_quality", quality)
        try:
            object.__setattr__(self, "access_tier", AccessTier(self.access_tier))
        except ValueError:
            raise ContractError("invalid_access_tier") from None
        _check_namespace_tier(self.namespace, self.access_tier)
        for name in ("object_ids", "parent_event_ids"):
            values = getattr(self, name)
            if isinstance(values, (str, bytes, Mapping)):
                raise ContractError(f"invalid_{name}")
            values = tuple(sorted({_label(item, name) for item in values}))
            object.__setattr__(self, name, values)
        if self.event_id in self.parent_event_ids:
            raise ContractError("self_parent_event")
        if not isinstance(self.attributes, Mapping) or any(
            value is not None and type(value) not in (str, bool, int, float)
            for value in self.attributes.values()
        ):
            raise ContractError("attributes_must_be_scalar")
        object.__setattr__(self, "attributes", _freeze(self.attributes))

    @classmethod
    def from_dict(cls, value: Mapping) -> Event:
        if not isinstance(value, Mapping):
            raise ContractError("event_must_be_mapping")
        try:
            return cls(**dict(value))
        except TypeError:
            raise ContractError("invalid_event_fields") from None

    @property
    def objects(self) -> tuple[str, ...]:
        return tuple(sorted(set(self.object_ids) | ({self.object_id} if self.object_id else set())))

    @property
    def usable_event_time(self) -> bool:
        return self.event_time is not None and self.time_quality.kind in (TimeKind.EVENT, TimeKind.INFERRED)


@dataclass(frozen=True)
class ObjectRelation(Record):
    relation_id: str
    left_type: str
    left_id: str
    relation_type: str
    right_type: str
    right_id: str
    provenance_id: str
    valid_from: Optional[datetime] = None
    valid_to: Optional[datetime] = None
    access_tier: AccessTier = AccessTier.PUBLIC
    namespace: str = "local"

    def __post_init__(self):
        for name in ("relation_id", "left_type", "left_id", "relation_type", "right_type", "right_id", "provenance_id", "namespace"):
            _label(getattr(self, name), name)
        object.__setattr__(self, "valid_from", utc_timestamp(self.valid_from, nullable=True))
        object.__setattr__(self, "valid_to", utc_timestamp(self.valid_to, nullable=True))
        if self.valid_from and self.valid_to and self.valid_to < self.valid_from:
            raise ContractError("reversed_relation_interval")
        try:
            object.__setattr__(self, "access_tier", AccessTier(self.access_tier))
        except ValueError:
            raise ContractError("invalid_access_tier") from None
        _check_namespace_tier(self.namespace, self.access_tier)


@dataclass(frozen=True)
class Support(Record):
    episodes: int = 0
    events: int = 0
    actors: int = 0
    objects: int = 0

    def __post_init__(self):
        if any(type(getattr(self, item.name)) is not int or getattr(self, item.name) < 0 for item in fields(self)):
            raise ContractError("invalid_support")


@dataclass(frozen=True)
class NullModel(Record):
    id: str
    parameters: Mapping = field(default_factory=dict)
    preserves: tuple[str, ...] = ()
    assumptions: tuple[str, ...] = ()

    def __post_init__(self):
        _label(self.id, "null_id")
        if not isinstance(self.parameters, Mapping):
            raise ContractError("null_parameters_must_be_mapping")
        object.__setattr__(self, "parameters", _freeze(self.parameters))
        for name in ("preserves", "assumptions"):
            object.__setattr__(self, name, _labels(getattr(self, name), name))


@dataclass(frozen=True)
class SearchContext(Record):
    discovery_or_confirmation: str = "discovery"
    windows_tested: tuple[float, ...] = ()
    features_tested: tuple[str, ...] = ()
    candidates_tested: Optional[int] = None
    held_out_partition: Optional[str] = None
    correction: str = "none"

    def __post_init__(self):
        if self.discovery_or_confirmation not in ("discovery", "confirmation"):
            raise ContractError("invalid_search_stage")
        if self.candidates_tested is not None and (type(self.candidates_tested) is not int or self.candidates_tested < 0):
            raise ContractError("invalid_family_size")
        if self.correction not in ("none", "bh", "by", "bonferroni", "max_statistic", "holdout"):
            raise ContractError("invalid_correction")
        _label(self.held_out_partition, "held_out_partition", optional=True)
        if self.discovery_or_confirmation == "confirmation" and not (
            self.held_out_partition or self.correction in ("bh", "by", "bonferroni", "max_statistic")
        ):
            raise ContractError("confirmation_requires_holdout_or_correction")
        if not isinstance(self.windows_tested, (tuple, list)):
            raise ContractError("invalid_search_window")
        windows = tuple(self.windows_tested)
        if any(type(value) not in (int, float) or not math.isfinite(value) or value < 0 for value in windows):
            raise ContractError("invalid_search_window")
        object.__setattr__(self, "windows_tested", windows)
        object.__setattr__(self, "features_tested", _labels(self.features_tested, "features_tested"))


_MONTE_CARLO_LABEL = re.compile(r"(?:^|[^a-z0-9])(?:monte[\W_]*carlo|mc)(?:$|[^a-z0-9])", re.I)


def _check_sampling_receipt(model: NullModel, seed: Optional[int], p_value: Optional[float]) -> None:
    params = model.parameters
    labels = (model.id, params.get("method"), params.get("sampling"))
    if "draws" not in params and not any(
        isinstance(label, str) and _MONTE_CARLO_LABEL.search(label) for label in labels
    ):
        return
    draws, hits = params.get("draws"), params.get("exceedances")
    if (
        type(draws) is not int or draws < 1
        or type(hits) is not int or not 0 <= hits <= draws
        or seed is None
    ):
        raise ContractError("invalid_monte_carlo_metadata")
    if "deterministic_seed" in params:
        nested = params["deterministic_seed"]
        if type(nested) is not int or nested != seed:
            raise ContractError("inconsistent_monte_carlo_seed")
    if p_value is None or p_value <= 0 or p_value != (hits + 1) / (draws + 1):
        raise ContractError("monte_carlo_requires_add_one_p_value")


@dataclass(frozen=True)
class EvidenceResult(Record):
    result_id: str
    capability_id: str
    candidate_id: str
    claim_ceiling: ClaimCeiling
    support: Support
    null_model: NullModel
    search_context: SearchContext
    created_at: datetime
    software_version: str
    estimate: Optional[float] = None
    effect_size: Optional[float] = None
    p_value: Optional[float] = None
    q_value: Optional[float] = None
    confidence_interval: Optional[tuple[float, float]] = None
    alternatives: tuple[Mapping, ...] = ()
    contradictions: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    provenance_ids: tuple[str, ...] = ()
    deterministic_seed: Optional[int] = None
    event_ids: tuple[str, ...] = ()
    parent_result_ids: tuple[str, ...] = ()
    access_tier: AccessTier = AccessTier.PUBLIC
    namespace: str = "local"
    schema_version: str = "coactivity.evidence/v1"

    def __post_init__(self):
        for name in ("result_id", "capability_id", "candidate_id", "software_version", "namespace"):
            _label(getattr(self, name), name)
        if self.schema_version != "coactivity.evidence/v1":
            raise ContractError("unsupported_schema_version")
        try:
            ceiling = ClaimCeiling(self.claim_ceiling)
            tier = AccessTier(self.access_tier)
        except ValueError:
            raise ContractError("invalid_evidence_enum") from None
        object.__setattr__(self, "claim_ceiling", ceiling)
        object.__setattr__(self, "access_tier", tier)
        _check_namespace_tier(self.namespace, tier)
        if not isinstance(self.null_model, NullModel) or not isinstance(self.support, Support) or not isinstance(self.search_context, SearchContext):
            raise ContractError("invalid_evidence_metadata")
        for name in ("estimate", "effect_size", "p_value", "q_value"):
            number = getattr(self, name)
            if number is not None and (type(number) not in (int, float) or not math.isfinite(number)):
                raise ContractError(f"invalid_{name}")
        for name in ("p_value", "q_value"):
            number = getattr(self, name)
            if number is not None and not 0 <= number <= 1:
                raise ContractError(f"invalid_{name}")
        if self.p_value is not None and (not self.null_model.preserves or not self.null_model.assumptions):
            raise ContractError("p_value_requires_null_preserves_and_assumptions")
        if self.q_value is not None:
            if self.p_value is None:
                raise ContractError("q_value_requires_p_value")
            if self.search_context.correction in ("none", "holdout"):
                raise ContractError("q_value_requires_correction")
            if self.q_value < self.p_value:
                raise ContractError("q_value_below_p_value")
        if ceiling == ClaimCeiling.COMMON_MANAGEMENT_CANDIDATE and not (
            tier == AccessTier.AUTHORIZED_FIRST_PARTY and self.namespace == "first_party"
        ):
            raise ContractError("common_management_requires_first_party_namespace")
        if ceiling == ClaimCeiling.COORDINATION_SUPPORTED:
            raise ContractError("automated_coordination_promotion_not_supported")
        if self.deterministic_seed is not None and (type(self.deterministic_seed) is not int or self.deterministic_seed < 0):
            raise ContractError("invalid_seed")
        _check_sampling_receipt(self.null_model, self.deterministic_seed, self.p_value)
        if self.confidence_interval is not None:
            ci = tuple(self.confidence_interval)
            if len(ci) != 2 or any(type(x) not in (int, float) or not math.isfinite(x) for x in ci) or ci[0] > ci[1]:
                raise ContractError("invalid_confidence_interval")
            object.__setattr__(self, "confidence_interval", ci)
        for name in ("contradictions", "warnings", "provenance_ids", "event_ids", "parent_result_ids"):
            object.__setattr__(self, name, _labels(getattr(self, name), name))
        if not isinstance(self.alternatives, (tuple, list)) or any(
            not isinstance(value, Mapping) or not isinstance(value.get("hypothesis"), str)
            or value.get("test_status") not in ("not_tested", "weakened", "compatible", "rejected")
            for value in self.alternatives
        ):
            raise ContractError("invalid_alternatives")
        object.__setattr__(self, "alternatives", tuple(_freeze(value) for value in self.alternatives))
        object.__setattr__(self, "created_at", utc_timestamp(self.created_at))

    @classmethod
    def from_dict(cls, value: Mapping) -> EvidenceResult:
        data = dict(value)
        try:
            data["support"] = Support(**data["support"])
            data["null_model"] = NullModel(**data["null_model"])
            data["search_context"] = SearchContext(**data["search_context"])
            return cls(**data)
        except (KeyError, TypeError):
            raise ContractError("invalid_evidence_fields") from None
