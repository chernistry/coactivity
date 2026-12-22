"""Typed extension points for explicitly supplied, trusted local code.

A declaration documents a plugin. It grants no access, network or review rights.
There is no automatic discovery, loading or execution.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import BinaryIO, Protocol

from coactivity.schema import (
    SCHEMA_VERSION,
    AccessTier,
    ContractError,
    Event,
    EvidenceResult,
)


@dataclass(frozen=True)
class PluginSpec:
    name: str
    version: str
    schema_version: str
    assumptions: tuple[str, ...]
    license: str

    def __post_init__(self):
        if self.schema_version not in (SCHEMA_VERSION, "coactivity.evidence/v1"):
            raise ContractError("unsupported_plugin_schema")
        if not isinstance(self.assumptions, tuple) or not self.assumptions:
            raise ContractError("missing_plugin_assumptions")
        for text in (self.name, self.version, self.license, *self.assumptions):
            if not isinstance(text, str) or not text.strip():
                raise ContractError("invalid_plugin_declaration")


class Plugin(Protocol):
    @property
    def spec(self) -> PluginSpec: ...


class Reader(Plugin, Protocol):
    def read(self, source: BinaryIO) -> Iterable[Event]: ...


class Feature(Plugin, Protocol):
    def compute(self, events: Sequence[Event]) -> Mapping[str, float]: ...


class Rule(Plugin, Protocol):
    def evaluate(self, events: Sequence[Event]) -> Iterable[EvidenceResult]: ...


class Exporter(Plugin, Protocol):
    def export(
        self, results: Sequence[EvidenceResult], *, max_access: AccessTier
    ) -> bytes: ...
