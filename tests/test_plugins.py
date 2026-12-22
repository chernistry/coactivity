from dataclasses import replace

import pytest

from coactivity.plugins import Feature, PluginSpec
from coactivity.schema import SCHEMA_VERSION, ContractError, Event


class CountEvents:
    spec = PluginSpec(
        "count",
        "1",
        SCHEMA_VERSION,
        ("Event IDs are unique in the batch.",),
        "Apache-2.0",
    )

    def compute(self, events):
        return {"events": float(len(events))}


def test_explicit_local_feature():
    feature: Feature = CountEvents()
    rows = [Event("e", "a", None, "2025-01-01T00:00:00Z", "sample")]
    assert feature.spec.schema_version == rows[0].schema_version
    assert feature.compute(rows) == {"events": 1.0}


@pytest.mark.parametrize(
    "changes",
    [
        {"schema_version": "unknown"},
        {"license": " "},
        {"assumptions": ()},
        {"assumptions": "text"},
        {"assumptions": ("",)},
    ],
)
def test_invalid_declaration(changes):
    with pytest.raises(ContractError):
        replace(CountEvents.spec, **changes)
