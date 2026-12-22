"""Record the reference and selection design alongside raw event statistics."""

from __future__ import annotations

from dataclasses import dataclass, field

from coactivity.core.stats_utils import validate_integer
from coactivity.schema import ContractError, NullModel, Record, SearchContext


def bounded_integer(value, name, maximum, minimum=1):
    try:
        value = validate_integer(value, name, minimum=minimum)
    except (TypeError, ValueError):
        raise ContractError(f"invalid_{name}") from None
    if value > maximum:
        raise ContractError(f"invalid_{name}")
    return value


def reference_budget(permutations, exact_limit, max_null_work):
    return (
        bounded_integer(permutations, "permutations", 100_000),
        bounded_integer(exact_limit, "exact_limit", 40_320, minimum=0),
        bounded_integer(max_null_work, "max_null_work", 50_000_000),
    )


def check_work(required, maximum):
    if required > maximum:
        raise ContractError("null_work_limit_exceeded")


def exact_size(sizes, limit):
    """Count labeled assignments without expanding any factorial iterators."""
    size = 1
    for length in sizes:
        for k in range(2, length + 1):
            size *= k
            if size > limit:
                return None
    return size if size <= limit else None


def sampling_parameters(method, size, exceedances, seed):
    if method == "monte_carlo":
        return dict(
            method=method,
            draws=size,
            exceedances=exceedances,
            deterministic_seed=seed,
            rng="PCG64",
            sampling="with_replacement",
        )
    if method == "exact":
        return dict(method=method, enumeration_size=size, exceedances=exceedances)
    return dict(method=method)


@dataclass(frozen=True)
class PairTestRecord(Record):
    """Materialized fields also serialize when nested inside a run."""

    null_model: NullModel = field(init=False)
    search_context: SearchContext = field(init=False)

    def _record_test(self, *, parameters, preserves, assumptions, feature):
        model = NullModel(self.null, parameters, preserves, assumptions)
        search = SearchContext(
            discovery_or_confirmation="discovery",
            candidates_tested=self.family_size,
            correction=self.fdr_method if self.family_size else "none",
            features_tested=(feature,),
        )
        object.__setattr__(self, "null_model", model)
        object.__setattr__(self, "search_context", search)
