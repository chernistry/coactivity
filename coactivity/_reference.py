"""Record the reference and selection design alongside raw event statistics."""

from __future__ import annotations

from dataclasses import dataclass, field

from coactivity.schema import NullModel, Record, SearchContext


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
