"""A small, reproducible permutation test on synthetic activity."""

from coactivity import TemporalAnalyzer
from coactivity.synthetic import generate_activity


def planted_pair_pvalue() -> float:
    activity, group = generate_activity(n_accounts=4, group_size=2, n_steps=240, seed=1)
    analyzer = TemporalAnalyzer(activity, max_lag_minutes=0)
    result = analyzer.crosscorr_perm_result(
        max_lag_minutes=2, perms=99, random_state=1, n_jobs=1
    )
    return float(result.pvalues.loc[group[0], group[1]])


if __name__ == "__main__":
    print(f"Planted pair permutation p-value: {planted_pair_pvalue():.2f}")
