"""Build a graph of synthetic activity and compare it with the planted group.

After installing Coactivity, run the example with Python.
    python3 examples/planted_group.py
"""

from __future__ import annotations

from itertools import combinations

from coactivity import TemporalAnalyzer
from coactivity.synthetic import generate_activity

SEED = 1
Q_THRESHOLD = 0.05
PERMS = 4000


def main() -> None:
    activity, group = generate_activity(
        n_accounts=12, group_size=5, n_steps=2880, seed=SEED
    )
    truth = {frozenset(p) for p in combinations(group, 2)}

    analyzer = TemporalAnalyzer(
        activity, resample_period="1min", max_lag_minutes=0, fdr_alpha=Q_THRESHOLD
    )
    result = analyzer.crosscorr_perm_result(
        max_lag_minutes=2,
        method="spearman",
        perms=PERMS,
        random_state=SEED,
        n_jobs=1,
        fdr_method="by",
    )
    graph = result.to_graph(q_threshold=Q_THRESHOLD)
    flagged = {frozenset(pair) for pair in graph.edges}

    hits = flagged & truth
    print(f"accounts: {len(graph)}, pairs tested: {result.metadata['tested_pairs']}")
    print(f"graph: {graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges")
    print(f"planted group: {', '.join(group)}")
    print(f"planted pairs: {len(truth)}, flagged pairs: {len(flagged)}")
    print(f"flagged and planted (true positives): {len(hits)}")
    print(f"flagged but not planted (false positives): {len(flagged - truth)}")
    print(f"planted but not flagged (missed): {len(truth - flagged)}")
    for pair in sorted(tuple(sorted(p)) for p in flagged):
        mark = "planted" if frozenset(pair) in truth else "not planted"
        print(f"  {pair[0]} - {pair[1]}  q={graph.edges[pair]['qvalue']:.4f}  {mark}")


if __name__ == "__main__":
    main()
