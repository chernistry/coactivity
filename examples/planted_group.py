"""Generate synthetic activity, run the analysis and compare flagged pairs with the planted group.

After `pip install .`, or from the repository root with `PYTHONPATH=.`:
    python3 examples/planted_group.py
"""
from __future__ import annotations

from itertools import combinations

import networkx as nx

from coactivity import TemporalAnalyzer
from coactivity.synthetic import generate_activity

SEED = 1
Q_THRESHOLD = 0.05
PERMS = 4000  # the smallest possible p-value is 1 / (PERMS + 1)


def main() -> None:
    activity, group = generate_activity(
        n_accounts=12, group_size=5, n_steps=2880, seed=SEED
    )
    truth = {frozenset(p) for p in combinations(group, 2)}

    analyzer = TemporalAnalyzer(
        activity, resample_period="1min", max_lag_minutes=2, fdr_alpha=Q_THRESHOLD
    )
    p, q = analyzer.crosscorr_pvals_max_lag_perm(
        perms=PERMS, random_state=SEED, n_jobs=1, fdr_method="by"
    )
    accounts = list(p.columns)
    graph = nx.Graph()
    graph.add_nodes_from(accounts)
    for u, v in combinations(accounts, 2):
        if q.at[u, v] <= Q_THRESHOLD:
            graph.add_edge(u, v, p=float(p.at[u, v]), q=float(q.at[u, v]))
    flagged = {frozenset(pair) for pair in graph.edges}

    hits = flagged & truth
    print(f"accounts: {len(accounts)}, pairs tested: {len(accounts) * (len(accounts) - 1) // 2}")
    print(f"graph: {graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges")
    print(f"planted group: {', '.join(group)}")
    print(f"planted pairs: {len(truth)}, flagged pairs: {len(flagged)}")
    print(f"flagged and planted (true positives): {len(hits)}")
    print(f"flagged but not planted (false positives): {len(flagged - truth)}")
    print(f"planted but not flagged (missed): {len(truth - flagged)}")
    for pair in sorted(tuple(sorted(p)) for p in flagged):
        mark = "planted" if frozenset(pair) in truth else "not planted"
        print(f"  {pair[0]} - {pair[1]}  q={graph.edges[pair]['q']:.4f}  {mark}")


if __name__ == "__main__":
    main()
