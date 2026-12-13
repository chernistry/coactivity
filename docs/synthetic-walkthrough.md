# Synthetic activity to a graph

The examples use generated labels and activity only. Start with the wheel
installed, then copy the two example scripts from the release source archive
to an empty directory. Run them there to confirm they load the installed package.

```sh
python synthetic.py
python planted_group.py
```

The short example compares a planted pair over 240 minutes. The long example
generates 12 accounts with five in a planted group, uses a two-minute lag
window and draws 4,000 circular shifts with seed 1. With (12 × 11 / 2 = 66)
unordered pairs, the graph keeps all 12 nodes and includes an edge only for
pairs with a Benjamini–Yekutieli q-value at most 0.05. Each edge carries its
permutation p-value and adjusted q-value. The script compares the selected
edges against the 10 known planted pairs.

```python
from itertools import combinations

import networkx as nx
from coactivity import TemporalAnalyzer
from coactivity.synthetic import generate_activity

activity, planted = generate_activity(n_accounts=12, group_size=5, n_steps=2880, seed=1)
analyzer = TemporalAnalyzer(activity, resample_period="1min", max_lag_minutes=2)
p, q = analyzer.crosscorr_pvals_max_lag_perm(
    perms=4000, random_state=1, n_jobs=1, fdr_method="by"
)
graph = nx.Graph()
graph.add_nodes_from(activity.columns)
for u, v in combinations(activity.columns, 2):
    if q.at[u, v] <= 0.05:
        graph.add_edge(u, v, p=float(p.at[u, v]), q=float(q.at[u, v]))
```

The matrices mirror one test per unordered pair. Diagonal and undefined
entries are NaN. A circular shift preserves the ordering of each series around
its time axis. Shared schedules or trends can still influence the result.
See the [method notes](method.md) for assumptions and interpretation.
