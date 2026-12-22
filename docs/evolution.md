# Tracking repeated membership over time

`coactivity.evolution.track_groups` takes an ordered mapping from period
labels to normalized events with explicit episode IDs. Use two to eight
disjoint, fully observed periods. In each period, the edge weight is the
number of distinct episodes shared by a pair. Keep edges reaching a fixed
`min_episodes` threshold and enumerate maximal cliques. These groups can
overlap. Members need not all have appeared in the same episode.

```python
from coactivity.evolution import track_groups
from coactivity.schema import Event

def rows(day, groups):
    t = f"2031-03-0{day}T10:00:00Z"
    return [Event(f"{day}/{j}/{a}", a, t, t, "scan", episode_id=f"{day}/{j}",
                  time_quality={"kind": "event", "precision_ms": 0})
            for j, group in enumerate(groups) for a in group]

result = track_groups({"first": rows(1, ["abcd"] * 3),
                       "later": rows(2, ["ab", "ab", "cd", "cd"])})
assert [link.kind for link in result.transitions] == ["split", "split"]
assert [c.retained_after_deletion for c in result.communities] == [3, 2, 2]
```

Each community records how often the exact same maximal set survives deletion
of one episode. Compare this numerator with its episode count. This measures
sensitivity to single omissions. It is not a population confidence level.
The role timeline retains first and last credits, delay summaries, support
and event IDs. Splits and merges depend on the chosen Jaccard threshold.

The global scan compares mean thresholded adjacency vectors on opposite
sides of every cut, weighting squared Euclidean distance by left size times
right size divided by total size. With `exchangeable_periods=True` it repeats
the full maximum scan under all labeled period permutations. The exact upper
tail tests the whole trajectory. It does not assign significance to individual
cliques or selected cuts. Keep the default descriptive mode for changing
observation rules, serial dependence, differing exposure or unequal periods.
Thresholds must be fixed before looking at the response.

To bound maximal-clique enumeration each period permits up to 14 participants,
256 episodes and 4,096 events. Larger inputs raise a limit error. Use the
existing descriptive `group_evolution` to compare externally supplied groups.
