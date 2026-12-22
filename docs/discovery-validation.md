# Can a short review list recover a recurring retail campaign?

Run the [synthetic exercise](../examples/validate_discovery.py) from the source
root. The example writes a deterministic JSON summary to standard output.

```sh
python -m examples.validate_discovery
python -m pytest -q tests/test_discovery_validation.py
```

A five-terminal campaign yields ten distinct pairs. On complete data the
candidate join recovered all ten, including the pair exactly 30 seconds apart.
The same opening schedule also generated all 276 possible terminal pairs.
A high candidate recall by itself says little about review workload.

## Fixed design

Each of 24 fictional terminals scans its own inventory item and the same
opening item on six sales days, seven days apart. Five terminals also scan a
different promotional item each day at offsets of 0, 7, 15, 23 and 30 seconds.
Three other terminals share eight clearance items in one episode. These
externally assigned episodes model known sales windows. The simulation uses
fixed data and no random draws.

`normalize_events` consolidates repeated event IDs. `discover_candidates`
joins equal objects within an inclusive 30-second window. The complete-data
recall target is at least 0.99. The numerator counts planted pairs with
evidence for a promotional item. The denominator is ten, even if a terminal
loses its event times. The [tests](../tests/test_discovery_validation.py)
also verify all 60 planted pair-by-day matches exactly once. Offer labels
are reserved for scoring retrieval and never used to rank pairs.

Each method has ten review slots. Ties use sorted terminal labels. Precision
at ten is the number of planted pairs selected divided by ten, counting
unused slots as zero. The report gives the number returned separately.

* **Matches** counts every matched event pair.
* **Rarity** sums the package's inverse-frequency weights once per distinct
  matched product. Only positive scores enter the review list.
* **Repeat** counts distinct shared episodes with at least one product seen
  at fewer than all terminals. At least two episodes are required.

For group recovery, `candidate_groups` proposes components and overlapping
neighborhoods. Rank each proposal by the sum of qualifying repeat counts over
internal pairs. Take one positive-scoring proposal, breaking ties by sorted
membership. This favors larger groups. The comparison uses membership Jaccard
(intersection over union) and F1 (twice the intersection divided by the sum
of sizes). When both sets are empty, both scores are undefined. Recall is
undefined when no campaign is planted. JSON uses `null` for these cases.

## Results and failure cases

| Scenario | Candidate recall | Matches @10 | Rarity @10 | Repeat @10 | Group Jaccard | Group F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Discovery | 1 | 0.70 | 0.70 | 1 | 1 | 1 |
| Duplicate every campaign scan | 1 | 0.70 | 0.70 | 1 | 1 | 1 |
| Lose one member's six campaign timestamps | 0.60 | 0.60 | 0.60 | 0.60 | 4/5 | 8/9 |
| Future, same members every seven or nine days | 1 | 0.70 | 0.70 | 1 | 1 | 1 |
| Future, two replacement members | 1 | 0.30 | 0.30 | 0.30 | 3/7 | 0.60 |

The complete and duplicate cases have identical normalized evidence.
Missing occurrence times exclude six events. The repeat rule then returns
six pairs and leaves four slots unused. The three clearance pairs consume
three slots under both match count and rarity on complete data.

Discovery ends on day 35. The three alternative futures begin on day 42,
after the last discovery observation, with disjoint event and episode IDs.
Freeze the discovery pair lists and group before examining any future.
For each future, measure their agreement with its planted labels. The
`recurring_in_period` field separately counts frozen pairs with repeated
support there. Candidate recall audits a fresh join in that period. It stays
at one after two replacements even though only three frozen pairs remain
correct. The alternative futures reuse dates and do not constitute independent
replicates. The cadence change preserves the number of episodes.

**Shared schedules can still dominate.** A universal schedule alone returns
zero repeat nominations, as does adding the single clearance episode. Now
remove only the opening scans of one terminal while retaining its inventory
scans. The opening item appears at 23 of 24 terminals. The repeat rule fills
all ten slots with false positives and selects a spurious 23-terminal group.

These are deterministic retrieval checks for one small design. The budget
equals the number of planted pairs. Product coverage, episode definitions
and label tie breaks can change the outcome. The scores carry no p-values,
error-rate guarantee, identity attribution or authorization for action.
