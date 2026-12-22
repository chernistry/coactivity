# Testing prespecified sequence motifs

Use `coactivity.motifs.motif_run` for an opt-in CAP-MOTIF test of contiguous
event types. The existing `coactivity.experimental.sequence_motifs` discovery
scan remains descriptive. For a pattern discovered in a scan, evaluate it
on independent, unused episodes. Reusing selected episodes can invalidate
the probabilities even when the submitted patterns receive a correction.

## Specify the workflow first

Supply a complete mapping from episode ID to chronological slot labels.
Within an episode only positions with the same label may exchange event
types. Different episodes never exchange events. Reserve distinct labels
for fixed stages. Labels and pattern alternatives must follow the known
process design before inspecting event order. A repeated label permits
exchange even if another stage intervenes.

```python
from datetime import datetime, timedelta, timezone

from coactivity.motifs import motif_run
from coactivity.schema import Event, TimeQuality

base = datetime(2030, 1, 1, tzinfo=timezone.utc)
slots = {str(i): ("intake", "routing", "optional", "optional") for i in range(8)}
rows = []
for i in range(8):
    for j, kind in enumerate(("open", "assign", "verify", "save")):
        t = base + timedelta(minutes=i, seconds=j)
        rows.append(
            Event(
                f"{i}-{j}",
                "queue",
                t,
                t,
                kind,
                episode_id=str(i),
                time_quality=TimeQuality("event", 1),
            )
        )

run = motif_run(
    rows,
    [("open", "assign")],
    episode_slots=slots,
    coverage_complete=True,
)
(result,) = run.results
assert result.support.episodes == 8
assert result.p_value == result.q_value == 1
assert result.null_model.parameters["enumeration_size"] == 256
```

Every permissible assignment keeps the mandatory first two stages.
Incorrectly allowing just those two positions to exchange in each episode
would instead yield p = 1/256 for the same workflow. Clock precision,
actor-specific permissions, known dependencies and mandatory transitions
must inform the design. If no plausible exchange group exists, retain the
descriptive count.

## Reference and family

The statistic is the number of episodes containing the pattern at least once.
A match cannot cross an episode boundary. The first matching window supplies
the witness IDs for each supporting episode. The effect is the observed count
minus the mean count across the reference. A prespecified pattern can have
zero support and still receive a p-value of one.

The reference assumes joint invariance under all permitted within-episode
type permutations. It holds chronological positions and the event-type
multiset within each episode and block fixed. Same-label slots need not
be genuinely interchangeable. A common scheduler or unrecorded production
rule can invalidate the reference. Alignment is the highest permitted claim.

The exact denominator is the product of the factorials of the block sizes,
including repeated values as labeled positions. The inclusive upper tail
counts identity. Above `exact_limit` the function samples independent
uniform permutations with replacement using NumPy PCG64. All patterns
receive the same assignments. The sampled probability is
`(exceedances + 1) / (permutations + 1)`. The default is 999 draws with
seed zero. Set `exact_limit=0` to force sampling.

Benjamini–Yekutieli adjusts across every submitted pattern, including
different lengths. Each pattern needs at least `min_episodes` complete
episodes long enough to hold it. This threshold defaults to two and depends
only on slot lengths. Unavailable cells contribute one to the adjustment
and report absent estimates and probabilities. A correction cannot rescue
an invalid exchangeability assumption or omitted searches.

## Coverage, scope and costs

Supply normalized, unique events in one namespace, layer and source.
Use occurrence clocks with known precision. Adjacent events must be
farther apart than the larger precision of the two. Explicitly attest
coverage only after checking observation completeness independently.
A missing slot, unassigned event, unresolved order, unusable clock or
incomplete coverage makes the entire family unavailable. Inspect
`run.issues`. Extra episodes, duplicate event IDs and malformed designs
raise `ContractError`. The highest access tier applies before exclusions
to the run, issues, evidence and input snapshot. Access defaults to public.

For replay retain the records, slot mapping, full pattern list and settings.
Each result records the design digest, tested family size, method, support,
assumptions and reference counts. The input snapshot binds events in event
ID order. The [tests](../tests/test_motifs.py) check labeled enumeration,
independent sampled replay, missingness, scope and a fixed workflow.

Up to 128 unique patterns of length 2–8 are accepted, with up to 4,096
episodes, 256 slots per episode and 10,000 slots and events overall.
The exact limit is at most 40,320 and the draw limit is 100,000. The work
budget defaults to 20 million units, capped at 50 million. For the observed
panel and every reference assignment, it charges one unit per event plus
one per tested pattern and episode, plus the pattern length for each
possible start. Budget failures occur before matching or permutation.
