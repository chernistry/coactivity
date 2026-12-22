# Indexed content comparisons

Use `indexed_content_candidates` to find repeated material across reviewed
origins within one supplied public or enriched-public corpus. A similarity
match can reflect a shared template, campaign or upstream publication.
The directed view records resolved occurrence order only. Neither view
establishes authorship, copying, identity, intent or coordination.

## Synthetic example

Two stores publish the same offer after a campaign. A mirror repeats the
first listing. An earlier store published a different offer in the same
category and layout. The example hashes are invented.

```python
from coactivity.content_index import indexed_content_candidates
from coactivity.plugins import PluginSpec
from coactivity.schema import Event, SCHEMA_VERSION, TimeQuality

def listing(key, second):
    t = f"2025-01-01T12:00:{second:02d}Z"
    return Event(key, "unit-" + key, t, t, "listing",
                 provenance_id="receipt-" + key,
                 time_quality=TimeQuality("event", 1))

rows = [listing(key, second) for second, key in enumerate("cabm")]
run = indexed_content_candidates(
    rows,
    source_ids={"a": "store-A", "m": "store-A", "b": "store-B", "c": "store-C"},
    texts={"a": "weekend offer", "b": "WEEKEND offer",
           "c": "holiday bundle", "m": "weekend offer"},
    media_hashes={"a": "0000000000000000", "m": "0000000000000000",
                  "b": "0000000000000003"},
    media_spec=PluginSpec("synthetic64", "1", SCHEMA_VERSION,
                          ("fixed illustrative bits",), "Apache-2.0"),
    strata={row.event_id: ("category-1", "layout-1") for row in rows},
    audit=True,
)

assert len(run.publications) == 3
match, = run.matches
assert match.event_ids == ("a", "b") and match.order == "before"
text, media = match.signals
assert text.matching_sources == (2, 2) and text.available_sources == 3
assert media.similarity == 62 / 64 and media.rarity_weight == 0
assert match.control.available_sources == 1 and match.control.match_rate == 0
assert run.audit.eligible_pairs == 3 and run.audit.recall == 1
assert run.lineage[0].status == "candidate_only"
```

The missing hash for store C removes that store from the media denominator.
The one eligible text control did not match. This small sample cannot rule
out the shared campaign.

## Migration and scope

The [original helper](content-and-process.md) keeps its event-level output,
custom local scorer and existing pair limits. To switch to indexed search,
import the function above, supply the same events and reviewed `source_ids`,
and restrict every side mapping to IDs in those events. A run accepts one
namespace, layer and access tier. First-party content is excluded. Apply
that same access boundary to all supplied representations and the result.

* Group mirrors and syndicated copies under one source. The mapping is
  an assumption. Distinct URLs, transports or observations do not justify
  independent source labels. The index compares only different sources.
* Repeated observations from one origin collapse when exact fingerprint,
  raw text, media hash and stratum agree, including absence, with either
  an exact fingerprint or nonblank text present. A perceptual collision
  alone keeps observations separate. Each publication lists all event and
  provenance IDs in corresponding order. Its first ID identifies it in
  matches. Counts always use distinct origins within a method.
* `matches` retains every passing signal on a publication pair. A resolved
  pair gives one `lineage` edge with priority exact fingerprint, text,
  then media. The edge references both representative receipts. Match
  and edge IDs join in the same order. Multiple predecessors can remain.
* The earliest occurrence time represents a repeated publication only
  when every member has an event clock. Otherwise comparisons involving
  it remain `unresolved_clock`. Exact ties and gaps smaller than the
  largest declared precision remain `tie` and `unresolved_precision`.
  Missing precision adds zero tolerance. Only `before` creates an edge.
  Input order and observation times cannot break ties. Explicit parents
  never participate in similarity scoring.
* Returned records retain source labels, IDs, exact fingerprint labels,
  clock metadata, thresholds, extractor declaration and limits. They omit
  raw text, media hashes and stratum names. Keep all input materials and
  mappings with their authorized local receipts for replay. A result
  alone cannot reconstruct the corpus.

## Search, weighting and controls

Exact fingerprints use equality buckets. For text, the inclusive
`min_similarity` threshold defaults to 0.8 on NFKC-normalized, case-folded
word sets. Empty sets are unavailable. For a set of size `n`, find the
smallest integer `k` with `k/n >= min_similarity`. A passing pair must
share at least `k` tokens from that set. Under one global order by document
frequency then token, its first shared token must lie in the first
`n - k + 1` positions of each set. Only those prefixes need indexing.

For media, supply 16 hexadecimal digits per available 64-bit perceptual
hash from a single declared local extractor. A `PluginSpec` records that
extractor's version, assumptions and license. No plugin or model runs.
With `max_hamming=r` in 0–63 (default 4), at least one of `r + 1` disjoint
blocks must agree for distance at most `r`. Media similarity is
`1 - distance/64`. This threshold is separate from text similarity.
The join verifies every candidate using the complete representations.
It cannot detect similarity absent from the supplied features.

For each method, count the distinct sources matching each endpoint
directly, including its own origin. If these counts are `k1, k2` and `N`
sources have that representation, the descriptive rarity weight is
`1 - max(k1, k2)/N`. Multiplying by similarity gives
`weighted_similarity`. A ubiquitous template therefore gets zero weight.
Counts include the full corpus, even when clocks are missing. A chain
of pairwise matches never becomes an equivalence class.

Predeclare optional `strata[event_id] = (topic, template)`. For a resolved
pair in the same stratum, the control uses the primary method. Count
distinct third origins with that representation and at least one
publication in the same stratum unambiguously earlier than the later
endpoint. Each such origin contributes one hit if any eligible publication
matches that endpoint. The ratio is descriptive. Missing or different
strata, unresolved order and absence of eligible origins have separate
statuses and a null rate. This comparison does not adjust for every
exposure or support significance claims.

## Resource limits and audit

`IndexLimits` defaults to 100,000 events, 4,000,000 input text characters,
100,000 distinct cross-origin candidate pairs and 5,000,000 work units.
Work counts one unit per posting inserted and visited, one per verification
plus the smaller token-set size, and one per publication visited in a
control scan. These counts exclude preprocessing and sorting. Dense
templates, permissive thresholds and large control strata can still require
quadratic work. A limit violation raises `ContractError` without a partial
result. Partitioning changes denominators and can hide cross-partition
matches.

For small fixtures, `audit=True` checks every cross-origin publication pair
with the same exact verifiers outside the index. All unordered publication
pairs must fit `max_pairs` separately and the verifications share the work
budget. Recall counts reference positives recovered with all method scores.
It is null when there are no positives. A value below one indicates an
index discrepancy. This checks candidate retrieval only. It cannot measure
semantic accuracy or validate the supplied source mapping.
