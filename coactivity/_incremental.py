"""Private, single-writer indexes for normalized EventLedger snapshots."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
import math

from coactivity.candidates import CandidateEvidence, CandidatePair, CandidateRun
from coactivity.ingest import InputLimitError
from coactivity.order import (
    OrderEvidence,
    OrderRun,
    _adjust,
    _analyze,
    _Arrival,
    _ordering,
    _Panel,
)
from coactivity.provenance import stable_id
from coactivity.schema import AccessTier, TimeKind


def _slot(event):
    if event and event.episode_id is not None and event.usable_event_time:
        return event.episode_id, event.actor_id
    return None


def _flags(event):
    missing = event.episode_id is None
    unusable = not missing and not event.usable_event_time
    return dict(
        excluded=int(not event.usable_event_time),
        missing=int(missing),
        unusable=int(unusable),
        batch=int(unusable and event.time_quality.kind == TimeKind.BATCH),
        inferred=int(event.time_quality.kind == TimeKind.INFERRED),
    )


def _increment(counter, key, by):
    counter[key] += by
    if not counter[key]:
        del counter[key]


def _assign(index, key, bucket):
    if bucket:
        index[key] = bucket
    else:
        index.pop(key, None)


class EventIndex:
    """Maintain incident window links and earliest-arrival order contributions."""

    def __init__(self, parameters, max_links, max_update_work):
        self.window = parameters["window_seconds"]
        self.minimum = parameters["min_support"]
        self.limit = parameters["max_comparisons"]
        self.max_links = max_links
        self.max_work = max_update_work
        self.namespace = "local"
        self.access_tier = AccessTier.PUBLIC
        self.actors = Counter()
        self.flags = Counter()
        self.objects = {}
        self.users = {}
        self.matches = {}
        self.links = self.comparisons = 0
        self.slots = {}
        self.arrivals = {}
        self.repeats = Counter()
        self.signs = {}
        self.counts = {}
        self.fitted = {}
        self.order_comparisons = self.duplicates = 0
        self.last_work = self.last_order_pairs = self.last_candidate_pairs = 0

    def _incident(self, event, objects):
        """Only links touching this event can change. Count same-actor work too."""
        comparisons = 0
        matches = {}
        if event is None or not event.usable_event_time:
            return comparisons, matches
        for obj in objects:
            for peer in self.objects.get(obj, {}).values():
                if peer.event_id == event.event_id or not peer.usable_event_time:
                    continue
                if (
                    abs((event.event_time - peer.event_time).total_seconds())
                    > self.window
                ):
                    continue
                comparisons += 1
                if event.actor_id == peer.actor_id:
                    continue
                a, b = sorted((peer, event), key=lambda e: e.actor_id)
                pair = a.actor_id, b.actor_id
                key = obj, a.event_id, b.event_id
                matches[pair, key] = CandidateEvidence(
                    a.event_id,
                    b.event_id,
                    obj,
                    (a.event_time - b.event_time).total_seconds(),
                    a.episode_id if a.episode_id == b.episode_id else None,
                )
        return comparisons, matches

    def _stage_order(self, touched, event):
        """Re-elect changed (episode, actor) minima before computing any signs."""
        slots, arrivals, changes = {}, {}, {}
        comparisons = self.order_comparisons
        for ep, actor in touched:
            bucket = self.slots.get((ep, actor), {}).copy()
            bucket.pop(event.event_id, None)
            if (ep, actor) == _slot(event):
                bucket[event.event_id] = event
            slots[ep, actor] = bucket
            if ep not in arrivals:
                arrivals[ep] = self.arrivals.get(ep, {}).copy()
            if bucket:
                first = min(bucket.values(), key=lambda e: (e.event_time, e.event_id))
                arrivals[ep][actor] = _Arrival(
                    first.event_time,
                    first.event_id,
                    first.time_quality.precision_ms or 0,
                    first.time_quality.kind == TimeKind.INFERRED,
                )
            else:
                arrivals[ep].pop(actor, None)
        for ep, members in arrivals.items():
            before, after = len(self.arrivals.get(ep, {})), len(members)
            comparisons += (after * (after - 1) - before * (before - 1)) // 2
        if comparisons > self.limit:
            raise InputLimitError("order_comparison_limit_exceeded")
        for ep, actor in touched:
            members = arrivals[ep]
            for peer in self.arrivals.get(ep, {}).keys() | members.keys():
                if actor == peer:
                    continue
                pair = a, b = tuple(sorted((actor, peer)))
                if a not in members or b not in members:
                    if ep in self.signs.get(pair, {}):
                        changes[pair, ep] = None
                else:
                    x, y = members[a], members[b]
                    sign = _ordering(
                        x.event_time - y.event_time, max(x.precision_ms, y.precision_ms)
                    )
                    # Tier and namespace are bound to the entire run at materialization.
                    changes[pair, ep] = (x.event_id, y.event_id, sign)
        return slots, arrivals, changes, comparisons

    def update(self, old, event):
        """Stage all fallible computation and validate final sizes before mutation."""
        if len(event.object_ids) > self.max_links:
            raise InputLimitError("ledger_object_link_limit_exceeded")
        prior, current = (old.objects if old else ()), event.objects
        links = self.links + len(current) - len(prior)
        if links > self.max_links:
            raise InputLimitError("ledger_object_link_limit_exceeded")
        # Changes to receipt metadata or access alone leave both joins intact.
        previous_slot, next_slot = _slot(old), _slot(event)
        touched = {previous_slot, next_slot} - {None}
        if (
            old
            and previous_slot == next_slot
            and old.event_time == event.event_time
            and old.time_quality == event.time_quality
        ):
            touched.clear()
        rescan = old is None or (
            prior,
            old.actor_id,
            old.episode_id,
            old.event_time,
            old.usable_event_time,
        ) != (
            current,
            event.actor_id,
            event.episode_id,
            event.event_time,
            event.usable_event_time,
        )
        work = len(prior) + len(current)
        if rescan:
            work += sum(len(self.objects.get(obj, ())) for obj in (*prior, *current))
        work += sum(
            1 + len(self.slots.get((ep, a), ())) + len(self.arrivals.get(ep, ()))
            for ep, a in touched
        )
        if work > self.max_work:
            raise InputLimitError("ledger_update_work_limit_exceeded")

        removed, before = self._incident(old, prior) if rescan else (0, {})
        added, after = self._incident(event, current) if rescan else (0, {})
        comparisons = self.comparisons - removed + added
        if comparisons > self.limit:
            raise InputLimitError("candidate_comparison_limit_exceeded")
        delta = Counter(pair for pair, _ in after)
        delta.subtract(pair for pair, _ in before)
        total = len(self.matches)
        for pair, difference in delta.items():
            previous = len(self.matches.get(pair, ()))
            total += int(previous + difference > 0) - int(previous > 0)
        if total > 100_000:
            raise InputLimitError("candidate_pair_limit_exceeded")
        slots, arrivals, changes, order_total = self._stage_order(touched, event)
        new_tier = max(
            (self.access_tier, event.access_tier), key=list(AccessTier).index
        )
        old_flags = _flags(old) if old else {}
        new_flags = _flags(event)

        # Commit staged deltas. No validation, hashing or external hooks below.
        self.namespace, self.access_tier = event.namespace, new_tier
        self.last_work, self.last_candidate_pairs = work, len(delta)
        self.links, self.comparisons = links, comparisons
        self.flags.subtract(old_flags)
        self.flags.update(new_flags)
        if old:
            _increment(self.actors, old.actor_id, -1)
            for obj in prior:
                del self.objects[obj][old.event_id]
                _increment(self.users[obj], old.actor_id, -1)
                if not self.objects[obj]:
                    del self.objects[obj], self.users[obj]
        self.actors[event.actor_id] += 1
        for obj in current:
            self.objects.setdefault(obj, {})[event.event_id] = event
            self.users.setdefault(obj, Counter())[event.actor_id] += 1
        for pair, key in before:
            del self.matches[pair][key]
            if not self.matches[pair]:
                del self.matches[pair]
        for (pair, key), evidence in after.items():
            self.matches.setdefault(pair, {})[key] = evidence

        self.order_comparisons = order_total
        self.last_order_pairs = len({pair for pair, _ in changes})
        if not touched and next_slot:
            self.slots[next_slot][event.event_id] = event
        for slot, bucket in slots.items():
            _assign(self.slots, slot, bucket)
            self.duplicates -= self.repeats.pop(slot, 0)
            if len(bucket) > 1:
                self.repeats[slot] = len(bucket) - 1
                self.duplicates += len(bucket) - 1
        for ep, members in arrivals.items():
            _assign(self.arrivals, ep, members)
        for (pair, ep), value in changes.items():
            self.fitted.pop(pair, None)
            observations = self.signs.setdefault(pair, {})
            counts = self.counts.setdefault(pair, Counter())
            previous = observations.pop(ep, None)
            if previous:
                counts[previous[2]] -= 1
            if value:
                observations[ep] = value
                counts[value[2]] += 1
            if not observations:
                del self.signs[pair], self.counts[pair]

    def candidates(self, n_events):
        actors = tuple(sorted(self.actors))
        pairs = []
        for (a, b), links in sorted(self.matches.items()):
            evidence = tuple(links[key] for key in sorted(links))
            objects = sorted({item.object_id for item in evidence})
            episodes = {
                item.episode_id for item in evidence if item.episode_id is not None
            }
            candidate_id = stable_id(
                "pair", {"namespace": self.namespace, "actors": [a, b]}
            )
            rarity = sum(
                math.log((len(actors) + 1) / (len(self.users[obj]) + 1))
                for obj in objects
            )
            pairs.append(
                CandidatePair(
                    candidate_id, a, b, evidence, len(objects), len(episodes), rarity
                )
            )
        warnings = {"discovery_only", "shared_exposure_and_schedules_not_tested"}
        if self.flags["excluded"]:
            warnings.add("unusable_event_times_excluded")
        if self.flags["inferred"]:
            warnings.add("inferred_event_times")
        return CandidateRun(
            tuple(pairs),
            actors,
            float(self.window),
            n_events,
            self.flags["excluded"],
            self.comparisons,
            tuple((obj, len(self.users[obj])) for obj in sorted(self.users)),
            tuple(sorted(warnings)),
            self.namespace,
            self.access_tier,
        )

    def order(self, n_events):
        warnings = {
            warning
            for key, warning in (
                ("missing", "missing_episode"),
                ("unusable", "unusable_event_time"),
                ("batch", "batch_time_excluded"),
            )
            if self.flags[key]
        }
        # Cache pair-local fits only. Global warnings, taint and BY can change
        # even when a pair's own observations are untouched.
        panel = _Panel(
            self.arrivals,
            self.repeats,
            n_events,
            self.flags["missing"],
            self.flags["unusable"],
            (),
            self.namespace,
            self.access_tier,
        )
        pairs = []
        for pair, values in sorted(self.signs.items()):
            fit = self.fitted.get(pair)
            if fit is None:
                items = [
                    OrderEvidence(ep, *value, self.namespace, self.access_tier)
                    for ep, value in sorted(values.items())
                ]
                fit = _analyze(panel, pair, items, self.minimum, "by")
            elif fit.access_tier != self.access_tier:
                evidence = tuple(
                    replace(e, access_tier=self.access_tier) for e in fit.evidence
                )
                fit = replace(fit, evidence=evidence, access_tier=self.access_tier)
            self.fitted[pair] = fit
            if warnings:
                fit = replace(fit, warnings=tuple(sorted(warnings.union(fit.warnings))))
            pairs.append(fit)
        pairs, family = _adjust(pairs, "by")
        return OrderRun(
            pairs,
            n_events,
            panel.n_missing_episode,
            panel.n_unusable_time,
            self.duplicates,
            len(pairs),
            family,
            tuple(sorted(warnings)),
            self.namespace,
            self.access_tier,
        )
