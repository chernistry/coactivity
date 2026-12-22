"""A fixed synthetic latency reference check. Run as python -m examples.calibrate_latency."""

from datetime import datetime, timedelta, timezone
import json

import numpy as np
from scipy.stats import binomtest

from coactivity.latency import conditional_latency_run


def calibrate(replicates=200):
    """Compare independent responses and a planted common delay pattern."""
    base = datetime(2026, 1, 1, tzinfo=timezone.utc)
    starts = {f"incident-{j:02}": base + timedelta(hours=j) for j in range(20)}
    data, shifts = np.random.SeedSequence(931).spawn(2)
    generator = np.random.Generator(np.random.PCG64(data))
    seeds = np.random.Generator(np.random.PCG64(shifts))
    hits = {"independent_delays": 0, "common_delay_plus_one": 0}
    for _ in range(replicates):
        left = generator.integers(0, 120, size=len(starts))
        independent = generator.integers(20, 140, size=len(starts))
        for law, right in zip(hits, (independent, left + 1)):
            events = [
                dict(
                    episode_id=episode,
                    actor_id=service,
                    event_id=f"{episode}-{service}",
                    event_time=start + timedelta(seconds=int(delay)),
                    time_quality={"kind": "event"},
                )
                for (episode, start), a, b in zip(starts.items(), left, right)
                for service, delay in (("cache", a), ("queue", b))
            ]
            (pair,) = conditional_latency_run(
                events,
                starts,
                permutations=199,
                random_state=int(seeds.integers(2**31)),
            ).pairs
            hits[law] += int(pair.pvalue <= 0.05)
    return {
        law: dict(
            hits=count,
            replicates=replicates,
            interval_95=tuple(binomtest(count, replicates).proportion_ci()),
        )
        for law, count in hits.items()
    }


if __name__ == "__main__":
    print(json.dumps(calibrate(), sort_keys=True, indent=2))
