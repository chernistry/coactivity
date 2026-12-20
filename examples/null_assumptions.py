"""Illustrate two circular-shift reference groups with exact enumeration."""

from fractions import Fraction

import numpy as np

HOURS_PER_DAY = 24
NOON = 12


def _noon_series(noon_counts: np.ndarray) -> np.ndarray:
    hourly = np.zeros((len(noon_counts), HOURS_PER_DAY), dtype=bool)
    hourly[:, NOON] = noon_counts != 0
    return hourly.ravel()


def _exact_jaccard_pvalue(left: np.ndarray, right: np.ndarray, step: int) -> Fraction:
    # Rotation fixes both activity totals, so ordering by intersection is
    # equivalent to ordering by Jaccard for these nonempty profiles.
    observed = np.count_nonzero(left & right)
    offsets = range(0, len(left), step)
    exceedances = sum(
        np.count_nonzero(left & np.roll(right, offset)) >= observed
        for offset in offsets
    )
    return Fraction(exceedances, len(offsets))


def _report(label: str, left_noon: np.ndarray, right_noon: np.ndarray) -> None:
    left = _noon_series(left_noon)
    right = _noon_series(right_noon)
    hourly = _exact_jaccard_pvalue(left, right, 1)
    daily = _exact_jaccard_pvalue(left, right, HOURS_PER_DAY)
    print(f"{label} — all hourly shifts p={hourly}, whole-day shifts p={daily}")


def main() -> None:
    days = 80
    rng = np.random.default_rng(700)

    # Independent positive counts leave a fixed binary noon profile per stream.
    left_counts, right_counts = rng.integers(1, 6, size=(2, days))
    _report("Independent noon counts", left_counts, right_counts)

    # The streams draw independently given the shared daily activity probability.
    day_probability = np.where(rng.random(days) < 0.5, 0.95, 0.15)
    left_active, right_active = rng.random((2, days)) < day_probability
    _report("Common day shocks", left_active, right_active)


if __name__ == "__main__":
    main()
