# Compatibility with 0.2.0

The public time-series API uses a wide, regularly resampled frame. Its
observations are bins. Long event records can carry repeated observations of
the same episode, which require a separate unit of analysis. The two
interfaces can coexist without converting one to the other.

[Three small fixtures](../tests/test_compatibility_contract.py) record the
behavior of revision `82fafe378db019a4b447faf47ea2a1b1c8203eb1`.

- Two identical traces and a singleton form a three-pair family. A fourth
  trace with a gap retains its descriptive overlap but contributes no test.
  The fixtures check repeated circular shifts, the plus-one denominator,
  BH and BY, inclusion at the graph cutoff, and seeded tuple replay.
- The queue follows dispatch by 45 seconds. In the dispatch row the lag is
  negative. A one-minute window admits just one bin on either side of zero.
- An initial active bin has no observable onset. A later onset within range
  of two others can match only once. The legacy onset reference remains
  exploratory.

Run `python -m pytest -q tests/test_compatibility_contract.py` for the small
checks. The [method notes](method.md) state the assumptions for interpreting
these quantities. These regression checks cannot establish calibration for
a new statistic or a new observation process.
