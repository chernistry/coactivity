# Correct daily forecasts with past errors

`OnsetFeedback` adjusts the probabilities of another daily forecaster. Each
day it takes your forecast, returns a corrected one, and learns from the
outcomes once the day is closed. Use it for a panel of comparable series when
the expected number of events should match the observed number over months and
years. It is opt-in. No default, command or saved model uses it.

## Use it

For every series and day you need

* a probability made before the outcome is known, or NaN;
* the state of the day before: 0 for no event, a positive integer during an
  event, −1 for unknown;
* later, the outcome of the day and whether it was observed.

```python
from datetime import date
import numpy as np
from coactivity.calibration import OnsetFeedback

day = date(2025, 1, 1)
state = OnsetFeedback.start(3)  # three series, always in the same order
forecast, pending = state.issue(day, [.02, .25, np.nan], [0, 2, -1])
saved = pending.dumps()

# After the outcomes of the day are known:
pending = OnsetFeedback.loads(saved)
state = pending.advance(day, [0, 1, np.nan], [True, True, False])
saved = state.dumps()
```

Close every issued day before you issue the next one. For a day without data,
issue NaN forecasts with state −1 and close it with NaN outcomes and an
all-false mask. Replace the stored checkpoint atomically and keep one active
checkpoint per panel.

The checkpoint is versioned JSON. Loading checks its form. It cannot check
that the checkpoint belongs to your panel, so store the order of the series
and the time of the forecast next to it. Forecasts must use only what was
known at that time. The class cannot check this either.

## What it does

1. The log odds of the whole panel move by one common amount, learned with a
   memory of 180 days.
2. Probability moves between starts and repeats of events, learned from the
   errors on repeats with a memory of 365 days.
3. Start probabilities `p` move by a multiple of `p(1 − p)`, at most one
   third. The multiple is the sum of a persistent term and a recent term with
   a memory of 60 days. Both learn from the errors on all days and on starts.

Step 3 leaves forecasts of exactly 0 or 1 as they are, and all forecasts for
series that are in an event or whose state is unknown.

## Evidence

Step 3 was tested on 74 weather stations in four regions, 1981–2025. Its
constants were proposed on six other weather panels, but these stations
decided between two sets of them. The annual gap between expected and observed
starts fell to 9.2 per 10,000 station-days, from 16.6 with steps 1 and 2 and
29.5 with the 0.7.0 continuation forecast alone. Single probabilities did not
improve everywhere: in the eastern United States the log loss of starts rose
by 0.15%. [Data, rules and all results](../research/onset-feedback.md)

## Limits

* The correction was tested behind one upstream forecaster. Test it with yours.
* It needs a panel. With few events the correction stays small and slow.
* It corrects the level of the forecasts. It does not find out which series
  will have the event.
* Series with different causes of error should not share a panel.
