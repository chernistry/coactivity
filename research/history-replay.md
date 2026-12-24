# Replaying the history and two-signal studies

## What is fixed

- The first [protocol](history-length.md) through the simulation design
  and [site manifest](history-sites.json) are preserved from local
  commit `9fe856cf866f580f4100ab49f5a9ac26fafe4141`.
- The second [protocol](two-signals.md) through the stress-test design,
  the draft four-factor implementation and [site manifest](channel-sites.json)
  were frozen in local commit `1678cbfb085a602085ff112e4f4c08dc71700b29`.
  The development screen compared variants through 2019. Only the second
  panel provides new evidence about that choice.
- The present runner includes a safeguard for fitting peers without
  consulting their later target availability. In a synthetic regression,
  hiding a peer's entire scoring year used to change another series'
  model. Replaying the first study after fixing this left all recorded
  results unchanged at eight significant digits. Only the runner hash
  changed in the reports. Both selections are computed from unrounded
  paired differences.
- After selection the direct estimator moved into the package. The
  four-factor prototype remains in `channel_methods.py`. The second replay
  adds diagnostics for the selected fit. It checks its probabilities against
  the original vectorized calculation at absolute tolerance 1e-10 plus
  relative tolerance 1e-8. Checks cover common dates, all rolling lengths,
  the fixed diagnostic and eligible simulated days. The extra comparisons
  and parameter checks have no vote in selection.
- The published 0.6.0 training, stress, weather and local calibration JSON
  and network asset were reproduced byte for byte before the extension.

## Offline replay

Use Python 3.12.15 with NumPy 2.5.5 and SciPy 1.18.1 to match the reports.
From the source root install the project in a separate environment. The
history and two-signal studies need only the package dependencies. The
older neural training studies have their own [requirements](../benchmarks/pair_forecast/requirements.txt).

The shell commands assume cached public archives in an external folder
`$DATA` and an empty output folder `$OUT`. Use one file per station
(`ID.dly`) and per gauge (`ID.rdb`). No archive is downloaded by the study
commands. Score only the declared IDs. Run both simulations without any
archive files by using just the lines with the simulation argument.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
B=benchmarks/pair_forecast
python "$B/check_history.py"
python "$B/check_channels.py"
python "$B/history_study.py" public --workers 3 --sites research/history-sites.json \
  --weather "$DATA/history" --rivers "$DATA/rivers/confirmation" --out "$OUT/first"
python "$B/history_study.py" simulation --workers 3 --out "$OUT/first"
python "$B/channel_study.py" public --workers 3 --sites research/channel-sites.json \
  --weather "$DATA/channels/weather" --rivers "$DATA/channels/rivers" --out "$OUT/second"
python "$B/channel_study.py" simulation --workers 4 --out "$OUT/second"
python "$B/verify_history.py" --research research --history "$OUT/first" --channels "$OUT/second"
```

Each study writes `weather.json`, `rivers.json`, `selection.json` and
`simulation.json`. Compare to [history-results](history-results/) and
[channel-results](channel-results/). Check source and input hashes before
comparing metrics. Library versions, CPU arithmetic and archive revisions
can change the last digits. In the first simulation the shared protocol
header also describes the public analysis. The simulation itself has four
lengths, uses stream resampling within seed, and has no 20-year result.
The second simulation resamples whole groups of ten.

Some sources changed after the reports were written. The reports keep the
digests of the sources that first made them. [replays.json](replays.json) has
a record for every report in the `*-results` folders: the digest of each
repository file the study imports, taken when a new run on the same inputs
gave the same report. Only source digests and library versions may differ.
The tests compare the records with the current files, so a changed source
needs a new run:

```sh
python -m benchmarks.replays --archives "$DATA" --out "$OUT/replays"
```

Add `--only NAME` for a single study. The [onset study](onset-feedback.md)
reads version 1 of its data set from `$DATA/onset/climateshift75.zip`. The
[river study](fresh-rivers.md) reads `$DATA/fresh-rivers`, the folder that
`river_data.py` fills. Both need only the package dependencies.

`verify_history.py` checks inputs and results, not sources. The scripts that
select later panels are not part of these runs. Tests cover their rules.

## Reconstructing a cache

Only the selection scripts, the nesting check (`nested.py`) and the service
comparison (`compare_usgs.py`) use network access. The first read the public
[GHCN-Daily archive](https://www.ncei.noaa.gov/pub/data/ghcn/daily/)
and [USGS daily values](https://api.waterdata.usgs.gov/ogcapi/v1/collections/daily).
`COACTIVITY_USGS_API=legacy` selects the older
[water services](https://waterservices.usgs.gov/), which will shut down on
22 February 2027. An optional `API_USGS_PAT` key raises the request limit.
The site catalogs still come from the older service, so a reconstruction
after that date needs the cached catalogs.

On 23 December 2026 the new API was compared with the archived files for 24
gauges of 12 committed pairs, 2000–2025
([script](../benchmarks/pair_forecast/compare_usgs.py), [result](usgs-comparison.json)).
All 12 label digests were equal. It
had no value on three gauge-days where the archive has one: 02236500 on
2022-04-12, 01472157 on 2025-04-01 and 09306200 on 2025-12-04.

The scripts reuse
existing files. For a fresh reconstruction keep the downloaded catalogs
and new manifests separately and compare them with both committed
manifests. A changed selection or input is a different replay.

```sh
python "$B/history_sites.py" --catalogs "$DATA/catalogs" --weather "$DATA/history" \
  --rivers "$DATA/rivers" --out "$OUT/first-sites.json"
python "$B/channel_sites.py" --first research/history-sites.json --catalogs "$DATA/catalogs" \
  --weather "$DATA/channels/weather" --rivers "$DATA/channels/rivers" --out "$OUT/second-sites.json"
```

The manifests preserve public station and gauge identifiers, selection
decisions and content digests. They cannot recover older versions of
third-party archives. Source measurements and local caches are excluded
from the distribution, apart from a few public-domain USGS values in
[usgs-comparison.json](usgs-comparison.json) and `tests/data`.

## Reproduce the one-year experiment

The [protocol](short-history.md) was committed at
`e8d60bffd098bca35f7ed4cdc454447ffa2a1b07`. The scoring code and estimator
were committed at `cd7c65ac1e51956dad9f8e4fca80a63dda80d5ae`.
The [third manifest](short-sites.json) binds the earlier two selections,
38 catalog snapshots and each selected daily file. It contains no
event-based screening. Use the same environment and thread limits as
the first two panels. The new data directory holds `weather/*.dly` and
`rivers/*.rdb`. The replay checks each selected file before use. It
does not fetch missing data.

```sh
B=benchmarks/pair_forecast
python "$B/short_study.py" public --data "$DATA/short" --out "$OUT/third"
python "$B/short_study.py" simulation --workers 4 --out "$OUT/third"
python -m pytest -q tests/test_short_reports.py tests/test_continuation.py
```

The tests check the committed aggregates. Compare the two regenerated
JSON files with [the saved results](short-results/). The simulation's
group arrays contain eligible days, changed days, true probability mass,
then sums of predicted probabilities, excess log loss and squared error
for the direct and continuation fits in that order. No raw measurements
are distributed. To rebuild the selection with the original catalog
snapshots and the public providers, use the following command. It may
download daily records. Check for archive changes before comparing runs.

```sh
python "$B/short_sites.py" --first research/history-sites.json \
  --second research/channel-sites.json --catalogs "$DATA/catalogs" \
  --weather "$DATA/short/weather" --rivers "$DATA/short/rivers" \
  --out "$OUT/short-sites.json"
```
