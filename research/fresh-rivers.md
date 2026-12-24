# Repeat forecasts on rivers outside the United States

The continuation rule of 0.7.0 also helps on rivers that played no part in its design. On 396 river pairs in 20
countries it lowered log loss by 10.2% against the direct two-signal model. This counts **cold** days only: days in a
month that had no joint event the year before. A simpler rule without peer conditions lowered it by 13.8%. It is now
available as `forecast_continuation(..., rule="simple")` and had a lower log loss than the 0.7.0 rule over all pairs
together. On days on which the conditions of the 0.7.0 rule held, the 0.7.0 rule was slightly more accurate. Neither
rule was shown to beat the default mixture on the days it changes. A third candidate, `spell`, failed one of its four
checks and is not shipped.

## Why a second test
The [first test](forecast-screen.md) of the released rule used 25 river pairs in the United States. It compared only
with `all_signals`, 73% of the gain came from 2023, and in three pairs one gauge lies downstream of the other. This
test adds the default mixture and a simple rule as comparisons, uses other countries, and has no such pair.

## Data
River pairs come from 20 countries whose rivers no earlier study here had used. Sites were chosen from catalogues
alone: area 130 to 12,950 km², partners at most 150 km apart, no gauge used twice, at most nine pairs per region.
[fresh-river-sites.json](fresh-river-sites.json) lists them and the number of gauges excluded for each reason.

| Stratum | Source | Pairs chosen | Pairs used | Regions chosen | Scored years |
|---|---|---:|---:|---:|---|
| England | [Environment Agency](https://environment.data.gov.uk/hydrology/), OGL v3 | 63 | 41 | 7 | 2000-2024 |
| France | [Hub'Eau](https://hubeau.eaufrance.fr/page/api-hydrometrie), Licence Ouverte 2.0 | 176 | 28 | 22 | 2000-2025 |
| Australia | [CAMELS-AUS v2](https://doi.org/10.5281/zenodo.14289037), CC BY 4.0 | 67 | 54 | 10 | 2000-2021 |
| Brazil | [CAMELS-BR 1.2](https://doi.org/10.5281/zenodo.15025488), CC BY 4.0 | 65 | 36 | 8 | 2000-2024 |
| Canada | [GRDC-Caravan 0.6](https://doi.org/10.5281/zenodo.15349031), CC BY 4.0 | 63 | 55 | 17 | 2000-2020 |
| Central Europe | the same | 76 | 74 | 19 | 2000 to 2012-2022 |
| Nordic and Baltic | the same | 54 | 51 | 22 | 2000 to 2013-2022 |
| Southern Africa | the same | 50 | 32 | 13 | 2000 to 2018-2022 |
| Southern Europe (Spain) | the same | 12 | 9 | 6 | 2000-2017 |
| Other (New Zealand, Ireland) | the same | 25 | 16 | 10 | 2000 to 2020-2022 |

All files were retrieved on 23 December 2026. The [terms of each source](#data-licences), with the national terms behind
GRDC-Caravan, are listed at the end.

A pair is used if both gauges have a value on the same day on at least 90% of days, in 1990-1999 and again in the
scored years, and if the threshold is above zero and not tied. Of the 651 pairs 252 lacked data and three in South
Africa had no usable threshold. France lost most, 148 of 176. No pair was replaced. An event is a day on which both
flows reach their own 97.5% level of 1990-1999.

A second panel checks for harm on weather: 70 pairs of [GHCN-Daily](https://www.ncei.noaa.gov/products/land-based-station/global-historical-climatology-network-daily)
stations 50 to 150 km apart, with the same rule for daily maximum temperature. Each station is at least 50 km from every
station of the earlier studies. Only 11 pairs had enough data: six in Europe, three in Australia, one in Canada and one
in the United States.

## Forecasts compared
Every model is fitted on the year before. Released, simple and spell differ from direct only on cold days that follow a
joint event. The mixture is its own forecast on every day, so rules S3 and i compare it on the changed days only. The
stored report calls the released rule `g4e5`. Its `hybrid` takes the mixture on the days that the released rule changes
and direct on all others. On those days it equals the mixture, so it is not listed here.

| Name | Forecast |
|---|---|
| direct | `all_signals`, the two-signal model |
| released | `forecast_continuation` with the rule of 0.7.0, a repeat rate admitted by six conditions on other sites |
| mixture | the default online mixture |
| simple | the pair's own repeat rate, pulled toward the average of its country, without any condition |
| spell | the chance of one more day rises with the length of the current spell; one condition on the whole country |

`spell` was designed on the earlier United States river panels and on earlier hot-day and rain stations in several
countries. This is its first test on rivers outside the United States and on weather stations not used before.

## Rules and results
The rules were locked, with the code and the site lists, before any flow or temperature of these stations was read. The
test was scored once. Each interval draws regions within a stratum and calendar quarters shared by all strata, 200,000
times. A gain has to appear under five seeds; harm counts under one. The table shows the change in log loss and the
interval of the first seed. The other four agree on every result.

| Rule | Comparison | Requirement | Change | Interval | Result |
|---|---|---|---:|---|---|
| S1 | spell and direct | lower at 99% and by at least 5%; Brier score lower at 95% | -0.00390 (-11.8%) | [-0.00561, -0.00263] | met |
| S2 | spell and released | lower at 95% by at least 1%, or not worse: 95% interval reaches below zero and stays below +1% | -0.00051 (-1.7%) | [-0.00079, -0.00030] | met, lower |
| S3 | spell and mixture, days changed by spell | lower at 97.5% | -0.0347 | [-0.0460, -0.0227] | met |
| S4 | spell and simple | lower at 95% | +0.00067 (+2.3%) | [+0.00020, +0.00124] | **not met** |
| i | released and mixture, days changed by released | lower at 99.9% | -0.0151 | [-0.0470, +0.0308] | **not met** |
| ii | released and simple | lower at 99%, or only simple does harm on heat | +0.00118 (+4.2%) | [+0.00057, +0.00202] | **not met** |
| iii | released and direct | lower at 99%; Brier score lower at 95% | -0.00339 (-10.2%) | [-0.00495, -0.00223] | met |
| | simple and direct | the same as S1 | -0.00457 (-13.8%) | [-0.00623, -0.00328] | met |

`spell` would ship only if S1 to S4 all held, and only for river floods if it did harm on heat. Fewer than 200 changed
days or ten regions would have counted as too little data. If rule ii fails and simple passes the last row, simple is
recommended over the released rule.

A failed rule alone is not evidence of worse accuracy. On simulated panels with the effect seen earlier the chance to
pass S1 to S4 together was 50 to 66%, and 11 to 17% with the effect seen outside 2023. Both figures are optimistic.
Rule i almost never passed. For S4 and ii, however, the interval lies above zero: simple had the lower log loss.

### All cold days
There were 2,801,558 cold days with 28,236 joint events.

| Forecast | Log loss | Against direct | Brier score | Events expected |
|---|---:|---:|---:|---:|
| direct | 0.0331 | | 0.00751 | 16,603 |
| released | 0.0297 | -10.2% | 0.00641 | 22,617 |
| simple | 0.0285 | -13.8% | 0.00625 | 22,594 |
| spell | 0.0292 | -11.8% | 0.00624 | 23,748 |
| mixture | 0.0392 | +18.5% | 0.00685 | 70,544 |

All three rules still expect too few events. The mixture expects 2.5 times as many as occurred.

Simple was better than direct in all 20 countries, in each of the 26 years and on 362 of 396 pairs, worse on 32. The
released rule was better in 16 countries, in each year and on 328 pairs, worse on 56. The largest pair holds 3% of the
gain of simple and 5% of the gain of the released rule. Only 103 pairs, in England, France and Brazil, have data for
2023. There, that year has 4% of the cold days and 5% of each gain. Leaving out any one year, region or country changes
no result in the table of rules.

| Stratum | Cold days | Log loss, direct | Released | Simple | Spell |
|---|---:|---:|---:|---:|---:|
| England | 297,191 | 0.0530 | -4.2% | -6.3% | -4.7% |
| France | 236,702 | 0.0290 | -12.3% | -15.1% | -12.8% |
| Australia | 392,080 | 0.0295 | -11.2% | -10.8% | -11.3% |
| Brazil | 290,719 | 0.0299 | -13.8% | -14.2% | -14.9% |
| Canada | 383,025 | 0.0234 | -24.8% | -23.7% | -26.0% |
| Central Europe | 468,694 | 0.0390 | -6.4% | -11.7% | -9.1% |
| Nordic and Baltic | 323,003 | 0.0189 | -8.2% | -20.0% | -12.4% |
| Southern Africa | 238,784 | 0.0407 | -14.3% | -18.9% | -15.9% |
| Southern Europe (Spain) | 54,400 | 0.0333 | -0.3% | -17.2% | -8.1% |
| Other (New Zealand, Ireland) | 116,960 | 0.0418 | -4.2% | -13.2% | -5.8% |

### Why simple did better
The released rule and `spell` stay idle on many of the days that simple changes. This split was made after scoring and
no rule uses it. The last five columns are log loss.

| Cold days after a joint event | Days | Event continued | direct | released | simple | spell | mixture |
|---|---:|---:|---:|---:|---:|---:|---:|
| all, changed by simple | 28,127 | 62% | 1.138 | 0.801 | 0.683 | 0.749 | 0.657 |
| released acts | 21,933 | 64% | 1.068 | 0.635 | 0.654 | 0.615 | 0.650 |
| released idle | 6,194 | 55% | 1.388 | 1.388 | 0.784 | 1.225 | 0.682 |
| spell acts | 24,501 | 63% | 1.063 | 0.675 | 0.656 | 0.616 | 0.651 |
| spell idle | 3,626 | 52% | 1.648 | 1.648 | 0.867 | 1.648 | 0.696 |

Where its conditions hold, the released rule was slightly more accurate than simple. On the other 6,194 days it keeps
the direct forecast, which expected 20% on average while 55% continued. The conditions fail more often in countries with
few pairs or few events. In Australia and Canada they held in every year, and there the released rule was slightly
better than simple. `spell` was the most accurate rule where it acts and lost through its own condition.

On the 28,127 days that simple changes, the default mixture had the lower log loss, 0.657 against 0.683. The 95% interval
of the difference is [-0.003, +0.058]. A forecast that takes the mixture on these days and direct on all others was not
among the locked candidates.

### Long spells
Simple gives every day of a spell the same chance. For long spells that is too low.

| Days in the spell so far | Days | Continued | released | simple | spell | mixture |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 8,987 | 54% | 51% | 50% | 48% | 39% |
| 2 | 4,866 | 57% | 54% | 53% | 57% | 65% |
| 3 | 2,747 | 63% | 57% | 55% | 63% | 75% |
| 4 to 7 | 4,396 | 71% | 61% | 58% | 72% | 80% |
| 8 or more | 3,505 | 86% | 68% | 65% | 87% | 89% |

These are the days that `spell` changes, with the average forecast of each rule.

### Weather
No rule did detectable harm on the 11 heat pairs: no 95% interval of the change, in log loss or Brier score, lay
entirely above zero. Simple lowered log loss on their cold days by 12.8%, with a 95% interval of the change of
[-0.0118, -0.0012], and changed 883 days. One pair in the United States holds 72% of this gain and the year 2022 holds
61%, so it is weak evidence. The released rule changed 296 days, all in Europe, and `spell` 575, both without a clear
effect.

Rain was not part of this test. On the four earlier weather panels, where an event is a day with at least 25 °C and
25 mm of rain, simple changed log loss by -0.1% overall and made the Brier score 0.6% worse. The Brier score got worse on
each of the four. The released rule changed no forecast there. `spell` changed 24 forecasts, all on one of these panels,
and made them worse. On the earlier United States river panels, one large group each, the released rule was better on
three of four and simple on one. These panels are development data ([values](fresh-river-results/earlier-panels.json)).

## What follows
- `rule="simple"` is new and recommended for rare events that are known to persist, above all in small groups. `"peers"`
  stays the default, so results of 0.7.0 do not change. It also stays the safer choice in all other cases, because it
  first checks that events are rare in the group and persist at other places.
- The claim for the released rule is limited to a gain over the direct model on cold days of river floods.
- `spell` is not shipped. A version without its condition is a new idea and needs other data. So does a forecast that
  uses the mixture on the changed days.

## Limits
- The test is retrospective, and its years overlap those of the earlier panels. It tests other places, not later years.
- 255 of 651 pairs dropped out, almost all for missing data. Rivers with incomplete records may behave differently.
- Only cold days were scored. The results say nothing about other months.
- No pair has one gauge downstream of the other. In England and France gauges of two different pairs can be on one river.
- Some French series are reconstructed natural flows.
- Countries with few pairs fit their shared terms on few series. Results by country and stratum are descriptive.
- An event is a high flow relative to the 1990s of that gauge. It is not a flood warning level.
- This repository cannot prove that the rules were locked before the values were read.

## Repeat it
The download is about 5 GB and took 12 minutes. The study took 31 minutes with six processes on a busy laptop.
```sh
python -m pip install -e .
python benchmarks/fresh_rivers/river_data.py DATA
python benchmarks/fresh_rivers/river_study.py --data DATA --out results
```
The Environment Agency, Hub'Eau and GHCN-Daily can revise their records, so a later download can give slightly different
numbers. [fresh-river-files.json](fresh-river-files.json) holds the SHA-256 of each file of the scored run, under the
names that `DATA/downloads.json` uses.

These scripts are a copy of the locked code, rearranged to run from this repository. Forecasts, rules and intervals are
unchanged; the block `splits` was added, and the downloader now sends no more requests to a server that refuses one or is
still busy at the last try. The scored run read the same pairs from a list that also held the Belgian and Czech gauge
names; the study does not use names. The stored report [public.json](fresh-river-results/public.json) comes from this copy.
Its verdicts are those of the single scored run, and no number that both contain differs by more than a relative 1e-13.

## Data licences
No daily value is stored here. The site file holds catalogue details such as station numbers, names and areas, and the
reports hold aggregates. The catalogue details keep the terms of their sources and are not offered under Apache-2.0.

- England: contains public sector information of the Environment Agency licensed under the
  [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/).
- France: Hub'Eau, [Licence Ouverte 2.0](https://www.data.gouv.fr/pages/legal/licences/etalab-2-0).
- Australia, Brazil and the countries below: CAMELS-AUS v2 (Fowler, Zhang and Hou), CAMELS-BR 1.2 (Chagas and others) and
  GRDC-Caravan 0.6 (Färber and others), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- Weather stations: [GHCN-Daily](https://doi.org/10.7289/V5D21VHZ) of NOAA, described by
  [Menne and others (2012)](https://doi.org/10.1175/JTECH-D-11-00103.1). NOAA asks to cite both and names no other
  condition of use. Only station numbers are listed here.

Changes: stations were selected and paired, and only their catalogue details were copied. GRDC-Caravan as a whole is
under CC BY 4.0, but its licence files give national terms for flows, catchment outlines, gauge positions and gauge
names. The terms of Belgium and Czechia exclude commercial use, so the site file has no gauge names for these two
countries. It holds no flows, outlines or positions of any gauge. Its areas are those of the catalogues, and its
distances were computed from gauge positions. The terms by country, which also hold for the flows that the scripts
download:

| Country | Provider | Terms |
|---|---|---|
| Austria | Federal Ministry of Agriculture, Regions and Tourism | CC BY 4.0 |
| Belgium | Flanders Environment Agency, Flanders Hydraulics Research, L'hydrométrie en Wallonie | free to use, non-commercial |
| Canada | Water Survey of Canada | free to use; data source: Environment and Climate Change Canada ([licence](https://eccc-msc.github.io/open-data/en/licence/)) |
| Czechia | Czech Hydrometeorological Institute | [CC BY-NC-ND 3.0 CZ](https://creativecommons.org/licenses/by-nc-nd/3.0/cz/) |
| Estonia | Estonian Weather Service | open data; data source: Keskkonnaportaal.ee |
| Finland | Finnish Environment Institute | CC BY 4.0 |
| Germany | Federal Institute of Hydrology | open data |
| Iceland | Icelandic Meteorological Office | free to use |
| Ireland | Office of Public Works | CC BY 4.0 |
| Namibia | Ministry of Agriculture, Water and Forestry | free to use |
| New Zealand | National Institute of Water and Atmospheric Research | CC BY 4.0 |
| Norway | Water Resources and Energy Directorate | [CC BY 3.0 NO](https://creativecommons.org/licenses/by/3.0/no/) |
| South Africa | Department of Water and Sanitation | free to use |
| Spain | Centro de Estudios Hidrográficos | free to use |
| Sweden | Meteorological and Hydrological Institute | CC BY 4.0 SE |
| Switzerland | Federal Office for the Environment | free to use |
