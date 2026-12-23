# Choosing methods for short histories and graph recovery

Search snapshot, 23 December 2026. The [two independent comparisons](validation-07.md)
decide adoption. Search counts document coverage only.

## Candidate sources

- Scanned all 300,161 links in the [Papers with Code archive](https://huggingface.co/datasets/pwc-archive/links-between-paper-and-code/tree/56cc5c1938678c33dedebf5f74fc4e62e2c35381).
  The case-insensitive title filter below matched 424 links, 339 distinct
  titles and 379 repositories. The archive marked 293 links official.
  Titles can miss indirect applications and can collide.
- Searched public forge indexes for probability calibration and community
  detection. The broad searches returned respectively 858 and 1,241 hits,
  of which 127 and 124 passed the topical screen. Searches overlap.
  GitHub and Gitee returned results. Access restrictions and service errors
  limited GitCode, GitFlic and Codeberg coverage.
- Screened Kaggle dataset and model metadata (220 and 79 distinct links)
  and Hugging Face datasets, models and Spaces (37, 60 and 87). Used
  first-page results on Kaggle and up to 100 per query on Hugging Face.
  The Kaggle notebook API required authorization. Public notebook search
  showed 51 results for streamflow and over 100 for community detection.
  This was a spot check. No third-party notebooks were executed.

```text
probabilit(y|ies) calibration|calibrat.{0,24}(probabilit|forecast)|rare[- ]event predict|extreme precipitation|streamflow forecast|flood forecast|community detection|community recovery|graph clustering|Louvain|Leiden algorithm|stochastic block model
```

Catalog queries covered streamflow, extreme precipitation, flood forecasting,
probability calibration, rare events, community detection, graph clustering,
stochastic block model, time series forecasting, graph partition, hydrology,
Louvain and Leiden algorithm.

## What informed the experiments

- [Beta calibration](https://proceedings.mlr.press/v54/kull17a.html)
  and the [reference code](https://github.com/betacal/python/tree/3a9dbb4bfa8b81ff1adbb979e1d6d4dbd8106ddc)
  address a probability mapping fitted to labeled data.
  [Calibration routines and tests](https://github.com/scikit-learn/scikit-learn/tree/db6cd10feea52df5cd35b126fb2212ced504e881/sklearn)
  motivated checking support explicitly. A quiet local month cannot
  estimate its own repeat probability reliably. The [30 rules](forecast-screen.md)
  test how much evidence to require from other processes before sharing.
- [Chronos-Bolt](https://huggingface.co/amazon/chronos-bolt-small)
  predicts time series quantiles. Neither this output nor a listing such
  as [TimesFM](https://www.kaggle.com/models/googleai/timesfm) establishes
  calibration for a joint binary outcome with missing observations.
  See the [earlier experiments](README.md). No weights were added here.
- [Consensus clustering](https://arxiv.org/abs/1203.6093) motivates
  combining partitions. [Leiden](https://arxiv.org/abs/1810.08473)
  addresses problems with within-group connectivity.
  Inspected [NetworkX](https://github.com/networkx/networkx/tree/b8ddbea92fd41f6c6086d73197922bceed6d9924)
  and [leidenalg](https://github.com/vtraag/leidenalg/tree/0677604967454952a41aff48fcc5e7f9b073349d)
  implementations and tests for seed and stopping behavior. The
  [20 candidates](community-selection.md) use the existing graph
  dependencies. [Overfitting in community detection](https://arxiv.org/abs/1802.10582)
  motivates measuring spurious partitions on random graphs separately.

The archive and listings supplied research leads. All performance claims
come from the linked experiments with public environmental measurements
or synthetic signals and graphs.
