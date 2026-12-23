# Confirming forecast and graph improvements

## Design

The current mixture stays the default. Evaluate 30 prospective alternatives
for one-year joint probabilities on the three previously seen panels and
20 graph alternatives against the existing Louvain partition on synthetic
graphs. List every variant and its development scores. Select one method
per task, record each choice and its exact parameters before opening new
outcomes or labels. Test once. Record failures as well as gains.

- **Forecast.** Compare the chosen method with the direct model on unused
  daily river pairs and weather stations, excluding prior sites. Keep the
  same years, targets, exposure and rolling forecasts as the one-year
  study. Require lower cold-month river log loss at the paired 99% level,
  lower Brier score at 95%, a smaller absolute count error and no detected
  weather harm at 95%. The failed general continuation method stays in the
  historical record. Do not substitute another method after scoring.
- **Communities.** Use undirected weighted non-personal graphs. Compare
  blind recovery with the shipped seeded Louvain method. No algorithm sees
  the planted groups or their number. Require a positive lower paired 99%
  bound for mean adjusted Rand index on fresh graph replicates. Include
  disconnected components, degree heterogeneity, unequal groups, noise,
  isolates and random graphs without planted structure. Check for spurious
  certainty separately. Membership estimates convey no causal information.
- **Release.** Keep the existing interfaces and make winners opt-in.
  Report benchmark costs, adverse cases and reproduction commands.
  Verify one exact candidate independently and require both CI workflows.
  Release notes explain what changed, who benefits, how to try it and
  when to avoid it. Keep original release dates, tags, binaries and
  checksums intact.
