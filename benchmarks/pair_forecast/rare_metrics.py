"""Fixed low-risk calibration bins and paired uncertainty for rare events."""

import numpy as np

EDGES = np.array([0, 0.0025, 0.005, 0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.64, 1.0])


def metrics(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    if (
        not y.size
        or y.ndim != 1
        or y.shape != p.shape
        or not np.isin(y, (0, 1)).all()
        or not ((0 <= p) & (p <= 1)).all()
    ):
        raise ValueError("Expected observed binary outcomes and finite probabilities")
    bins = np.searchsorted(EDGES[1:-1], p, side="right")
    reliability = []
    for i in np.unique(bins):
        sel = bins == i
        n = int(sel.sum())
        hits = int(y[sel].sum())
        expected = float(p[sel].sum())
        reliability.append(
            dict(
                lower=float(EDGES[i]),
                upper=float(EDGES[i + 1]),
                n=n,
                positive=hits,
                expected=expected,
                predicted=expected / n,
                observed=hits / n,
            )
        )
    logp = np.clip(p, 1e-12, 1 - 1e-12)
    return dict(
        n=len(y),
        positive=int(y.sum()),
        mean=float(p.mean()),
        bias=float((p - y).mean()),
        brier=float(np.mean((p - y) ** 2)),
        logloss=float(-np.mean(y * np.log(logp) + (1 - y) * np.log1p(-logp))),
        ece=sum(abs(r["expected"] - r["positive"]) for r in reliability) / len(y),
        reliability=reliability,
    )


def paired(y, p, baseline, groups):
    """Resample independent streams or whole calendar months, with replacement."""
    if not (
        y.shape == p.shape == baseline.shape == groups.shape and y.ndim == 1 and len(y)
    ):
        raise ValueError("Expected aligned nonempty pairs")
    loss = (p - y) ** 2 - (baseline - y) ** 2
    _, group = np.unique(groups, return_inverse=True)
    mass = np.bincount(group, weights=loss)
    counts = np.bincount(group)
    rng = np.random.default_rng(3201)
    draws = []
    for _ in range(20):
        idx = rng.integers(0, len(mass), size=(100, len(mass)))
        draws.extend(mass[idx].sum(1) / counts[idx].sum(1))
    return dict(
        delta=float(loss.mean()), interval95=np.quantile(draws, [0.025, 0.975]).tolist()
    )
