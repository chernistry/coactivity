"""Experimental, opt-in fit with graph-level abstention for small networks.

Only explicit positive strengths and edges are used. This is a standalone
procedure. Returned numbers are local
to this run. Abstaining does not establish absence of structure.
"""

from __future__ import annotations

from collections import Counter
from math import comb, sqrt
from collections.abc import Hashable
from dataclasses import dataclass
import math
from numbers import Real

import networkx as nx
import numpy as np


@dataclass(frozen=True)
class Evidence:
    support: str
    active: int
    fitted_groups: int
    gain_per_node: float
    residual_dispersion: float
    variance_ratio: float


@dataclass(frozen=True)
class Decision:
    partition: dict[Hashable, int] | None
    reason: str
    evidence: Evidence | None = None


def _support(graph):
    """Choose ordinary adjacency or the stronger mode of log strengths."""
    if not isinstance(graph, nx.Graph) or graph.is_directed() or graph.is_multigraph():
        raise TypeError("Expected a simple undirected NetworkX graph")
    edges = []
    for u, v, value in graph.edges(data="weight"):
        if u == v:
            raise ValueError("Self-loops are unsupported")
        if isinstance(value, bool) or not isinstance(value, Real):
            raise ValueError("Expected explicit positive real strengths")
        try:
            w = float(value)
        except OverflowError as exc:
            raise ValueError("Strength exceeds float range") from exc
        if not math.isfinite(w) or w <= 0:
            raise ValueError("Expected finite positive strengths")
        edges.append((u, v, math.log(w)))
    logs = np.sort(np.array([w for _, _, w in edges]))
    m = len(logs)
    minimum = max(3, round(0.05 * m))
    cut = None
    # Compare one location with two ordered locations sharing a variance.
    # Include the log proportions of both classes to penalize spurious cuts.
    if m >= 2 * minimum and logs.std() > 1e-8:
        k = np.arange(minimum, m - minimum + 1)
        sums = np.cumsum((logs - logs.mean()) / logs.std())[k - 1]
        ratio = np.maximum(1e-8, 1 - sums**2 / (k * (m - k)))
        gain = -0.5 * m * np.log(ratio) + k * np.log(k / m) + (m - k) * np.log1p(-k / m)
        gain[logs[k] == logs[k - 1]] = -np.inf
        i = int(gain.argmax())
        if gain[i] > 2 * math.log(m):
            cut = logs[k[i]]
    g = nx.Graph()
    g.add_nodes_from(graph)
    g.add_edges_from((u, v) for u, v, w in edges if cut is None or w >= cut)
    return g, "topology" if cut is None else "upper_mode"


def _initial(vectors, k):
    """Pivot on residual leverage, then cluster rows of the normalized basis."""
    x = vectors[:, :k]
    residual = x.T.copy()
    pivots = []
    for _ in range(k):
        norms = (residual**2).sum(axis=0)
        pivot = int(norms.argmax())
        z = residual[:, pivot] / math.sqrt(norms[pivot])
        residual -= np.outer(z, z @ residual)
        pivots.append(pivot)
    u = x / np.maximum(1e-12, np.linalg.norm(x, axis=1))[:, None]
    labels = (u @ u[pivots].T).argmax(axis=1)
    for _ in range(12):
        member = np.eye(k)[labels]
        centers = (member.T @ u) / np.maximum(1, member.sum(axis=0)[:, None])
        nxt = (u @ centers.T - 0.5 * (centers**2).sum(axis=1)).argmax(axis=1)
        if np.array_equal(labels, nxt):
            break
        labels = nxt
    return labels


def _rates(a, labels):
    member = np.eye(labels.max() + 1)[labels]
    sizes = member.sum(axis=0)
    within = (sizes @ sizes - len(a)) / 2
    outside = len(a) * (len(a) - 1) / 2 - within
    internal = (member * (a @ member)).sum() / 2
    external = a.sum() / 2 - internal
    p, q = (internal + 0.5) / (within + 1), (external + 0.5) / (outside + 1)
    ll = (
        internal * np.log(p)
        + (within - internal) * np.log1p(-p)
        + external * np.log(q)
        + (outside - external) * np.log1p(-q)
    )
    entropy = -sizes @ np.log(np.maximum(1, sizes) / len(a))
    return p, q, member, sizes, ll - 0.90 * entropy


def _refine(a, labels):
    """Greedy single-vertex moves for fixed rates. Refit rates after each pass."""
    n = len(a)
    for _ in range(5):
        p, q, member, _, _ = _rates(a, labels)
        if p <= q:
            break
        penalty = math.log((1 - q) / (1 - p))
        rate = penalty / (math.log(p / q) + penalty)
        score = (a - rate * (1 - np.eye(n))) @ member
        moved = np.zeros(n, dtype=bool)
        for _ in range(n):
            change = score.max(axis=1) - score[np.arange(n), labels]
            change[moved] = -np.inf
            i = int(change.argmax())
            if change[i] < 1e-8:
                break
            old, new = labels[i], int(score[i].argmax())
            labels[i] = new
            moved[i] = True
            score[:, old] -= a[:, i] - rate
            score[:, new] += a[:, i] - rate
        if not moved.any():
            break
    return labels


def _starts(a, d):
    # The Bethe Hessian suggests a starting dimension. Searching higher
    # dimensions allows weak modes of small groups to enter the fit.
    r = math.sqrt(max(1.01, (d @ d) / d.sum() - 1))
    h = np.linalg.eigvalsh(np.diag(d + r * r - 1) - r * a)
    rank = max(2, int((h < 0.6).sum()))
    scale = np.sqrt(d + 0.05 * d.mean())
    values, vectors = np.linalg.eigh(a / scale[:, None] / scale[None, :])
    for k in range(rank, min(rank + 3, len(d))):
        if values[-k] - values[-k - 1] > 1e-8:
            yield _initial(vectors[:, ::-1], k)
    if rank == 2:
        # Degree and spectral centrality can suggest unequal splits even
        # when the small group's direction is poorly resolved.
        for x in (d, np.abs(np.linalg.eigh(a)[1][:, -1])):
            for cut in np.quantile(x, [0.15, 1 / 3, 0.5]):
                if x.min() < cut:
                    yield (x >= cut).astype(int)


def _partition(g, proposal):
    # Enforce connectivity on the actual support. Unsupported vertices are
    # distinct singletons. An isolate alone cannot trigger an offer.
    internal = nx.Graph()
    internal.add_nodes_from(g)
    internal.add_edges_from((u, v) for u, v in g.edges if proposal[u] == proposal[v])
    groups = list(nx.connected_components(internal))
    if sum(len(group) >= 2 for group in groups) < 2:
        return None
    return {node: c for c, group in enumerate(groups) for node in group}


def _propose(graph: nx.Graph) -> Decision:
    """Return a new connected partition or abstain, leaving the input unchanged.

    This experimental alternative accepts a simple undirected graph with
    explicit finite positive weights. Higher values mean stronger ties.
    Use for small graphs only. Dense decompositions require quadratic
    memory and cubic time. Preserve insertion order and software versions
    for replay. Membership and group count carry no confidence guarantees.
    """
    g, support = _support(graph)
    active = [u for u, degree in g.degree if degree]
    n = len(active)
    if n < 4:
        return Decision(None, "no_edge_support" if not n else "insufficient_support")
    if g.number_of_edges() == n * (n - 1) // 2:
        return Decision(None, "complete_support")
    # Exact disjoint cliques have no residual variance to test.
    components = [c for c in nx.connected_components(g) if len(c) > 1]
    if len(components) > 1 and all(
        len(c) >= 3 and all(g.degree[u] == len(c) - 1 for u in c) for c in components
    ):
        labels = {u: i for i, c in enumerate(components) for u in c}
        return Decision(_partition(g, labels), "disjoint_cliques")
    a = nx.to_numpy_array(g, nodelist=active, weight=None)
    d = a.sum(axis=1)
    best = None
    try:
        for start in _starts(a, d):
            y = _refine(a, start)
            p, q, _, sizes, score = _rates(a, y)
            if p > q and np.count_nonzero(sizes >= 2) >= 2:
                if best is None or score > best[0] + 1e-8:
                    best = score, y, sizes, p, q
    except np.linalg.LinAlgError:
        return Decision(None, "solver_unavailable")
    if best is None:
        return Decision(None, "no_assortative_fit")
    score, y, sizes, p, q = best
    density = d.mean() / (n - 1)
    null = (
        n
        * (n - 1)
        / 2
        * (density * math.log(density) + (1 - density) * math.log1p(-density))
    )
    gain = (score - null) / n
    size = sizes[y]
    expected = (size - 1) * p + (n - size) * q
    noise = ((size - 1) * p * (1 - p) + (n - size) * q * (1 - q)).mean()
    residual = ((d - expected) ** 2).mean() / noise
    ratio = d.var() / (noise + expected.var())
    evidence = Evidence(
        support,
        n,
        int(np.count_nonzero(sizes)),
        float(gain),
        float(residual),
        float(ratio),
    )
    if gain <= 0.06:
        return Decision(None, "insufficient_gain", evidence)
    lower = max(0.55, 1 - 2 * math.sqrt(2 / n))
    if not (lower < residual < 1.85 and lower < ratio < 1.85):
        return Decision(None, "degree_mismatch", evidence)
    partition = _partition(g, dict(zip(active, y)))
    return Decision(partition, "offer" if partition else "unsupported_split", evidence)


@dataclass(frozen=True)
class Diagnostic:
    triangles: int
    reference: float
    excess: float


def _anticipate(sizes, internal, external):
    """Mean triangles for fixed labels and uniformly placed edge counts."""
    n = sum(sizes)
    w = sum(comb(x, 2) for x in sizes)
    b = comb(n, 2) - w
    if not (0 <= internal <= w and 0 <= external <= b):
        raise ValueError("Incompatible counts")

    def chance(m, capacity, k):
        return comb(m, k) / comb(capacity, k) if capacity >= k else 0.0

    same = sum(comb(x, 3) for x in sizes)
    two = sum(comb(x, 2) * (n - x) for x in sizes)
    three = comb(n, 3) - same - two
    return (
        same * chance(internal, w, 3)
        + two * chance(internal, w, 1) * chance(external, b, 2)
        + three * chance(external, b, 3)
    )


def _diagnostic(graph, partition):
    support, _ = _support(graph)
    sizes = list(
        Counter(partition[v] for v, degree in support.degree if degree).values()
    )
    internal = sum(partition[u] == partition[v] for u, v in support.edges)
    expected = _anticipate(sizes, internal, support.number_of_edges() - internal)
    triangles = sum(nx.triangles(support).values()) // 3
    return Diagnostic(triangles, expected, (triangles - expected) / sqrt(1 + expected))


def _checked_partition(graph):
    """Optional research diagnostic for small graphs, returning decision and audit.

    This only withholds block fits with unusually high triangle closure.
    The reference treats fitted labels as fixed and does not preserve degrees.
    Its scale is heuristic, with no standard error or significance interpretation.
    """
    fit = _propose(graph)
    if fit.partition is None:
        return fit, None
    detail = _diagnostic(graph, fit.partition)
    if detail.excess > 2.5:
        return Decision(None, "excess_closure", fit.evidence), detail
    return fit, detail


def _seed_pairs(w, labels):
    """Extract adjacent pairs whose joint move to an empty group improves fit."""
    n = len(w)
    idx = np.arange(n)
    left, right = np.where(np.triu(w > 0, k=1))
    pair = w[left, right]
    scores = w @ np.eye(n)[labels]
    counts = np.bincount(labels, minlength=n)
    for _ in range(n):
        empty = np.flatnonzero(counts == 0)
        if not len(empty):
            break
        old = scores[idx, labels]
        # For a pair already together, remove its double-counted contribution.
        gain = pair * (1.0 + (labels[left] == labels[right])) - old[left] - old[right]
        pick = int(gain.argmax())
        if gain[pick] <= 1e-8:
            break
        new = empty[0]
        for i in (left[pick], right[pick]):
            source = labels[i]
            scores[:, source] -= w[:, i]
            scores[:, new] += w[:, i]
            counts[source] -= 1
            counts[new] += 1
            labels[i] = new


def _consolidate(w, labels, penalty):
    """Greedy vertex and whole-group moves with an entropy cost."""
    n = len(w)
    idx = np.arange(n)
    sizes = np.bincount(labels, minlength=n)
    m = np.arange(2 * n + 2)
    cost = penalty * m * np.log(np.maximum(1, m))
    increment = np.diff(cost)
    for _ in range(3):
        scores = w @ np.eye(n)[labels]
        for _ in range(2 * n):
            score = scores + increment[sizes]
            score[idx, labels] = scores[idx, labels] + increment[sizes[labels] - 1]
            gain = score.max(axis=1) - score[idx, labels]
            i = int(gain.argmax())
            if gain[i] <= 1e-8:
                break
            old, new = labels[i], int(score[i].argmax())
            labels[i] = new
            sizes[old] -= 1
            sizes[new] += 1
            scores[:, old] -= w[:, i]
            scores[:, new] += w[:, i]

        links = np.eye(n)[labels].T @ scores
        merged = False
        for _ in range(n):
            gain = (
                links
                + cost[sizes[:, None] + sizes[None, :]]
                - cost[sizes[:, None]]
                - cost[sizes[None, :]]
            )
            np.fill_diagonal(gain, 0)
            i, j = np.unravel_index(gain.argmax(), gain.shape)
            if gain[i, j] <= 1e-8:
                break
            merged = True
            labels[labels == j] = i
            sizes[i] += sizes[j]
            sizes[j] = 0
            links[i] += links[j]
            links[:, i] += links[:, j]
            links[j] = 0
            links[:, j] = 0
            links[i, i] = 0
        if not merged:
            break


def _strength_evidence(weights, support, labels):
    """Working log odds of co-membership from ties and missing ties.

    Estimate conditional edge frequencies on the unpruned graph. Approximate
    the two modes of log strength by normals with common variance. The upper
    mode is associated with within-block edges. No confidence interpretation.
    """
    seen = weights > 0
    p, q, *_ = _rates(seen.astype(float), labels)
    u, v = np.where(np.triu(seen, 1))
    strong = support[u, v] > 0
    values = np.log(weights[u, v])
    high, low = values[strong].mean(), values[~strong].mean()
    variance = np.mean((values - np.where(strong, high, low)) ** 2)
    center = (high + low) / 2
    # Bound the numerical effect of a degenerate mode with repeated weights.
    variance = max(variance, 1e-6 * (high - low) ** 2, 1e-16)
    ll = (values - center) * (high - low) / variance
    out = np.full(weights.shape, math.log((1 - p) / (1 - q)))
    out[u, v] = out[v, u] = math.log(p / q) + ll
    np.fill_diagonal(out, 0.0)
    return out


def _fit(support, graph, mode, initial):
    nodes = list(support)
    labels = np.array([initial[u] for u in nodes])
    a = nx.to_numpy_array(support, nodelist=nodes, weight=None)
    p, q, _, sizes, _ = _rates(a, labels)
    if p <= q:
        return initial
    if mode == "topology":
        # Pair extraction can fragment already well-supported groups.
        # Use log(m) as a connectivity heuristic on the excess degree of
        # the second largest group, so one large group cannot decide alone.
        m = np.partition(sizes, -2)[-2]
        if (m - 1) * (p - q) >= math.log(m):
            return initial

    # Retain the structural baseline as a starting point in sparse fits.
    volume = sizes[labels]
    if volume.std() >= 0.2 * volume.mean():
        scale = math.log(p * (1 - q) / (q * (1 - p)))
        threshold = math.log((1 - q) / (1 - p)) / scale
        evidence = a - threshold
        np.fill_diagonal(evidence, 0)
        penalty = 0.5 / scale
        if mode == "upper_mode":
            evidence -= 0.5 * (
                nx.to_numpy_array(graph, nodelist=nodes, weight=None) - a
            )
            penalty = 1.0 / scale
        _seed_pairs(evidence, labels)
        _consolidate(evidence, labels, penalty)
    result = _partition(support, dict(zip(nodes, labels))) or initial
    if mode != "upper_mode":
        return result

    # An edge in the lower mode can change the objective, never connectivity.
    weights = nx.to_numpy_array(graph, nodelist=nodes)
    log_odds = _strength_evidence(weights, a, np.array([initial[u] for u in nodes]))
    labels = np.array([result[u] for u in nodes])
    _consolidate(log_odds, labels, 1.0)
    return _partition(support, dict(zip(nodes, labels))) or result


def partition(graph):
    """Return connected groups on retained support or None on abstention.

    Input is a simple undirected NetworkX graph. Every edge requires an
    explicit finite positive weight with larger values meaning stronger
    ties. The graph is unchanged and unsupported vertices are singletons.
    Dense matrices and cubic-time calculations limit this to small graphs.
    """
    decision, _ = _checked_partition(graph)
    if decision.partition is None or decision.reason == "disjoint_cliques":
        return decision.partition
    support, mode = _support(graph)
    refined = _fit(support, graph, mode, decision.partition)
    # Refinement can change the triangle reference. Preserve the accepted
    # initial partition when the new one would fail the same screen.
    if refined != decision.partition and _diagnostic(graph, refined).excess > 2.5:
        return decision.partition
    return refined
