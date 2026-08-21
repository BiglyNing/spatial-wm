"""
Edge admissibility, shortest paths, and detour statistics (§3.3, §3.4).

The graph is built *over the sampled subset only*. That is the whole trick of the task:
the same pair receives different labels in different examples depending on which
stepping stones are present, which excludes pairwise memorization by construction
(§3.2, §10).

Edge (i, j) exists iff all three hold:

  1. Locality           -- j is among i's k nearest neighbours, or vice versa (union)
  2. Relative length cap -- gc_km <= alpha * subset median nearest-neighbour distance
  3. Water budget        -- water(i, j) <= W

Conditions 2 and 3 are deliberately orthogonal: the cap scales with local density, the
water budget does not, so a generous cap in a sparse region cannot purchase an ocean
crossing. `tests/test_graph.py` asserts this rather than trusting it.

Condition 3 has two forms, selected by `EdgeRules.water_rule`:

  "max" -- longest single over-water crossing <= W.  The design intent: narrow
           crossings are passable, open ocean is not, which is a statement about
           individual crossings.
  "sum" -- cumulative over-water length <= W.  The original implementation, kept as an
           ablation. It charges an edge for every inlet it grazes, so a coastal route
           past four separate 15 km inlets is rejected exactly as hard as one 60 km
           strait, and it penalizes long edges purely for being long -- a longer
           segment accumulates more grazing incidents. Every corpus generated before
           2026-08-16 used this form; shard metadata without a `water_rule` key means
           "sum" (see `EdgeRules.from_meta`).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from .geo import pairwise_haversine_km


@dataclass(frozen=True)
class EdgeRules:
    k: int = 6            # locality: k nearest neighbours, union convention
    alpha: float = 3.0    # relative length cap, in units of median NN distance
    w_km: float = 50.0    # water budget; 0 -> land only, inf -> no barriers (H4)
    water_rule: str = "max"   # "max": longest single crossing; "sum": cumulative

    def __post_init__(self):
        if self.water_rule not in ("max", "sum"):
            raise ValueError(f"water_rule must be 'max' or 'sum', got {self.water_rule!r}")

    def as_dict(self) -> dict:
        return {"k": self.k, "alpha": self.alpha, "w_km": self.w_km,
                "water_rule": self.water_rule}

    @classmethod
    def from_meta(cls, d: dict) -> "EdgeRules":
        """
        Rebuild the rules a corpus was generated under from its shard metadata.

        Metadata predating the max rule has no `water_rule` key, and those corpora were
        all generated cumulatively -- so absence means "sum" here, even though the
        constructor default is "max". Analysis code that re-derives subset graphs
        (behavioural reconstruction, probes) must use this rather than the bare
        constructor, or it will silently re-route the corpus it is auditing.
        """
        d = dict(d)
        d.setdefault("water_rule", "sum")
        return cls(**d)

    def water_index(self) -> int:
        """Which element of a `(gc, wet_sum, wet_max)` cache row this rule tests."""
        return 2 if self.water_rule == "max" else 1


@dataclass
class SubsetGraph:
    """Everything the generator needs about one sampled subset."""
    city_ids: np.ndarray        # [n] global city_id, defines local index order
    gc: np.ndarray              # [n, n] great-circle km
    wet: np.ndarray             # [n, n] over-water km *under the active water_rule*
    adj: np.ndarray             # [n, n] bool, admissible edges
    median_nn_km: float
    water_rule: str = "max"     # which reduction `wet` holds

    @property
    def n(self) -> int:
        return len(self.city_ids)

    def weight_matrix(self) -> csr_matrix:
        """Edge weight is the hop's great-circle length; barriers act through
        admissibility, not through a cost penalty."""
        w = np.where(self.adj, self.gc, 0.0)
        return csr_matrix(w)


def knn_union_mask(gc: np.ndarray, k: int) -> np.ndarray:
    """
    Boolean [n, n] mask of the k-nearest-neighbour graph under the union convention:
    keep (i,j) if j is one of i's k nearest *or* i is one of j's k nearest.

    Union rather than intersection because the mutual-kNN graph fragments badly at the
    edge of a cluster -- an isolated city would lose every edge exactly where the
    interesting detours are.
    """
    n = len(gc)
    d = gc.copy()
    np.fill_diagonal(d, np.inf)
    kk = min(k, n - 1)
    idx = np.argpartition(d, kk - 1, axis=1)[:, :kk]
    mask = np.zeros((n, n), dtype=bool)
    mask[np.arange(n)[:, None], idx] = True
    return mask | mask.T


def build_adjacency(gc: np.ndarray, wet: np.ndarray, rules: EdgeRules,
                    median_nn_km: float) -> np.ndarray:
    """Apply the three conditions. Returns a symmetric boolean adjacency.

    `wet` must already hold the reduction `rules.water_rule` names.
    """
    local = knn_union_mask(gc, rules.k)
    length_ok = gc <= rules.alpha * median_nn_km
    water_ok = wet <= rules.w_km
    adj = local & length_ok & water_ok
    np.fill_diagonal(adj, False)
    return adj & adj.T          # symmetry is not guaranteed by length_ok alone


def median_nn_distance(gc: np.ndarray) -> float:
    """Median nearest-neighbour distance of the subset -- the scale that condition 2
    is relative to."""
    d = gc.copy()
    np.fill_diagonal(d, np.inf)
    return float(np.median(d.min(axis=1)))


def candidate_mask(gc: np.ndarray, rules: EdgeRules, median_nn_km: float) -> np.ndarray:
    """
    Conditions 1 and 2 only -- locality and the relative length cap.

    Neither depends on water, so this mask can be computed first and the (expensive)
    over-water length evaluated *only* for the pairs that survive it. That is roughly
    an n*k set rather than an n^2 one: for n=60, k=6 it is ~350 pairs instead of 1770.
    """
    mask = knn_union_mask(gc, rules.k) & (gc <= rules.alpha * median_nn_km)
    np.fill_diagonal(mask, False)
    return mask & mask.T


def build_subset_graph(city_ids: np.ndarray, latlon: np.ndarray,
                       wet_lookup, rules: EdgeRules) -> SubsetGraph:
    """
    `latlon` is [n, 2] degrees for the subset.

    `wet_lookup(global_i, global_j)` is called only for candidate edges (see
    `candidate_mask`); the returned `wet` matrix is therefore populated on those
    entries and left at 0 elsewhere. It exists to justify `adj`, not as a general
    distance matrix -- do not read non-candidate entries.

    The lookup may return either `(wet_sum_km, wet_max_km)` -- what `WetCache.get`
    yields, minus the great-circle element -- in which case this function selects the
    element `rules.water_rule` names, or a bare float already reduced by the caller.
    Prefer the pair: it makes the rule the graph's decision rather than the caller's,
    which is the mismatch that would otherwise pass silently.
    """
    gc = pairwise_haversine_km(latlon)
    med = median_nn_distance(gc)
    cand = candidate_mask(gc, rules, med)

    wet = np.zeros_like(gc)
    if np.isfinite(rules.w_km):
        idx = rules.water_index() - 1      # into (wet_sum, wet_max)
        ii, jj = np.triu_indices(len(gc), k=1)
        keep = cand[ii, jj]
        for a, b in zip(ii[keep], jj[keep]):
            v = wet_lookup(int(city_ids[a]), int(city_ids[b]))
            wet[a, b] = wet[b, a] = v[idx] if isinstance(v, (tuple, list, np.ndarray)) \
                else v
    # w_km = inf is the H4 control: no barriers, so water is never consulted at all.

    adj = cand & (wet <= rules.w_km)
    np.fill_diagonal(adj, False)
    return SubsetGraph(city_ids=city_ids, gc=gc, wet=wet, adj=adj, median_nn_km=med,
                       water_rule=rules.water_rule)


# --------------------------------------------------------------------------
# Shortest paths
# --------------------------------------------------------------------------

def shortest_paths(g: SubsetGraph, source: int):
    """
    Dijkstra from one source within the subset.

    Returns (dist [n], predecessors [n]). Unreachable entries are inf / -9999.
    n <= 60, so this is microseconds -- the graph build dominates, not this.
    """
    dist, pred = dijkstra(g.weight_matrix(), directed=False, indices=source,
                          return_predecessors=True)
    return dist, pred


def path_to(pred: np.ndarray, source: int, target: int) -> list[int]:
    """Reconstruct source->target as local indices, or [] if unreachable."""
    if target == source:
        return [source]
    out = [target]
    cur = target
    while cur != source:
        cur = pred[cur]
        if cur < 0:
            return []
        out.append(cur)
    return out[::-1]


def on_path_exposure(g: SubsetGraph, source: int, dist: np.ndarray,
                     pred: np.ndarray) -> np.ndarray:
    """
    Per-city count of appearances as an *intermediate* city on a shortest path from
    `source` (§3.4).

    This, not raw appearance count, is the exposure measure the §6 analysis needs: a
    city far from every route receives gradient that says nothing about where it is.
    """
    counts = np.zeros(g.n, dtype=np.int32)
    for t in range(g.n):
        if t == source or not np.isfinite(dist[t]):
            continue
        p = path_to(pred, source, t)
        for v in p[1:-1]:           # endpoints are not "on path" for this purpose
            counts[v] += 1
    return counts


def detour_ratios(g: SubsetGraph, source: int, dist: np.ndarray) -> np.ndarray:
    """
    travel / straight-line, per destination. inf where unreachable, nan for the source.

    The distribution of this quantity across the corpus is Gate G2 (§3.4): if the mass
    sits at 1.0, the phenomenon has been removed rather than simplified.
    """
    gc = g.gc[source]
    with np.errstate(divide="ignore", invalid="ignore"):
        r = dist / gc
    r[source] = np.nan
    return r
