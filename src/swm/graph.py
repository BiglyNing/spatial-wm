"""
Edge admissibility, shortest paths, and detour statistics (§3.3, §3.4).

The graph is built *over the sampled subset only*. That is the whole trick of the task:
the same pair receives different labels in different examples depending on which
stepping stones are present, which excludes pairwise memorization by construction
(§3.2, §10).

Edge (i, j) exists iff all three hold:

  1. Locality           -- j is among i's k nearest neighbours, or vice versa (union)
  2. Relative length cap -- gc_km <= alpha * s(i, j), the reference scale
  3. Water budget        -- water(i, j) <= W

Condition 2 has two forms, selected by `EdgeRules.cap_mode`:

  "median"   -- s(i, j) = the subset's median nearest-neighbour distance, one scalar
                per subset.  The original rule.  Its defect (§20c, §21b) is that the
                statistic is computed on the *drawn* subset, so it tightens as n rises:
                a 9.5x swing in the realized cap between n=8 and n=500 at fixed radius.
                Every arm's n-dependence is confounded with a cap change.
  "winlocal" -- s(i, j) = f(s_i, s_j), where s_i is the mean great-circle distance from
                city i to its `cap_c` nearest neighbours *in the window pool* -- the
                fixed set of cities within the window radius of the centre, not the
                drawn subset.  Because the pool depends only on (centre, radius), the
                statistic cannot move with n: the same swing is 1.12x (§21b).  `cap_f`
                names the reduction f over the endpoint pair.  This is the cap of the
                §26h selected operating point.

`winlocal` needs a per-node statistic the subset alone does not determine, so it is
supplied by the caller as `s_win`; see `build_subset_graph`.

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


CAP_MODES = ("median", "winlocal")
CAP_REDUCTIONS = ("max", "min", "arith", "geo")


@dataclass(frozen=True)
class EdgeRules:
    k: int = 6            # locality: k nearest neighbours, union convention
    alpha: float = 3.0    # relative length cap, in units of the reference scale s
    w_km: float = 50.0    # water budget; 0 -> land only, inf -> no barriers (H4)
    water_rule: str = "max"   # "max": longest single crossing; "sum": cumulative
    cap_mode: str = "median"  # "median": subset median NN; "winlocal": window-referenced
    cap_c: int = 4            # winlocal: how many window-pool neighbours enter s_i
    cap_f: str = "max"        # winlocal: reduction f(s_i, s_j)

    def __post_init__(self):
        if self.water_rule not in ("max", "sum"):
            raise ValueError(f"water_rule must be 'max' or 'sum', got {self.water_rule!r}")
        if self.cap_mode not in CAP_MODES:
            raise ValueError(f"cap_mode must be one of {CAP_MODES}, got {self.cap_mode!r}")
        if self.cap_f not in CAP_REDUCTIONS:
            raise ValueError(f"cap_f must be one of {CAP_REDUCTIONS}, got {self.cap_f!r}")
        if self.cap_c < 1:
            raise ValueError(f"cap_c must be >= 1, got {self.cap_c}")

    @property
    def needs_window_stats(self) -> bool:
        """Whether `build_subset_graph` requires `s_win` from the caller."""
        return self.cap_mode == "winlocal"

    def as_dict(self) -> dict:
        return {"k": self.k, "alpha": self.alpha, "w_km": self.w_km,
                "water_rule": self.water_rule, "cap_mode": self.cap_mode,
                "cap_c": self.cap_c, "cap_f": self.cap_f}

    @classmethod
    def from_meta(cls, d: dict) -> "EdgeRules":
        """
        Rebuild the rules a corpus was generated under from its shard metadata.

        Metadata predating the max rule has no `water_rule` key, and those corpora were
        all generated cumulatively -- so absence means "sum" here, even though the
        constructor default is "max". Analysis code that re-derives subset graphs
        (behavioural reconstruction, probes) must use this rather than the bare
        constructor, or it will silently re-route the corpus it is auditing.

        `cap_mode` is handled the same way: metadata without the key predates the
        window-referenced cap, so absence means "median". Unlike `water_rule` this
        matches the constructor default, but it is set explicitly so that a later
        change of default cannot silently re-cap an old corpus.
        """
        d = dict(d)
        d.setdefault("water_rule", "sum")
        d.setdefault("cap_mode", "median")     # winlocal postdates these corpora too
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
    realized_cap_km: float = float("nan")
    """Mean of the length cap over the *locality* edges it adjudicates.

    Reported rather than alpha because alpha and the reference statistic are
    confounded -- alpha means different lengths under `median` and `winlocal`, and
    under `winlocal` it means different lengths in different vocabularies (§20f,
    §23a). The realized cap in km is the only quantity comparable across cap
    definitions, and it is the number the operating point is specified by."""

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
                    median_nn_km: float, s_win: np.ndarray | None = None) -> np.ndarray:
    """Apply the three conditions. Returns a symmetric boolean adjacency.

    `wet` must already hold the reduction `rules.water_rule` names.
    `s_win` is required when `rules.cap_mode == "winlocal"`.
    """
    local = knn_union_mask(gc, rules.k)
    length_ok = gc <= cap_matrix(gc, rules, median_nn_km, s_win)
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


def reduce_pair(s: np.ndarray, f: str) -> np.ndarray:
    """
    Lift a per-node scale `s` [n] to the per-edge reference `f(s_i, s_j)` [n, n].

    `max` is the operating point's choice: it lets the *sparser* endpoint set the
    budget, so an edge from a dense region out to an isolated city is judged by the
    isolated city's neighbourhood rather than being cut for leaving the cluster.
    """
    if f == "max":
        return np.maximum(s[:, None], s[None, :])
    if f == "min":
        return np.minimum(s[:, None], s[None, :])
    if f == "arith":
        return 0.5 * (s[:, None] + s[None, :])
    if f == "geo":
        return np.sqrt(np.outer(s, s))
    raise ValueError(f"unknown cap reduction {f!r}")


def window_scale(pool_latlon_rad: np.ndarray, rows_latlon_rad: np.ndarray,
                 c: int) -> np.ndarray:
    """
    `s_i` for each drawn city: mean great-circle distance to its `c` nearest
    neighbours **in the window pool**.

    The drawn cities are themselves members of the pool, so the first neighbour the
    query returns is self at distance 0 and is dropped -- querying k=c+1 and slicing
    [1:] is what makes this the c *other* nearest, matching `scripts/sweep_nr.py`.

    Both arguments are radians, as `BallTree(metric="haversine")` requires.
    """
    from sklearn.neighbors import BallTree
    from .cities import EARTH_R_KM
    tree = BallTree(pool_latlon_rad, metric="haversine")
    kq = min(c + 1, len(pool_latlon_rad))
    d, _ = tree.query(rows_latlon_rad, k=kq)
    if kq == 1:                      # degenerate pool: no other city to measure against
        return np.zeros(len(rows_latlon_rad))
    return d[:, 1:].mean(axis=1) * EARTH_R_KM


def cap_matrix(gc: np.ndarray, rules: EdgeRules, median_nn_km: float,
               s_win: np.ndarray | None = None) -> np.ndarray:
    """
    The per-edge length cap in km -- the right-hand side of condition 2.

    Returns an [n, n] array even in `median` mode, where every entry is the same
    scalar. Uniformity is deliberate: the callers downstream compare `gc <= cap` and
    the realized-cap instrumentation averages over locality edges, and both should be
    written once rather than branched on the mode.
    """
    if rules.cap_mode == "median":
        return np.full_like(gc, rules.alpha * median_nn_km, dtype=np.float64)
    if s_win is None:
        raise ValueError("cap_mode='winlocal' needs per-node window scales `s_win`; "
                         "pass them through build_subset_graph(s_win=...)")
    s_win = np.asarray(s_win, dtype=np.float64)
    if s_win.shape != (len(gc),):
        raise ValueError(f"s_win must have shape {(len(gc),)}, got {s_win.shape}")
    return rules.alpha * reduce_pair(s_win, rules.cap_f)


def candidate_mask(gc: np.ndarray, rules: EdgeRules, median_nn_km: float,
                   s_win: np.ndarray | None = None) -> np.ndarray:
    """
    Conditions 1 and 2 only -- locality and the relative length cap.

    Neither depends on water, so this mask can be computed first and the (expensive)
    over-water length evaluated *only* for the pairs that survive it. That is roughly
    an n*k set rather than an n^2 one: for n=60, k=6 it is ~350 pairs instead of 1770.

    `s_win` is required when `rules.cap_mode == "winlocal"` and ignored otherwise.
    """
    mask = knn_union_mask(gc, rules.k) & (gc <= cap_matrix(gc, rules, median_nn_km,
                                                           s_win))
    np.fill_diagonal(mask, False)
    return mask & mask.T


def build_subset_graph(city_ids: np.ndarray, latlon: np.ndarray,
                       wet_lookup, rules: EdgeRules,
                       s_win: np.ndarray | None = None) -> SubsetGraph:
    """
    `latlon` is [n, 2] degrees for the subset.

    `s_win` is the [n] per-node window scale condition 2 needs under
    `cap_mode="winlocal"`, in km, aligned with `city_ids`. It is the caller's job
    because it is a property of the *window*, not of the subset: the whole point of
    the mode is that the reference set is the pool the subset was drawn from, which
    the subset alone cannot recover. `swm.generate.Generator` computes it once per
    window (or reads it from a precomputed table); `window_scale` is the reference
    implementation. Passing it under `cap_mode="median"` is an error rather than a
    silent no-op, so that a caller who computed it cannot believe it was used.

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
    if s_win is not None and not rules.needs_window_stats:
        raise ValueError(f"s_win passed under cap_mode={rules.cap_mode!r}, which does "
                         "not use it -- the cap would silently ignore it")
    gc = pairwise_haversine_km(latlon)
    med = median_nn_distance(gc)
    local = knn_union_mask(gc, rules.k)
    cap = cap_matrix(gc, rules, med, s_win)
    cand = local & (gc <= cap)
    np.fill_diagonal(cand, False)
    cand &= cand.T

    # realized cap, over the locality edges the cap adjudicates -- computed here
    # because `local` is already in hand; recomputing it downstream would double the
    # k-NN cost, which is 32% of the generation budget (§27c).
    iu, ju = np.triu_indices(len(gc), k=1)
    le = local[iu, ju]
    realized = float(cap[iu, ju][le].mean()) if le.any() else float("nan")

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
                       water_rule=rules.water_rule, realized_cap_km=realized)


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
