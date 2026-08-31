#!/usr/bin/env python3
"""
Task 43, Stage 1 -- FEASIBILITY ONLY. Nothing here trains anything.

The question. §30a established that the corpus admits a global 3-D frame (93.6% of
positive eigenvalue mass in three dimensions, 4.8% negative mass), so the blocked-region
probe failure (§29e, R^2 -1.02 to -1.55) is a fact about the models, not the task. The
proposed account is that the objective never asks for a global frame: every example is
one window, so no gradient relates a city in one region to a city in another.

This script asks whether an auxiliary example type that *would* ask for it can be built
at all, under the §26h operating point's edge rules, before any training budget is spent.

An auxiliary example is two dense clusters drawn from windows whose centres lie in
different blocked-region folds (`swm.probes.blocked_folds`, k-means k=5 on true xyz --
the same partition the probe holds out) and more than `--sep-min-km` apart, plus
connecting structure so that cross-cluster pairs can receive finite labels.

Three numbers decide feasibility, per §43's framing:

  junction connectivity -- the share of skeleton nodes with at least one admissible edge
      to a node outside their own cluster. "Own cluster" is the drawn cluster (A or B)
      whose centre the skeleton node is nearer to; "outside" is therefore any other drawn
      node -- the next skeleton node, or the far cluster. This is exactly the hop the
      k=6 rank test is predicted to refuse.
  cross-cluster label coverage -- the share of A x B pairs that receive a finite label.
      Reported two ways: `component`, the share lying in one connected component of the
      subset graph (source-independent, the design property), and `labelled`, the share
      of cross-side pairs the emitted single-source example actually labels (the gradient
      that is really delivered).
  acceptance and largest-component share -- under the operating point's own accept
      filter (reach >= 0.5(n-1), max detour >= 1.3), for comparison with 77.9% (§28b)
      and 0.803 (§26f).

Variants, all measured on the same three numbers:

  base -- thin skeleton line, k=6. The design as specified.
  a    -- `--k` raised for this example type only.
  b    -- dense corridor: the connecting band is sampled at a spacing matched to the
          clusters' own median nearest-neighbour distance rather than as a line.
  c    -- no geometric connector at all; cross-cluster pairs are supervised with their
          true full-graph distance under the §30a global proxy (realized cap 1,603 km as
          an absolute cap, k=6, W=50). Junction connectivity is undefined for this arm.

  python3 scripts/task43_crossregion.py --attempts 300
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from swm.cities import CityIndex, EARTH_R_KM                      # noqa: E402
from swm.geo import (WaterMask, WetCache, densify_great_circle,   # noqa: E402
                     pairwise_haversine_km)
from swm.graph import (EdgeRules, build_subset_graph, cap_matrix,     # noqa: E402
                       detour_ratios, knn_union_mask, shortest_paths,
                       window_scale)
from swm.locks import single_writer, write_json_guarded            # noqa: E402

RAW, CACHE, RUNS = ROOT/"data"/"raw", ROOT/"data"/"cache", ROOT/"runs"

# §26h / §28b selected operating point.
SEL_CITIES = "cities_cities15000_wdedup_pop50000.parquet"
SEL_ALPHA = 19.0247
SEL_CAP_KM = 1603.0


# --------------------------------------------------------------------------
# frame
# --------------------------------------------------------------------------

def gc_to_all(latlon_rad: np.ndarray, i: int) -> np.ndarray:
    """Great-circle km from city `i` to every city in the frame."""
    lat, lon = latlon_rad[:, 0], latlon_rad[:, 1]
    dlat, dlon = lat - lat[i], lon - lon[i]
    a = np.sin(dlat/2)**2 + np.cos(lat)*np.cos(lat[i])*np.sin(dlon/2)**2
    return 2 * EARTH_R_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


class Frame:
    def __init__(self, cities_path: Path, w_km: float = 50.0):
        self.idx = CityIndex.load(cities_path)
        self.V = self.idx.n
        self.latlon = self.idx.df[["lat", "lon"]].to_numpy(np.float64)
        self.latlon_rad = self.idx.latlon_rad
        self.xyz = self.idx.xyz
        self.tree = self.idx.tree()
        self.cache_ids = (self.idx.df["global_id"].to_numpy(np.int64)
                          if "global_id" in self.idx.df.columns
                          else np.arange(self.V, dtype=np.int64))
        water = WaterMask.load_or_build(RAW, CACHE, "50m")
        self.cache = WetCache.for_frame(CACHE/"wet_50m.sqlite", water, self.idx, CACHE)
        self.w_km = w_km

    def wet_lookup(self, i: int, j: int):
        return self.cache.get(int(self.cache_ids[i]), int(self.cache_ids[j]))[1:]

    def region_labels(self, k: int = 5, seed: int = 0) -> np.ndarray:
        """The blocked-region partition the §29e probe holds out (`probes.blocked_folds`)."""
        from sklearn.cluster import KMeans
        return KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(self.xyz)


# --------------------------------------------------------------------------
# the global proxy graph -- variant (c)'s label source, and the reachability oracle
# --------------------------------------------------------------------------

def global_graph(fr: Frame, cap_km: float, k: int, out: Path) -> dict:
    """
    Build (and cache) the §30a global proxy graph and its all-pairs distances.

    Same construction as `scripts/globality_selected.py`: k-NN union, the *realized*
    winlocal cap applied as an absolute cap, water rule "max" at W. This is the most
    favourable global graph, stated as a proxy there and inherited here.
    """
    if out.exists():
        z = np.load(out)
        if (int(z["k"]) == k and float(z["cap_km"]) == cap_km
                and int(z["V"]) == fr.V):
            print(f"  global proxy graph loaded from {out}", flush=True)
            A = csr_matrix((z["ew"], (z["eu"], z["ev"])), shape=(fr.V, fr.V))
            return {"D": z["D"], "comp": z["comp"], "A": A,
                    "n_edges": int(z["n_edges"]),
                    "lcc_frac": float(z["lcc_frac"]), "n_components": int(z["ncomp"])}
        print(f"  {out} is for other settings -- rebuilding", flush=True)

    from swm.graph import knn_union_mask
    t0 = time.time()
    gc = pairwise_haversine_km(fr.latlon)
    knn = knn_union_mask(gc, k)
    np.fill_diagonal(knn, False)
    knn &= knn.T
    cand = knn & (gc <= cap_km)
    ii, jj = np.triu_indices(fr.V, 1)
    keep = cand[ii, jj]
    ii, jj = ii[keep], jj[keep]
    print(f"  {len(ii):,} candidate edges to water-check ({time.time()-t0:.0f}s)",
          flush=True)
    ok = np.zeros(len(ii), dtype=bool)
    for c, (u, v) in enumerate(zip(ii, jj)):
        ok[c] = fr.wet_lookup(int(u), int(v))[1] <= fr.w_km
        if c and c % 20000 == 0:
            print(f"    water {c:,}/{len(ii):,} (hit {fr.cache.hit_rate:.1%})",
                  flush=True)
    fr.cache.commit()
    eu, ev = ii[ok], jj[ok]
    w = gc[eu, ev]
    A = csr_matrix((np.concatenate([w, w]),
                    (np.concatenate([eu, ev]), np.concatenate([ev, eu]))),
                   shape=(fr.V, fr.V))
    ncomp, comp = connected_components(A, directed=False)
    lcc_frac = float(np.bincount(comp).max() / fr.V)
    print(f"  admitted {len(eu):,} edges, {ncomp:,} components, "
          f"LCC {lcc_frac:.1%}", flush=True)
    t1 = time.time()
    D = dijkstra(A, directed=False).astype(np.float32)
    print(f"  all-pairs shortest paths in {(time.time()-t1)/60:.2f} min", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, D=D, comp=comp.astype(np.int32), k=k, cap_km=cap_km, V=fr.V,
             n_edges=len(eu), lcc_frac=lcc_frac, ncomp=ncomp,
             eu=np.concatenate([eu, ev]), ev=np.concatenate([ev, eu]),
             ew=np.concatenate([w, w]))
    return {"D": D, "comp": comp.astype(np.int32), "A": A, "n_edges": int(len(eu)),
            "lcc_frac": lcc_frac, "n_components": int(ncomp)}


# --------------------------------------------------------------------------
# the auxiliary example type
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class AuxSpec:
    variant: str = "base"          # base | a | b | c
    k: int = 6
    n_total: int = 250
    r_cluster_km: float = 500.0
    sep_min_km: float = 3000.0
    sep_max_km: float = 8000.0
    skeleton_spacing_km: float = 250.0
    corridor_halfwidth_km: float = 250.0
    corridor_step_km: float = 100.0
    route: bool = False            # follow the global-graph shortest path, not the
                                   # great circle, when siting the connecting structure
    source_in_cluster: bool = False  # draw the tagged source from a cluster rather than
                                     # uniformly. Under a dense connector most drawn
                                     # nodes are corridor nodes, so a uniform source
                                     # usually sits in the corridor and the example
                                     # delivers no A<->B gradient at all -- which
                                     # flatters the thin-line arms in any per-example
                                     # comparison of cross-label yield.
    pool_min: int = 20
    min_reach_frac: float = 0.5
    detour_tau: float = 1.3
    alpha: float = SEL_ALPHA
    cap_c: int = 4
    cap_f: str = "max"
    w_km: float = 50.0

    def rules(self) -> EdgeRules:
        return EdgeRules(k=self.k, alpha=self.alpha, w_km=self.w_km,
                         water_rule="max", cap_mode="winlocal",
                         cap_c=self.cap_c, cap_f=self.cap_f)


def _route_nodes(gD: dict, a: int, b: int) -> np.ndarray | None:
    """The global proxy graph's shortest path a->b, as city ids, or None if none."""
    d, pred = dijkstra(gD["A"], directed=False, indices=a,
                       return_predecessors=True)
    if not np.isfinite(d[b]):
        return None
    out, cur = [b], b
    while cur != a:
        cur = int(pred[cur])
        if cur < 0:
            return None
        out.append(cur)
    return np.array(out[::-1], dtype=np.int64)


def _polyline(fr: Frame, waypoints: np.ndarray, step_km: float) -> np.ndarray:
    """Densify a city-id polyline into (lon, lat) samples, endpoints included."""
    segs = []
    for u, v in zip(waypoints[:-1], waypoints[1:]):
        segs.append(densify_great_circle(fr.latlon[u, 1], fr.latlon[u, 0],
                                         fr.latlon[v, 1], fr.latlon[v, 0], step_km))
    pts = np.vstack(segs) if segs else fr.latlon[waypoints][:, ::-1]
    pts = pts.copy()
    pts[:, 0] = ((pts[:, 0] + 180.0) % 360.0) - 180.0
    return pts


def _corridor_pool(fr: Frame, pts: np.ndarray, halfwidth_km: float) -> np.ndarray:
    """Every city within `halfwidth_km` of a densified (lon, lat) polyline."""
    q = np.radians(np.stack([pts[:, 1], pts[:, 0]], axis=1))
    hits = fr.tree.query_radius(q, r=halfwidth_km / EARTH_R_KM)
    hits = [h for h in hits if len(h)]
    if not hits:
        return np.empty(0, dtype=np.int64)
    return np.unique(np.concatenate(hits))


def _median_nn(latlon: np.ndarray) -> float:
    if len(latlon) < 2:
        return float("inf")
    d = pairwise_haversine_km(latlon)
    np.fill_diagonal(d, np.inf)
    return float(np.median(d.min(axis=1)))


def _thin_skeleton(fr: Frame, pts: np.ndarray, path_km: float, banned: set,
                   spec: AuxSpec) -> np.ndarray:
    """
    Nearest un-banned city to each of a set of evenly spaced waypoints along `pts`.

    Snapping to the nearest city is what gives the thin line its only freedom to leave
    the geodesic: where the geodesic runs over water the snapped node sits on whichever
    coast is closest, which is why this arm can connect where the strict great-circle
    band cannot.
    """
    m = max(1, int(round(path_km / spec.skeleton_spacing_km)) - 1)
    fracs = np.linspace(0, 1, m + 2)[1:-1]
    want = pts[np.clip((fracs * (len(pts) - 1)).round().astype(int), 0, len(pts)-1)]
    q = np.radians(np.stack([want[:, 1], want[:, 0]], axis=1))
    _, nb = fr.tree.query(q, k=min(25, fr.V))
    out, seen = [], set(banned)
    for row in nb:
        for c in row:
            c = int(c)
            if c not in seen:
                out.append(c)
                seen.add(c)
                break
    return np.array(sorted(out), dtype=np.int64)


def _dense_corridor(rng, fr: Frame, corridor: np.ndarray, target_spacing: float,
                    cap_n: int) -> np.ndarray:
    """
    Variant (b): subsample the corridor band to a median NN spacing matched to the
    clusters. If the whole band is still sparser than the target, take all of it --
    the vocabulary sets a floor the design cannot beat, and that floor is reported.
    """
    if len(corridor) <= 3:
        return corridor
    full = min(len(corridor), cap_n)
    lo, hi = 3, full
    best = corridor if full == len(corridor) else \
        np.sort(rng.choice(corridor, full, replace=False))
    if _median_nn(fr.latlon[best]) > target_spacing:
        return best                      # cannot get denser than the whole band
    while lo < hi:                       # smallest count meeting the target
        mid = (lo + hi) // 2
        sel = np.sort(rng.choice(corridor, mid, replace=False))
        if _median_nn(fr.latlon[sel]) <= target_spacing:
            hi, best = mid, sel
        else:
            lo = mid + 1
    return best


def attempt(rng, fr: Frame, spec: AuxSpec, region: np.ndarray,
            gD: dict | None) -> dict | None:
    """One auxiliary attempt. Returns a metrics dict, or None if no window pair exists."""
    a = int(rng.integers(fr.V))
    d_a = gc_to_all(fr.latlon_rad, a)
    ok = ((region != region[a]) & (d_a > spec.sep_min_km) & (d_a <= spec.sep_max_km))
    cand = np.nonzero(ok)[0]
    if not len(cand):
        return None
    b = int(cand[rng.integers(len(cand))])
    sep = float(d_a[b])

    pool_a = fr.tree.query_radius(fr.latlon_rad[a:a+1],
                                 r=spec.r_cluster_km/EARTH_R_KM)[0]
    pool_b = fr.tree.query_radius(fr.latlon_rad[b:b+1],
                                 r=spec.r_cluster_km/EARTH_R_KM)[0]
    if len(pool_a) < spec.pool_min or len(pool_b) < spec.pool_min:
        return {"status": "empty_window", "sep_km": sep}

    banned = set(pool_a.tolist()) | set(pool_b.tolist())

    # The connecting structure is sited either on the A->B geodesic (as specified) or
    # on the global proxy graph's own shortest path (`route=True`). The second exists
    # because the geodesic is not the land route: between two regions separated by
    # water the geodesic band holds no cities at all over the crossing, and no amount
    # of densifying it produces a connector.
    if spec.route:
        rn = _route_nodes(gD, a, b)
        if rn is None:
            return {"status": "no_route", "sep_km": sep}
        pts = _polyline(fr, rn, spec.corridor_step_km)
        path_km = float(gD["D"][a, b])
    else:
        pts = _polyline(fr, np.array([a, b]), spec.corridor_step_km)
        path_km = sep
    corridor = _corridor_pool(fr, pts, spec.corridor_halfwidth_km)
    corridor = np.array(sorted(set(corridor.tolist()) - banned), dtype=np.int64)

    # -- draw ----------------------------------------------------------------
    if spec.variant == "c":
        skel = np.empty(0, dtype=np.int64)
        n_side = spec.n_total // 2
    elif spec.variant == "b":
        n_side0 = (spec.n_total - 0) // 2
        probe_a = rng.choice(pool_a, min(n_side0, len(pool_a)), replace=False)
        probe_b = rng.choice(pool_b, min(n_side0, len(pool_b)), replace=False)
        target = 0.5 * (_median_nn(fr.latlon[probe_a]) + _median_nn(fr.latlon[probe_b]))
        skel = _dense_corridor(rng, fr, corridor, target, cap_n=2000)
        n_side = n_side0
    else:
        skel = _thin_skeleton(fr, pts, path_km, banned, spec)
        n_side = max(1, (spec.n_total - len(skel)) // 2)

    draw_a = rng.choice(pool_a, min(n_side, len(pool_a)), replace=False)
    draw_b = rng.choice(pool_b, min(n_side, len(pool_b)), replace=False)
    rows = np.concatenate([draw_a, draw_b, skel])
    rows, uniq = np.unique(rows, return_index=True)
    n = len(rows)
    if n < 4:
        return {"status": "too_small", "sep_km": sep}

    in_a = np.isin(rows, draw_a)
    in_b = np.isin(rows, draw_b) & ~in_a
    is_s = ~(in_a | in_b)

    # -- graph ---------------------------------------------------------------
    pool = np.unique(np.concatenate([pool_a, pool_b, corridor]))
    s_win = window_scale(fr.latlon_rad[pool], fr.latlon_rad[rows], spec.cap_c)
    g = build_subset_graph(rows, fr.latlon[rows], fr.wet_lookup, spec.rules(),
                           s_win=s_win)

    ncomp, comp = connected_components(csr_matrix(g.adj), directed=False)
    sizes = np.bincount(comp)
    lcs = float(sizes.max() / n)

    # Which of the three conditions is actually cutting the chain. `rank` is condition
    # 1, `capm` condition 2, `g.wet` condition 3 -- and `g.wet` is populated only on
    # candidate pairs, which is exactly the set this asks about (see build_subset_graph).
    rank = knn_union_mask(g.gc, spec.k)
    np.fill_diagonal(rank, False)
    rank &= rank.T
    capm = g.gc <= cap_matrix(g.gc, spec.rules(), g.median_nn_km, s_win)
    cand = rank & capm
    np.fill_diagonal(cand, False)
    diff = comp[:, None] != comp[None, :]
    n_cap_killed = int((rank & ~capm).sum() // 2)
    n_water_killed = int((cand & (g.wet > spec.w_km)).sum() // 2)
    n_water_killed_bridging = int((cand & (g.wet > spec.w_km) & diff).sum() // 2)
    n_cap_killed_bridging = int((rank & ~capm & diff).sum() // 2)

    # -- junction connectivity ----------------------------------------------
    # "own cluster" = the drawn cluster whose centre this skeleton node is nearer to;
    # "outside" = every other drawn node, i.e. the next skeleton node or the far cluster.
    ga = gc_to_all(fr.latlon_rad, a)[rows]
    gb = gc_to_all(fr.latlon_rad, b)[rows]
    own_a = ga <= gb
    jc_n = int(is_s.sum())
    jc_adj_num = jc_adj_den = 0
    n_captured = n_captured_rescued = 0
    if jc_n:
        s_idx = np.nonzero(is_s)[0]
        outside = np.where(own_a[s_idx][:, None], ~in_a[None, :], ~in_b[None, :])
        has_out = (g.adj[s_idx] & outside).any(axis=1)
        jc = float(has_out.sum())

        # The metric above is the one §43 names, and it is weak on purpose: a
        # mid-corridor skeleton node satisfies it merely by reaching its neighbour. Two
        # sharper readings of the same prediction are recorded alongside it.
        #
        #  (i) restricted to the skeleton node *adjacent* to each cluster -- the node
        #      the Great Belt argument is actually about;
        #  (ii) the mechanism itself. A node is "rank-captured" when all k of its
        #       nearest *drawn* neighbours lie inside one drawn cluster, which is the
        #       condition under which the next skeleton node cannot enter its own
        #       candidate set. Whether the union convention then rescues it is a
        #       separate question and is counted separately.
        d = g.gc.copy()
        np.fill_diagonal(d, np.inf)
        kk = min(spec.k, n - 1)
        nn = np.argpartition(d[s_idx], kk - 1, axis=1)[:, :kk]
        captured = in_a[nn].all(axis=1) | in_b[nn].all(axis=1)
        n_captured = int(captured.sum())
        n_captured_rescued = int((captured & has_out).sum())

        for own, mem in ((own_a[s_idx], in_a), (~own_a[s_idx], in_b)):
            if not own.any() or not mem.any():
                continue
            side = s_idx[own]
            near = side[int(np.argmin(g.gc[np.ix_(side, np.nonzero(mem)[0])].min(axis=1)))]
            jc_adj_den += 1
            jc_adj_num += int((g.adj[near] & ~mem).any())
    else:
        jc = float("nan")

    # -- cross-cluster coverage ---------------------------------------------
    ia, ib = np.nonzero(in_a)[0], np.nonzero(in_b)[0]
    n_cross = len(ia) * len(ib)
    if spec.variant == "c":
        # true full-graph distance; no path through the drawn subset required
        D = gD["D"]
        sub = D[np.ix_(rows[ia], rows[ib])]
        cov_component = float(np.isfinite(sub).mean()) if n_cross else float("nan")
    else:
        cov_component = (float((comp[ia][:, None] == comp[ib][None, :]).mean())
                         if n_cross else float("nan"))

    # -- accept filter and the labels actually emitted ------------------------
    if spec.source_in_cluster and (in_a | in_b).any():
        pick = np.nonzero(in_a | in_b)[0]
        source = int(pick[rng.integers(len(pick))])
    else:
        source = int(rng.integers(n))
    dist, _ = shortest_paths(g, source)
    reach = np.isfinite(dist)
    reach[source] = False
    accepted = True
    reject = None
    if reach.sum() < spec.min_reach_frac * (n - 1):
        accepted, reject = False, "disconnected"
    else:
        r = detour_ratios(g, source, dist)
        fin = r[np.isfinite(r)]
        if not (fin.size and float(fin.max()) >= spec.detour_tau):
            accepted, reject = False, "no_detour"

    far = in_b if in_a[source] else (in_a if in_b[source] else np.zeros(n, bool))
    if far.any():
        if spec.variant == "c":
            lab = np.isfinite(gD["D"][rows[source], rows[far]])
        else:
            lab = reach[far]
        cov_labelled = float(lab.mean())
        n_cross_labels = int(lab.sum())
    else:
        cov_labelled, n_cross_labels = float("nan"), 0

    # Triples this example contributes, and how many of them a set-blind model could
    # order from memorised (subset-independent) labels alone. See §22e / §5.
    #
    # The two cases differ in where the cross-cluster labels come from, and the count is
    # wrong if that is not respected. In every geometric arm the cross labels are
    # Dijkstra distances *within the drawn subset*, so they are already inside
    # `reach.sum()` and are subset-specific -- nothing here is memorisable. In (c) the
    # cross labels come from the global graph instead, are additional to `reach.sum()`,
    # and are the memorisable ones.
    n_far = int(far.sum())
    if spec.variant == "c":
        n_near = int(reach.sum())               # same-side, subset-specific
        n_mem = n_cross_labels                  # cross-side, full-graph, memorisable
    else:
        n_near = int(reach.sum()) - n_cross_labels
        n_mem = 0
    n_finite = n_near + n_mem
    tri_all = n_finite * (n_finite - 1) // 2
    tri_both_cross = n_mem * (n_mem - 1) // 2
    tri_any_cross = tri_both_cross + n_mem * max(0, n_near)

    return {"status": "graph", "sep_km": sep, "path_km": path_km,
            "n_cap_killed": n_cap_killed, "n_water_killed": n_water_killed,
            "n_water_killed_bridging": n_water_killed_bridging,
            "n_cap_killed_bridging": n_cap_killed_bridging,
            "any_cross": bool(cov_component > 0), "n_finite_labels": n_finite,
            "tri_all": tri_all, "tri_both_cross": tri_both_cross,
            "tri_any_cross": tri_any_cross, "n_far": n_far,
            "jc_adj_num": jc_adj_num, "jc_adj_den": jc_adj_den,
            "n_captured": n_captured, "n_captured_rescued": n_captured_rescued,
            "n": n, "n_a": int(in_a.sum()),
            "n_b": int(in_b.sum()), "n_s": jc_n, "jc_num": jc, "jc_den": jc_n,
            "cov_component": cov_component, "cov_labelled": cov_labelled,
            "n_cross_labels": n_cross_labels, "n_cross_pairs": n_cross,
            "lcs": lcs, "n_components": int(ncomp), "accepted": accepted,
            "reject": reject, "source_side": ("a" if in_a[source] else
                                              "b" if in_b[source] else "s"),
            "both_in_lcc": bool(gD is not None and
                                gD["comp"][a] == gD["comp"][b]),
            "median_nn_km": g.median_nn_km, "realized_cap_km": g.realized_cap_km,
            "skel_median_nn_km": (_median_nn(fr.latlon[rows[is_s]]) if jc_n >= 2
                                  else float("nan"))}


# --------------------------------------------------------------------------

def _ratio(rows: list[dict], num: str, den: str) -> float:
    """Pooled ratio of two per-example counts -- not a mean of per-example ratios."""
    d = sum(r.get(den, 0) for r in rows)
    return float(sum(r.get(num, 0) for r in rows) / d) if d else float("nan")


def summarise(recs: list[dict], spec: AuxSpec) -> dict:
    tot = len(recs)
    graphs = [r for r in recs if r.get("status") == "graph"]
    acc = [r for r in graphs if r["accepted"]]

    def m(key, rows, default=float("nan")):
        v = [r[key] for r in rows if key in r and r[key] == r[key]]
        return float(np.mean(v)) if v else default

    jn = sum(r["jc_num"] for r in graphs if r["jc_den"])
    jd = sum(r["jc_den"] for r in graphs if r["jc_den"])
    lcc = [r for r in graphs if r["both_in_lcc"]]
    return {
        "spec": asdict(spec),
        "attempts": tot,
        "graphs_built": len(graphs),
        "empty_window": sum(1 for r in recs if r.get("status") == "empty_window"),
        "no_pair": sum(1 for r in recs if r.get("status") is None),
        "mean_separation_km": m("sep_km", graphs),
        "mean_n": m("n", graphs), "mean_n_skeleton": m("n_s", graphs),
        "skeleton_median_nn_km": m("skel_median_nn_km", graphs),
        "cluster_median_nn_km": m("median_nn_km", graphs),
        "realized_cap_km": m("realized_cap_km", graphs),
        # -- the three numbers --
        "junction_connectivity": (float(jn / jd) if jd else float("nan")),
        "junction_nodes_total": int(jd),
        "junction_nodes_connected": int(jn),
        "junction_connectivity_cluster_adjacent": _ratio(graphs, "jc_adj_num",
                                                         "jc_adj_den"),
        "rank_capture_rate": _ratio(graphs, "n_captured", "jc_den"),
        "union_rescue_rate_of_captured": _ratio(graphs, "n_captured_rescued",
                                                "n_captured"),
        "cross_coverage_component": m("cov_component", graphs),
        "cross_coverage_labelled": m("cov_labelled", graphs),
        "frac_examples_any_cross_coverage": (
            float(np.mean([bool(r["any_cross"]) for r in graphs])) if graphs
            else float("nan")),
        "frac_accepted_any_cross_coverage": (
            float(np.mean([bool(r["any_cross"]) for r in acc])) if acc
            else float("nan")),
        "cross_labels_per_accepted_example": m("n_cross_labels", acc, 0.0),
        "finite_labels_per_accepted_example": m("n_finite_labels", acc, 0.0),
        "edges_cut_by_cap": m("n_cap_killed", graphs),
        "edges_cut_by_water": m("n_water_killed", graphs),
        "bridging_edges_cut_by_cap": m("n_cap_killed_bridging", graphs),
        "bridging_edges_cut_by_water": m("n_water_killed_bridging", graphs),
        "mean_path_km": m("path_km", graphs),
        "no_route": sum(1 for r in recs if r.get("status") == "no_route"),
        "triples_per_accepted_example": m("tri_all", acc, 0.0),
        "memorisable_triples_strict": m("tri_both_cross", acc, 0.0),
        "memorisable_triples_conservative": m("tri_any_cross", acc, 0.0),
        "acceptance": (len(acc) / tot if tot else float("nan")),
        "largest_component_share": m("lcs", graphs),
        # -- conditionals worth having --
        "frac_both_centres_in_global_lcc": (len(lcc) / len(graphs) if graphs
                                            else float("nan")),
        "junction_connectivity_lcc_only": (
            float(sum(r["jc_num"] for r in lcc if r["jc_den"]) /
                  max(1, sum(r["jc_den"] for r in lcc if r["jc_den"])))
            if lcc else float("nan")),
        "cross_coverage_component_lcc_only": m("cov_component", lcc),
        "acceptance_lcc_only": (sum(1 for r in lcc if r["accepted"]) / len(lcc)
                                if lcc else float("nan")),
        "rejections": {k: sum(1 for r in graphs if r["reject"] == k)
                       for k in ("disconnected", "no_detour")},
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cities", default=str(CACHE / SEL_CITIES))
    p.add_argument("--attempts", type=int, default=300)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--r-cluster-km", type=float, default=500.0)
    p.add_argument("--sep-min-km", type=float, default=3000.0)
    p.add_argument("--skeleton-spacing-km", type=float, default=250.0)
    p.add_argument("--k-sweep", default="12,18,24",
                   help="variant (a): k values to try for this example type only")
    p.add_argument("--out", default=str(RUNS/"aug28"/"t43_feasibility.json"))
    a = p.parse_args(argv)

    with single_writer(a.out):
        t0 = time.time()
        fr = Frame(Path(a.cities))
        print(f"frame {Path(a.cities).name}: V={fr.V:,}", flush=True)
        region = fr.region_labels()
        print(f"blocked-region folds: sizes {np.bincount(region).tolist()}", flush=True)
        gD = global_graph(fr, SEL_CAP_KM, 6, CACHE / "t43_globalgraph.npz")

        base = AuxSpec(variant="base", k=6, r_cluster_km=a.r_cluster_km,
                       sep_min_km=a.sep_min_km,
                       skeleton_spacing_km=a.skeleton_spacing_km)
        arms = {"base": base}
        for kk in [int(x) for x in a.k_sweep.split(",") if x.strip()]:
            arms[f"a_k{kk}"] = AuxSpec(**{**asdict(base), "variant": "a", "k": kk})
        arms["b_dense_corridor"] = AuxSpec(**{**asdict(base), "variant": "b"})
        arms["c_direct"] = AuxSpec(**{**asdict(base), "variant": "c"})
        # Diagnostics, not proposed designs: what the connector is losing to.
        arms["base_winf"] = AuxSpec(**{**asdict(base), "w_km": float("inf")})
        arms["base_route"] = AuxSpec(**{**asdict(base), "route": True})
        arms["b_route"] = AuxSpec(**{**asdict(base), "variant": "b", "route": True})
        for kk in [int(x) for x in a.k_sweep.split(",") if x.strip()]:
            arms[f"a_k{kk}_route"] = AuxSpec(**{**asdict(base), "variant": "a",
                                                "k": kk, "route": True})
        # Source forced into a cluster, so that per-example cross-label counts compare
        # designs rather than compare how often a uniform source lands in a corridor.
        arms["base_src"] = AuxSpec(**{**asdict(base), "source_in_cluster": True})
        arms["c_direct_src"] = AuxSpec(**{**asdict(base), "variant": "c",
                                          "source_in_cluster": True})
        arms["base_route_src"] = AuxSpec(**{**asdict(base), "route": True,
                                            "source_in_cluster": True})
        arms["b_route_src"] = AuxSpec(**{**asdict(base), "variant": "b", "route": True,
                                         "source_in_cluster": True})

        report = {"frame": Path(a.cities).name, "V": fr.V,
                  "city_index_sha256": fr.idx.hash(),
                  "operating_point": {"alpha": SEL_ALPHA, "realized_cap_km": SEL_CAP_KM,
                                      "k": 6, "w_km": 50.0, "cap_mode": "winlocal",
                                      "cap_c": 4, "cap_f": "max", "water_rule": "max"},
                  "global_proxy": {kk: gD[kk] for kk in
                                   ("n_edges", "lcc_frac", "n_components")},
                  "region_fold_sizes": np.bincount(region).tolist(),
                  "arms": {}}
        for name, spec in arms.items():
            rng = np.random.default_rng(a.seed)
            recs = []
            t1 = time.time()
            for i in range(a.attempts):
                r = attempt(rng, fr, spec, region, gD)
                recs.append(r if r is not None else {"status": None})
                if (i + 1) % 50 == 0:
                    print(f"  [{name}] {i+1}/{a.attempts} "
                          f"({time.time()-t1:.0f}s, cache hit "
                          f"{fr.cache.hit_rate:.1%})", flush=True)
            fr.cache.commit()
            s = summarise(recs, spec)
            s["wall_s"] = round(time.time() - t1, 1)
            report["arms"][name] = s
            print(f"[{name}] junction {s['junction_connectivity']:.4f} | "
                  f"cross-cov(component) {s['cross_coverage_component']:.4f} | "
                  f"cross-cov(labelled) {s['cross_coverage_labelled']:.4f} | "
                  f"acceptance {s['acceptance']:.4f} | "
                  f"LCS {s['largest_component_share']:.4f}", flush=True)

        report["wall_s"] = round(time.time() - t0, 1)
        write_json_guarded(a.out, report)
        print(f"\nwrote {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
