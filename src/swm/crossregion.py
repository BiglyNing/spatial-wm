"""
Cross-region auxiliary example types (Task 43 Stage 2).

An auxiliary example is two dense clusters whose centres lie in *different*
blocked-region folds (`swm.probes.blocked_folds`, k-means k=5 on true xyz -- the
partition the §29e probe holds out) and more than `sep_min_km` apart, plus structure
that lets cross-cluster pairs receive a finite label. It exists because of §31d: the
main corpus's own cross-fold supervision joins only **4 of the 10 fold pairs**, with
68.0% of it on one pair, so six pairs receive no cross-region gradient at all. Those six
are what these examples are for.

Two kinds, both measured in §31c before any of this was trained:

  "skeleton_route"  A thin skeleton of nearest cities to waypoints spaced along the
                    *admissible route* -- the global proxy graph's own shortest path --
                    rather than along the A->B geodesic. 58.1% cross-cluster coverage,
                    38.2% acceptance. Every label is a Dijkstra distance within the
                    drawn subset, exactly as in the main corpus, so nothing here is
                    memorisable and there is no cap on the mix fraction. This is the
                    primary arm: the model must *compose* the cross-region distance out
                    of admissible hops, so a negative result cannot be explained by the
                    model having produced the number some other way.

  "direct"          No geometric connector at all. Cross-cluster pairs are labelled with
                    their true full-graph distance under the §30a global proxy. 67.1%
                    coverage (97.9% given a land route). Those labels do not depend on
                    the drawn subset and are therefore memorisable, which is why §31e
                    caps this type at ~5% of the mix and why its pairs are excluded from
                    the exam.

The geodesic-sited design of §31a is deliberately absent. §31b diagnosed it as broken:
18.9 bridging edges cut by water per graph against 0.0 by the cap, and the geodesic band
holds no cities where it crosses ocean.

Centres come from the *training* centre set only. Drawing them from the full vocabulary
would put held-out windows into the training stream, which is the one thing the
fresh-per-batch regime exists to prevent (§28d).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from .cities import EARTH_R_KM
from .generate import Example
from .geo import densify_great_circle
from .graph import build_subset_graph, detour_ratios, shortest_paths, window_scale


@dataclass(frozen=True)
class AuxSpec:
    """What kind of auxiliary example, and at what share of the training stream."""
    kind: str = "skeleton_route"          # "skeleton_route" | "direct"
    frac: float = 0.20                    # share of accepted examples of this type
    n_total: int = 250                    # matched to the main corpus's n
    r_cluster_km: float = 500.0
    sep_min_km: float = 3000.0
    sep_max_km: float = 8000.0
    skeleton_spacing_km: float = 250.0
    corridor_halfwidth_km: float = 250.0
    corridor_step_km: float = 100.0
    cap_c: int = 4
    source_in_cluster: bool = True        # §31f: a uniform source often lands in the
                                          # corridor and delivers no A<->B gradient
    balance_pairs: bool = True
    """Sample the fold *pair* uniformly, then the two centres within it.

    Without this the centre draw is uniform over cities, which reproduces the corpus's
    own imbalance -- fold 0 holds 41% of the vocabulary and pair 0-1 takes 68% of all
    cross-fold labels (§31d). The auxiliary type would then pour its gradient into the
    pair that is already the best supervised and leave 0-3 (1.7%) where it was. Balanced
    sampling is what turns this from "more of the same" into a dose-response test.
    """
    min_reach_frac: float = 0.5
    detour_tau: float = 1.3
    min_travel_km: float = 1.0
    max_tries: int = 12

    def as_dict(self) -> dict:
        from dataclasses import asdict
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict | None) -> "AuxSpec | None":
        return None if not d else cls(**d)


class AuxGenerator:
    """
    Draws auxiliary examples. Built inside each streaming worker, never pickled.

    The global proxy graph is memory-mapped rather than loaded: at V=9,521 the
    all-pairs matrix is 363 MB, and twenty workers per host holding their own copy
    would be 7.3 GB of identical pages. `mmap_mode="r"` lets the page cache hold one.
    """

    def __init__(self, index, cache, rules, spec: AuxSpec, centres: np.ndarray,
                 region: np.ndarray, edges_path, dist_path, seed: int = 0):
        self.index = index
        self.cache = cache
        self.rules = rules
        self.spec = spec
        self.region = np.asarray(region)
        self.centres = np.asarray(centres, dtype=np.int64)
        self.rng = np.random.default_rng(seed)
        self.tree = index.tree()
        self.latlon = index.df[["lat", "lon"]].to_numpy(np.float64)
        self.latlon_rad = index.latlon_rad
        self.strata = index.df["density_stratum"].to_numpy()
        self.cache_ids = (index.df["global_id"].to_numpy(np.int64)
                          if "global_id" in index.df.columns
                          else np.arange(index.n, dtype=np.int64))
        z = np.load(edges_path)
        self.V = int(z["V"])
        self.A = csr_matrix((z["ew"], (z["eu"], z["ev"])), shape=(self.V, self.V))
        self.comp = z["comp"]
        # Both kinds need the distance matrix now: "direct" reads labels off it, and
        # "skeleton_route" needs it to test reachability before spending a route
        # reconstruction on a pair that has none.
        self.D = np.load(dist_path, mmap_mode="r")
        # Route reconstruction from a precomputed predecessor matrix. A full
        # single-source Dijkstra per attempt cost 1.86 s and made the auxiliary type
        # unusable in the training stream; reconstructing from predecessors is O(path).
        pred_path = str(dist_path).replace("globalD", "globalPred")
        self.P = np.load(pred_path, mmap_mode="r")
        self.centre_pool = self.centres

        # Which fold pairs a travel distance even exists for. Six of the ten have NONE
        # -- every Old World <-> New World pair, plus Africa<->South America and
        # Africa<->North America -- because the Americas are a separate component of the
        # graph at every (rule, W, cap) tested (§17). An auxiliary example cannot
        # supply a label there: the quantity is undefined, not merely unsupervised. So
        # the sampler is told which pairs are reachable rather than discovering it one
        # rejected attempt at a time.
        by_fold = {f: self.centre_pool[self.region[self.centre_pool] == f]
                   for f in np.unique(self.region)}
        self.by_fold = {f: v for f, v in by_fold.items() if len(v) >= 2}
        folds = sorted(self.by_fold)
        rs = np.random.default_rng(0)
        self.allowed_pairs = []
        for x in range(len(folds)):
            for y in range(x + 1, len(folds)):
                i, j = folds[x], folds[y]
                sa = rs.choice(self.by_fold[i], min(200, len(self.by_fold[i])), False)
                sb = rs.choice(self.by_fold[j], min(200, len(self.by_fold[j])), False)
                if np.isfinite(np.asarray(self.D[np.ix_(sa, sb)])).mean() > 0.01:
                    self.allowed_pairs.append((i, j))
        if not self.allowed_pairs:
            raise ValueError("no fold pair has a finite travel distance -- the "
                             "auxiliary type has nothing it can label")
        self.attempted = 0
        self.accepted = 0
        # Per-fold-pair tally: what the stream actually delivered, not what was intended.
        self.pair_tally: dict[tuple[int, int], int] = {}

    # -- geometry helpers -------------------------------------------------
    def _gc_to_all(self, i: int) -> np.ndarray:
        lat, lon = self.latlon_rad[:, 0], self.latlon_rad[:, 1]
        dlat, dlon = lat - lat[i], lon - lon[i]
        h = np.sin(dlat/2)**2 + np.cos(lat)*np.cos(lat[i])*np.sin(dlon/2)**2
        return 2 * EARTH_R_KM * np.arcsin(np.sqrt(np.clip(h, 0, 1)))

    def _route(self, a: int, b: int):
        """(route as city ids, route length in km), or None if a and b are unconnected.

        The length is the graph distance, not the geodesic. Spacing the skeleton by the
        geodesic would under-count waypoints on exactly the routes that detour most,
        which are the ones the connector exists for.
        """
        if self.comp[a] != self.comp[b]:
            return None
        dist = float(self.D[a, b])
        if not np.isfinite(dist):
            return None
        row = np.asarray(self.P[a])       # predecessors of every node on paths from a
        out, cur = [b], b
        for _ in range(4096):
            cur = int(row[cur])
            if cur < 0:
                return None
            out.append(cur)
            if cur == a:
                return np.array(out[::-1], dtype=np.int64), dist
        return None

    def _polyline(self, waypoints: np.ndarray, step_km: float) -> np.ndarray:
        segs = [densify_great_circle(self.latlon[u, 1], self.latlon[u, 0],
                                     self.latlon[v, 1], self.latlon[v, 0], step_km)
                for u, v in zip(waypoints[:-1], waypoints[1:])]
        pts = np.vstack(segs) if segs else self.latlon[waypoints][:, ::-1]
        pts = pts.copy()
        pts[:, 0] = ((pts[:, 0] + 180.0) % 360.0) - 180.0
        return pts

    def _corridor(self, pts: np.ndarray) -> np.ndarray:
        q = np.radians(np.stack([pts[:, 1], pts[:, 0]], axis=1))
        hits = [h for h in self.tree.query_radius(
            q, r=self.spec.corridor_halfwidth_km / EARTH_R_KM) if len(h)]
        return np.unique(np.concatenate(hits)) if hits else np.empty(0, np.int64)

    def _skeleton(self, pts: np.ndarray, path_km: float, banned: set) -> np.ndarray:
        m = max(1, int(round(path_km / self.spec.skeleton_spacing_km)) - 1)
        fr = np.linspace(0, 1, m + 2)[1:-1]
        want = pts[np.clip((fr * (len(pts) - 1)).round().astype(int), 0, len(pts) - 1)]
        q = np.radians(np.stack([want[:, 1], want[:, 0]], axis=1))
        _, nb = self.tree.query(q, k=min(25, self.index.n))
        out, seen = [], set(banned)
        for row in nb:
            for c in row:
                c = int(c)
                if c not in seen:
                    out.append(c)
                    seen.add(c)
                    break
        return np.array(sorted(out), dtype=np.int64)

    def _wet(self, i: int, j: int):
        return self.cache.get(int(self.cache_ids[i]), int(self.cache_ids[j]))[1:]

    # -- one attempt ------------------------------------------------------
    def attempt(self) -> Example | None:
        self.attempted += 1
        rng = self.rng
        sp = self.spec

        if sp.balance_pairs:
            fi, fj = self.allowed_pairs[rng.integers(len(self.allowed_pairs))]
            if rng.random() < 0.5:
                fi, fj = fj, fi
            a = int(self.by_fold[fi][rng.integers(len(self.by_fold[fi]))])
            partners = self.by_fold[fj]
        else:
            a = int(self.centre_pool[rng.integers(len(self.centre_pool))])
            partners = self.centre_pool[self.region[self.centre_pool]
                                        != self.region[a]]
        if not len(partners):
            return None
        d_a = self._gc_to_all(a)
        # Reachability is tested here rather than after the draw: for six of the ten
        # fold pairs it is never satisfiable, and finding that out per attempt would
        # burn the stream.
        ok = ((d_a[partners] > sp.sep_min_km) & (d_a[partners] <= sp.sep_max_km)
              & np.isfinite(np.asarray(self.D[a, partners])))
        cand = partners[ok]
        if not len(cand):
            return None
        b = int(cand[rng.integers(len(cand))])

        route = self._route(a, b) if sp.kind == "skeleton_route" else None
        if sp.kind == "skeleton_route" and route is None:
            return None                      # no admissible route: nothing to site on

        pool_a = self.tree.query_radius(self.latlon_rad[a:a+1],
                                        r=sp.r_cluster_km/EARTH_R_KM)[0]
        pool_b = self.tree.query_radius(self.latlon_rad[b:b+1],
                                        r=sp.r_cluster_km/EARTH_R_KM)[0]
        if len(pool_a) < 20 or len(pool_b) < 20:
            return None
        banned = set(pool_a.tolist()) | set(pool_b.tolist())

        if sp.kind == "direct":
            skel = np.empty(0, np.int64)
            n_side = sp.n_total // 2
            corridor = np.empty(0, np.int64)
        else:
            rn, path_km = route
            pts = self._polyline(rn, sp.corridor_step_km)
            corridor = np.array(sorted(set(self._corridor(pts).tolist()) - banned),
                                dtype=np.int64)
            skel = self._skeleton(pts, path_km, banned)
            n_side = max(1, (sp.n_total - len(skel)) // 2)

        draw_a = rng.choice(pool_a, min(n_side, len(pool_a)), replace=False)
        draw_b = rng.choice(pool_b, min(n_side, len(pool_b)), replace=False)
        rows = np.unique(np.concatenate([draw_a, draw_b, skel]))
        n = len(rows)
        if n < 8:
            return None
        in_a = np.isin(rows, draw_a)
        in_b = np.isin(rows, draw_b) & ~in_a

        pool = np.unique(np.concatenate([pool_a, pool_b, corridor]))
        s_win = window_scale(self.latlon_rad[pool], self.latlon_rad[rows], sp.cap_c)
        g = build_subset_graph(rows, self.latlon[rows], self._wet, self.rules,
                               s_win=s_win)

        if sp.source_in_cluster and (in_a | in_b).any():
            pick = np.nonzero(in_a | in_b)[0]
            source = int(pick[rng.integers(len(pick))])
        else:
            source = int(rng.integers(n))

        dist, pred = shortest_paths(g, source)
        reach = np.isfinite(dist)
        reach[source] = False

        travel = np.where(reach, np.maximum(dist, sp.min_travel_km), np.nan)

        if sp.kind == "direct":
            # The cross-side labels come from the full graph and require no path through
            # the drawn subset. They are additional to the subset's own labels, never a
            # replacement for them: a same-side pair keeps its subset-specific Dijkstra
            # distance, which is what stops this type from being wholly memorisable.
            far = in_b if in_a[source] else (in_a if in_b[source] else
                                             np.zeros(n, bool))
            if far.any():
                gd = np.asarray(self.D[rows[source], rows[far]], dtype=np.float64)
                good = np.isfinite(gd)
                idx = np.nonzero(far)[0][good]
                travel[idx] = np.maximum(gd[good], sp.min_travel_km)
                reach[idx] = True
            reach[source] = False

        if reach.sum() < sp.min_reach_frac * (n - 1):
            return None
        r = detour_ratios(g, source, dist)
        fin = r[np.isfinite(r)]
        if not (fin.size and float(fin.max()) >= sp.detour_tau):
            return None

        with np.errstate(divide="ignore", invalid="ignore"):
            log_dist = np.log(np.where(reach, travel, np.nan))

        self.accepted += 1
        key = (int(min(self.region[a], self.region[b])),
               int(max(self.region[a], self.region[b])))
        self.pair_tally[key] = self.pair_tally.get(key, 0) + 1
        return Example(
            city_ids=rows.astype(np.int32), source_pos=source,
            log_dist=log_dist.astype(np.float32),
            gc_km=g.gc[source].astype(np.float32), valid=reach,
            held_b=np.zeros(n, bool),
            density_stratum=int(self.strata[a]),
            window_radius_km=float(sp.r_cluster_km),
            median_nn_km=g.median_nn_km, pool_size=int(len(pool)),
            max_detour=float(fin.max()) if fin.size else 0.0)

    def draw(self) -> Example | None:
        """One accepted example, or None after `max_tries` rejections."""
        for _ in range(self.spec.max_tries):
            ex = self.attempt()
            if ex is not None:
                return ex
        return None
