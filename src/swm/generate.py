"""
Example generation and the acceptance filter (§3.2, §3.3, §3.5).

One example = a geographic window, a subset of ~20-60 cities drawn from it, one tagged
source, and the within-subset Dijkstra distance to every other city.

Sampling uniformly *within* a fixed-radius window (rather than taking a fixed count of
nearest neighbours) is what preserves the real density contrast the RQ4 analysis needs:
a 500 km window over the Rhine yields a dense subset, the same window over Patagonia
yields a sparse one. The window radius, pool size, and subset median NN distance ride
along on every example as the RQ4 covariates.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np

from .cities import CityIndex, EARTH_R_KM
from .geo import WetCache
from .graph import (EdgeRules, build_subset_graph, detour_ratios, on_path_exposure,
                    shortest_paths, window_scale)


class WindowScales:
    """
    Per-centre window pool and window scale `s_i`, precomputed by
    `scripts/vocab_grid.py precompute`.

    `s_i` depends only on (city, centre, radius, cap_c) and never on the draw, so it
    is the same for every example that ever uses that centre -- computing it per
    attempt would rebuild the same BallTree tens of thousands of times. At the §26h
    operating point that is 2.3 ms of the 7.3 ms attempt budget (§27c).

    Storage is the flat CSR-style triple the precompute writes: `pool` and `s`
    concatenated over centres, indexed by `offset[c]:offset[c+1]`.
    """

    def __init__(self, pool: np.ndarray, s: np.ndarray, offset: np.ndarray,
                 radius_km: float, cap_c: int):
        self.pool, self.s, self.offset = pool, s, offset
        self.radius_km, self.cap_c = float(radius_km), int(cap_c)
        self.n_centres = len(offset) - 1

    @classmethod
    def load(cls, prefix, radius_km: float, cap_c: int) -> "WindowScales":
        """`prefix` is the path stem, e.g. runs/aug21/win_pop50k_r3000_c4."""
        prefix = str(prefix)
        return cls(np.load(prefix + ".pool.npy", mmap_mode="r"),
                   np.load(prefix + ".s.npy", mmap_mode="r"),
                   np.load(prefix + ".offset.npy"), radius_km, cap_c)

    def get(self, centre: int):
        """(pool, s) for one centre. `pool` is sorted ascending by construction."""
        lo, hi = int(self.offset[centre]), int(self.offset[centre + 1])
        return np.asarray(self.pool[lo:hi]), np.asarray(self.s[lo:hi])

    def scales_for(self, centre: int, pool: np.ndarray, rows: np.ndarray) -> np.ndarray:
        """`s_i` for the drawn `rows`, which must be a subset of this centre's pool."""
        _, s = self.get(centre)
        return s[np.searchsorted(pool, rows)].astype(np.float64)

    def verify(self, latlon_rad: np.ndarray, centres, rtol=1e-6) -> None:
        """
        Recompute `s` from scratch for a few centres and assert the table agrees.

        The table's radius and `cap_c` are not recorded in the file -- they live only
        in the filename, which is not a checkable claim. This is: it catches a table
        loaded under the wrong radius or the wrong c, which would otherwise change
        every cap in the corpus silently.
        """
        for c in centres:
            pool, s = self.get(int(c))
            if len(pool) < 2:
                continue
            ref = window_scale(latlon_rad[pool], latlon_rad[pool], self.cap_c)
            if not np.allclose(s, ref, rtol=rtol):
                bad = int(np.argmax(np.abs(np.asarray(s, np.float64) - ref)))
                raise ValueError(
                    f"window scale table disagrees at centre {int(c)}: stored "
                    f"{float(s[bad]):.4f} km vs recomputed {ref[bad]:.4f} km at pool "
                    f"member {int(pool[bad])}. Wrong radius or wrong cap_c for "
                    f"{self.radius_km:g} km / c={self.cap_c}?")


@dataclass(frozen=True)
class GenConfig:
    n_min: int = 20
    n_max: int = 60
    pool_min: int | None = None     # window floor; None -> n_min. See `min_pool`.
    radius_km_lo: float = 300.0
    radius_km_hi: float = 3000.0
    min_reach_frac: float = 0.5     # source must reach this share of the subset
    detour_tau: float = 1.3         # at least one destination must detour this much
    min_travel_km: float = 1.0      # clamp before log

    @property
    def min_pool(self) -> int:
        """
        How many cities a window must hold before it is drawn from at all.

        Distinct from `n_min`, and the distinction is load-bearing at fixed n. The
        subset size is `min(n_drawn, len(pool))`, so a window smaller than the target
        n does not fail -- it yields a *smaller* subset. `n_min = n_max = 250` with
        this left at its default would instead reject every window under 250 cities,
        which is not the same corpus: at the §26h operating point it silently drops
        the sparsest 0.8% of windows, and those carry by far the largest caps. The
        realized cap comes out ~1.4% low and the acceptance rate moves with it.

        `scripts/vocab_grid.py` and `scripts/sweep_nr.py` keep the two separate --
        `--n` is the target, `--n-min` the floor, defaulting to 20 -- and the numbers
        the operating point is specified by were measured that way. Reproducing them
        means saying `pool_min=20` explicitly. See §28a.
        """
        return self.n_min if self.pool_min is None else self.pool_min

    def as_dict(self) -> dict:
        d = asdict(self)
        d["min_pool"] = self.min_pool     # the resolved value, not just the override
        return d


@dataclass
class Example:
    city_ids: np.ndarray        # [n] global ids
    source_pos: int             # index within the set
    log_dist: np.ndarray        # [n] label; nan at source and unreachable
    gc_km: np.ndarray           # [n] straight-line from source
    valid: np.ndarray           # [n] bool: reachable, non-source
    held_b: np.ndarray          # [n] bool: Split B -- withheld from the training loss
    density_stratum: int
    window_radius_km: float
    median_nn_km: float
    pool_size: int
    max_detour: float


@dataclass
class GenStats:
    attempted: int = 0
    accepted: int = 0
    rejected: Counter = field(default_factory=Counter)
    exposure: dict = field(default_factory=dict)   # city_id -> on-path count
    # Structural instrumentation. Tallied over every attempt that produced a graph,
    # accepted or not -- these describe the *edge set the rules admit*, which is what
    # the operating point is specified by (§26h), not the accepted sample.
    cap_sum: float = 0.0
    cap_n: int = 0
    p95hop_sum: float = 0.0
    p95hop_n: int = 0
    max_hop_km: float = 0.0

    @property
    def acceptance_rate(self) -> float:
        return self.accepted / self.attempted if self.attempted else 0.0

    @property
    def realized_cap_km(self) -> float:
        """Mean realized cap over locality edges (§20f). See `SubsetGraph`."""
        return self.cap_sum / self.cap_n if self.cap_n else float("nan")

    @property
    def p95_hop_km(self) -> float:
        """Mean over graphs of the per-graph 95th-percentile admitted hop length."""
        return self.p95hop_sum / self.p95hop_n if self.p95hop_n else float("nan")

    def as_dict(self) -> dict:
        return {"attempted": self.attempted, "accepted": self.accepted,
                "acceptance_rate": self.acceptance_rate,
                "realized_cap_km": self.realized_cap_km,
                "p95_hop_km": self.p95_hop_km, "max_hop_km": self.max_hop_km,
                "rejections": dict(self.rejected)}


class Generator:
    """Draws examples. Owns the RNG; the WetCache is shared and passed in."""

    def __init__(self, index: CityIndex, cache: WetCache, rules: EdgeRules,
                 cfg: GenConfig, seed: int = 0,
                 window_scales: "WindowScales | None" = None,
                 centres: np.ndarray | None = None,
                 pair_holdout=None):
        self.index = index
        # Split B applied at draw time (§30). The withheld pair's *label* is dropped;
        # the city stays in the set and can still act as a stepping stone, exactly as
        # in the saved-corpus formulation -- what is withheld is supervision, not
        # presence.
        self.pair_holdout = pair_holdout
        self.cache = cache
        self.rules = rules
        self.cfg = cfg
        self.window_scales = window_scales
        if window_scales is not None:
            if not rules.needs_window_stats:
                raise ValueError(f"window_scales passed under cap_mode="
                                 f"{rules.cap_mode!r}, which does not use them")
            if window_scales.cap_c != rules.cap_c:
                raise ValueError(f"window scale table has c={window_scales.cap_c}, "
                                 f"rules ask for c={rules.cap_c}")
            if not (cfg.radius_km_lo == cfg.radius_km_hi == window_scales.radius_km):
                raise ValueError(
                    f"window scale table is for a fixed {window_scales.radius_km:g} km "
                    f"radius but GenConfig samples {cfg.radius_km_lo:g}-"
                    f"{cfg.radius_km_hi:g} km. The pool -- and every s_i in it -- is "
                    "defined by the radius, so a table cannot serve a varying one.")
        self.rng = np.random.default_rng(seed)
        self.tree = index.tree()
        # Cache keys are not row indices. `WetCache` is keyed on the row index of the
        # *full* frame, and every population-threshold vocabulary used to be a prefix
        # of it, so the two coincided and every call site was right by accident
        # (§19). A water-aware dedup frame is not a prefix -- it drops and restores
        # rows -- so it carries `global_id`, and that is what the cache must be given.
        # Passing local indices instead returns another city pair's water: plausible
        # values, wrong pair, silently. Measured on the selected point's frame, 99.7%
        # of the lookups that hit would have been wrong.
        self.cache_ids = (index.df["global_id"].to_numpy(dtype=np.int64)
                          if "global_id" in index.df.columns
                          else np.arange(index.n, dtype=np.int64))
        self.latlon = index.df[["lat", "lon"]].to_numpy(dtype=np.float64)
        self.latlon_rad = index.latlon_rad
        self.strata = index.df["density_stratum"].to_numpy()
        # Fixed window centres. Under fresh-per-batch generation the centres are held
        # constant while subsets and labels are drawn anew every batch, so that what
        # varies between two examples of the same window is the *stepping stones*
        # -- which is the quantity the task is about -- and not the window itself.
        # It also keeps a held-out set of centres meaningful: a centre the model has
        # never been trained on is a genuinely unseen region, which an example-level
        # split of a saved corpus cannot give (§27d).
        self.centres = (None if centres is None
                        else np.asarray(centres, dtype=np.int64))
        if self.centres is not None:
            if self.centres.size == 0:
                raise ValueError("empty centre list")
            if self.centres.max() >= index.n or self.centres.min() < 0:
                raise ValueError("centre id out of range for this vocabulary")
        self.stats = GenStats()

    # -- one attempt ----------------------------------------------------
    def _sample_window(self):
        """(pool of candidate rows, window radius) or None if the window is too empty."""
        centre = int(self.centres[self.rng.integers(len(self.centres))]
                     if self.centres is not None
                     else self.rng.integers(self.index.n))
        radius = float(np.exp(self.rng.uniform(np.log(self.cfg.radius_km_lo),
                                               np.log(self.cfg.radius_km_hi))))
        if self.window_scales is not None:
            # The table's pool is the same query, already evaluated and sorted. Taking
            # it from there rather than re-querying is not just cheaper: it guarantees
            # the pool and the s_i indexed against it cannot disagree at the boundary,
            # where a float difference in the radius test could otherwise drop a city
            # from one and not the other.
            pool, _ = self.window_scales.get(centre)
        else:
            pool = self.tree.query_radius(self.latlon_rad[centre:centre + 1],
                                          r=radius / EARTH_R_KM)[0]
        if len(pool) < self.cfg.min_pool:
            return None
        return pool, radius, centre

    def _window_scales(self, centre: int, pool: np.ndarray,
                       rows: np.ndarray) -> np.ndarray | None:
        """`s_i` for the drawn rows, or None when the cap does not need it."""
        if not self.rules.needs_window_stats:
            return None
        if self.window_scales is not None:
            return self.window_scales.scales_for(centre, pool, rows)
        return window_scale(self.latlon_rad[pool], self.latlon_rad[rows],
                            self.rules.cap_c)

    def _wet_lookup(self, i: int, j: int) -> tuple[float, float]:
        """
        (cumulative, longest single crossing) -- the graph picks per `water_rule`.

        `i`/`j` are subset-frame row indices; the cache is addressed in `global_id`
        space. See `self.cache_ids`.
        """
        return self.cache.get(int(self.cache_ids[i]), int(self.cache_ids[j]))[1:]

    def attempt(self) -> Example | None:
        self.stats.attempted += 1

        win = self._sample_window()
        if win is None:
            self.stats.rejected["empty_window"] += 1
            return None
        pool, radius, centre = win

        n = int(self.rng.integers(self.cfg.n_min, self.cfg.n_max + 1))
        n = min(n, len(pool))
        rows = self.rng.choice(pool, size=n, replace=False)
        rows = np.sort(rows)                      # canonical order; the model is
                                                  # permutation invariant anyway
        g = build_subset_graph(rows, self.latlon[rows], self._wet_lookup, self.rules,
                               s_win=self._window_scales(centre, pool, rows))

        if np.isfinite(g.realized_cap_km):
            self.stats.cap_sum += g.realized_cap_km
            self.stats.cap_n += 1
        if g.adj.any():
            hops = g.gc[g.adj]
            self.stats.p95hop_sum += float(np.percentile(hops, 95))
            self.stats.p95hop_n += 1
            self.stats.max_hop_km = max(self.stats.max_hop_km, float(hops.max()))

        source = int(self.rng.integers(n))
        dist, pred = shortest_paths(g, source)

        reachable = np.isfinite(dist)
        reachable[source] = False
        if reachable.sum() < self.cfg.min_reach_frac * (n - 1):
            self.stats.rejected["disconnected"] += 1
            return None

        ratios = detour_ratios(g, source, dist)
        finite = ratios[np.isfinite(ratios)]
        max_detour = float(finite.max()) if finite.size else 0.0
        if max_detour < self.cfg.detour_tau:
            self.stats.rejected["no_detour"] += 1
            return None

        # accepted -- tally on-path exposure at generation time (§4 protocol)
        counts = on_path_exposure(g, source, dist, pred)
        for local, c in enumerate(counts):
            if c:
                cid = int(rows[local])
                self.stats.exposure[cid] = self.stats.exposure.get(cid, 0) + int(c)

        travel = np.where(reachable, np.maximum(dist, self.cfg.min_travel_km), np.nan)
        log_dist = np.log(travel)
        held_b = (self.pair_holdout.mask_for_example(rows, source)
                  if self.pair_holdout is not None
                  else np.zeros(n, dtype=bool))

        self.stats.accepted += 1
        return Example(
            city_ids=rows.astype(np.int32),
            source_pos=source,
            log_dist=log_dist.astype(np.float32),
            gc_km=g.gc[source].astype(np.float32),
            valid=reachable,
            held_b=held_b,
            density_stratum=int(self.strata[centre]),
            window_radius_km=radius,
            median_nn_km=g.median_nn_km,
            pool_size=int(len(pool)),
            max_detour=max_detour,
        )

    def generate(self, n_examples: int, max_attempts: int | None = None,
                 progress: bool = True):
        """Yield accepted examples until `n_examples` or the attempt budget runs out."""
        max_attempts = max_attempts or n_examples * 20
        produced = 0
        while produced < n_examples and self.stats.attempted < max_attempts:
            ex = self.attempt()
            if ex is None:
                continue
            produced += 1
            if progress and produced % 500 == 0:
                print(f"    {produced}/{n_examples} accepted "
                      f"(rate {self.stats.acceptance_rate:.1%}, "
                      f"cache hit {self.cache.hit_rate:.1%})", flush=True)
            yield ex
        self.cache.commit()


# --------------------------------------------------------------------------
# Shard I/O (§3.5)
# --------------------------------------------------------------------------

def write_shard(path: Path, examples: list[Example], meta: dict) -> None:
    """
    Pack examples into a padded .npz plus a JSON metadata sidecar.

    A shard that cannot name the water mask and city index that produced it is
    unusable -- the metadata is not optional bookkeeping.
    """
    if not examples:
        raise ValueError("refusing to write an empty shard")
    path.parent.mkdir(parents=True, exist_ok=True)
    E = len(examples)
    n_max = max(len(e.city_ids) for e in examples)

    city_ids = np.full((E, n_max), -1, dtype=np.int32)
    log_dist = np.full((E, n_max), np.nan, dtype=np.float32)
    gc_km = np.full((E, n_max), np.nan, dtype=np.float32)
    valid = np.zeros((E, n_max), dtype=bool)
    n = np.zeros(E, dtype=np.int16)
    source_pos = np.zeros(E, dtype=np.int16)
    stratum = np.zeros(E, dtype=np.int8)
    radius = np.zeros(E, dtype=np.float32)
    med_nn = np.zeros(E, dtype=np.float32)
    max_detour = np.zeros(E, dtype=np.float32)

    for e_i, e in enumerate(examples):
        m = len(e.city_ids)
        city_ids[e_i, :m] = e.city_ids
        log_dist[e_i, :m] = e.log_dist
        gc_km[e_i, :m] = e.gc_km
        valid[e_i, :m] = e.valid
        n[e_i] = m
        source_pos[e_i] = e.source_pos
        stratum[e_i] = e.density_stratum
        radius[e_i] = e.window_radius_km
        med_nn[e_i] = e.median_nn_km
        max_detour[e_i] = e.max_detour

    np.savez_compressed(path, city_ids=city_ids, n=n, source_pos=source_pos,
                        log_dist=log_dist, gc_km=gc_km, valid=valid,
                        density_stratum=stratum, window_radius_km=radius,
                        median_nn_km=med_nn, max_detour=max_detour)
    path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2))


def read_shard(path: Path):
    data = dict(np.load(path))
    meta_path = path.with_suffix(".meta.json")
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    return data, meta
