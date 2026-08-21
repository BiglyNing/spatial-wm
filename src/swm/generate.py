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
                    shortest_paths)


@dataclass(frozen=True)
class GenConfig:
    n_min: int = 20
    n_max: int = 60
    radius_km_lo: float = 300.0
    radius_km_hi: float = 3000.0
    min_reach_frac: float = 0.5     # source must reach this share of the subset
    detour_tau: float = 1.3         # at least one destination must detour this much
    min_travel_km: float = 1.0      # clamp before log

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class Example:
    city_ids: np.ndarray        # [n] global ids
    source_pos: int             # index within the set
    log_dist: np.ndarray        # [n] label; nan at source and unreachable
    gc_km: np.ndarray           # [n] straight-line from source
    valid: np.ndarray           # [n] bool: reachable, non-source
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

    @property
    def acceptance_rate(self) -> float:
        return self.accepted / self.attempted if self.attempted else 0.0


class Generator:
    """Draws examples. Owns the RNG; the WetCache is shared and passed in."""

    def __init__(self, index: CityIndex, cache: WetCache, rules: EdgeRules,
                 cfg: GenConfig, seed: int = 0):
        self.index = index
        self.cache = cache
        self.rules = rules
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self.tree = index.tree()
        self.latlon = index.df[["lat", "lon"]].to_numpy(dtype=np.float64)
        self.latlon_rad = index.latlon_rad
        self.strata = index.df["density_stratum"].to_numpy()
        self.stats = GenStats()

    # -- one attempt ----------------------------------------------------
    def _sample_window(self):
        """(pool of candidate rows, window radius) or None if the window is too empty."""
        centre = int(self.rng.integers(self.index.n))
        radius = float(np.exp(self.rng.uniform(np.log(self.cfg.radius_km_lo),
                                               np.log(self.cfg.radius_km_hi))))
        pool = self.tree.query_radius(self.latlon_rad[centre:centre + 1],
                                      r=radius / EARTH_R_KM)[0]
        if len(pool) < self.cfg.n_min:
            return None
        return pool, radius, centre

    def _wet_lookup(self, i: int, j: int) -> tuple[float, float]:
        """(cumulative, longest single crossing) -- the graph picks per `water_rule`."""
        return self.cache.get(i, j)[1:]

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
        g = build_subset_graph(rows, self.latlon[rows], self._wet_lookup, self.rules)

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

        self.stats.accepted += 1
        return Example(
            city_ids=rows.astype(np.int32),
            source_pos=source,
            log_dist=log_dist.astype(np.float32),
            gc_km=g.gc[source].astype(np.float32),
            valid=reachable,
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
