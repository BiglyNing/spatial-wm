#!/usr/bin/env python3
"""
Extend the per-city geographic caches to cover the places the water-aware dedup restores.

`city_coast_dist.npz` and `city_landmass_full.npz` are addressed by the pair cache's
`global_id`. Restored places carry fresh ids above the old frame's length, so every
consumer of those arrays would index past the end. This recomputes the two quantities
for exactly the new ids and writes `*_wd.npz` alongside the originals -- the originals
are left untouched so anything still reading the old frame keeps working.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
RAW, CACHE = ROOT/"data"/"raw", ROOT/"data"/"cache"

from swm.coast import Coastline                     # noqa: E402
from swm.geo import landmass_labels                 # noqa: E402

co = np.load(CACHE/"city_coast_dist.npz")
lm = np.load(CACHE/"city_landmass_full.npz")
wk = np.load(CACHE/"wetkey_coords.npz")
lat, lon = wk["lat"], wk["lon"]
N_old, N = len(co["d_coast_km"]), len(lat)
print(f"old ids {N_old:,} -> {N:,} ({N - N_old:,} restored)")

coast = Coastline.load_or_build(RAW, CACHE, "50m", 2.0)
d = np.empty(N); d[:N_old] = co["d_coast_km"]
d[N_old:] = coast.distance_km(lat[N_old:], lon[N_old:])
np.savez_compressed(CACHE/"city_coast_dist_wd.npz", d_coast_km=d,
                    coast_hash=coast.hash, n_old=N_old)

lab, meta = landmass_labels(RAW, CACHE, lat[N_old:], lon[N_old:], "50m")
L = np.empty(N, dtype=np.int32); L[:N_old] = lm["landmass"]; L[N_old:] = lab
np.savez_compressed(CACHE/"city_landmass_full_wd.npz", landmass=L,
                    land_sha256=str(lm["land_sha256"]), n_old=N_old)
print("wrote city_coast_dist_wd.npz and city_landmass_full_wd.npz")
