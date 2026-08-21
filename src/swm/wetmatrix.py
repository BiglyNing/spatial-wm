"""
Dense per-vocabulary water matrix with a lazy tail.

`scripts/wetmat.py` precomputes the longest-single-crossing for every pair within a
distance limit and leaves the rest at -1. Almost nothing needs the rest: at the corpus
operating point 0.0015% of candidate edges exceed 3,000 km. But "almost nothing" is not
"nothing", and a sweep that silently treated -1 as 0 would admit an ocean crossing on
the strength of a pair nobody measured.

`WetMatrix` therefore returns the precomputed value where it exists and computes the
handful of long pairs on demand, memoizing them in the array itself. The fallback loads
the water mask lazily, so a run that never needs it never pays for it.
"""

from __future__ import annotations

import numpy as np


class WetMatrix:
    def __init__(self, wet, lat, lon, raw_dir, cache_dir, resolution="50m"):
        self.w = wet
        self.lat = np.asarray(lat, dtype=np.float64)
        self.lon = np.asarray(lon, dtype=np.float64)
        self._raw, self._cache, self._res = raw_dir, cache_dir, resolution
        self._mask = None
        self.lazy = 0

    @property
    def mask(self):
        if self._mask is None:
            from .geo import WaterMask
            self._mask = WaterMask.load_or_build(self._raw, self._cache, self._res)
        return self._mask

    def submatrix(self, rows, needed) -> np.ndarray:
        """
        The [m, m] water block for `rows`, guaranteed finite wherever `needed` is True.

        `needed` is the candidate mask -- only pairs the length and locality rules
        already admitted can affect the graph, so only those are filled.
        """
        sub = self.w[np.ix_(rows, rows)].astype(np.float64)
        miss = needed & (sub < 0)
        if miss.any():
            iu, ju = np.where(np.triu(miss, 1))
            for u, v in zip(iu, ju):
                a, b = int(rows[u]), int(rows[v])
                _, m = self.mask.wet_profile(self.lat[a], self.lon[a],
                                             self.lat[b], self.lon[b])
                self.w[a, b] = self.w[b, a] = m
                sub[u, v] = sub[v, u] = m
                self.lazy += 1
        return sub
