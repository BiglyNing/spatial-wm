"""
Water-aware deduplication (Task 9).

`cities.dedup_within_km` merges any two places within 10 km, keeping the larger, and
never looks at the water mask. For a strait narrower than 10 km that fuses both shores
into a single node *before* the water rule is ever consulted, so the crossing stops
existing as a graph question upstream of every barrier experiment (FINDINGS §19b).

The fix is one extra condition on the merge, not a new rule: a place is absorbed into a
larger neighbour only if the great circle between them crosses at most `max_water_km` of
water. Everything else -- the population-desc, geonameid-asc order, the greedy pass, the
10 km radius -- is unchanged, so the frame this produces differs from the old one only by
insertion of the places the old pass wrongly deleted.

Two consequences worth stating because they are easy to get wrong:

  * The greedy is still order-dependent and still deterministic. A place that survives
    because water separates it from its absorber becomes a keeper in its own turn and
    suppresses its own dry neighbours.
  * `city_id` is a row index into the frame, so restoring rows renumbers everything
    after the first restoration. Every cached water pair is keyed on the *old* numbering
    (`cities_cities15000.parquet` row order), so the new frame carries `wet_key`: the old
    row index where the geonameid survives in the old frame, and a fresh id above the old
    frame's length where it does not. Water cached under the old numbering therefore
    stays valid; nothing is recomputed except for genuinely new places.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

from .cities import EARTH_R_KM, _radians_latlon


def merge_candidates(df: pd.DataFrame, radius_km: float = 10.0):
    """
    Every (keeper, absorbed) pair the *dry* greedy pass would create, in the order it
    creates them.

    Returned as (keeper_row, absorbed_row, gc_km) arrays against a frame already sorted
    by (population desc, geonameid asc). This is the exact set of merges the water test
    has to adjudicate -- computing water for all 72k within-10 km pairs instead would be
    ~4x the geometry for no change in the outcome.
    """
    tree = BallTree(_radians_latlon(df), metric="haversine")
    nb = tree.query_radius(_radians_latlon(df), r=radius_km / EARTH_R_KM)
    lat = df["lat"].to_numpy(dtype=np.float64)
    lon = df["lon"].to_numpy(dtype=np.float64)

    suppressed = np.zeros(len(df), dtype=bool)
    ka, kb = [], []
    for i in range(len(df)):
        if suppressed[i]:
            continue
        for j in nb[i]:
            j = int(j)
            if j == i or suppressed[j]:
                continue
            ka.append(i)
            kb.append(j)
            suppressed[j] = True
        suppressed[i] = True
    ka = np.asarray(ka, dtype=np.int64)
    kb = np.asarray(kb, dtype=np.int64)
    from .geo import haversine_km
    gc = haversine_km(lat[ka], lon[ka], lat[kb], lon[kb])
    return ka, kb, gc


def dedup_within_km_water(df: pd.DataFrame, wet_max_of, radius_km: float = 10.0,
                          max_water_km: float = 1.0):
    """
    Greedy dedup that refuses to merge across water.

    `wet_max_of(i, j)` returns the longest single over-water piece of the great circle
    between rows i and j of the *sorted* frame, in km. It is passed in rather than
    computed here so the (expensive, parallelisable) geometry can be done once up front
    and this pass stays a pure function of it.

    Returns (kept frame, record of every merge that was refused).
    """
    df = df.sort_values(["population", "geonameid"],
                        ascending=[False, True]).reset_index(drop=True)
    tree = BallTree(_radians_latlon(df), metric="haversine")
    nb = tree.query_radius(_radians_latlon(df), r=radius_km / EARTH_R_KM)

    keep = np.zeros(len(df), dtype=bool)
    suppressed = np.zeros(len(df), dtype=bool)
    refused = []
    for i in range(len(df)):
        if suppressed[i]:
            continue
        keep[i] = True
        for j in nb[i]:
            j = int(j)
            if j == i or suppressed[j]:
                continue
            w = wet_max_of(i, j)
            if w > max_water_km:
                refused.append((i, j, float(w)))
                continue          # survives; may become a keeper on its own turn
            suppressed[j] = True
        suppressed[i] = True
    return df[keep].reset_index(drop=True), refused
