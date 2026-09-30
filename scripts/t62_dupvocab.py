#!/usr/bin/env python3
"""
Task 62 Block A3 -- DUPLICATE-COORDINATE TOKENS.

Inserts paired vocabulary entries at IDENTICAL coordinates for a sample of cities
spanning the density range, so the corpus contains two tokens that denote the same point.

WHY. Duplicates share position AND co-occurrence, so BOTH accounts of what the table
holds predict the two rows converge. The RESIDUAL is what discriminates:
  * a COORDINATE rule predicts convergence to the NOISE FLOOR -- the two tokens denote
    the same point, so nothing distinguishes them;
  * a CO-OCCURRENCE structure predicts a RESIDUAL set by each token's INDEPENDENT
    appearance history -- the twins are drawn into different windows at different times.

SAMPLE. 150 cities, 50 from each of the three frozen density strata
(`density_stratum`, a 500 km neighbour count binned into equal-size thirds by
`cities.annotate`), drawn WITHOUT replacement by a fixed seed, stratified so the
duplicate number can be read against density. Each sampled city c gets a twin token at
c's exact (lat, lon, x, y, z).

CONTROLS the brief requires, built into the same vocabulary so they are scored on the
same run:
  * matched control PAIRS at ~10, 50, 200, 600 km real separation -- these calibrate
    what a given embedding distance MEANS in km, which is what makes the duplicate
    number interpretable rather than just small;
  * the NOISE FLOOR -- rows of two cities with matched appearance counts and NO shared
    windows.
The control pairs are EXISTING city pairs (nothing inserted), selected by real
separation; only the duplicates add tokens.

V goes 9,521 -> 9,671. That changes the vocabulary, hence the sampler, which is where
the pad-mask failure lived -- so the arm asserts grad_norm at step 100 like every other.

    python3 scripts/t62_dupvocab.py
"""
from __future__ import annotations

import argparse, json, sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from swm.cities import CityIndex                                  # noqa: E402
from swm.geo import EARTH_R_KM                                    # noqa: E402

CACHE, RUNS = ROOT / "data" / "cache", ROOT / "runs"
FRAME = "cities_cities15000_wdedup_pop50000.parquet"
OUT_DIR = RUNS / "sep15" / "t62_dup"
SAMPLE_SEED = 6203
PER_STRATUM = 50
CONTROL_BANDS_KM = (10.0, 50.0, 200.0, 600.0)
CONTROLS_PER_BAND = 50


def pick_controls(df: pd.DataFrame, rng: np.random.Generator) -> dict:
    """Existing city pairs at ~10 / 50 / 200 / 600 km real separation."""
    from sklearn.neighbors import BallTree
    ll = np.radians(df[["lat", "lon"]].to_numpy())
    tree = BallTree(ll, metric="haversine")
    out = {}
    for band in CONTROL_BANDS_KM:
        lo, hi = band * 0.8, band * 1.25
        # candidates within hi, then filter to the band
        ind = tree.query_radius(ll, r=hi / EARTH_R_KM)
        pairs = []
        order = rng.permutation(len(df))
        for i in order:
            if len(pairs) >= CONTROLS_PER_BAND * 4:
                break
            for j in ind[i]:
                if j <= i:
                    continue
                d = _hav(ll[i], ll[j])
                if lo <= d <= hi:
                    pairs.append((int(i), int(j), float(d)))
                    break
        rng.shuffle(pairs)
        sel = pairs[:CONTROLS_PER_BAND]
        out[f"{band:g}km"] = {
            "target_km": band, "n": len(sel),
            "pairs": [[a, b] for a, b, _ in sel],
            "sep_km": [d for _, _, d in sel],
            "sep_km_median": float(np.median([d for *_, d in sel])) if sel else None,
        }
    return out


def _hav(a, b) -> float:
    dlat, dlon = b[0] - a[0], b[1] - a[1]
    h = np.sin(dlat / 2) ** 2 + np.cos(a[0]) * np.cos(b[0]) * np.sin(dlon / 2) ** 2
    return float(2 * np.arcsin(np.sqrt(h)) * EARTH_R_KM)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--per-stratum", type=int, default=PER_STRATUM)
    p.add_argument("--seed", type=int, default=SAMPLE_SEED)
    a = p.parse_args(argv)

    idx = CityIndex.load(CACHE / FRAME)
    df = idx.df.copy()
    n0 = len(df)
    rng = np.random.default_rng(a.seed)

    # --- stratified sample of cities to duplicate ---------------------------------
    picks = []
    for s in sorted(df.density_stratum.unique()):
        pool = df.index[df.density_stratum == s].to_numpy()
        picks.append(rng.choice(pool, size=a.per_stratum, replace=False))
    picks = np.sort(np.concatenate(picks))

    twins = df.loc[picks].copy()
    twins["city_id"] = np.arange(n0, n0 + len(twins), dtype="int32")
    twins["geonameid"] = -twins["geonameid"].to_numpy()        # negative == synthetic
    twins["name"] = twins["name"].astype(str) + " [DUP]"
    # global_id is DELIBERATELY inherited from the parent, not made fresh. It is the
    # key into `wetkey_coords.npz`, i.e. the address the water cache computes crossings
    # from. The twin sits at the parent's exact coordinates, so the water between the
    # twin and any third city IS the water between the parent and that city -- sharing
    # the key is not a shortcut, it is the correct value. A fresh global_id would point
    # past the end of the coordinate table and `WetCache.for_frame` rejects it, which is
    # the §13 cache-keying guard doing its job.
    # lat/lon/x/y/z/population/density columns are carried over UNCHANGED: the twin is
    # the same point. nn_dist_km/local_density are stale by construction (the twin is
    # 0 km away) and are NOT used by the generator -- recorded here, not relied on.

    out = pd.concat([df, twins], ignore_index=True)
    assert (out.city_id.to_numpy() == np.arange(len(out))).all(), "city_id must be the row index"

    # --- witnesses ----------------------------------------------------------------
    pair_ids = [[int(df.loc[i, "city_id"]), int(t)]
                for i, t in zip(picks, twins.city_id.to_numpy())]
    sep = [_hav(np.radians(out.loc[p0, ["lat", "lon"]].to_numpy().astype(float)),
                np.radians(out.loc[p1, ["lat", "lon"]].to_numpy().astype(float)))
           for p0, p1 in pair_ids]
    controls = pick_controls(df, rng)

    meta = {
        "arm": "t62_dup", "V_before": int(n0), "V_after": int(len(out)),
        "n_duplicated": int(len(twins)), "per_stratum": a.per_stratum,
        "sample_seed": a.seed,
        "sample_by_stratum": {int(s): int((twins.density_stratum == s).sum())
                              for s in sorted(twins.density_stratum.unique())},
        "duplicate_pairs": pair_ids,
        "duplicate_sep_km_max": float(np.max(sep)),
        "control_bands": controls,
        "source_frame": FRAME,
        "source_hash": idx.hash(),
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    newframe = CACHE / "cities_cities15000_wdedup_pop50000_DUP150.parquet"
    CityIndex(out).save(newframe)
    meta["new_frame"] = str(newframe.relative_to(ROOT))
    meta["new_hash"] = CityIndex.load(newframe).hash()
    (OUT_DIR / "dup_manifest.json").write_text(json.dumps(meta, indent=2))

    print(f"V {n0} -> {len(out)}  ({len(twins)} twins)")
    print(f"max twin separation: {np.max(sep):.9f} km (must be 0)")
    print("sample by stratum:", meta["sample_by_stratum"])
    for b, c in controls.items():
        print(f"  control {b}: n={c['n']} median sep {c['sep_km_median']:.2f} km")
    print(f"wrote {newframe}")
    print(f"wrote {OUT_DIR/'dup_manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
