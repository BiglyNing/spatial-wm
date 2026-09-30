#!/usr/bin/env python3
"""
Task 59 Block A0 -- audit what varies across the §41b spacing sweep.

The sweep (`task46_a2_coherence.SWEEP`) moves the median nearest-fitted distance from
31 km to ~1,546 km by going from random scatter to ever-larger contiguous blocks. The
objection §41b has to answer is that something ELSE moves with it. This script measures
what, BEFORE Block A picks a control, because count-matching and coverage-matching are
different experiments and guessing wrong wastes the run.

Per sweep point, reproducing `sweep_point`'s fold construction EXACTLY (same
`folds_at` clamp, same rng 4242, same MAX_FOLDS pick, same >=40-city region filter and
same len(fit)>=20 / len(ev)>=2 fold filter):

  N_fit, N_eval            -- per fold, summed and averaged over the folds actually used
  per-region fit counts    -- the fit set is built WITHIN a region, so this is the unit
  convex hull area         -- of the FIT set, km^2. Computed in an azimuthal-equidistant
                              projection about the fit set's own centroid, then a 2-D
                              convex hull. `frames.outside_hull_frac` is degenerate on
                              the sphere (every city is a hull vertex, §41b's docstring);
                              an AREA in a local projection is not.
  500 km grid occupancy    -- fraction of the region's POPULATED cells holding >=1 fitted
                              city. "Populated" = holds >=1 corpus city, so the grid is
                              over populated land by construction rather than by a
                              coastline file. Cells are equal-area: 500 km latitude
                              bands, and within each band a longitude step of
                              500/(111.19 cos(lat)) km.
  train R^2 and test R^2   -- the same linear reader, refit identically; train R^2 is
                              read on the fit rows themselves. §13 requires a train fit
                              to be asserted before any test null is believed.

    python3 scripts/t59_blockA0.py --tables baseline_seed0 baseline_seed1 baseline_seed2
"""
from __future__ import annotations

import argparse, json, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from swm import frames as F                                          # noqa: E402
from swm.cities import CityIndex                                     # noqa: E402
from swm.locks import single_writer                                  # noqa: E402
from swm.probes import _fit_predict, _r2                             # noqa: E402
from task46_a2_coherence import (SWEEP, MAX_FOLDS, REGION_FILE, FRAME,  # noqa: E402
                                 CACHE, SPLIT_RNG, folds_at, load_tables)

OUT = ROOT / "runs" / "sep12"
GRID_KM = 500.0
EARTH_R = F.EARTH_R_KM


# ---------------------------------------------------------------- geometry
def hull_area_km2(xyz_unit: np.ndarray) -> float:
    """Convex hull area of a point set on the sphere, km^2, via an azimuthal-equidistant
    projection about its own centroid. Exact for small patches, and monotone in extent
    for region-sized ones, which is all the control needs."""
    from scipy.spatial import ConvexHull, QhullError
    if len(xyz_unit) < 3:
        return 0.0
    c = xyz_unit.mean(0)
    n = np.linalg.norm(c)
    if n < 1e-12:
        return float("nan")
    c = c / n
    # local orthonormal tangent basis at c
    t = np.array([0.0, 0.0, 1.0])
    if abs(c @ t) > 0.9:
        t = np.array([1.0, 0.0, 0.0])
    e1 = np.cross(c, t); e1 /= np.linalg.norm(e1)
    e2 = np.cross(c, e1)
    cosang = np.clip(xyz_unit @ c, -1.0, 1.0)
    ang = np.arccos(cosang)                       # geodesic angle from centre
    u = xyz_unit @ e1
    v = xyz_unit @ e2
    nrm = np.hypot(u, v)
    nrm[nrm < 1e-15] = 1.0
    r = ang * EARTH_R                             # equidistant radius, km
    P = np.column_stack([r * u / nrm, r * v / nrm])
    try:
        return float(ConvexHull(P).volume)        # 2-D hull "volume" == area
    except (QhullError, Exception):
        return float("nan")


def grid_cells(latlon: np.ndarray) -> np.ndarray:
    """Equal-area ~500 km cell id per city, as a packed int64 (band, lonbin)."""
    lat, lon = latlon[:, 0], latlon[:, 1]
    dlat = GRID_KM / 111.19
    band = np.floor((lat + 90.0) / dlat).astype(np.int64)
    latc = (band + 0.5) * dlat - 90.0
    dlon = GRID_KM / (111.19 * np.maximum(np.cos(np.radians(latc)), 1e-3))
    dlon = np.minimum(dlon, 360.0)
    lonb = np.floor((lon + 180.0) / dlon).astype(np.int64)
    return band * 100000 + lonb


# ---------------------------------------------------------------- the audit
def audit(tables, xyz, latlon, region):
    cells_all = grid_cells(latlon)
    rows = []
    for design, k in SWEEP:
        rng = np.random.default_rng(4242)         # EXACTLY sweep_point's stream
        nf_reg = []
        nfit, nev, hulls, occ, reg_fit_counts = [], [], [], [], {}
        r2tr = {n: [] for n in tables}
        r2te = {n: [] for n in tables}
        per_reg_pred = {n: {} for n in tables}
        for r in np.unique(region):
            m = np.nonzero(region == r)[0]
            if len(m) < 40:
                continue
            folds = folds_at(design, k, xyz[m])
            nf_reg.append(F.nearest_fit_km(xyz[m], folds))
            pick = (np.arange(len(folds)) if len(folds) <= MAX_FOLDS
                    else rng.choice(len(folds), MAX_FOLDS, replace=False))
            # the region's populated cells -- the denominator for occupancy
            reg_cells = np.unique(cells_all[m])
            fitc = []
            yt = {n: [] for n in tables}
            yp = {n: [] for n in tables}
            for fi in pick:
                fit_i, ev_i = folds[fi]
                if len(fit_i) < 20 or len(ev_i) < 2:
                    continue
                nfit.append(len(fit_i)); nev.append(len(ev_i)); fitc.append(len(fit_i))
                hulls.append(hull_area_km2(xyz[m][fit_i]))
                occ.append(len(np.unique(cells_all[m][fit_i])) / len(reg_cells))
                yf, ye = xyz[m][fit_i], xyz[m][ev_i]
                for n, (E, _) in tables.items():
                    xf, xe = E[m][fit_i], E[m][ev_i]
                    p_te = _fit_predict(xf, yf, xe, "regression", "linear", SPLIT_RNG)
                    p_tr = _fit_predict(xf, yf, xf, "regression", "linear", SPLIT_RNG)
                    r2tr[n].append(_r2(yf, p_tr))
                    yt[n].append(ye); yp[n].append(p_te)
            if fitc:
                reg_fit_counts[int(r)] = float(np.mean(fitc))
            for n in tables:
                if yt[n]:
                    per_reg_pred[n][int(r)] = (np.concatenate(yt[n]),
                                               np.concatenate(yp[n]))
        for n in tables:
            r2te[n] = [_r2(a, b) for a, b in per_reg_pred[n].values()]
        rows.append({
            "design": design, "k": int(k),
            "nearest_fit_km": float(np.median(nf_reg)) if nf_reg else float("nan"),
            "n_folds_used": len(nfit),
            "N_fit_mean": float(np.mean(nfit)), "N_fit_median": float(np.median(nfit)),
            "N_fit_min": int(np.min(nfit)), "N_fit_max": int(np.max(nfit)),
            "N_eval_mean": float(np.mean(nev)), "N_eval_median": float(np.median(nev)),
            "N_eval_min": int(np.min(nev)), "N_eval_max": int(np.max(nev)),
            "per_region_fit_counts": reg_fit_counts,
            "hull_area_km2_mean": float(np.nanmean(hulls)),
            "hull_area_km2_median": float(np.nanmedian(hulls)),
            "grid500_occupancy_mean": float(np.mean(occ)),
            "grid500_occupancy_median": float(np.median(occ)),
            "train_r2": {n: float(np.median(v)) for n, v in r2tr.items()},
            "train_r2_min": {n: float(np.min(v)) for n, v in r2tr.items()},
            "test_r2_median_over_regions": {n: float(np.median(v)) if v else float("nan")
                                            for n, v in r2te.items()},
            "n_regions": {n: len(v) for n, v in r2te.items()},
        })
        t = rows[-1]
        print(f"  {design:12s} k={k:<5d} nf {t['nearest_fit_km']:7.1f} km   "
              f"N_fit {t['N_fit_mean']:7.1f}  N_eval {t['N_eval_mean']:7.1f}  "
              f"hull {t['hull_area_km2_mean']:12.3e}  occ {t['grid500_occupancy_mean']:.3f}  "
              f"trainR2 {min(t['train_r2'].values()):+.4f}  "
              f"testR2 {np.median(list(t['test_r2_median_over_regions'].values())):+.4f}",
              flush=True)
    return rows


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tables", nargs="+",
                   default=["baseline_seed0", "baseline_seed1", "baseline_seed2"])
    p.add_argument("--out", default=str(OUT / "t59_A0.json"))
    a = p.parse_args(argv)

    region = np.load(REGION_FILE)["region"].astype(int)
    rsha = F.sha256_file(REGION_FILE)[:16]
    if rsha != "da1ccf45741825eb":
        raise SystemExit(f"region sha {rsha} != frozen")
    idx = CityIndex.load(CACHE / FRAME)
    latlon = idx.df[["lat", "lon"]].to_numpy(float)
    tables, xyz, kpu = load_tables(set(a.tables), [], False, None)
    if not tables:
        raise SystemExit("no tables loaded")
    print(f"{len(tables)} tables: {sorted(tables)}\n{len(SWEEP)} sweep points, "
          f"V={idx.n}, region sha {rsha}\n", flush=True)

    t0 = time.time()
    rows = audit(tables, xyz, latlon, region)

    # what actually moves, as ratios across the swept range
    def span(key):
        v = [r[key] for r in rows]
        return {"min": float(np.min(v)), "max": float(np.max(v)),
                "ratio_max_over_min": float(np.max(v) / np.min(v)) if np.min(v) > 0
                else float("inf")}
    rep = {
        "task": "t59_A0", "region_file": REGION_FILE.name, "region_sha256_16": rsha,
        "V": int(idx.n), "grid_km": GRID_KM, "max_folds": MAX_FOLDS,
        "tables": {n: lab for n, (_, lab) in tables.items()},
        "sweep": rows,
        "varies": {k: span(k) for k in ("nearest_fit_km", "N_fit_mean", "N_eval_mean",
                                        "hull_area_km2_mean", "grid500_occupancy_mean")},
        "elapsed_s": time.time() - t0,
    }
    o = Path(a.out); o.parent.mkdir(parents=True, exist_ok=True)
    with single_writer(o):
        o.write_text(json.dumps(rep, indent=2, default=float))
    print(f"\nwrote {o}  ({rep['elapsed_s']:.1f}s)")
    for k, v in rep["varies"].items():
        print(f"  {k:26s} {v['min']:12.4g} -> {v['max']:12.4g}   "
              f"x{v['ratio_max_over_min']:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
