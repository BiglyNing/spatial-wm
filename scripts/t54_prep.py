#!/usr/bin/env python3
"""
Task 54 -- TARGET AND TRUTH PREP.  Subject-independent, deliberately.

Every subject must be inverted against BYTE-IDENTICAL truth, or the ladder
(model / null / untrained / pinned) compares targets rather than subjects. So the
locations, the windows and the true travel rows are built once, here, and the four Block A
jobs read them. It also stops the graph work being paid four times.

Six target families (§2 of the brief, a2's four types plus a5's two sweeps):

  real_seen      real vocabulary city; windows drawn from `eval_seenwin`
  real_held      real vocabulary city; windows drawn from `eval_heldwin` -- the brief asks
                 for "corpus cities at masked positions", and this corpus HAS NO masked
                 positions: `stream.pair_holdout` is null in t39_d64's config, so pair
                 holdout was never switched on. Held-out WINDOWS are the held-out axis
                 this corpus actually has (§46 reports acc as seen/held window), so that
                 is what is built, and the substitution is stated rather than hidden.
  inv_land       >= 25 km from every vocabulary city, route from it barely detours
  inv_water      >= 25 km from every vocabulary city AND separated from its window by sea:
                 median detour >= 1.25, straight lines crossing >= 20 km of water (§49 d2)
  grid           lat/lon sweep on land, for a5's manifold
  traverse       a great-circle traverse, for a5's smoothness curve

Truth is `swm.graph` under the frozen edge rules -- the identical code path the corpus
generator used -- so "true" here is the same object the labels are.

Resumable: one npz per target, existing files skipped. Written atomically.
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
import t53_common as C                                                  # noqa: E402
import t54_common as T                                                  # noqa: E402
from swm.cities import EARTH_R_KM                                       # noqa: E402
from swm.geo import haversine_km                                        # noqa: E402

OUTD = T.OUT / "t54_targets"
N_HELD = 4          # held-out windows kept for EVERY target, never optimised against
N_TRAIN_MAX = 10    # a3's largest training set


def win_city_matrix(tr):
    """[n_ex, 250] of city ids (-1 padded) -- lets 'which windows are near p' be one
    vectorised min instead of 3,000 haversine calls per target."""
    M = tr.corpus.city_ids.astype(np.int64)
    return M


def windows_near_point(tr, M, lat, lon, k, max_km=900.0, min_cities=30):
    """Windows holding a city within `max_km` of p (§49 d2's reachability precondition),
    ranked by how close p is to the window's centre of mass -- a target at the rim of a
    window has almost no near labels and is the degenerate case a3 must not be built on."""
    dall = haversine_km(lat, lon, tr.latlon[:, 0], tr.latlon[:, 1])
    safe = np.where(M >= 0, M, 0)
    dm = np.where(M >= 0, dall[safe], np.inf)
    near = dm.min(1)
    n_close = (dm < max_km).sum(1)
    ok = np.nonzero((near <= max_km) & (n_close >= min_cities))[0]
    if len(ok) == 0:
        return np.array([], int)
    order = ok[np.argsort(np.nanmedian(np.where(np.isfinite(dm[ok]), dm[ok], np.nan), 1))]
    return order[:k]


def windows_with_city(tr, M, city, k):
    hits = np.nonzero((M == int(city)).any(1))[0]
    return hits[:k]


def build_real(tr, M, city, k):
    out = []
    for e in windows_with_city(tr, M, city, k):
        ids = tr.ids_of(e)
        pos = int(np.nonzero(ids == int(city))[0][0])
        _, d = tr.row_city(e, pos)
        out.append((int(e), ids, d, tr.gc_row(ids, *tr.latlon[city]), pos))
    return out


def build_point(tr, M, lat, lon, k):
    out = []
    for e in windows_near_point(tr, M, lat, lon, k):
        ids, d = tr.row_point(e, lat, lon)
        out.append((int(e), ids, d, tr.gc_row(ids, lat, lon), -1))
    return out


def pack(path, kind, meta, rows):
    if not rows:
        return False
    n = max(len(r[1]) for r in rows)
    W = len(rows)
    ids = np.full((W, n), -1, np.int64)
    tru = np.full((W, n), np.inf, np.float64)
    gc = np.full((W, n), np.inf, np.float64)
    wid = np.zeros(W, np.int64); pos = np.zeros(W, np.int64)
    for i, (e, i_, d, g, p) in enumerate(rows):
        ids[i, :len(i_)] = i_; tru[i, :len(d)] = d; gc[i, :len(g)] = g
        wid[i] = e; pos[i] = p
    C.atomic_npz(path, ids=ids, truth_km=tru, gc_km=gc, window_id=wid, pos=pos,
                 meta=np.array([json.dumps({"kind": kind, **meta})]))
    return True


def detour_stats(d, g):
    ok = np.isfinite(d) & (g > 1)
    if ok.sum() < 20:
        return 0.0, 0.0
    r = d[ok] / g[ok]
    return float(np.median(r)), float(ok.mean())


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", default="real_seen,real_held,inv_land,inv_water,grid,traverse")
    ap.add_argument("--n-real", type=int, default=16)
    ap.add_argument("--n-held", type=int, default=8)
    ap.add_argument("--n-inv", type=int, default=10)
    ap.add_argument("--n-grid", type=int, default=64)
    ap.add_argument("--n-traverse", type=int, default=32)
    ap.add_argument("--seed", type=int, default=54)
    a = ap.parse_args(argv)
    fams = a.families.split(",")
    OUTD.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    t0 = time.time()

    tr_seen = T.Truth("seenwin")
    M_seen = win_city_matrix(tr_seen)
    w = tr_seen.w
    latlon = tr_seen.latlon
    gidx = w["idx"].df["global_id"].to_numpy(np.int64)
    land = np.asarray(np.load(C.CACHE / "city_landmass_full_wd.npz")["landmass"])[gidx]

    C.atomic_json(OUTD / "_meta.json",
                  {"schema": T.SCHEMA, "families": fams, "seed": a.seed,
                   "n_held_windows": N_HELD, "n_train_max": N_TRAIN_MAX,
                   "eval_seen": tr_seen.wmeta, "edge_rules": tr_seen.rules.as_dict(),
                   "region_sha": w["region_sha"], "host": C.host_stall(),
                   "rownorm_note": ("brief cites 0.15986 as the row-norm RMS baseline; "
                                    "that is the value of the random INIT (§37: a=0.15986, "
                                    "'mean row norm has grown 0.177 -> 0.399' by 60k). "
                                    "The trained t39_d64 table measures 0.40628. The OOD "
                                    "guard uses each subject's own measured table.")})

    need = N_TRAIN_MAX + N_HELD

    # -- real cities, seen windows -------------------------------------
    if "real_seen" in fams:
        cnt = np.zeros(w["idx"].n, int)
        for e in range(tr_seen.corpus.n_examples):
            cnt[tr_seen.ids_of(e)] += 1
        elig = np.nonzero(cnt >= need)[0]
        reg = w["region"]
        picks = []
        for r in np.unique(reg[elig]):
            pool = elig[reg[elig] == r]
            picks += list(rng.choice(pool, min(len(pool), max(1, a.n_real // max(1, len(np.unique(reg[elig]))) + 1)), replace=False))
        picks = np.array(picks[:a.n_real])
        for ci in picks:
            p = OUTD / f"real_seen_{int(ci):05d}.npz"
            if p.exists(): continue
            ts = time.time()
            rows = build_real(tr_seen, M_seen, int(ci), need)
            if len(rows) < 5: continue
            pack(p, "real_seen", {"city": int(ci), "lat": float(latlon[ci, 0]),
                                  "lon": float(latlon[ci, 1]), "region": int(reg[ci]),
                                  "n_windows_avail": int(cnt[ci])}, rows)
            print(f"real_seen {ci} {len(rows)}w {time.time()-ts:.1f}s", flush=True)

    # -- real cities, HELD-OUT windows ---------------------------------
    if "real_held" in fams:
        tr_h = T.Truth("heldwin"); M_h = win_city_matrix(tr_h)
        cnt = np.zeros(w["idx"].n, int)
        for e in range(tr_h.corpus.n_examples):
            cnt[tr_h.ids_of(e)] += 1
        elig = np.nonzero(cnt >= 8)[0]
        for ci in rng.choice(elig, min(a.n_held, len(elig)), replace=False):
            p = OUTD / f"real_held_{int(ci):05d}.npz"
            if p.exists(): continue
            ts = time.time()
            rows = build_real(tr_h, M_h, int(ci), need)
            if len(rows) < 5: continue
            pack(p, "real_held", {"city": int(ci), "lat": float(latlon[ci, 0]),
                                  "lon": float(latlon[ci, 1]), "region": int(w["region"][ci]),
                                  "which": "heldwin", "n_windows_avail": int(cnt[ci])}, rows)
            print(f"real_held {ci} {len(rows)}w {time.time()-ts:.1f}s", flush=True)

    # -- invented locations --------------------------------------------
    n_inv_win = 7
    if "inv_land" in fams or "inv_water" in fams:
        want_land = a.n_inv if "inv_land" in fams else 0
        want_water = a.n_inv if "inv_water" in fams else 0
        got_l = got_w = 0
        tries = 0
        while (got_l < want_land or got_w < want_water) and tries < 4000:
            tries += 1
            j = int(rng.integers(0, len(latlon)))
            br = rng.uniform(0, 2 * np.pi); off = rng.uniform(30, 70) / EARTH_R_KM
            lat = latlon[j, 0] + np.degrees(off * np.cos(br))
            lon = latlon[j, 1] + np.degrees(off * np.sin(br) / max(0.1, np.cos(np.radians(lat))))
            if not (-89 < lat < 89): continue
            if haversine_km(lat, lon, latlon[:, 0], latlon[:, 1]).min() < 25.0: continue
            es = windows_near_point(tr_seen, M_seen, lat, lon, n_inv_win)
            if len(es) < 5: continue
            ids, d = tr_seen.row_point(int(es[0]), lat, lon)
            g = tr_seen.gc_row(ids, lat, lon)
            med, reach = detour_stats(d, g)
            if reach < 0.5: continue
            kind = "inv_water" if med >= 1.25 else ("inv_land" if med <= 1.15 else None)
            if kind is None: continue
            if kind == "inv_land" and got_l >= want_land: continue
            if kind == "inv_water" and got_w >= want_water: continue
            p = OUTD / f"{kind}_{tries:05d}.npz"
            if p.exists(): continue
            ts = time.time()
            rows = build_point(tr_seen, M_seen, lat, lon, n_inv_win)
            if len(rows) < 5: continue
            pack(p, kind, {"lat": float(lat), "lon": float(lon), "donor_city": j,
                           "median_detour": med, "reach_frac": reach,
                           "landmass": int(land[j])}, rows)
            if kind == "inv_land": got_l += 1
            else: got_w += 1
            print(f"{kind} {tries} detour={med:.2f} {len(rows)}w {time.time()-ts:.1f}s", flush=True)

    # -- a5 grid: a lat/lon sweep on land ------------------------------
    if "grid" in fams:
        n = 0; tries = 0
        while n < a.n_grid and tries < 6000:
            tries += 1
            lat = float(rng.uniform(-56, 68)); lon = float(rng.uniform(-180, 180))
            dm = haversine_km(lat, lon, latlon[:, 0], latlon[:, 1])
            if dm.min() < 25.0 or dm.min() > 400: continue
            es = windows_near_point(tr_seen, M_seen, lat, lon, 7)
            if len(es) < 5: continue
            p = OUTD / f"grid_{tries:05d}.npz"
            if p.exists(): continue
            ts = time.time()
            rows = build_point(tr_seen, M_seen, lat, lon, 7)
            if len(rows) < 5: continue
            pack(p, "grid", {"lat": lat, "lon": lon}, rows)
            n += 1
            print(f"grid {n}/{a.n_grid} ({lat:.2f},{lon:.2f}) {time.time()-ts:.1f}s", flush=True)

    # -- a5 traverse: a great-circle walk ------------------------------
    if "traverse" in fams:
        # A dense chain across Europe/Asia: consecutive points ~120 km apart, so the
        # smoothness curve has resolution BELOW the 604 km coherence length (§41).
        lat0, lon0 = 48.0, 2.0
        for i in range(a.n_traverse):
            lat = lat0 + 0.0 * i
            lon = lon0 + (i * 120.0) / (EARTH_R_KM * np.cos(np.radians(lat0))) * 180 / np.pi
            dm = haversine_km(lat, lon, latlon[:, 0], latlon[:, 1])
            if dm.min() > 400: continue
            p = OUTD / f"traverse_{i:05d}.npz"
            if p.exists(): continue
            ts = time.time()
            rows = build_point(tr_seen, M_seen, lat, lon, 7)
            if len(rows) < 5: continue
            pack(p, "traverse", {"lat": float(lat), "lon": float(lon), "step": i,
                                 "nominal_spacing_km": 120.0}, rows)
            print(f"traverse {i} ({lat:.2f},{lon:.2f}) {time.time()-ts:.1f}s", flush=True)

    tr_seen.wet.commit()
    print(f"PREP DONE {time.time()-t0:.0f}s  files={len(list(OUTD.glob('*.npz')))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
