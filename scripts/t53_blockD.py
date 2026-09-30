#!/usr/bin/env python3
"""
Task 53, Block D -- METHOD VALIDATION ON THE PINNED MODEL. NOT THE SUBJECT.

This exists for one reason: to prove the Block B/C instrument detects a spatial direction
when one provably exists. It is the role T1 plays for the probes. §42 froze 3 of 64
embedding dimensions to a known coordinate frame (frame-intact residual 2.1e-07 over 60
assertions; 42.1% of first-layer input weight mass on those 3 dims against a 4.69% null;
ablation 25.7x the control). Reproduced here at load: E R = P R to 1.3e-07, and
P = sqrt(0.9) * 0.15986 * (X R^T) to 1.8e-06, so an invented city's frame component is
constructed exactly rather than fitted.

  d1  is b1's sensitivity ranking topped by the 3 known directions? If not, THE METHOD IS
      BROKEN and every negative in Blocks B-C is uninterpretable. (Read from Block B's
      pinned run by the report; nothing to run here.)
  d2  INVENT A CITY: build v from the pinned frame at a lat/lon NOT in the vocabulary,
      append it to a real window as a 251st token, and ask real sources for its distance.
      Then the sharp version -- put it across water, where straight-line and travel
      disagree, and see whether the prediction routes around.
      Control: sweep the 61 COMPLEMENT directions and confirm predictions barely move.
  d3  d1 and d2 are method validation and carry NO claim about the trained model.

The trained t39_d64 model is run through the identical construction as an explicitly
labelled negative control: it never saw this frame, so the construction has no meaning
there and the contrast is what shows the instrument is reading the frame and not the
arithmetic.

  gpurun python scripts/t53_blockD.py
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
import torch                                                            # noqa: E402
import t53_common as C                                                  # noqa: E402
from swm import frames as F                                             # noqa: E402
from swm.cities import EARTH_R_KM, lonlat_to_xyz                        # noqa: E402
from swm.geo import WaterMask, haversine_km                             # noqa: E402
from swm.graph import (EdgeRules, build_subset_graph, shortest_paths,   # noqa: E402
                       window_scale)

OUTD = C.OUT / "t53_d"
WIN = C.OUT / "t53_windows"
PIN = C.RUNS / "aug30" / "t46_pin" / "pin_f0.90_seed0.npz"
A_COEF, F_FRAC = 0.15986, 0.9        # §42's initialiser constants


def frame():
    d = np.load(PIN)
    return np.asarray(d["R"], float), np.asarray(d["P"], float)


def invent_vec(R, latlon_new, X_mean, X_scale, donor_complement):
    """The pinned-frame row for a location that is not in the vocabulary.

    span(R) part is exact: R has orthonormal columns, and P = sqrt(f)*a*(X R^T) holds to
    1.8e-06 over all 9,521 real rows, so the same map applied to a new X is the same
    construction, not an extrapolation of a fit."""
    xyz = lonlat_to_xyz(latlon_new[:, 1], latlon_new[:, 0])
    Xn = (xyz - X_mean) / X_scale
    span = np.sqrt(F_FRAC) * A_COEF * (Xn @ R.T)                # [m, 64]
    return span + donor_complement, Xn


@torch.no_grad()
def predict_with_extra(sub, ids, sp, V_extra, chunk: int = 64):
    """Append ONE constructed token to a real window and read its prediction. Appending
    rather than substituting means no real city is removed, so the window the model sees
    is the real one plus a stranger. The model has no positional encoding and a pad mask,
    so N+1 is a legal input by construction (`tests/test_model.py` asserts permutation
    invariance)."""
    n = len(ids); dev = sub.device
    E1 = sub.tok(ids)
    out = np.empty((len(V_extra), n + 1))
    Vt = torch.from_numpy(np.asarray(V_extra, np.float32)).to(dev)
    for s in range(0, len(V_extra), chunk):
        b = Vt[s:s + chunk]; B = b.shape[0]
        E = torch.cat([E1.unsqueeze(0).repeat(B, 1, 1), b.unsqueeze(1)], dim=1)
        src = torch.zeros((B, n + 1), dtype=torch.bool, device=dev); src[:, sp] = True
        pad = torch.ones((B, n + 1), dtype=torch.bool, device=dev)
        out[s:s + B] = (sub.predict(E, src, pad).float().cpu().numpy()
                        * C.Y_STD + C.Y_MEAN)
    return out


def true_dist_to_invented(world, water, rules, ids, latlon_new, cid):
    """True travel distance from every window city to the invented point, in the graph
    over window + invented point. The invented point has no wet-cache key, so its water
    is computed directly from the same WaterMask the corpus was generated under."""
    ll = np.concatenate([world["latlon"][ids], latlon_new[None, :]], 0)
    n = len(ll)
    memo = {}

    def wl(i, j):
        # `build_subset_graph` hands back the GLOBAL ids it was given; the invented point
        # is given id -1 and is the only one without a cache key.
        key = (i, j) if i <= j else (j, i)
        if key in memo:
            return memo[key]
        a = n - 1 if i == -1 else int(np.nonzero(ids == i)[0][0])
        b = n - 1 if j == -1 else int(np.nonzero(ids == j)[0][0])
        pieces = water.wet_pieces_km(ll[a, 0], ll[a, 1], ll[b, 0], ll[b, 1])
        v = (float(sum(pieces)), float(max(pieces)) if pieces else 0.0)
        memo[key] = v
        return v

    gids = np.concatenate([ids, [-1]])
    llr = np.radians(ll)
    sw = window_scale(llr, llr, rules.cap_c)
    g = build_subset_graph(gids, ll, wl, rules, s_win=sw)
    # Only two rows are ever read -- the invented node's, and (by symmetry) the source's
    # -- and the graph is undirected, so ONE Dijkstra replaces 251. The location search
    # rebuilds this graph for every candidate, and at 251 rows it never finished.
    D = np.full((2, n), np.inf)
    D[1] = shortest_paths(g, n - 1)[0]
    return D, ll


def pick_invented(world, water, rules, ids, sp, rng, kind: str, tries: int = 25):
    """A location NOT in the vocabulary, accepted on the GRAPH rather than on geometry.

    `land`: reachable and nearly straight from the source (detour < 1.15).
    `water_crossed`: reachable, the straight line from the source crosses >= 20 km of sea,
    and the route detours by >= 1.25. That is the sharp case -- straight-line and travel
    necessarily disagree -- so a correct prediction means the model applied its own
    barrier structure to a point it had never seen.

    Candidates for `water_crossed` are drawn by OFFSETTING a real city on a different
    landmass by 30-70 km, rather than by sampling the map. A uniformly sampled point
    across water is almost always unreachable, and a first draft that sampled that way
    spent minutes per window rejecting infinities; a point near a real city is reachable
    for the same reason that city is."""
    ll = world["latlon"][ids]
    c = ll.mean(0)
    gid = world["idx"].df["global_id"].to_numpy(np.int64)
    land = np.asarray(np.load(C.CACHE / "city_landmass_full_wd.npz")["landmass"])[gid]
    src_city = int(ids[sp])
    d_src = haversine_km(ll[sp, 0], ll[sp, 1], world["latlon"][:, 0],
                         world["latlon"][:, 1])
    pool = np.nonzero((land != land[src_city]) & (d_src > 400) & (d_src < 3500))[0] \
        if kind == "water_crossed" else None
    n_built = 0
    for _ in range(6000):
        if n_built >= tries:
            break
        if kind == "water_crossed":
            if len(pool) == 0:
                return None, None, None, None
            j = int(rng.choice(pool))
            br = rng.uniform(0, 2 * np.pi); off = rng.uniform(30, 70) / EARTH_R_KM
            lat = world["latlon"][j, 0] + np.degrees(off * np.cos(br))
            lon = world["latlon"][j, 1] + np.degrees(off * np.sin(br) /
                                                     max(0.1, np.cos(np.radians(lat))))
        else:
            lat = c[0] + rng.normal(0, 6.0); lon = c[1] + rng.normal(0, 8.0)
        if not (-89 < lat < 89):
            continue
        if haversine_km(lat, lon, world["latlon"][:, 0],
                        world["latlon"][:, 1]).min() < 25.0:
            continue
        gcw = haversine_km(lat, lon, ll[:, 0], ll[:, 1])
        if gcw.min() > 900:
            continue
        ws = water.wet_pieces_km(lat, lon, ll[sp, 0], ll[sp, 1])
        ws = max(ws) if ws else 0.0
        if kind == "water_crossed" and ws < 20.0:
            continue
        if kind == "land" and ws > 5.0:
            continue
        loc = np.array([lat, lon])
        D, _ = true_dist_to_invented(world, water, rules, ids, loc, None)
        n_built += 1
        t = float(D[1, sp]); g = float(gcw[sp])
        if not np.isfinite(t):
            continue
        det = t / max(g, 1.0)
        if kind == "land" and det < 1.15:
            return loc, ws, D, det
        if kind == "water_crossed" and det >= 1.25:
            return loc, ws, D, det
    return None, None, None, None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-windows", type=int, default=10)
    ap.add_argument("--subjects", default="pinned_seed0,transformer_seed0")
    a = ap.parse_args(argv)
    world = C.world()
    R, P = frame()
    X, kpu = F.unit_rms(world["xyz"])
    Xmean = world["xyz"].mean(0); Xscale = kpu / EARTH_R_KM
    # assertions §42 makes, reproduced at load rather than trusted
    asserts = {"P_vs_construction_max": float(np.abs(
        P - np.sqrt(F_FRAC) * A_COEF * (X @ R.T)).max()),
        "R_orthonormal_max_dev": float(np.abs(R.T @ R - np.eye(3)).max()),
        "km_per_unit": kpu}
    rules = EdgeRules.from_meta(json.loads(
        (C.SHARED / "eval_seenwin.meta.json").read_text())["edge_rules"])
    water = WaterMask.load_or_build(ROOT / "data" / "raw", C.CACHE, "50m")
    Q, _ = np.linalg.qr(R)
    comp_basis = np.linalg.svd(np.eye(64) - Q @ Q.T)[0][:, :61]        # the 61 free dims
    wins = [(int(p.stem.split("_")[1]), np.load(p))
            for p in sorted(WIN.glob("win_*.npz"))][:a.n_windows]
    OUTD.mkdir(parents=True, exist_ok=True)
    subs = {n: C.Subject(n) for n in a.subjects.split(",")}
    sub_asserts = {}
    for n, s in subs.items():
        sub_asserts[n] = {"E_R_minus_P_R_max": float(np.abs(s.table @ R - P @ R).max()),
                          "checkpoint": s.prov["checkpoint"]}
    C.atomic_json(OUTD / "_meta.json",
                  {"schema": "t53.d.v1", "frame": asserts, "subjects": sub_asserts,
                   "pin_file": str(PIN.relative_to(ROOT)),
                   "pin_sha16": C.sha16(PIN), "host": C.host_stall(),
                   "n_windows": len(wins),
                   "role": "METHOD VALIDATION ONLY -- carries no claim about the "
                           "trained model. The transformer row is a negative control: "
                           "it never saw this frame."})
    rng = np.random.default_rng(53)
    t0 = time.time()
    for e, d in wins:
        ids = d["ids"].astype(np.int64); sp = int(d["source_pos"][0])
        for kind in ("land", "water_crossed"):
            f = OUTD / f"win{int(e):05d}_{kind}.npz"
            if f.exists():
                continue
            loc, wetkm, Dtrue, det0 = pick_invented(world, water, rules, ids, sp, rng,
                                                    kind)
            if loc is None:
                C.jsonl(OUTD / "_skipped.jsonl", {"window": int(e), "kind": kind,
                                                  "reason": "no admissible location"})
                print(f"  d2 win {e} {kind}: SKIPPED", flush=True); continue
            true_to_new = Dtrue[1][:len(ids)]
            gc_to_new = haversine_km(loc[0], loc[1], world["latlon"][ids, 0],
                                     world["latlon"][ids, 1])
            # three complement choices: the geographically nearest real city's, a random
            # real city's, and none. If the answer depends on which, it is the complement
            # talking, not the frame.
            near_i = int(ids[np.argmin(gc_to_new)])
            rand_i = int(rng.integers(0, world["idx"].n))
            rows = {}
            for name, sub in subs.items():
                Ecomp = sub.table - (sub.table @ Q) @ Q.T
                donors = {"nearest": Ecomp[near_i], "random": Ecomp[rand_i],
                          "zero": np.zeros(64)}
                V, Xn = invent_vec(R, loc[None, :], Xmean, Xscale,
                                   np.stack(list(donors.values())))
                out = predict_with_extra(sub, ids, sp, V)
                pred_new = np.exp(out[:, -1])
                # the 61-direction complement control, on the nearest-donor vector
                ts = np.array([-3.0, -1.0, -0.5, 0.5, 1.0, 3.0]) * sub.rownorm_rms
                base = V[0]
                sweep_c = np.concatenate([base[None] + t * comp_basis.T
                                          for t in ts], 0)
                sweep_f = np.concatenate([base[None] + t * Q.T for t in ts], 0)
                oc = np.exp(predict_with_extra(sub, ids, sp, sweep_c)[:, -1])
                of = np.exp(predict_with_extra(sub, ids, sp, sweep_f)[:, -1])
                rows[name] = {
                    "pred_km_by_donor": {k: float(v) for k, v in
                                         zip(donors, pred_new)},
                    "true_travel_km": float(true_to_new[sp]),
                    "gc_km": float(gc_to_new[sp]),
                    "detour_ratio": float(true_to_new[sp] / max(gc_to_new[sp], 1.0)),
                    "complement_sweep_log_sd": float(np.std(np.log(oc))),
                    "frame_sweep_log_sd": float(np.std(np.log(of))),
                    "complement_sweep_range_log": float(
                        np.log(oc.max()) - np.log(oc.min())),
                    "frame_sweep_range_log": float(
                        np.log(of.max()) - np.log(of.min())),
                }
                np.savez_compressed(
                    OUTD / f"_tmp_{name}.npz", pred_all=out, sweep_c=oc, sweep_f=of)
            C.atomic_npz(f, ids=ids, source_pos=np.array([sp]), loc=loc,
                         true_to_new=true_to_new, gc_to_new=gc_to_new,
                         wet_km=np.array([wetkm]),
                         **{f"pred_{k}": np.array(
                             list(v["pred_km_by_donor"].values())) for k, v in rows.items()})
            C.jsonl(OUTD / "_rows.jsonl",
                    {"window": int(e), "kind": kind, "loc": loc.tolist(),
                     "wet_km": wetkm, "nearest_real_km": float(gc_to_new.min()),
                     "subjects": rows, "t": time.time() - t0})
            pr = rows[list(subs)[0]]
            print(f"  d2 win {e} {kind}: true {pr['true_travel_km']:.0f} km  gc "
                  f"{pr['gc_km']:.0f}  detour {pr['detour_ratio']:.2f}  pred "
                  f"{pr['pred_km_by_donor']['nearest']:.0f} ({time.time()-t0:.0f}s)",
                  flush=True)
    print(f"D done in {time.time()-t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
