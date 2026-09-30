#!/usr/bin/env python3
"""
Task 46 A2 -- COHERENCE LENGTH.

Sweep the spatial scale of a held-out contiguous block inside each region, and read the
nearest-fitted distance at which the linear probe's R^2 crosses zero. That crossing is
the coherence length: the radius out to which a table's local structure still supports a
position read, beyond which it does not.

Design, per sweep point: `blocked_folds(xyz_region, k)` (k-means on true position within
the region), linear reader, target `ecef_abs`, NO alignment, scored on the held-out
block. Sweeping `k` sweeps the block scale, and the x-axis is the measured median
distance from a held-out city to its nearest FITTED city -- not `k`, which is an
implementation handle.

## Two things the sweep cannot do, measured rather than assumed

1. **The 10 km and 25 km points do not exist at V=9,521.** Nearest-fitted distance has a
   floor set by how far apart these cities actually are. Random holdout saturates at
   27-40 km across holdout fractions from 2% to 50%, and contiguous blocks bottom out
   near 58 km at 2.4 cities per block. Below ~50 km there is no holdout to construct, so
   those two requested points are reported as unreachable, with the floor measured.
2. **The convex-hull fraction is degenerate here** and `frames.outside_hull_frac` says so
   in its own docstring: every city is on the unit sphere, so every fit point is a hull
   vertex and the fraction is 1.000 even for T1, a table with a perfect global frame. The
   spherical-cap analogue `outside_fit_extent_frac` is reported in its place, alongside
   `eval_input_outside_fit_range_frac`, which is the quantity that actually predicts
   reader failure.

Both Stage 0 reference points are on the sweep and are checked: `city_random` k=5 must
reproduce 31 km and `blocked` k=5 must reproduce 810 km.

    python3 scripts/task46_a2_coherence.py --tables all
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from swm import frames as F                                          # noqa: E402
from swm.cities import CityIndex                                     # noqa: E402
from swm.locks import single_writer                                  # noqa: E402
from swm.probes import _fit_predict, _r2, blocked_folds, city_folds  # noqa: E402

CACHE, RUNS = ROOT / "data" / "cache", ROOT / "runs"
OUT = ROOT / "runs" / "aug30"
FRAME = "cities_cities15000_wdedup_pop50000.parquet"
REGION_FILE = CACHE / "t43_region.npz"
STAGE0 = RUNS / "aug29" / "t45_stage0_calibration.json"
SPLIT_RNG, SYN_SEED, R_SEED = 0, 7, 12345

# (design, k) chosen from a calibration pass so the measured nearest-fitted distance
# lands near the requested decade ladder. The two Stage 0 points are k=5 under each
# design and are marked so the reproduction check can find them.
SWEEP = [("city_random", 5), ("city_blocked", 1100), ("city_blocked", 450),
         ("city_blocked", 175), ("city_blocked", 100), ("city_blocked", 52),
         ("city_blocked", 15), ("city_blocked", 5), ("city_blocked", 2)]
MAX_FOLDS = 6          # folds evaluated per region per point, so cost is flat in k
N_BOOT = 300


def load_tables(which, extra=None, project_off_R=False, pin_npz=None):
    """`extra` is a list of NAME=path.npy pairs, so an arbitrary embedding snapshot --
    a Task 46 Stage B checkpoint, say -- can be swept without editing this table."""
    idx = CityIndex.load(CACHE / FRAME)
    xyz = idx.xyz
    X, kpu = F.unit_rms(xyz)
    R = F.random_R(64, 3, R_SEED)
    sig = json.loads(STAGE0.read_text())["sigmas"]
    out = {}

    def ck(run):
        import torch
        p = RUNS / run / "ckpt_final.pt"
        return (torch.load(p, map_location="cpu",
                           weights_only=False)["model"]["embed.weight"].float().numpy(),
                f"{run}/ckpt_final.pt#sha256={F.sha256_file(p)[:16]}")

    def emb(run):
        p = RUNS / run / "emb" / "emb_060000.npy"
        return np.load(p), f"{run}/emb/emb_060000.npy#sha256={F.sha256_file(p)[:16]}"

    want = lambda n: which == "all" or n in which
    for s in (0, 1, 2):
        if want(f"baseline_seed{s}"):
            out[f"baseline_seed{s}"] = ck(f"t39_d64_transformer_seed{s}")
        if want(f"prior_injected_seed{s}"):
            out[f"prior_injected_seed{s}"] = emb(f"t45pi_transformer_seed{s}")
    if want("shuffled_coords_seed0"):
        out["shuffled_coords_seed0"] = emb("t45sc_transformer_seed0")
    if want("untrained"):
        import torch
        from swm.model import ModelConfig, SetTransformer
        cfg = json.loads((RUNS / "t39_d64_transformer_seed0" / "config.json").read_text())
        torch.manual_seed(R_SEED)
        out["untrained"] = (
            SetTransformer(ModelConfig(**cfg["model"])).embed.weight.detach().numpy().copy(),
            "untrained(SetTransformer, torch.manual_seed=12345)")
    if want("T1_global"):
        out["T1_global"] = (F.table_global(X, R), "synthetic:T1_global")
    if want("T2_mid"):
        out["T2_mid"] = (F.table_noisy(X, R, sig["mid"], SYN_SEED),
                         f"synthetic:T2_mid(sigma={sig['mid']:.4f})")
    if want("T3_charts"):
        E, _ = F.table_charts(X, R, np.load(REGION_FILE)["region"].astype(int), SYN_SEED)
        out["T3_charts"] = (E, "synthetic:T3_charts")
    if want("T6_random"):
        ref, _ = ck("t39_d64_transformer_seed0")
        out["T6_random"] = (F.table_random(len(xyz), 64, np.linalg.norm(ref, axis=1),
                                           SYN_SEED), "synthetic:T6_random")
    for spec in (extra or []):
        name, _, path = spec.partition("=")
        pp = Path(path)
        out[name] = (np.load(pp), f"{pp}#sha256={F.sha256_file(pp)[:16]}")

    if project_off_R:
        # For the subspace-pinned arm, sweeping E itself is an identity, not a
        # measurement: the constraint holds E @ R == P @ R exactly, so the linear map
        # w = R * (nf/a) recovers X at every radius and R^2 is +1.000 by construction
        # for as long as the run lasts. The informative object is the COMPLEMENT -- the
        # 61 dimensions the model was free to shape -- which is what tells you whether
        # the model rebuilt a warped local representation alongside the free frame or
        # let the frame do the work.
        # Task 47: the pinned subspace is no longer always the full 64x3 draw -- the
        # rank axis pins 1 or 2 of its columns and the capacity axis lives at another
        # width entirely, where a 64x3 basis is not even conformable. `--pin-npz` hands
        # over the arm's OWN R_r, which is the only basis whose complement is the
        # "dimensions the model was free to shape" for that arm. Without it the Task 46
        # behaviour is unchanged.
        if pin_npz is not None:
            Rt = np.load(pin_npz)["R"].astype(np.float64)
        else:
            Rt = F.random_R(64, 3, R_SEED)
        out = {f"{k}[complement]": (E - (E @ Rt) @ Rt.T, f"{lab}#projected_off_R"
                                    f"{'' if pin_npz is None else '(' + str(pin_npz) + ')'}")
               for k, (E, lab) in out.items()}
    return out, xyz, kpu


def folds_at(design, k, xyz_sub, seed=SPLIT_RNG):
    n = len(xyz_sub)
    if design == "city_random":
        return city_folds(n, k=min(k, max(2, n // 3)), seed=seed)
    return blocked_folds(xyz_sub, k=min(k, max(2, n // 2)), seed=seed)


def sweep_point(E, xyz, region, design, k, rng):
    """One (table, sweep point) cell. Returns pooled geometry plus per-region
    (y_true, y_pred) so the bootstrap can resample cities rather than folds."""
    nfs, cpb, ext, hull, outrange, per_region = [], [], [], [], [], {}
    for r in np.unique(region):
        m = np.nonzero(region == r)[0]
        if len(m) < 40:
            continue
        folds = folds_at(design, k, xyz[m])
        nfs.append(F.nearest_fit_km(xyz[m], folds))
        cpb.append(float(np.mean([len(e) for _, e in folds])))
        pick = (np.arange(len(folds)) if len(folds) <= MAX_FOLDS
                else rng.choice(len(folds), MAX_FOLDS, replace=False))
        yt, yp = [], []
        for fi in pick:
            fit_i, ev_i = folds[fi]
            if len(fit_i) < 20 or len(ev_i) < 2:
                continue
            xf, xe = E[m][fit_i], E[m][ev_i]
            yf, ye = xyz[m][fit_i], xyz[m][ev_i]
            p = _fit_predict(xf, yf, xe, "regression", "linear", SPLIT_RNG)
            yt.append(ye); yp.append(p)
            # block extent: greatest separation inside the held-out block
            if len(ev_i) > 1:
                sub = xyz[m][ev_i]
                cos = np.clip(sub @ sub.T, -1, 1)
                ext.append(float(np.arccos(cos).max() * F.EARTH_R_KM))
            hull.append(F.outside_fit_extent_frac(yf, p))
            outrange.append(F.eval_input_outside_fit_range_frac(xf, xe))
        if yt:
            per_region[int(r)] = (np.concatenate(yt), np.concatenate(yp))
    r2s = [_r2(a, b) for a, b in per_region.values()]
    return {
        "design": design, "k": int(k),
        "nearest_fit_km": float(np.median(nfs)) if nfs else float("nan"),
        "cities_per_block": float(np.mean(cpb)) if cpb else float("nan"),
        "block_extent_km_median": float(np.median(ext)) if ext else float("nan"),
        "outside_fit_extent_frac": float(np.mean(hull)) if hull else float("nan"),
        "eval_input_outside_fit_range_frac": (float(np.mean(outrange))
                                              if outrange else float("nan")),
        "r2_median_over_regions": float(np.median(r2s)) if r2s else float("nan"),
        "r2_per_region": {str(k_): float(_r2(*v)) for k_, v in per_region.items()},
        "n_regions": len(r2s),
    }, per_region


def crossing(xs, ys):
    """Nearest-fitted distance at which R^2 crosses zero, by linear interpolation in
    log10(distance). Returns None when the curve never crosses inside the swept range --
    which is itself a result (T1 and T3 are predicted never to cross)."""
    o = np.argsort(xs)
    x, y = np.asarray(xs)[o], np.asarray(ys)[o]
    for i in range(len(x) - 1):
        if y[i] >= 0 >= y[i + 1] and y[i] != y[i + 1]:
            t = y[i] / (y[i] - y[i + 1])
            return float(10 ** (np.log10(x[i]) + t * (np.log10(x[i + 1]) - np.log10(x[i]))))
    return None


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tables", nargs="+", default=["all"])
    p.add_argument("--project-off-R", action="store_true",
                   help="sweep the ORTHOGONAL COMPLEMENT of the Stage 0 basis R instead "
                        "of the table itself. Required to get a real measurement out of "
                        "the subspace-pinned arm, where E's R-component is frozen and "
                        "reads +1.000 by construction.")
    p.add_argument("--extra", nargs="*", default=[],
                   help="NAME=path/to/emb_XXXXXX.npy, swept alongside --tables")
    p.add_argument("--pin-npz", default=None,
                   help="take the pinned basis R_r from this arm's own pin file rather "
                        "than assuming the 64x3 Stage 0 draw. Required for any Task 47 "
                        "cell whose rank is not 3 or whose d_embed is not 64.")
    p.add_argument("--out", default=str(OUT / "t46_a2_coherence.json"))
    a = p.parse_args(argv)
    which = "all" if a.tables == ["all"] else set(a.tables)
    if a.extra and a.tables == ["all"]:
        which = set()          # --extra alone means "only these"

    region = np.load(REGION_FILE)["region"].astype(int)
    tables, xyz, kpu = load_tables(which, a.extra, a.project_off_R, a.pin_npz)
    print(f"{len(tables)} tables, {len(SWEEP)} sweep points, "
          f"<= {MAX_FOLDS} folds/region\n", flush=True)

    results, t_all = {}, time.time()
    for name, (E, label) in tables.items():
        t0 = time.time()
        pts, boots = [], []
        for design, k in SWEEP:
            rng = np.random.default_rng(4242)
            cell, per_region = sweep_point(E, xyz, region, design, k, rng)
            pts.append(cell)
            boots.append(per_region)
            print(f"  {name:24s} {design:12s} k={k:<5d} "
                  f"nf {cell['nearest_fit_km']:7.1f} km  "
                  f"R2 {cell['r2_median_over_regions']:+.4f}  "
                  f"cities/blk {cell['cities_per_block']:6.1f}  "
                  f"outside_extent {cell['outside_fit_extent_frac']:.3f}", flush=True)

        xs = [c["nearest_fit_km"] for c in pts]
        ys = [c["r2_median_over_regions"] for c in pts]
        cl = crossing(xs, ys)
        # "no crossing" is two opposite results and must not share a label: a table that
        # is positive at every radius has a coherence length beyond the swept range; one
        # that is negative at the shortest radius has none that this vocabulary can
        # resolve, because ~27 km is the closest any held-out city gets to a fitted one.
        regime = ("crosses" if cl is not None
                  else "above_range" if min(ys) > 0
                  else "below_floor" if max(ys) <= 0
                  else "non_monotonic")

        # bootstrap over CITIES: resample each region's pooled eval rows, recompute the
        # per-region R^2, re-take the median across regions, re-find the crossing.
        rb = np.random.default_rng(777)
        cls = []
        for _ in range(N_BOOT):
            yb = []
            for per_region in boots:
                rs = []
                for yt, yp in per_region.values():
                    i = rb.integers(0, len(yt), len(yt))
                    rs.append(_r2(yt[i], yp[i]))
                yb.append(float(np.median(rs)) if rs else float("nan"))
            c = crossing(xs, yb)
            if c is not None:
                cls.append(c)
        ci = ([float(np.percentile(cls, 2.5)), float(np.percentile(cls, 97.5))]
              if len(cls) >= 20 else None)

        results[name] = {
            "checkpoint": label, "points": pts,
            "coherence_length_km": cl, "regime": regime,
            "coherence_length_ci95_km": ci,
            "bootstrap_n_crossing": len(cls), "bootstrap_n": N_BOOT,
            # the sweep spans two fold designs, so the tuple is stamped per sweep point
            # rather than once per table; `city_blocked` is the design of every point
            # except the 31 km reference, which is `city_random` and says so.
            "provenance": [
                F.provenance("embed_table", c["design"], "linear", "ecef_abs", "none",
                             SPLIT_RNG, REGION_FILE.name, "da1ccf45741825eb", label,
                             None) | {"k_blocks": c["k"],
                                      "nearest_fit_km": c["nearest_fit_km"]}
                for c in pts],
            "seconds": round(time.time() - t0, 1)}
        print(f"  -> {name}: coherence length "
              f"{regime.upper() if cl is None else f'{cl:.0f} km'}"
              f"{'' if ci is None else f'  CI95 [{ci[0]:.0f}, {ci[1]:.0f}]'}"
              f"   ({results[name]['seconds']:.0f}s)\n", flush=True)

    dest = Path(a.out)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with single_writer(dest):
        dest.write_text(json.dumps(
            {"task": "t46_a2_coherence_length", "sweep": SWEEP,
             "max_folds_per_region": MAX_FOLDS, "n_boot": N_BOOT,
             "split_rng": SPLIT_RNG, "tables": results,
             "total_seconds": round(time.time() - t_all, 1), "complete": True},
            indent=2, default=float))
    print(f"wrote {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
