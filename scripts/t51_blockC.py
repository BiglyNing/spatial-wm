#!/usr/bin/env python3
"""
Task 51, Block C -- close (or open) the three live instrument objections.

  c1  MDS OUTPUT-DIMENSION SWEEP. Every MDS number in the project is at 3 output
      dimensions (§40c, §41f). If the model's structure occupies ~7 (PR 7.17, §45e),
      forcing it into 3 would inflate disparity as an artifact rather than a finding.
      Swept over {2,3,4,6,10,20} on the trained tables and on every ladder rung.

  c2  TWO NEW CALIBRATION TABLES, T7 (redundant) and T8 (nonlinear), built with Stage
      0's own R_SEED=12345 and X and scored through `t48_score.score_table_at` -- the
      same function that produced every registration, diagonal, Procrustes and PCA
      number in Tasks 45-50. No parallel scoring path.

  c3  THE GLOBAL FIT, REFRESHED. Fit the probe on all 9,521 cities and score on all
      9,521. Legitimate without a holdout because a linear probe has 64x3 = 192
      parameters against 9,521x3 = 28,563 coordinates -- ~150x too few to memorise. The
      MLP is not in that position, which is why the parameter-matched pair-MLP table is
      scored beside it: at V=2,092 the transformer's MLP probe read 0.381 against the
      pair MLP's 0.323 (§9), i.e. most of the nonlinear read was probe capacity.

## Disparity at output dimension k > 3

`scipy.spatial.procrustes` needs both configurations to have the same shape, so a k-dim
MDS output cannot be compared to 3-dim coordinates directly. Zero-padding the target to
k dims is the obvious move and answers the wrong question: any variance the MDS spends
on dimensions 4..k is then charged as residual, so disparity RISES with k for a table
that genuinely needs the room -- the opposite of the effect being tested.

What c1 asks is whether the 3-dim constraint was binding, so the transform has to be
allowed to pick the best 3-dim subspace of the k-dim configuration:

    disparity(k) = 1 - (sum of the top 3 singular values of Yhat^T Xhat)^2

with both configurations centred and scaled to unit Frobenius norm. At k = 3 this is
`scipy.spatial.procrustes`'s disparity exactly, and that identity is asserted in code so
the sweep's k=3 column is comparable to every 3-dim number already on file.

  python3 scripts/t51_blockC.py tables
  python3 scripts/t51_blockC.py score  --table T7_redundant
  python3 scripts/t51_blockC.py mds    --table T7_redundant
  python3 scripts/t51_blockC.py global --table T7_redundant
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from swm import frames as F                                            # noqa: E402
from swm.cities import CityIndex                                       # noqa: E402
from swm.locks import single_writer, write_json_guarded                # noqa: E402
from swm.probes import _fit_predict, _r2, km_error                     # noqa: E402
from t48_score import PRIMARY, score_table_at                          # noqa: E402
from task45_stage0 import (CACHE, FRAME, REGION_FILE, RUNS,            # noqa: E402
                           R_SEED, SPLIT_RNG, SYN_SEED)

OUT = ROOT / "runs" / "sep04"
TAB = OUT / "t51_tables"
MDS_DIMS = (2, 3, 4, 6, 10, 20)
MDS_N = 2500                    # §40c's subsample size, held so the k=3 column compares
D = 64


# --------------------------------------------------------------------------- world
def world():
    idx = CityIndex.load(CACHE / FRAME)
    region = np.load(REGION_FILE)["region"].astype(int)
    X, kpu = F.unit_rms(idx.xyz)
    return idx, region, idx.xyz, X, kpu


def ck_table(run: str, snap: str = "ckpt_final.pt"):
    import torch
    p = RUNS / run / snap
    sha = F.sha256_file(p)
    W = torch.load(p, map_location="cpu",
                   weights_only=False)["model"]["embed.weight"].float().numpy()
    return np.ascontiguousarray(W, dtype=float), f"{run}/{snap}#sha256={sha[:16]}", sha


def get_table(name: str):
    """(E, label, sha_or_None). Synthetic rungs are rebuilt; T7/T8 are read from the
    frozen .npy `tables` wrote, so every unit scores the same bytes."""
    idx, region, xyz, X, kpu = world()
    R = F.random_R(D, 3, R_SEED)
    if name == "T1_global":
        return F.table_global(X, R), "synthetic:T1_global", None
    if name == "T3_charts":
        E, _ = F.table_charts(X, R, region, SYN_SEED)
        return E, "synthetic:T3_charts", None
    if name == "T6_random":
        ref, lab, _ = ck_table("t39_d64_transformer_seed0")
        return (F.table_random(idx.n, D, np.linalg.norm(ref, axis=1), SYN_SEED),
                f"synthetic:T6_random(row norms matched to {lab})", None)
    if name == "ck_untrained":
        import torch
        from swm.model import ModelConfig, SetTransformer
        cfg = json.loads((RUNS / "t39_d64_transformer_seed0" / "config.json").read_text())
        torch.manual_seed(R_SEED)
        W = SetTransformer(ModelConfig(**cfg["model"])).embed.weight.detach().numpy()
        return (np.ascontiguousarray(W, dtype=float),
                f"untrained(SetTransformer, d_embed={D}, torch.manual_seed={R_SEED})", None)
    if name.startswith("T7") or name.startswith("T8"):
        p = TAB / f"{name}.npy"
        if not p.exists():
            raise SystemExit(f"{p} absent -- run `t51_blockC.py tables` first")
        return np.load(p), f"{p.name}#sha256={F.sha256_file(p)[:16]}", F.sha256_file(p)
    if name.endswith("[complement]"):
        # §42's object: the 61 dimensions the pinned arm was FREE to shape, with the
        # handed-over frame projected out. Sweeping the pinned table itself is an
        # identity, not a measurement -- the constraint holds E @ R == P @ R exactly --
        # so the complement is the only informative view of that arm.
        base = name[:-len("[complement]")]
        E, lab, sh = get_table(base)
        Rt = F.random_R(D, 3, R_SEED)
        return np.asarray(E, float) - (np.asarray(E, float) @ Rt) @ Rt.T, \
            f"{lab}#projected_off_R(random_R({D},3,{R_SEED}))", sh
    if name.startswith("ck_"):
        return ck_table(name[3:])
    raise SystemExit(f"unknown table {name}")


# --------------------------------------------------------------------------- c2 tables
def cmd_tables(a):
    idx, region, xyz, X, kpu = world()
    R = F.random_R(D, 3, R_SEED)
    R7 = F.random_R7(D, R_SEED)
    assert np.allclose(R7[:, :3], R), "R7 must extend T1's R, not re-draw it"
    TAB.mkdir(parents=True, exist_ok=True)
    built = {}
    specs = {
        "T7_redundant": lambda: F.table_redundant(X, R7, SYN_SEED, target_pr=7.17),
        "T8_nonlinear": lambda: F.table_nonlinear(X, R, SYN_SEED, n_blocks=3,
                                                  strength=0.6, freq=3.0),
        "T8_hi":        lambda: F.table_nonlinear(X, R, SYN_SEED, n_blocks=3,
                                                  strength=0.9, freq=3.0),
    }
    for name, fn in specs.items():
        out = fn()
        E, meta = (out if isinstance(out, tuple) else (out, {}))
        if isinstance(E, tuple):            # table_nonlinear returns (E, meta)
            E, meta = E
        p = TAB / f"{name}.npy"
        np.save(p, E)
        sp = F.pca_spectrum(E)
        # in-sample linear recoverability of position, the property that makes T7 and T8
        # "definitely recoverable" rather than merely different
        A = np.c_[E, np.ones(len(E))]
        c, *_ = np.linalg.lstsq(A, X, rcond=None)
        lin = 1.0 - ((A @ c - X) ** 2).sum() / ((X - X.mean(0)) ** 2).sum()
        built[name] = {"path": str(p), "sha256": F.sha256_file(p),
                       "construction": meta, "pca": sp,
                       "linear_R2_position_in_sample": float(lin),
                       "row_norm_mean": float(np.linalg.norm(E, axis=1).mean())}
        print(f"{name:14s} PR {sp['participation_ratio']:6.3f}  top3 "
              f"{sp['var_frac_top3']:.4f}  linR2 {lin:.5f}", flush=True)
    man = {"task": 51, "block": "C", "unit": "c2_tables", "schema": "t51.c.tables.v1",
           "R_SEED": R_SEED, "SYN_SEED": SYN_SEED, "d_embed": D,
           "frame": FRAME, "V": int(idx.n), "km_per_unit": kpu,
           "tables": built, "complete": True,
           "host": os.uname().nodename, "written": time.strftime("%F %T")}
    dest = OUT / "t51_c2_tables.json"
    with single_writer(dest):
        write_json_guarded(dest, man)
    print(f"wrote {dest}")
    return 0


# --------------------------------------------------------------------------- c2 score
def cmd_score(a):
    idx, region, xyz, X, kpu = world()
    E, label, sha = get_table(a.table)
    t0 = time.time()
    blk = score_table_at(np.asarray(E, dtype=float), xyz, region, D)
    ladder = _ladder()
    raw = blk["results"][PRIMARY]["summary"]["off_diagonal"]["median"]
    out = {"task": 51, "block": "C", "unit": "c2_score", "schema": "t51.c.score.v1",
           "table": a.table, "checkpoint": label, "sha256": sha, "d_embed": D,
           "primary_cell": PRIMARY, "raw": raw,
           "floor": ladder["floor"], "gap": raw - ladder["floor"], "ladder": ladder,
           "provenance": F.provenance("embed_table", "four_fit_one", "linear",
                                      "ecef_abs", "align_from_fit", SPLIT_RNG,
                                      REGION_FILE.name, F.sha256_file(REGION_FILE),
                                      label, None),
           "blocked_diagonal_linear_median": float(np.median(
               [v["linear"] for v in blk["diagonals"]["city_blocked"].values()])),
           "random_diagonal_linear_median": float(np.median(
               [v["linear"] for v in blk["diagonals"]["city_random"].values()])),
           "blocked_diagonal_mlp_median": float(np.median(
               [v["mlp"] for v in blk["diagonals"]["city_blocked"].values()])),
           "random_diagonal_mlp_median": float(np.median(
               [v["mlp"] for v in blk["diagonals"]["city_random"].values()])),
           "seconds": round(time.time() - t0, 1), "complete": True,
           "host": os.uname().nodename, "written": time.strftime("%F %T")}
    out.update(blk)
    dest = OUT / "t51_c2" / f"{a.table}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with single_writer(dest):
        write_json_guarded(dest, out)
    print(f"{a.table:14s} raw {raw:+8.4f}  GAP {raw-ladder['floor']:+7.3f}  "
          f"blocked_diag_lin {out['blocked_diagonal_linear_median']:+.4f}  "
          f"blocked_diag_mlp {out['blocked_diagonal_mlp_median']:+.4f}  "
          f"({out['seconds']/60:.1f} min)", flush=True)
    return 0


def _ladder():
    """d=64's ladder, read from Stage 0's own artifacts -- never retyped."""
    d = RUNS / "aug29" / "t45_s0"
    v = {}
    for t in ("T1_global", "T3_charts", "T6_random", "ck_untrained"):
        p = d / f"{t}.json"
        if p.exists():
            r = json.loads(p.read_text())
            if int(r["d"]) != D:
                raise SystemExit(f"{p} is d={r['d']}, expected {D}")
            v[t] = r["results"][PRIMARY]["summary"]["off_diagonal"]["median"]
    v["floor"] = max(v["T6_random"], v["ck_untrained"])
    v["floor_from"] = ("T6" if v["T6_random"] >= v["ck_untrained"] else "untrained")
    v["source"] = str(d)
    return v


# --------------------------------------------------------------------------- c1 mds
def subspace_disparity(Y: np.ndarray, target: np.ndarray) -> float:
    """Procrustes disparity allowing the best 3-dim subspace of a k-dim configuration.
    Identical to `scipy.spatial.procrustes` when Y is 3-dim (asserted in `cmd_mds`)."""
    a = Y - Y.mean(0)
    b = target - target.mean(0)
    a = a / max(1e-30, np.linalg.norm(a))
    b = b / max(1e-30, np.linalg.norm(b))
    s = np.linalg.svd(a.T @ b, compute_uv=False)
    return float(max(0.0, 1.0 - float(s[:3].sum()) ** 2))


def classical_mds(Dm: np.ndarray, k: int) -> np.ndarray:
    """Torgerson classical scaling: deterministic, and the dimension sweep is free."""
    n = len(Dm)
    J = np.eye(n) - 1.0 / n
    B = -0.5 * J @ (Dm ** 2) @ J
    w, V = np.linalg.eigh(B)
    o = np.argsort(w)[::-1][:k]
    return V[:, o] * np.sqrt(np.maximum(w[o], 0.0))


def cmd_mds(a):
    from scipy.spatial import procrustes
    from scipy.spatial.distance import squareform, pdist
    from sklearn.manifold import MDS, Isomap
    idx, region, xyz, X, kpu = world()
    E, label, sha = get_table(a.table)
    rng = np.random.default_rng(SPLIT_RNG)
    sub = np.sort(rng.choice(len(E), min(MDS_N, len(E)), replace=False))
    Es, Xs, Rs = np.asarray(E, float)[sub], xyz[sub], region[sub]
    Dm = squareform(pdist(Es))
    rows = []
    for k in MDS_DIMS:
        row = {"n_components": k}
        for meth in ("classical", "smacof", "isomap"):
            t0 = time.time()
            try:
                if meth == "classical":
                    Y = classical_mds(Dm, k)
                elif meth == "smacof":
                    Y = MDS(n_components=k, dissimilarity="euclidean",
                            normalized_stress="auto", random_state=SPLIT_RNG,
                            n_init=1, max_iter=200).fit_transform(Es)
                else:
                    Y = Isomap(n_components=k, n_neighbors=12).fit_transform(Es)
            except Exception as e:                                     # noqa: BLE001
                row[meth] = {"error": repr(e)}
                continue
            g = subspace_disparity(Y, Xs)
            if k == 3:
                ref = float(procrustes(Xs, Y)[2])
                assert abs(ref - g) < 1e-8, (meth, k, ref, g)
                row[f"{meth}_scipy_procrustes_k3"] = ref
            per = {}
            for r in np.unique(Rs):
                m = Rs == r
                if m.sum() >= 50:
                    per[str(int(r))] = subspace_disparity(Y[m], Xs[m])
            row[meth] = {"disparity_global": g, "disparity_per_region": per,
                         "disparity_per_region_median": float(np.median(list(per.values()))),
                         "seconds": round(time.time() - t0, 1)}
        rows.append(row)
        c = row["classical"]; s = row["smacof"]
        print(f"  {a.table:14s} k={k:2d}  classical {c.get('disparity_global', float('nan')):.4f}"
              f" / per-region {c.get('disparity_per_region_median', float('nan')):.4f}"
              f"   smacof {s.get('disparity_global', float('nan')):.4f}"
              f" / {s.get('disparity_per_region_median', float('nan')):.4f}", flush=True)
    out = {"task": 51, "block": "C", "unit": "c1_mds", "schema": "t51.c.mds.v1",
           "table": a.table, "checkpoint": label, "sha256": sha,
           "n_subsample": int(len(sub)), "subsample_seed": SPLIT_RNG,
           "dims": list(MDS_DIMS), "rows": rows,
           "note": "disparity uses the best 3-dim subspace of the k-dim configuration; "
                   "identical to scipy.spatial.procrustes at k=3 (asserted)",
           "complete": True, "host": os.uname().nodename,
           "written": time.strftime("%F %T")}
    dest = OUT / "t51_c1" / f"{a.table}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with single_writer(dest):
        write_json_guarded(dest, out)
    print(f"wrote {dest}")
    return 0


# --------------------------------------------------------------------------- c3 global
def cmd_global(a):
    idx, region, xyz, X, kpu = world()
    E, label, sha = get_table(a.table)
    E = np.asarray(E, dtype=float)
    n = len(E)
    res = {}
    for reader in ("linear", "mlp"):
        seeds = {}
        for sd in (0, 1, 2):
            t0 = time.time()
            p = _fit_predict(E, xyz, E, "regression", reader, sd)
            err = km_error(p, xyz)
            seeds[str(sd)] = {
                "r2_in_sample": _r2(xyz, p),
                "median_km": float(np.median(err)), "mean_km": float(err.mean()),
                "p90_km": float(np.percentile(err, 90)),
                "per_region_r2": {str(int(r)): _r2(xyz[region == r], p[region == r])
                                  for r in np.unique(region)},
                "per_region_median_km": {str(int(r)): float(np.median(err[region == r]))
                                         for r in np.unique(region)},
                "seconds": round(time.time() - t0, 1)}
            print(f"  {a.table:14s} {reader:6s} seed{sd}  R2 "
                  f"{seeds[str(sd)]['r2_in_sample']:+.4f}  median "
                  f"{seeds[str(sd)]['median_km']:7.0f} km", flush=True)
        v = [seeds[k]["r2_in_sample"] for k in seeds]
        res[reader] = {"per_seed": seeds, "mean": float(np.mean(v)),
                       "sd": float(np.std(v, ddof=1)) if len(v) > 1 else None,
                       "median_km_mean": float(np.mean(
                           [seeds[k]["median_km"] for k in seeds]))}
    out = {"task": 51, "block": "C", "unit": "c3_global", "schema": "t51.c.global.v1",
           "table": a.table, "checkpoint": label, "sha256": sha,
           "design": "fit on all 9,521 cities, score on all 9,521 (no holdout)",
           "capacity_argument": {
               "linear_probe_params": D * 3 + 3, "target_numbers": int(n) * 3,
               "ratio": round(int(n) * 3 / (D * 3 + 3), 1),
               "note": "the linear reader cannot memorise; the MLP can, which is why "
                       "the parameter-matched pair-MLP table is scored beside it"},
           "results": res, "V": int(n), "complete": True,
           "host": os.uname().nodename, "written": time.strftime("%F %T")}
    dest = OUT / "t51_c3" / f"{a.table}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with single_writer(dest):
        write_json_guarded(dest, out)
    print(f"wrote {dest}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("tables").set_defaults(fn=cmd_tables)
    for nm, fn in (("score", cmd_score), ("mds", cmd_mds), ("global", cmd_global)):
        p = sub.add_parser(nm); p.add_argument("--table", required=True)
        p.set_defaults(fn=fn)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
