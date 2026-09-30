#!/usr/bin/env python3
"""
Task 53, Block E -- BEHAVIOURAL MATRIX. Not mechanistic, but it settles whether there is
a coherent geometry to find at all, and it is nearly free alongside Blocks B and C.

  e1  the predicted distance matrix: every city in a window tagged as source in turn.
      Symmetrised, with the disagreement recorded (that is a1's number).
      WITHIN-WINDOW and CROSS-WINDOW pairs are reported SEPARATELY -- no window spans two
      continents, so a global matrix is stitched, and how you stitch is what you measured.
      SCHEME: the primary matrix is per-window and every pair in it is within-window. The
      stitched global matrix is built only over pairs that CO-OCCUR in some window; the
      rest are structurally absent, not missing at random, and are left undefined and
      reported as coverage rather than imputed.
  e2  INTRINSIC DIMENSION FIRST: MDS at {2,3,4,6,10,20} and the scree curve, before any
      comparison to Earth. Where it flattens is the dimension of the model's OWN space.
      §47 c1 showed this test has power. 3 is not assumed.
  e3  ONLY THEN Procrustes against MDS of the TRUE TRAVEL matrix -- not real coordinates,
      because detours warp travel distance even for a perfect model. True travel through
      the identical pipeline is the ceiling; untrained is the floor.
  e4  IF IT IS NOT EARTH'S GEOMETRY, WHAT IS IT? §47 Block A's regression, applied to the
      PREDICTED matrix: geographic distance, travel distance, on-path co-occurrence,
      window co-occurrence. Names the geometry without presupposing it.
  e5  PATH RECOVERY (§7.1, never run): v is on the s->t shortest path iff
      d(s,v) + d(v,t) = d(s,t). Sweep eps; benchmark the identical procedure on
      ground-truth distances, which will NOT reach 100% because near-ties do not uniquely
      determine a path.

  gpurun python scripts/t53_blockE.py --subject transformer_seed0 --unit all
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
import torch                                                            # noqa: E402
import t53_common as C                                                  # noqa: E402

OUTD = C.OUT / "t53_e"
WIN = C.OUT / "t53_windows"
DIMS = [2, 3, 4, 6, 10, 20]
EPS = [0.005, 0.01, 0.02, 0.04, 0.08, 0.16]


def load_windows(n=None):
    ws = sorted(WIN.glob("win_*.npz"))
    return [(int(p.stem.split("_")[1]), np.load(p)) for p in (ws[:n] if n else ws)]


@torch.no_grad()
def predicted_matrix(sub, ids, chunk: int = 64) -> np.ndarray:
    """[n, n] predicted travel km, row = source. n forward passes of the same set."""
    n = len(ids); dev = sub.device
    E1 = sub.tok(ids)
    out = np.empty((n, n))
    for s in range(0, n, chunk):
        B = min(chunk, n - s)
        E = E1.unsqueeze(0).repeat(B, 1, 1)
        src = torch.zeros((B, n), dtype=torch.bool, device=dev)
        src[torch.arange(B), torch.arange(s, s + B)] = True
        pad = torch.ones((B, n), dtype=torch.bool, device=dev)
        out[s:s + B] = sub.predict(E, src, pad).float().cpu().numpy() * C.Y_STD + C.Y_MEAN
    D = np.exp(out)
    np.fill_diagonal(D, np.nan)
    return D


def classical_mds(D: np.ndarray, k: int):
    """Torgerson. Deterministic, so the scree curve is a property of the matrix and not
    of an optimiser's restarts."""
    n = len(D)
    J = np.eye(n) - np.ones((n, n)) / n
    B = -0.5 * J @ (D ** 2) @ J
    w, V = np.linalg.eigh((B + B.T) / 2)
    o = np.argsort(-w)
    w, V = w[o][:k], V[:, o][:, :k]
    return V * np.sqrt(np.maximum(w, 0)), w


def full_spectrum(D: np.ndarray) -> np.ndarray:
    n = len(D)
    J = np.eye(n) - np.ones((n, n)) / n
    B = -0.5 * J @ (D ** 2) @ J
    w = np.linalg.eigvalsh((B + B.T) / 2)
    return w[np.argsort(-w)]


def stress(D: np.ndarray, Y: np.ndarray) -> float:
    """Kruskal-1 stress of the k-dim embedding against the dissimilarities."""
    from scipy.spatial.distance import pdist, squareform
    d = pdist(Y)
    t = squareform(D, checks=False)
    ok = np.isfinite(t) & np.isfinite(d)
    return float(np.sqrt(((d[ok] - t[ok]) ** 2).sum() / (t[ok] ** 2).sum()))


def procrustes_disp(A: np.ndarray, B: np.ndarray) -> float:
    from scipy.spatial import procrustes
    return float(procrustes(A, B)[2])


def keep_component(finite: np.ndarray) -> np.ndarray:
    from scipy.sparse.csgraph import connected_components
    from scipy.sparse import csr_matrix
    nc, lab = connected_components(csr_matrix(finite), directed=False)
    counts = np.bincount(lab)
    return np.nonzero(lab == counts.argmax())[0]


def symmetry_and_triangle(P: np.ndarray):
    """a1 + a2, computed on the matrix rather than sampled -- every ordered pair and
    every ordered triple in the window."""
    n = len(P)
    iu, ju = np.triu_indices(n, 1)
    a, b = P[iu, ju], P[ju, iu]
    ok = np.isfinite(a) & np.isfinite(b)
    rel = np.abs(a[ok] - b[ok]) / np.maximum(1e-9, 0.5 * (a[ok] + b[ok]))
    M = np.where(np.isfinite(P), P, np.nan)
    viol = tot = 0
    exc = []
    band_v = np.zeros(len(C.BANDS)); band_n = np.zeros(len(C.BANDS))
    for j in range(n):
        s = M[:, j][:, None] + M[j, :][None, :]
        good = np.isfinite(s) & np.isfinite(M)
        np.fill_diagonal(good, False); good[:, j] = False; good[j, :] = False
        v = good & (M > s * (1 + 1e-6))
        viol += int(v.sum()); tot += int(good.sum())
        if v.any():
            exc.append((M[v] - s[v]) / s[v])
        bb = C.band_of(np.where(good, M, np.nan))
        for k in range(len(C.BANDS)):
            m = good & (bb == k)
            band_n[k] += int(m.sum()); band_v[k] += int((m & v).sum())
    return {"sym_rel_median": float(np.median(rel)),
            "sym_rel_p90": float(np.percentile(rel, 90)),
            "sym_rel_mean": float(rel.mean()), "sym_n": int(ok.sum()),
            "tri_rate": viol / tot if tot else None, "tri_total": int(tot),
            "tri_excess_median": float(np.median(np.concatenate(exc))) if exc else 0.0,
            "tri_by_band": {C.BAND_NAMES[k]: {"n": int(band_n[k]),
                                              "rate": float(band_v[k] / band_n[k])
                                              if band_n[k] else None}
                            for k in range(len(C.BANDS))}}


def sym_by_separation(P, T):
    """a1's stratification: does the two-pass disagreement grow with separation?"""
    n = len(P)
    iu, ju = np.triu_indices(n, 1)
    a, b, t = P[iu, ju], P[ju, iu], T[iu, ju]
    ok = np.isfinite(a) & np.isfinite(b) & np.isfinite(t)
    rel = np.abs(a - b) / np.maximum(1e-9, 0.5 * (a + b))
    bd = C.band_of(t)
    return {C.BAND_NAMES[k]: {"n": int((ok & (bd == k)).sum()),
                              "median": (float(np.median(rel[ok & (bd == k)]))
                                         if (ok & (bd == k)).any() else None)}
            for k in range(len(C.BANDS))}


def e4_regression(P, T, gc, onpath, mask):
    """§47 Block A's instrument, applied to BEHAVIOUR. Standardised log predictors, so
    coefficients are comparable; each predictor also reported alone."""
    y = np.log(P[mask])
    X = {"log_travel": np.log(np.maximum(T[mask], 1.0)),
         "log_gc": np.log(np.maximum(gc[mask], 1.0)),
         "onpath": np.log1p(onpath[mask].astype(float))}
    out = {"n": int(mask.sum())}
    for k, v in X.items():
        ok = np.isfinite(y) & np.isfinite(v)
        out[f"solo_r_{k}"] = float(np.corrcoef(y[ok], v[ok])[0, 1]) if ok.sum() > 10 else None
        out[f"solo_rho_{k}"] = float(spearmanr(y[ok], v[ok]).statistic) if ok.sum() > 10 else None
    keys = list(X)
    A = np.stack([X[k] for k in keys], 1)
    ok = np.isfinite(y) & np.isfinite(A).all(1)
    A, yy = A[ok], y[ok]
    A = (A - A.mean(0)) / np.maximum(A.std(0), 1e-12)
    A = np.concatenate([np.ones((len(A), 1)), A], 1)
    beta, *_ = np.linalg.lstsq(A, yy, rcond=None)
    r2 = 1 - ((yy - A @ beta) ** 2).sum() / max(1e-30, ((yy - yy.mean()) ** 2).sum())
    out.update({"joint_r2": float(r2), "joint_n": int(ok.sum()),
                **{f"beta_{k}": float(b) for k, b in zip(["const"] + keys, beta)}})
    return out


def e5_path_recovery(P, T, pred_true, n_pairs: int, rng):
    """v is on the s->t shortest path iff d(s,v) + d(v,t) = d(s,t). Survivors within eps
    are ordered by d(s,v). Benchmarked against the IDENTICAL procedure on ground truth,
    which does not reach 100% because near-ties do not determine a path uniquely."""
    n = len(P)
    Ps = 0.5 * (P + P.T)
    rows = []
    fin = np.isfinite(T)
    cand_pairs = np.array(np.nonzero(np.triu(fin, 1))).T
    if len(cand_pairs) == 0:
        return rows
    sel = cand_pairs[rng.choice(len(cand_pairs), min(n_pairs, len(cand_pairs)),
                                replace=False)]
    for s, t in sel:
        truth = set()
        v = pred_true[s, t]
        while v >= 0 and v != s:
            truth.add(int(v)); v = pred_true[s, v]
        truth.discard(int(t))
        if not truth:
            continue
        for D, tag in ((Ps, "pred"), (T, "true")):
            base = D[s, t]
            if not np.isfinite(base) or base <= 0:
                continue
            det = (D[s] + D[:, t] - base) / base
            for e in EPS:
                surv = set(np.nonzero(np.isfinite(det) & (det <= e))[0].tolist())
                surv.discard(int(s)); surv.discard(int(t))
                tp = len(surv & truth)
                rows.append({"s": int(s), "t": int(t), "src": tag, "eps": e,
                             "n_true": len(truth), "n_surv": len(surv), "tp": tp,
                             "prec": tp / max(1, len(surv)),
                             "rec": tp / max(1, len(truth))})
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", default="transformer_seed0")
    ap.add_argument("--n-windows", type=int, default=None)
    ap.add_argument("--path-pairs", type=int, default=60)
    ap.add_argument("--unit", default="all")
    a = ap.parse_args(argv)
    world = C.world()
    sub = C.Subject(a.subject)
    wins = load_windows(a.n_windows)
    od = OUTD / sub.name
    od.mkdir(parents=True, exist_ok=True)
    C.atomic_json(od / "_meta.json",
                  {"schema": "t53.e.v1", "prov": sub.prov, "dims": DIMS, "eps": EPS,
                   "windows": [int(e) for e, _ in wins], "n_windows": len(wins),
                   "host": C.host_stall(),
                   "stitch_scheme": "per-window matrices; every reported pair is "
                                    "within-window. Cross-window pairs are structurally "
                                    "absent (no window spans two continents) and are "
                                    "left undefined, never imputed."})
    rng = np.random.default_rng(53)
    t0 = time.time()
    for e, d in wins:
        f = od / f"win{int(e):05d}.npz"
        if f.exists():
            continue
        ids = d["ids"]; T = d["T"].astype(float); gc = d["gc"].astype(float)
        onpath = d["onpath"]
        P = predicted_matrix(sub, ids)
        finite = np.isfinite(T) & (T > 0)
        np.fill_diagonal(finite, False)
        comp = keep_component(finite)
        rec = {"window": int(e), "n": int(len(ids)), "n_comp": int(len(comp))}
        rec["selfconsistency"] = symmetry_and_triangle(P)
        rec["sym_by_band"] = sym_by_separation(P, T)
        Tt = T.copy(); np.fill_diagonal(Tt, np.nan)
        rec["selfconsistency_true"] = symmetry_and_triangle(Tt)
        m = finite.copy()
        rec["e4"] = e4_regression(P, T, gc, onpath, m)
        rec["e4_true_ceiling"] = e4_regression(np.where(finite, T, np.nan), T, gc,
                                               onpath, m)
        if len(comp) >= 20:
            Pk = 0.5 * (P + P.T)[np.ix_(comp, comp)]
            Tk = T[np.ix_(comp, comp)]
            np.fill_diagonal(Pk, 0.0); np.fill_diagonal(Tk, 0.0)
            gk = gc[np.ix_(comp, comp)]
            scree = {}
            for k in DIMS:
                Yp, wp = classical_mds(Pk, k)
                Yt, wt = classical_mds(Tk, k)
                scree[str(k)] = {"stress_pred": stress(Pk, Yp),
                                 "stress_true": stress(Tk, Yt)}
            # The full double-centred spectrum, stored once. Kruskal stress on a
            # Torgerson embedding is not monotone in k, so the eigenvalue scree -- the
            # standard classical-MDS read -- is what the intrinsic-dimension claim rests
            # on, and it needs the WHOLE spectrum, not the top k.
            ep, et = full_spectrum(Pk), full_spectrum(Tk)
            for tag, ww in (("pred", ep), ("true", et)):
                pos = ww[ww > 0]
                scree[f"eig_{tag}_top30"] = ww[:30].tolist()
                scree[f"resid_var_{tag}"] = {
                    str(k): float(1.0 - pos[:k].sum() / pos.sum()) for k in DIMS}
                scree[f"neg_eig_frac_{tag}"] = float(
                    np.abs(ww[ww < 0]).sum() / np.abs(ww).sum())
            rec["e2_scree"] = scree
            Yp3, _ = classical_mds(Pk, 3); Yt3, _ = classical_mds(Tk, 3)
            Yg3, _ = classical_mds(gk, 3)
            rec["e3"] = {"disp_pred_vs_truetravel": procrustes_disp(Yt3, Yp3),
                         "disp_pred_vs_globe": procrustes_disp(
                             world["xyz"][ids[comp]], Yp3),
                         "disp_truetravel_vs_globe": procrustes_disp(
                             world["xyz"][ids[comp]], Yt3),
                         "disp_gc_vs_globe_ceiling": procrustes_disp(
                             world["xyz"][ids[comp]], Yg3),
                         "n": int(len(comp))}
        rec["e5"] = e5_path_recovery(P, T, np.load(
            WIN / f"pred_{int(e):05d}.npz")["predm"], a.path_pairs, rng)
        C.atomic_npz(f, P=P.astype(np.float32), ids=ids)
        C.jsonl(od / "_rows.jsonl", rec)
        print(f"  e win {e}: sym {rec['selfconsistency']['sym_rel_median']:.4f} "
              f"tri {rec['selfconsistency']['tri_rate']:.4f} "
              f"({time.time()-t0:.0f}s)", flush=True)
    print(f"E done {sub.name} in {time.time()-t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
