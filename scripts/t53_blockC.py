#!/usr/bin/env python3
"""
Task 53, Block C -- EMBEDDING SUBSTITUTION (§8A). The unconditional form: it assumes no
directions at all, so it is the floor this task must clear whatever Block B finds.

  c1  replace city i's row with city j's, wholesale, and ask whether the predictions
      follow j's geography or stay with i's
  c2  the (i, j) sweep: same region near / same region far / cross region / across a
      water barrier / dense->sparse / sparse->dense
  c3  interpolation, alpha in {0, .25, .5, .75, 1}: smooth traverse (the function is
      continuous over the space between real rows) or a jump (a lookup with nothing in
      between)
  c4  all four subjects

The substitution is done at the SOURCE position. That is the choice that makes the test
informative: one forward pass then yields 249 predictions of the substituted object at
once, so "do the predictions follow j" is answered by a profile, not by one number.
A destination-position substitution is run alongside as a control on that choice.

  gpurun python scripts/t53_blockC.py --subject transformer_seed0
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
from swm.geo import haversine_km                                        # noqa: E402

OUTD = C.OUT / "t53_c"
WIN = C.OUT / "t53_windows"
ALPHAS = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
GLOBAL_D = C.CACHE / "t43_globalD.npy"     # §30a global travel proxy, for j's own profile


def load_windows(n=None):
    ws = sorted(WIN.glob("win_*.npz"))
    return [(int(p.stem.split("_")[1]), np.load(p)) for p in (ws[:n] if n else ws)]


def pair_categories(world, wins, n_per: int, seed: int = 53):
    """(i, j) pairs by category. i is always a window SOURCE, so the substitution has a
    real 249-city window to be read in; j is drawn to satisfy the category."""
    rng = np.random.default_rng(seed)
    reg, ll, xyz = world["region"], world["latlon"], world["xyz"]
    # §19 again: both caches are indexed on the FULL 23,224-row frame, so they are read
    # through `global_id`, not through the vocabulary's own row index.
    gid = world["idx"].df["global_id"].to_numpy(np.int64)
    cdist = np.asarray(np.load(C.CACHE / "city_coast_dist_wd.npz")["d_coast_km"],
                       dtype=float)[gid]
    land = np.asarray(np.load(C.CACHE / "city_landmass_full_wd.npz")["landmass"])[gid]
    dens = np.asarray(world["idx"].df["density_stratum"])
    out = []
    srcs = [(e, int(d["source_pos"][0]), int(d["ids"][int(d["source_pos"][0])]))
            for e, d in wins]
    for cat in ("same_region_near", "same_region_far", "cross_region",
                "across_water", "dense_to_sparse", "sparse_to_dense"):
        got = 0
        for e, sp, i in [srcs[k] for k in rng.permutation(len(srcs))]:
            if got >= n_per:
                break
            sep = haversine_km(ll[i, 0], ll[i, 1], ll[:, 0], ll[:, 1])
            m = np.ones(len(ll), bool); m[i] = False
            if cat == "same_region_near":
                m &= (reg == reg[i]) & (sep > 200) & (sep < 800)
            elif cat == "same_region_far":
                m &= (reg == reg[i]) & (sep > 2000)
            elif cat == "cross_region":
                m &= (reg != reg[i]) & (sep > 3000)
            elif cat == "across_water":
                m &= (land != land[i]) & (sep > 500) & (sep < 4000)
            elif cat == "dense_to_sparse":
                m &= (dens >= np.percentile(dens, 75)) if dens[i] <= np.percentile(dens, 25) else np.zeros(len(ll), bool)
                m &= (sep > 500)
            elif cat == "sparse_to_dense":
                m &= (dens <= np.percentile(dens, 25)) if dens[i] >= np.percentile(dens, 75) else np.zeros(len(ll), bool)
                m &= (sep > 500)
            cand = np.nonzero(m)[0]
            if len(cand) == 0:
                continue
            j = int(rng.choice(cand))
            out.append({"category": cat, "window": int(e), "source_pos": sp,
                        "i": int(i), "j": j, "sep_km": float(sep[j]),
                        "same_region": bool(reg[i] == reg[j]),
                        "same_landmass": bool(land[i] == land[j]),
                        "coast_i": float(cdist[i]), "coast_j": float(cdist[j])})
            got += 1
    return out


@torch.no_grad()
def profile_for(sub, ids, sp, vecs, pos):
    """vecs [B, d] substituted at token `pos`; returns [B, N] predicted log km."""
    N = len(ids); dev = sub.device
    E1 = sub.tok(ids)
    V = torch.from_numpy(np.asarray(vecs, np.float32)).to(dev)
    out = np.empty((len(vecs), N))
    for s in range(0, len(vecs), 64):
        b = V[s:s + 64]; B = b.shape[0]
        E = E1.unsqueeze(0).repeat(B, 1, 1); E[:, pos, :] = b
        src = torch.zeros((B, N), dtype=torch.bool, device=dev); src[:, sp] = True
        pad = torch.ones((B, N), dtype=torch.bool, device=dev)
        out[s:s + B] = (sub.predict(E, src, pad).float().cpu().numpy()
                        * C.Y_STD + C.Y_MEAN)
    return out


def agreement(pred_log, true_i, true_j, mask):
    """How well the post-substitution profile tracks i's geography vs j's."""
    r = {}
    p = pred_log[mask]
    for nm, t in (("i", true_i), ("j", true_j)):
        tt = t[mask]
        ok = np.isfinite(tt) & (tt > 0) & np.isfinite(p)
        if ok.sum() < 10:
            r[f"spearman_{nm}"] = None; r[f"pearson_log_{nm}"] = None
            r[f"n_{nm}"] = int(ok.sum()); continue
        lt = np.log(tt[ok])
        r[f"spearman_{nm}"] = float(spearmanr(p[ok], lt).statistic)
        r[f"pearson_log_{nm}"] = float(np.corrcoef(p[ok], lt)[0, 1])
        r[f"median_abs_log_err_{nm}"] = float(np.median(np.abs(p[ok] - lt)))
        r[f"n_{nm}"] = int(ok.sum())
    return r


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", default="transformer_seed0")
    ap.add_argument("--n-per-cat", type=int, default=12)
    ap.add_argument("--n-windows", type=int, default=None)
    a = ap.parse_args(argv)
    world = C.world()
    sub = C.Subject(a.subject)
    wins = load_windows(a.n_windows)
    W = dict(wins)
    guard = C.OODGuard(sub.table, device=sub.device)
    pairs = pair_categories(world, wins, a.n_per_cat)
    D = np.load(GLOBAL_D, mmap_mode="r")
    od = OUTD / sub.name
    od.mkdir(parents=True, exist_ok=True)
    C.atomic_json(od / "_meta.json",
                  {"schema": "t53.c.v1", "alphas": ALPHAS.tolist(), "pairs": pairs,
                   "prov": sub.prov, "host": C.host_stall(),
                   "global_D": {"path": "data/cache/t43_globalD.npy",
                                "role": "j's own true travel profile (§30a proxy)"},
                   "ood_reference": guard.summary(),
                   "n_windows": len(set(p["window"] for p in pairs))})
    t0 = time.time()
    for k, pr in enumerate(pairs):
        f = od / f"pair{k:04d}.npz"
        if f.exists():
            continue
        d = W[pr["window"]]; ids = d["ids"]; sp = pr["source_pos"]
        Ei, Ej = sub.table[pr["i"]], sub.table[pr["j"]]
        vecs = np.stack([al * Ej + (1 - al) * Ei for al in ALPHAS])     # c3 sweeps c1
        prof_src = profile_for(sub, ids, sp, vecs, sp)                   # [5, N]
        # control on the design choice: the same substitution at a DESTINATION token
        T0 = d["T"][sp]
        cand = np.nonzero(np.isfinite(T0) & (T0 > 200))[0]
        cand = cand[cand != sp]
        dpos = int(cand[len(cand) // 2]) if len(cand) else (sp + 1) % len(ids)
        prof_dst = profile_for(sub, ids, dpos, vecs, dpos)
        true_i = d["T"][sp].astype(float)
        true_j = np.asarray(D[pr["j"]])[ids].astype(float)
        mask = np.ones(len(ids), bool); mask[sp] = False
        # j is often in a different connected component of the travel graph, where its
        # true travel profile is infinite everywhere and no correlation exists. The
        # great-circle profile is always defined, so it is carried alongside as a second
        # comparator -- labelled as great-circle, not as travel distance.
        gc_i = haversine_km(world["latlon"][pr["i"], 0], world["latlon"][pr["i"], 1],
                            d["latlon"][:, 0], d["latlon"][:, 1])
        gc_j = haversine_km(world["latlon"][pr["j"], 0], world["latlon"][pr["j"], 1],
                            d["latlon"][:, 0], d["latlon"][:, 1])
        rows = []
        for m, al in enumerate(ALPHAS):
            r = {"alpha": float(al), **agreement(prof_src[m], true_i, true_j, mask)}
            g2 = agreement(prof_src[m], gc_i, gc_j, mask)
            r.update({f"gc_{k}": v for k, v in g2.items()})
            rows.append(r)
        g = guard.check(vecs)
        C.atomic_npz(f, prof_src=prof_src, prof_dst=prof_dst, ids=ids,
                     true_i=true_i, true_j=true_j, alphas=ALPHAS,
                     source_pos=np.array([sp]), dest_pos=np.array([dpos]),
                     in_dist=g["in_dist"], ood_nn=g["nn_dist"], ood_norm=g["norm"],
                     T=d["T"].astype(np.float32), latlon=d["latlon"],
                     gc_i=gc_i, gc_j=gc_j)
        C.jsonl(od / "_progress.jsonl", {"k": k, "pair": pr, "rows": rows,
                                         "t": time.time() - t0})
        print(f"  c [{k+1}/{len(pairs)}] {pr['category']:16s} sep {pr['sep_km']:7.0f} km "
              f"  rho_i {rows[-1]['spearman_i']}  rho_j {rows[-1]['spearman_j']} "
              f"({time.time()-t0:.0f}s)", flush=True)
    print(f"C done {sub.name} in {time.time()-t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
