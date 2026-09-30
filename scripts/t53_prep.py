#!/usr/bin/env python3
"""
Task 53 -- window prep. Everything downstream needs, per window, the TRUE TRAVEL matrix
over its 250 cities: Block B's b3 needs it to say what a real relocation would produce,
Block C needs j's true profile, Block E needs the ceiling and the regression targets.

Built with `swm.graph.build_subset_graph` under the frozen edge rules, i.e. the identical
code path the corpus generator used, so the "truth" here is the same truth the labels are.

Writes one npz per window, incrementally. Resumable: an existing file is skipped.

  gpurun python scripts/t53_prep.py --n-windows 48
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
import t53_common as C                                                  # noqa: E402
from swm.geo import WaterMask, WetCache, haversine_km                   # noqa: E402
from swm.graph import (EdgeRules, build_subset_graph, shortest_paths,   # noqa: E402
                       window_scale)

OUTD = C.OUT / "t53_windows"


def pick_windows(corpus, world, n: int, seed: int = 53):
    """Windows chosen to span region, density stratum and coastal/interior, because b4
    asks for dense/sparse and coastal/interior sources explicitly."""
    rng = np.random.default_rng(seed)
    src_city = corpus.city_ids[np.arange(corpus.n_examples),
                               corpus.source_pos.astype(np.int64)]
    reg = world["region"][src_city]
    dens = corpus.density_stratum
    # §19: the coast cache is on the FULL frame, read through `global_id`.
    gid = world["idx"].df["global_id"].to_numpy(np.int64)
    cd = np.asarray(np.load(C.CACHE / "city_coast_dist_wd.npz")["d_coast_km"],
                    dtype=float)[gid][src_city]
    ck = ["d_coast_km"]
    keys, order = {}, []
    for e in range(corpus.n_examples):
        k = (int(reg[e]), int(dens[e]), int(cd[e] < 100))
        keys.setdefault(k, []).append(e)
    ks = sorted(keys)
    for k in ks:
        rng.shuffle(keys[k])
    i = 0
    while len(order) < n:
        added = False
        for k in ks:
            if i < len(keys[k]) and len(order) < n:
                order.append(keys[k][i]); added = True
        if not added:
            break
        i += 1
    return np.array(order[:n]), {"stratum_keys": [list(k) for k in ks],
                                 "coast_key": ck[0]}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-windows", type=int, default=48)
    ap.add_argument("--which", default="seenwin")
    a = ap.parse_args(argv)
    t0 = time.time()
    w = C.world()
    corpus, wmeta = C.windows(a.which)
    latlon = w["latlon"]
    llr = w["idx"].latlon_rad
    rules = EdgeRules.from_meta(json.loads(
        (C.SHARED / f"eval_{a.which}.meta.json").read_text())["edge_rules"])
    water = WaterMask.load_or_build(ROOT / "data" / "raw", C.CACHE, "50m")
    # §19. The wet cache is keyed on the FULL frame's row index, and the w-dedup frame
    # is not a prefix of it: it carries `global_id`, and that is the key. `for_frame`
    # fixes the coordinate table; the caller still has to pass global_ids to `get`, which
    # `cid` below does. Passing row indices returns another city pair's water -- plausible
    # numbers, wrong pair, silently (measured at 99.7% wrong on the selected frame).
    wet = WetCache.for_frame(C.CACHE / "wet_50m.sqlite", water, w["idx"], C.CACHE)
    cid = (w["idx"].df["global_id"].to_numpy(np.int64)
           if "global_id" in w["idx"].df.columns else np.arange(w["idx"].n))
    sel, selmeta = pick_windows(corpus, w, a.n_windows)
    OUTD.mkdir(parents=True, exist_ok=True)
    C.atomic_json(OUTD / "_manifest.json",
                  {"windows": sel.tolist(), "eval_set": wmeta, "select": selmeta,
                   "edge_rules": rules.as_dict(), "host": C.host_stall(),
                   "region_sha": w["region_sha"]})
    for rank, e in enumerate(sel):
        out = OUTD / f"win_{int(e):05d}.npz"
        if out.exists():
            print(f"[{rank}] {e} exists", flush=True); continue
        ts = time.time()
        ids = corpus.city_ids[e]; ids = ids[ids >= 0].astype(np.int64)
        sp = int(corpus.source_pos[e])
        # §51 D's precedent for `cap_mode='winlocal'` outside the generator: the example
        # does not carry its centre, so the subset is its own reference set. Documented
        # there as an approximation; the source-row check below measures the residual it
        # leaves against the production labels, and it is reported, not assumed.
        sw = window_scale(llr[ids], llr[ids], rules.cap_c)
        g = build_subset_graph(ids, latlon[ids], lambda i, j: wet.get(int(cid[i]), int(cid[j]))[1:], rules,
                               s_win=sw)
        n = len(ids)
        T = np.full((n, n), np.inf)
        onpath = np.zeros((n, n), dtype=np.int32)
        for s in range(n):
            d, pred = shortest_paths(g, s)
            T[s] = d
            # §47 Block A regressor: how often v lies on the s->t shortest path
            for tgt in range(n):
                if tgt == s or not np.isfinite(d[tgt]):
                    continue
                v = pred[tgt]
                while v >= 0 and v != s:
                    onpath[s, v] += 1
                    v = pred[v]
        np.fill_diagonal(T, 0.0)
        # SELF-CHECK: the source row of the rebuilt matrix against the production labels
        # this window was generated with. If these disagree, the "truth" every downstream
        # block compares against is not the truth the model was trained on.
        lab = corpus.log_dist[e][:n]
        vv = corpus.valid[e][:n] & np.isfinite(T[sp])
        resid = np.abs(np.log(np.maximum(T[sp][vv], 1.0)) - lab[vv])
        chk = {"n": int(vv.sum()), "max_abs_log_resid": float(resid.max()) if vv.any() else None,
               "median_abs_log_resid": float(np.median(resid)) if vv.any() else None,
               "reach_mismatch": int((np.isfinite(T[sp]) != corpus.valid[e][:n]).sum()
                                     - 1)}
        C.jsonl(OUTD / "_selfcheck.jsonl", {"window": int(e), **chk})
        gc = np.asarray([haversine_km(latlon[ids, 0], latlon[ids, 1],
                                      latlon[i, 0], latlon[i, 1]) for i in ids])
        C.atomic_npz(out, ids=ids, source_pos=np.array([sp]), T=T.astype(np.float32),
                     onpath=onpath, gc=gc.astype(np.float32),
                     latlon=latlon[ids], region=w["region"][ids],
                     log_dist=corpus.log_dist[e][:n], valid=corpus.valid[e][:n],
                     density=np.array([int(corpus.density_stratum[e])]),
                     swin=sw.astype(np.float32))
        wet.commit()
        print(f"[{rank}/{len(sel)}] window {e}: n={n} finite={np.isfinite(T).mean():.3f} "
              f"labelresid={chk['max_abs_log_resid']} "
              f"{time.time()-ts:.1f}s (total {time.time()-t0:.0f}s)", flush=True)
    print(f"DONE {len(sel)} windows in {time.time()-t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
