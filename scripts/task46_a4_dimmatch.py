#!/usr/bin/env python3
"""
Task 46 A4 -- dimension-matched depth comparison.

§11a's confound: the pair-MLP null's hidden sites are 742-wide against the transformer's
128, so every level comparison in §11/§12/Stage 2 compares a wide site to a narrow one.
This is the analysis-only fix. PCA-reduce BOTH models' sites to k components and compare
at matched k at every layer, sweeping k in {8, 16, 32, 64, 128}.

It does not replace the width-matched null retrain (Task 46 Arm 2); it gives a first read
while that trains, and the two answer different questions -- this one asks whether the
*measured* level gap survives dimension matching, the retrain asks whether a null with a
128-wide residual stream behaves the same way.

The PCA is fitted on each fold's FIT rows only and applied to the eval rows. Fitting it on
the whole site matrix would be unsupervised and therefore label-clean, but it would still
let the eval rows shape the basis, and this project has already retracted one result to a
subtler version of that.

Variance explained at each k is reported for both models, because "matched k" is only fair
if k means something comparable on the two sites -- and the whole point is that it may not.

    python3 scripts/task46_a4_dimmatch.py --seeds 0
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

from swm.locks import single_writer                                   # noqa: E402
from swm.probes import _fit_predict, _r2, balanced_accuracy           # noqa: E402
from task45_stage2 import (CACHE, EXAMPLES, REGION_FILE, SCRATCH, TAG,  # noqa: E402
                           build_targets, folds_for)

OUT = ROOT / "runs" / "aug30"
KS = [8, 16, 32, 64, 128]


def score_pca(x, y, task, cid, trips, rng, fit_n, ev_n, k, readers):
    """One (site, target, design, k) cell. PCA fitted on fit rows, applied to eval."""
    from sklearn.decomposition import PCA
    acc, ve = {}, []
    for _, fit_c, ev_c in trips:
        fm = np.isin(cid, fit_c); em = np.isin(cid, ev_c)
        fi, ei = np.nonzero(fm)[0], np.nonzero(em)[0]
        if len(fi) < 500 or len(ei) < 200:
            continue
        fi = rng.choice(fi, min(fit_n, len(fi)), replace=False)
        ei = rng.choice(ei, min(ev_n, len(ei)), replace=False)
        kk = min(k, x.shape[1], len(fi))
        p = PCA(n_components=kk, random_state=0).fit(x[fi])
        ve.append(float(p.explained_variance_ratio_.sum()))
        xf, xe = p.transform(x[fi]), p.transform(x[ei])
        for rd in readers:
            pr = _fit_predict(xf, y[fi], xe, task, rd, 0)
            if task == "regression":
                if pr.ndim == 1:
                    pr = pr[:, None]
                acc.setdefault(rd, []).append(_r2(y[ei], pr))
            else:
                acc.setdefault(rd, []).append(balanced_accuracy(y[ei], pr))
    if not acc:
        return None
    return {"scores": {rd: float(np.mean(v)) for rd, v in acc.items()},
            "variance_explained": float(np.mean(ve)) if ve else float("nan"),
            "k_used": int(min(k, x.shape[1]))}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", nargs="+", type=int, default=[0])
    p.add_argument("--designs", nargs="+", default=["city_random", "four_fit_one"])
    p.add_argument("--targets", nargs="+", default=["pos_vs_setmean"])
    p.add_argument("--readers", nargs="+", default=["mlp", "linear"])
    p.add_argument("--ks", nargs="+", type=int, default=KS)
    p.add_argument("--fit-tokens", type=int, default=10_000)
    p.add_argument("--eval-tokens", type=int, default=6_000)
    p.add_argument("--out", default=str(OUT / "t46_a4_dimmatch.json"))
    a = p.parse_args(argv)

    from swm.cities import load_for_corpus
    from swm.dataset import load_corpus
    from swm.geo import landmass_labels

    corpus = load_corpus(EXAMPLES / TAG)
    idx = load_for_corpus(corpus.meta, CACHE)
    xyz = idx.xyz
    region = np.load(REGION_FILE)["region"].astype(int)
    lm = CACHE / f"landmass_50m_{corpus.meta['city_index_sha256'][:12]}.npz"
    landmass = np.load(lm)["labels"] if lm.exists() else landmass_labels(idx, CACHE)

    results, t0 = {}, time.time()
    for seed in a.seeds:
        z = np.load(SCRATCH / f"acts_seed{seed}.npz")
        cid = z["cid"]; n_cities = int(z["n_cities"])
        tg = build_targets(z, xyz, landmass)
        sites = [s for s in z.files
                 if s.startswith("transformer_") or s.startswith("pair_mlp_")]
        print(f"seed {seed}: sites " +
              ", ".join(f"{s}({z[s].shape[1]})" for s in sorted(sites)), flush=True)
        for design in a.designs:
            trips = folds_for(design, cid, region, n_cities, seed=0)
            for tname in a.targets:
                y, task, _ = tg[tname]
                for site in sorted(sites):
                    x = z[site]
                    for k in a.ks:
                        if k > x.shape[1]:
                            continue
                        rng = np.random.default_rng(12345)
                        c = score_pca(x, y, task, cid, trips, rng,
                                      a.fit_tokens, a.eval_tokens, k, a.readers)
                        if c is None:
                            continue
                        key = f"seed{seed}|{design}|{tname}|{site}|k{k}"
                        c.update({"site": site, "width": int(x.shape[1]), "k": k,
                                  "design": design, "target": tname, "seed": seed})
                        results[key] = c
                        sc = c["scores"]
                        print(f"  {design:13s} {site:14s} w{x.shape[1]:4d} k{k:4d}  "
                              + "  ".join(f"{r} {sc[r]:+.4f}" for r in sorted(sc))
                              + f"   ve {c['variance_explained']:.3f}", flush=True)

    dest = Path(a.out)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with single_writer(dest):
        dest.write_text(json.dumps(
            {"task": "t46_a4_dimension_matched_depth", "ks": a.ks,
             "fit_tokens": a.fit_tokens, "eval_tokens": a.eval_tokens,
             "results": results, "total_seconds": round(time.time() - t0, 1),
             "complete": True}, indent=2, default=float))
    print(f"\nwrote {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
