#!/usr/bin/env python3
"""
Task 46 A3 -- source-identity leakage control.

Fits every Stage 2 target from IDENTITIES ALONE. No model activation enters the
pipeline anywhere: the design matrix is the one-hot encoding of
`(source_city_id, destination_city_id)` and nothing else. Same 40,000-site sample, same
city folds, same readers, same fit/eval token budgets, same R^2 -- the ONLY thing that
changes against `task45_stage2.probe` is what `x` is.

The question this answers: `pos_vs_setmean` reaches +0.9 at depth in both the
transformer and the pair-MLP null. If a lookup table on the two identities also reaches
+0.9, then that curve measures decodability-from-identity, not representation, and every
level claim resting on it has to be held.

Read the numbers against these two reference points, which are what the fold structure
implies and which the run therefore also checks:

  * destination one-hot cannot generalise -- eval cities are disjoint from fit cities by
    construction, so a held-out city's column is all-zero in the fit set and contributes
    exactly its (zero) coefficient. Any signal must come from the SOURCE side.
  * the source side predicts `E[xyz[cid] - set_mean | sid]`, which is ~0 when the set is
    a window centred near the source. So a clean instrument should read ~0 here, and a
    high number is the alarm.

    python3 scripts/task46_a3_identity.py --seeds 0 1 2 --designs city_random four_fit_one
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


def score_readers(x, y, task, cid, trips, rng, fit_n, ev_n, readers):
    """`task45_stage2.score`, with the reader set made selectable.

    Line for line the same folds, the same `rng.choice` sampling, the same 500/200
    fold floors, the same `_fit_predict` and the same mean-over-folds. The reader loop
    is the only edit: a one-hot design matrix is ~11k columns wide, so the MLP reader
    costs minutes per fold and the linear reader answers the gating question on its
    own. Cells are therefore reported per reader and never averaged across them.
    """
    acc = {}
    for _, fit_c, ev_c in trips:
        fm = np.isin(cid, fit_c); em = np.isin(cid, ev_c)
        fi, ei = np.nonzero(fm)[0], np.nonzero(em)[0]
        if len(fi) < 500 or len(ei) < 200:
            continue
        fi = rng.choice(fi, min(fit_n, len(fi)), replace=False)
        ei = rng.choice(ei, min(ev_n, len(ei)), replace=False)
        for rd in readers:
            p = _fit_predict(x[fi], y[fi], x[ei], task, rd, 0)
            if task == "regression":
                if p.ndim == 1:
                    p = p[:, None]
                acc.setdefault(rd, []).append(_r2(y[ei], p))
            else:
                acc.setdefault(rd, []).append(balanced_accuracy(y[ei], p))
    if not acc:
        return None
    return {rd: float(np.mean(v)) for rd, v in acc.items()}


def identity_matrix(sid: np.ndarray, cid: np.ndarray) -> tuple[np.ndarray, dict]:
    """One-hot [source | destination], restricted to the ids that actually occur.

    Restricting to occurring ids is not a shortcut that changes the fit: a column that is
    zero in every row of the sample carries no information and gets a zero coefficient
    under any of the ridge alphas. It only avoids materialising ~7,000 dead columns.
    """
    su, si = np.unique(sid, return_inverse=True)
    du, di = np.unique(cid, return_inverse=True)
    n, ns, nd = len(sid), len(su), len(du)
    x = np.zeros((n, ns + nd), dtype=np.float32)
    x[np.arange(n), si] = 1.0
    x[np.arange(n), ns + di] = 1.0
    return x, {"n_source_ids": int(ns), "n_dest_ids": int(nd),
               "n_features": int(ns + nd)}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", nargs="+", type=int, default=[0])
    p.add_argument("--designs", nargs="+",
                   default=["city_random", "four_fit_one"])
    p.add_argument("--targets", nargs="+",
                   default=["pos_vs_setmean", "position_xyz", "water_barrier"])
    p.add_argument("--fit-tokens", type=int, default=10_000)
    p.add_argument("--eval-tokens", type=int, default=6_000)
    p.add_argument("--readers", nargs="+", default=["linear"],
                   choices=["linear", "mlp"],
                   help="the one-hot design is ~11k columns, so the MLP reader is "
                        "minutes per fold; linear answers the gating question alone.")
    p.add_argument("--variants", nargs="+", default=["both", "source_only"],
                   help="'both' is the specified control; 'source_only' drops the "
                        "destination block to show where any signal comes from.")
    p.add_argument("--out", default=str(OUT / "t46_a3_identity.json"))
    a = p.parse_args(argv)

    from swm.cities import load_for_corpus
    from swm.dataset import load_corpus
    from swm.geo import landmass_labels

    corpus = load_corpus(EXAMPLES / TAG)
    idx = load_for_corpus(corpus.meta, CACHE)
    xyz = idx.xyz
    region = np.load(REGION_FILE)["region"].astype(int)
    lm_path = CACHE / f"landmass_50m_{corpus.meta['city_index_sha256'][:12]}.npz"
    landmass = (np.load(lm_path)["labels"] if lm_path.exists()
                else landmass_labels(idx, CACHE))

    results, t_all = {}, time.time()
    for seed in a.seeds:
        z = np.load(SCRATCH / f"acts_seed{seed}.npz")
        cid, sid = z["cid"], z["sid"]
        n_cities = int(z["n_cities"])
        tg = build_targets(z, xyz, landmass)
        x_both, meta = identity_matrix(sid, cid)
        ns = meta["n_source_ids"]
        print(f"seed {seed}: {len(cid):,} tokens, identity design "
              f"{x_both.shape} ({meta['n_source_ids']:,} sources, "
              f"{meta['n_dest_ids']:,} destinations)", flush=True)

        for variant in a.variants:
            x = x_both if variant == "both" else x_both[:, :ns]
            for design in a.designs:
                trips = folds_for(design, cid, region, n_cities, seed=0)
                for tname in a.targets:
                    y, task, _ = tg[tname]
                    t0 = time.time()
                    rng = np.random.default_rng(12345)
                    s = score_readers(x, y, task, cid, trips, rng,
                                      a.fit_tokens, a.eval_tokens, a.readers)
                    key = f"seed{seed}|{variant}|{design}|{tname}"
                    results[key] = {
                        "scores": s, "task": task, "variant": variant,
                        "design": design, "target": tname, "seed": seed,
                        "n_features": int(x.shape[1]),
                        "provenance": {
                            "site": f"identity_onehot[{variant}]",
                            "fold_design": design, "reader": "+".join(a.readers),
                            "target": tname, "alignment": "none",
                            "split_rng": 0, "region_file": REGION_FILE.name,
                            "checkpoint": "n/a -- no model", "seed": seed},
                        "seconds": round(time.time() - t0, 1)}
                    lin = s and s.get("linear")
                    mlp = s and s.get("mlp")
                    print(f"  {variant:12s} {design:14s} {tname:16s} "
                          f"lin {lin if lin is None else f'{lin:+.4f}'}  "
                          f"mlp {mlp if mlp is None else f'{mlp:+.4f}'}  "
                          f"({results[key]['seconds']:.0f}s)", flush=True)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {"task": "t46_a3_identity_leakage", "results": results,
               "fit_tokens": a.fit_tokens, "eval_tokens": a.eval_tokens,
               "total_seconds": round(time.time() - t_all, 1),
               "complete": True}
    with single_writer(out):
        out.write_text(json.dumps(payload, indent=2, default=float))
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
