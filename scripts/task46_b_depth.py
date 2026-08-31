#!/usr/bin/env python3
"""
Task 46 Arm 2 -- Stage 2 depth curves against the WIDTH-MATCHED null.

§11a's confound: the pair-MLP null's hidden sites are 742-wide against the transformer's
128-wide residual stream, so every level comparison in §11/§12/Stage 2 compared a wide
site to a narrow one. `null_width128` retrains the null at hidden width 128, three seeds.
Every one of its sites is now 128-wide -- exactly the transformer's residual width.

This re-runs the depth curves on the new null. The transformer and untrained sites are
NOT re-collected: they are unchanged, so they are read from the existing
`acts_seed{s}.npz` and only the `pair_mlp_*` blocks are replaced. That keeps the
comparison on one token sample -- same 40,000 sites, same cid/sid, same set_mean, same
folds -- rather than two.

Reported alongside, never merged: the 742-wide parameter-matched null. The two matchings
answer different questions and a claim has to say which one it rests on.

    python3 scripts/task46_b_depth.py --seeds 0 1 2
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from swm.locks import single_writer                                   # noqa: E402
from probe_residual import collect_pair_mlp                           # noqa: E402
from task45_stage2 import (CACHE, EXAMPLES, REGION_FILE, SCRATCH, TAG,  # noqa: E402
                           build_targets, folds_for, score)

RUNS = ROOT / "runs"
OUT = ROOT / "runs" / "aug30"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--nulls", nargs="+",
                   default=["t46nw128_pairmlp_seed{s}", "t39_d64_pairmlp_seed0"],
                   help="{s} is substituted with the seed; a name without it is a "
                        "single fixed checkpoint reused for every seed.")
    p.add_argument("--designs", nargs="+", default=["city_random", "four_fit_one"])
    p.add_argument("--targets", nargs="+", default=["pos_vs_setmean", "position_xyz"])
    p.add_argument("--fit-tokens", type=int, default=10_000)
    p.add_argument("--eval-tokens", type=int, default=6_000)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", default=str(OUT / "t46_b_depth.json"))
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

    results, t_all = {}, time.time()
    for seed in a.seeds:
        z = np.load(SCRATCH / f"acts_seed{seed}.npz")
        cid, sid = z["cid"], z["sid"]
        n_cities = int(z["n_cities"])
        tg = build_targets(z, xyz, landmass)

        sites = {}
        # the transformer sites, unchanged, read straight off the existing collection
        for k in z.files:
            if k.startswith("transformer_"):
                sites[k] = z[k]
        for spec in a.nulls:
            run = spec.format(s=seed) if "{s}" in spec else spec
            netp = RUNS / run / "net.pt"
            if not netp.exists():
                print(f"  {run}: net.pt absent, skipped", flush=True)
                continue
            ck = torch.load(netp, map_location=a.device, weights_only=False)
            tag = "nw128" if "t46nw128" in run else "p742"
            for li, h in enumerate(collect_pair_mlp(ck, cid, sid, a.device)):
                sites[f"null_{tag}_{li}"] = h.astype(np.float32)
            print(f"  seed {seed}: {run} -> {li+1} sites, hidden={ck['hidden']}",
                  flush=True)

        for design in a.designs:
            trips = folds_for(design, cid, region, n_cities, seed=0)
            for tname in a.targets:
                y, task, _ = tg[tname]
                for sname in sorted(sites):
                    x = sites[sname]
                    rng = np.random.default_rng(12345)
                    s = score(x, y, task, cid, trips, rng,
                              a.fit_tokens, a.eval_tokens)
                    if s is None:
                        continue
                    key = f"seed{seed}|{design}|{tname}|{sname}"
                    results[key] = {"scores": s, "site": sname,
                                    "width": int(x.shape[1]), "design": design,
                                    "target": tname, "seed": seed,
                                    "provenance": {
                                        "site": sname, "fold_design": design,
                                        "reader": "linear+mlp", "target": tname,
                                        "alignment": "none", "split_rng": 0,
                                        "region_file": REGION_FILE.name,
                                        "checkpoint": sname, "seed": seed}}
                    print(f"    {design:13s} {tname:15s} {sname:16s} w{x.shape[1]:4d}  "
                          + '  '.join(f"{r} {s[r]:+.4f}" for r in sorted(s)), flush=True)

    dest = Path(a.out)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with single_writer(dest):
        dest.write_text(json.dumps(
            {"task": "t46_arm2_width_matched_depth", "results": results,
             "fit_tokens": a.fit_tokens, "eval_tokens": a.eval_tokens,
             "total_seconds": round(time.time() - t_all, 1), "complete": True},
            indent=2, default=float))
    print(f"\nwrote {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
