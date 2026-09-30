#!/usr/bin/env python3
"""Task 53 addendum: the shortest-path PREDECESSOR matrix per window, which e5's
ground-truth path set needs. Written to a separate file so the window npz files Blocks B
and C are already reading are never rewritten under them."""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
import t53_common as C                                                  # noqa: E402
from swm.geo import WaterMask, WetCache                                 # noqa: E402
from swm.graph import (EdgeRules, build_subset_graph, shortest_paths,   # noqa: E402
                       window_scale)

OUTD = C.OUT / "t53_windows"


def main():
    w = C.world(); latlon = w["latlon"]; llr = w["idx"].latlon_rad
    rules = EdgeRules.from_meta(json.loads(
        (C.SHARED / "eval_seenwin.meta.json").read_text())["edge_rules"])
    water = WaterMask.load_or_build(ROOT / "data" / "raw", C.CACHE, "50m")
    wet = WetCache.for_frame(C.CACHE / "wet_50m.sqlite", water, w["idx"], C.CACHE)
    cid = w["idx"].df["global_id"].to_numpy(np.int64)
    t0 = time.time()
    for p in sorted(OUTD.glob("win_*.npz")):
        out = OUTD / f"pred_{p.stem.split('_')[1]}.npz"
        if out.exists():
            continue
        d = np.load(p); ids = d["ids"].astype(np.int64); n = len(ids)
        sw = window_scale(llr[ids], llr[ids], rules.cap_c)
        g = build_subset_graph(ids, latlon[ids],
                              lambda i, j: wet.get(int(cid[i]), int(cid[j]))[1:],
                              rules, s_win=sw)
        PM = np.full((n, n), -1, np.int32)
        Tn = np.full((n, n), np.inf)
        for s in range(n):
            dd, pr = shortest_paths(g, s)
            PM[s] = pr; Tn[s] = dd
        # the rebuilt distances must equal the stored ones or the predecessors describe
        # a different graph than the T every other unit uses
        Ts = d["T"].astype(float)
        fin = np.isfinite(Ts) & np.isfinite(Tn)
        resid = float(np.abs(Ts[fin] - Tn[fin]).max()) if fin.any() else 0.0
        C.atomic_npz(out, predm=PM, resid=np.array([resid]))
        print(f"{p.stem}: resid {resid:.3g} ({time.time()-t0:.0f}s)", flush=True)
    print("DONE")


if __name__ == "__main__":
    main()
