#!/usr/bin/env python3
"""
Task 51 audit -- is the travel-distance predictor a faithful stand-in for the label?

Block A's brief lists the predictor as "travel distance (shortest-path label)". What was
used is `t43_globalD`, the all-pairs shortest path on the GLOBAL k-NN graph -- the same
proxy §40a calls "true TRAVEL distance". What the model was actually trained on is
different: labels are Dijkstra distances computed inside each drawn 250-city SUBSET, so
they are subset-specific and systematically LONGER than the global-graph distance (fewer
stepping stones are available). §10c already measured the within-pair spread of the label
across resamples; nobody has measured the label against the global proxy.

Rather than re-run the 2.4M-example replay carrying a per-pair label SUM -- about four and
a half hours between the replay and the refit -- this measures whether the substitution
could matter at all. A predictor enters Block A rank-transformed, so what has to hold is
that the proxy RANKS pairs as the label does. If Spearman is ~1.0 the substitution is
immaterial and the re-run buys nothing; if it is not, Block A's ROUTING family is reading
a different variable from the one the brief names and the re-run is required.

Draws examples from the production stream and compares, observation by observation,
log(subset travel) against log(global-graph travel) for the same (source, destination).

  python3 scripts/t51_travelcheck.py --examples 3000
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

from swm.locks import single_writer, write_json_guarded                # noqa: E402
from swm.stream import build_generator                                 # noqa: E402
from t51_replay import build_spec                                      # noqa: E402

OUT = ROOT / "runs" / "sep04"
CACHE = ROOT / "data" / "cache"
LOCAL = Path("/tmp/rnx2bc_swm")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--examples", type=int, default=3000)
    ap.add_argument("--out", default=str(OUT / "t51_travelcheck.json"))
    a = ap.parse_args(argv)
    from scipy.stats import spearmanr, pearsonr

    spec, cfgj, csha = build_spec()
    gen = build_generator(spec, worker_id=9001)
    dp = LOCAL / "t43_globalD.npy"
    D = np.load(dp if dp.exists() else CACHE / "t43_globalD.npy", mmap_mode="r")

    lab, prox, gc_all, n_ex = [], [], [], 0
    t0 = time.time()
    while n_ex < a.examples:
        ex = gen.attempt()
        if ex is None:
            continue
        n_ex += 1
        rows = ex.city_ids.astype(np.int64)
        src = int(rows[ex.source_pos])
        m = ex.valid
        tg = rows[m]
        if tg.size == 0:
            continue
        g = np.asarray(D[src, tg], dtype=np.float64)
        ok = np.isfinite(g) & (g > 0)
        lab.append(ex.log_dist[m][ok])
        prox.append(np.log(g[ok]))
        gc_all.append(ex.gc_km[m][ok])
    lab = np.concatenate(lab).astype(np.float64)
    prox = np.concatenate(prox)
    gc_all = np.concatenate(gc_all).astype(np.float64)
    d = lab - prox

    out = {"task": 51, "unit": "travel_proxy_check", "schema": "t51.travelcheck.v1",
           "n_examples": n_ex, "n_observations": int(len(lab)),
           "label": "log(subset-Dijkstra travel km) -- what the model was trained on",
           "proxy": "log(t43_globalD) -- the global k-NN graph shortest path, what "
                    "Block A used as the ROUTING family's travel term",
           "spearman_label_vs_proxy": float(spearmanr(lab, prox).statistic),
           "pearson_label_vs_proxy": float(pearsonr(lab, prox).statistic),
           "mean_log_difference": float(d.mean()),
           "median_log_difference": float(np.median(d)),
           "sd_log_difference": float(d.std()),
           "multiplicative_median": float(np.exp(np.median(d))),
           "frac_label_longer": float((d > 0).mean()),
           "spearman_label_vs_gc": float(spearmanr(lab, gc_all).statistic),
           "spearman_proxy_vs_gc": float(spearmanr(prox, gc_all).statistic),
           "seconds": round(time.time() - t0, 1),
           "centres_sha": csha, "host": os.uname().nodename,
           "written": time.strftime("%F %T"), "complete": True}
    # banded, because a pooled rank correlation is dominated by the long pairs
    for lo, hi in ((0, 100), (100, 300), (300, 600), (600, 1200), (1200, 3000)):
        m = (gc_all >= lo) & (gc_all < hi)
        if m.sum() < 500:
            continue
        out[f"band_{lo}_{hi}"] = {
            "n": int(m.sum()),
            "spearman": float(spearmanr(lab[m], prox[m]).statistic),
            "median_log_difference": float(np.median(d[m])),
            "multiplicative_median": float(np.exp(np.median(d[m])))}
    dest = Path(a.out)
    with single_writer(dest):
        write_json_guarded(dest, out)
    print(json.dumps({k: v for k, v in out.items() if not k.startswith("band_")},
                     indent=2))
    for k in out:
        if k.startswith("band_"):
            print(f"  {k:16s} {out[k]}")
    print(f"wrote {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
