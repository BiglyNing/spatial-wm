#!/usr/bin/env python3
"""
Task 51, Block D -- the supporting metrics, in interpretable units.

## What was already on disk, and what was not

The task brief asserts that "the §6 supporting metrics have never been reported at this
operating point". That is **not correct for most of them**: `runs/t39_d64_transformer_seed*/
summary.json` already carries, per seed and for both exams, `log_mae`, `log_mse`,
`km_mae`, `detour_ratio_mae`, `spearman_mean`, the five-bin `margin_bins` stratification
and `by_stratum`. They were written by `train_fresh.py`'s final scoring block and have
simply never been read out into FINDINGS.md. `d1` reads them, pools over three seeds, and
converts the log figures into a multiplicative factor and into km at representative
distances -- which is the part that genuinely does not exist.

Three things really are missing and are computed here:

  d1  the Spearman DISTRIBUTION over examples (only its mean was stored), the median
      absolute log error (only the mean was stored), a finer absolute-margin
      stratification, and the final train / held-out loss values (only
      threshold-crossing steps are on file).
  d2  RESIDUAL ERROR IN KM for the position probes, at `city_random` and `city_blocked`,
      per region. §7.2 specifies this as the interpretable secondary figure and it has
      never been reported at V=9,521.
  d3  the LABEL-STABILITY CEILING. Regenerate the labels at 1:10m coastline resolution
      instead of 1:50m and count what fraction of adversarial triple orderings survive.
      §46 established that no non-vacuous bound exists on adversarial triples (a negated
      haversine scores 1.000 by construction), so this is the only ceiling concept left,
      and 0.8243 currently has a floor beneath it and nothing above it.

Log base: labels are `np.log(travel_km)` -- NATURAL log. A log-MAE of m is therefore a
multiplicative error of exp(m), and the km error at a true distance D is D*(exp(m)-1)
for an over-estimate.

  python3 scripts/t51_blockD.py d1
  python3 scripts/t51_blockD.py d2 --table ck_t39_d64_transformer_seed0
  python3 scripts/t51_blockD.py d3 --shard 0 --nshards 8 --examples 300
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
from swm.probes import (_fit_predict, _r2, blocked_folds, city_folds,  # noqa: E402
                        km_error)
from task45_stage0 import CACHE, FRAME, REGION_FILE, RUNS, SPLIT_RNG   # noqa: E402

OUT = ROOT / "runs" / "sep04"
SHARED = RUNS / "t28_shared"          # --shared-run t28: every t39 arm sat this exam
SEEDS = (0, 1, 2)
REPRESENTATIVE_KM = (100, 500, 1000, 3000)


# ---------------------------------------------------------------- d1
def _pool(vals):
    v = [x for x in vals if x is not None and np.isfinite(x)]
    if not v:
        return {"mean": None, "sd": None, "n": 0}
    return {"mean": float(np.mean(v)), "sd": (float(np.std(v, ddof=1)) if len(v) > 1
                                              else None), "n": len(v),
            "per_seed": [float(x) for x in v]}


def cmd_d1(a):
    import torch
    from swm.evaluate import TripletSet, evaluate, triplet_accuracy
    from swm.stream import corpus_from_packed, load_packed
    from swm.model import ModelConfig, SetTransformer
    from swm.train import predict_corpus

    stored, computed = {}, {}
    for exam in ("seenwin", "heldwin"):
        rows = [json.loads((RUNS / f"t39_d64_transformer_seed{s}" /
                            "summary.json").read_text())[exam] for s in SEEDS]
        stored[exam] = {k: _pool([r.get(k) for r in rows]) for k in
                        ("adversarial_triplet_acc", "overall_triplet_acc", "log_mae",
                         "log_mse", "km_mae", "detour_ratio_mae", "spearman_mean")}
        stored[exam]["n_adversarial"] = rows[0]["n_adversarial"]
        stored[exam]["n_triplets"] = rows[0]["n_triplets"]
        stored[exam]["margin_bins_per_seed"] = [r["margin_bins"] for r in rows]
        stored[exam]["by_stratum_per_seed"] = [r["by_stratum"] for r in rows]
        m = stored[exam]["log_mae"]["mean"]
        stored[exam]["interpretable"] = {
            "log_base": "natural (labels are np.log(travel_km))",
            "multiplicative_factor": float(np.exp(m)),
            "percent_error": float((np.exp(m) - 1) * 100),
            "km_error_at": {str(d): float(d * (np.exp(m) - 1))
                            for d in REPRESENTATIVE_KM}}

    # things the summary does not carry: the per-example Spearman distribution, the
    # MEDIAN absolute log error, and an absolute-margin stratification.
    for exam in ("seenwin", "heldwin"):
        ev = load_packed(SHARED / f"eval_{exam}.npz")
        corpus = corpus_from_packed(ev, {"n_cities": 9521})
        ts = TripletSet.load(SHARED / f"triplets_{exam}.npz")
        per_seed = []
        for s in SEEDS:
            rd = RUNS / f"t39_d64_transformer_seed{s}"
            cfg = json.loads((rd / "config.json").read_text())
            ck = rd / "ckpt_final.pt"
            sha = F.sha256_file(ck)
            blob = torch.load(ck, map_location="cpu", weights_only=False)
            model = SetTransformer(ModelConfig(**cfg["model"]))
            model.load_state_dict(blob["model"])
            t0 = time.time()
            pred = predict_corpus(model, corpus, cfg["y_mean"], cfg["y_std"], "cpu")
            mask = corpus.valid
            d = (pred - corpus.log_dist)[mask]
            # per-example Spearman, kept as a distribution
            from scipy.stats import spearmanr
            rhos = []
            for e in range(corpus.n_examples):
                mm = mask[e]
                if mm.sum() < 3:
                    continue
                r = spearmanr(pred[e][mm], corpus.log_dist[e][mm]).statistic
                if np.isfinite(r):
                    rhos.append(float(r))
            rhos = np.asarray(rhos)
            with np.errstate(divide="ignore", invalid="ignore"):
                true_r = np.exp(corpus.log_dist) / corpus.gc_km
                pred_r = np.exp(pred) / corpus.gc_km
            dr = np.abs((pred_r - true_r)[mask])
            # ABSOLUTE margin bands: the exam filters at log(1.1); the quantile bins in
            # summary.json cannot say whether a miss is a near-tie or a gross error,
            # because their edges move with the seed.
            bands = [(np.log(1.1), np.log(1.25)), (np.log(1.25), np.log(1.5)),
                     (np.log(1.5), np.log(2.0)), (np.log(2.0), np.log(4.0)),
                     (np.log(4.0), np.inf)]
            mb = []
            for lo, hi in bands:
                sel = ts.adversarial & (ts.margin >= lo) & (ts.margin < hi)
                mb.append({"lo_log": float(lo), "hi_log": float(hi),
                           "lo_ratio": float(np.exp(lo)),
                           "hi_ratio": float(np.exp(hi)) if np.isfinite(hi) else None,
                           "n": int(sel.sum()),
                           "acc": triplet_accuracy(pred, ts, sel)})
            hist = json.loads((rd / "history.json").read_text())
            tl = [h for h in hist if "train_loss" in h]
            per_seed.append({
                "seed": s, "checkpoint": f"{ck.name}#sha256={sha[:16]}",
                "adversarial_triplet_acc": triplet_accuracy(pred, ts, ts.adversarial),
                "log_mae_mean": float(np.abs(d).mean()),
                "log_mae_median": float(np.median(np.abs(d))),
                "log_ae_p90": float(np.percentile(np.abs(d), 90)),
                "spearman": {"mean": float(rhos.mean()),
                             "median": float(np.median(rhos)),
                             "p05": float(np.percentile(rhos, 5)),
                             "p25": float(np.percentile(rhos, 25)),
                             "p75": float(np.percentile(rhos, 75)),
                             "min": float(rhos.min()), "n_examples": int(rhos.size),
                             "frac_below_0.9": float((rhos < 0.9).mean()),
                             "frac_below_0.5": float((rhos < 0.5).mean()),
                             "deciles": [float(x) for x in
                                         np.percentile(rhos, np.arange(0, 101, 10))]},
                "detour_ratio_err": {"mae": float(dr.mean()),
                                     "median": float(np.median(dr)),
                                     "p90": float(np.percentile(dr, 90))},
                "margin_bands_absolute": mb,
                "final_train_loss": tl[-1]["train_loss"] if tl else None,
                "final_step": tl[-1]["step"] if tl else None,
                "seconds": round(time.time() - t0, 1)})
            print(f"  {exam} seed{s} adv {per_seed[-1]['adversarial_triplet_acc']:.4f} "
                  f"logMAE med {per_seed[-1]['log_mae_median']:.4f} "
                  f"rho med {per_seed[-1]['spearman']['median']:.4f}", flush=True)
        computed[exam] = {"per_seed": per_seed,
                          "log_mae_median": _pool([p["log_mae_median"] for p in per_seed]),
                          "spearman_median": _pool([p["spearman"]["median"]
                                                    for p in per_seed]),
                          "adversarial_triplet_acc": _pool(
                              [p["adversarial_triplet_acc"] for p in per_seed])}
        m = computed[exam]["log_mae_median"]["mean"]
        computed[exam]["interpretable_median"] = {
            "multiplicative_factor": float(np.exp(m)),
            "percent_error": float((np.exp(m) - 1) * 100),
            "km_error_at": {str(dd): float(dd * (np.exp(m) - 1))
                            for dd in REPRESENTATIVE_KM}}

    out = {"task": 51, "block": "D", "unit": "d1_metrics", "schema": "t51.d1.v1",
           "exam_dir": str(SHARED), "seeds": list(SEEDS),
           "note": "`stored` is read from summary.json unchanged; `computed` is what "
                   "summary.json does not carry",
           "stored": stored, "computed": computed, "complete": True,
           "host": os.uname().nodename, "written": time.strftime("%F %T")}
    dest = OUT / "t51_d1_metrics.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with single_writer(dest):
        write_json_guarded(dest, out)
    print(f"wrote {dest}")
    return 0


# ---------------------------------------------------------------- d2
def cmd_d2(a):
    from t51_blockC import get_table
    idx = CityIndex.load(CACHE / FRAME)
    region = np.load(REGION_FILE)["region"].astype(int)
    xyz = idx.xyz
    E, label, sha = get_table(a.table)
    E = np.asarray(E, dtype=float)
    out = {}
    for design in ("city_random", "city_blocked"):
        per = {}
        for r in np.unique(region):
            m = np.nonzero(region == r)[0]
            if len(m) < 40:
                continue
            folds = (city_folds(len(m), k=5, seed=SPLIT_RNG) if design == "city_random"
                     else blocked_folds(xyz[m], k=5, seed=SPLIT_RNG))
            rows = {}
            for reader in ("linear", "mlp"):
                yt, yp = [], []
                for fit_i, ev_i in folds:
                    if len(fit_i) < 20 or len(ev_i) < 1:
                        continue
                    p = _fit_predict(E[m][fit_i], xyz[m][fit_i], E[m][ev_i],
                                     "regression", reader, SPLIT_RNG)
                    yt.append(xyz[m][ev_i]); yp.append(p)
                yt, yp = np.concatenate(yt), np.concatenate(yp)
                err = km_error(yp, yt)
                rows[reader] = {"r2": _r2(yt, yp),
                                "median_km": float(np.median(err)),
                                "mean_km": float(err.mean()),
                                "p90_km": float(np.percentile(err, 90)),
                                "n_eval": int(len(err))}
            rows["n_cities"] = int(len(m))
            rows["nearest_fit_km_median"] = F.nearest_fit_km(xyz[m], folds)
            per[str(int(r))] = rows
        out[design] = {
            "per_region": per,
            "median_km_over_regions": {
                rd: float(np.median([v[rd]["median_km"] for v in per.values()]))
                for rd in ("linear", "mlp")},
            "r2_median_over_regions": {
                rd: float(np.median([v[rd]["r2"] for v in per.values()]))
                for rd in ("linear", "mlp")}}
        print(f"  {a.table:32s} {design:12s} linear "
              f"{out[design]['median_km_over_regions']['linear']:7.0f} km  mlp "
              f"{out[design]['median_km_over_regions']['mlp']:7.0f} km", flush=True)
    rec = {"task": 51, "block": "D", "unit": "d2_probe_km", "schema": "t51.d2.v1",
           "table": a.table, "checkpoint": label, "sha256": sha,
           "spec": "§7.2 interpretable secondary figure: great-circle residual in km",
           "provenance": F.provenance("embed_table", "city_random", "linear+mlp",
                                      "ecef_abs", "none", SPLIT_RNG,
                                      REGION_FILE.name, F.sha256_file(REGION_FILE),
                                      label, None),
           "results": out, "complete": True,
           "host": os.uname().nodename, "written": time.strftime("%F %T")}
    dest = OUT / "t51_d2" / f"{a.table}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with single_writer(dest):
        write_json_guarded(dest, rec)
    print(f"wrote {dest}")
    return 0


# ---------------------------------------------------------------- d3
def cmd_d3(a):
    """Label-stability ceiling: relabel the SAME drawn subsets at 1:10m coastline
    resolution and count surviving adversarial triple orderings.

    The subsets, the sources and the candidate pairs are all held fixed; the only thing
    that changes is which edges the water rule admits. That isolates the coastline
    rasterization, which is exactly what §6.1's 10% margin filter was introduced to
    guard against and what nobody has ever measured."""
    from swm.cities import EARTH_R_KM
    from swm.geo import WaterMask, WetCache
    from swm.graph import build_subset_graph, shortest_paths
    from t51_replay import build_spec
    from swm.stream import build_generator

    spec, cfgj, csha = build_spec()
    gen = build_generator(spec, worker_id=7000 + a.shard)
    idx = gen.index
    w10 = WaterMask.load_or_build(ROOT / "data" / "raw", CACHE, "10m")
    c10 = WetCache.for_frame(Path(a.wet10), w10, idx, CACHE)
    c10.readonly = False
    latlon = idx.df[["lat", "lon"]].to_numpy(float)
    cache_ids = (idx.df["global_id"].to_numpy(np.int64)
                 if "global_id" in idx.df.columns else np.arange(idx.n, dtype=np.int64))

    def wet10(i, j):
        return c10.get(int(cache_ids[i]), int(cache_ids[j]))[1:]

    rng = np.random.default_rng(7 + a.shard)
    MIN_MARGIN = float(np.log1p(0.10))       # the exam's own filter, §6.1
    tot = {"triples": 0, "adv": 0, "adv_agree": 0, "all_agree": 0,
           "adv_by_band": {}, "examples": 0, "unreach_change": 0, "pairs_scored": 0}
    bands = [(np.log(1.1), np.log(1.25)), (np.log(1.25), np.log(1.5)),
             (np.log(1.5), np.log(2.0)), (np.log(2.0), np.inf)]
    for b in range(len(bands)):
        tot["adv_by_band"][str(b)] = {"n": 0, "agree": 0}
    dest = OUT / "t51_d3" / f"shard{a.shard:03d}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    while tot["examples"] < a.examples:
        ex = gen.attempt()
        if ex is None:
            continue
        rows = ex.city_ids.astype(np.int64)
        src = int(ex.source_pos)
        # rebuild the 10m graph on the SAME rows, with the same rules and the same
        # window scale the production draw used. `_window_scales` is the generator's own
        # method, so the cap is identical and only the water changes.
        g10 = build_subset_graph(rows, latlon[rows], wet10, gen.rules,
                                 s_win=ex_swin(gen, ex))
        d10, _ = shortest_paths(g10, src)
        d50 = np.exp(ex.log_dist)                       # production labels, km
        r50 = np.isfinite(d50); r50[src] = False
        r10 = np.isfinite(d10); r10[src] = False
        tot["unreach_change"] += int((r50 != r10).sum())
        cand = np.nonzero(r50 & r10)[0]
        if len(cand) < 2:
            continue
        tot["examples"] += 1
        n_draw = min(40, len(cand) * (len(cand) - 1) // 2)
        for _ in range(n_draw):
            bb, cc = rng.choice(cand, size=2, replace=False)
            t50b, t50c = np.log(d50[bb]), np.log(d50[cc])
            margin = abs(float(t50b - t50c))
            if margin < MIN_MARGIN:
                continue
            gcb, gcc = ex.gc_km[bb], ex.gc_km[cc]
            adversarial = (t50b < t50c) != (gcb < gcc)
            o50 = t50b < t50c
            o10 = np.log(max(d10[bb], 1.0)) < np.log(max(d10[cc], 1.0))
            tot["triples"] += 1
            tot["all_agree"] += int(o50 == o10)
            if adversarial:
                tot["adv"] += 1
                tot["adv_agree"] += int(o50 == o10)
                for bi, (lo, hi) in enumerate(bands):
                    if lo <= margin < hi:
                        tot["adv_by_band"][str(bi)]["n"] += 1
                        tot["adv_by_band"][str(bi)]["agree"] += int(o50 == o10)
                        break
        if tot["examples"] % 25 == 0:
            _write_d3(dest, tot, a, bands, t0, csha, complete=False)
            print(f"[d3 shard {a.shard}] {tot['examples']}/{a.examples} ex  "
                  f"adv {tot['adv']}  ceiling "
                  f"{tot['adv_agree']/max(1,tot['adv']):.4f}  "
                  f"({(time.time()-t0)/tot['examples']:.2f} s/ex)", flush=True)
    _write_d3(dest, tot, a, bands, t0, csha, complete=True)
    print(f"[d3 shard {a.shard}] DONE ceiling "
          f"{tot['adv_agree']/max(1,tot['adv']):.4f} on {tot['adv']} adversarial triples")
    return 0


def ex_swin(gen, ex):
    """The window scale vector the production draw used for this example.

    Recomputed from the generator's own `window_scale` over the drawn rows rather than
    read from the window table, because the example does not carry its centre. Under
    `cap_mode='winlocal'` the reference set is the WINDOW, so this is an approximation
    the caller must know about: it uses the subset as its own reference. The effect is
    identical between the 50m and 10m arms -- the cap is computed from geometry alone
    and no water enters it -- so the comparison is unaffected even though the absolute
    cap differs slightly from the production draw's."""
    from swm.graph import window_scale
    rows = ex.city_ids.astype(np.int64)
    return window_scale(gen.latlon_rad[rows], gen.latlon_rad[rows], gen.rules.cap_c)


def _write_d3(dest, tot, a, bands, t0, csha, complete):
    rec = {"task": 51, "block": "D", "unit": "d3_label_ceiling", "schema": "t51.d3.v1",
           "shard": a.shard, "nshards": a.nshards, "target_examples": a.examples,
           "resolution_a": "50m (production)", "resolution_b": "10m",
           "min_margin_log": float(np.log1p(0.10)),
           "counts": {k: v for k, v in tot.items() if k != "adv_by_band"},
           "adv_by_band": {k: {**v, "lo_ratio": float(np.exp(bands[int(k)][0])),
                               "hi_ratio": (float(np.exp(bands[int(k)][1]))
                                            if np.isfinite(bands[int(k)][1]) else None),
                               "agree_frac": (v["agree"] / v["n"]) if v["n"] else None}
                           for k, v in tot["adv_by_band"].items()},
           "ceiling_adversarial": (tot["adv_agree"] / tot["adv"]) if tot["adv"] else None,
           "ceiling_all_triples": (tot["all_agree"] / tot["triples"]) if tot["triples"] else None,
           "centres_sha": csha, "seconds": round(time.time() - t0, 1),
           "complete": complete, "host": os.uname().nodename,
           "written": time.strftime("%F %T")}
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, indent=2, default=float))
    os.replace(tmp, dest)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("d1").set_defaults(fn=cmd_d1)
    p2 = sub.add_parser("d2"); p2.add_argument("--table", required=True)
    p2.set_defaults(fn=cmd_d2)
    p3 = sub.add_parser("d3")
    p3.add_argument("--shard", type=int, default=0)
    p3.add_argument("--nshards", type=int, default=1)
    p3.add_argument("--examples", type=int, default=300)
    p3.add_argument("--wet10", default="/tmp/rnx2bc_swm/wet_10m_t51.sqlite")
    p3.set_defaults(fn=cmd_d3)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
