#!/usr/bin/env python3
"""
Gate G3 + the baseline table (§5).

Establishes the numbers the model has to beat, before any model exists:

  * graph oracle  -- must score exactly 100% on the frozen triplet set. Anything less
    means the eval harness and the generator disagree. Run this first, every time.
  * haversine     -- must score ~0% on adversarial triples, by construction.
  * set-blind oracle -- the provable ceiling for set-blind methods, and the thing the
    headline gap is measured against (on Split A; it is degenerate on Split B).
  * retrieval     -- memorization control.

  python3 scripts/run_baselines.py --tag main
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import warnings

import numpy as np
from scipy.stats import ConstantInputWarning

warnings.filterwarnings("ignore", category=ConstantInputWarning)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from swm.baselines import (GraphOracle, HaversinePredictor, RetrievalBaseline,  # noqa: E402
                           SetBlindOracle, SetBlindTripletOracle)
from swm.cities import load_for_corpus  # noqa: E402
from swm.dataset import load_corpus, prepare  # noqa: E402
from swm.evaluate import (build_triplets, evaluate, water_determined_mask,  # noqa: E402
                          TripletSet)
from swm.splits import make_splits, SplitSpec  # noqa: E402

EXAMPLES = ROOT / "data" / "examples"
CACHE = ROOT / "data" / "cache"
RUNS = ROOT / "runs"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tag", default="main")
    p.add_argument("--pair-frac", type=float, default=0.05,
                   help="fraction of city pairs withheld entirely (Split B)")
    p.add_argument("--eval-frac", type=float, default=0.10,
                   help="fraction of examples reserved for evaluation (Split A)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--min-margin", type=float, default=0.10)
    p.add_argument("--per-example", type=int, default=40)
    args = p.parse_args(argv)

    out_dir = RUNS / f"baselines_{args.tag}"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"loading corpus '{args.tag}'")
    corpus = load_corpus(EXAMPLES / args.tag)
    print(f"  {corpus.n_examples:,} examples, {corpus.n_cities:,} cities, "
          f"n_max {corpus.n_max}")

    # -- splits ------------------------------------------------------
    split_path = out_dir / "splits.json"
    if split_path.exists():
        spec = SplitSpec.load(split_path)
        print(f"  reusing splits {split_path.name}")
    else:
        spec = make_splits(corpus.n_cities, corpus.n_examples,
                           pair_frac=args.pair_frac, eval_frac=args.eval_frac,
                           seed=args.seed)
        spec.save(split_path)
    batches = prepare(corpus, spec)

    train_idx = np.setdiff1d(np.arange(corpus.n_examples), spec.eval_example_idx)
    eval_idx = spec.eval_example_idx
    print(f"  Split A eval examples: {len(eval_idx):,}")
    print(f"  Split B held-out pairs: {len(spec.heldout_pairs):,} "
          f"({args.pair_frac:.0%} of the pair space)")

    # Masks. Split A: labelled, not held-out (the pair *is* supervised elsewhere).
    #        Split B: labelled positions whose pair is withheld everywhere.
    valid = corpus.valid
    hold = batches.heldout
    train_mask = np.zeros_like(valid); train_mask[train_idx] = valid[train_idx] & ~hold[train_idx]
    a_mask = np.zeros_like(valid); a_mask[eval_idx] = valid[eval_idx] & ~hold[eval_idx]
    b_mask = valid & hold
    # Split B restricted to held-out contexts: held-out pair AND held-out example.
    b_ctx_mask = np.zeros_like(valid); b_ctx_mask[eval_idx] = b_mask[eval_idx]
    print(f"  labelled positions -- train {train_mask.sum():,}  "
          f"SplitA {a_mask.sum():,}  SplitB {b_mask.sum():,}  "
          f"SplitB/held-out ctx {b_ctx_mask.sum():,}")

    # -- frozen triplet sets ----------------------------------------
    # A separate triplet set per split. Split B triples draw both candidates from
    # held-out pairs, so the metric actually measures held-out-pair ordering; reusing
    # the Split A set would report the same accuracy twice under two names.
    #
    # Three variants, not two. `split_B` draws its examples from the whole corpus, so
    # the *pair* is never supervised but the surrounding *context* usually is: it is a
    # held-out pair in a SEEN context. `split_B_heldctx` restricts the same construction
    # to Split-A evaluation examples, giving the doubly-held-out number -- held-out pair
    # in a held-out context. Both are reported; neither replaces the other, because they
    # answer different questions (pair novelty alone vs. pair and context novelty).
    triplets = {}
    for split_name, pos_mask, ex_idx in (
            ("split_A", ~hold, eval_idx),
            ("split_B", hold, np.arange(corpus.n_examples)),
            ("split_B_heldctx", hold, eval_idx)):
        tp = out_dir / f"triplets_{split_name}.npz"
        if tp.exists():
            ts = TripletSet.load(tp)
        else:
            ts = build_triplets(corpus, ex_idx, min_margin=args.min_margin,
                                per_example=args.per_example, seed=args.seed,
                                position_mask=pos_mask)
            ts.save(tp)
        triplets[split_name] = ts
        n_adv = int(ts.adversarial.sum())
        print(f"  {split_name} triplets: {len(ts):,} total, {n_adv:,} adversarial "
              f"({ts.adversarial.mean():.1%})" if len(ts) else
              f"  {split_name} triplets: none")
    ts_a = triplets["split_A"]

    # -- water-determined vs graph-determined (§9.2) -----------------
    # A permanent stratification key, stored in a sidecar so the frozen triple files
    # themselves are never rewritten. Rebuilding each subset at w_km=inf and asking
    # whether the b/c ordering flips separates "water decided this" from "the sparse
    # k-NN graph decided this" -- the control §7.1's barrier inference needs.
    latlon = load_for_corpus(corpus.meta, CACHE).df[["lat", "lon"]].to_numpy()
    barrier_stats = {}
    for split_name, ts in triplets.items():
        if not len(ts):
            continue
        tp = out_dir / f"triplets_{split_name}.npz"
        if ts.water_determined is None:
            print(f"  computing barrier key for {split_name} "
                  f"({len(np.unique(ts.example)):,} subsets to rebuild at w_km=inf)")
            wd, st = water_determined_mask(corpus, ts, latlon, progress=True)
            ts.water_determined = wd
            ts.save_strata(tp)
            barrier_stats[split_name] = st
        else:
            barrier_stats[split_name] = {
                "water_determined_frac_all": float(ts.water_determined.mean()),
                "water_determined_frac_adversarial":
                    float(ts.water_determined[ts.adversarial].mean())
                    if ts.adversarial.any() else float("nan"),
                "reused": True}
        print(f"  {split_name}: "
              f"{barrier_stats[split_name]['water_determined_frac_adversarial']:.1%} "
              f"of adversarial triples are water-determined")

    # -- fit ---------------------------------------------------------
    print("\nfitting baselines on training positions only")
    hav = HaversinePredictor().fit(corpus, train_mask)
    oracle = SetBlindOracle().fit(corpus, train_mask)
    retr = RetrievalBaseline().fit(corpus, train_mask)
    graph = GraphOracle()

    preds = {"graph_oracle": graph.predict(corpus),
             "haversine": hav.predict(corpus),
             "set_blind_oracle": oracle.predict(corpus),
             "retrieval": retr.predict(corpus)}

    # oracle coverage on each split -- the Split B degeneracy, measured
    _, seen = oracle.predict_with_coverage(corpus)
    cov_a = float(seen[a_mask].mean()) if a_mask.any() else float("nan")
    cov_b = float(seen[b_mask].mean()) if b_mask.any() else float("nan")

    # -- score -------------------------------------------------------
    results = {"tag": args.tag,
               "n_examples": corpus.n_examples,
               "n_cities": corpus.n_cities,
               "split_hash": spec.hash(),
               "oracle_coverage": {"split_A": cov_a, "split_B": cov_b},
               "barrier_key": barrier_stats,
               "splits": {}}

    for split_name, mask in (("split_A", a_mask), ("split_B", b_mask),
                             ("split_B_heldctx", b_ctx_mask)):
        if not mask.any():
            continue
        ts = triplets[split_name]
        if not len(ts):
            continue
        results["splits"][split_name] = {}
        results["splits"][split_name]["_n_triplets"] = int(len(ts))
        results["splits"][split_name]["_n_adversarial"] = int(ts.adversarial.sum())
        for name, pred in preds.items():
            results["splits"][split_name][name] = evaluate(pred, corpus, ts, mask)

    # -- the decision-optimal set-blind ceiling for the ORDERING metric ----
    # SetBlindOracle is optimal under squared error only; on a 0-1 ordering loss the
    # ceiling is the majority observed ordering. This is the number the model's
    # adversarial triplet accuracy should actually be compared against.
    results["set_blind_triplet_oracle"] = {}
    for split_name in results["splits"]:
        ts_s = triplets[split_name]
        tri = SetBlindTripletOracle().fit(corpus, train_mask, ts_s)
        results["set_blind_triplet_oracle"][split_name] = {
            "adversarial": tri.score(corpus, ts_s, ts_s.adversarial),
            "overall": tri.score(corpus, ts_s),
        }

    (out_dir / "baselines.json").write_text(json.dumps(results, indent=2, default=float))

    # -- report ------------------------------------------------------
    print("\n" + "=" * 76)
    print(f"{'baseline':20s} {'adv.triplet':>12s} {'overall':>9s} {'log MSE':>10s} "
          f"{'km MAE':>10s} {'spearman':>9s}")
    print("-" * 76)
    for split_name in results["splits"]:
        print(f"[{split_name}]  "
              f"{results['splits'][split_name]['_n_adversarial']:,} adversarial triples")
        for name in ("graph_oracle", "set_blind_oracle", "retrieval", "haversine"):
            r = results["splits"][split_name][name]
            print(f"  {name:18s} {r['adversarial_triplet_acc']:11.1%} "
                  f"{r['overall_triplet_acc']:8.1%} {r['log_mse']:10.5f} "
                  f"{r['km_mae']:10.1f} {r['spearman_mean']:9.3f}")
    print("=" * 76)

    print("\nDecision-optimal set-blind ceiling on the ORDERING metric")
    print("  (majority observed ordering -- no set-blind method can beat this)")
    for split_name, r in results["set_blind_triplet_oracle"].items():
        a, o = r["adversarial"], r["overall"]
        if a["n_covered"] == 0:
            # Not a score of zero: with no training observation of the pair there is no
            # majority to take, so the ceiling is undefined here by construction.
            print(f"  [{split_name}] undefined -- 0% coverage, as expected: "
                  f"Split B pairs are never supervised, so no ordering was ever "
                  f"observed. Use 50% chance as the reference on Split B.")
            continue
        print(f"  [{split_name}] adversarial: {a['acc_on_covered']:.1%} "
              f"(coverage {a['coverage']:.1%} of {a['n_queried']:,}, "
              f"ties {a['tie_rate']:.1%})")
        print(f"  {'':11s} overall    : {o['acc_on_covered']:.1%} "
              f"(coverage {o['coverage']:.1%})")

    print("\nWater-determined vs graph-determined adversarial triples (§9.2)")
    print("  a triple is water-determined if rebuilding the same subset at w_km=inf")
    print("  flips the b/c ordering; otherwise the sparse k-NN graph decided it alone")
    for split_name in results["splits"]:
        bb = results["splits"][split_name]["set_blind_oracle"].get("by_barrier")
        if not bb:
            continue
        w, g = bb["water_determined"], bb["graph_determined"]
        print(f"  [{split_name}] {bb['water_determined_frac_adversarial']:.1%} "
              f"water-determined  ({w['n']:,} vs {g['n']:,} graph-determined)")
        print(f"  {'':11s} median margin  water {w['median_margin']:.3f}  "
              f"graph {g['median_margin']:.3f}")
        for name in ("set_blind_oracle", "retrieval", "haversine"):
            b2 = results["splits"][split_name][name].get("by_barrier")
            if b2:
                print(f"  {'':11s} {name:18s} water {b2['water_determined']['acc']:6.1%}"
                      f"   graph {b2['graph_determined']['acc']:6.1%}")

    print(f"\noracle coverage: Split A {cov_a:.1%}  |  Split B {cov_b:.1%}")
    if cov_b > 0.01:
        print("  !! Split B pairs should never be seen by the oracle -- check the splitter")
    print("  (Split B coverage near 0 is correct and expected: the oracle is degenerate")
    print("   there, so its Split B row is a global-mean fallback, not a real baseline.)")
    print("\nSplit B is reported twice, deliberately:")
    print("  split_B          -- held-out pair / SEEN context  (triples from all examples)")
    print("  split_B_heldctx  -- held-out pair / held-out context (Split-A examples only)")
    print("  The first isolates pair novelty; only the second is doubly held out.")

    # -- Gate G3 -----------------------------------------------------
    g3 = results["splits"]["split_A"]["graph_oracle"]["adversarial_triplet_acc"]
    hav_acc = results["splits"]["split_A"]["haversine"]["adversarial_triplet_acc"]
    ok_g3 = g3 >= 0.9999
    ok_hav = hav_acc <= 0.0001

    print(f"\n{'=' * 76}")
    print(f"GATE G3: {'PASS' if (ok_g3 and ok_hav) else 'FAIL'}")
    print(f"  [{'ok' if ok_g3 else '!!'}] graph oracle = {g3:.4%} (must be 100%; "
          f"below means the harness and generator disagree)")
    print(f"  [{'ok' if ok_hav else '!!'}] haversine   = {hav_acc:.4%} (must be 0% on "
          f"adversarial triples, by construction)")
    print("=" * 76)
    print(f"\nwrote {out_dir / 'baselines.json'}")
    o = results["splits"]["split_A"]["set_blind_oracle"]
    tri = results["set_blind_triplet_oracle"]["split_A"]["adversarial"]
    print("\nThe numbers to beat, on Split A:")
    print(f"  ordering  : {tri['acc_on_covered']:.1%} adversarial triplet accuracy")
    print( "              (decision-optimal set-blind ceiling -- provable bound for the")
    print( "               whole class; the mean-based oracle's "
          f"{o['adversarial_triplet_acc']:.1%} is NOT a ceiling here)")
    print(f"  regression: {o['log_mse']:.5f} log MSE")
    print( "              (set-blind oracle -- provably optimal under squared error)")
    return 0 if (ok_g3 and ok_hav) else 1


if __name__ == "__main__":
    sys.exit(main())
