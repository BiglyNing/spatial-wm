#!/usr/bin/env python3
"""
Re-score trained checkpoints on the frozen triplet sets and aggregate across seeds.

  python3 scripts/score_seeds.py --tag main --run pilot --seeds 0 1 2

Two jobs, deliberately in one place:

  * **Re-score.** The frozen triplet sets gain annotations over time -- the
    water-determined key, the doubly-held-out Split-B variant. A checkpoint trained
    before those existed is not stale, but its `metrics.json` is. Re-scoring reads the
    checkpoint and re-runs `evaluate`; it never touches the triples themselves, so
    cross-run comparability is preserved.
  * **Aggregate.** §4.2 requires >=3 seeds for every headline number. A single-seed
    figure is a pilot, not a result, and this script is what turns one into the other.

Reported against the *correct* ceilings (§5.2): the decision-optimal set-blind ordering
ceiling for triplet accuracy, the mean-based oracle for MSE, and both scored on the
covered subset only, since the ceiling is undefined where the three cities never
co-occurred in training.
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy.stats import ConstantInputWarning

warnings.filterwarnings("ignore", category=ConstantInputWarning)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

from swm.baselines import SetBlindTripletOracle  # noqa: E402
from swm.dataset import load_corpus, prepare  # noqa: E402
from swm.evaluate import TripletSet, evaluate, triplet_accuracy  # noqa: E402
from swm.model import ModelConfig, SetTransformer  # noqa: E402
from swm.recover import unreachable_readout_stats  # noqa: E402
from swm.splits import SplitSpec  # noqa: E402
from swm.train import embedding_spectrum, predict_corpus  # noqa: E402

EXAMPLES = ROOT / "data" / "examples"
RUNS = ROOT / "runs"
SPLITS = ("split_A", "split_B", "split_B_heldctx")


def mean_sd(vals):
    a = np.asarray([v for v in vals if v is not None and np.isfinite(v)], dtype=float)
    if not a.size:
        return {"mean": float("nan"), "sd": float("nan"), "sem": float("nan"), "n": 0}
    sd = float(a.std(ddof=1)) if a.size > 1 else 0.0
    return {"mean": float(a.mean()), "sd": sd,
            "sem": sd / np.sqrt(a.size) if a.size > 1 else 0.0, "n": int(a.size)}


def fmt(agg, pct=False, prec=4):
    if agg["n"] == 0:
        return "n/a"
    if pct:
        return f"{agg['mean']:.1%} ± {agg['sd']:.1%}"
    return f"{agg['mean']:.{prec}f} ± {agg['sd']:.{prec}f}"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tag", default="main")
    p.add_argument("--run", default="pilot")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--device", default="cuda")
    p.add_argument("--ckpt", default="ckpt_final.pt")
    args = p.parse_args(argv)

    base_dir = RUNS / f"baselines_{args.tag}"
    corpus = load_corpus(EXAMPLES / args.tag)
    spec = SplitSpec.load(base_dir / "splits.json")
    batches = prepare(corpus, spec)

    valid, hold = corpus.valid, batches.heldout
    eval_idx = spec.eval_example_idx
    train_idx = np.setdiff1d(np.arange(corpus.n_examples), eval_idx)
    train_mask = np.zeros_like(valid)
    train_mask[train_idx] = valid[train_idx] & ~hold[train_idx]
    masks = {
        "split_A": np.zeros_like(valid),
        "split_B": valid & hold,
        "split_B_heldctx": np.zeros_like(valid),
    }
    masks["split_A"][eval_idx] = valid[eval_idx] & ~hold[eval_idx]
    masks["split_B_heldctx"][eval_idx] = masks["split_B"][eval_idx]

    ts = {}
    for name in SPLITS:
        tp = base_dir / f"triplets_{name}.npz"
        if tp.exists():
            ts[name] = TripletSet.load(tp)
    if "split_A" not in ts:
        raise SystemExit("no frozen triplet set -- run scripts/run_baselines.py first")
    for name, t in ts.items():
        if t.water_determined is None:
            print(f"note: {name} has no barrier key; run scripts/run_baselines.py "
                  f"to compute it")

    # the ceiling, and *where it is defined* -- both are needed for a like-for-like gap
    ceiling = {}
    for name, t in ts.items():
        tri = SetBlindTripletOracle().fit(corpus, train_mask, t)
        cov = tri.covered_mask(corpus, t)
        ceiling[name] = {"oracle": tri, "covered": cov,
                         "adversarial": tri.score(corpus, t, t.adversarial)}
        # The ceiling has to be recomputed *within* each barrier stratum. Water- and
        # graph-determined triples are not equally predictable to a set-blind method, so
        # comparing both strata against one pooled ceiling would attribute a property of
        # the stratification to the model.
        if t.water_determined is not None:
            wd = np.asarray(t.water_determined, dtype=bool)
            ceiling[name]["by_barrier"] = {
                "water_determined": tri.score(corpus, t, t.adversarial & wd),
                "graph_determined": tri.score(corpus, t, t.adversarial & ~wd)}

    device = args.device if torch.cuda.is_available() else "cpu"
    per_seed = {}
    for seed in args.seeds:
        run_dir = RUNS / f"{args.tag}_{args.run}_seed{seed}"
        ck_path = run_dir / args.ckpt
        if not ck_path.exists():
            print(f"!! {ck_path} missing -- skipping seed {seed}")
            continue
        cfg = json.loads((run_dir / "config.json").read_text())
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        model = SetTransformer(ModelConfig(**ck["config"]))
        model.load_state_dict(ck["model"])
        model.eval().to(device)

        pred = predict_corpus(model, corpus, cfg["y_mean"], cfg["y_std"], device)
        res = {"seed": seed, "tag": args.tag, "run": args.run,
               "model": ck["config"], "step": int(ck.get("step", -1)),
               "split_hash": spec.hash(), "splits": {}}
        for name in SPLITS:
            if name in ts and masks[name].any() and len(ts[name]):
                res["splits"][name] = evaluate(pred, corpus, ts[name], masks[name])
                # like-for-like against the ceiling: covered subset only
                t, cov = ts[name], ceiling[name]["covered"]
                res["splits"][name]["adversarial_acc_covered"] = \
                    triplet_accuracy(pred, t, t.adversarial & cov)
                res["splits"][name]["adversarial_acc_uncovered"] = \
                    triplet_accuracy(pred, t, t.adversarial & ~cov)
        res["embedding_spectrum"] = embedding_spectrum(model)
        res["unreachable_readout"] = unreachable_readout_stats(pred, corpus)
        (run_dir / "metrics.json").write_text(json.dumps(res, indent=2, default=float))
        per_seed[seed] = res
        print(f"seed {seed}: split_A adversarial "
              f"{res['splits']['split_A']['adversarial_triplet_acc']:.1%} "
              f"(covered {res['splits']['split_A']['adversarial_acc_covered']:.1%})  "
              f"log MSE {res['splits']['split_A']['log_mse']:.5f}")

    if not per_seed:
        raise SystemExit("no checkpoints scored")

    # -- aggregate -----------------------------------------------------
    def gather(split, *path):
        vals = []
        for r in per_seed.values():
            cur = r["splits"].get(split)
            for k in path:
                cur = cur.get(k) if isinstance(cur, dict) else None
            vals.append(cur)
        return mean_sd(vals)

    summary = {"tag": args.tag, "run": args.run, "seeds": sorted(per_seed),
               "n_seeds": len(per_seed), "splits": {}}
    keys = ("adversarial_triplet_acc", "adversarial_acc_covered",
            "adversarial_acc_uncovered", "overall_triplet_acc", "log_mse",
            "km_mae", "spearman_mean")
    for split in SPLITS:
        if split not in ts:
            continue
        summary["splits"][split] = {k: gather(split, k) for k in keys}
        summary["splits"][split]["by_barrier"] = {
            k: gather(split, "by_barrier", k, "acc")
            for k in ("water_determined", "graph_determined")}
        summary["splits"][split]["by_barrier"]["water_determined_frac"] = \
            gather(split, "by_barrier", "water_determined_frac_adversarial")
    summary["embedding_participation_ratio"] = mean_sd(
        [r["embedding_spectrum"]["participation_ratio"] for r in per_seed.values()])

    out_path = RUNS / f"{args.tag}_{args.run}_summary.json"
    out_path.write_text(json.dumps(summary, indent=2, default=float))

    # -- report --------------------------------------------------------
    n = len(per_seed)
    print("\n" + "=" * 78)
    print(f"{args.tag} / {args.run} -- {n} seed(s): {sorted(per_seed)}")
    print("=" * 78)
    base = json.loads((base_dir / "baselines.json").read_text())
    for split in SPLITS:
        if split not in summary["splits"]:
            continue
        s = summary["splits"][split]
        t = ts[split]
        n_adv = int(t.adversarial.sum())
        print(f"\n[{split}]  {n_adv:,} adversarial triples of {len(t):,}")
        if split == "split_B":
            print("  held-out pair / SEEN context -- pair novelty only")
        if split == "split_B_heldctx":
            print("  held-out pair / held-out context -- doubly held out")
        print(f"  adversarial triplet acc : {fmt(s['adversarial_triplet_acc'], pct=True)}")
        print(f"  overall triplet acc     : {fmt(s['overall_triplet_acc'], pct=True)}")
        print(f"  log MSE                 : {fmt(s['log_mse'], prec=5)}")
        print(f"  km MAE                  : {fmt(s['km_mae'], prec=1)}")
        c = ceiling[split]["adversarial"]
        if c["n_covered"]:
            print(f"  -- against the decision-optimal set-blind ceiling, both scored on "
                  f"the covered subset ({c['coverage']:.1%} of triples):")
            print(f"     model {fmt(s['adversarial_acc_covered'], pct=True)}   "
                  f"ceiling {c['acc_on_covered']:.1%}   "
                  f"gap {s['adversarial_acc_covered']['mean'] - c['acc_on_covered']:+.1%}")
            print(f"     (model on uncovered triples: "
                  f"{fmt(s['adversarial_acc_uncovered'], pct=True)})")
        else:
            print("  -- ceiling undefined here (0% coverage); reference is 50% chance")
        if split in base.get("splits", {}):
            o = base["splits"][split]["set_blind_oracle"]
            print(f"  -- against the mean-based oracle on MSE (where it IS optimal): "
                  f"{o['log_mse']:.5f} -> "
                  f"{(1 - s['log_mse']['mean'] / o['log_mse']):.0%} lower")
        bb = s["by_barrier"]
        if bb["water_determined"]["n"]:
            print(f"  -- water-determined {fmt(bb['water_determined'], pct=True)}  vs  "
                  f"graph-determined {fmt(bb['graph_determined'], pct=True)}   "
                  f"({bb['water_determined_frac']['mean']:.1%} of adversarial triples)")
            cb = ceiling[split].get("by_barrier")
            if cb and cb["water_determined"]["n_covered"]:
                for key, short in (("water_determined", "water"),
                                   ("graph_determined", "graph")):
                    ceil_k = cb[key]["acc_on_covered"]
                    print(f"     {short:5s} ceiling {ceil_k:6.1%}   "
                          f"model - ceiling {bb[key]['mean'] - ceil_k:+.1%}")
                print("     (the two strata are not equally predictable to a set-blind "
                      "method, so\n      one pooled ceiling would misattribute that "
                      "to the model)")
        if n_adv < 500:
            se = 0.5 / np.sqrt(max(1, n_adv))
            print(f"  !! only {n_adv} adversarial triples -- binomial s.e. ~{se:.1%}; "
                  f"quote this column with its n")

    print(f"\nembedding participation ratio: "
          f"{fmt(summary['embedding_participation_ratio'], prec=2)} "
          f"(intrinsic dimension of positions on a sphere is 3)")
    if n < 3:
        print(f"\n!! {n} seed(s) -- the protocol requires >=3 per headline number")
    print(f"\nwrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
