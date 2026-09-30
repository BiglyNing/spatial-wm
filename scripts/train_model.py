#!/usr/bin/env python3
"""
Train the set transformer (§4) and score it against the baselines.

  python3 scripts/train_model.py --tag main --run pilot --steps 20000
  python3 scripts/train_model.py --tag main --run d3  --d-embed 3
  python3 scripts/train_model.py --tag winf --run h4control     # H4: gap must collapse

Reuses the splits and frozen triplet sets written by scripts/run_baselines.py, so the
model is scored on exactly the triples the baselines were scored on. Run that first.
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

from swm.baselines import HaversinePredictor, SetBlindOracle  # noqa: E402
from swm.dataset import load_corpus, prepare  # noqa: E402
from swm.evaluate import TripletSet, evaluate, triplet_accuracy  # noqa: E402
from swm.model import ModelConfig  # noqa: E402
from swm.splits import SplitSpec, make_splits  # noqa: E402
from swm.train import TrainConfig, predict_corpus, train  # noqa: E402

EXAMPLES = ROOT / "data" / "examples"
RUNS = ROOT / "runs"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tag", default="main")
    p.add_argument("--run", default="pilot")
    # model
    p.add_argument("--d-embed", type=int, default=16)
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--layers", type=int, default=6)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--d-ff", type=int, default=512)
    # training
    p.add_argument("--steps", type=int, default=20_000)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--loss-weight", default="none", choices=["none", "km2"],
                   help="km2 equalizes ABSOLUTE rather than relative error")
    args = p.parse_args(argv)

    base_dir = RUNS / f"baselines_{args.tag}"
    run_dir = RUNS / f"{args.tag}_{args.run}_seed{args.seed}"

    corpus = load_corpus(EXAMPLES / args.tag)
    print(f"corpus '{args.tag}': {corpus.n_examples:,} examples, "
          f"{corpus.n_cities:,} cities")

    split_path = base_dir / "splits.json"
    if not split_path.exists():
        print(f"note: {split_path} not found -- creating splits. "
              f"Run scripts/run_baselines.py first to compare against the baselines.")
        base_dir.mkdir(parents=True, exist_ok=True)
        spec = make_splits(corpus.n_cities, corpus.n_examples, seed=args.seed)
        spec.save(split_path)
    else:
        spec = SplitSpec.load(split_path)
    batches = prepare(corpus, spec)

    valid, hold = corpus.valid, batches.heldout
    eval_idx = spec.eval_example_idx
    a_mask = np.zeros_like(valid); a_mask[eval_idx] = valid[eval_idx] & ~hold[eval_idx]
    b_mask = valid & hold
    # Split B restricted to held-out contexts: held-out pair AND held-out example. The
    # plain Split B is held-out pair / SEEN context; both are reported, neither replaces
    # the other (§4.3).
    b_ctx_mask = np.zeros_like(valid); b_ctx_mask[eval_idx] = b_mask[eval_idx]

    ts = {}
    for name in ("split_A", "split_B", "split_B_heldctx"):
        tp = base_dir / f"triplets_{name}.npz"
        if tp.exists():
            ts[name] = TripletSet.load(tp)
    if "split_A" not in ts:
        raise SystemExit("no frozen triplet set -- run scripts/run_baselines.py first")

    mcfg = ModelConfig(n_cities=corpus.n_cities, d_embed=args.d_embed,
                       d_model=args.d_model, n_layers=args.layers,
                       n_heads=args.heads, d_ff=args.d_ff)
    tcfg = TrainConfig(steps=args.steps, batch_size=args.batch_size, lr=args.lr,
                       seed=args.seed, device=args.device,
                       eval_every=args.eval_every,
                       loss_weight=args.loss_weight)

    device = args.device if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("warning: CUDA unavailable, training on CPU")

    def on_eval(model, step):
        pred = predict_corpus(model, corpus, batches.y_mean, batches.y_std, device)
        acc = triplet_accuracy(pred, ts["split_A"], ts["split_A"].adversarial)
        mse = float(np.mean((pred - corpus.log_dist)[a_mask] ** 2))
        return {"splitA_adv_triplet": acc, "splitA_log_mse": mse}

    model = train(batches, mcfg, tcfg, run_dir, on_eval=on_eval)

    # -- final scoring against the baselines -------------------------
    pred = predict_corpus(model, corpus, batches.y_mean, batches.y_std, device)
    results = {"run": args.run, "tag": args.tag, "seed": args.seed,
               "model": mcfg.as_dict(), "train": tcfg.as_dict(), "splits": {}}
    for name, mask in (("split_A", a_mask), ("split_B", b_mask),
                       ("split_B_heldctx", b_ctx_mask)):
        if name in ts and mask.any() and len(ts[name]):
            results["splits"][name] = evaluate(pred, corpus, ts[name], mask)
    (run_dir / "metrics.json").write_text(json.dumps(results, indent=2, default=float))

    # -- the headline comparison -------------------------------------
    base_path = base_dir / "baselines.json"
    print("\n" + "=" * 72)
    if base_path.exists():
        b = json.loads(base_path.read_text())
        print(f"{'':22s} {'adv.triplet':>12s} {'overall':>9s} {'log MSE':>10s} "
              f"{'km MAE':>9s}")
        print("-" * 72)
        for split in results["splits"]:
            print(f"[{split}]")
            for label, r in (("set-blind oracle", b["splits"][split]["set_blind_oracle"]),
                             ("haversine", b["splits"][split]["haversine"]),
                             ("MODEL", results["splits"][split])):
                marker = " <--" if label == "MODEL" else ""
                print(f"  {label:20s} {r['adversarial_triplet_acc']:11.1%} "
                      f"{r['overall_triplet_acc']:8.1%} {r['log_mse']:10.5f} "
                      f"{r['km_mae']:9.1f}{marker}")

            if split == "split_A":
                o = b["splits"][split]["set_blind_oracle"]
                m = results["splits"][split]
                gap_acc = m["adversarial_triplet_acc"] - o["adversarial_triplet_acc"]
                gap_mse = o["log_mse"] - m["log_mse"]
                print(f"\n  HEADLINE GAP (model - set-blind oracle):")
                print(f"    adversarial triplet accuracy: {gap_acc:+.1%}")
                print(f"    log MSE reduction           : {gap_mse:+.5f} "
                      f"({gap_mse / o['log_mse']:+.1%} of the oracle's error)")
                print(f"    H1 {'SUPPORTED' if gap_acc > 0 else 'NOT supported'}: "
                      f"held-out accuracy "
                      f"{'exceeds' if gap_acc > 0 else 'does not exceed'} "
                      f"the set-blind oracle")
    else:
        for split, r in results["splits"].items():
            print(f"[{split}] adv triplet {r['adversarial_triplet_acc']:.1%}  "
                  f"log MSE {r['log_mse']:.5f}")
    print("=" * 72)
    for split, r in results["splits"].items():
        bb = r.get("by_barrier")
        if bb and bb["water_determined"]["n"]:
            print(f"\n  [{split}] water-determined {bb['water_determined']['acc']:.1%} "
                  f"(n={bb['water_determined']['n']:,}, median margin "
                  f"{bb['water_determined']['median_margin']:.3f})  vs  "
                  f"graph-determined {bb['graph_determined']['acc']:.1%} "
                  f"(n={bb['graph_determined']['n']:,}, "
                  f"{bb['graph_determined']['median_margin']:.3f})")
    print("\nFor error bars across seeds, and a like-for-like comparison against the")
    print("ordering ceiling on its covered subset, run scripts/score_seeds.py.")
    print(f"\nwrote {run_dir / 'metrics.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
