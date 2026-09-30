#!/usr/bin/env python3
"""
The pair-MLP baseline (§5) -- the last of the five.

  python3 scripts/train_pair_mlp.py --tag main --seed 0

Its own embedding table, `MLP([e_source ; e_dest]) -> log travel distance`, parameter
budget matched to the `SetTransformer` it is being compared against. It is set-blind, so
the §5.2 ceilings bind it: it cannot beat the majority-observed-ordering ceiling on
adversarial triples, and near-oracle MSE is the *best* outcome available to it. Its
accuracy row is a check, not a contest.

The reason it is worth training is §7. It produces a second embedding table, fitted to
the same labels by a model that has no notion of a set, to be pushed through the
identical PCA and probe pipeline. If a set-blind pair MLP also recovers coordinates,
"the transformer induced a world model" weakens to "distance regression yields
coordinates", and that has to be known before any probe result on the transformer is
interpreted.

Scored on the frozen triplet sets written by scripts/run_baselines.py -- run that first.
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

from swm.baselines import PairMLP  # noqa: E402
from swm.dataset import load_corpus, prepare  # noqa: E402
from swm.evaluate import TripletSet, evaluate  # noqa: E402
from swm.model import ModelConfig, SetTransformer, count_params  # noqa: E402
from swm.splits import SplitSpec  # noqa: E402
from swm.train import embedding_spectrum  # noqa: E402

EXAMPLES = ROOT / "data" / "examples"
RUNS = ROOT / "runs"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tag", default="main")
    p.add_argument("--run", default="pairmlp")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--d-embed", type=int, default=16)
    p.add_argument("--n-hidden", type=int, default=3)
    p.add_argument("--hidden", type=int, default=None,
                   help="hidden width; default is whatever matches the transformer")
    p.add_argument("--steps", type=int, default=20_000)
    p.add_argument("--batch-size", type=int, default=4096)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--device", default="cuda")
    # the model whose parameter budget is being matched
    p.add_argument("--match-d-model", type=int, default=128)
    p.add_argument("--match-layers", type=int, default=6)
    p.add_argument("--match-heads", type=int, default=4)
    p.add_argument("--match-d-ff", type=int, default=512)
    args = p.parse_args(argv)

    base_dir = RUNS / f"baselines_{args.tag}"
    run_dir = RUNS / f"{args.tag}_{args.run}_seed{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)

    corpus = load_corpus(EXAMPLES / args.tag)
    split_path = base_dir / "splits.json"
    if not split_path.exists():
        raise SystemExit(f"no splits at {split_path} -- run scripts/run_baselines.py first")
    spec = SplitSpec.load(split_path)
    batches = prepare(corpus, spec)

    valid, hold = corpus.valid, batches.heldout
    eval_idx = spec.eval_example_idx
    train_idx = np.setdiff1d(np.arange(corpus.n_examples), eval_idx)

    train_mask = np.zeros_like(valid)
    train_mask[train_idx] = valid[train_idx] & ~hold[train_idx]
    a_mask = np.zeros_like(valid); a_mask[eval_idx] = valid[eval_idx] & ~hold[eval_idx]
    b_mask = valid & hold
    b_ctx_mask = np.zeros_like(valid); b_ctx_mask[eval_idx] = b_mask[eval_idx]

    ts = {}
    for name in ("split_A", "split_B", "split_B_heldctx"):
        tp = base_dir / f"triplets_{name}.npz"
        if tp.exists():
            ts[name] = TripletSet.load(tp)
    if "split_A" not in ts:
        raise SystemExit("no frozen triplet set -- run scripts/run_baselines.py first")

    # -- the budget to match ------------------------------------------
    ref = SetTransformer(ModelConfig(n_cities=corpus.n_cities, d_embed=args.d_embed,
                                     d_model=args.match_d_model,
                                     n_layers=args.match_layers,
                                     n_heads=args.match_heads, d_ff=args.match_d_ff))
    target = count_params(ref)["total"]
    del ref

    mlp = PairMLP(n_cities=corpus.n_cities, d_embed=args.d_embed,
                  n_hidden=args.n_hidden, hidden=args.hidden,
                  target_params=None if args.hidden else target, seed=args.seed)
    print(f"corpus '{args.tag}': {corpus.n_examples:,} examples, "
          f"{corpus.n_cities:,} cities")
    print(f"pair MLP: {mlp.n_hidden} hidden layers of {mlp.hidden}, "
          f"{mlp.n_params:,} params vs the transformer's {target:,} "
          f"({mlp.n_params / target - 1:+.1%})")
    print(f"training on {train_mask.sum():,} labelled (source, destination) pairs")

    mlp.fit(corpus, train_mask, steps=args.steps, batch_size=args.batch_size,
            lr=args.lr, device=args.device,
            y_mean=batches.y_mean, y_std=batches.y_std)

    pred = mlp.predict(corpus)

    results = {"run": args.run, "tag": args.tag, "seed": args.seed,
               "hidden": mlp.hidden, "n_hidden": mlp.n_hidden,
               "d_embed": mlp.d_embed, "n_params": mlp.n_params,
               "transformer_params": int(target),
               "steps": args.steps, "batch_size": args.batch_size, "lr": args.lr,
               "split_hash": spec.hash(), "splits": {}}
    for name, mask in (("split_A", a_mask), ("split_B", b_mask),
                       ("split_B_heldctx", b_ctx_mask)):
        if name in ts and mask.any() and len(ts[name]):
            results["splits"][name] = evaluate(pred, corpus, ts[name], mask)

    # -- the §7 artifact ----------------------------------------------
    table = mlp.embedding_table
    np.save(run_dir / "embedding_table.npy", table)
    # Full weights, not just the table: §7 probes the transformer's residual stream, and
    # the pair MLP is only a control if its hidden layers can be probed the same way.
    torch.save({"net": mlp.net.state_dict(),
                "hidden": mlp.hidden, "n_hidden": mlp.n_hidden,
                "d_embed": mlp.d_embed, "n_cities": mlp.n_cities,
                "y_mean": mlp.y_mean, "y_std": mlp.y_std},
               run_dir / "net.pt")

    class _Shim:                       # embedding_spectrum wants a .embed.weight
        pass
    shim = _Shim()
    shim.embed = torch.nn.Embedding(*table.shape)
    with torch.no_grad():
        shim.embed.weight.copy_(torch.from_numpy(table))
    spectrum = embedding_spectrum(shim)
    results["embedding_spectrum"] = spectrum

    (run_dir / "metrics.json").write_text(json.dumps(results, indent=2, default=float))

    # -- report --------------------------------------------------------
    print("\n" + "=" * 72)
    base_path = base_dir / "baselines.json"
    b = json.loads(base_path.read_text()) if base_path.exists() else None
    print(f"{'':22s} {'adv.triplet':>12s} {'overall':>9s} {'log MSE':>10s} "
          f"{'km MAE':>9s}")
    print("-" * 72)
    for split in results["splits"]:
        print(f"[{split}]")
        rows = []
        if b and split in b.get("splits", {}):
            rows += [("set-blind oracle", b["splits"][split]["set_blind_oracle"]),
                     ("haversine", b["splits"][split]["haversine"])]
        rows.append(("PAIR MLP", results["splits"][split]))
        for label, r in rows:
            marker = " <--" if label == "PAIR MLP" else ""
            print(f"  {label:20s} {r['adversarial_triplet_acc']:11.1%} "
                  f"{r['overall_triplet_acc']:8.1%} {r['log_mse']:10.5f} "
                  f"{r['km_mae']:9.1f}{marker}")
        if b and split in b.get("set_blind_triplet_oracle", {}):
            ceil = b["set_blind_triplet_oracle"][split]["adversarial"]
            if ceil["n_covered"]:
                got = results["splits"][split]["adversarial_triplet_acc"]
                print(f"  decision-optimal set-blind ceiling: "
                      f"{ceil['acc_on_covered']:.1%}  "
                      f"({'below -- as it must be' if got <= ceil['acc_on_covered'] + 0.01 else 'EXCEEDED: investigate the split'})")
    print("=" * 72)
    print(f"\nembedding table -> {run_dir / 'embedding_table.npy'}  "
          f"(participation ratio {spectrum['participation_ratio']:.2f}, "
          f"dim95 {spectrum['dim_95']})")
    print("Push this table through the same PCA and probe pipeline as the "
          "transformer's\n(§7.2, not yet built). If it recovers coordinates too, the "
          "world-model claim\nweakens to 'distance regression yields coordinates'.")
    print(f"\nwrote {run_dir / 'metrics.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
