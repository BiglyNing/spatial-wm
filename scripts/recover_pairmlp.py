#!/usr/bin/env python3
"""
Rebuild the artifacts a crashed `train_pair_mlp_stream` run never wrote.

The run at `runs/t28_pairmlp_seed0` trained all 60,000 steps and saved its state_dict,
then died writing `net.pt` -- `torch.save(module)` cannot pickle `PairMLP._build`'s
local `Net` class. The weights are intact, so nothing needs retraining: this rebuilds
`net.pt` in the format `probe_residual.collect_pair_mlp` expects, the embedding table,
and `summary.json`.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np, torch

ROOT = Path('/bigtemp/rnx2bc/spatial-wm'); sys.path.insert(0, str(ROOT/'src'))
from swm.baselines import PairMLP                       # noqa: E402
from swm.evaluate import TripletSet, evaluate, triplet_accuracy   # noqa: E402
from swm.stream import corpus_from_packed, load_packed  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-dir', default=str(ROOT/'runs'/'t28_pairmlp_seed0'))
    ap.add_argument('--shared', default=str(ROOT/'runs'/'t28_shared'))
    ap.add_argument('--n-hidden', type=int, default=3)
    ap.add_argument('--device', default='cuda')
    a = ap.parse_args()

    rd, sh = Path(a.run_dir), Path(a.shared)
    cfg = json.loads((rd/'config.json').read_text())
    ck = torch.load(rd/'ckpt_final.pt', map_location='cpu', weights_only=False)
    V = cfg['stream']['gen_config'] and 9521
    d_embed, hidden = int(cfg['d_embed']), int(cfg['hidden'])
    y_mean, y_std = float(cfg['y_mean']), float(cfg['y_std'])
    print(f"recovered: step {ck['step']:,}  d_embed {d_embed}  hidden {hidden}")

    dev = a.device if torch.cuda.is_available() else 'cpu'
    mlp = PairMLP(n_cities=V, d_embed=d_embed, n_hidden=a.n_hidden, hidden=hidden,
                  seed=int(cfg['train']['seed']))
    mlp.y_mean, mlp.y_std = y_mean, y_std
    net = mlp._build()
    net.load_state_dict(ck['model'])
    net.to(dev).eval()
    mlp.net = net

    torch.save({"net": net.state_dict(), "hidden": hidden, "n_hidden": a.n_hidden,
                "d_embed": d_embed, "n_cities": V,
                "y_mean": y_mean, "y_std": y_std}, rd/'net.pt')
    np.save(rd/'embedding_table.npy', mlp.embedding_table)
    print(f"wrote net.pt and embedding_table.npy ({mlp.embedding_table.shape})")

    summary = {"run": "t28", "arch": "pairmlp", "seed": int(cfg['train']['seed']),
               "steps": int(ck['step']), "regime": "fresh_per_batch",
               "n_params": int(cfg['n_params']), "hidden": hidden,
               "d_embed": d_embed, "y_mean": y_mean, "y_std": y_std,
               "recovered_from": "ckpt_final.pt after a save-time crash"}
    for name in ('seenwin', 'heldwin'):
        corpus = corpus_from_packed(load_packed(sh/f'eval_{name}.npz'), {"n_cities": V})
        ts = TripletSet.load(sh/f'triplets_{name}.npz')
        pred = mlp.predict(corpus)
        summary[name] = evaluate(pred, corpus, ts, corpus.valid)
        print(f"  {name}: adversarial {summary[name]['adversarial_triplet_acc']:.4f}  "
              f"overall {summary[name]['overall_triplet_acc']:.4f}")
    (rd/'summary.json').write_text(json.dumps(summary, indent=2, default=float))
    print(f"-> {rd/'summary.json'}")


if __name__ == '__main__':
    main()
