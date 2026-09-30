#!/usr/bin/env python3
"""
Task 65 Block C -- score one TRANSPLANT / FROZEN-OWN seed arm.

`t64_armscore.score_arm` unchanged (seenwin + heldwin adversarial accuracy on the frozen
t28 exam, freeze asserted at EVERY snapshot to PIN_TOL with a non-accumulation test, body
gradients, grad_norm at step 100). The only thing set here is each arm's SOURCE table, so
"matches its source checkpoint" is tested against the right object:

  t6[45]_frozenown_*_seed<k>  -> t39_d64_transformer_seed<k>/ckpt_final.pt embed.weight
  t6[25]_transplant_*_seed<k> -> t39_d64_pairmlp_seed0/embedding_table.npy (only null seed)

Shares here use the SEENWIN floor 0.6572 / HELDWIN 0.6632 within their own split.

    python3 scripts/t65_armscore.py --run t65_frozenown_transformer_seed1
"""
from __future__ import annotations

import argparse, json, sys
from pathlib import Path

import numpy as np

ROOT = Path('/bigtemp/rnx2bc/spatial-wm')
sys.path.insert(0, str(ROOT / 'scripts'))
import t64_armscore as A                                              # noqa: E402
import torch                                                          # noqa: E402

RUNS = ROOT / 'runs'
OUT = RUNS / 'sep29'


def source_table(run: str) -> tuple[np.ndarray, str]:
    seed = int(run.rsplit('seed', 1)[1])
    if 'frozenown' in run:
        p = RUNS / f't39_d64_transformer_seed{seed}' / 'ckpt_final.pt'
        ck = torch.load(p, map_location='cpu', weights_only=False)
        assert int(ck['step']) == 60000
        return ck['model']['embed.weight'].numpy(), str(p.relative_to(ROOT))
    if 'transplant' in run:
        p = RUNS / 't39_d64_pairmlp_seed0' / 'embedding_table.npy'
        return np.load(p).astype(np.float32), str(p.relative_to(ROOT))
    raise ValueError(run)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--out', default=None)
    a = ap.parse_args(argv)
    device = a.device if torch.cuda.is_available() else 'cpu'
    src, src_path = source_table(a.run)
    r = A.score_arm(a.run, device, src)
    out = {'task': 65, 'block': 'C', 'run': a.run, 'source_table': src_path,
           'split_matched_references': A.REF, 'arm': r,
           'metric_note': 'shares computed within one split: seenwin floor 0.6572, heldwin 0.6632'}
    if 'error' not in r:
        for s in A.SPLITS:
            print(f"  {a.run} {s}: adv {r[s]['adversarial_acc']:.4f}  overall {r[s]['overall_acc']:.4f}")
        f = r.get('freeze', {})
        print(f"  freeze f32={f.get('frozen_to_float32_precision')} "
              f"not_accum={f.get('residual_not_accumulating')} "
              f"src_match={f.get('matches_source_checkpoint_f32')} "
              f"max|diff src|={f.get('max_abs_diff_vs_source')}")
        print(f"  grad@100={r.get('grad_norm_mean_at_step100')} body={r.get('gradients')}")
    else:
        print(r['error'])
    p = Path(a.out) if a.out else OUT / f't65_armscore_{a.run}.json'
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2, default=float))
    print('->', p)
    return 0 if 'error' not in r else 1


if __name__ == '__main__':
    raise SystemExit(main())
