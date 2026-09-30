#!/usr/bin/env python3
"""
Task 62 Block A -- scoring the A1 (W=inf) and A4 (transplant) arms on the frozen exam.

Both arms share the baseline's vocabulary, centre split and exam (`t28_shared`), so their
numbers ARE directly comparable to `t39_d64`'s. (A3 is not, and is scored separately by
`t62_dupscore.py` on its own exam.)

A1 -- W = infinity, the H4 control. Reports, against the matched-horizon baseline:
  * adversarial triplet accuracy and ADVERSARIAL POOL SIZE. Removing barriers should
    SHRINK the set of triples where straight-line and travel orderings disagree, so the
    pool size is itself a measurement and not just a denominator. The arm is scored on
    BOTH exams: its own W=inf exam is the internally consistent one, and the frozen t28
    exam (W=50 labels) is what makes the number comparable to the baseline. Both are
    reported with (trained-on, evaluated-on) stated, because they answer different
    questions.
  * log-distance MAE against HAVERSINE -- the H4 quantity: how far the model's predictions
    sit from straight-line distance when no barrier exists.

A4 -- the transplant. Reports final adversarial accuracy against the three references
already on disk (baseline 0.8243 +- 0.0033, T6-frozen 0.6632, T6-perm 0.8137) AND the
freeze assertion the brief requires: the embedding table bitwise identical at step 0 and
step 60k, with body gradients non-zero.

  python3 scripts/t62_armscore.py --arms winf transplant
"""
from __future__ import annotations

import argparse, hashlib, json, sys
from pathlib import Path

import numpy as np

ROOT = Path('/bigtemp/rnx2bc/spatial-wm'); sys.path.insert(0, str(ROOT/'src'))
import torch                                                            # noqa: E402

from swm.cities import CityIndex                                        # noqa: E402
from swm.evaluate import TripletSet, triplet_accuracy                   # noqa: E402
from swm.model import ModelConfig, SetTransformer                       # noqa: E402
from swm.stream import load_packed, corpus_from_packed                  # noqa: E402
from swm.train import predict_corpus                                    # noqa: E402

CACHE, RUNS = ROOT/'data'/'cache', ROOT/'runs'
FRAME = 'cities_cities15000_wdedup_pop50000.parquet'
SHARED = RUNS/'t28_shared'
OUT = RUNS/'sep15'
SPLITS = ('seenwin', 'heldwin')
REFS = {'baseline_60k_seen_adv': 0.8243, 'baseline_sd': 0.0033,
        'T6_frozen_random_table': 0.6632, 'T6_perm': 0.8137,
        'pairmlp_null_seen_adv': 0.5084, 'lookup': 0.5107,
        'baseline_beta_ratio_60k': 5.3799, 'baseline_beta_ratio_sd': 0.2475}


def table_sha(E: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(E, dtype=np.float32).tobytes()).hexdigest()[:16]


def score_arm(run: str, device: str) -> dict:
    run_dir = RUNS/run
    ck_path = run_dir/'ckpt_final.pt'
    if not ck_path.exists():
        return {'error': f'{ck_path} missing'}
    cfg = json.loads((run_dir/'config.json').read_text())
    ck = torch.load(ck_path, map_location='cpu', weights_only=False)
    model = SetTransformer(ModelConfig(**ck['config']))
    model.load_state_dict(ck['model']); model.eval().to(device)
    V = ck['config']['n_cities']

    res = {'run': run, 'step': int(ck.get('step', -1)),
           'w_km': cfg['stream']['edge_rules']['w_km'],
           'n_cities': V, 'checkpoint_sha16': table_sha(
               ck['model']['embed.weight'].numpy())}

    for split in SPLITS:
        packed = load_packed(SHARED/f'eval_{split}.npz')
        corpus = corpus_from_packed(packed, {'n_cities': V})
        ts = TripletSet.load(SHARED/f'triplets_{split}.npz')
        pred = predict_corpus(model, corpus, cfg['y_mean'], cfg['y_std'], device)
        true = corpus.log_dist; valid = corpus.valid.astype(bool)
        # haversine reference on the same exam
        gc = corpus.gc_km
        okg = valid & np.isfinite(gc) & (gc > 0)
        res[split] = {
            'adversarial_acc': triplet_accuracy(pred, ts, ts.adversarial),
            'overall_acc': triplet_accuracy(pred, ts),
            'n_adversarial': int(ts.adversarial.sum()),
            'n_triples': int(len(ts)),
            'adversarial_fraction': float(ts.adversarial.mean()),
            'log_mae': float(np.abs(pred[valid]-true[valid]).mean()),
            'log_mae_vs_haversine': float(
                np.abs(pred[okg]-np.log(gc[okg])).mean()),
            'haversine_log_mae_vs_truth': float(
                np.abs(np.log(gc[okg])-true[okg]).mean()),
            'evaluated_on': 't28_shared (frozen, W=50 labels)',
        }
    # ---- freeze assertion, for any arm carrying embed_pin ----
    pin = cfg['model'].get('embed_pin')
    if pin:
        e0 = run_dir/'emb'/'emb_000000.npy'
        e60 = run_dir/'emb'/'emb_060000.npy'
        if e0.exists() and e60.exists():
            A, B = np.load(e0), np.load(e60)
            res['freeze'] = {
                'embed_pin': pin,
                'step0_sha16': table_sha(A), 'step60k_sha16': table_sha(B),
                'bitwise_identical': bool(np.array_equal(A, B)),
                'max_abs_diff': float(np.abs(A.astype(np.float64)
                                             - B.astype(np.float64)).max()),
                'source_table_sha16': table_sha(
                    np.load(RUNS/'t39_d64_pairmlp_seed0'/'embedding_table.npy')),
            }
    # ---- gradient assertions from the run's own history ----
    hp = run_dir/'history.json'
    if hp.exists():
        h = json.loads(hp.read_text())
        rows = h if isinstance(h, list) else h.get('history', h)
        g = [r for r in rows if r.get('grad_norm_embed') is not None]
        if g:
            res['gradients'] = {
                'first_diag_step': int(g[0]['step']),
                'grad_norm_embed_first': float(g[0]['grad_norm_embed']),
                'grad_norm_body_first': float(g[0]['grad_norm_body']),
                'grad_norm_body_min': float(min(r['grad_norm_body'] for r in g)),
                'body_grad_nonzero_throughout': bool(
                    all(r['grad_norm_body'] > 0 for r in g)),
                'frac_rows_moved_50pct_final': float(
                    rows[-1].get('frac_rows_norm_moved_50pct', float('nan'))),
            }
        res['final_train_loss'] = float(rows[-1].get('train_loss', float('nan')))
        res['gen_stall_final'] = float(rows[-1].get('gen_stall_fraction', float('nan')))
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--arms', nargs='+', default=['winf', 'transplant'])
    ap.add_argument('--device', default='cuda')
    a = ap.parse_args(argv)
    device = a.device if torch.cuda.is_available() else 'cpu'

    out = {'task': 62, 'block': 'A', 'references_on_disk': REFS,
           'trained_on': 'fresh draws from the 8,569 training centres',
           'exam': 't28_shared (frozen)', 'arms': {}}
    for arm in a.arms:
        r = score_arm(f't62_{arm}_transformer_seed0', device)
        out['arms'][arm] = r
        if 'error' in r:
            print(f'{arm}: {r["error"]}'); continue
        print(f'\n=== {arm} (W={r["w_km"]}) ===')
        for split in SPLITS:
            c = r[split]
            print(f'  {split}: adv {c["adversarial_acc"]:.4f}  overall {c["overall_acc"]:.4f}'
                  f'  n_adv {c["n_adversarial"]:,} ({c["adversarial_fraction"]:.2%})'
                  f'  logMAE {c["log_mae"]:.4f}  vs-haversine {c["log_mae_vs_haversine"]:.4f}')
        if 'freeze' in r:
            f = r['freeze']
            print(f'  FREEZE: bitwise identical step0 vs step60k = {f["bitwise_identical"]}'
                  f'  (max|diff| {f["max_abs_diff"]:g}, sha {f["step0_sha16"]})')
        if 'gradients' in r:
            g = r['gradients']
            print(f'  GRAD: embed {g["grad_norm_embed_first"]:.4f}  '
                  f'body {g["grad_norm_body_first"]:.4f} (min {g["grad_norm_body_min"]:.4f}, '
                  f'nonzero throughout = {g["body_grad_nonzero_throughout"]})')
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/'t62_armscore.json').write_text(json.dumps(out, indent=2, default=float))
    print(f'\nwrote {OUT/"t62_armscore.json"}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
