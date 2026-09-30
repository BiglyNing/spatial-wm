#!/usr/bin/env python3
"""
Task 64 Block B -- scoring FROZEN-OWN: the model's own table, frozen, fresh body.

THE MISSING COMPARISON. Task 62 A4 froze the pair-MLP NULL's table and reached 0.7926
against the co-trained baseline's 0.8243, and that 3.2-point gap was read as the null's
table being less useful. But the comparison varies TWO things at once -- whose table it
is, AND frozen vs co-trained. This arm holds the freezing fixed and varies only identity.

  FROZEN-OWN ~ baseline -> freezing costs nothing; the null's table IS ~3 points worse.
  FROZEN-OWN ~ 0.79     -> the gap was the COST OF FREEZING; the tables are equally useful.
  in between            -> the gap splits; this reports how.

THE METRIC. Every table-usefulness figure is reported as SHARE ABOVE THE RANDOM TABLE,
    (x - 0.6632) / (baseline - 0.6632),
never as a ratio of raw accuracies. A raw ratio credits a table with the part any body
earns on its own: on raw ratio A4's transplant reads 96.2%, on the correct metric 80.3%.

ASSERTIONS the brief requires: the table frozen to float32 precision at EVERY snapshot
(not just endpoints, per §58.21), body gradients non-zero, config-diff guard status.

FREEZE TOLERANCE. "Frozen to float32 precision" is NOT bitwise equality: the pin applies
E <- E - (E R) R^T + P in float32, and the 64x64 rotation round-trip leaves a few ULPs.
Measured here at ~1.5e-07 and FLAT from step 250 on (not accumulating); A4's transplant
arm shows 8.9e-08 over its full 60k steps with the identical device, and §58.21 recorded
T6-frozen at 2.6e-07 over 60k. The test is therefore a BOUND (PIN_TOL) plus the assertion
that the residual does not grow -- bitwise equality is reported alongside, not required.

  python3 scripts/t64_armscore.py
"""
from __future__ import annotations

import argparse, hashlib, json, sys
from pathlib import Path

import numpy as np

ROOT = Path('/bigtemp/rnx2bc/spatial-wm'); sys.path.insert(0, str(ROOT/'src'))
import torch                                                            # noqa: E402

from swm.evaluate import TripletSet, triplet_accuracy                   # noqa: E402
from swm.model import ModelConfig, SetTransformer                       # noqa: E402
from swm.stream import load_packed, corpus_from_packed                  # noqa: E402
from swm.train import predict_corpus                                    # noqa: E402

CACHE, RUNS = ROOT/'data'/'cache', ROOT/'runs'
SHARED = RUNS/'t28_shared'
OUT = RUNS/'sep25'
SPLITS = ('seenwin', 'heldwin')

PIN_TOL = 1e-06        # float32 pin residual bound; §58.21 measured T6-frozen at 2.6e-07
BASELINE, BASELINE_SD = 0.8243, 0.0033
T6_FROZEN = 0.6632              # random table, frozen, fresh body -- the floor
A4_TRANSPLANT = 0.7926          # the null's table, frozen, fresh body

# SPLIT-MATCHED references. The brief's ladder pairs baseline/A4 SEENWIN values with
# T6-frozen's 0.6632, which is its HELDWIN figure (its seenwin is 0.6572 --
# runs/t60_T6frozen_transformer_seed0/summary.json). Mixing splits in a ratio moves
# A4's share by 0.7 points (80.3% -> 81.0%). Every share below is computed within one
# split; the brief's mixed-split figure is reported alongside for continuity.
REF = {
    'seenwin': {'baseline': 0.8243, 'T6_frozen': 0.6571565956082706, 'A4': 0.7926},
    'heldwin': {'baseline': 0.8146, 'T6_frozen': 0.6632097925875553, 'A4': 0.7866},
}
REFS = {'baseline_60k_seen_adv': BASELINE, 'baseline_sd': BASELINE_SD,
        'T6_frozen_random_table': T6_FROZEN, 'T6_perm': 0.8137,
        'A4_transplant_null_frozen': A4_TRANSPLANT,
        'pairmlp_null_seen_adv': 0.5084, 'lookup': 0.5107}


def share_above_random(x: float, split: str = 'seenwin') -> float:
    """(x - T6_frozen) / (baseline - T6_frozen), WITHIN ONE SPLIT.

    Never a ratio of raw accuracies: a raw ratio credits the table with everything the
    body earns on its own.
    """
    r = REF[split]
    return (x - r['T6_frozen']) / (r['baseline'] - r['T6_frozen'])


def share_brief_denominator(x: float) -> float:
    """The brief's own figure: seenwin values over the 0.6632 heldwin floor."""
    return (x - T6_FROZEN) / (BASELINE - T6_FROZEN)


def table_sha(E: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(E, dtype=np.float32).tobytes()).hexdigest()[:16]


def score_arm(run: str, device: str, source_table: np.ndarray | None) -> dict:
    run_dir = RUNS/run
    ck_path = run_dir/'ckpt_final.pt'
    if not ck_path.exists():
        return {'error': f'{ck_path} missing'}
    cfg = json.loads((run_dir/'config.json').read_text())
    ck = torch.load(ck_path, map_location='cpu', weights_only=False)
    model = SetTransformer(ModelConfig(**ck['config']))
    model.load_state_dict(ck['model']); model.eval().to(device)
    V = ck['config']['n_cities']

    res = {'run': run, 'step': int(ck.get('step', -1)), 'n_cities': V,
           'checkpoint_sha16': table_sha(ck['model']['embed.weight'].numpy()),
           'trained_on': 'fresh draws from the 8,569 TRAINING centres',
           'evaluated_on': 't28_shared (frozen exam, W=50 labels)'}

    for split in SPLITS:
        packed = load_packed(SHARED/f'eval_{split}.npz')
        corpus = corpus_from_packed(packed, {'n_cities': V})
        ts = TripletSet.load(SHARED/f'triplets_{split}.npz')
        pred = predict_corpus(model, corpus, cfg['y_mean'], cfg['y_std'], device)
        true = corpus.log_dist; valid = corpus.valid.astype(bool)
        adv = triplet_accuracy(pred, ts, ts.adversarial)
        res[split] = {
            'adversarial_acc': adv,
            'share_above_random_table': share_above_random(adv, split),
            'share_above_random_split_matched': share_above_random(adv, split),
            'share_brief_mixed_split_denominator': share_brief_denominator(adv),
            'reference_floor_this_split': REF[split]['T6_frozen'],
            'reference_baseline_this_split': REF[split]['baseline'],
            'overall_acc': triplet_accuracy(pred, ts),
            'n_adversarial': int(ts.adversarial.sum()), 'n_triples': int(len(ts)),
            'log_mae': float(np.abs(pred[valid]-true[valid]).mean()),
            'evaluated_on': 't28_shared (frozen, W=50 labels)'}

    # ---- FREEZE: float32-exact at EVERY snapshot, not just the endpoints (§58.21) ----
    pin = cfg['model'].get('embed_pin')
    if pin:
        snaps = sorted((run_dir/'emb').glob('emb_*.npy'))
        ref = np.load(snaps[0]) if snaps else None
        per = []
        worst = 0.0
        for s in snaps:
            A = np.load(s)
            d = float(np.abs(A.astype(np.float64) - ref.astype(np.float64)).max())
            worst = max(worst, d)
            per.append({'snapshot': s.name, 'sha16': table_sha(A),
                        'step': int(s.stem.split('_')[1]),
                        'max_abs_diff_vs_step0': d,
                        'bitwise_identical_to_step0': bool(np.array_equal(A, ref))})
        # Not accumulating: the residual at the LAST snapshot is no larger than the
        # running max, i.e. the pin holds rather than slowly releasing the table.
        tail = [p['max_abs_diff_vs_step0'] for p in per[1:]]
        res['freeze'] = {
            'embed_pin': pin, 'n_snapshots': len(snaps),
            'pin_tolerance': PIN_TOL,
            'frozen_to_float32_precision': bool(worst <= PIN_TOL),
            'residual_not_accumulating': bool(
                len(tail) < 2 or tail[-1] <= max(tail[:-1]) * 1.5 + 1e-12),
            'all_snapshots_bitwise_identical': all(
                p['bitwise_identical_to_step0'] for p in per),
            'max_abs_diff_over_all_snapshots': worst,
            'per_snapshot': per}
        if source_table is not None and ref is not None:
            dsrc = float(np.abs(ref.astype(np.float64)
                                - source_table.astype(np.float64)).max())
            res['freeze']['matches_source_checkpoint_f32'] = bool(dsrc <= PIN_TOL)
            res['freeze']['source_bitwise_identical'] = bool(
                np.array_equal(ref.astype(np.float32),
                               source_table.astype(np.float32)))
            res['freeze']['max_abs_diff_vs_source'] = dsrc
            res['freeze']['source_sha16'] = table_sha(source_table)

    # ---- gradients from the run's own history ----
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
                    all(r['grad_norm_body'] > 0 for r in g))}
        # The history field is `grad_norm` (the per-step mean); `grad_norm_mean` does
        # not exist in this schema. §58·5 reported Task 62's arms off the same field.
        gm = [r for r in rows
              if (r.get('grad_norm_mean') if r.get('grad_norm_mean') is not None
                  else r.get('grad_norm')) is not None]
        val = lambda r: (r.get('grad_norm_mean') if r.get('grad_norm_mean') is not None
                         else r.get('grad_norm'))
        at100 = [r for r in gm if int(r.get('step', -1)) == 100]
        res['grad_norm_mean_at_step100'] = (
            float(val(at100[0])) if at100 else
            (float(val(gm[0])) if gm else None))
        res['grad_norm_at_step100_nonzero'] = bool(
            res['grad_norm_mean_at_step100'])
        res['grad_norm_mean_first_step'] = int(gm[0]['step']) if gm else None
        res['final_train_loss'] = float(rows[-1].get('train_loss', float('nan')))
        res['gen_stall_final'] = float(rows[-1].get('gen_stall_fraction', float('nan')))
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', default='t64_frozenown_transformer_seed0')
    ap.add_argument('--device', default='cuda')
    a = ap.parse_args(argv)
    device = a.device if torch.cuda.is_available() else 'cpu'

    src = None
    ckp = RUNS/'t39_d64_transformer_seed0'/'ckpt_final.pt'
    if ckp.exists():
        src = torch.load(ckp, map_location='cpu',
                         weights_only=False)['model']['embed.weight'].numpy()

    r = score_arm(a.run, device, src)
    out = {'task': 64, 'block': 'B', 'references_on_disk': REFS,
           'metric': 'share above random table = (x - 0.6632) / (0.8243 - 0.6632); '
                     'NEVER a ratio of raw accuracies',
           'split_matched_references': REF,
           'reference_shares_seenwin': {
               'baseline_cotrained': share_above_random(REF['seenwin']['baseline'],
                                                       'seenwin'),
               'A4_transplant_null_frozen': share_above_random(REF['seenwin']['A4'],
                                                               'seenwin'),
               'T6_frozen_random_table': share_above_random(REF['seenwin']['T6_frozen'],
                                                            'seenwin')},
           'reference_shares_heldwin': {
               'baseline_cotrained': share_above_random(REF['heldwin']['baseline'],
                                                        'heldwin'),
               'A4_transplant_null_frozen': share_above_random(REF['heldwin']['A4'],
                                                               'heldwin'),
               'T6_frozen_random_table': share_above_random(REF['heldwin']['T6_frozen'],
                                                            'heldwin')},
           'arm': r}
    if 'error' not in r:
        print(f"\n=== {a.run} ===")
        for s in SPLITS:
            c = r[s]
            print(f"  {s}: adv {c['adversarial_acc']:.4f}  "
                  f"share-above-random {c['share_above_random_table']:.1%}")
        if 'freeze' in r:
            f = r['freeze']
            print(f"  FREEZE: {f['n_snapshots']} snapshots, frozen to f32 precision = "
                  f"{f['frozen_to_float32_precision']} "
                  f"(max|diff| {f['max_abs_diff_over_all_snapshots']:g} <= {PIN_TOL:g}), "
                  f"not accumulating = {f['residual_not_accumulating']}, "
                  f"bitwise identical = {f['all_snapshots_bitwise_identical']}")
            if 'matches_source_checkpoint_f32' in f:
                note = ('' if f['matches_source_checkpoint_f32'] else
                        '   [expected False for the A4 transplant, which holds the '
                        'NULL table, not the model\'s own]')
                print(f"  SOURCE: table == t39_d64_transformer_seed0 embed.weight "
                      f"(f32, tol {PIN_TOL:g}) = {f['matches_source_checkpoint_f32']} "
                      f"(max|diff| {f['max_abs_diff_vs_source']:g}){note}")
        if 'gradients' in r:
            g = r['gradients']
            print(f"  GRAD: body first {g['grad_norm_body_first']:.4f} "
                  f"(min {g['grad_norm_body_min']:.4f}, nonzero throughout = "
                  f"{g['body_grad_nonzero_throughout']})")
        print(f"  grad_norm_mean @step100: {r.get('grad_norm_mean_at_step100')}")
        print(f"\n  REFERENCE SHARES (split-matched): baseline 100.0% | "
              f"A4 transplant seenwin {share_above_random(REF['seenwin']['A4'], 'seenwin'):.1%} "
              f"/ heldwin {share_above_random(REF['heldwin']['A4'], 'heldwin'):.1%} "
              f"| random table 0.0%")
    else:
        print(r['error'])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/'t64_armscore.json').write_text(json.dumps(out, indent=2, default=float))
    print(f"\nwrote {OUT/'t64_armscore.json'}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
