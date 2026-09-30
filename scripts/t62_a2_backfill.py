#!/usr/bin/env python3
"""
Task 62 Block A2 -- the three columns §37 never computed for `prior_injected`.

A2's TRAINING IS ALREADY ON DISK (§58.0): `runs/t45pi_transformer_seed{0,1,2}`, three
seeds, 60k steps, at the exact frozen operating point, initialised at true coordinates
plus noise, FREE (no projection hook). §37 reports its registration trajectory, its
Procrustes disparities, its PCA spectrum, its convergence speed and its final accuracy.
Re-running it would burn a GPU for 4.6 h to reproduce a finding already recorded.

What §37 did NOT compute, and the brief asks for:
  (a) GLOBAL LINEAR R^2 of the table against true xyz -- "the frame's survival". §37's
      registration index is a `four_fit_one` cross-region quantity, which §13/§54 has
      since established is a FIXED-SUBSPACE instrument. A plain global linear R^2 is the
      weaker but unambiguous statement: how much of the table a single linear map from
      true coordinates still explains.
  (b) COSINE between the table at step t and its own initialisation, per row and
      aggregate, plus Procrustes disparity to the INITIAL frame (§37c measures Procrustes
      to TRUTH, which is not the same question).
  (c) ADVERSARIAL ACCURACY at the intermediate snapshots. `runs/aug29/t45_full_*.json`
      carries `seenwin_adv_triplet: null` at every intermediate step -- only step 60,000
      was ever scored. Without this the "R^2 decays WHILE accuracy climbs" reading is an
      inference across two different runs' step grids rather than a measurement.

Snapshot grid is the one the run actually saved: 0, 250, 500, 1k, 2k, 5k, 10k, 20k, 40k,
60k. The brief asks for 0/5k/15k/30k/60k; 15k and 30k were never snapshotted by that run
and are reported as absent rather than interpolated.

  python3 scripts/t62_a2_backfill.py --seeds 0 1 2
"""
from __future__ import annotations

import argparse, json, re, sys
from pathlib import Path

import numpy as np

ROOT = Path('/bigtemp/rnx2bc/spatial-wm'); sys.path.insert(0, str(ROOT/'src'))
import torch                                                            # noqa: E402
from scipy.spatial import procrustes                                    # noqa: E402

from swm import frames as F                                             # noqa: E402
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
BRIEF_STEPS = (0, 5000, 15000, 30000, 60000)


def lin_r2(X: np.ndarray, E: np.ndarray) -> float:
    """R^2 of a single global linear map true-xyz -> table, pooled over all entries."""
    Z = np.hstack([X, np.ones((len(X), 1))])
    W, *_ = np.linalg.lstsq(Z, E, rcond=None)
    resid = ((E - Z @ W) ** 2).sum()
    tot = ((E - E.mean(0)) ** 2).sum()
    return float(1.0 - resid / tot)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    ap.add_argument('--arm', default='t45pi')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--score-acc', action='store_true', default=True)
    a = ap.parse_args(argv)

    idx = CityIndex.load(CACHE/FRAME)
    X, km_per_unit = F.unit_rms(idx.xyz)
    V = idx.n
    device = a.device if torch.cuda.is_available() else 'cpu'

    # frozen exam, loaded once
    exams = {}
    for split in SPLITS:
        packed = load_packed(SHARED/f'eval_{split}.npz')
        exams[split] = (corpus_from_packed(packed, {'n_cities': V}),
                        TripletSet.load(SHARED/f'triplets_{split}.npz'))

    per_seed = {}
    for seed in a.seeds:
        run_dir = RUNS/f'{a.arm}_transformer_seed{seed}'
        embdir = run_dir/'emb'
        if not embdir.exists():
            print(f'!! {embdir} missing'); continue
        cfg = json.loads((run_dir/'config.json').read_text())
        snaps = sorted(int(re.search(r'(\d+)', p.name).group(1))
                       for p in embdir.glob('emb_*.npy'))
        E0 = np.load(embdir/f'emb_{snaps[0]:06d}.npy').astype(np.float64)
        assert snaps[0] == 0, f'no step-0 snapshot for seed {seed}'

        rows = {}
        for st in snaps:
            E = np.load(embdir/f'emb_{st:06d}.npy').astype(np.float64)
            # (a) frame survival
            r2 = lin_r2(X, E)
            # (b) drift from its OWN initialisation
            num = (E * E0).sum(1)
            den = np.linalg.norm(E, axis=1) * np.linalg.norm(E0, axis=1)
            cos_rows = np.where(den > 0, num / np.maximum(den, 1e-12), np.nan)
            _, _, disp_init = procrustes(E0, E)
            rows[st] = {
                'global_linear_r2_vs_true_xyz': r2,
                'cosine_to_init_mean': float(np.nanmean(cos_rows)),
                'cosine_to_init_median': float(np.nanmedian(cos_rows)),
                'cosine_to_init_sd': float(np.nanstd(cos_rows)),
                'procrustes_disparity_to_init': float(disp_init),
                'row_norm_mean': float(np.linalg.norm(E, axis=1).mean()),
                'pca': F.pca_spectrum(E),
            }
            print(f'  seed {seed} step {st:6d}: linR2 {r2:+.4f}  '
                  f'cos_init {np.nanmean(cos_rows):+.4f}  '
                  f'proc_init {disp_init:.4f}  PC1 {rows[st]["pca"]["top10_var_frac"][0]:.4f}',
                  flush=True)

        # (c) adversarial accuracy at the CHECKPOINTS that exist
        accs = {}
        if a.score_acc:
            for ck in sorted(run_dir.glob('ckpt_*.pt')):
                m = re.search(r'ckpt_(\d+)\.pt', ck.name)
                if not m:
                    continue
                st = int(m.group(1))
                if st not in (5000, 15000, 30000, 60000) and st not in snaps:
                    continue
                obj = torch.load(ck, map_location='cpu', weights_only=False)
                model = SetTransformer(ModelConfig(**obj['config']))
                model.load_state_dict(obj['model']); model.eval().to(device)
                cell = {}
                for split, (corpus, ts) in exams.items():
                    pred = predict_corpus(model, corpus, cfg['y_mean'], cfg['y_std'], device)
                    cell[split] = {
                        'adversarial_acc': triplet_accuracy(pred, ts, ts.adversarial),
                        'overall_acc': triplet_accuracy(pred, ts),
                    }
                accs[st] = cell
                print(f'  seed {seed} ckpt {st:6d}: seen adv '
                      f'{cell["seenwin"]["adversarial_acc"]:.4f}  held adv '
                      f'{cell["heldwin"]["adversarial_acc"]:.4f}', flush=True)
        per_seed[seed] = {'snapshots': rows, 'accuracy': accs,
                          'snapshot_steps': snaps,
                          'embed_init': cfg['model'].get('embed_init'),
                          'embed_pin': cfg['model'].get('embed_pin')}
        # the arm must NOT be pinned -- that is what makes it A2 rather than §42
        assert cfg['model'].get('embed_pin') in (None, ''), \
            f'seed {seed} IS pinned: {cfg["model"].get("embed_pin")}'

    out = {
        'task': 62, 'block': 'A2', 'arm': a.arm,
        'status': 'BACKFILL of columns missing from §37; training already on disk',
        'no_projection_hook': True,
        'brief_steps_requested': list(BRIEF_STEPS),
        'brief_steps_unavailable': [s for s in BRIEF_STEPS
                                    if s not in (per_seed[a.seeds[0]]['snapshot_steps']
                                                 if per_seed else [])],
        'trained_on': 'fresh draws from the 8,569 training centres',
        'evaluated_on': 'the frozen t28 exam',
        'km_per_unit': km_per_unit,
        'per_seed': per_seed,
        'references_on_disk': {
            'baseline_seen_adv_60k': 0.8243, 'baseline_sd': 0.0033,
            'baseline_PC1': 0.287, 'baseline_PC1_sd': 0.026,
            'prior_injected_registration_step0': 0.963,
            'prior_injected_registration_60k': -1.609,
            'prior_injected_seen_adv_60k': 0.8227,
        },
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/'t62_a2_backfill.json').write_text(json.dumps(out, indent=2, default=float))
    print(f'wrote {OUT/"t62_a2_backfill.json"}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
