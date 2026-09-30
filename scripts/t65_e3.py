#!/usr/bin/env python3
"""Task 65 E3 -- ordinary error metrics for the baseline (t39_d64 x3), seenwin + heldwin.
log-distance MAE, median and MEAN multiplicative error (mean of exp|log err|, which §47j
did not carry -- it reported exp(mean|log err|)), Spearman over destinations (per example,
then averaged), overall (non-adversarial) and adversarial triplet accuracy. Same
predict_corpus / TripletSet path as t64_armscore."""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path('/bigtemp/rnx2bc/spatial-wm'); sys.path.insert(0, str(ROOT/'src'))
import torch
from scipy.stats import spearmanr
from swm.evaluate import TripletSet, triplet_accuracy
from swm.model import ModelConfig, SetTransformer
from swm.stream import load_packed, corpus_from_packed
from swm.train import predict_corpus
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
out = {}
for k in range(3):
    run = f't39_d64_transformer_seed{k}'
    cfg = json.loads((ROOT/'runs'/run/'config.json').read_text())
    ck = torch.load(ROOT/'runs'/run/'ckpt_final.pt', map_location='cpu', weights_only=False)
    m = SetTransformer(ModelConfig(**ck['config'])); m.load_state_dict(ck['model']); m.eval().to(dev)
    for sp in ('seenwin', 'heldwin'):
        c = corpus_from_packed(load_packed(ROOT/'runs/t28_shared'/f'eval_{sp}.npz'), {'n_cities': 9521})
        ts = TripletSet.load(ROOT/'runs/t28_shared'/f'triplets_{sp}.npz')
        P = predict_corpus(m, c, cfg['y_mean'], cfg['y_std'], dev); T = c.log_dist; v = c.valid.astype(bool)
        e = np.abs(P[v] - T[v])
        rho = []
        for i in range(c.n_examples):
            vi = v[i].copy(); vi[c.source_pos[i]] = False
            if vi.sum() >= 3: rho.append(spearmanr(P[i, vi], T[i, vi]).statistic)
        out[f'{run}|{sp}'] = {'log_mae': float(e.mean()), 'median_abs_log_err': float(np.median(e)),
            'median_multiplicative': float(np.exp(np.median(e))), 'mean_multiplicative': float(np.exp(e).mean()),
            'exp_of_mean_log_err': float(np.exp(e.mean())),
            'spearman_over_destinations_mean': float(np.nanmean(rho)), 'spearman_median': float(np.nanmedian(rho)),
            'overall_triplet_acc': float(triplet_accuracy(P, ts)),
            'adversarial_triplet_acc': float(triplet_accuracy(P, ts, ts.adversarial)), 'n_pairs': int(v.sum())}
        print(run, sp, {kk: round(vv, 4) for kk, vv in out[f'{run}|{sp}'].items()}, flush=True)
(ROOT/'runs/sep29/t65_e3.json').write_text(json.dumps(out, indent=1))
