#!/usr/bin/env python3
"""
Task 50 Stage 1 scoring -- the set-blind gap at the current operating point.

Everything is reported on the CURRENT frozen exam (seenwin 6,239 / heldwin 5,882
adversarial triples, `runs/t28_shared`), against a training-stream sample whose size is
stated with every number, per §26c as extended by `draw_oracle_sample.py`.

Three estimators, all set-blind (they see the queried pair and nothing about the set):

  (a) MAJORITY-ORDERING bound. For each queried triple (s; b, c), count how often
      travel(s,b) < travel(s,c) across independent training subsets containing all
      three, and predict the mode. No set-blind method can beat this on the training
      distribution -- it is the 0-1-loss-optimal set-blind answer. Ties score 0.5.
      Reported only where the triple RECURS at least T times; coverage is reported
      alongside, never folded in, and the model is re-scored on the identical subset.
  (b) PAIR-MEAN lookup. Predict the mean log travel distance of the queried pair over
      the same sample; order by that. This is the MSE-optimal set-blind regressor
      (`SetBlindOracle`) and it is what an adversary with a lookup table actually
      builds. Note it is NOT a bound on the ordering metric -- an MSE-optimal regressor
      is not an accuracy-optimal classifier -- which is why (a) exists.
  (c) The model, all seeds.

Sanity checks that stop the task if they fail: haversine must be ~0% on adversarial
triples by construction (they are defined as triples where straight-line ordering
disagrees with travel), and a graph oracle reading the true labels must be 100%.
"""
from __future__ import annotations
import argparse, glob, json, sys, hashlib
from pathlib import Path
import numpy as np

ROOT = Path('/bigtemp/rnx2bc/spatial-wm'); sys.path.insert(0, str(ROOT/'src'))
from swm.evaluate import TripletSet, triplet_accuracy                  # noqa: E402
from swm.stream import corpus_from_packed, load_packed                 # noqa: E402
from swm.locks import write_json_guarded                               # noqa: E402

CACHE, RUNS = ROOT/'data'/'cache', ROOT/'runs'
FRAME = 'cities_cities15000_wdedup_pop50000.parquet'
SHARED = RUNS/'t28_shared'; OUT = RUNS/'sep03'
SPLITS = ('seenwin', 'heldwin')


def sha_file(p: Path, n: int = 16) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()[:n]


def merge(level: int):
    """Sum every shard that reached `level` examples. Returns (arrays, provenance)."""
    files = sorted(glob.glob(str(OUT/'t50_tally'/f'shard*_{level:09d}.npz')))
    if not files:
        return None, None
    tot = None; prov = []
    for f in files:
        z = np.load(f); m = json.loads(Path(f).with_suffix('.meta.json').read_text())
        prov.append({'shard': m['shard'], 'host': m['host'], 'examples': m['examples'],
                     'seed': m['seed'], 'ex_per_s': m['ex_per_s'],
                     'stall_fraction': m['stall_fraction'], 'sha16': sha_file(Path(f))})
        if tot is None:
            tot = {k: z[k].astype(np.int64 if z[k].dtype.kind == 'i' else np.float64)
                   for k in z.files}
        else:
            for k in tot:
                tot[k] = tot[k] + z[k]
    return tot, {'shards': prov, 'n_shards': len(files),
                 'total_examples': int(sum(p['examples'] for p in prov)),
                 'per_shard_target': int(level)}


def exam(split: str, V: int):
    packed = load_packed(SHARED/f'eval_{split}.npz')
    corpus = corpus_from_packed(packed, {'n_cities': V})
    ts = TripletSet.load(SHARED/f'triplets_{split}.npz')
    src = corpus.city_ids[np.arange(corpus.n_examples), corpus.source_pos.astype(int)]
    return corpus, ts, src


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--levels', type=int, nargs='+',
                    default=[200000, 1000000, 2000000, 4000000])
    ap.add_argument('--T', type=int, nargs='+', default=[1, 2, 5, 10, 20])
    ap.add_argument('--model-runs', nargs='+',
                    default=['t39_d64_transformer_seed0', 't39_d64_transformer_seed1',
                             't39_d64_transformer_seed2'])
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--out', default=str(OUT/'t50_stage1.json'))
    a = ap.parse_args()

    import pandas as pd
    V = len(pd.read_parquet(CACHE/FRAME, columns=['lat']))
    w = np.load(OUT/'t50_wanted.npz')
    tri_key = w['tri_key']; pair_key = w['pair_key']
    rep = {'V': int(V), 'alpha': 19.0247, 'frame': FRAME,
           'exam': {'dir': str(SHARED),
                    'triplets_sha16': {s: sha_file(SHARED/f'triplets_{s}.npz')
                                       for s in SPLITS},
                    'eval_sha16': {s: sha_file(SHARED/f'eval_{s}.npz') for s in SPLITS}},
           'splits': {}, 'levels': {}}

    ex = {}
    for s in SPLITS:
        corpus, ts, src = exam(s, V)
        adv = ts.adversarial.astype(bool)
        skey = src[ts.example].astype(np.int64)
        b = corpus.city_ids[ts.example, ts.b].astype(np.int64)
        c = corpus.city_ids[ts.example, ts.c].astype(np.int64)
        lo, hi = np.minimum(b, c), np.maximum(b, c)
        k = skey*V*V + lo*V + hi
        ti = np.searchsorted(tri_key, k)
        assert (tri_key[np.clip(ti, 0, len(tri_key)-1)] == k).all(), 'triple not in wanted set'
        ex[s] = dict(corpus=corpus, ts=ts, src=src, adv=adv, tri_idx=ti,
                     b_is_lo=(b == lo))
        rep['splits'][s] = {'n_triples': int(len(ts)), 'n_adversarial': int(adv.sum()),
                            'n_examples': int(corpus.n_examples)}

    # ---------------- (e) sanity checks, run FIRST: a failure stops the task ----------
    sanity = {}
    for s in SPLITS:
        c, ts, adv = ex[s]['corpus'], ex[s]['ts'], ex[s]['adv']
        with np.errstate(divide='ignore', invalid='ignore'):
            hav = np.log(c.gc_km)
        sanity[s] = {
            'haversine_adversarial': triplet_accuracy(hav, ts, adv),
            'haversine_overall': triplet_accuracy(hav, ts),
            'graph_oracle_adversarial': triplet_accuracy(c.log_dist.astype(np.float64), ts, adv),
            'graph_oracle_overall': triplet_accuracy(c.log_dist.astype(np.float64), ts)}
    for s in SPLITS:
        sanity[s]['negated_haversine_adversarial'] = 1.0 - sanity[s]['haversine_adversarial']
    rep['sanity'] = sanity
    rep['adversarial_subset_degeneracy'] = (
        'An adversarial triple is DEFINED as one where the straight-line ordering '
        'disagrees with the travel ordering. Straight-line distance is itself set-blind, '
        'so NEGATED haversine -- also set-blind -- scores 1.000 on the adversarial subset '
        'by construction. No non-vacuous upper bound over ALL set-blind methods therefore '
        'exists on the adversarial-only metric; the meaningful quantity is what a '
        'set-blind method FIT TO THE TRAINING DISTRIBUTION, without sight of the exam\'s '
        'construction, achieves. That is what `bound` and `pair_mean` report. The '
        'overall-exam columns carry no such degeneracy and are reported beside them.')
    bad = [s for s in SPLITS
           if not (sanity[s]['haversine_adversarial'] < 0.005
                   and sanity[s]['graph_oracle_adversarial'] > 0.9995)]
    rep['sanity_pass'] = not bad
    print('--- (e) sanity ---')
    for s in SPLITS:
        print(f'  {s}: haversine adv {sanity[s]["haversine_adversarial"]:.6f} '
              f'(must be ~0)   graph oracle adv '
              f'{sanity[s]["graph_oracle_adversarial"]:.6f} (must be 1)')
    if bad:
        print(f'  SANITY FAILED on {bad} -- pipeline bug, task stops here')
        Path(a.out).write_text(json.dumps(rep, indent=2)); return 2

    # ---------------- (c) the model, all seeds ---------------------------------------
    preds = {}
    models = {}
    for run in a.model_runs:
        rd = RUNS/run
        if not (rd/'summary.json').exists():
            print(f'  skip {run}: no summary.json'); continue
        sm = json.loads((rd/'summary.json').read_text())
        ck = rd/'ckpt_final.pt'
        models[run] = {'summary_adv': {s: sm[s]['adversarial_triplet_acc'] for s in SPLITS
                                       if s in sm},
                       'summary_overall': {s: sm[s]['overall_triplet_acc'] for s in SPLITS
                                           if s in sm},
                       'ckpt_sha16': sha_file(ck) if ck.exists() else None,
                       'steps': sm.get('steps')}
        preds[run] = _predict(rd, ex, V, a.device)
    rep['model'] = models
    print('--- (c) model (t39_d64, the frozen baseline) ---')
    for run in models:
        print(f'  {run}: ' + '  '.join(
            f'{s} {models[run]["summary_adv"].get(s, float("nan")):.4f}' for s in SPLITS))

    # ---------------- (a),(b),(d),(f) at every sample size ---------------------------
    for lvl in a.levels:
        tot, prov = merge(lvl)
        if tot is None:
            print(f'--- level {lvl:,}/shard: no shards, skipped ---'); continue
        N = prov['total_examples']
        print(f'\n--- sample {N:,} training examples '
              f'({prov["n_shards"]} shards x {lvl:,}) ---')
        entry = {'provenance': prov, 'total_examples': N, 'bound': {}, 'pair_mean': {},
                 'label_variance': _variance(tot), 'detour': _detour(tot)}
        n_lo, n_tot = tot['n_lo'], tot['n_tot']
        pm = np.where(tot['p_n'] > 0, tot['p_sy']/np.maximum(1, tot['p_n']), np.nan)
        gmean = float(tot['p_sy'].sum()/max(1, tot['p_n'].sum()))

        for s in SPLITS:
            E = ex[s]; ts, adv, ti = E['ts'], E['adv'], E['tri_idx']
            nt = n_tot[ti]; nl = n_lo[ti]
            # (a) majority bound
            entry['bound'][s] = {}
            for T in a.T:
              for scope, base in (('adversarial', adv),
                                  ('overall', np.ones(len(ts), bool))):
                cov = base & (nt >= T)
                key = f'T{T}' if scope == 'adversarial' else f'T{T}_overall'
                if not cov.any():
                    entry['bound'][s][key] = {'covered': 0}; continue
                lo_closer = 2*nl[cov] > nt[cov]
                tie = 2*nl[cov] == nt[cov]
                predlab = np.where(lo_closer == E['b_is_lo'][cov], 0, 1)
                corr = (predlab == ts.label[cov]).astype(float)
                corr[tie] = 0.5
                p_maj = float(corr.mean())
                d = {'recurrence_threshold_T': T, 'scope': scope,
                     'population': int(base.sum()),
                     'covered': int(cov.sum()),
                     'coverage_frac': float(cov.sum()/base.sum()),
                     'tie_rate': float(tie.mean()),
                     'median_observations': float(np.median(nt[cov])),
                     'bound_acc_on_covered': p_maj,
                     # A set-blind method is a scalar per pair; NEGATING it reverses every
                     # ordering at once, so the majority rule's complement is itself a
                     # realisable set-blind method. On a subset SELECTED for disagreeing
                     # with the generic ordering the complement can be the better of the
                     # two, and quoting only the majority would understate what a
                     # set-blind adversary can reach. Reported alongside, never instead.
                     'selection_aware_ceiling': float(max(p_maj, 1.0 - p_maj))}
                # the model on the IDENTICAL subset -- comparing a bound scored on
                # covered triples against a model scored on all of them compares two
                # different exams (§ baselines.covered_mask).
                for run in preds:
                    d[f'model_{run}_on_covered'] = triplet_accuracy(preds[run][s], ts, cov)
                d['pairmean_on_covered'] = None   # filled below
                entry['bound'][s][key] = d
            # (b) pair-mean lookup, scored on the whole adversarial exam
            P = _pairmean_pred(E, pm, pair_key, V, gmean)
            covp = _pairmean_cov(E, tot['p_n'], pair_key, V)
            entry['pair_mean'][s] = {
                'acc_adversarial_all': triplet_accuracy(P, ts, adv),
                'acc_overall_all': triplet_accuracy(P, ts),
                'pair_coverage_frac': float(covp.mean()),
                'acc_adversarial_both_pairs_seen':
                    triplet_accuracy(P, ts, adv & covp),
                'n_adversarial_both_pairs_seen': int((adv & covp).sum())}
            for run in preds:
                entry['pair_mean'][s][f'model_{run}_on_both_pairs_seen'] = \
                    triplet_accuracy(preds[run][s], ts, adv & covp)
            for T in a.T:
                for key, base in ((f'T{T}', adv),
                                  (f'T{T}_overall', np.ones(len(ts), bool))):
                    dd = entry['bound'][s].get(key)
                    if dd and dd.get('covered'):
                        dd['pairmean_on_covered'] = triplet_accuracy(
                            P, ts, base & (nt >= T))
            print(f'  {s}: pair-mean adv {entry["pair_mean"][s]["acc_adversarial_all"]:.4f} '
                  f'/ overall {entry["pair_mean"][s]["acc_overall_all"]:.4f} '
                  f'(pair coverage {covp.mean():.3f})')
            print('       adv  ' + '  '.join(
                f'T{T} {entry["bound"][s][f"T{T}"].get("bound_acc_on_covered", float("nan")):.4f}'
                f'@{entry["bound"][s][f"T{T}"].get("coverage_frac", 0):.3f}' for T in a.T))
            print('       all  ' + '  '.join(
                f'T{T} {entry["bound"][s][f"T{T}_overall"].get("bound_acc_on_covered", float("nan")):.4f}'
                f'@{entry["bound"][s][f"T{T}_overall"].get("coverage_frac", 0):.3f}' for T in a.T))
        rep['levels'][str(lvl)] = entry

    write_json_guarded(Path(a.out), rep)
    print(f'\n-> {a.out}')
    return 0


def _predict(rd: Path, ex: dict, V: int, device: str) -> dict:
    import torch
    from swm.model import ModelConfig, SetTransformer
    from swm.train import predict_corpus
    cfg = json.loads((rd/'config.json').read_text())
    m = SetTransformer(ModelConfig(**cfg['model']))
    d = torch.load(rd/'ckpt_final.pt', map_location='cpu', weights_only=False)
    m.load_state_dict(d.get('model', d)); m.to(device).eval()
    return {s: predict_corpus(m, ex[s]['corpus'], cfg['y_mean'], cfg['y_std'], device)
            for s in ex}


def _pairmean_pred(E, pm, pair_key, V, gmean):
    c = E['corpus']
    out = np.full(c.city_ids.shape, gmean, dtype=np.float64)
    ii, jj = np.nonzero(c.city_ids >= 0)
    keys = E['src'][ii].astype(np.int64)*V + c.city_ids[ii, jj].astype(np.int64)
    idx = np.clip(np.searchsorted(pair_key, keys), 0, len(pair_key)-1)
    hit = (pair_key[idx] == keys) & np.isfinite(pm[idx])
    out[ii[hit], jj[hit]] = pm[idx[hit]]
    return out


def _pairmean_cov(E, p_n, pair_key, V):
    """Triples where BOTH queried pairs were observed at least once in the sample."""
    c, ts = E['corpus'], E['ts']
    def seen(pos):
        keys = E['src'][ts.example].astype(np.int64)*V + \
               c.city_ids[ts.example, pos].astype(np.int64)
        idx = np.clip(np.searchsorted(pair_key, keys), 0, len(pair_key)-1)
        return (pair_key[idx] == keys) & (p_n[idx] > 0)
    return seen(ts.b) & seen(ts.c)


def _variance(tot):
    """(f) within-pair label variance, on pairs observed >= 10 times (§22 convention)."""
    n, sy, sy2 = tot['p_n'], tot['p_sy'], tot['p_sy2']
    out = {}
    for thr in (2, 5, 10, 30):
        m = n >= thr
        if not m.any():
            out[f'n_ge_{thr}'] = {'pairs': 0}; continue
        var = np.maximum(0.0, sy2[m]/n[m] - (sy[m]/n[m])**2) * (n[m]/(n[m]-1))
        sd = np.sqrt(var)
        out[f'n_ge_{thr}'] = {'pairs': int(m.sum()),
                              'mean_within_pair_sd_log': float(sd.mean()),
                              'median_within_pair_sd_log': float(np.median(sd)),
                              'between_pair_sd_of_means': float(np.std(sy[m]/n[m])),
                              'mean_observations': float(n[m].mean())}
    return out


def _detour(tot):
    """(f) detour-ratio distribution on the training stream (§3.4)."""
    h = tot['det_hist'].astype(np.float64); nn = float(tot['det_n'][0])
    if nn <= 0:
        return {'n': 0}
    centres = 1.0 + (np.arange(400) + 0.5)/100.0
    cum = np.cumsum(h)/h.sum()
    q = {f'p{int(p*100)}': float(centres[np.searchsorted(cum, p)])
         for p in (0.05, 0.25, 0.5, 0.75, 0.95, 0.99)}
    return {'n': int(nn), 'mean_detour_ratio': float(tot['det_sum'][0]/nn),
            'quantiles_binned_0.01': q,
            'frac_ratio_gt_1.3': float(1.0 - cum[29]),
            'frac_ratio_le_1.05': float(cum[4])}


if __name__ == '__main__':
    sys.exit(main())
