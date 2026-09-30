#!/usr/bin/env python3
"""
Task 65 -- one table per block, the Block A figure, and the pre-registered verdicts,
computed from artifacts only (never check_runs.py).

  Block B  runs/sep29/t65_probe/<subject>.json            (standard-split probes)
  Block A  runs/sep29/t65_probe/A2_s<k>_step<n>.json + runs/sep29/t65_pairwise/A2_*.json
  Block C  runs/sep29/t65_armscore_*.json  (+ the two seed-0 reproductions, *_SMOKE_*)
  Block D  runs/sep18/t63_blockA_*.json  (+ runs/sep29/t65_pairwise/*)
  Block E  runs/*/summary.json, runs/t50_S240_transformer_seed0/history.json

    python3 scripts/t65_report.py
"""
from __future__ import annotations

import hashlib, json, sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path('/bigtemp/rnx2bc/spatial-wm')
RUNS = ROOT / 'runs'
S29 = RUNS / 'sep29'
PROBE, PAIR = S29 / 't65_probe', S29 / 't65_pairwise'
STEPS = (0, 250, 500, 1000, 2000, 5000, 10000, 15000, 20000, 25000, 30000, 40000, 50000, 60000)
FLOOR = {'seenwin': 0.6572, 'heldwin': 0.6632}
MARGIN = 0.010                      # E1 equivalence margin, +-1.0 accuracy point


def jload(p):
    return json.loads(Path(p).read_text())


def welch(a, b, alpha=0.05):
    """mean(a) - mean(b), Welch-Satterthwaite CI."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = np.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    d = a.mean() - b.mean()
    t = stats.t.ppf(1 - alpha / 2, df)
    p = 2 * stats.t.sf(abs(d / se), df)
    return {'diff': d, 'se': se, 'df': df, 'ci95': [d - t * se, d + t * se], 'p': p}


def tost(a, b, margin):
    """Two one-sided Welch tests against +-margin; equivalence iff max(p) < 0.05,
    equivalently the 90% CI lies inside (-margin, +margin)."""
    w = welch(a, b, alpha=0.10)
    d, se, df = w['diff'], w['se'], w['df']
    p_lo = stats.t.sf((d + margin) / se, df)      # H0: diff <= -margin
    p_hi = stats.t.cdf((d - margin) / se, df)     # H0: diff >= +margin
    return {'diff': d, 'ci90': w['ci95'], 'df': df, 'p_lower': p_lo, 'p_upper': p_hi,
            'p_tost': max(p_lo, p_hi), 'equivalent': bool(max(p_lo, p_hi) < 0.05),
            'margin': margin}


def acc(run, split='seenwin'):
    return jload(RUNS / run / 'summary.json')[split]['adversarial_triplet_acc']


# ---------------------------------------------------------------- Block B
BLOCKB = ['model_seed0', 'model_seed1', 'model_seed2', 'null_seed0', 'T1_trained',
          'T3k50_trained', 'NLPINb_trained', 'T6frozen_trained', 'T6perm_trained',
          'untrained', 'A2_s0_step60000', 'A2_s1_step60000', 'A2_s2_step60000',
          'T1_global_synthetic', 'T3_charts_synthetic', 'random_rows',
          'shuffled_rows_model_seed0']


def probe_row(name):
    p = PROBE / f'{name}.json'
    if not p.exists():
        return None
    r = jload(p)
    s = r['summary']
    row = {'subject': name, 'trained_on': r['trained_on'], 'evaluated_on': r['evaluated_on'],
           'sha16': r['table_sha16_f32']}
    for rd in ('linear', 'mlp'):
        a = s[rd]
        row[rd] = {k: a[k] for k in a if k != 'in_sample'}
        row[rd]['in_sample_r2'] = a['in_sample']['r2']
        row[rd]['in_sample_km'] = a['in_sample']['median_km']
        row[rd]['in_sample_void'] = a['in_sample']['void']
    row['mlp_47i_in_sample'] = s.get('mlp_47i_recipe_in_sample')
    row['void_cells'] = [(c['reader'], c['split_seed'], c['void_reasons'])
                         for c in r['cells'] if c['void']]
    row['nearest_train_km'] = r['split']['median_nearest_training_city_km']
    return row


def source_aliases():
    """FROZEN-OWN / TRANSPLANT source tables are the model / null tables byte for byte;
    assert it rather than score them twice."""
    import torch
    out = {}
    for k in (0, 1, 2):
        W = torch.load(RUNS / f't39_d64_transformer_seed{k}' / 'ckpt_final.pt', map_location='cpu',
                       weights_only=False)['model']['embed.weight'].float().numpy()
        out[f'FROZEN-OWN-s{k} source'] = ('model_seed%d' % k,
                                          hashlib.sha256(np.ascontiguousarray(W, np.float32).tobytes()).hexdigest()[:16])
    N = np.load(RUNS / 't39_d64_pairmlp_seed0' / 'embedding_table.npy').astype(np.float32)
    out['TRANSPLANT-s0/1/2 source'] = ('null_seed0', hashlib.sha256(N.tobytes()).hexdigest()[:16])
    return out


# ---------------------------------------------------------------- Block A
def a2_curves():
    cur = {}
    for k in (0, 1, 2):
        for t in STEPS:
            n = f'A2_s{k}_step{t}'
            pr = PROBE / f'{n}.json'
            pw = PAIR / f'{n}.json'
            c = {}
            if pr.exists():
                s = jload(pr)['summary']
                for rd in ('linear', 'mlp'):
                    c[rd] = {'r2': s[rd]['heldout_r2_mean'], 'r2_sd': s[rd]['heldout_r2_sd'],
                             'km': s[rd]['heldout_median_km_mean'],
                             'train_r2': s[rd]['train_r2_mean'], 'n_void': s[rd]['n_void']}
            if pw.exists():
                w = jload(pw)['bilinear']
                c['pair'] = {'pair_r2': w['pair_holdout']['r2'], 'city_r2': w['city_holdout']['r2'],
                             'fit_r2': w['fit']['fit_r2'], 'alpha': w['fit']['alpha']}
            c['encode'] = encode_r2(k, t)
            cur[(k, t)] = c
    return cur


_X = None


def encode_r2(k, t):
    """§58·4's statistic, recomputed: R^2 of ONE global linear map true-xyz -> table,
    pooled over all 64 dims (t62_a2_backfill.lin_r2) = the frame's SHARE of table
    variance. Reported beside the decoding direction (table -> xyz) because the two
    come apart: the share falls when off-frame variance grows, even if the frame stays."""
    global _X
    sys.path.insert(0, str(ROOT / 'scripts')); sys.path.insert(0, str(ROOT / 'src'))
    import t65_probe as P
    from swm import frames as F
    if _X is None:
        _X = F.unit_rms(P.world())[0]
    E = P.load_subject(f'A2_s{k}_step{t}')[0]
    Z = np.hstack([_X, np.ones((len(_X), 1))])
    W, *_ = np.linalg.lstsq(Z, E, rcond=None)
    fit = Z @ W
    return {'r2': float(1 - ((E - fit) ** 2).sum() / ((E - E.mean(0)) ** 2).sum()),
            'frame_var': float(((fit - fit.mean(0)) ** 2).sum() / len(E)),
            'offframe_var': float(((E - fit) ** 2).sum() / len(E))}


def pairwise_ref(name):
    p = RUNS / 'sep18' / f't63_blockA_{name}.json'
    if not p.exists():
        return None
    b = jload(p)['readers']['bilinear']
    return {'pair_r2': b['pair_holdout']['r2'], 'city_r2': b['city_holdout']['r2'],
            'fit_r2': b['fit']['fit_r2'], 'alpha': b['fit']['alpha']}


def figure(cur, refs, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    C = {'linear': '#2a78d6', 'mlp': '#eb6834', 'pair': '#1baf7a'}
    ink, muted = '#0b0b0b', '#52514e'
    x = np.array([t if t > 0 else 100 for t in STEPS], float)   # step 0 plotted at 100 on log x

    def band(ax, key, sub, color, label):
        Y = np.array([[cur[(k, t)].get(key, {}).get(sub, np.nan) for t in STEPS] for k in (0, 1, 2)])
        m = np.nanmean(Y, 0)
        ax.fill_between(x, np.nanmin(Y, 0), np.nanmax(Y, 0), color=color, alpha=0.18, lw=0)
        ax.plot(x, m, color=color, lw=2, marker='o', ms=4, label=label)
        return m

    fig, axs = plt.subplots(1, 3, figsize=(16, 5.0), constrained_layout=True)
    ax = axs[0]
    band(ax, 'linear', 'r2', C['linear'], 'linear (ridge)')
    band(ax, 'mlp', 'r2', C['mlp'], 'MLP (256 ReLU)')
    Y = np.array([[cur[(k, t)]['encode']['r2'] for t in STEPS] for k in (0, 1, 2)])
    ax.fill_between(x, Y.min(0), Y.max(0), color=muted, alpha=0.15, lw=0)
    ax.plot(x, Y.mean(0), color=muted, lw=1.5, ls='--', marker='s', ms=3,
            label='§58·4 statistic: share of table\nvariance on xyz (NOT decodability)')
    ax.set_ylabel('R²  (decoding: held-out, random 80/20 cities)', color=ink)
    ax.set_title('a · position readability of the A2 table', color=ink, loc='left', fontsize=11)
    ax.set_ylim(-0.05, 1.02)
    ax = axs[1]
    band(ax, 'mlp', 'km', C['mlp'], 'A2, MLP')
    band(ax, 'linear', 'km', C['linear'], 'A2, linear')
    for nm, lab, ls in (('T1_trained', 'T1 trained', ':'), ('T3k50_trained', 'T3-50 trained', '--'),
                        ('model_mean', 'model (3 seeds)', '-.')):
        v = refs['km'].get(nm)
        if v is not None:
            ax.axhline(v, color=muted, lw=1, ls=ls)
            ax.text(x[-1], v, f' {lab}, MLP', va='center', ha='left', fontsize=8, color=muted)
    ax.set_yscale('log')
    ax.set_ylabel('median great-circle error, km (held-out)', color=ink)
    ax.set_title('b · the same, in kilometres', color=ink, loc='left', fontsize=11)
    ax = axs[2]
    band(ax, 'pair', 'city_r2', C['pair'], 'A2, city-holdout')
    band(ax, 'pair', 'pair_r2', '#4a3aa7', 'A2, pair-holdout')
    for nm, lab, ls in (('T1_trained', 'T1 trained', ':'), ('NLPINb_trained', 'NLPIN-b', '--'),
                        ('model_mean', 'model (3 seeds)', '-.'), ('T6frozen_trained', 'T6-frozen', (0, (1, 3)))):
        v = refs['pair'].get(nm)
        if v is not None:
            ax.axhline(v, color=muted, lw=1, ls=ls)
            ax.text(x[-1], v, f' {lab}', va='bottom' if nm == 'NLPINb_trained' else
                    ('top' if nm == 'T1_trained' else 'center'), ha='left', fontsize=8, color=muted)
    ax.set_ylabel('pairwise readout R² (log travel)', color=ink)
    ax.set_title('c · Task 63 pairwise readout', color=ink, loc='left', fontsize=11)
    ax.set_ylim(-0.05, 0.9)
    for ax in axs:
        ax.set_xscale('log')
        ax.set_xlabel('training step (step 0 drawn at 100)', color=ink)
        ax.grid(True, which='major', color='#e6e5e0', lw=0.6)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
        ax.legend(frameon=False, fontsize=8, loc='lower left' if ax is not axs[2] else 'center right')
    fig.suptitle('Task 65 Block A — A2 (prior-injected table, 3 seeds; line = mean, band = seed range)',
                 color=ink, fontsize=12, x=0.01, ha='left')
    fig.savefig(path, dpi=150)


# ---------------------------------------------------------------- Block C
def armscore(run):
    for p in (S29 / f't65_armscore_{run}.json',
              S29 / {'t64_frozenown_transformer_seed0': 't65_armscore_SMOKE_t64_frozenown_s0.json',
                     't62_transplant_transformer_seed0': 't65_armscore_SMOKE_t62_transplant_s0.json'}.get(run, 'x')):
        if p.exists():
            return jload(p)['arm']
    return None


def main() -> int:
    rep = {'task': 65}
    # ---- B
    rows = {n: probe_row(n) for n in BLOCKB}
    rep['blockB'] = rows
    rep['blockB_source_aliases'] = source_aliases()
    for n, r in rows.items():
        if r and n.startswith(('model', 'null')):
            pass
    print('\n=== BLOCK B: standard random 80/20 city split, 5 split seeds (held-out mean ± sd) ===')
    print(f"{'subject':28s} {'LIN R2':>15s} {'rho':>6s} {'km':>6s} {'trR2':>6s} | {'MLP R2':>15s} {'rho':>6s} {'km':>6s} {'trR2':>6s} | in-sample lin/MLP/47i")
    for n, r in rows.items():
        if r is None:
            print(f'{n:28s} (not yet)'); continue
        L, M = r['linear'], r['mlp']
        print(f"{n:28s} {L['heldout_r2_mean']:+.4f}±{L['heldout_r2_sd']:.4f} {L['heldout_spearman_mean']:6.3f} "
              f"{L['heldout_median_km_mean']:6.0f} {L['train_r2_mean']:+.3f} | "
              f"{M['heldout_r2_mean']:+.4f}±{M['heldout_r2_sd']:.4f} {M['heldout_spearman_mean']:6.3f} "
              f"{M['heldout_median_km_mean']:6.0f} {M['train_r2_mean']:+.3f} | "
              f"{L['in_sample_r2']:+.3f}/{M['in_sample_r2']:+.3f}/"
              f"{(r['mlp_47i_in_sample'] or {}).get('r2', float('nan')):+.3f} "
              f"({(r['mlp_47i_in_sample'] or {}).get('median_km', float('nan')):.0f} km)"
              f"  void={len(r['void_cells'])}")
    # model mean rows
    ms = [rows[f'model_seed{k}'] for k in range(3) if rows.get(f'model_seed{k}')]
    refs = {'km': {}, 'pair': {}}
    if len(ms) == 3:
        for rd in ('linear', 'mlp'):
            v = [m[rd]['heldout_r2_mean'] for m in ms]; km = [m[rd]['heldout_median_km_mean'] for m in ms]
            rep.setdefault('model_mean', {})[rd] = {'r2': float(np.mean(v)), 'r2_seed_sd': float(np.std(v, ddof=1)),
                                                    'km': float(np.mean(km)), 'km_seed_sd': float(np.std(km, ddof=1))}
        print(f"model 3-seed mean: LIN {rep['model_mean']['linear']['r2']:+.4f} (seed sd {rep['model_mean']['linear']['r2_seed_sd']:.4f}) "
              f"{rep['model_mean']['linear']['km']:.0f} km | MLP {rep['model_mean']['mlp']['r2']:+.4f} "
              f"(seed sd {rep['model_mean']['mlp']['r2_seed_sd']:.4f}) {rep['model_mean']['mlp']['km']:.0f} ± {rep['model_mean']['mlp']['km_seed_sd']:.0f} km")
        refs['km']['model_mean'] = rep['model_mean']['mlp']['km']
    for nm in ('T1_trained', 'T3k50_trained'):
        if rows.get(nm):
            refs['km'][nm] = rows[nm]['mlp']['heldout_median_km_mean']
    print('source aliases (sha16 of float32 bytes):', rep['blockB_source_aliases'])
    for lab, (subj, sh) in rep['blockB_source_aliases'].items():
        if rows.get(subj):
            assert rows[subj]['sha16'] == sh, (lab, subj)
    # ---- D
    print('\n=== BLOCK D: pairwise readout (bilinear, Task 63 split seed 63) ===')
    d = {}
    for nm in ('pairmlp_null', 'model_seed0', 'model_seed1', 'model_seed2', 'T1_trained',
               'NLPINb_trained', 'T3k50_trained', 'T6frozen_trained', 'T6perm_trained', 'untrained'):
        d[nm] = pairwise_ref(nm)
        if d[nm]:
            print(f"  {nm:18s} pair {d[nm]['pair_r2']:+.4f} city {d[nm]['city_r2']:+.4f} fit {d[nm]['fit_r2']:+.4f} alpha {d[nm]['alpha']:g}")
    rep['blockD'] = d
    mm = [d[f'model_seed{k}']['pair_r2'] for k in range(3)]
    refs['pair'] = {'T1_trained': d['T1_trained']['pair_r2'], 'NLPINb_trained': d['NLPINb_trained']['pair_r2'],
                    'T6frozen_trained': d['T6frozen_trained']['pair_r2'], 'model_mean': float(np.mean(mm))}
    rep['blockD_model_pair_mean_sd'] = [float(np.mean(mm)), float(np.std(mm, ddof=1))]
    # ---- A
    cur = a2_curves()
    rep['blockA'] = {f's{k}_step{t}': v for (k, t), v in cur.items()}
    print('\n=== BLOCK A: A2 tables (3 seeds, mean [min, max]) ===')
    print(f"{'step':>6s} | {'ENCODE(58.4)':>22s} | {'LIN R2':>22s} | {'MLP R2':>22s} | {'MLP km':>18s} | {'pair R2':>22s} | {'city R2':>22s}")
    agg = {}
    for t in STEPS:
        def g(key, sub):
            v = np.array([cur[(k, t)].get(key, {}).get(sub, np.nan) for k in (0, 1, 2)])
            return v
        cells = {}
        line = f'{t:6d} |'
        for key, sub, fmt in (('encode', 'r2', '+.3f'), ('linear', 'r2', '+.3f'), ('mlp', 'r2', '+.3f'), ('mlp', 'km', '.0f'),
                              ('pair', 'pair_r2', '+.3f'), ('pair', 'city_r2', '+.3f')):
            v = g(key, sub)
            cells[f'{key}_{sub}'] = [float(x) for x in v]
            if np.all(np.isnan(v)):
                line += f" {'-':>22s} |"
            else:
                line += f" {np.nanmean(v):{fmt}} [{np.nanmin(v):{fmt}},{np.nanmax(v):{fmt}}] |"
        agg[t] = cells
        print(line)
    rep['blockA_agg'] = agg
    if all(cur[(k, 60000)] for k in (0, 1, 2)) and refs['km']:
        figure(cur, refs, S29 / 't65_blockA.png')
        print('figure ->', S29 / 't65_blockA.png')
    # A verdict inputs
    try:
        f = lambda t, key, sub: float(np.mean([cur[(k, t)][key][sub] for k in (0, 1, 2)]))
        lin0, lin60 = f(0, 'linear', 'r2'), f(60000, 'linear', 'r2')
        km0, km60 = f(0, 'mlp', 'km'), f(60000, 'mlp', 'km')
        pr0, pr60 = f(0, 'pair', 'pair_r2'), f(60000, 'pair', 'pair_r2')
        T1km, T3km, Mkm = refs['km']['T1_trained'], refs['km']['T3k50_trained'], refs['km']['model_mean']
        rep['blockA_verdict_inputs'] = {
            'linear_r2_step0': lin0, 'linear_r2_step60k': lin60,
            'linear_fall_frac': (lin0 - lin60) / lin0,
            'mlp_km_step0': km0, 'mlp_km_step60k': km60,
            'mlp_km_refs': {'T1_trained': T1km, 'T3k50_trained': T3km, 'model_mean': Mkm},
            'mlp_km_retained_frac': (Mkm - km60) / (Mkm - km0) if Mkm != km0 else None,
            'pair_r2_step0': pr0, 'pair_r2_step60k': pr60,
            'pair_refs': refs['pair'],
            'pair_retained_frac': (pr60 - refs['pair']['model_mean']) / (pr0 - refs['pair']['model_mean'])}
        print('\nBlock A verdict inputs:', json.dumps(rep['blockA_verdict_inputs'], indent=1))
    except (KeyError, TypeError) as e:
        print('Block A verdict inputs incomplete:', e)
    # ---- C
    print('\n=== BLOCK C: downstream seeds (trained-on: fresh draws from the 8,569 training centres; '
          'evaluated-on: frozen t28 exam) ===')
    arms = {'TRANSPLANT': ['t62_transplant_transformer_seed0', 't65_transplant_transformer_seed1',
                           't65_transplant_transformer_seed2'],
            'FROZEN-OWN': ['t64_frozenown_transformer_seed0', 't65_frozenown_transformer_seed1',
                           't65_frozenown_transformer_seed2']}
    C = {}
    for arm, runs in arms.items():
        C[arm] = {}
        for r in runs:
            a = armscore(r)
            C[arm][r] = None if a is None else {
                'seenwin': a['seenwin']['adversarial_acc'], 'heldwin': a['heldwin']['adversarial_acc'],
                'freeze_ok': a.get('freeze', {}).get('frozen_to_float32_precision'),
                'src_match': a.get('freeze', {}).get('matches_source_checkpoint_f32'),
                'not_accum': a.get('freeze', {}).get('residual_not_accumulating'),
                'grad100': a.get('grad_norm_mean_at_step100'),
                'body_nonzero': a.get('gradients', {}).get('body_grad_nonzero_throughout'),
                'step': a.get('step')}
            print(f'  {arm:10s} {r:36s} {C[arm][r]}')
    rep['blockC'] = C
    done = all(v is not None for arm in C.values() for v in arm.values())
    if done:
        for split in ('seenwin', 'heldwin'):
            tp = [v[split] for v in C['TRANSPLANT'].values()]
            fo = [v[split] for v in C['FROZEN-OWN'].values()]
            w = welch(fo, tp)
            fl = FLOOR[split]
            share = [(x - fl) / (np.mean(fo) - fl) for x in tp]
            rep.setdefault('blockC_stats', {})[split] = {
                'transplant': tp, 'transplant_mean': float(np.mean(tp)), 'transplant_sd': float(np.std(tp, ddof=1)),
                'frozenown': fo, 'frozenown_mean': float(np.mean(fo)), 'frozenown_sd': float(np.std(fo, ddof=1)),
                'gap_welch': w, 'ci_excludes_zero': bool(w['ci95'][0] > 0 or w['ci95'][1] < 0),
                'normalized_accuracy_gain_transplant': float((np.mean(tp) - fl) / (np.mean(fo) - fl)),
                'normalized_accuracy_gain_per_seed': share, 'floor': fl}
            print(f"  {split}: TRANSPLANT {np.mean(tp):.4f}±{np.std(tp, ddof=1):.4f}  FROZEN-OWN {np.mean(fo):.4f}±{np.std(fo, ddof=1):.4f}  "
                  f"gap {w['diff']*100:+.2f} pts, 95% CI [{w['ci95'][0]*100:+.2f}, {w['ci95'][1]*100:+.2f}] (Welch df {w['df']:.2f}, p {w['p']:.2g})  "
                  f"normalized accuracy gain {(np.mean(tp)-fl)/(np.mean(fo)-fl):.1%}")
    # ---- head start (C) and E
    base = [f't39_d64_transformer_seed{k}' for k in range(3)]
    h = jload(RUNS / 't50_S240_transformer_seed0' / 'history.json')
    h = h if isinstance(h, list) else h['history']
    s240 = {r['step']: (r['seenwin_adv_triplet'], r['heldwin_adv_triplet'], r['lr']) for r in h
            if 'seenwin_adv_triplet' in r and r['step'] in (60000, 120000, 240000)}
    s120 = [f't50_S_transformer_seed{k}' for k in range(3)]
    rep['head_start'] = {
        'S240_60k': s240[60000], 'S240_120k': s240[120000],
        'S240_gain_60k_to_120k_seenwin': s240[120000][0] - s240[60000][0],
        'S240_gain_60k_to_120k_heldwin': s240[120000][1] - s240[60000][1],
        'S120_annealed_3seeds_seenwin': [acc(r) for r in s120],
        'S120_annealed_3seeds_heldwin': [acc(r, 'heldwin') for r in s120],
        'annealed_120k_minus_annealed_60k': {sp: welch([acc(r, sp) for r in s120], [acc(r, sp) for r in base])
                                             for sp in ('seenwin', 'heldwin')},
    }
    if done:
        for sp in ('seenwin', 'heldwin'):
            fo = rep['blockC_stats'][sp]['frozenown']
            rep['head_start'][f'freezing_bonus_3seed_{sp}'] = welch(fo, [acc(r, sp) for r in base])
    print('\n=== head start ===')
    print(json.dumps(rep['head_start'], indent=1, default=float))
    # E1
    a2 = [f't45pi_transformer_seed{k}' for k in range(3)]
    pin = [f't46sp_transformer_seed{k}' for k in range(3)]
    E = {}
    for sp in ('seenwin', 'heldwin'):
        A, B, P = [acc(r, sp) for r in a2], [acc(r, sp) for r in base], [acc(r, sp) for r in pin]
        E[sp] = {'A2': A, 'baseline': B, 'pinned_T1': P,
                 'A2_minus_baseline_welch95': welch(A, B), 'A2_tost_1pt': tost(A, B, MARGIN),
                 'pinned_minus_baseline_welch95': welch(P, B)}
    rep['E1_E2'] = E
    print('\n=== E1 / E2 ===')
    for sp in ('seenwin', 'heldwin'):
        e = E[sp]
        w, t = e['A2_minus_baseline_welch95'], e['A2_tost_1pt']
        print(f"  {sp}: A2 {np.mean(e['A2']):.4f}±{np.std(e['A2'], ddof=1):.4f} {e['A2']}  baseline {np.mean(e['baseline']):.4f}±{np.std(e['baseline'], ddof=1):.4f}  "
              f"pinned-T1 {np.mean(e['pinned_T1']):.4f}±{np.std(e['pinned_T1'], ddof=1):.4f} {e['pinned_T1']}")
        print(f"     A2-baseline {w['diff']*100:+.2f} pts 95% CI [{w['ci95'][0]*100:+.2f}, {w['ci95'][1]*100:+.2f}] df {w['df']:.2f}; "
              f"TOST ±1.0: 90% CI [{t['ci90'][0]*100:+.2f}, {t['ci90'][1]*100:+.2f}] p_tost {t['p_tost']:.3f} equivalent={t['equivalent']}")
        pw = e['pinned_minus_baseline_welch95']
        print(f"     pinned-baseline {pw['diff']*100:+.2f} pts 95% CI [{pw['ci95'][0]*100:+.2f}, {pw['ci95'][1]*100:+.2f}]")
    # E3
    E3 = {}
    for sp in ('seenwin', 'heldwin'):
        ss = [jload(RUNS / r / 'summary.json')[sp] for r in base]
        E3[sp] = {k: [s[k] for s in ss] for k in ('log_mae', 'km_mae', 'spearman_mean', 'overall_triplet_acc',
                                                  'adversarial_triplet_acc')}
    rep['E3'] = E3
    print('\n=== E3 (baseline 3 seeds) ===')
    for sp, v in E3.items():
        print('  ', sp, {k: (round(float(np.mean(x)), 4), round(float(np.std(x, ddof=1)), 4)) for k, x in v.items()})
    (S29 / 't65_report.json').write_text(json.dumps(rep, indent=1, default=float))
    print('\n->', S29 / 't65_report.json')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
