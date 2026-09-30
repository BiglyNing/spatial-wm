#!/usr/bin/env python3
"""
Task 50 report -- the scaling curve, with accuracy and registration on the same axis.

Reads ONLY artifacts (§7): per-(arm, step) `t50_score_XXXXXX.json`, the A2 coherence
sweep, the Stage 1 set-blind artifact, the Stage 2 pilot, and each arm's manifest for
host / stall / wall-clock. Coherence is read as an INPUT here and its slope computed in
this file, never merged in afterwards -- §45f: a derived artifact assembled by a merge
its own producer does not read is stale the moment the producer runs again.

The quantity to lead with is the GAP against d=64's floor, `trained - max(T6, untrained)`,
because d_embed is held at 64 in every arm and the baseline reference -2.181 +/- 0.503 is
that gap. Raw is carried beside it (§45c: the floor moves 0.033 across a 16x range of
width, so raw and gap carry the same information here, but the gap is the formulation
that stays correct).

Every arm is single-seed or two-seed. Cells are LABELLED with n and sd is only quoted
where n > 1; a single-seed cell is a real limitation, not a footnote.
"""
from __future__ import annotations
import argparse, glob, json, re, sys
from pathlib import Path
import numpy as np

ROOT = Path('/bigtemp/rnx2bc/spatial-wm'); sys.path.insert(0, str(ROOT/'src'))
from swm.locks import single_writer, write_json_guarded                # noqa: E402
RUNS, OUT = ROOT/'runs', ROOT/'runs'/'sep03'
STEPS = (30000, 50000, 60000, 90000, 120000, 150000, 180000)
# BASE60 is t39_d64 itself -- the run that DEFINES the -2.181 reference -- re-scored at
# 30k and 60k through this same scorer. It is the annealed-60k anchor: without it,
# "mid-schedule at step k" and "annealed at step k" cannot be told apart from "bigger"
# or "longer", because every Task 50 arm is mid-schedule at 60k by construction (§46c).
ARM_ORDER = ('BASE60', 'S', 'S180', 'D', 'M', 'L', 'L60', 'XL')
BODY = {'BASE60': '128x6', 'S': '128x6', 'S180': '128x6', 'M': '256x6', 'D': '128x12',
        'L': '384x8', 'L60': '384x8', 'XL': '512x6'}
BODY_PARAMS = {'BASE60': 1198465, 'S': 1198465, 'S180': 1198465, 'M': 4756225,
               'D': 2388097, 'L': 14222209, 'L60': 14222209, 'XL': 18949633}
BASELINE = {'gap': -2.181, 'gap_sd': 0.503, 'raw': -9.982, 'acc_seen': 0.8243,
            'acc_seen_sd': 0.0033, 'acc_held': 0.8146, 'acc_held_sd': 0.0029,
            'coherence_km': 604, 'coherence_sd': 88, 'pr': 7.17,
            'steps_to_loss_0.10': 1900,
            'source': 't39_d64 128x6 d=64, 3 seeds, 60k ANNEALED (§45e, §41)'}


def ms(v):
    v = [x for x in v if x is not None and np.isfinite(x)]
    if not v:
        return None, None, 0
    return float(np.mean(v)), (float(np.std(v, ddof=1)) if len(v) > 1 else None), len(v)


def _dmed(x, key='linear'):
    """Median over regions of a `frames.diagonal` block. F.diagonal keys the linear
    reader as 'linear', not 'r2' -- the same reduction t48_report.dmed uses, so the
    numbers land in Task 48's column."""
    if not isinstance(x, dict):
        return None
    v = [c.get(key) for c in x.values() if isinstance(c, dict) and c.get(key) is not None]
    return float(np.median(v)) if v else None


def coherence_index() -> dict:
    p = OUT/'t50_coherence.json'
    if not p.exists():
        return {}
    out = {}
    for name, v in json.loads(p.read_text())['tables'].items():
        m = re.fullmatch(r'([A-Za-z0-9]+)s(\d+)_(\d+)', name)
        if not m:
            continue
        out[(m.group(1), int(m.group(2)), int(m.group(3)))] = {
            'km': v['coherence_length_km'], 'ci95': v['coherence_length_ci95_km'],
            'outside_fit_extent_frac': [
                {'nearest_fit_km': pt.get('nearest_fit_km'),
                 'outside_fit_extent_frac': pt.get('outside_fit_extent_frac'),
                 'eval_input_outside_fit_range_frac':
                     pt.get('eval_input_outside_fit_range_frac'),
                 'r2_median_over_regions': pt.get('r2_median_over_regions')}
                for pt in v.get('points', [])],
            'bootstrap_n_crossing': v.get('bootstrap_n_crossing'),
            'bootstrap_n': v.get('bootstrap_n')}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(OUT/'t50_report.json'))
    a = ap.parse_args()
    COH = coherence_index()
    rep = {'task': 50, 'schema': 't50.report.v1', 'baseline_reference': BASELINE,
           'stage1': None, 'pilot': None, 'cells': {}, 'arms': {}, 'runs': {}}
    for nm, f in (('stage1', OUT/'t50_stage1.json'), ('pilot', OUT/'t50_pilot.json')):
        if f.exists():
            rep[nm] = json.loads(f.read_text())

    rows = []
    files = (sorted(glob.glob(str(RUNS/'t50_*_transformer_seed*'/'t50_score_*.json')))
             + sorted(glob.glob(str(RUNS/'t39_d64_transformer_seed*'/'t50_score_*.json'))))
    for f in files:
        d = json.loads(Path(f).read_text())
        rd = Path(d['run_dir'])
        m = re.fullmatch(r't50_(\w+)_transformer_seed(\d+)', rd.name)
        if m:
            arm, seed = m.group(1), int(m.group(2))
        else:
            m = re.fullmatch(r't39_d64_transformer_seed(\d+)', rd.name)
            if not m:
                continue
            arm, seed = 'BASE60', int(m.group(1))
        man_p = rd/'manifest.json'
        man = json.loads(man_p.read_text()) if man_p.exists() else {}
        # `manifest.json` is written at run END. Arms still training have none, so stall
        # is read from the run's own history instead and labelled by where it came from.
        sc = d['performance'].get('stall_curve') or []
        live_stall = sc[-1]['stall'] if sc else None
        stall = (man.get('stall') if man.get('stall')
                 else ({'final_from_history': live_stall,
                        'max_from_history': max((x['stall'] for x in sc
                                                 if x['stall'] is not None), default=None)}
                       if sc else None))
        rep['runs'][rd.name] = {
            'arm': arm, 'seed': seed, 'body': d['body'],
            'horizon_steps': d['horizon_steps'], 'host': d.get('host') or man.get('host'),
            'stall': stall, 'stall_source': 'manifest' if man.get('stall') else 'history',
            'complete': d['run_complete'],
            'wall_clock_s': man.get('elapsed_s'),
            'steps_done': man.get('steps_done'), 'steps_target': man.get('steps_target'),
            'config_sha256': man.get('config_sha256'),
            'steps_to_loss_0.10': d['performance']['steps_to_loss_0.10'],
            'final_train_loss': d['performance']['final_train_loss'],
            'last_step_in_history': d['performance']['last_step_in_history'],
            'tail_loss_slope_per_1k': d['performance'].get('tail_loss_slope_per_1k'),
            'flattened': d['performance'].get('flattened'),
            'ladder': d['ladder']}
        # Accuracy and loss are read from the run's LIVE history.json, not from the copy
        # the score file captured. `history.json` is rewritten periodically as the run
        # proceeds, so a checkpoint scored minutes after it was written can carry a
        # performance block that predates its own eval -- which showed up as blank
        # accuracy columns for D and M at 30k. The score file stays authoritative for
        # everything computed FROM the table; the run's own history is authoritative for
        # what the run recorded. §45f: cross-check any quantity two paths can produce.
        hlive = []
        hp = rd/'history.json'
        if hp.exists():
            try:
                hlive = json.loads(hp.read_text())
            except Exception:
                hlive = []
        acc_live = {h['step']: h for h in hlive if 'seenwin_adv_triplet' in h}
        loss_live = [(h['step'], h['train_loss']) for h in hlive if 'train_loss' in h]
        if loss_live:
            rep['runs'][rd.name]['final_train_loss'] = loss_live[-1][1]
            rep['runs'][rd.name]['last_step_in_history'] = loss_live[-1][0]
            rep['runs'][rd.name]['steps_to_loss_0.10'] = next(
                (x for x, l in loss_live if l < 0.10), None)
        for st, blk in d['steps'].items():
            st = int(st)
            acc = {}
            for c in d['performance']['accuracy_curve']:
                if c['step'] == st:
                    acc = c
            if st in acc_live:
                a_ = acc_live[st]
                acc = {'step': st, 'seenwin_adv': a_.get('seenwin_adv_triplet'),
                       'heldwin_adv': a_.get('heldwin_adv_triplet'),
                       'seenwin_overall': a_.get('seenwin_triplet'),
                       'heldwin_overall': a_.get('heldwin_triplet')}
            pca = blk['pca']
            rows.append({
                'arm': arm, 'seed': seed, 'step': st, 'body': d['body'],
                'body_params': BODY_PARAMS.get(arm),
                'horizon': d['horizon_steps'], 'run_complete': d['run_complete'],
                'source': blk['source'], 'emb_sha256': blk['emb_sha256'][:16],
                'gap': blk['gap'], 'raw': blk['raw'], 'normalised': blk['normalised'],
                'seenwin_adv': acc.get('seenwin_adv'), 'heldwin_adv': acc.get('heldwin_adv'),
                'seenwin_overall': acc.get('seenwin_overall'),
                'heldwin_overall': acc.get('heldwin_overall'),
                'participation_ratio': pca.get('participation_ratio'),
                'dim_95': pca.get('dim_95'), 'entropy_dim': pca.get('entropy_dim'),
                'procrustes_global': blk['procrustes_disparity_global'],
                'procrustes_per_region': blk['procrustes_disparity_per_region'],
                'city_random': _dmed(blk['diagonals'].get('city_random')),
                'city_blocked': _dmed(blk['diagonals'].get('city_blocked')),
                'city_random_selectivity': _dmed(blk['diagonals'].get('city_random'),
                                                 'linear_selectivity'),
                'city_blocked_selectivity': _dmed(blk['diagonals'].get('city_blocked'),
                                                  'linear_selectivity'),
                'coherence': COH.get((arm, seed, st)),
                'host': d.get('host') or man.get('host'), 'stall': stall,
            })
    rep['rows'] = rows

    # ---- aggregate over seeds, per (arm, step) --------------------------------------
    for arm in ARM_ORDER:
        for st in sorted({r['step'] for r in rows if r['arm'] == arm}):
            sel = [r for r in rows if r['arm'] == arm and r['step'] == st]
            cell = {'arm': arm, 'body': BODY.get(arm), 'body_params': BODY_PARAMS.get(arm),
                    'step': st, 'n_seeds': len(sel),
                    'seeds': sorted(r['seed'] for r in sel),
                    'single_seed': len(sel) == 1,
                    'horizon': sel[0]['horizon'],
                    'run_complete': all(r['run_complete'] for r in sel)}
            for k in ('gap', 'raw', 'normalised', 'seenwin_adv', 'heldwin_adv',
                      'seenwin_overall', 'heldwin_overall', 'participation_ratio',
                      'dim_95', 'entropy_dim', 'procrustes_global',
                      'city_random', 'city_blocked',
                      'city_random_selectivity', 'city_blocked_selectivity'):
                mu, sd, n = ms([r[k] for r in sel])
                cell[k] = mu; cell[k+'_sd'] = sd; cell[k+'_n'] = n
            # per-region Procrustes, averaged over seeds region by region
            regs = sorted({k for r in sel for k in (r['procrustes_per_region'] or {})})
            cell['procrustes_per_region'] = {
                k: ms([(r['procrustes_per_region'] or {}).get(k) for r in sel])[0]
                for k in regs}
            km = [r['coherence']['km'] for r in sel if r['coherence']]
            mu, sd, n = ms(km)
            cell['coherence_km'] = mu; cell['coherence_km_sd'] = sd; cell['coherence_n'] = n
            cell['coherence_ci95'] = [r['coherence']['ci95'] for r in sel if r['coherence']]
            cell['gap_vs_baseline'] = (cell['gap'] - BASELINE['gap']
                                       if cell['gap'] is not None else None)
            # THE SET-BLIND GAP for this cell, against the Stage 1 lookup on the SAME
            # frozen exam at N = 32,002,048 training examples (§46a).
            sb = rep.get('stage1')
            if sb and cell['seenwin_adv'] is not None:
                lv = sb['levels'].get('4000000')
                if lv:
                    cell['setblind_lookup_seen'] = lv['pair_mean']['seenwin']['acc_adversarial_all']
                    cell['setblind_lookup_held'] = lv['pair_mean']['heldwin']['acc_adversarial_all']
                    cell['setblind_gap_seen'] = cell['seenwin_adv'] - cell['setblind_lookup_seen']
                    cell['setblind_gap_held'] = (cell['heldwin_adv'] - cell['setblind_lookup_held']
                                                 if cell['heldwin_adv'] is not None else None)
            rep['cells'][f'{arm}@{st}'] = cell

    # ---- Q2: is the gap flat across body size, at matched step? ----------------------
    tests = {}
    for st in STEPS:
        pts = [(np.log2(BODY_PARAMS[r['arm']]/BODY_PARAMS['S']), r['gap'])
               for r in rows if r['step'] == st and r['arm'] in ('S', 'D', 'M', 'L', 'XL')
               and r['gap'] is not None]
        if len(pts) >= 4 and len({p[0] for p in pts}) >= 3:
            x = np.array([p[0] for p in pts]); y = np.array([p[1] for p in pts])
            sl, ic = np.polyfit(x, y, 1)
            resid = y - (sl*x + ic); dof = len(x)-2
            se = float(np.sqrt((resid@resid/dof)/((x-x.mean())@(x-x.mean())))) if dof > 0 else None
            from scipy import stats as _st
            tcrit = _st.t.ppf(0.975, dof) if dof > 0 else None
            tests[f'gap_vs_log2_body_at_{st}'] = {
                'n': len(x), 'slope_per_doubling_of_body': float(sl),
                'ci95': [float(sl-tcrit*se), float(sl+tcrit*se)] if se else None,
                'ci_excludes_zero': bool(se and (sl-tcrit*se)*(sl+tcrit*se) > 0),
                'spearman_rho': float(_st.spearmanr(x, y).statistic)}
        pts = [(np.log2(BODY_PARAMS[r['arm']]/BODY_PARAMS['S']), r['seenwin_adv'])
               for r in rows if r['step'] == st and r['arm'] in ('S', 'D', 'M', 'L', 'XL')
               and r['seenwin_adv'] is not None]
        if len(pts) >= 4 and len({p[0] for p in pts}) >= 3:
            from scipy import stats as _st
            x = np.array([p[0] for p in pts]); y = np.array([p[1] for p in pts])
            sl, ic = np.polyfit(x, y, 1)
            resid = y-(sl*x+ic); dof = len(x)-2
            se = float(np.sqrt((resid@resid/dof)/((x-x.mean())@(x-x.mean())))) if dof > 0 else None
            tcrit = _st.t.ppf(0.975, dof) if dof > 0 else None
            tests[f'acc_vs_log2_body_at_{st}'] = {
                'n': len(x), 'slope_per_doubling_of_body': float(sl),
                'ci95': [float(sl-tcrit*se), float(sl+tcrit*se)] if se else None,
                'ci_excludes_zero': bool(se and (sl-tcrit*se)*(sl+tcrit*se) > 0),
                'spearman_rho': float(_st.spearmanr(x, y).statistic)}
    # step axis, within S
    for arm in ARM_ORDER:
        pts = [(r['step'], r['gap']) for r in rows if r['arm'] == arm and r['gap'] is not None]
        if len({p[0] for p in pts}) >= 3:
            from scipy import stats as _st
            x = np.array([p[0] for p in pts], float); y = np.array([p[1] for p in pts])
            sl = np.polyfit(x, y, 1)[0]
            tests[f'{arm}_gap_vs_step'] = {
                'n': len(x), 'slope_per_30k_steps': float(sl*30000),
                'spearman_rho': float(_st.spearmanr(x, y).statistic)}
    rep['tests'] = tests

    with single_writer(Path(a.out)):
        write_json_guarded(Path(a.out), rep)

    # ---- printed table --------------------------------------------------------------
    print(f"\nBaseline reference: gap {BASELINE['gap']:+.3f} +/- {BASELINE['gap_sd']:.3f}, "
          f"accuracy {BASELINE['acc_seen']:.4f} +/- {BASELINE['acc_seen_sd']:.4f} "
          f"({BASELINE['source']})")
    print(f"\n{'arm':>5} {'body':>7} {'bodyP':>10} {'step':>7} {'n':>2} | "
          f"{'GAP':>8} {'sd':>6} {'raw':>8} | {'seen_adv':>8} {'held_adv':>8} | "
          f"{'PR':>6} {'d95':>4} | {'coh_km':>7} | {'proc':>5} {'compl':>5}")
    for arm in ARM_ORDER:
        for st in sorted({r['step'] for r in rows if r['arm'] == arm}):
            c = rep['cells'][f'{arm}@{st}']
            f = lambda v, w=8, p=3: (f'{v:>{w}.{p}f}' if v is not None else ' '*(w-1)+'-')
            print(f"{arm:>5} {c['body']:>7} {c['body_params']:>10,} {st:>7,} "
                  f"{c['n_seeds']:>2} | {f(c['gap'])} {f(c['gap_sd'],6)} {f(c['raw'])} | "
                  f"{f(c['seenwin_adv'],8,4)} {f(c['heldwin_adv'],8,4)} | "
                  f"{f(c['participation_ratio'],6,2)} "
                  f"{(str(int(c['dim_95'])) if c['dim_95'] else '-'):>4} | "
                  f"{f(c['coherence_km'],7,0)} | {f(c['procrustes_global'],5,3)} "
                  f"{str(c['run_complete']):>5}")
    print('\n--- tests ---')
    for k, v in tests.items():
        print(f"  {k}: {json.dumps(v)}")

    # ---- the five recorded predictions ----------------------------------------------
    V = {}
    C = rep['cells']

    def cell(arm, st):
        return C.get(f'{arm}@{st}')

    # Q1 accuracy rises with body size and with steps
    sz = [(k, v) for k, v in tests.items() if k.startswith('acc_vs_log2_body_at_')]
    stp = []
    for arm in ('S', 'M', 'D', 'L', 'XL', 'S180'):
        pts = [(c['step'], c['seenwin_adv']) for c in C.values()
               if c['arm'] == arm and c['seenwin_adv'] is not None]
        if len(pts) >= 2:
            pts.sort()
            stp.append((arm, pts[0], pts[-1], pts[-1][1]-pts[0][1]))
    V['Q1_accuracy_rises'] = {'size_slopes': {k: v for k, v in sz},
                              'step_deltas_first_to_last': stp}
    # Q2 registration gap does not move from -2.181
    allg = [(c['arm'], c['step'], c['gap'], c['gap_sd'], c['n_seeds'])
            for c in C.values() if c['gap'] is not None and c['step'] >= 30000]
    if allg:
        g = np.array([x[2] for x in allg])
        V['Q2_registration_flat'] = {
            'n_cells': len(allg), 'min': float(g.min()), 'max': float(g.max()),
            'mean': float(g.mean()), 'range': float(g.max()-g.min()),
            'baseline': BASELINE['gap'], 'baseline_seed_sd': BASELINE['gap_sd'],
            'range_in_baseline_seed_sd': float((g.max()-g.min())/BASELINE['gap_sd']),
            'n_cells_above_floor': int((g > 0).sum()),
            'max_gap_cell': max(allg, key=lambda x: x[2]),
            'min_gap_cell': min(allg, key=lambda x: x[2]),
            'size_slopes': {k: v for k, v in tests.items()
                            if k.startswith('gap_vs_log2_body_at_')},
            'step_slopes': {k: v for k, v in tests.items() if k.endswith('_gap_vs_step')}}
    # Q3 coherence does not extend past 604 km
    coh = [(c['arm'], c['step'], c['coherence_km']) for c in C.values()
           if c['coherence_km'] is not None and c['step'] >= 30000]
    if coh:
        cv = np.array([x[2] for x in coh])
        V['Q3_coherence'] = {'n': len(coh), 'min': float(cv.min()), 'max': float(cv.max()),
                             'mean': float(cv.mean()),
                             'baseline_km': BASELINE['coherence_km'],
                             'baseline_sd': BASELINE['coherence_sd'],
                             'max_cell': max(coh, key=lambda x: x[2]),
                             'n_above_604': int((cv > 604).sum()),
                             'n_above_604_plus_88': int((cv > 692).sum())}
    # Q4 the step control captures L's gain
    q4 = {}
    for st in (30000, 60000, 90000, 120000):
        cs, cl = cell('S', st), cell('L', st)
        if cs and cl and cs['seenwin_adv'] is not None and cl['seenwin_adv'] is not None:
            q4[f'L_minus_S_at_{st}'] = cl['seenwin_adv'] - cs['seenwin_adv']
    b60 = cell('BASE60', 60000)
    for arm, st in (('S', 120000), ('S180', 180000), ('S180', 120000)):
        c = cell(arm, st)
        if c and b60 and c['seenwin_adv'] is not None and b60['seenwin_adv'] is not None:
            q4[f'{arm}@{st}_minus_BASE60@60k'] = c['seenwin_adv'] - b60['seenwin_adv']
    V['Q4_step_control'] = q4
    # Q5 PR rises past 7.17 with a bigger body
    pr = [(c['arm'], c['step'], c['participation_ratio']) for c in C.values()
          if c['participation_ratio'] is not None and c['step'] >= 30000]
    V['Q5_participation_ratio'] = {
        'baseline_pr': BASELINE['pr'], 'n': len(pr),
        'by_arm_max': {arm: max((x[2] for x in pr if x[0] == arm), default=None)
                       for arm in ARM_ORDER},
        'max_cell': max(pr, key=lambda x: x[2]) if pr else None,
        'n_above_7.17': int(sum(1 for x in pr if x[2] > 7.17))}
    rep['predictions'] = V
    with single_writer(Path(a.out)):
        write_json_guarded(Path(a.out), rep)
    print('\n--- recorded predictions ---')
    print(json.dumps(V, indent=1, default=float))
    print(f'\n-> {a.out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
