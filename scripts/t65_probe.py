#!/usr/bin/env python3
"""
Task 65 Blocks A + B -- the STANDARD-SPLIT probe harness.

The literature's main probe split is a RANDOM held-out subset of entities (Othello-GPT
random 80/20; Gurnee & Tegmark 2024 random, 20% test; Godey et al. 2024 the same). Region
or block holdout is a secondary robustness check there. This harness measures what the
field measures, with no region or blocked holdout anywhere:

  subject    one embedding table, rows = cities (V = 9,521, d = 64)
  target     TRUE xyz on the unit sphere (`CityIndex.xyz`)
  split      random 80/20 of CITIES, split seeds 0..4 (7,617 fit / 1,904 held out)
  readers    linear : ridge, lambda by 5-fold CV on the TRAINING cities only
                      (Gurnee & Tegmark's method); grid logspace(-3, 5, 33)
             mlp    : ONE hidden layer, 256 ReLU units (Gurnee & Tegmark's nonlinear
                      probe). 64*256+256+256*3+3 = 17,411 parameters against
                      7,617*3 = 22,851 training targets -- close enough to memorisation
                      that the held-out split AND the random-row control are mandatory.
                      Adam; L2 chosen by 3-fold CV on the TRAINING cities from
                      MLP_L2_GRID (as ridge's lambda is); early stopping on a 10% slice
                      OF THE TRAINING cities (never the held-out 20%), patience 25,
                      max_iter 2000. Without early stopping this MLP memorises random
                      rows (train R2 0.81, held-out -1.40, measured at build).
  inputs     standardised with a scaler fitted on the training cities only.

Per subject x reader x split: held-out R^2 (uniform mean over x,y,z), Spearman rho
averaged over the three axes, median great-circle error in km (prediction projected back
to the sphere, `swm.probes.km_error`), TRAINING R^2, lambda / n_iter.  Plus the IN-SAMPLE
fit (fit and score on all 9,521) so the numbers connect to §47i's table.

FAILED FIT (a number from one is void). A cell is VOID if any prediction is non-finite,
if the MLP optimiser hit max_iter without early-stopping, or if TRAINING R^2 is below
HELD-OUT R^2 by more than 0.02 (the optimiser did not fit what it was given).  Ridge
additionally flags lambda at either edge of its grid (reported, not voided).

Also recorded per split: median great-circle distance from each held-out city to its
nearest TRAINING city -- §13's "31 km" fact, kept as a fact.

    python3 scripts/t65_probe.py --subjects model_seed0 T1_trained --jobs 30
    python3 scripts/t65_probe.py --a2 --jobs 30          # Block A: every A2 snapshot
"""
from __future__ import annotations

import argparse, hashlib, json, os, socket, sys, time, warnings
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

ROOT = Path('/bigtemp/rnx2bc/spatial-wm')
sys.path.insert(0, str(ROOT / 'src')); sys.path.insert(0, str(ROOT / 'scripts'))
RUNS = ROOT / 'runs'
OUT = RUNS / 'sep29' / 't65_probe'
FRAME = 'cities_cities15000_wdedup_pop50000.parquet'
V, D = 9521, 64
SPLIT_SEEDS = (0, 1, 2, 3, 4)
TEST_FRAC = 0.2
RIDGE_ALPHAS = np.logspace(-3, 5, 33)
MLP_KW = dict(hidden_layer_sizes=(256,), activation='relu', solver='adam', alpha=1e-4,
              learning_rate_init=1e-3, max_iter=2000, early_stopping=True,
              validation_fraction=0.1, n_iter_no_change=25, tol=1e-5)
MLP_L2_GRID = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 3.0)
A2_RUN = 't45pi_transformer_seed{}'
A2_STEPS = (0, 250, 500, 1000, 2000, 5000, 10000, 15000, 20000, 25000, 30000, 40000,
            50000, 60000)

# subject -> (loader key, trained-on)
T53 = {
    'model_seed0': ('transformer_seed0', 't28 stream @ operating point, 60k'),
    'model_seed1': ('transformer_seed1', 't28 stream @ operating point, 60k'),
    'model_seed2': ('transformer_seed2', 't28 stream @ operating point, 60k'),
    'null_seed0': ('pairmlp_seed0', 't28 stream, set-blind pair-MLP (hidden 742), 60k'),
    'T1_trained': ('pinned_seed0', 't28 stream, embed pinned to T1 global linear frame (3/64)'),
    'T3k50_trained': ('t3k50_seed0', 't28 stream, embed pinned to T3-50 per-chart frame (3/64)'),
    'NLPINb_trained': ('nlpin_b_seed0', 't28 stream, embed pinned to NLPIN-b curved frame (3/64)'),
    'T6frozen_trained': ('t6frozen_seed0', 't28 stream, embed frozen whole to a random table'),
    'T6perm_trained': ('t6perm_seed0', 't28 stream, embed pinned to city-shuffled T1 (3/64)'),
    'untrained': ('untrained', 'NOT TRAINED (SetTransformer @ manual_seed 12345)'),
}
SYN = {'T1_global_synthetic': 'T1_global', 'T3_charts_synthetic': 'T3_charts',
       'random_rows': 'T6_random'}
EVALUATED_ON = ('true xyz of the 9,521 vocabulary cities; random 80/20 city split, '
                'split seeds 0-4; no region or blocked holdout')


def sha16(E) -> str:
    return hashlib.sha256(np.ascontiguousarray(E, dtype=np.float32).tobytes()).hexdigest()[:16]


def world():
    from swm.cities import CityIndex
    idx = CityIndex.load(ROOT / 'data' / 'cache' / FRAME)
    assert idx.n == V
    xyz = np.asarray(idx.xyz, float)
    xyz = xyz / np.linalg.norm(xyz, axis=1, keepdims=True)
    return xyz


def load_subject(name: str):
    """(E float64 [V,64], provenance dict, trained_on)."""
    if name in T53:
        import t53_common as C
        key, tr = T53[name]
        s = C.Subject(key, device='cpu')
        return s.table.copy(), dict(s.prov), tr
    if name in SYN:
        import t58_common as C58
        E, lab, _ = C58.get_table(SYN[name])
        tr = ('NOT TRAINED: synthetic ' + SYN[name] +
              (' (random rows, norms matched to model seed 0)' if name == 'random_rows' else ''))
        return np.asarray(E, float), {'checkpoint': lab}, tr
    if name == 'shuffled_rows_model_seed0':
        import t53_common as C
        s = C.Subject('transformer_seed0', device='cpu')
        perm = np.random.default_rng(6565).permutation(V)
        return s.table[perm].copy(), {'checkpoint': s.prov['checkpoint'],
                                      'row_permutation_seed': 6565}, \
            'model seed 0 table with rows permuted across cities (row distribution kept, city identity destroyed)'
    if name.startswith('A2_s'):
        seed, step = name[4:].split('_step')
        return load_a2(int(seed), int(step))
    raise KeyError(name)


def load_a2(seed: int, step: int):
    """A2 (prior-injected, t45pi) table at `step`: the emb snapshot if one exists, else the
    5k-grid checkpoint.  Where both exist (5k/10k/20k/40k/60k) they must agree exactly."""
    rd = RUNS / A2_RUN.format(seed)
    snap = rd / 'emb' / f'emb_{step:06d}.npy'
    ck = rd / f'ckpt_{step:06d}.pt'
    E = None; prov = {'run': rd.name, 'step': step}
    if snap.exists():
        E = np.load(snap).astype(np.float64); prov['source'] = f'emb/{snap.name}'
    if ck.exists():
        import torch
        c = torch.load(ck, map_location='cpu', weights_only=False)
        assert int(c['step']) == step, (ck, c['step'])
        Ec = c['model']['embed.weight'].float().numpy().astype(np.float64)
        if E is not None:
            prov['snapshot_equals_checkpoint'] = bool(np.array_equal(E, Ec))
            assert np.abs(E - Ec).max() < 1e-6, f'{rd.name} step {step}: snapshot != ckpt'
        else:
            E = Ec; prov['source'] = ck.name
    if E is None:
        raise FileNotFoundError(f'{rd.name} has no table at step {step}')
    return E, prov, (f'A2 prior-injected (t45pi, init = 0.90 true frame, NOT pinned), seed {seed}, '
                     f'read at step {step} of 60k')


def split(seed: int):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(V)
    n_te = int(round(TEST_FRAC * V))
    return np.sort(perm[n_te:]), np.sort(perm[:n_te])


def metrics(Y, P):
    from scipy.stats import spearmanr
    from sklearn.metrics import r2_score
    from swm.probes import km_error
    if not np.all(np.isfinite(P)):
        return {'r2': float('nan'), 'spearman': float('nan'), 'median_km': float('nan'),
                'finite': False}
    km = km_error(P, Y)
    rho = float(np.mean([spearmanr(Y[:, k], P[:, k]).statistic for k in range(3)]))
    return {'r2': float(r2_score(Y, P)), 'spearman': rho,
            'median_km': float(np.median(km)), 'p90_km': float(np.percentile(km, 90)),
            'finite': True}


def fit_reader(reader: str, Xf, Yf, seed: int):
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(Xf)
    xf = sc.transform(Xf)
    info = {}
    if reader == 'linear':
        from sklearn.linear_model import RidgeCV
        m = RidgeCV(alphas=RIDGE_ALPHAS, cv=5).fit(xf, Yf)
        info['lambda'] = float(m.alpha_)
        info['lambda_at_grid_edge'] = bool(m.alpha_ in (RIDGE_ALPHAS[0], RIDGE_ALPHAS[-1]))
    elif reader == 'mlp_47i_recipe':
        # §47i's reader (swm.probes._MLP_KW: 128x128, alpha 1e-3, lr 3e-3, early stop),
        # scored IN-SAMPLE only, so the new table connects to §47i's column.
        from sklearn.neural_network import MLPRegressor
        from swm.probes import _MLP_KW
        m = MLPRegressor(random_state=seed, **_MLP_KW).fit(xf, Yf)
        info['n_iter'] = int(m.n_iter_)
        info['hit_max_iter'] = bool(m.n_iter_ >= _MLP_KW['max_iter'])
    else:
        from sklearn.exceptions import ConvergenceWarning
        from sklearn.model_selection import KFold
        from sklearn.neural_network import MLPRegressor
        # L2 strength chosen by 3-fold CV on the TRAINING cities, as ridge's lambda is.
        # Measured before this was added (seed-0 model table, 2 splits): held-out R2 moves
        # 0.66 -> 0.75 across L2 1e-4 -> 0.1, so an untuned MLP would under-read.
        cv = {}
        for al in MLP_L2_GRID:
            sc_ = []
            for k, (a_, b_) in enumerate(KFold(3, shuffle=True, random_state=seed).split(xf)):
                mm = MLPRegressor(random_state=seed, **{**MLP_KW, 'alpha': al}).fit(xf[a_], Yf[a_])
                pb = mm.predict(xf[b_])
                sc_.append(1 - ((Yf[b_] - pb) ** 2).sum(0) / ((Yf[b_] - Yf[b_].mean(0)) ** 2).sum(0))
            cv[al] = float(np.mean(sc_))
        best = max(cv, key=cv.get)
        info['l2_cv_r2'] = {str(k): v for k, v in cv.items()}
        info['l2'] = float(best)
        info['l2_at_grid_edge'] = bool(best in (MLP_L2_GRID[0], MLP_L2_GRID[-1]))
        m = MLPRegressor(random_state=seed, **{**MLP_KW, 'alpha': best})
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always', ConvergenceWarning)
            m.fit(xf, Yf)
        info['n_iter'] = int(m.n_iter_)
        info['hit_max_iter'] = bool(m.n_iter_ >= MLP_KW['max_iter'])
        info['convergence_warning'] = any(issubclass(x.category, ConvergenceWarning) for x in w)
        info['best_val_score'] = (float(m.best_validation_score_)
                                  if m.best_validation_score_ is not None else None)
        info['n_params'] = int(sum(c.size for c in m.coefs_) + sum(b.size for b in m.intercepts_))
    return (lambda X: m.predict(sc.transform(X))), info


def run_cell(E, xyz, reader: str, split_seed):
    """split_seed None = in-sample (fit and score on all V)."""
    t0 = time.time()
    if split_seed is None:
        tr = te = np.arange(V); seed = 0
    else:
        tr, te = split(split_seed); seed = split_seed
    pred, info = fit_reader(reader, E[tr], xyz[tr], seed)
    tr_m = metrics(xyz[tr], pred(E[tr]))
    te_m = metrics(xyz[te], pred(E[te]))
    void_reasons = []
    if not (tr_m['finite'] and te_m['finite']):
        void_reasons.append('non-finite predictions')
    if info.get('hit_max_iter'):
        void_reasons.append('MLP hit max_iter without early stop')
    if split_seed is not None and tr_m['r2'] < te_m['r2'] - 0.02:
        void_reasons.append(f"train R2 {tr_m['r2']:.4f} < held-out R2 {te_m['r2']:.4f} - 0.02")
    cell = {'reader': reader, 'split_seed': split_seed, 'n_fit': int(len(tr)),
            'n_eval': int(len(te)), 'fit_info': info, 'train': tr_m,
            'heldout' if split_seed is not None else 'in_sample': te_m,
            'void': bool(void_reasons), 'void_reasons': void_reasons,
            'seconds': round(time.time() - t0, 1)}
    return cell


def nearest_train_km(xyz):
    """Median great-circle km from each held-out city to its nearest training city."""
    out = {}
    for s in SPLIT_SEEDS:
        tr, te = split(s)
        cos = np.clip(xyz[te] @ xyz[tr].T, -1, 1)
        out[s] = float(np.median(np.arccos(cos.max(1)) * 6371.0))
    return out


def summarise(cells):
    agg = {}
    for reader in ('linear', 'mlp'):
        cs = [c for c in cells if c['reader'] == reader and c['split_seed'] is not None]
        ok = [c for c in cs if not c['void']]
        ins = [c for c in cells if c['reader'] == reader and c['split_seed'] is None]
        a = {'n_splits': len(cs), 'n_void': len(cs) - len(ok),
             'split_seeds': [c['split_seed'] for c in cs]}
        for k in ('r2', 'spearman', 'median_km'):
            v = np.array([c['heldout'][k] for c in ok])
            a[f'heldout_{k}_mean'] = float(v.mean()) if len(v) else float('nan')
            a[f'heldout_{k}_sd'] = float(v.std(ddof=1)) if len(v) > 1 else float('nan')
        v = np.array([c['train']['r2'] for c in ok])
        a['train_r2_mean'] = float(v.mean()) if len(v) else float('nan')
        a['train_r2_sd'] = float(v.std(ddof=1)) if len(v) > 1 else float('nan')
        if reader == 'linear':
            a['lambdas'] = [c['fit_info']['lambda'] for c in cs]
            a['any_lambda_at_grid_edge'] = any(c['fit_info']['lambda_at_grid_edge'] for c in cs)
        else:
            a['n_iter'] = [c['fit_info']['n_iter'] for c in cs]
            a['l2'] = [c['fit_info']['l2'] for c in cs]
            a['any_l2_at_grid_edge'] = any(c['fit_info']['l2_at_grid_edge'] for c in cs)
        if ins:
            a['in_sample'] = {**ins[0]['in_sample'], 'void': ins[0]['void'],
                              'fit_info': ins[0]['fit_info']}
        agg[reader] = a
    r47 = [c for c in cells if c['reader'] == 'mlp_47i_recipe']
    if r47:
        agg['mlp_47i_recipe_in_sample'] = {**r47[0]['in_sample'], 'void': r47[0]['void']}
    return agg


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--subjects', nargs='*', default=[])
    ap.add_argument('--blockB', action='store_true', help='every Block B subject')
    ap.add_argument('--a2', action='store_true', help='every A2 seed x step')
    ap.add_argument('--jobs', type=int, default=30)
    ap.add_argument('--force', action='store_true')
    a = ap.parse_args(argv)
    from joblib import Parallel, delayed

    names = list(a.subjects)
    if a.blockB:
        names += list(T53) + list(SYN) + ['shuffled_rows_model_seed0']
    if a.a2:
        names += [f'A2_s{s}_step{t}' for s in (0, 1, 2) for t in A2_STEPS]
    OUT.mkdir(parents=True, exist_ok=True)
    xyz = world()
    near = nearest_train_km(xyz)
    print(f'median nearest-training-city km per split seed: {near}', flush=True)

    todo = [n for n in names if a.force or not (OUT / f'{n}.json').exists()]
    tables = {}
    for n in todo:
        E, prov, tr = load_subject(n)
        assert E.shape == (V, D), (n, E.shape)
        tables[n] = (E, prov, tr, sha16(E))
    jobs = [(n, r, s) for n in todo for r in ('linear', 'mlp')
            for s in (None,) + SPLIT_SEEDS] + [(n, 'mlp_47i_recipe', None) for n in todo]
    print(f'{len(todo)} subjects, {len(jobs)} cells, {a.jobs} workers', flush=True)
    res = Parallel(n_jobs=a.jobs, verbose=5)(
        delayed(run_cell)(tables[n][0], xyz, r, s) for n, r, s in jobs)
    for n in todo:
        E, prov, tr, sh = tables[n]
        cells = [c for (nn, _, _), c in zip(jobs, res) if nn == n]
        assert sha16(E) == sh, f'{n}: table moved during scoring'
        out = {'task': 65, 'schema': 't65.probe.v1', 'subject': n, 'provenance': prov,
               'table_sha16_f32': sh, 'trained_on': tr, 'evaluated_on': EVALUATED_ON,
               'split': {'kind': 'random city split', 'test_frac': TEST_FRAC,
                         'split_seeds': list(SPLIT_SEEDS), 'n_fit': V - int(round(TEST_FRAC * V)),
                         'n_eval': int(round(TEST_FRAC * V)),
                         'median_nearest_training_city_km': near},
               'readers': {'linear': {'kind': 'RidgeCV(cv=5) on training cities',
                                      'alphas': [float(x) for x in RIDGE_ALPHAS]},
                           'mlp': {'kind': 'MLPRegressor', **{k: (list(v) if isinstance(v, tuple) else v)
                                                             for k, v in MLP_KW.items()}}},
               'summary': summarise(cells), 'cells': cells,
               'host': socket.gethostname(), 'written': time.strftime('%F %T')}
        (OUT / f'{n}.json').write_text(json.dumps(out, indent=1))
        s = out['summary']
        print(f"{n:28s} LIN {s['linear']['heldout_r2_mean']:+.4f}±{s['linear']['heldout_r2_sd']:.4f} "
              f"{s['linear']['heldout_median_km_mean']:6.0f}km tr{s['linear']['train_r2_mean']:+.3f} | "
              f"MLP {s['mlp']['heldout_r2_mean']:+.4f}±{s['mlp']['heldout_r2_sd']:.4f} "
              f"{s['mlp']['heldout_median_km_mean']:6.0f}km tr{s['mlp']['train_r2_mean']:+.3f} "
              f"void {s['linear']['n_void']}/{s['mlp']['n_void']} | in-sample "
              f"{s['linear']['in_sample']['r2']:+.4f}/{s['mlp']['in_sample']['r2']:+.4f}"
              f"/47i {s['mlp_47i_recipe_in_sample']['r2']:+.4f} {s['mlp_47i_recipe_in_sample']['median_km']:.0f}km"
              f" | l2 {s['mlp']['l2']}", flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
