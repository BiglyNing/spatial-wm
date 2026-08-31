#!/usr/bin/env python3
"""
Task 39 report — the d_embed sweep at body 128×6 on the selected operating point.

Reports, per width:
  * adversarial triplet accuracy on both frozen eval sets (seenwin, heldwin);
  * the parameter-matched pair-MLP null's own accuracy at that width, and the
    transformer's MARGIN over it -- margins, not raw numbers, because the null moves
    with d_embed too and a raw column invites comparing the wrong pairs;
  * the margin over the set-blind ceiling, recomputed on THIS corpus, quoted with
    (triple population, recurrence threshold T, training-sample size) per §26c as
    extended in `scripts/draw_oracle_sample.py`;
  * linear and MLP probe R² on the embedding table, with shuffled-label controls --
    the linear/MLP GAP is the quantity of interest (§11a: a large gap means the reader
    supplied the computation), and selectivity guards against the reader simply having
    more input width to work with at d_embed=128 than at 16;
  * parameters split into embedding table and body.
"""
from __future__ import annotations
import argparse, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np, torch

ROOT = Path('/bigtemp/rnx2bc/spatial-wm'); sys.path.insert(0, str(ROOT/'src'))
from swm.cities import CityIndex                                    # noqa: E402
from swm.evaluate import TripletSet, triplet_accuracy               # noqa: E402
from swm.probes import blocked_folds, city_folds, run_probe         # noqa: E402
from swm.locks import single_writer, write_json_guarded             # noqa: E402
from swm.stream import corpus_from_packed, load_packed              # noqa: E402

CACHE, RUNS = ROOT/'data'/'cache', ROOT/'runs'
FRAME = CACHE/'cities_cities15000_wdedup_pop50000.parquet'


# ---------------------------------------------------------------- set-blind ceiling
def ceiling(train_corpus, T: int, n_query_examples: int = 20_000, seed: int = 7):
    """
    The provable set-blind bound on the training distribution.

    Two constructions were tried and both are degenerate; recording them because each
    looks reasonable until it is checked against a real set-blind model.

      (a) Fit the majority on a training sample, score it on the frozen exam. Returns
          0.34-0.46 -- *below chance*, and the pair-MLP null beats it, which is
          impossible for a ceiling. The exam's adversarial triples were selected
          conditional on their own subset, and a majority taken over other subsets does
          not predict that conditioning.
      (b) Fit and score on the exam itself. Returns 0.9975 at 100% coverage, because in
          a 3,000-example exam each queried triple occurs exactly *once*: the "majority"
          is the label, so the bound is trivially near 1.

    The bound is only meaningful where triples actually **recur**, which is what the
    recurrence threshold T is for. So it is computed as a property of the corpus: draw
    queries from the corpus, tally every co-occurrence of those triples across it, keep
    the triples seen at least T times, and take the majority's accuracy over those
    observations. That is what §26h's 63.87% at T=2 is, and it is the only form in which
    the number may be quoted -- always with (triple population, T, sample size), per
    §26c.

    Comparing this against a model's accuracy on the frozen exam is legitimate ONLY
    because exam and training stream come from the same generator, and even then it
    compares a bound on one sample against accuracy on another. §26h's rule stands: the
    pair (trained-on corpus, evaluated-on corpus) must be stated.
    """
    from swm.baselines import SetBlindTripletOracle
    from swm.evaluate import build_triplets
    rng = np.random.default_rng(seed)
    n_q = min(n_query_examples, train_corpus.n_examples)
    q_idx = np.sort(rng.choice(train_corpus.n_examples, n_q, replace=False))
    queries = build_triplets(train_corpus, q_idx, min_margin=0.10, per_example=10,
                             seed=seed)
    o = SetBlindTripletOracle().fit(train_corpus, train_corpus.valid, queries)

    keep = np.zeros(len(queries), bool)
    for i in range(len(queries)):
        e = int(queries.example[i])
        s = int(train_corpus.city_ids[e, int(train_corpus.source_pos[e])])
        b = int(train_corpus.city_ids[e, int(queries.b[i])])
        c = int(train_corpus.city_ids[e, int(queries.c[i])])
        lo, hi = (b, c) if b < c else (c, b)
        rec = o.counts.get((s, lo, hi))
        keep[i] = rec is not None and rec[1] >= T
    adv = queries.adversarial
    sel = keep & adv
    out = {'recurrence_threshold_T': T,
           'training_sample_examples': int(train_corpus.n_examples),
           'query_examples': int(n_q),
           'triple_population_adversarial': int(adv.sum()),
           'recurring_adversarial': int(sel.sum()),
           'recurrence_frac': float(sel.sum() / max(1, adv.sum()))}
    out['bound_adversarial'] = (o.score(train_corpus, queries, subset=sel)['acc_on_covered']
                                if sel.any() else None)
    out['bound_overall'] = (o.score(train_corpus, queries, subset=keep)['acc_on_covered']
                            if keep.any() else None)
    return out


# ---------------------------------------------------------------- per-run pieces
def embedding_of(run_dir: Path) -> np.ndarray | None:
    et = run_dir/'embedding_table.npy'
    if et.exists():
        return np.load(et)
    ck = run_dir/'ckpt_final.pt'
    if not ck.exists():
        return None
    d = torch.load(ck, map_location='cpu', weights_only=False)
    sd = d.get('model', d)
    for k in ('embed.weight',):
        if k in sd:
            return sd[k].float().numpy()
    return None


def params_of(run_dir: Path, V: int) -> dict:
    cfg = json.loads((run_dir/'config.json').read_text())
    if cfg.get('arch') == 'pairmlp':
        return {'total': int(cfg['n_params']),
                'embedding': V * int(cfg['d_embed']),
                'body': int(cfg['n_params']) - V * int(cfg['d_embed']),
                'd_embed': int(cfg['d_embed']), 'arch': 'pairmlp'}
    from swm.model import ModelConfig, SetTransformer, count_params
    m = cfg['model']
    cp = count_params(SetTransformer(ModelConfig(**m)))
    return {'total': cp['total'], 'embedding': cp['embedding_table'],
            'body': cp['rest'], 'd_embed': int(m['d_embed']), 'arch': 'transformer'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-prefix', default='t39')
    ap.add_argument('--shared', default=str(RUNS/'t28_shared'))
    ap.add_argument('--widths', type=int, nargs='+', default=[16, 32, 64, 128])
    ap.add_argument('--oracle-sample', default=str(RUNS/'t28_shared'/'oracle_sample.npz'))
    ap.add_argument('--T', type=int, nargs='+', default=[1, 2])
    ap.add_argument('--folds', type=int, default=3)
    ap.add_argument('--skip-probes', action='store_true')
    ap.add_argument('--skip-ceiling', action='store_true')
    ap.add_argument('--out', default=str(RUNS/'t39_report.json'))
    a = ap.parse_args()

    lock_ctx = single_writer(a.out)
    lock_ctx.__enter__()
    try:
        return _main(a)
    finally:
        lock_ctx.__exit__(None, None, None)


def _main(a):
    idx = CityIndex.load(FRAME); V = idx.n; xyz = idx.xyz
    sh = Path(a.shared)
    evals = {n: (corpus_from_packed(load_packed(sh/f'eval_{n}.npz'), {'n_cities': V}),
                 TripletSet.load(sh/f'triplets_{n}.npz'))
             for n in ('seenwin', 'heldwin')}

    train_corpus = None
    if not a.skip_ceiling and Path(a.oracle_sample).exists():
        train_corpus = corpus_from_packed(load_packed(Path(a.oracle_sample)),
                                          {'n_cities': V})
        print(f"ceiling sample: {train_corpus.n_examples:,} training examples")
    elif not a.skip_ceiling:
        print(f"note: {a.oracle_sample} missing -- ceiling omitted "
              f"(run scripts/draw_oracle_sample.py)")

    folds = {'random_cities': city_folds(V, a.folds, seed=0),
             'blocked_regions': blocked_folds(xyz, a.folds, seed=0)}

    report = {'V': V, 'body': '128x6', 'steps': 60000,
              'regime': 'fresh_per_batch', 'widths': {}}

    # ceiling is a property of the corpus, not of any model -- compute once
    if train_corpus is not None:
        # A property of the corpus, not of any exam or model -- computed once.
        report['bound'] = {}
        for T in a.T:
            c = ceiling(train_corpus, T)
            report['bound'][f'T{T}'] = c
            b = c['bound_adversarial']
            print(f"  set-blind bound T={T}: "
                  f"{'n/a' if b is None else round(b, 4)} on adversarial  "
                  f"(recurring {c['recurring_adversarial']:,}/"
                  f"{c['triple_population_adversarial']:,} = "
                  f"{c['recurrence_frac']:.1%}, sample "
                  f"{c['training_sample_examples']:,} examples)")

    for d in a.widths:
        w = {'d_embed': d, 'transformer_seeds': {}, 'null': None}
        for rd in sorted(RUNS.glob(f'{a.run_prefix}_d{d}_transformer_seed*')):
            if not (rd/'summary.json').exists():
                continue
            s = json.loads((rd/'summary.json').read_text())
            seed = int(rd.name.split('seed')[-1])
            w['transformer_seeds'][seed] = {
                'params': params_of(rd, V),
                **{ev: {'adversarial': s[ev]['adversarial_triplet_acc'],
                        'overall': s[ev]['overall_triplet_acc']} for ev in evals}}
            if not a.skip_probes:
                emb = embedding_of(rd)
                if emb is not None:
                    pr = {}
                    for sp, f in folds.items():
                        r = run_probe(emb, xyz, f, 'position_xyz',
                                      f'transformer_d{d}_s{seed}', sp)
                        pr[sp] = r.as_dict()
                    w['transformer_seeds'][seed]['probes'] = pr
        nd = RUNS/f'{a.run_prefix}_d{d}_pairmlp_seed0'
        if (nd/'summary.json').exists():
            s = json.loads((nd/'summary.json').read_text())
            w['null'] = {'params': params_of(nd, V),
                         **{ev: {'adversarial': s[ev]['adversarial_triplet_acc'],
                                 'overall': s[ev]['overall_triplet_acc']}
                            for ev in evals}}
            if not a.skip_probes:
                emb = embedding_of(nd)
                if emb is not None:
                    w['null']['probes'] = {
                        sp: run_probe(emb, xyz, f, 'position_xyz',
                                      f'null_d{d}', sp).as_dict()
                        for sp, f in folds.items()}
        report['widths'][str(d)] = w

    write_json_guarded(a.out, report)
    print(f"\nwrote {a.out}")
    render(report)


def render(rep):
    """
    Per-seed values, never means alone.

    The d16 task-metric seed spread is 5.5 points (§29b), so a mean with no spread beside
    it invites reading a 0.4-point difference as real. Every estimate here carries its
    seed sd where more than one seed exists, and differences smaller than it are marked
    as non-differences rather than reported as trends.
    """
    print(f"\n{'d_e':>4}{'params':>10}{'emb':>9}{'body':>9} | {'seen adv':>22} | "
          f"{'null':>8} | {'Δ null':>8}")
    prev = None
    for d, w in rep['widths'].items():
        seeds = w['transformer_seeds']
        if not seeds:
            continue
        p_ = next(iter(seeds.values()))['params']
        sv = [v['seenwin']['adversarial'] for v in seeds.values()]
        m, sd = float(np.mean(sv)), (float(np.std(sv, ddof=1)) if len(sv) > 1 else None)
        n = w.get('null')
        ns = n['seenwin']['adversarial'] if n else float('nan')
        spread = f"±{sd:.4f} (n={len(sv)})" if sd is not None else f"(n=1)      "
        print(f"{d:>4}{p_['total']:>10,}{p_['embedding']:>9,}{p_['body']:>9,} | "
              f"{m:>8.4f} {spread:<13} | {ns:>8.4f} | {m-ns:>+8.4f}")
        if len(sv) > 1:
            print(f"{'':>4}  seeds: " + ", ".join(
                f"s{k}={v['seenwin']['adversarial']:.4f}" for k, v in sorted(seeds.items())))
        if prev is not None:
            pm, psd = prev
            delta = m - pm
            pooled = max(x for x in (sd, psd, 0.0) if x is not None)
            verdict = ("NON-DIFFERENCE (< seed sd)" if pooled and abs(delta) < pooled
                       else f"{abs(delta)/pooled:.1f}x seed sd" if pooled else "")
            print(f"{'':>4}  vs previous width: {delta:+.4f}  {verdict}")
        prev = (m, sd)

    # ---- probes, per seed ------------------------------------------------
    any_probe = any('probes' in v for w in rep['widths'].values()
                    for v in w['transformer_seeds'].values())
    if not any_probe:
        return
    print(f"\n--- embedding probes, position_xyz, random_cities split ---")
    print("NOTE: linear R2 rises MECHANICALLY with d_embed (the reader is handed a wider")
    print("      input). Only the within-width transformer-vs-null contrast is sound;")
    print("      the cross-width trend is suggestive at best. (§29e)")
    print(f"{'d_e':>4} {'model':<14}{'linear':>9}{'mlp':>9}{'gap':>9}{'lin sel':>9}{'km med':>8}")
    for d, w in rep['widths'].items():
        gaps = []
        for seed, v in sorted(w['transformer_seeds'].items()):
            pr = v.get('probes', {}).get('random_cities')
            if not pr:
                continue
            gaps.append(pr['gap'])
            print(f"{d:>4} {'xformer s'+str(seed):<14}{pr['linear']:>9.4f}"
                  f"{pr['mlp']:>9.4f}{pr['gap']:>9.4f}{pr['linear_selectivity']:>9.4f}"
                  f"{pr['km_median']:>8.0f}")
        if len(gaps) > 1:
            print(f"{'':>4} {'  gap sd':<14}{'':>9}{'':>9}{np.std(gaps, ddof=1):>9.4f}"
                  f"   <- differences below this are non-differences")
        n = w.get('null', {})
        pr = (n or {}).get('probes', {}).get('random_cities')
        if pr:
            print(f"{d:>4} {'NULL':<14}{pr['linear']:>9.4f}{pr['mlp']:>9.4f}"
                  f"{pr['gap']:>9.4f}{pr['linear_selectivity']:>9.4f}{pr['km_median']:>8.0f}")
    # blocked-region split, which §30a made load-bearing
    print(f"\n--- blocked_regions split (global registration) ---")
    for d, w in rep['widths'].items():
        for seed, v in sorted(w['transformer_seeds'].items()):
            pr = v.get('probes', {}).get('blocked_regions')
            if pr:
                print(f"{d:>4} xformer s{seed}: linear {pr['linear']:+.4f}  "
                      f"mlp {pr['mlp']:+.4f}")
        pr = (w.get('null') or {}).get('probes', {}).get('blocked_regions')
        if pr:
            print(f"{d:>4} NULL       : linear {pr['linear']:+.4f}  mlp {pr['mlp']:+.4f}")


if __name__ == '__main__':
    main()
