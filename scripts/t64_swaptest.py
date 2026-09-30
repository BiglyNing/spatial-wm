#!/usr/bin/env python3
"""
Task 64 Block C2 -- THE SWAP TEST: does the model treat the twins as the SAME PLACE?

Task 62 A3 measured the DISTANCE between twin rows and read a 0.2461 residual as "as far
apart as a real 10 km pair", concluding that a coordinate table cannot produce this. But
distance between rows is not the question the paper cares about, and a table holding
location in a few dimensions with unconstrained init noise in the rest produces the same
Euclidean distance while being FUNCTIONALLY identical. This block asks the functional
question directly.

THE TEST. In windows containing twin A, replace A's row with twin B's row and measure how
much the model's PREDICTIONS move. If the model treats the twins as the same point, the
substitution is invisible; if they are functionally distinct places, it moves predictions
as much as swapping in a genuinely different city does.

THE LADDER (the same one A3 used, which is what makes the number interpretable):
  * twin pairs               -- 0 km, the quantity under test
  * real pairs 10/50/200/600 km -- what a known displacement costs
  * SELF-SWAP (A with A)     -- must read EXACTLY zero; the test's own null
  * random-city swap         -- the ceiling

Both directions are run (A<-B and B<-A) and reported separately, since the twins have
different appearance histories.

REPORTED: median |delta log d-hat| over destinations, and the change in adversarial
accuracy restricted to AFFECTED windows.

ALSO: twin distance restricted to the TOP-GRADIENT SUBSPACE (Task 61's gradient-share
machinery). This tests the specific alternative -- if the twins differ only in dimensions
the computation IGNORES, they are close in the high-gradient subspace while far apart
overall.

  python3 scripts/t64_swaptest.py --run t62_dup_transformer_seed0
"""
from __future__ import annotations

import argparse, json, sys, time
from pathlib import Path

import numpy as np

ROOT = Path('/bigtemp/rnx2bc/spatial-wm'); sys.path.insert(0, str(ROOT/'src'))
import torch                                                            # noqa: E402

from swm.evaluate import TripletSet, triplet_accuracy                   # noqa: E402
from swm.model import ModelConfig, SetTransformer                       # noqa: E402
from swm.stream import load_packed, corpus_from_packed                  # noqa: E402
from swm.train import predict_corpus                                    # noqa: E402

CACHE, RUNS = ROOT/'data'/'cache', ROOT/'runs'
MANIFEST = RUNS/'sep15'/'t62_dup'/'dup_manifest.json'
OUT = RUNS/'sep25'
SPLITS = ('seenwin', 'heldwin')


def swapped_predictions(model, corpus, y_mean, y_std, device, remap):
    """predict_corpus with city ids remapped by `remap` (a dict old->new).

    The remap is applied to the ID TENSOR, not the table, so only the windows that
    actually contain the swapped city are touched and every other row is untouched.
    Returns (pred, affected_rows_mask).
    """
    ids_orig = corpus.city_ids.copy()
    ids_new = ids_orig.copy()
    for old, new in remap.items():
        ids_new[ids_orig == old] = new
    affected = (ids_new != ids_orig).any(axis=1)
    if not affected.any():
        # A SELF-SWAP changes no id, so nothing is "affected" by that test -- but the
        # control still has to be READ, and it must read exactly zero. Score it on the
        # windows the swap WOULD have touched (those containing any remapped city), so
        # the null passes through the identical code path as every other rung.
        touched = np.zeros(len(ids_orig), dtype=bool)
        for old in remap:
            touched |= (ids_orig == old).any(axis=1)
        affected = touched
        if not affected.any():
            return None, affected
    saved = corpus.city_ids
    try:
        corpus.city_ids = ids_new
        pred = predict_corpus(model, corpus, y_mean, y_std, device)
    finally:
        corpus.city_ids = saved
    return pred, affected


def delta_stats(base, pred, affected, corpus):
    """median |delta log d-hat| over DESTINATIONS in affected windows."""
    valid = corpus.valid.astype(bool) & affected[:, None]
    d = np.abs(pred[valid] - base[valid])
    d = d[np.isfinite(d)]
    if d.size == 0:
        return None
    return {'median_abs_delta_log': float(np.median(d)),
            'mean_abs_delta_log': float(d.mean()),
            'p90_abs_delta_log': float(np.percentile(d, 90)),
            'n_destinations': int(d.size),
            'n_affected_windows': int(affected.sum())}


def acc_on(pred, ts, mask_tri):
    if mask_tri.sum() == 0:
        return None
    return triplet_accuracy(pred, ts, mask_tri)


def triples_touching(ts, affected_windows, corpus):
    """Triples whose example index sits in an affected window."""
    ex = getattr(ts, 'example', None)
    if ex is None:
        for name in ('ex_idx', 'examples', 'eidx', 'example_idx'):
            ex = getattr(ts, name, None)
            if ex is not None:
                break
    if ex is None:
        return None
    return affected_windows[np.asarray(ex).astype(np.int64)]


def gradient_subspace(model, corpus, device, y_mean, y_std, n_windows=256,
                      seed=0) -> np.ndarray:
    """Per-dimension gradient share on the embedding table (Task 61's machinery).

    Accumulates |d loss / d E| over a sample of windows and returns the mean absolute
    gradient per embedding DIMENSION, which ranks dimensions by how much the computation
    actually uses them.
    """
    model.train()
    rng = np.random.default_rng(seed)
    order = rng.permutation(corpus.n_examples)[:n_windows]
    acc = torch.zeros(model.embed.weight.shape[1], device=device)
    nb = 0
    for i in range(0, len(order), 32):
        batch = order[i:i+32]
        n = int(corpus.n[batch].max())
        ids = torch.from_numpy(corpus.city_ids[batch, :n].astype(np.int64)).to(device)
        pad = torch.from_numpy(corpus.city_ids[batch, :n] >= 0).to(device)
        src = torch.zeros_like(pad)
        src[torch.arange(len(batch)), torch.from_numpy(
            corpus.source_pos[batch].astype(np.int64))] = True
        y = torch.from_numpy(
            ((corpus.log_dist[batch, :n] - y_mean)/y_std).astype(np.float32)).to(device)
        m = torch.from_numpy(corpus.valid[batch, :n].astype(bool)).to(device)
        model.zero_grad(set_to_none=True)
        p = model(ids, src, pad)
        loss = (((p - y)[m])**2).mean()
        loss.backward()
        g = model.embed.weight.grad
        if g is not None:
            acc += g.abs().sum(0)
            nb += 1
    model.zero_grad(set_to_none=True); model.eval()
    return (acc/max(nb, 1)).detach().cpu().numpy()


def pair_distances(E, pairs, dims=None):
    a = np.array([p[0] for p in pairs]); b = np.array([p[1] for p in pairs])
    Ea, Eb = E[a], E[b]
    if dims is not None:
        Ea, Eb = Ea[:, dims], Eb[:, dims]
    euc = np.linalg.norm(Ea - Eb, axis=1)
    cos = ((Ea*Eb).sum(1) /
           (np.linalg.norm(Ea, axis=1)*np.linalg.norm(Eb, axis=1) + 1e-12))
    return {'euclidean_mean': float(euc.mean()),
            'euclidean_median': float(np.median(euc)),
            'cosine_mean': float(cos.mean()), 'n': len(pairs)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', default='t62_dup_transformer_seed0')
    ap.add_argument('--shared', default='t62dup_shared')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--n-pairs', type=int, default=50,
                    help='pairs per band to swap (twins use all 150)')
    ap.add_argument('--grad-windows', type=int, default=256)
    ap.add_argument('--top-dims', type=int, default=8)
    ap.add_argument('--out', default=None)
    a = ap.parse_args(argv)

    run_dir = RUNS/a.run
    shared = RUNS/a.shared
    ck = torch.load(run_dir/'ckpt_final.pt', map_location='cpu', weights_only=False)
    cfg = json.loads((run_dir/'config.json').read_text())
    model = SetTransformer(ModelConfig(**ck['config']))
    model.load_state_dict(ck['model']); model.eval().to(a.device)
    V = ck['config']['n_cities']
    E = ck['model']['embed.weight'].numpy().astype(np.float64)
    y_mean, y_std = cfg['y_mean'], cfg['y_std']

    man = json.loads(MANIFEST.read_text())
    twin_pairs = [tuple(int(x) for x in p) for p in man['duplicate_pairs']]
    controls = man['control_bands']
    rng = np.random.default_rng(4242)

    res = {'task': 64, 'block': 'C2', 'run': a.run,
           'checkpoint_step': int(ck.get('step', -1)),
           'trained_on': 'fresh draws from the 8,704 DUP training centres',
           'evaluated_on': f'{a.shared} (A3 owns its own exam, 7-entry config diff)',
           'n_twin_pairs': len(twin_pairs), 'device': a.device,
           'a3_reference': {'twin_euclid_step0': 0.2266, 'twin_euclid_60k': 0.2461}}

    # ---------------- the swap ladder, on each split ----------------
    for split in SPLITS:
        packed = load_packed(shared/f'eval_{split}.npz')
        corpus = corpus_from_packed(packed, {'n_cities': V})
        ts = TripletSet.load(shared/f'triplets_{split}.npz')
        base = predict_corpus(model, corpus, y_mean, y_std, a.device)
        cell = {}

        def run_ladder(name, pairs, direction):
            # direction 'fwd' -> in windows containing p[0], use p[1]'s row
            remap = {}
            for p in pairs:
                src, dst = (p[0], p[1]) if direction == 'fwd' else (p[1], p[0])
                remap[src] = dst
            pred, affected = swapped_predictions(
                model, corpus, y_mean, y_std, a.device, remap)
            if pred is None:
                return {'note': 'no affected windows'}
            st = delta_stats(base, pred, affected, corpus)
            tri = triples_touching(ts, affected, corpus)
            if tri is not None and tri.sum() > 0:
                adv = np.asarray(ts.adversarial).astype(bool) & tri
                st['adv_acc_base_affected'] = acc_on(base, ts, adv)
                st['adv_acc_swapped_affected'] = acc_on(pred, ts, adv)
                if st['adv_acc_base_affected'] is not None:
                    st['adv_acc_delta'] = (st['adv_acc_swapped_affected']
                                           - st['adv_acc_base_affected'])
                st['n_adv_triples_affected'] = int(adv.sum())
            return st

        # twins, both directions
        cell['twin_fwd'] = run_ladder('twin', twin_pairs, 'fwd')
        cell['twin_rev'] = run_ladder('twin', twin_pairs, 'rev')

        # SELF-SWAP: must be exactly zero. The test's own null.
        self_pairs = [(p[0], p[0]) for p in twin_pairs]
        cell['self_swap'] = run_ladder('self', self_pairs, 'fwd')

        # the km ladder
        for band, c in controls.items():
            pr = [tuple(int(x) for x in q) for q in c['pairs']][:a.n_pairs]
            cell[f'real_{band}'] = run_ladder(band, pr, 'fwd')

        # random-city ceiling: swap each twin-parent with a random unrelated city
        base_ids = np.array([p[0] for p in twin_pairs])
        rand_partner = rng.choice(man['V_before'], size=len(base_ids), replace=False)
        rand_pairs = [(int(x), int(y)) for x, y in zip(base_ids, rand_partner)
                      if int(x) != int(y)]
        cell['random_city'] = run_ladder('random', rand_pairs, 'fwd')

        res[split] = cell
        t = cell['twin_fwd']; s = cell['self_swap']; r = cell['random_city']
        print(f"[{split}] twin {t.get('median_abs_delta_log'):.5f} | "
              f"10km {cell['real_10km'].get('median_abs_delta_log'):.5f} | "
              f"random {r.get('median_abs_delta_log'):.5f} | "
              f"self {s.get('median_abs_delta_log')}", flush=True)

    # ---------------- twin distance in the TOP-GRADIENT subspace ----------------
    packed = load_packed(shared/'eval_seenwin.npz')
    corpus = corpus_from_packed(packed, {'n_cities': V})
    t0 = time.time()
    gshare = gradient_subspace(model, corpus, a.device, y_mean, y_std,
                               n_windows=a.grad_windows)
    order = np.argsort(gshare)[::-1]
    top = order[:a.top_dims]; bot = order[-a.top_dims:]
    tot = float(gshare.sum())
    res['gradient_subspace'] = {
        'n_windows': a.grad_windows, 'top_dims': top.tolist(),
        'bottom_dims': bot.tolist(), 'd_embed': int(E.shape[1]),
        'grad_share_top': float(gshare[top].sum()/tot) if tot else None,
        'grad_share_bottom': float(gshare[bot].sum()/tot) if tot else None,
        'seconds': time.time()-t0,
        'ladder_full_64d': {
            'twins': pair_distances(E, twin_pairs),
            **{f'real_{b}': pair_distances(
                E, [tuple(int(x) for x in q) for q in c['pairs']])
               for b, c in controls.items()}},
        'ladder_top_gradient': {
            'twins': pair_distances(E, twin_pairs, dims=top),
            **{f'real_{b}': pair_distances(
                E, [tuple(int(x) for x in q) for q in c['pairs']], dims=top)
               for b, c in controls.items()}},
        'ladder_bottom_gradient': {
            'twins': pair_distances(E, twin_pairs, dims=bot),
            **{f'real_{b}': pair_distances(
                E, [tuple(int(x) for x in q) for q in c['pairs']], dims=bot)
               for b, c in controls.items()}},
    }

    OUT.mkdir(parents=True, exist_ok=True)
    out = Path(a.out) if a.out else OUT/f't64_swaptest_{a.run}.json'
    out.write_text(json.dumps(res, indent=2))
    print(f'\nwrote {out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
