#!/usr/bin/env python3
"""
Task 50 Stage 1 -- the set-blind gap, recomputed from scratch at the CURRENT operating
point on the CURRENT frozen exam.

Why this exists rather than reusing a number. The project has been quoting
"provable bound 96.2% / realisable pair-mean lookup 79.7% / model 73.8%" (§22). Those
three numbers do not share a provenance: 96.2/79.7 are the **pop>=250k frame, V=2,092**
arms of the Task 17 sweep, and 73.8 is the §5 model on the *old* n in [20,50] corpus.
§22d itself shows the bound falls to 83.5% at V=5,034 and says closing the rest needs a
larger vocabulary -- which is exactly the pop>=50k, V=9,521 frame that was then selected.
The figure has never been recomputed there. This does that.

Two constructions are already known to be degenerate (`task39_report.ceiling`):
  (b) fit and score the majority on the exam itself -> 0.9975, because each queried
      triple occurs exactly once in a 3,000-example exam and the "majority" is the label.
  (a) fit the majority on a 200k-example training sample, score on the frozen exam ->
      0.463 / 0.475 at 38%/33% coverage (`runs/t39_ceiling_only.json`).

(a) is the right construction and (a) at 200k examples is a **badly under-sampled
estimate of it**, not a bound: at that size the modal covered triple has been observed
ONCE, so the "majority" is a single coin flip and the estimator inherits the flip rate
rather than the bound. The fix is sample size, and the honest presentation is the bound
as a function of the recurrence threshold T *and* of the number of training examples
drawn -- §26c's standing rule, extended by `draw_oracle_sample.py`.

Sample sizes are chosen to be the ones the comparison actually needs:
  15,360,000 = 60,000 steps x 256 -- exactly what the baseline model was shown.
  30,720,000 = 120,000 steps x 256 -- exactly what this task's arms will be shown.
An adversary with the model's own data budget is the realisable lookup table; anything
larger is an estimate of the exact-knowledge bound.

Subcommands: prepare | tally | merge | score
"""
from __future__ import annotations
import argparse, json, os, socket, sys, time
from pathlib import Path
import numpy as np

ROOT = Path('/bigtemp/rnx2bc/spatial-wm'); sys.path.insert(0, str(ROOT/'src'))
from swm.locks import single_writer                                    # noqa: E402
from swm.stream import (FreshBatches, StreamSpec, split_centres,       # noqa: E402
                        load_packed, corpus_from_packed)
from swm.generate import GenConfig                                     # noqa: E402
from swm.graph import EdgeRules                                        # noqa: E402
from swm.evaluate import TripletSet                                    # noqa: E402

CACHE, RAW, RUNS = ROOT/'data'/'cache', ROOT/'data'/'raw', ROOT/'runs'
FRAME = 'cities_cities15000_wdedup_pop50000.parquet'
SHARED = RUNS/'t28_shared'
OUT = RUNS/'sep03'
ALPHA = 19.0247
SPLITS = ('seenwin', 'heldwin')


def _atomic_npz(path: Path, **arrs) -> None:
    # np.savez_compressed appends '.npz' unless the name already ends in it, so the
    # temp name must already end in .npz or os.replace moves a file that is not there.
    tmp = path.with_name(path.name + f'.tmp{os.getpid()}.npz')
    np.savez_compressed(tmp, **arrs)
    os.replace(tmp, path)


def build_spec(workers: int, seed: int, wet_cache: str) -> tuple[StreamSpec, int, np.ndarray]:
    import pandas as pd
    rules = EdgeRules(k=6, alpha=ALPHA, w_km=50., water_rule='max',
                      cap_mode='winlocal', cap_c=4, cap_f='max')
    cfg = GenConfig(n_min=250, n_max=250, pool_min=20, radius_km_lo=3000.,
                    radius_km_hi=3000., detour_tau=1.3, min_reach_frac=0.5)
    cities = CACHE/FRAME
    V = len(pd.read_parquet(cities, columns=['lat']))
    train_c, _ = split_centres(V, 0.10, seed=0)
    spec = StreamSpec(cities_path=cities, cache_dir=CACHE, raw_dir=RAW,
                      wet_cache_path=Path(wet_cache), rules=rules, cfg=cfg,
                      centres=train_c,
                      window_scales_stem=str(RUNS/'aug21'/'win_pop50k_r3000_c4'),
                      batch_size=512, n_max=250, seed=seed, n_workers=workers)
    return spec, V, train_c


# ------------------------------------------------------------------ prepare
def cmd_prepare(a):
    """Extract the (source, lo, hi) triples and (source, dest) pairs the exam queries."""
    import pandas as pd
    V = len(pd.read_parquet(CACHE/FRAME, columns=['lat']))
    tri_keys, pair_keys, meta = [], [], {}
    for split in SPLITS:
        packed = load_packed(SHARED/f'eval_{split}.npz')
        corpus = corpus_from_packed(packed, {'n_cities': V})
        ts = TripletSet.load(SHARED/f'triplets_{split}.npz')
        src = corpus.city_ids[np.arange(corpus.n_examples), corpus.source_pos.astype(int)]
        s = src[ts.example].astype(np.int64)
        b = corpus.city_ids[ts.example, ts.b].astype(np.int64)
        c = corpus.city_ids[ts.example, ts.c].astype(np.int64)
        lo, hi = np.minimum(b, c), np.maximum(b, c)
        tri_keys.append(s * V * V + lo * V + hi)
        # every (source, labelled destination) pair the exam scores on
        ii, jj = np.nonzero(corpus.valid)
        pair_keys.append(src[ii].astype(np.int64) * V + corpus.city_ids[ii, jj].astype(np.int64))
        meta[split] = {'n_triples': int(len(ts)),
                       'n_adversarial': int(ts.adversarial.sum()),
                       'n_examples': int(corpus.n_examples)}
        print(f'{split}: {len(ts):,} triples ({int(ts.adversarial.sum()):,} adversarial), '
              f'{len(ii):,} labelled (source,dest) slots')
    tri_key = np.unique(np.concatenate(tri_keys))
    pair_key = np.unique(np.concatenate(pair_keys))
    tri_s = (tri_key // (V * V)).astype(np.int32)
    order = np.argsort(tri_s, kind='stable')          # group triples by source city
    tri_key = tri_key[order]; tri_s = tri_s[order]
    src_start = np.searchsorted(tri_s, np.arange(V + 1), side='left').astype(np.int64)
    print(f'wanted: {len(tri_key):,} distinct triples over '
          f'{len(np.unique(tri_s)):,} distinct source cities; {len(pair_key):,} distinct pairs')
    OUT.mkdir(parents=True, exist_ok=True)
    _atomic_npz(OUT/'t50_wanted.npz', tri_key=tri_key, src_start=src_start,
                pair_key=pair_key, V=np.int64(V))
    (OUT/'t50_wanted.meta.json').write_text(json.dumps(
        {'V': int(V), 'n_triples': int(len(tri_key)), 'n_pairs': int(len(pair_key)),
         'splits': meta, 'alpha': ALPHA}, indent=2))
    return 0


# ------------------------------------------------------------------ tally
def cmd_tally(a):
    assert abs(ALPHA - 19.0247) < 1e-9
    w = np.load(OUT/'t50_wanted.npz')
    V = int(w['V']); tri_key = w['tri_key']; src_start = w['src_start']; pair_key = w['pair_key']
    tri_lo = ((tri_key % (V * V)) // V).astype(np.int64)
    tri_hi = (tri_key % V).astype(np.int64)
    nT, nP = len(tri_key), len(pair_key)
    n_lo = np.zeros(nT, np.int32); n_tot = np.zeros(nT, np.int32)
    p_n = np.zeros(nP, np.int64); p_sy = np.zeros(nP, np.float64); p_sy2 = np.zeros(nP, np.float64)
    # detour-ratio accumulation (§3.4): travel / great-circle on the training stream
    det_hist = np.zeros(400, np.int64)          # ratio in [1, 5), bin width 0.01
    det_n = np.zeros(1, np.int64); det_sum = np.zeros(1, np.float64)

    snaps = sorted(int(x) for x in a.snapshots.split(','))
    spec, Vc, train_c = build_spec(a.workers, a.seed, a.wet_cache)
    assert Vc == V, f'V mismatch {Vc} != {V}'
    host = socket.gethostname()
    tag = f'{a.shard}'
    print(f'[{host}] shard {tag} seed {a.seed}: {a.workers} workers, target '
          f'{snaps[-1]:,} examples, snapshots at {snaps}', flush=True)
    got, t0, si = 0, time.time(), 0
    with FreshBatches(spec) as stream:
        for batch in stream:
            cid = batch['city_ids']; nn = batch['n'].astype(np.int64)
            sp = batch['source_pos'].astype(np.int64); ld = batch['log_dist']
            val = batch['valid']; gc = batch['gc_km']
            B = len(nn)
            srcs = cid[np.arange(B), sp].astype(np.int64)
            # ---- pair means (vectorised over the whole batch) ----
            ii, jj = np.nonzero(val)
            keys = srcs[ii] * V + cid[ii, jj].astype(np.int64)
            idx = np.searchsorted(pair_key, keys)
            idx[idx >= nP] = 0
            hit = pair_key[idx] == keys
            if hit.any():
                h = idx[hit]; y = ld[ii, jj][hit].astype(np.float64)
                np.add.at(p_n, h, 1); np.add.at(p_sy, h, y); np.add.at(p_sy2, h, y * y)
            # ---- detour ratio on this batch ----
            g = gc[ii, jj]; ok = np.isfinite(g) & (g > 1.0)
            if ok.any():
                r = np.exp(ld[ii, jj][ok].astype(np.float64)) / g[ok]
                det_n[0] += len(r); det_sum[0] += r.sum()
                np.add.at(det_hist, np.clip(((r - 1.0) * 100).astype(np.int64), 0, 399), 1)
            # ---- triple orderings (only for examples whose source the exam queries) ----
            for e in range(B):
                s = srcs[e]
                lo_i, hi_i = src_start[s], src_start[s + 1]
                if hi_i <= lo_i:
                    continue
                m = val[e]
                ds = cid[e][m].astype(np.int64); ys = ld[e][m]
                o = np.argsort(ds, kind='stable'); ds = ds[o]; ys = ys[o]
                tl = tri_lo[lo_i:hi_i]; th = tri_hi[lo_i:hi_i]
                il = np.searchsorted(ds, tl); ih = np.searchsorted(ds, th)
                il_c = np.clip(il, 0, len(ds) - 1); ih_c = np.clip(ih, 0, len(ds) - 1)
                both = (ds[il_c] == tl) & (ds[ih_c] == th)
                if not both.any():
                    continue
                sl = np.arange(lo_i, hi_i)[both]
                n_tot[sl] += 1
                n_lo[sl] += (ys[il_c[both]] < ys[ih_c[both]])
            got += B
            while si < len(snaps) and got >= snaps[si]:
                _write_snap(a, tag, snaps[si], got, n_lo, n_tot, p_n, p_sy, p_sy2,
                            det_hist, det_n, det_sum, t0, host, stream)
                si += 1
            if si >= len(snaps):
                break
            if got % 51200 < 512:
                el = time.time() - t0
                print(f'  [{host}/{tag}] {got:,}  {got/el:,.0f} ex/s  '
                      f'stall {stream.stall_fraction:.3%}  eta '
                      f'{(snaps[-1]-got)/max(1,got/el)/60:.0f} min', flush=True)
    print(f'[{host}] shard {tag} DONE {got:,} examples in {(time.time()-t0)/60:.1f} min',
          flush=True)
    return 0


def _write_snap(a, tag, snap, got, n_lo, n_tot, p_n, p_sy, p_sy2, det_hist, det_n,
                det_sum, t0, host, stream):
    d = OUT/'t50_tally'; d.mkdir(parents=True, exist_ok=True)
    _atomic_npz(d/f'shard{tag}_{snap:09d}.npz',
                n_lo=n_lo, n_tot=n_tot, p_n=p_n, p_sy=p_sy, p_sy2=p_sy2,
                det_hist=det_hist, det_n=det_n, det_sum=det_sum,
                got=np.int64(got))
    (d/f'shard{tag}_{snap:09d}.meta.json').write_text(json.dumps(
        {'shard': tag, 'snapshot_target': int(snap), 'examples': int(got),
         'host': host, 'seed': int(a.seed), 'workers': int(a.workers),
         'elapsed_s': round(time.time() - t0, 1),
         'ex_per_s': round(got / max(1e-9, time.time() - t0), 1),
         'stall_fraction': round(stream.stall_fraction, 5),
         'alpha': ALPHA}, indent=2))
    print(f'  [{host}/{tag}] snapshot {snap:,} written ({got:,} examples, '
          f'{got/(time.time()-t0):,.0f} ex/s, stall {stream.stall_fraction:.3%})', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p0 = sub.add_parser('prepare'); p0.set_defaults(fn=cmd_prepare)
    p1 = sub.add_parser('tally'); p1.set_defaults(fn=cmd_tally)
    p1.add_argument('--shard', required=True)
    p1.add_argument('--seed', type=int, required=True)
    p1.add_argument('--workers', type=int, default=38)
    p1.add_argument('--snapshots', default='200000,1000000,2000000,4000000')
    p1.add_argument('--wet-cache', default='/tmp/rnx2bc_swm/wet_50m.sqlite')
    a = ap.parse_args()
    sys.exit(a.fn(a))
