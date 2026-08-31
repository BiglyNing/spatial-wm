#!/usr/bin/env python3
"""
Pre-build the Split B triplet exams once, under a lock.

Every arm of the sweep points at one shared exam directory. If eight arms start at the
same moment and each finds `triplets_seenwin_splitB.npz` missing, all eight build and
write it -- the exact unattended corruption the lockfile discipline exists to prevent,
and worse here because a half-written exam would silently make two arms incomparable.
Building them once, up front, removes the race rather than serialising it.
"""
from __future__ import annotations
import argparse, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT/'src'))
from swm.cities import CityIndex                                   # noqa: E402
from swm.evaluate import TripletSet, build_triplets                # noqa: E402
from swm.locks import single_writer                                # noqa: E402
from swm.splits import PairHoldout                                 # noqa: E402
from swm.stream import corpus_from_packed, load_packed             # noqa: E402

CACHE, RUNS = ROOT/'data'/'cache', ROOT/'runs'
FRAME = CACHE/'cities_cities15000_wdedup_pop50000.parquet'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--shared', default=str(RUNS/'t28_shared'))
    ap.add_argument('--frac', type=float, default=0.05)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    sh = Path(a.shared)
    V = CityIndex.load(FRAME).n
    ph = PairHoldout(V, a.frac, a.seed)
    print(f"Split B rule: {ph.as_dict()}")

    for name in ('seenwin', 'heldwin'):
        corpus = corpus_from_packed(load_packed(sh/f'eval_{name}.npz'), {'n_cities': V})
        hb = np.zeros_like(corpus.valid)
        for e in range(corpus.n_examples):
            k = int(corpus.n[e])
            hb[e, :k] = ph.mask_for_example(corpus.city_ids[e, :k],
                                            int(corpus.source_pos[e]))
        share = float((hb & corpus.valid).sum() / corpus.valid.sum())
        print(f"{name}: {share:.4f} of labelled positions are Split B "
              f"(target {a.frac:.4f})")
        for vname, pmask in ((name, ~hb), (f'{name}_splitB', hb)):
            tp = sh/f'triplets_{vname}.npz'
            if tp.exists():
                ts = TripletSet.load(tp)
                print(f"  {vname:<20} exists: {len(ts):,} "
                      f"({int(ts.adversarial.sum()):,} adversarial)")
                continue
            with single_writer(tp):
                if tp.exists():
                    continue
                ts = build_triplets(corpus, np.arange(corpus.n_examples),
                                    min_margin=0.10, per_example=40, seed=7,
                                    position_mask=pmask)
                ts.save(tp)
            print(f"  {vname:<20} built:  {len(ts):,} "
                  f"({int(ts.adversarial.sum()):,} adversarial)")
    print("### EXAMS READY")


if __name__ == '__main__':
    main()
