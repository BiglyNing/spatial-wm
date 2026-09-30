#!/usr/bin/env python3
"""
Task 54 -- a3-STRICT targets.  The decisive test, at the disjointness the brief asks for.

The default a3 set draws a target's windows in corpus order, and windows that all contain
the same city necessarily overlap: measured, a held-out window shares 19.6% of its cities
with 1 training window and 75.0% with 10. At that overlap "a window of entirely different
cities" is not what is being tested, and "transfer improves with n_train" is partly
confounded with "the held-out window increasingly resembles the training windows".

So here the windows are CHOSEN. For each target city, three training windows are picked to
be mutually concentrated, and four held-out windows are picked to MINIMISE their overlap
with the union of the training three. Achievable overlap measured at 2-12% of the held-out
window's cities, against 42.4% for the unselected draw -- i.e. 88-98% of every held-out
window is cities the optimiser never saw.

Everything else is identical to `t54_prep.py`, and the overlap actually achieved is stored
in each target's metadata so the claim is auditable from the artifact.
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
import t53_common as C                                                  # noqa: E402
import t54_common as T                                                  # noqa: E402
import t54_prep as P                                                    # noqa: E402

OUTD = T.OUT / "t54_targets"
N_TRAIN, N_HELD = 3, 4


def choose(sets, n_cand=40):
    """(train_idx, held_idx, achieved_overlap). Train windows are chosen to be mutually
    concentrated and held-out windows to be maximally disjoint from their union."""
    n = min(len(sets), n_cand)
    O = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i != j:
                O[i, j] = len(sets[i] & sets[j]) / max(1, len(sets[j]))
    best = None
    for i in range(n):
        tr = [i] + list(np.argsort(-O[i])[:N_TRAIN - 1])
        tr = list(dict.fromkeys(tr))[:N_TRAIN]
        if len(tr) < N_TRAIN:
            continue
        U = set().union(*[sets[t] for t in tr])
        cand = [h for h in range(n) if h not in tr]
        ov = np.array([len(U & sets[h]) / max(1, len(sets[h])) for h in cand])
        order = np.argsort(ov)[:N_HELD]
        if len(order) < N_HELD:
            continue
        held = [cand[o] for o in order]
        score = float(ov[order].mean())
        if best is None or score < best[2]:
            best = (tr, held, score)
    return best


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-targets", type=int, default=12)
    ap.add_argument("--seed", type=int, default=154)
    a = ap.parse_args(argv)
    rng = np.random.default_rng(a.seed)
    tr = T.Truth("seenwin")
    M = P.win_city_matrix(tr)
    w = tr.w
    OUTD.mkdir(parents=True, exist_ok=True)
    cnt = np.zeros(w["idx"].n, int)
    for e in range(tr.corpus.n_examples):
        cnt[tr.ids_of(e)] += 1
    elig = np.nonzero(cnt >= 40)[0]
    reg = w["region"]
    picks, per = [], max(1, a.n_targets // max(1, len(np.unique(reg[elig]))))
    for r in np.unique(reg[elig]):
        pool = elig[reg[elig] == r]
        picks += list(rng.choice(pool, min(len(pool), per + 1), replace=False))
    picks = picks[:a.n_targets]
    t0 = time.time()
    for ci in picks:
        p = OUTD / f"a3strict_{int(ci):05d}.npz"
        if p.exists():
            continue
        es = np.nonzero((M == int(ci)).any(1))[0][:40]
        sets = [set(tr.ids_of(e).tolist()) for e in es]
        ch = choose(sets)
        if ch is None:
            continue
        tr_i, hd_i, ov = ch
        order = [es[i] for i in tr_i] + [es[i] for i in hd_i]   # train FIRST, held LAST
        ts = time.time()
        rows = []
        for e in order:
            ids = tr.ids_of(e)
            pos = int(np.nonzero(ids == int(ci))[0][0])
            _, d = tr.row_city(int(e), pos)
            rows.append((int(e), ids, d, tr.gc_row(ids, *w["latlon"][ci]), pos))
        P.pack(p, "a3strict", {"city": int(ci), "lat": float(w["latlon"][ci, 0]),
                               "lon": float(w["latlon"][ci, 1]), "region": int(reg[ci]),
                               "achieved_held_overlap": ov,
                               "n_train": N_TRAIN, "n_held": N_HELD,
                               "n_windows_avail": int(cnt[ci])}, rows)
        print(f"a3strict {ci} overlap={ov:.3f} {len(rows)}w {time.time()-ts:.1f}s", flush=True)
    tr.wet.commit()
    print(f"A3STRICT PREP DONE {time.time()-t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
