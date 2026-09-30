#!/usr/bin/env python3
"""
Split B report (§30b): does accuracy hold on pairs never supervised anywhere?

The question this answers, and the only one it answers: a model that has memorised
pair distances scores at chance on pairs it was never taught; a model assembling
distance from context in the set does not. The comparison is therefore *within a model*
— its accuracy on withheld pairs against its accuracy on supervised ones — not between
models, and not against any absolute threshold.

Both are scored on the same frozen eval sets, so the corpora match (§26h's labelling
rule). `seenwin`/`heldwin` are the unrestricted exams; `*_splitB` restrict candidate
destinations to withheld pairs.

Seed variance is printed wherever more than one seed exists, and any drop smaller than
it is reported as a non-difference (§30c).
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np

ROOT = Path('/bigtemp/rnx2bc/spatial-wm')
sys.path.insert(0, str(ROOT/'src'))
from swm.locks import single_writer, write_json_guarded          # noqa: E402


def collect(prefix: str, widths, arch: str) -> dict:
    out = {}
    for d in widths:
        seeds = {}
        for rd in sorted((ROOT/'runs').glob(f'{prefix}_d{d}_{arch}_seed*')):
            sp = rd/'summary.json'
            if not sp.exists():
                continue
            s = json.loads(sp.read_text())
            if 'seenwin_splitB' not in s:
                continue
            seeds[int(rd.name.split('seed')[-1])] = {
                k: s[k]['adversarial_triplet_acc']
                for k in ('seenwin', 'seenwin_splitB', 'heldwin', 'heldwin_splitB')}
        if seeds:
            out[d] = seeds
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--prefix', default='t39b')
    ap.add_argument('--widths', type=int, nargs='+', default=[16, 32, 64, 128])
    ap.add_argument('--fallback-sd', type=float, default=0.0287,
                    help="seed sd to use where a width has one seed; default is the "
                         "d16 task-metric spread measured in §29b")
    ap.add_argument('--out', default=str(ROOT/'runs'/'aug27'/'splitb_report.json'))
    a = ap.parse_args()

    with single_writer(a.out):
        rep = {'prefix': a.prefix, 'fallback_sd': a.fallback_sd, 'widths': {}}
        for arch in ('transformer', 'pairmlp'):
            got = collect(a.prefix, a.widths, arch)
            for d, seeds in got.items():
                rep['widths'].setdefault(str(d), {})[arch] = seeds

        print(f"{'d_e':>4} {'model':<12}{'seen':>8}{'seen_B':>9}{'drop':>8}"
              f"{'held':>8}{'held_B':>9}{'drop':>8}{'verdict':>26}")
        for d in sorted(rep['widths'], key=int):
            for arch in ('transformer', 'pairmlp'):
                seeds = rep['widths'][d].get(arch)
                if not seeds:
                    continue
                def m(k):
                    return float(np.mean([v[k] for v in seeds.values()]))
                sd = (float(np.std([v['seenwin'] for v in seeds.values()], ddof=1))
                      if len(seeds) > 1 else a.fallback_sd)
                ds, dh = m('seenwin')-m('seenwin_splitB'), m('heldwin')-m('heldwin_splitB')
                verdict = ("NON-DIFFERENCE (< seed sd)" if abs(ds) < sd
                           else f"drop = {abs(ds)/sd:.1f}x seed sd")
                print(f"{d:>4} {arch:<12}{m('seenwin'):>8.4f}{m('seenwin_splitB'):>9.4f}"
                      f"{ds:>+8.4f}{m('heldwin'):>8.4f}{m('heldwin_splitB'):>9.4f}"
                      f"{dh:>+8.4f}{verdict:>26}")
                rep['widths'][d][f'{arch}_summary'] = {
                    'n_seeds': len(seeds), 'seed_sd_used': sd,
                    'seenwin': m('seenwin'), 'seenwin_splitB': m('seenwin_splitB'),
                    'drop_seen': ds, 'drop_held': dh,
                    'non_difference': bool(abs(ds) < sd)}
        write_json_guarded(a.out, rep)
        print(f"\nwrote {a.out}")
        print("\nReading: a pair-level memoriser scores at CHANCE on *_splitB. A drop "
              "smaller than\nthe seed sd is a non-difference, not evidence of "
              "memorisation.")
    return 0


if __name__ == '__main__':
    sys.exit(main())
