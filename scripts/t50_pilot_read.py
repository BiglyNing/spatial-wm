#!/usr/bin/env python3
"""Read one pilot arm's history into a per-arm JSON, then collect them."""
from __future__ import annotations
import argparse, json, os, re, sys, glob
from pathlib import Path
import numpy as np
ROOT = Path('/bigtemp/rnx2bc/spatial-wm'); OUT = ROOT/'runs'/'sep03'/'t50_pilot'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-dir'); ap.add_argument('--tag'); ap.add_argument('--body')
    ap.add_argument('--wall', type=float); ap.add_argument('--host')
    ap.add_argument('--mem-file'); ap.add_argument('--exit-code', type=int)
    ap.add_argument('--collect', action='store_true'); ap.add_argument('--out')
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.collect:
        arms = {}
        for f in sorted(glob.glob(str(OUT/'*.json'))):
            d = json.loads(Path(f).read_text()); arms[d['tag']] = d
        Path(a.out).write_text(json.dumps({'arms': arms}, indent=2))
        print(json.dumps({'arms': arms}, indent=2))
        return 0
    rd = Path(a.run_dir)
    h = json.loads((rd/'history.json').read_text()) if (rd/'history.json').exists() else []
    cfg = json.loads((rd/'config.json').read_text()) if (rd/'config.json').exists() else {}
    # it/s from the LAST HALF of the history only: the first steps carry worker spin-up
    # and the first CUDA allocations, which is exactly the transient a 500-step pilot
    # would otherwise report as the steady state.
    steps = np.array([r['step'] for r in h], float)
    el = np.array([r['elapsed_s'] for r in h], float)
    st = np.array([r.get('gen_stall_fraction', float('nan')) for r in h], float)
    res = {'tag': a.tag, 'body': a.body, 'host': a.host, 'exit_code': a.exit_code,
           'wall_s': a.wall, 'n_history': len(h)}
    if len(steps) >= 4:
        k = len(steps)//2
        res['it_per_s_steady'] = float((steps[-1]-steps[k])/max(1e-9, el[-1]-el[k]))
        res['it_per_s_overall'] = float(steps[-1]/max(1e-9, el[-1]))
        res['stall_fraction_final'] = float(st[-1])
        res['final_train_loss'] = float(h[-1].get('train_loss', float('nan')))
    # Parse ONLY the "<n> MiB" field. The first draft took any integer on the line
    # and so reported the PID as the peak allocation (1,698,152 MiB on a 8 GiB card) --
    # a number that is well-formed, parses, and is not what it claims to be, which is the
    # §45f family. Anchored to the unit instead.
    mem = [int(x) for x in re.findall(r'(\d+)\s*MiB',
                                      open(a.mem_file).read())] \
        if (a.mem_file and os.path.exists(a.mem_file)) else []
    res['peak_gpu_mib'] = int(max(mem)) if mem else None
    if cfg:
        m = cfg.get('model', {})
        res['model'] = {k: m.get(k) for k in ('d_embed','d_model','n_layers','n_heads','d_ff')}
        sys.path.insert(0, str(ROOT/'src'))
        from swm.model import ModelConfig, SetTransformer, count_params
        cp = count_params(SetTransformer(ModelConfig(**m)))
        res['params'] = {'total': cp['total'], 'embedding': cp['embedding_table'],
                         'body': cp['rest']}
    for n in (60_000, 120_000):
        ips = res.get('it_per_s_steady')
        res[f'projected_h_{n//1000}k'] = round(n/ips/3600, 2) if ips else None
    (OUT/f'{a.tag}.json').write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
