#!/usr/bin/env python3
"""
Read the Task 16 arms and print the inertness check first, then the sweep table.

  python3 scripts/report_cap_local.py --tag t16_n50

The inertness check is the gate: `rej%` is the share of k-NN candidate edges the cap
removes. Locality runs first, so the cap can only prune what locality already offered.
Near-zero rejection means the cap is not a design lever and k is carrying the structure.
"""
from __future__ import annotations
import argparse, glob, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"runs"/"aug19"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tag", required=True)
    p.add_argument("--spread", default=None)
    p.add_argument("--top", type=int, default=0)
    args = p.parse_args(argv)

    fs = sorted(glob.glob(str(OUT/"caplocal"/f"{args.tag}_w*.npz")))
    if not fs:
        raise SystemExit(f"no shards for {args.tag}")
    z0 = np.load(fs[0], allow_pickle=True)
    names = [str(x) for x in z0["names"]]
    S = lambda k: np.sum([np.load(f, allow_pickle=True)[k] for f in fs], axis=0)
    cand, rej, cap_sum = S("cand"), S("rej"), S("cap_sum")
    att, acc = S("attempts"), S("accept")
    lcc, reach, p95 = S("lcc"), S("reach"), S("p95hop")
    mx = np.max([np.load(f, allow_pickle=True)["maxhop"] for f in fs], axis=0)
    ssp, sed = S("s_split"), S("s_edges")
    lab, drawn = S("lab"), S("drawn")
    cnest = S("cnest"); cs = z0["cs"]
    spread = json.load(open(args.spread)) if args.spread else {}

    rows = []
    for i, nm in enumerate(names):
        rows.append(dict(
            name=nm, rej=float(rej[i] / max(1, cand[i])),
            cap_km=float(cap_sum[i] / max(1, att[i])),
            accept=float(acc[i] / max(1, att[i])),
            lcc=float(lcc[i] / max(1, att[i])),
            reach=float(reach[i] / max(1, att[i])),
            p95hop=float(p95[i] / max(1, att[i])), maxhop=float(mx[i]),
            s_split=(float(ssp[i] / sed[i]) if sed[i] else np.nan),
            spread=spread.get(nm, {}).get("spread_p95_p5", np.nan),
            cov=(lab[i] / np.maximum(drawn[i], 1)).tolist()))

    print("== cap rejection rate: share of k-NN candidate edges the cap removes ==")
    print(f"{'arm':>18s}{'rej%':>8s}{'cap km':>9s}{'accept%':>9s}{'lcc':>7s}"
          f"{'reach':>7s}{'p95hop':>8s}{'spread':>8s}{'s>3x':>7s}")
    print("-"*81)
    order = sorted(rows, key=lambda r: r["cap_km"])
    for r in order:
        print(f"{r['name']:>18s}{r['rej']*100:>8.2f}{r['cap_km']:>9.0f}"
              f"{r['accept']*100:>9.2f}{r['lcc']:>7.3f}{r['reach']:>7.3f}"
              f"{r['p95hop']:>8.0f}"
              f"{('-' if not np.isfinite(r['spread']) else f'{r[chr(115)+chr(112)+chr(114)+chr(101)+chr(97)+chr(100)]:.2f}'):>8s}"
              f"{('-' if not np.isfinite(r['s_split']) else f'{r[chr(115)+chr(95)+chr(115)+chr(112)+chr(108)+chr(105)+chr(116)]*100:.1f}'):>7s}")

    print("\n== are the c nearest inside the k nearest, at the smallest k = 6? ==")
    for i, c in enumerate(cs):
        print(f"  c={int(c)}: {cnest[i][0]/max(1,cnest[i][1])*100:6.2f}% of points")
    Path(OUT/f"cap_local_{args.tag}.json").write_text(json.dumps(rows, indent=2,
                                                                default=float))
    print(f"\nwrote {OUT}/cap_local_{args.tag}.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
