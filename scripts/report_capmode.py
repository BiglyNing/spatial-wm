#!/usr/bin/env python3
"""
The cap-size control: is the water-attributable share a function of the cap *definition*,
or only of the realized cap in km?

  python3 scripts/report_capmode.py

A larger cap admits more edges, removes sparsity-driven disconnection, and therefore
raises the water-attributable share mechanically. Sweeping alpha on the existing
subset-median arm traces that trivial curve. A per-edge arm earns a claim only if it
sits *above* that curve at matched realized cap -- otherwise it is a reparameterisation
of alpha and the current arm could reach the same place by being made more generous.

Longest hop is carried through every table on purpose. §19j's lesson is that acceptance
and connectivity gains arrive via hops that are not travel; a 2,000 km "hop" is a
percolation artefact, not a route.
"""
from __future__ import annotations
import argparse, glob, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"runs"/"aug19"
sys.path.insert(0, str(ROOT/"scripts"))
from report_sweep_nr import cell_stats, load          # noqa: E402


def collect():
    rows = []
    pats = [("median α=3", "t10_n*_r*"), ("median α=3", "t10x_n*_r*"),
            ("median α=3", "t10b_n*_r*"),
            ("local c4 max", "A_n*_r*"),
            ("local c4 max", "Bloc_n*_r*"), ("median α=3", "Bmed_n*_r*"),
            ("winlocal c4 max", "C_n*_r*"), ("median α-sweep", "D_n*_r*_a*")]
    seen = set()
    for mode, pat in pats:
        for f in sorted(glob.glob(str(OUT/"sweep"/f"{pat}_w0.npz"))):
            tag = Path(f).name[:-len("_w0.npz")]
            if tag in seen:
                continue
            seen.add(tag)
            try:
                a = cell_stats(load(tag), 3)
            except SystemExit:
                continue
            parts = tag.split("_")
            n = int([p for p in parts if p.startswith("n")][0][1:])
            r = float([p for p in parts if p.startswith("r")][0][1:])
            al = [p for p in parts if p.startswith("a") and p != "a"]
            rows.append(dict(tag=tag, mode=mode, n=n, radius=r,
                             alpha=(float(al[0][1:]) if al else None),
                             cap=a["cap_median"], capmean=a["cap"],
                             capspread=a.get("capspread"),
                             water=a["water_share"], water_sd=a["water_share_sd"],
                             accept=a["acceptance_of_nonempty"],
                             lcc=a["lcc_w"], lcc_i=a["lcc_i"], reach=a["reach_w"],
                             ncomp=a["ncomp_w"], maxhop=a["hop_longest"],
                             p95hop=a["hop_p95"], cost=a["cpu_s_per_accept"],
                             coverage=a["coverage"], codraw=a["codraw"],
                             nsub=a["nsub"], pool=a["pool"]))
    return rows


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default=str(OUT/"capmode_cells.json"))
    args = p.parse_args(argv)
    rows = collect()
    Path(args.out).write_text(json.dumps(rows, indent=2, default=float))
    print(f"{len(rows)} cells\n")
    print(f"{'mode':>17s}{'n':>5s}{'radius':>7s}{'cap km':>8s}{'sprd':>6s}"
          f"{'water%':>8s}{'+-':>5s}{'accept%':>9s}{'lcc':>7s}{'p95hop':>8s}"
          f"{'maxhop':>8s}")
    print("-"*98)
    for r in sorted(rows, key=lambda r: (r["mode"], r["n"], r["radius"],
                                         r["alpha"] or 0)):
        print(f"{r['mode']:>17s}{r['n']:>5d}{r['radius']:>7.0f}{r['cap']:>8.0f}"
              f"{(r['capspread'] or 0):>6.2f}{r['water']*100:>8.1f}"
              f"{(r['water_sd'] or 0)*100:>5.1f}{r['accept']*100:>9.2f}{r['lcc']:>7.3f}"
              f"{r['p95hop']:>8.0f}{r['maxhop']:>8.0f}")
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
