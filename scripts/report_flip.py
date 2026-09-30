#!/usr/bin/env python3
"""Read the Task 12 paired flip analysis and characterise the flips."""
from __future__ import annotations
import argparse, glob, json, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"runs"/"aug19"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tag", default="t12")
    p.add_argument("--cities-a", default="data/cache/cities_cities15000_wdedup_pop250000.parquet")
    args = p.parse_args(argv)
    fs = sorted(glob.glob(str(OUT/"flip"/f"{args.tag}_w*.npz")))
    if not fs:
        raise SystemExit("no shards")
    d = {k: np.concatenate([np.load(f)[k] for f in fs])
         for k in np.load(fs[0]).files}
    sa, sb = d["status_a"], d["status_b"]
    have = (sa != 1) & (sb != 1)
    N = int(have.sum())
    print(f"paired attempts with a graph in both vocabularies: {N:,}")
    print(f"  acceptance  250k {(sa[have]==0).mean():.4%}   "
          f"100k {(sb[have]==0).mean():.4%}   "
          f"delta {((sb[have]==0).mean()-(sa[have]==0).mean())*100:+.2f} pp")
    lab = {0: "accept", 2: "disconnected", 3: "no_detour"}
    print("\n" + "250k vs 100k".rjust(16) + "".join(f"{lab[v]:>15s}" for v in (0, 2, 3)))
    for u in (0, 2, 3):
        row = "".join(f"{int(((sa==u)&(sb==v)&have).sum()):>15,}" for v in (0, 2, 3))
        print(f"{lab[u]:>16s}{row}")
    flip = have & (sa == 0) & (sb != 0)
    keep = have & (sa == 0) & (sb == 0)
    rev = have & (sa != 0) & (sb == 0)
    print(f"\naccept@250k -> reject@100k : {int(flip.sum()):,} "
          f"({flip.sum()/max(1,(have&(sa==0)).sum()):.1%} of 250k accepts)")
    print(f"reject@250k -> accept@100k : {int(rev.sum()):,}")

    print(f"\n{'group':>22s}{'lcc 250k':>10s}{'lcc 100k':>10s}{'reach 250k':>12s}"
          f"{'reach 100k':>12s}{'med 250k':>10s}{'med 100k':>10s}{'radius':>9s}"
          f"{'admin% 100k':>12s}")
    for name, m in (("flip accept->reject", flip), ("stay accepted", keep),
                    ("reverse rej->acc", rev), ("all paired", have)):
        print(f"{name:>22s}{np.nanmean(d['lcc_a'][m]):>10.3f}"
              f"{np.nanmean(d['lcc_b'][m]):>10.3f}"
              f"{np.nanmean(d['reach_a'][m]):>12.3f}"
              f"{np.nanmean(d['reach_b'][m]):>12.3f}"
              f"{np.nanmean(d['med_a'][m]):>10.0f}{np.nanmean(d['med_b'][m]):>10.0f}"
              f"{np.nanmean(d['radius'][m]):>9.0f}"
              f"{np.nanmean(d['adminf_b'][m])*100:>12.2f}")

    print("\nadministrative-population share of the subset, and of the orphans")
    for name, m in (("flip accept->reject", flip), ("stay accepted", keep),
                    ("all paired", have)):
        print(f"{name:>22s}  subset {np.nanmean(d['adminf_b'][m])*100:5.2f}%   "
              f"orphans {np.nanmean(d['adminorph_b'][m])*100:5.2f}%")

    # geography of the flips
    dfa = pd.read_parquet(args.cities_a)
    cc = dfa.country.to_numpy()
    for name, m in (("flip accept->reject", flip), ("stay accepted", keep)):
        v = pd.Series(cc[d["centre_a"][m]]).value_counts(normalize=True).head(8)
        print(f"\n{name}: window-centre country")
        print("  " + "  ".join(f"{k} {x:.1%}" for k, x in v.items()))

    cases = []
    for f in fs:
        pth = Path(str(f).replace(".npz", "_cases.json"))
        if pth.exists():
            cases += json.loads(pth.read_text())
    print(f"\n{len(cases)} dumped flip cases; first 6 orphan lists:")
    for c in cases[:6]:
        oo = c["orphans_b"]
        print(f"  centre {c['centre']} ({c['centre_cc']}) r={c['radius_km']:.0f} km "
              f"n={c['n']}  lcc {c['lcc_a']:.2f}->{c['lcc_b']:.2f}  "
              f"admin(orphans) {c['admin_frac_orphan_b']*100:.0f}%")
        print("     orphans: " + ", ".join(
            f"{o['name']}({o['cc']},{o['pop']//1000}k{'*' if o['admin'] else ''})"
            for o in oo[:8]))
    Path(OUT/f"flip_{args.tag}.json").write_text(json.dumps(
        dict(n_paired=N, flip=int(flip.sum()), reverse=int(rev.sum()),
             acc_a=float((sa[have]==0).mean()), acc_b=float((sb[have]==0).mean())),
        indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
