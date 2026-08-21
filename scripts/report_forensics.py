#!/usr/bin/env python3
"""
Read the filter forensics and say what each rejection is actually blocked by.

  python3 scripts/report_forensics.py --tag pop250k

The attribution is per attempt and paired: the same subset is solved once at W=50 and
once at W=infinity. A rejection that passes at W=infinity was cut by the water rule; one
that fails at both was cut by the point set under the length cap, and no water budget
touches it.
"""
from __future__ import annotations
import argparse, glob, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / "aug18"
COASTAL_KM = 25.0
RADIUS_EDGES = np.array([1500., 2100., 3000., 4200., 6000.])


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tag", required=True)
    p.add_argument("--n-cases", type=int, default=20)
    args = p.parse_args(argv)

    fs = sorted(glob.glob(str(OUT / "forensics" / f"{args.tag}_w*.npz")))
    if not fs:
        raise SystemExit(f"no forensics shards for {args.tag}")
    keys = ["status", "reach_w", "reach_inf", "centre_coast", "radius", "nsub",
            "n_iso_nowater", "n_iso_water", "src_coast", "mednn", "pool"]
    d = {k: np.concatenate([np.load(f)[k] for f in fs]) for k in keys}
    st = d["status"]
    rep = {"tag": args.tag, "attempts": int(len(st))}

    dis = st == 2
    water = dis & (d["reach_inf"] >= 0.5)
    print(f"{args.tag}: {len(st):,} attempts")
    print(f"  accepted                     {(st == 0).mean():7.2%}")
    print(f"  rejected, empty window       {(st == 1).mean():7.2%}")
    print(f"  rejected, disconnected       {dis.mean():7.2%}")
    print(f"  rejected, no detour          {(st == 3).mean():7.2%}")
    print(f"\nof the disconnected rejections ({dis.sum():,}):")
    print(f"  the water rule cut it        {water.sum()/dis.sum():7.2%}   "
          f"(passes at W = inf)")
    print(f"  the point set cut it         {1-water.sum()/dis.sum():7.2%}   "
          f"(fails at W = inf too)")
    rep["disconnected_water_explained"] = float(water.sum() / dis.sum())

    coastal = d["centre_coast"] <= COASTAL_KM
    print(f"\n{'':22s}{'coastal centre':>18s}{'inland centre':>16s}")
    for nm, sel in (("disconnected rate", dis),):
        print(f"  {nm:20s}{sel[coastal].mean():>17.2%}{sel[~coastal].mean():>16.2%}")
    wc = water[coastal & dis].sum() / max(1, (coastal & dis).sum())
    wi = water[~coastal & dis].sum() / max(1, (~coastal & dis).sum())
    print(f"  {'water-explained':20s}{wc:>17.2%}{wi:>16.2%}")
    rep["water_explained_coastal"] = float(wc)
    rep["water_explained_inland"] = float(wi)

    print(f"\nwater-explained share of disconnection, by window radius")
    print(f"{'radius km':>14s}{'coastal':>10s}{'inland':>10s}{'all':>10s}")
    by_r = {}
    for lo, hi in zip(RADIUS_EDGES[:-1], RADIUS_EDGES[1:]):
        m = dis & (d["radius"] >= lo) & (d["radius"] < hi)
        row = []
        for sel in (m & coastal, m & ~coastal, m):
            row.append(float(water[sel].sum() / max(1, sel.sum())))
        by_r[f"{lo:.0f}-{hi:.0f}"] = row
        print(f"{f'{lo:.0f}-{hi:.0f}':>14s}{row[0]:>9.1%}{row[1]:>10.1%}{row[2]:>10.1%}")
    rep["water_explained_by_radius"] = by_r

    print(f"\nhow the orphans are blocked (mean per disconnected attempt)")
    print(f"  no admissible edge of any kind      {d['n_iso_nowater'][dis].mean():.2f}")
    print(f"  had candidates, all water-blocked   {d['n_iso_water'][dis].mean():.2f}")
    rep["orphans_no_candidate"] = float(d["n_iso_nowater"][dis].mean())
    rep["orphans_water_blocked"] = float(d["n_iso_water"][dis].mean())

    # ---- the individual cases ----
    dumps = []
    for f in fs:
        dumps += json.loads(Path(str(f).replace(".npz", "_dumps.json")).read_text())
    cst = [x for x in dumps if x["centre"]["coast_km"] <= COASTAL_KM][:args.n_cases]
    inl = [x for x in dumps if x["centre"]["coast_km"] > COASTAL_KM][:args.n_cases]
    print(f"\n{len(cst)} rejected coastal windows and {len(inl)} rejected inland ones "
          f"(of {len(dumps)} dumped)")
    for nm, group in (("COASTAL", cst), ("INLAND", inl)):
        print(f"\n--- {nm} ---")
        print(f"{'centre':22s}{'r km':>6s}{'n':>4s}{'reach':>7s}{'W=inf':>7s}"
              f"{'comp':>6s}{'largest':>8s}{'orphans':>8s}{'same land':>11s}"
              f"{'no edge':>9s}{'wet-cut':>9s}")
        for x in group:
            print(f"{(x['centre']['name'][:18] + ' ' + x['centre']['country']):22s}"
                  f"{x['radius_km']:>6.0f}{x['n']:>4d}{x['reach_w']:>7.2f}"
                  f"{x['reach_inf']:>7.2f}{x['n_components']:>6d}"
                  f"{x['source_component_size']:>8d}{x['n_orphan']:>8d}"
                  f"{x['orphan_same_landmass']:>11d}{x['orphan_no_candidate_edge']:>9d}"
                  f"{x['orphan_water_blocked']:>9d}")
        same = sum(x["orphan_same_landmass"] for x in group)
        other = sum(x["orphan_other_landmass"] for x in group)
        wat = sum(x["orphan_water_blocked"] for x in group)
        noe = sum(x["orphan_no_candidate_edge"] for x in group)
        print(f"  totals: {same + other:,} orphans — {same:,} on the source's own "
              f"landmass, {other:,} on another; {noe:,} had no admissible edge at all, "
              f"{wat:,} had candidates that water cut")
        rep[f"cases_{nm.lower()}"] = dict(
            n=len(group), orphans_same_landmass=same, orphans_other_landmass=other,
            orphans_no_candidate=noe, orphans_water_blocked=wat,
            examples=[dict(centre=x["centre"]["name"], cc=x["centre"]["country"],
                           radius_km=x["radius_km"], reach_w=x["reach_w"],
                           reach_inf=x["reach_inf"], n_components=x["n_components"],
                           source_component=x["source_component_size"],
                           orphans=x["n_orphan"],
                           orphan_names=[o["name"] for o in x["orphans"][:6]])
                      for x in group])
    (OUT / f"forensics_{args.tag}.json").write_text(json.dumps(rep, indent=2,
                                                              default=float))
    print(f"\nwrote {OUT / f'forensics_{args.tag}.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
