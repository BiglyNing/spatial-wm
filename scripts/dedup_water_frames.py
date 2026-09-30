#!/usr/bin/env python3
"""
Task 9 stage 2/3 -- run the water-aware greedy and write the new vocabularies.

  python3 scripts/dedup_water_frames.py --max-water-km 1.0

Reads the pair water computed by `dedup_water_build.py`, reruns the greedy under the
refusal rule, and writes one parquet per population cut. Also emits the restoration
report: which places the old dry pass deleted across water, and which of them clear each
population cut on their own.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
RAW, CACHE, RUNS = ROOT/"data"/"raw", ROOT/"data"/"cache", ROOT/"runs"
OUT = RUNS/"aug19"
THRESHOLDS = [250_000, 100_000, 50_000, 15_001]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--max-water-km", type=float, default=1.0)
    p.add_argument("--dedup-km", type=float, default=10.0)
    args = p.parse_args(argv)

    from swm.cities import CityIndex, annotate, dedup_within_km
    from swm.dedup import dedup_within_km_water, merge_candidates
    sys.path.insert(0, str(ROOT/"scripts"))
    from dedup_water_build import sorted_raw

    df = sorted_raw()
    z = np.load(OUT/"dedup_pair_water.npz")
    ii, jj, gc, wsum, wmax = (z["ii"], z["jj"], z["gc"], z["wet_sum"], z["wet_max"])
    lut = {}
    for a, b, g, s, m in zip(ii, jj, gc, wsum, wmax):
        lut[(int(a), int(b))] = (float(g), float(s), float(m))

    def wet_max_of(a, b):
        return lut[(a, b) if a < b else (b, a)][2]

    # -- what the *old* dry pass did, so the restorations are attributable -----
    ka, kb, kgc = merge_candidates(df, args.dedup_km)
    kw = np.array([wet_max_of(int(a), int(b)) for a, b in zip(ka, kb)])
    crossing = kw > args.max_water_km
    print(f"dry pass: {len(ka):,} merges, {int(crossing.sum()):,} of them across "
          f">{args.max_water_km:g} km of water")

    old_dry = dedup_within_km(df, args.dedup_km)
    new_df, refused = dedup_within_km_water(df, wet_max_of, args.dedup_km,
                                            args.max_water_km)
    print(f"dry dedup: {len(old_dry):,} places   water-aware: {len(new_df):,} places "
          f"(+{len(new_df)-len(old_dry):,})")

    old_full = CityIndex.load(CACHE/"cities_cities15000.parquet").df
    old_gn = set(old_full.geonameid.to_numpy().tolist())
    restored = new_df[~new_df.geonameid.isin(old_gn)].copy()
    print(f"restored places: {len(restored):,}")

    # -- wet_key: keep the pair cache addressable ------------------------------
    old_row = {int(g): int(c) for g, c in zip(old_full.geonameid, old_full.city_id)}
    nxt = int(len(old_full))
    keys = []
    for g in new_df.geonameid.to_numpy():
        g = int(g)
        if g in old_row:
            keys.append(old_row[g])
        else:
            keys.append(nxt); nxt += 1
    new_df["wet_key"] = np.asarray(keys, dtype=np.int64)

    # coordinate table addressed by wet_key, so a WetCache miss on a restored place
    # resolves to the right point instead of running off the end of the old frame.
    coords = np.full((nxt, 2), np.nan)
    coords[old_full.city_id.to_numpy(), 0] = old_full.lat.to_numpy()
    coords[old_full.city_id.to_numpy(), 1] = old_full.lon.to_numpy()
    coords[new_df.wet_key.to_numpy(), 0] = new_df.lat.to_numpy()
    coords[new_df.wet_key.to_numpy(), 1] = new_df.lon.to_numpy()
    assert np.isfinite(coords).all(), "wet_key coordinate table has holes"
    np.savez_compressed(CACHE/"wetkey_coords.npz", lat=coords[:, 0], lon=coords[:, 1])

    # -- write the frames -------------------------------------------------------
    full_annot = annotate(new_df.copy())
    full_annot = full_annot.rename(columns={"wet_key": "global_id"})
    CityIndex(full_annot).save(CACHE/"cities_cities15000_wdedup.parquet")
    written = {}
    for t in THRESHOLDS:
        sub = new_df[new_df.population >= t].reset_index(drop=True).copy()
        a = annotate(sub).rename(columns={"wet_key": "global_id"})
        name = f"cities_cities15000_wdedup_pop{t if t != 15001 else 15000}.parquet"
        idx = CityIndex(a).save(CACHE/name)
        written[t] = dict(file=name, n=int(idx.n), sha256=idx.hash())
        print(f"  pop>={t:,}: {idx.n:,} cities  ({name})")

    # -- restoration report -----------------------------------------------------
    rep = {"max_water_km": args.max_water_km, "dedup_km": args.dedup_km,
           "raw_rows": int(len(df)),
           "dry_merges": int(len(ka)),
           "dry_merges_across_water": int(crossing.sum()),
           "n_dry_dedup": int(len(old_dry)), "n_water_dedup": int(len(new_df)),
           "n_restored": int(len(restored)),
           "refused_merges": len(refused),
           "frames": {str(k): v for k, v in written.items()}}

    # who absorbed each restored place under the dry pass
    absorber = {int(b): int(a) for a, b in zip(ka, kb)}
    wof = {int(b): float(w) for b, w in zip(kb, kw)}
    gcof = {int(b): float(g) for b, g in zip(kb, kgc)}
    rows = []
    name = df.name.to_numpy(); cc = df.country.to_numpy(); pop = df.population.to_numpy()
    for r in restored.itertuples():
        # locate this place's row in the sorted raw frame
        pass
    gn_to_raw = {int(g): i for i, g in enumerate(df.geonameid.to_numpy())}
    for g, nm, c, pp in zip(restored.geonameid, restored.name, restored.country,
                            restored.population):
        i = gn_to_raw[int(g)]
        a = absorber.get(i)
        rows.append(dict(name=str(nm), country=str(c), population=int(pp),
                         absorbed_by=(None if a is None else str(name[a])),
                         absorber_pop=(None if a is None else int(pop[a])),
                         separation_km=gcof.get(i), water_km=wof.get(i),
                         clears=[t for t in THRESHOLDS if pp >= t]))
    rows.sort(key=lambda r: -r["population"])
    rep["restored"] = rows
    rep["restored_by_threshold"] = {str(t): int(sum(r["population"] >= t for r in rows))
                                    for t in THRESHOLDS}
    (OUT/"task9_dedup_report.json").write_text(json.dumps(rep, indent=2))

    print("\nrestored places clearing each cut:")
    for t in THRESHOLDS:
        print(f"  pop >= {t:>7,}: {rep['restored_by_threshold'][str(t)]:>4d}")
    print(f"\ntop restorations by population:")
    print(f"{'place':22s}{'cc':4s}{'pop':>10s}{'absorbed by':22s}{'sep':>7s}{'water':>7s}")
    for r in rows[:30]:
        print(f"{r['name'][:21]:22s}{r['country']:4s}{r['population']:>10,}"
              f"{str(r['absorbed_by'])[:21]:22s}"
              f"{(r['separation_km'] or 0):>7.1f}{(r['water_km'] or 0):>7.1f}")
    print(f"\nwrote {OUT/'task9_dedup_report.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
