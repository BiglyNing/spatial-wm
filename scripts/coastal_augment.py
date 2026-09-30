#!/usr/bin/env python3
"""
Coastal node augmentation as a stated geometric rule (Task 4).

  python3 scripts/coastal_augment.py --base-pop 250000

Rule, applied to the deduplicated GeoNames frame and to nothing else:

    admit any place with population >= 15,000 that lies within 25 km of a coastline
    whose opposite shore is within 50 km.

No curated list of straits, ports, or cities appears anywhere. "Opposite shore" is the
topological definition in `swm.coast` -- a different coastline ring, or the same ring
reached only by a shore walk at least ten times the straight line -- which is what stops
the rule from firing on every concave bay in the world.

City id bookkeeping. The vocabulary is normally a *prefix* of the population-sorted
deduplicated frame, which is what makes `city_id` stable across thresholds and keeps the
wet cache valid. Augmentation breaks the prefix, so the written index carries two
columns: `city_id`, the contiguous embedding-table row, and `global_id`, the row in the
full 22,879-city frame. The wet cache stays keyed on `global_id`, so every pair computed
so far remains valid. Analysis code must pass `global_id` to `WetCache`, never `city_id`.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from swm.cities import CityIndex, annotate, dedup_within_km, load_geonames  # noqa: E402
from swm.coast import Coastline  # noqa: E402

RAW, CACHE, RUNS = ROOT/"data"/"raw", ROOT/"data"/"cache", ROOT/"runs"


def coastal_flags(df: pd.DataFrame, coast: Coastline, coast_km: float,
                  gap_km: float, verbose=True):
    """Which rows satisfy the rule, plus the measured shore distance and gap."""
    lat = df.lat.to_numpy(); lon = df.lon.to_numpy()
    d_coast = coast.distance_km(lat, lon)
    near = np.where(d_coast <= coast_km)[0]
    if verbose:
        print(f"  {len(near):,} of {len(df):,} places within {coast_km:g} km of coast")
    idxs, _ = coast.nearest_point(lat[near], lon[near])
    gaps = np.full(len(df), np.nan)
    seen: dict[int, float | None] = {}
    for r, ci in zip(near, idxs):
        ci = int(ci)
        if ci not in seen:
            g, _ = coast.gap_km(ci, max_km=gap_km, min_km=1.0)
            seen[ci] = g
        if seen[ci] is not None:
            gaps[r] = seen[ci]
    ok = (d_coast <= coast_km) & np.isfinite(gaps) & (gaps <= gap_km)
    if verbose:
        print(f"  {int(ok.sum()):,} of those face an opposite shore within {gap_km:g} km")
    return ok, d_coast, gaps


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base-pop", type=int, default=250000)
    p.add_argument("--min-pop", type=int, default=15000)
    p.add_argument("--coast-km", type=float, default=25.0)
    p.add_argument("--gap-km", type=float, default=50.0)
    p.add_argument("--dedup-km", type=float, default=10.0)
    p.add_argument("--out", default=None)
    args = p.parse_args(argv)

    raw = load_geonames(RAW, "cities15000")
    ded = dedup_within_km(raw, args.dedup_km).reset_index(drop=True)
    ded["global_id"] = np.arange(len(ded), dtype=np.int32)
    print(f"deduplicated frame: {len(ded):,} places")

    coast = Coastline.load_or_build(RAW, CACHE, "50m", 2.0)
    ok, d_coast, gaps = coastal_flags(ded, coast, args.coast_km, args.gap_km)
    ded["d_coast_km"] = d_coast
    ded["shore_gap_km"] = gaps
    ded["coastal_rule"] = ok

    base = ded.population >= args.base_pop
    add = ok & (~base) & (ded.population >= args.min_pop)
    keep = base | add
    print(f"base (pop >= {args.base_pop:,}): {int(base.sum()):,}")
    print(f"added by rule:                  {int(add.sum()):,}")
    print(f"augmented vocabulary:           {int(keep.sum()):,}")

    out_df = ded[keep].sort_values(["population", "geonameid"],
                                   ascending=[False, True]).reset_index(drop=True)
    gid = out_df["global_id"].to_numpy().copy()
    out_df = out_df.drop(columns=["global_id", "coastal_rule"])
    out_df = annotate(out_df, 500.0, 3)
    out_df["global_id"] = gid
    out_df["added_by_rule"] = out_df.population < args.base_pop

    out = Path(args.out or CACHE /
               f"cities_cities15000_pop{args.base_pop}_coastaug.parquet")
    idx = CityIndex(out_df).save(out)
    print(f"wrote {out}  n={idx.n:,}  sha256 {idx.hash()[:16]}…")

    added = ded[add]
    by_cc = added.country.value_counts()
    print(f"\nwhere the {len(added):,} added nodes land -- top 20 countries")
    for cc, n in by_cc.head(20).items():
        print(f"  {cc}  {n:4d}")
    rep = dict(base_pop=args.base_pop, min_pop=args.min_pop, coast_km=args.coast_km,
               gap_km=args.gap_km, n_dedup=int(len(ded)), n_base=int(base.sum()),
               n_added=int(add.sum()), n_total=int(keep.sum()),
               index_path=str(out), index_sha256=idx.hash(),
               coast_hash=coast.hash, by_country={k: int(v) for k, v in by_cc.items()},
               added=[dict(name=str(r["name"]), country=str(r.country),
                           pop=int(r.population), lat=float(r.lat), lon=float(r.lon),
                           d_coast_km=float(r.d_coast_km),
                           shore_gap_km=float(r.shore_gap_km))
                      for _, r in added.sort_values("population",
                                                    ascending=False).iterrows()])
    (RUNS/"aug18"/f"coastal_augment_pop{args.base_pop}.json").write_text(
        json.dumps(rep, indent=2))
    print(f"\nwrote {RUNS/'aug18'/f'coastal_augment_pop{args.base_pop}.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
