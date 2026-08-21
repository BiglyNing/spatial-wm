#!/usr/bin/env python3
"""
Flag vocabulary entries whose population is an administrative unit's, not a settlement's.

  python3 scripts/admin_flag.py --cities <parquet> --out runs/aug19/adminflag_<tag>.npz

Same rule §19a used: a place is flagged when its GeoNames population *exactly* equals
that of an A-class (administrative) GeoNames record within 25 km. Exact equality is a
lower bound -- it misses any case where the settlement record took an administrative
figure of a different vintage than the A-record -- so the flagged share is a floor on
how much of the vocabulary is administrative units carrying district centroids.

This exists as a script because the flags have to be recomputed for every vocabulary,
and the water-aware dedup produced new ones.
"""
from __future__ import annotations
import argparse, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
RAW = ROOT/"data"/"raw"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cities", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--radius-km", type=float, default=25.0)
    args = p.parse_args(argv)

    from sklearn.neighbors import BallTree
    from swm.cities import EARTH_R_KM

    adm = pd.read_csv(RAW/"geonames_adm"/"adm_records.tsv", sep="\t", header=None,
                      names=["geonameid", "name", "lat", "lon", "fcode", "cc", "pop"],
                      quoting=3, low_memory=False)
    adm = adm.dropna(subset=["lat", "lon", "pop"])
    adm = adm[adm["pop"] > 0].reset_index(drop=True)
    df = pd.read_parquet(args.cities)
    tree = BallTree(np.radians(adm[["lat", "lon"]].to_numpy(float)), metric="haversine")
    near = tree.query_radius(np.radians(df[["lat", "lon"]].to_numpy(float)),
                             r=args.radius_km / EARTH_R_KM)
    apop = adm["pop"].to_numpy()
    pop = df["population"].to_numpy()
    flag = np.array([bool(len(nb)) and bool((apop[nb] == pop[i]).any())
                     for i, nb in enumerate(near)])
    np.savez_compressed(args.out, admin=flag)
    print(f"{Path(args.cities).name}: {flag.sum():,}/{len(df):,} "
          f"({flag.mean():.1%}) carry an administrative population")
    by = (pd.DataFrame({"cc": df.country.to_numpy(), "f": flag})
          .groupby("cc").agg(n=("f", "size"), k=("f", "sum")))
    by = by[by.n >= 15].assign(frac=lambda d: d.k / d.n).sort_values("frac",
                                                                     ascending=False)
    print(by.head(8).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
