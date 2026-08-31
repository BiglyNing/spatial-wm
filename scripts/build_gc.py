#!/usr/bin/env python3
"""
Dense great-circle matrix for one vocabulary, written as a raw `.npy` so the grid's
forty workers can memmap one shared copy instead of materialising forty.

  python3 scripts/build_gc.py --cities <parquet> --out runs/aug21/gc_pop15k.npy

Chunked over rows: the unchunked broadcast needs four V^2 float64 temporaries, which is
17 GB at V = 23,147 for a 2.1 GB answer.
"""
from __future__ import annotations
import argparse, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main(argv=None) -> int:
    from swm.geo import EARTH_R_KM
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cities", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--chunk", type=int, default=1024)
    a = p.parse_args(argv)
    df = pd.read_parquet(a.cities)
    lat = np.radians(df.lat.to_numpy(np.float64))
    lon = np.radians(df.lon.to_numpy(np.float64))
    V = len(df)
    out = np.lib.format.open_memmap(a.out, mode="w+", dtype=np.float32, shape=(V, V))
    clat, slat = np.cos(lat), np.sin(lat)
    for i0 in range(0, V, a.chunk):
        i1 = min(V, i0 + a.chunk)
        dlat = lat[i0:i1, None] - lat[None, :]
        dlon = lon[i0:i1, None] - lon[None, :]
        h = (np.sin(dlat / 2) ** 2
             + clat[i0:i1, None] * clat[None, :] * np.sin(dlon / 2) ** 2)
        out[i0:i1] = (2 * EARTH_R_KM * np.arcsin(np.sqrt(np.clip(h, 0, 1)))).astype(np.float32)
    out.flush()
    print(f"wrote {a.out}  V={V:,}  {Path(a.out).stat().st_size/2**30:.2f} GiB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
