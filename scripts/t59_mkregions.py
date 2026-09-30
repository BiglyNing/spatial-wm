#!/usr/bin/env python3
"""
Task 59 -- the k-means partitions at cluster counts 5 / 20 / 50.

`task43_crossregion.Frame.region_labels` is ALREADY parameterised by k:

    KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(self.xyz)

so T3-20 and T3-50 need no change to any builder -- only a different region array.
This script makes that call directly (Frame.__init__ additionally loads the water mask
and wet cache, which region labelling does not touch) and ASSERTS that k=5 reproduces
the frozen `t43_region.npz` bit-for-bit, which is what licenses the claim that the
identical code path produced all three.

    python3 scripts/t59_mkregions.py
"""
from __future__ import annotations

import json, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from swm import frames as F                                       # noqa: E402
from swm.cities import CityIndex                                  # noqa: E402
from swm.locks import single_writer                               # noqa: E402

CACHE = ROOT / "data" / "cache"
FRAME = "cities_cities15000_wdedup_pop50000.parquet"
KS = (5, 20, 50)
FROZEN_K5_SHA = "da1ccf45741825eb"
# A rotation is DRAWN per region, not fitted, so cluster size cannot destabilise the
# construction itself. This floor is the downstream one: `task43_transfer.transfer_blocked`
# / `frames.diagonal` skip any region with fewer than MIN_CITIES cities, so a region below
# it contributes a chart that no within-region reader is ever fitted on.
MIN_CITIES = 40


def main() -> int:
    idx = CityIndex.load(CACHE / FRAME)
    xyz = idx.xyz
    from sklearn.cluster import KMeans

    ref = np.load(CACHE / "t43_region.npz", allow_pickle=True)
    rep = {"V": int(idx.n), "min_cities_floor": MIN_CITIES, "k": {}}
    for k in KS:
        r = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(xyz)
        cnt = np.bincount(r, minlength=k)
        if k == 5:
            same = bool(np.array_equal(r.astype(np.int16), ref["region"]))
            if not same:
                raise SystemExit("k=5 does NOT reproduce t43_region.npz -- path differs")
        out = CACHE / f"t59_region_k{k}.npz"
        with single_writer(out):
            np.savez(out, region=r.astype(np.int16), k=np.int64(k), seed=np.int64(0),
                     city_index_sha256=str(ref["city_index_sha256"]))
        rep["k"][str(k)] = {
            "sizes": sorted(cnt.tolist()), "min": int(cnt.min()), "max": int(cnt.max()),
            "median": float(np.median(cnt)), "mean": float(cnt.mean()),
            "n_below_min_cities": int((cnt < MIN_CITIES).sum()),
            "file": out.name, "sha256_16": F.sha256_file(out)[:16],
            "reproduces_frozen_k5": (k == 5),
        }
    rep["frozen_k5_sha"] = F.sha256_file(CACHE / "t43_region.npz")[:16]
    assert rep["frozen_k5_sha"] == FROZEN_K5_SHA
    o = ROOT / "runs" / "sep12" / "t59_regions.json"
    o.parent.mkdir(parents=True, exist_ok=True)
    o.write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))
    print(f"\nwrote {o}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
