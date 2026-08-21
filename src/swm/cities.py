"""
Point set construction (§3.1).

GeoNames dump -> deduplicated, frozen city index.

The output of this module is the model's *vocabulary*: `city_id` is the row index
into the embedding table. It must be deterministic given the GeoNames dump, because a
nondeterministic index silently invalidates every cached water computation and every
generated shard. Determinism here comes from sorting by (population desc, geonameid asc)
before the greedy dedup pass -- geonameid breaks population ties, so there is no
dependence on file order or hash iteration.
"""

from __future__ import annotations

import hashlib
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

EARTH_R_KM = 6371.0088

# GeoNames "cities" dump column order, per
# https://download.geonames.org/export/dump/readme.txt
GEONAMES_COLS = [
    "geonameid", "name", "asciiname", "alternatenames", "lat", "lon",
    "feature_class", "feature_code", "country", "cc2", "admin1", "admin2",
    "admin3", "admin4", "population", "elevation", "dem", "timezone",
    "modification_date",
]


def lonlat_to_xyz(lon_deg, lat_deg) -> np.ndarray:
    """Unit-sphere position -- the primary probe target (§7.2)."""
    lon = np.radians(np.asarray(lon_deg, dtype=np.float64))
    lat = np.radians(np.asarray(lat_deg, dtype=np.float64))
    return np.stack([np.cos(lat) * np.cos(lon),
                     np.cos(lat) * np.sin(lon),
                     np.sin(lat)], axis=-1)


def _radians_latlon(df: pd.DataFrame) -> np.ndarray:
    """BallTree(metric='haversine') wants (lat, lon) in radians, in that order."""
    return np.radians(df[["lat", "lon"]].to_numpy(dtype=np.float64))


def load_geonames(raw_dir: Path, name: str = "cities15000") -> pd.DataFrame:
    """Read the extracted (or still-zipped) GeoNames dump."""
    txt = raw_dir / name / f"{name}.txt"
    if txt.exists():
        src = txt
    else:
        zpath = raw_dir / f"{name}.zip"
        if not zpath.exists():
            raise FileNotFoundError(
                f"neither {txt} nor {zpath} exists -- run scripts/download_data.py")
        with zipfile.ZipFile(zpath) as z:
            z.extractall(raw_dir / name)
        src = txt

    df = pd.read_csv(src, sep="\t", names=GEONAMES_COLS, dtype={"admin1": str,
                                                                "admin2": str},
                     quoting=3, low_memory=False)
    df = df[["geonameid", "name", "country", "lat", "lon", "population"]].copy()
    df = df.dropna(subset=["lat", "lon"])
    df["population"] = df["population"].fillna(0).astype("int64")
    return df


def dedup_within_km(df: pd.DataFrame, radius_km: float = 10.0) -> pd.DataFrame:
    """
    Greedy dedup: sort by population desc, keep a city unless a already-kept city
    lies within `radius_km`.

    Deterministic given the dump (see module docstring). O(n log n) via a BallTree
    radius query -- the naive pairwise version is 26k^2 and unnecessary.
    """
    df = df.sort_values(["population", "geonameid"],
                        ascending=[False, True]).reset_index(drop=True)
    tree = BallTree(_radians_latlon(df), metric="haversine")
    neighbours = tree.query_radius(_radians_latlon(df), r=radius_km / EARTH_R_KM)

    keep = np.zeros(len(df), dtype=bool)
    suppressed = np.zeros(len(df), dtype=bool)
    for i in range(len(df)):
        if suppressed[i]:
            continue
        keep[i] = True
        # everything within radius of a kept city is absorbed into it
        suppressed[neighbours[i]] = True
        suppressed[i] = True
    return df[keep].reset_index(drop=True)


def annotate(df: pd.DataFrame, density_radius_km: float = 500.0,
             n_strata: int = 3) -> pd.DataFrame:
    """Add xyz, nearest-neighbour distance, local density, and density stratum."""
    xyz = lonlat_to_xyz(df["lon"].to_numpy(), df["lat"].to_numpy())
    df["x"], df["y"], df["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]

    tree = BallTree(_radians_latlon(df), metric="haversine")

    # k=2 because the first neighbour of a point is itself
    dist, _ = tree.query(_radians_latlon(df), k=2)
    df["nn_dist_km"] = dist[:, 1] * EARTH_R_KM

    counts = tree.query_radius(_radians_latlon(df),
                              r=density_radius_km / EARTH_R_KM, count_only=True)
    df["local_density"] = counts.astype("int32") - 1  # exclude self

    # Quantile bins.  `rank(method='first')` keeps the bins well-defined when many
    # cities share a density value (common in sparse regions, where the count is 0).
    df["density_stratum"] = pd.qcut(df["local_density"].rank(method="first"),
                                    q=n_strata, labels=False).astype("int8")

    df.insert(0, "city_id", np.arange(len(df), dtype="int32"))
    return df


@dataclass
class CityIndex:
    """The frozen vocabulary. `df.city_id` is the embedding-table row index."""
    df: pd.DataFrame
    path: Path | None = None

    @property
    def n(self) -> int:
        return len(self.df)

    @property
    def latlon_rad(self) -> np.ndarray:
        return _radians_latlon(self.df)

    @property
    def xyz(self) -> np.ndarray:
        return self.df[["x", "y", "z"]].to_numpy(dtype=np.float64)

    def tree(self) -> BallTree:
        return BallTree(self.latlon_rad, metric="haversine")

    def hash(self) -> str:
        """
        Content hash -- goes into every shard's metadata (§3.5).

        Deliberately hashes the *vocabulary content* (city_id order + identity +
        position), not the parquet bytes: parquet writes are not byte-reproducible
        across pandas/pyarrow versions, so a file hash would report a spurious
        provenance mismatch for an identical index.
        """
        key = np.ascontiguousarray(
            self.df[["city_id", "geonameid", "lat", "lon"]].to_numpy(dtype=np.float64))
        return hashlib.sha256(key.tobytes()).hexdigest()

    @classmethod
    def load(cls, path: Path) -> "CityIndex":
        return cls(pd.read_parquet(path), path=path)

    def save(self, path: Path) -> "CityIndex":
        path.parent.mkdir(parents=True, exist_ok=True)
        self.df.to_parquet(path, index=False)
        self.path = path
        return self


def load_for_corpus(meta: dict, cache_dir: Path, verify: bool = True) -> CityIndex:
    """
    Load the city index a corpus was generated against, named by its own metadata.

    `verify` re-checks the content hash. A mismatch means the corpus was built against a
    different vocabulary, so every `city_id` in it points at the wrong row -- the same
    class of failure the shard provenance check catches, and equally not to be resolved
    by removing the check.
    """
    name = meta.get("city_index")
    if not name:
        raise KeyError("corpus metadata names no city index -- it cannot be resolved")
    idx = CityIndex.load(Path(cache_dir) / name)
    want = meta.get("city_index_sha256")
    if verify and want and idx.hash() != want:
        raise ValueError(
            f"city index {name} hashes to {idx.hash()[:16]}… but the corpus was built "
            f"against {want[:16]}…. Regenerate the corpus; do not skip the check.")
    return idx


def build(raw_dir: Path, out_path: Path, name: str = "cities15000",
          dedup_km: float = 10.0, density_radius_km: float = 500.0,
          n_strata: int = 3, max_cities: int | None = None,
          min_population: int | None = None, verbose: bool = True) -> CityIndex:
    """
    Two ways to set the vocabulary, both of which are §3.1's population threshold X:

      `min_population` -- keep every city at or above a stated population. This is the
        threshold X directly, and it is the one to prefer: the cut is a round, reportable
        number ("every city of 100,000 or more") rather than an arbitrary rank, and it
        reproduces exactly from the dump without knowing how many cities survived dedup.
      `max_cities` -- keep the top N by population, which sets X implicitly to whatever
        the Nth city happens to have. Retained because the earlier corpora were built
        this way.

    Either way the result is a *prefix* of the population-sorted deduped index, so
    `city_id` is stable across vocabulary sizes and a water cache computed at one size
    stays valid at another. Do not change that property: every cached wet_km and every
    generated shard is keyed on city_id.

    Vocabulary size is not a cosmetic knob. The §10 memorization defence requires the
    *same pair* to be labelled in several different subsets, and the set-blind oracle
    of §5 is only defined for pairs it has seen more than once. Both require the space
    of co-occurring pairs to be small relative to the number of labelled observations
    in the corpus. See `scripts/sweep_corpus.py` and §3.7 of IMPLEMENTATION.md for the
    sizing rule; at 22,879 cities the pair space is so large that pairs never recur and
    the oracle degenerates to zero error.
    """
    df = load_geonames(raw_dir, name)
    if verbose:
        print(f"  loaded {len(df):,} rows from {name}")
    df = dedup_within_km(df, dedup_km)
    if verbose:
        print(f"  {len(df):,} remain after {dedup_km:g} km dedup")
    # both cuts take a prefix of the population-sorted frame, preserving city_id
    if min_population is not None:
        df = df[df["population"] >= min_population].reset_index(drop=True)
        if verbose:
            print(f"  {len(df):,} kept (population >= {min_population:,}; "
                  f"smallest retained {df.population.min():,})")
    if max_cities is not None and max_cities < len(df):
        # already sorted by population desc from dedup
        df = df.iloc[:max_cities].reset_index(drop=True)
        if verbose:
            print(f"  {len(df):,} kept (top-{max_cities} by population; "
                  f"min pop {df.population.min():,})")
    df = annotate(df, density_radius_km, n_strata)
    idx = CityIndex(df).save(out_path)
    if verbose:
        print(f"  wrote {out_path}  (sha256 {idx.hash()[:16]}…)")
    return idx
