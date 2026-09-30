"""
Geodesy and the water-crossing computation (§3.3).

`wet_km(i, j)` -- the cumulative over-water length of the great circle between two
cities -- is the single most performance-critical routine in the project and the one
with the most ways to be subtly wrong. The traps, each of which produces plausible
looking numbers:

  * Degrees are not kilometres. Length must never be measured in EPSG:4326 units;
    everything goes through pyproj.Geod on WGS84.
  * The antimeridian must be split *before* intersecting, or a Fiji->Samoa pair draws
    a line the long way round the planet and reports ~40,000 wet km.
  * Densification resolution is a floor on the straits you can see. A 5 km step can
    miss the Oresund (4 km). We densify adaptively: coarse in the open, fine near any
    coastline.
  * Prepared geometries are not picklable -- each worker process rebuilds its own.

Calibration targets (Gate G1, §2.2 of IMPLEMENTATION.md): Oresund ~4 km,
Gibraltar ~14, Dover ~34, Bering ~82; a land pair exactly 0; an ocean pair in the
thousands; Panama traversable at W=50.
"""

from __future__ import annotations

import hashlib
import sqlite3
import threading
import zipfile
from pathlib import Path

import numpy as np

EARTH_R_KM = 6371.0088

_GEOD = None


def geod():
    global _GEOD
    if _GEOD is None:
        from pyproj import Geod
        _GEOD = Geod(ellps="WGS84")
    return _GEOD


# --------------------------------------------------------------------------
# Great-circle helpers
# --------------------------------------------------------------------------

def haversine_km(lat1, lon1, lat2, lon2) -> np.ndarray:
    """Vectorized great-circle distance on a sphere, in km."""
    lat1, lon1, lat2, lon2 = map(lambda a: np.radians(np.asarray(a, dtype=np.float64)),
                                 (lat1, lon1, lat2, lon2))
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * EARTH_R_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def pairwise_haversine_km(latlon_deg: np.ndarray) -> np.ndarray:
    """Full [n, n] great-circle matrix for a small subset (n <= ~60)."""
    lat = np.radians(latlon_deg[:, 0])[:, None]
    lon = np.radians(latlon_deg[:, 1])[:, None]
    dlat = lat - lat.T
    dlon = lon - lon.T
    a = np.sin(dlat / 2) ** 2 + np.cos(lat) * np.cos(lat.T) * np.sin(dlon / 2) ** 2
    return 2 * EARTH_R_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def densify_great_circle(lon1: float, lat1: float, lon2: float, lat2: float,
                         step_km: float) -> np.ndarray:
    """
    Points along the geodesic from 1 to 2, endpoints included, spaced <= step_km.

    Returns [m, 2] as (lon, lat) in degrees. Longitudes are *unwrapped* -- they may
    run outside [-180, 180] so that a path crossing the antimeridian is monotone;
    `split_antimeridian` relies on this.
    """
    g = geod()
    _, _, dist_m = g.inv(lon1, lat1, lon2, lat2)
    n_int = int(max(1, np.ceil(dist_m / 1000.0 / step_km)))
    if n_int <= 1:
        pts = np.array([[lon1, lat1], [lon2, lat2]], dtype=np.float64)
    else:
        mid = g.npts(lon1, lat1, lon2, lat2, n_int - 1)
        pts = np.array([(lon1, lat1), *mid, (lon2, lat2)], dtype=np.float64)

    # Unwrap longitude so consecutive jumps never exceed 180 degrees.
    lons = pts[:, 0].copy()
    jumps = np.diff(lons)
    lons[1:] -= np.cumsum(np.where(jumps > 180, 360.0,
                                   np.where(jumps < -180, -360.0, 0.0)))
    pts[:, 0] = lons
    return pts


def split_antimeridian(pts: np.ndarray):
    """
    Split an unwrapped (lon, lat) polyline into pieces that each lie inside
    [-180, 180], shifting longitudes back into range.

    Must run before any intersection with the water mask: a segment from lon 179 to
    lon 181 is a two-degree hop, but naive geometry reads it as a 358-degree one.
    """
    pts = np.asarray(pts, dtype=np.float64)
    segments: list[list[np.ndarray]] = []

    # `offset` is the shift currently applied to bring the path back into range.
    # It accumulates as the path wraps, so every emitted vertex is already in
    # [-180, 180] -- there is no post-hoc recentering to get wrong.
    offset = 0.0
    cur: list[np.ndarray] = [pts[0].copy()]
    for prev, nxt in zip(pts[:-1], pts[1:]):
        p_lon = prev[0] - offset
        n_lon = nxt[0] - offset
        if n_lon > 180.0 or n_lon < -180.0:
            edge = 180.0 if n_lon > 180.0 else -180.0
            t = (edge - p_lon) / (n_lon - p_lon)
            lat_at = prev[1] + t * (nxt[1] - prev[1])
            cur.append(np.array([edge, lat_at]))
            segments.append(cur)
            offset += 360.0 if edge > 0 else -360.0
            cur = [np.array([-edge, lat_at]),
                   np.array([nxt[0] - offset, nxt[1]])]
        else:
            cur.append(np.array([n_lon, nxt[1]]))
    segments.append(cur)

    return [np.asarray(s, dtype=np.float64) for s in segments if len(s) >= 2]


def geodesic_length_km(coords) -> float:
    """Length of a (lon, lat) polyline on WGS84, in km."""
    arr = np.asarray(coords, dtype=np.float64)
    if len(arr) < 2:
        return 0.0
    _, _, d_m = geod().inv(arr[:-1, 0], arr[:-1, 1], arr[1:, 0], arr[1:, 1])
    return float(np.sum(d_m) / 1000.0)


# --------------------------------------------------------------------------
# Water mask
# --------------------------------------------------------------------------

class WaterMask:
    """
    Ocean + major lakes as one geometry, with an STRtree pre-filter.

    Rivers are excluded on purpose (bridges). Labels are a deterministic function of
    the source shapefiles, so `.hash` is recorded in every generated shard.
    """

    def __init__(self, polygons, source_hash: str):
        from shapely import STRtree, prepare
        from shapely.geometry import MultiPolygon

        self.polygons = list(polygons)
        self.geometry = MultiPolygon(
            [p for g in self.polygons
             for p in (g.geoms if g.geom_type == "MultiPolygon" else [g])])
        prepare(self.geometry)
        self.tree = STRtree(self.polygons)
        self.hash = source_hash

    # -- construction ---------------------------------------------------
    @staticmethod
    def _read_shapefile(zip_path: Path):
        import geopandas as gpd
        gdf = gpd.read_file(f"zip://{zip_path}")
        if gdf.crs is not None and gdf.crs.to_epsg() != 4326:
            gdf = gdf.to_crs(4326)
        return gdf

    @classmethod
    def build(cls, raw_dir: Path, resolution: str = "50m",
              min_lake_km2: float = 500.0) -> "WaterMask":
        """
        Ocean plus lakes above `min_lake_km2`. Small lakes are dropped: at 1:50m they
        are smaller than the densification step and only add intersection cost.
        """
        h = hashlib.sha256()
        parts = []
        for layer in (f"ne_{resolution}_ocean", f"ne_{resolution}_lakes"):
            zpath = raw_dir / f"{layer}.zip"
            if not zpath.exists():
                raise FileNotFoundError(f"{zpath} missing -- run scripts/download_data.py")
            with zpath.open("rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    h.update(chunk)
            gdf = cls._read_shapefile(zpath)
            if "lakes" in layer:
                # Rough km^2 via an equal-area projection, purely for filtering.
                areas = gdf.to_crs("+proj=cea").area / 1e6
                gdf = gdf[areas >= min_lake_km2]
            parts.extend(list(gdf.geometry.values))
        return cls(parts, h.hexdigest())

    @classmethod
    def load_or_build(cls, raw_dir: Path, cache_dir: Path,
                      resolution: str = "50m", **kw) -> "WaterMask":
        import shapely
        wkb_path = cache_dir / f"water_{resolution}.wkb"
        hash_path = cache_dir / f"water_{resolution}.sha256"
        if wkb_path.exists() and hash_path.exists():
            geom = shapely.from_wkb(wkb_path.read_bytes())
            polys = list(geom.geoms) if geom.geom_type == "MultiPolygon" else [geom]
            return cls(polys, hash_path.read_text().strip())

        mask = cls.build(raw_dir, resolution, **kw)
        cache_dir.mkdir(parents=True, exist_ok=True)
        wkb_path.write_bytes(shapely.to_wkb(mask.geometry))
        hash_path.write_text(mask.hash)
        return mask

    # -- the actual computation -----------------------------------------
    def wet_pieces_km(self, lat1: float, lon1: float, lat2: float, lon2: float,
                      coarse_step_km: float = 25.0,
                      fine_step_km: float = 1.0) -> list[float]:
        """
        Lengths, in km, of each *contiguous* over-water piece of the great circle
        between two points. One piece = one uninterrupted crossing.

        Two-pass: a coarse densification decides whether the path goes anywhere near
        water at all (the common case is "no", and that case must be cheap), then a
        fine densification measures it. The fine step is what lets a 4 km strait
        register.

        Pieces are what distinguishes the two water rules (see `EdgeRules.water_rule`):
        summing them charges a route for every inlet it grazes, taking the maximum
        charges it for its single hardest crossing. The list is returned rather than
        either reduction so that both rules are computed from one traversal and stored
        side by side.

        Two ways a single physical crossing can arrive as more than one piece, both
        harmless at the W we use: a crossing spanning the antimeridian is split by
        `split_antimeridian`, and a crossing interrupted by a mid-ocean island is split
        by the island. Both only ever *lower* the maximum, and both apply to crossings
        of thousands of km, not to the tens-of-km straits the budget is about. The
        ocean geometry itself is a single polygon (checked: 233 tree entries, the
        largest spanning the full lon range and the other 232 lakes), so no piece is
        ever split by an artificial polygon boundary.
        """
        from shapely.geometry import LineString

        coarse = densify_great_circle(lon1, lat1, lon2, lat2, coarse_step_km)
        near_water = False
        for seg in split_antimeridian(coarse):
            if len(seg) < 2:
                continue
            if self.tree.query(LineString(seg), predicate="intersects").size:
                near_water = True
                break
        if not near_water:
            return []

        pieces: list[float] = []
        fine = densify_great_circle(lon1, lat1, lon2, lat2, fine_step_km)
        for seg in split_antimeridian(fine):
            if len(seg) < 2:
                continue
            line = LineString(seg)
            hits = self.tree.query(line, predicate="intersects")
            if not hits.size:
                continue
            # Intersect against just the polygons the tree returned, not the whole
            # ocean geometry -- a global intersection is dominated by the ~30k
            # coastline vertices we already know are irrelevant. Ocean and lakes do
            # not overlap (lakes lie inside land), so treating each polygon's pieces
            # as distinct crossings is safe.
            for h in hits:
                wet = line.intersection(self.polygons[int(h)])
                if wet.is_empty:
                    continue
                geoms = wet.geoms if hasattr(wet, "geoms") else [wet]
                for g in geoms:
                    if g.geom_type == "LineString":
                        pieces.append(geodesic_length_km(np.asarray(g.coords)))
        return pieces

    def wet_km(self, lat1: float, lon1: float, lat2: float, lon2: float,
               coarse_step_km: float = 25.0, fine_step_km: float = 1.0) -> float:
        """Cumulative over-water length of the great circle between two points, in km."""
        return float(sum(self.wet_pieces_km(lat1, lon1, lat2, lon2,
                                            coarse_step_km, fine_step_km)))

    def wet_profile(self, lat1: float, lon1: float, lat2: float, lon2: float,
                    coarse_step_km: float = 25.0,
                    fine_step_km: float = 1.0) -> tuple[float, float]:
        """
        `(cumulative over-water km, longest single crossing km)` in one traversal.

        The pair of numbers the water budget can be applied to; which one is compared
        against W is `EdgeRules.water_rule`.
        """
        pieces = self.wet_pieces_km(lat1, lon1, lat2, lon2, coarse_step_km, fine_step_km)
        if not pieces:
            return 0.0, 0.0
        return float(sum(pieces)), float(max(pieces))


# --------------------------------------------------------------------------
# Persistent pair cache
# --------------------------------------------------------------------------

def landmass_labels(raw_dir: Path, cache_dir: Path, lat, lon,
                    resolution: str = "50m") -> tuple[np.ndarray, dict]:
    """
    Which contiguous landmass each city sits on (§7.2, layer-0 barrier target).

    This replaces "connected-component identity", which §7.2 lists as readable from the
    embedding row but which cannot be: a city's component depends on which other cities
    are in the sampled subset, and its row does not change with the subset. Defining
    components globally does not rescue it either -- over the 800-city graph that yields
    183 components, 108 of them singletons, and removing water merges only 20, so the
    label would encode k-NN sparsity rather than water.

    Landmass identity has none of those problems: it is fixed per city, it is defined by
    coastline rather than by the graph, and it is low-cardinality. Cached with the source
    file's hash, like every other geographic input.
    """
    import geopandas as gpd
    from shapely.geometry import Point
    from shapely.strtree import STRtree

    lat = np.asarray(lat, dtype=np.float64)
    lon = np.asarray(lon, dtype=np.float64)
    zip_path = raw_dir / f"ne_{resolution}_land.zip"
    if not zip_path.exists():
        raise FileNotFoundError(
            f"{zip_path} missing -- fetch ne_{resolution}_land from Natural Earth "
            "(scripts/download_data.py pattern) before probing landmass")
    sha = hashlib.sha256(zip_path.read_bytes()).hexdigest()

    shp_dir = raw_dir / f"ne_{resolution}_land"
    shp = shp_dir / f"ne_{resolution}_land.shp"
    if not shp.exists():
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(shp_dir)

    polys = list(gpd.read_file(shp).geometry)
    tree = STRtree(polys)
    labels = np.full(len(lat), -1, dtype=np.int32)
    for i in range(len(lat)):
        pt = Point(float(lon[i]), float(lat[i]))
        for j in tree.query(pt):
            if polys[j].contains(pt) or polys[j].touches(pt):
                labels[i] = j
                break
        if labels[i] < 0:
            # 1:50m coastlines round a coastal city into the sea; nearest polygon is the
            # right answer and the alternative (a -1 class) would be a fake landmass.
            labels[i] = int(np.atleast_1d(tree.query_nearest(pt))[0])
    meta = {"land_file": zip_path.name, "land_sha256": sha,
            "resolution": resolution, "n_polygons": len(polys),
            "n_distinct": int(len(np.unique(labels)))}
    return labels, meta


class WetCache:
    """
    sqlite-backed memo for `wet_profile`, keyed on the (i, j) city pair with i < j.

    Why a general pair cache rather than a precomputed edge list: locality (condition 1
    of §3.3) is evaluated *within each sampled subset*, so a pair that is nobody's
    global k-nearest-neighbour can still be a subset k-NN when the subset is sparse.
    The cache must therefore accept arbitrary pairs. Because subsets are drawn from
    geographic windows, pairs recur heavily and the hit rate climbs fast -- which is
    why `hit_rate` is logged as a generation diagnostic.

    Rows carry both water reductions: `wet_km` (cumulative) and `wet_max_km` (longest
    single crossing). Caches written before the max rule existed have `wet_max_km`
    NULL; `get` recomputes those rows rather than guessing, so an un-backfilled cache
    is slow but never wrong. `scripts/backfill_wet_max.py` fills them in parallel.
    """

    @classmethod
    def for_frame(cls, path: Path, water: "WaterMask", index, cache_dir: Path):
        """
        Open the cache addressed correctly for `index`'s vocabulary.

        The cache is keyed on the row index of the *full* frame. Population-threshold
        vocabularies used to be prefixes of it, so a vocabulary's own row index and
        the cache key coincided and every call site was right by accident (§19). A
        water-aware dedup frame is not a prefix: it carries `global_id`, that is the
        key, and the coordinates a miss is computed from must be addressed the same
        way -- `wetkey_coords.npz`, written by `scripts/dedup_water_frames.py`.

        Callers still have to pass `global_id`s to `get`; `swm.generate.Generator`
        does that through `cache_ids`. This classmethod only fixes the coordinate
        table, which is the half that fails silently rather than loudly.
        """
        import numpy as np
        if "global_id" not in index.df.columns:
            return cls(path, water, index.df["lat"].to_numpy(),
                       index.df["lon"].to_numpy())
        wk = np.load(Path(cache_dir) / "wetkey_coords.npz")
        lat, lon = wk["lat"], wk["lon"]
        gid = index.df["global_id"].to_numpy()
        if gid.max() >= len(lat):
            raise ValueError(f"global_id up to {gid.max()} but wetkey_coords holds "
                             f"only {len(lat)} entries -- stale coordinate table")
        off = float(np.abs(lat[gid] - index.df["lat"].to_numpy()).max()
                    + np.abs(lon[gid] - index.df["lon"].to_numpy()).max())
        if off > 1e-9:
            raise ValueError(f"wetkey_coords disagrees with the frame by {off:g} deg "
                             "-- the cache would be keyed to different cities")
        return cls(path, water, lat, lon)

    def __init__(self, path: Path, water: WaterMask | None = None,
                 city_lat=None, city_lon=None):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.water = water
        self.lat = None if city_lat is None else np.asarray(city_lat, dtype=np.float64)
        self.lon = None if city_lon is None else np.asarray(city_lon, dtype=np.float64)
        self._local = threading.local()
        self._mem: dict[tuple[int, int], tuple[float, float, float]] = {}
        self.hits = 0
        self.misses = 0
        # Set by streaming workers. A miss is still computed and still correct; it is
        # memoised in-process and never written back, because many processes
        # appending to one sqlite file on NFS is what §2.3 warns against.
        self.readonly = False
        self._init_db()

    @property
    def conn(self) -> sqlite3.Connection:
        c = getattr(self._local, "conn", None)
        if c is None:
            c = sqlite3.connect(self.path, timeout=300.0)
            c.execute("PRAGMA journal_mode=WAL")
            c.execute("PRAGMA synchronous=NORMAL")
            # Writers hold their transaction open until `commit`, which for a long
            # analysis run is minutes. Without a busy timeout to match, a second
            # process computing pairs against the shared cache dies on "database is
            # locked" and loses whatever geometry it had computed.
            c.execute("PRAGMA busy_timeout=300000")
            self._local.conn = c
        return c

    def _init_db(self) -> None:
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS wet ("
            " i INTEGER NOT NULL, j INTEGER NOT NULL,"
            " gc_km REAL NOT NULL, wet_km REAL NOT NULL,"
            " wet_max_km REAL,"
            " PRIMARY KEY (i, j))")
        cols = {r[1] for r in self.conn.execute("PRAGMA table_info(wet)")}
        if "wet_max_km" not in cols:
            # Pre-max-rule cache. The column is added NULL-filled rather than
            # back-computed here: this runs inside every worker startup, and 500k
            # geometry evaluations is a batch job, not an import-time side effect.
            self.conn.execute("ALTER TABLE wet ADD COLUMN wet_max_km REAL")
        self.conn.commit()

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0

    def prime(self, pairs) -> None:
        """Bulk-load a set of pairs from disk into the in-process memo."""
        pairs = [(min(i, j), max(i, j)) for i, j in pairs]
        want = {p for p in pairs if p not in self._mem}
        if not want:
            return
        cur = self.conn.cursor()
        chunk = 10_000
        want_l = list(want)
        for s in range(0, len(want_l), chunk):
            batch = want_l[s:s + chunk]
            q = ",".join("(?,?)" for _ in batch)
            flat = [v for p in batch for v in p]
            rows = cur.execute(
                f"SELECT i, j, gc_km, wet_km, wet_max_km FROM wet WHERE (i,j) IN ({q})",
                flat)
            for i, j, gc, wet, wet_max in rows:
                if wet_max is None:
                    continue        # un-backfilled: leave it to `get` to recompute
                self._mem[(i, j)] = (gc, wet, wet_max)

    def get(self, i: int, j: int) -> tuple[float, float, float]:
        """
        `(great-circle km, cumulative over-water km, longest single crossing km)` for a
        city pair, computing on miss.

        Both water reductions are returned; `graph.build_subset_graph` picks the one
        `EdgeRules.water_rule` names. Callers that only want the cumulative figure can
        still index `[1]`, which is what the pre-max-rule call sites did.
        """
        key = (i, j) if i < j else (j, i)
        cached = self._mem.get(key)
        if cached is not None:
            self.hits += 1
            return cached

        row = self.conn.execute(
            "SELECT gc_km, wet_km, wet_max_km FROM wet WHERE i=? AND j=?",
            key).fetchone()
        if row is not None and row[2] is not None:
            self.hits += 1
            self._mem[key] = row
            return row

        if self.water is None or self.lat is None:
            raise KeyError(f"pair {key} not cached and no WaterMask/coords available")

        self.misses += 1
        a, b = key
        gc = float(haversine_km(self.lat[a], self.lon[a], self.lat[b], self.lon[b]))
        wet, wet_max = self.water.wet_profile(self.lat[a], self.lon[a],
                                              self.lat[b], self.lon[b])
        self._mem[key] = (gc, wet, wet_max)
        if not self.readonly:
            self.conn.execute("INSERT OR REPLACE INTO wet VALUES (?,?,?,?,?)",
                              (a, b, gc, wet, wet_max))
        return gc, wet, wet_max

    def commit(self) -> None:
        if self.readonly:
            return
        self.conn.commit()

    def __len__(self) -> int:
        return self.conn.execute("SELECT COUNT(*) FROM wet").fetchone()[0]
