"""
Coastline geometry: distance to shore, and the width of the water gap facing a place.

Both are stated geometric rules computed from the pinned Natural Earth land polygons.
No curated place list appears anywhere in this module.

  distance-to-coast   -- great-circle km to the nearest point of the densified land
                         boundary.
  opposite-shore gap  -- from the coastline point nearest a place, the shortest segment
                         to a point on the *opposite* shore whose interior crosses no
                         land.

"Opposite shore" needs a definition, and the obvious one does not work. Taking simply
"the nearest coastline point whose connecting segment misses land" returns the
densification spacing on any concave coast, because a 2 km chord across a bay crosses
no land -- it reports 1.9 km in the mid-Atlantic. The shore has to be opposite in the
topological sense, so a point qualifies when either

  * it lies on a different ring -- a different island or continent (Dover, Gibraltar,
    Tsugaru, Great Belt), or
  * it lies on the same ring but the walk along that shore between the two points is at
    least `min_detour` times the straight line (the Bosphorus, whose two banks belong to
    one Afro-Eurasian ring joined around the far side of the Black Sea).

The second clause also admits a fjord or bay mouth, which is correct for the question
being asked: a short water hop that replaces a long land detour is exactly the structure
a narrows node has to serve.

The no-land-between test runs against the *land* geometry rather than the ocean mask on
purpose -- one prepared-geometry predicate instead of an intersection length, and ~50x
cheaper. The two agree wherever land and ocean tile the sphere.
"""

from __future__ import annotations

import hashlib
import os
import zipfile
from pathlib import Path

import numpy as np
from sklearn.neighbors import BallTree

EARTH_R_KM = 6371.0088


def _land_polygons(raw_dir: Path, resolution: str = "50m"):
    os.environ.setdefault("PROJ_DATA", str(Path(os.__file__).parents[2] / "share" / "proj"))
    import geopandas as gpd
    zip_path = raw_dir / f"ne_{resolution}_land.zip"
    if not zip_path.exists():
        raise FileNotFoundError(f"{zip_path} missing -- run scripts/download_data.py")
    shp_dir = raw_dir / f"ne_{resolution}_land"
    shp = shp_dir / f"ne_{resolution}_land.shp"
    if not shp.exists():
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(shp_dir)
    sha = hashlib.sha256(zip_path.read_bytes()).hexdigest()
    gdf = gpd.read_file(shp)
    if gdf.crs is not None and gdf.crs.to_epsg() != 4326:
        gdf = gdf.to_crs(4326)
    return list(gdf.geometry.values), sha


def _rings(polys):
    """Every ring of every polygon, tagged with the polygon it came from."""
    out = []
    for pid, g in enumerate(polys):
        parts = g.geoms if g.geom_type == "MultiPolygon" else [g]
        for p in parts:
            out.append((pid, np.asarray(p.exterior.coords)))
            for interior in p.interiors:
                out.append((pid, np.asarray(interior.coords)))
    return out


def _densify_ring(coords: np.ndarray, spacing_km: float):
    """Resample a closed (lon, lat) ring to <= spacing_km, with along-ring arc length."""
    from pyproj import Geod
    g = Geod(ellps="WGS84")
    lon, lat = coords[:, 0], coords[:, 1]
    _, _, seg_m = g.inv(lon[:-1], lat[:-1], lon[1:], lat[1:])
    seg_km = seg_m / 1000.0
    pts = [coords[:1]]
    for i, d in enumerate(seg_km):
        if d > spacing_km:
            n_ins = int(np.ceil(d / spacing_km)) - 1
            pts.append(np.asarray(g.npts(lon[i], lat[i], lon[i + 1], lat[i + 1], n_ins),
                                  dtype=np.float64))
        pts.append(coords[i + 1:i + 2])
    out = np.vstack(pts)
    _, _, step_m = g.inv(out[:-1, 0], out[:-1, 1], out[1:, 0], out[1:, 1])
    arc = np.concatenate([[0.0], np.cumsum(step_m / 1000.0)])
    return out, arc


class Coastline:
    """Densified land boundary with a BallTree for nearest-shore queries."""

    def __init__(self, latlon, ring_id, arc_s, ring_len, source_hash, spacing_km,
                 polys=None):
        self.latlon = latlon          # [M, 2] degrees
        self.ring_id = ring_id        # [M] which ring (island / continent outline)
        self.arc_s = arc_s            # [M] km along that ring from its first vertex
        self.ring_len = ring_len      # [n_rings] total ring length in km
        self.hash = source_hash
        self.spacing_km = spacing_km
        self._polys = polys
        self._tree = BallTree(np.radians(latlon), metric="haversine")
        self._land = None

    @classmethod
    def load_or_build(cls, raw_dir: Path, cache_dir: Path, resolution: str = "50m",
                      spacing_km: float = 2.0) -> "Coastline":
        cache_dir.mkdir(parents=True, exist_ok=True)
        path = cache_dir / f"coast_{resolution}_{spacing_km:g}km.npz"
        polys, sha = _land_polygons(raw_dir, resolution)
        if path.exists():
            z = np.load(path)
            if str(z["source_hash"]) == sha:
                return cls(z["latlon"], z["ring_id"], z["arc_s"], z["ring_len"],
                           sha, spacing_km, polys)
        ll, rid, arcs, lens = [], [], [], []
        for r, (pid, ring) in enumerate(_rings(polys)):
            d, arc = _densify_ring(ring, spacing_km)
            ll.append(d[:, ::-1])                      # (lon, lat) -> (lat, lon)
            rid.append(np.full(len(d), r, dtype=np.int32))
            arcs.append(arc)
            lens.append(arc[-1])
        latlon = np.vstack(ll)
        out = cls(latlon, np.concatenate(rid), np.concatenate(arcs),
                  np.asarray(lens), sha, spacing_km, polys)
        np.savez_compressed(path, latlon=out.latlon, ring_id=out.ring_id,
                            arc_s=out.arc_s, ring_len=out.ring_len, source_hash=sha)
        return out

    @property
    def land(self):
        if self._land is None:
            from shapely import prepare
            from shapely.geometry import MultiPolygon
            parts = [p for g in self._polys
                     for p in (g.geoms if g.geom_type == "MultiPolygon" else [g])]
            self._land = MultiPolygon(parts)
            prepare(self._land)
        return self._land

    # -- queries --------------------------------------------------------
    def distance_km(self, lat, lon) -> np.ndarray:
        q = np.radians(np.column_stack([np.atleast_1d(lat), np.atleast_1d(lon)]))
        d, _ = self._tree.query(q, k=1)
        return d[:, 0] * EARTH_R_KM

    def nearest_point(self, lat, lon):
        q = np.radians(np.column_stack([np.atleast_1d(lat), np.atleast_1d(lon)]))
        d, i = self._tree.query(q, k=1)
        return i[:, 0], d[:, 0] * EARTH_R_KM

    def along_ring_km(self, i: int, j: int) -> float:
        """Walk along the shore between two points of the same ring; inf if different."""
        if self.ring_id[i] != self.ring_id[j]:
            return float("inf")
        L = float(self.ring_len[self.ring_id[i]])
        d = abs(float(self.arc_s[i]) - float(self.arc_s[j]))
        return min(d, L - d)

    def gap_km(self, idx: int, max_km: float = 50.0, min_km: float = 0.5,
               min_detour: float = 10.0, inset_km: float = 0.2,
               must_pass_near=None):
        """
        Narrowest water gap from coastline point `idx` to an opposite shore.

        `must_pass_near`, when given, is `(lat, lon, km)`: the connecting segment must
        pass within `km` of that point. It is how a caller pins the measurement to a
        named strait -- the identity of the strait is declared, its width is measured --
        without which the nearest qualifying gap to a point on the Irish Sea is the
        0.3 km Menai Strait.

        Returns (gap_km, other_point_index), or (None, None) if nothing qualifies.
        """
        from shapely.geometry import LineString
        a = self.latlon[idx]
        near = self._tree.query_radius(np.radians(a).reshape(1, -1),
                                       r=max_km / EARTH_R_KM)[0]
        if not len(near):
            return None, None
        d = _haversine(a[0], a[1], self.latlon[near, 0], self.latlon[near, 1])
        land = self.land
        for o in np.argsort(d):
            j, dist = int(near[o]), float(d[o])
            if dist < min_km or j == idx:
                continue
            if self.along_ring_km(idx, j) < min_detour * dist:
                continue                       # same shore, merely concave
            b = self.latlon[j]
            if must_pass_near is not None:
                t = np.linspace(0, 1, 25)[:, None]
                seg_pts = a * (1 - t) + b * t
                if _haversine(seg_pts[:, 0], seg_pts[:, 1],
                              must_pass_near[0], must_pass_near[1]).min() > \
                        must_pass_near[2]:
                    continue
            frac = inset_km / dist
            if frac >= 0.5:
                continue
            p0, p1 = a + (b - a) * frac, a + (b - a) * (1.0 - frac)
            if not land.intersects(LineString([(p0[1], p0[0]), (p1[1], p1[0])])):
                return dist, j
        return None, None


def _haversine(lat1, lon1, lat2, lon2) -> np.ndarray:
    lat1, lon1, lat2, lon2 = map(lambda a: np.radians(np.asarray(a, dtype=np.float64)),
                                 (lat1, lon1, lat2, lon2))
    dlat, dlon = lat2 - lat1, lon2 - lon1
    h = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * EARTH_R_KM * np.arcsin(np.sqrt(np.clip(h, 0, 1)))
