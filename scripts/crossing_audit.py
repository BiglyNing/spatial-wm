#!/usr/bin/env python3
"""
The 23-crossing audit, asked as a *path* question instead of an edge question.

  python3 scripts/crossing_audit.py --cities <parquet> --cap-km 673

`scripts/strait_check.py` asks whether the direct city-pair edge A-B is admissible. The
corpus never asks that: long connections are meant to arise by composition through short
hops, so a crossing can be perfectly well served by a route that the direct edge fails.
This script asks whether A and B are *connected*, and by what.

Per crossing it reports:

  path?            -- are A and B in the same component of the full-vocabulary graph
  detour           -- path length / great-circle A-B
  via narrows?     -- does some hop of that path cross water within `--near-km` of the
                      strait's narrowest point
  min wet hop      -- the narrowest over-water hop the vocabulary offers *at* the
                      narrows: min wet_max over city pairs whose great circle passes
                      within `--near-km` of it
  shore gaps       -- distance from each side of the narrows to the nearest eligible city

The last two columns are the ones that separate the two diagnoses this audit keeps
getting used for. A small "min wet hop" with no path means W is too strict. A large
"nearest city on shore" means there is no node at the narrows and no W fixes it.

The narrows itself is derived, not curated: it is the minimum opposite-shore gap over
the densified coastline inside the bounding box of the two cities (see `swm.coast`).
Its coordinates and width are printed so a misidentified strait is visible rather than
silent.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from swm.cities import CityIndex, EARTH_R_KM            # noqa: E402
from swm.coast import Coastline                          # noqa: E402
from swm.geo import (WaterMask, WetCache, haversine_km,   # noqa: E402
                     landmass_labels)

RAW, CACHE, RUNS = ROOT/"data"/"raw", ROOT/"data"/"cache", ROOT/"runs"

# (crossing, city A, city B, what exists in reality, intended verdict) -- unchanged from
# scripts/strait_check.py so the two are directly comparable.
# (crossing, city A, city B, what exists in reality, intended verdict, narrows seed)
#
# The city pairs are unchanged from `scripts/strait_check.py` so the two audits are
# directly comparable. The sixth element is new: an approximate (lat, lon) inside the
# strait the crossing is named after. It declares *which* body of water is meant; the
# width is then measured off the coastline, never asserted. A purely derived narrows was
# tried first and is not usable -- the minimum gap near the London-Gent line is a 4 km
# river mouth, and near the Dublin-Liverpool line it is the 0.3 km Menai Strait.
CROSSINGS = [
    ("Oresund",          "Copenhagen", "Malmö",        "bridge, 16 km",      "open", (56.03, 12.62)),
    ("Great Belt",       "Copenhagen", "Århus",        "bridge, 18 km",      "open", (55.34, 10.97)),
    ("Fehmarn Belt",     "Copenhagen", "Kiel",         "ferry, 19 km",       "open", (54.55, 11.30)),
    # Ümraniye does not appear in the GeoNames cities15000 dump under any spelling, so
    # this row was never testable for a reason unrelated to dedup. Üsküdar is the Asian
    # -shore node the 10 km dedup deleted (absorbed into Istanbul across 4.4 km of
    # water), and it is what the water-aware pass restores.
    ("Bosphorus",        "Istanbul",   "Üsküdar",      "bridge, 1 km",       "open", (41.12, 29.08)),
    ("Izmit bay",        "Istanbul",   "Gebze",        "bridge / land",      "open", (40.76, 29.52)),
    ("Gibraltar",        "Málaga",     "Tangier",      "ferry, 14 km",       "open", (35.95, -5.60)),
    ("Gibraltar (short)","Málaga",     "Tétouan",      "ferry, 14 km",       "open", (35.95, -5.60)),
    ("Dover",            "London",     "Gent",         "tunnel, 34 km",      "open", (51.03, 1.45)),
    ("Seto Inland Sea",  "Okayama",    "Takamatsu",    "bridge, 16 km",      "open", (34.38, 133.90)),
    ("Kanmon",           "Fukuoka",    "Hiroshima",    "tunnel, 1 km",       "open", (33.95, 130.95)),
    ("Tsugaru",          "Aomori",     "Hakodate",     "tunnel, 23 km",      "open", (41.40, 140.40)),
    ("Sunda",            "Cilegon",    "Bandar Lampung","ferry, 30 km",      "open", (-5.90, 105.85)),
    ("Bali",             "Situbondo",  "Denpasar",     "ferry, 5 km",        "open", (-8.15, 114.45)),
    ("Johor",            "Singapore",  "Johor Bahru",  "causeway, 1 km",     "open", (1.45, 103.77)),
    ("Penang",           "Sungai Petani","Ipoh",       "land",               "open", (5.35, 100.35)),
    # Added this round: the Mersey is one of the four crossings the water-aware dedup
    # makes testable at all (Birkenhead was absorbed into Liverpool across 2.6 km).
    ("Mersey",           "Liverpool",  "Birkenhead",   "tunnel, 1 km",       "open", (53.40, -3.00)),
    ("Bahrain causeway", "Manama",     "Dammam",       "causeway, 25 km",    "open", (26.15, 50.30)),
    ("Hong Kong-Zhuhai", "Hong Kong",  "Zhuhai",       "bridge, 55 km",      "open", (22.30, 113.80)),
    ("Irish Sea",        "Dublin",     "Liverpool",    "ferry only, 190 km", "shut", (53.35, -5.20)),
    ("North Channel",    "Belfast",    "Glasgow",      "ferry only",         "shut", (55.25, -5.55)),
    ("Taiwan Strait",    "Xiamen",     "Taichung",     "none, 130 km",       "shut", (24.75, 120.30)),
    ("Korea Strait",     "Busan",      "Fukuoka",      "ferry only, 190 km", "shut", (34.85, 129.10)),
    ("Florida Strait",   "Miami",      "Havana",       "none, 150 km",       "shut", (24.20, -81.50)),
    ("Adriatic",         "Bari",       "Tirana",       "ferry only",         "shut", (40.30, 18.90)),
    # Dropped from the tally, not from the table. The measured narrows for this seed is
    # the Strait of Messina, which road journeys cross by ferry -- so "shut" is the wrong
    # intended verdict and scoring against it has been counting a correct answer as an
    # error. Intent "drop" keeps the row visible and out of the score.
    ("Tyrrhenian",       "Palermo",    "Naples",       "ferry via Messina",  "drop", (38.20, 15.55)),
    # "Izmir" is absent only as a spelling: the vocabulary carries "İzmir" with a dotted
    # capital I. The old audit's "city_absent" verdict here was an encoding artefact.
    ("Aegean",           "Athens",     "İzmir",        "ferry only",         "shut", (37.70, 27.00)),
    ("Bering",           "Anchorage",  "Komsomolsk-on-Amur", "none",         "shut", (65.75, -168.95)),
]


def build_global_graph(idx: CityIndex, cache: WetCache, k: int, cap_km: float,
                       w_km: float, gid=None, verbose=True):
    """Sparse k-NN-union graph over the whole vocabulary under the corpus edge rules."""
    n = idx.n
    tree = idx.tree()
    kk = min(k + 1, n)
    dist, nb = tree.query(idx.latlon_rad, k=kk)
    dist = dist * EARTH_R_KM
    src = np.repeat(np.arange(n), kk - 1)
    dst = nb[:, 1:].ravel()
    d = dist[:, 1:].ravel()
    lo, hi = np.minimum(src, dst), np.maximum(src, dst)          # union convention
    keep = d <= cap_km
    pairs = np.unique(np.stack([lo[keep], hi[keep], ], axis=1), axis=0)
    dd = haversine_km(idx.df.lat.to_numpy()[pairs[:, 0]], idx.df.lon.to_numpy()[pairs[:, 0]],
                      idx.df.lat.to_numpy()[pairs[:, 1]], idx.df.lon.to_numpy()[pairs[:, 1]])
    if np.isfinite(w_km):
        gid = np.arange(n) if gid is None else gid
        cache.prime([(int(gid[a]), int(gid[b])) for a, b in pairs])
        wet = np.array([cache.get(int(gid[a]), int(gid[b]))[2] for a, b in pairs])
        ok = wet <= w_km
    else:
        wet = np.zeros(len(pairs))
        ok = np.ones(len(pairs), bool)
    P, D, WT = pairs[ok], dd[ok], wet[ok]
    if verbose:
        print(f"  graph: {n:,} cities, {len(P):,} edges "
              f"(cap {cap_km:.0f} km, W {w_km}, {len(pairs)-len(P):,} water-blocked)")
    g = csr_matrix((np.concatenate([D, D]),
                    (np.concatenate([P[:, 0], P[:, 1]]),
                     np.concatenate([P[:, 1], P[:, 0]]))), shape=(n, n))
    return g, P, D, WT


CROSS_SEED = {c[0]: c[5] for c in CROSSINGS}


def narrows_at(coast: Coastline, seed, search_km=120.0, straddle_km=12.0,
               max_gap=300.0, stride=2):
    """
    Measure the narrowest water gap belonging to a declared strait.

    `seed` names the strait; the width is the minimum opposite-shore gap whose
    connecting segment passes within `straddle_km` of it. That straddle condition is
    what keeps a neighbouring channel from standing in for the strait: without it the
    narrowest gap within 150 km of the Irish Sea seed is the Menai Strait.
    """
    sel = coast._tree.query_radius(np.radians([seed]),
                                   r=search_km / EARTH_R_KM)[0]
    best = (np.inf, None, None)
    for i in sel[::stride]:
        g, j = coast.gap_km(int(i), max_km=max_gap, min_km=1.0,
                            must_pass_near=(seed[0], seed[1], straddle_km))
        if g is not None and g < best[0]:
            best = (g, int(i), int(j))
    if best[1] is None:
        return None
    return dict(gap_km=float(best[0]), p=coast.latlon[best[1]].tolist(),
                q=coast.latlon[best[2]].tolist(), seed=list(seed))


def spans_narrows(lm_u, lm_v, lm_p, lm_q, latlon, u, v, P, Q, mid, wet_max,
                  near_km) -> bool:
    """
    Does the hop u-v cross *this* strait? A union of two sufficient conditions,
    because neither covers the list on its own.

      landmass -- the hop joins exactly the two Natural Earth land polygons the
                  narrows separates. Exact where it applies, and indifferent to
                  whereabouts along the strait the hop crosses, which matters because
                  Copenhagen-Malmö crosses the Öresund 47 km south of its narrowest
                  point. It does not apply inside Afro-Eurasia, where Gibraltar and the
                  Bosphorus have both shores on one polygon, nor where the measured
                  narrows falls between two islets carrying no vocabulary city.

      side+near -- the two endpoints fall on opposite sides of the narrows (each nearer
                  a different shore point) and the hop's great circle passes within
                  `near_km` of it. The side clause is what excludes Sapporo-Hakodate,
                  which clips water near the Tsugaru Strait with both ends on Hokkaido;
                  the proximity clause excludes Hamburg-Copenhagen, which crosses at
                  Fehmarn and was being counted as a Great Belt crossing.
    """
    if wet_max <= 0:
        return False
    if lm_p != lm_q and {lm_u, lm_v} == {lm_p, lm_q}:
        return True
    du_p = haversine_km(latlon[u][0], latlon[u][1], P[0], P[1])
    du_q = haversine_km(latlon[u][0], latlon[u][1], Q[0], Q[1])
    dv_p = haversine_km(latlon[v][0], latlon[v][1], P[0], P[1])
    dv_q = haversine_km(latlon[v][0], latlon[v][1], Q[0], Q[1])
    if (du_p < du_q) == (dv_p < dv_q):
        return False
    t = np.linspace(0, 1, 60)[:, None]
    seg = latlon[u] * (1 - t) + latlon[v] * t
    return float(haversine_km(seg[:, 0], seg[:, 1], mid[0], mid[1]).min()) <= near_km


def nearest_city_on_side(idx_tree, latlon, landmass_city, lm_shore, shore, other,
                         k=200):
    """
    Nearest vocabulary city on this side of the narrows: nearer to `shore` than to the
    opposite shore point `other`.

    The side test is the one that always has an answer. Landmass identity is reported
    alongside it when it exists, but it goes blank exactly where the measured narrows
    falls between two islets -- which is informative about the narrows, not about
    whether a node is there.
    """
    dd, ii = idx_tree.query(np.radians([shore]), k=min(k, len(latlon)))
    same_lm = None
    on_side = None
    for d_rad, i in zip(dd[0], ii[0]):
        i = int(i)
        d_km = float(d_rad * EARTH_R_KM)
        if on_side is None:
            dp = haversine_km(latlon[i][0], latlon[i][1], shore[0], shore[1])
            dq = haversine_km(latlon[i][0], latlon[i][1], other[0], other[1])
            if dp < dq:
                on_side = (i, d_km)
        if same_lm is None and landmass_city[i] == lm_shore:
            same_lm = (i, d_km)
        if on_side is not None and same_lm is not None:
            break
    return on_side, same_lm


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cities", default=str(CACHE/"cities_cities15000_pop250000.parquet"))
    p.add_argument("--wet-cache", default=str(CACHE/"wet_50m.sqlite"))
    p.add_argument("--k", type=int, default=6)
    p.add_argument("--cap-km", type=float, required=True)
    p.add_argument("--w-km", type=float, default=50.0)
    p.add_argument("--near-km", type=float, default=60.0)
    p.add_argument("--shore-search-km", type=float, default=400.0)
    p.add_argument("--tag", required=True)
    # A water-aware-dedup vocabulary is not a prefix of the old full frame: its restored
    # places carry global_ids above that frame's length. The coordinate table and the
    # per-city geographic caches must then be the extended ones, or every restored id
    # indexes past the end (or, worse, into another city's row).
    p.add_argument("--wetkey-coords", default=None,
                   help="npz with lat/lon addressed by global_id (extended frame)")
    p.add_argument("--landmass", default=str(CACHE/"city_landmass_full.npz"))
    args = p.parse_args(argv)

    idx = CityIndex.load(Path(args.cities))
    df = idx.df
    latlon = df[["lat", "lon"]].to_numpy(dtype=np.float64)
    lat, lon = df.lat.to_numpy(), df.lon.to_numpy()
    name_to_row = {}
    for i, nm in enumerate(df.name.to_numpy()):
        name_to_row.setdefault(str(nm), i)
    gid = (df.global_id.to_numpy() if "global_id" in df.columns
           else df.city_id.to_numpy()).astype(np.int64)
    water = WaterMask.load_or_build(RAW, CACHE, "50m")
    if args.wetkey_coords:
        _wk = np.load(args.wetkey_coords)
        c_lat, c_lon = _wk["lat"], _wk["lon"]
    else:
        full = CityIndex.load(CACHE / "cities_cities15000.parquet")
        c_lat, c_lon = full.df.lat.to_numpy(), full.df.lon.to_numpy()
    # keyed on the full-frame id so an augmented vocabulary reuses every cached pair
    cache = WetCache(Path(args.wet_cache), water, c_lat, c_lon)
    coast = Coastline.load_or_build(RAW, CACHE, "50m", 2.0)
    # the narrows depend only on the coastline, so measure each once and cache
    nar_cache_path = RUNS/"aug18"/"narrows.json"
    nar_cache_path.parent.mkdir(parents=True, exist_ok=True)
    nar_cache = (json.loads(nar_cache_path.read_text())
                 if nar_cache_path.exists() else {})
    if nar_cache.get("_coast_hash") != coast.hash:
        nar_cache = {"_coast_hash": coast.hash}
    print(f"{args.tag}: {idx.n:,} cities, cap {args.cap_km:.0f} km, W {args.w_km:g}")

    lm_city = np.load(args.landmass)["landmass"][gid]
    # landmass of each narrows shore, measured the same way the cities were
    seeds = []
    for label, *_ in CROSSINGS:
        if label not in nar_cache:
            nar_cache[label] = narrows_at(coast, CROSS_SEED[label])
    nar_cache_path.write_text(json.dumps(nar_cache, indent=2))
    lab_order = [l for l, *_ in CROSSINGS if nar_cache.get(l)]
    pts = np.array([nar_cache[l]["p"] for l in lab_order] +
                   [nar_cache[l]["q"] for l in lab_order])
    lm_pts, _ = landmass_labels(RAW, CACHE, pts[:, 0], pts[:, 1], "50m")
    m = len(lab_order)
    shore_lm = {l: (int(lm_pts[i]), int(lm_pts[i + m])) for i, l in enumerate(lab_order)}

    g, P, D, WT = build_global_graph(idx, cache, args.k, args.cap_km, args.w_km, gid)
    ncomp, comp = connected_components(g, directed=False)
    tree = idx.tree()

    rows = []
    for label, a, b, reality, intent, seed in CROSSINGS:
        rec = dict(crossing=label, a=a, b=b, reality=reality, intent=intent)
        if a not in name_to_row or b not in name_to_row:
            rec["status"] = "city_absent"
            rec["absent"] = [c for c in (a, b) if c not in name_to_row]
            rows.append(rec); continue
        i, j = name_to_row[a], name_to_row[b]
        gc = float(haversine_km(lat[i], lon[i], lat[j], lon[j]))
        rec.update(gc_km=gc, same_component=bool(comp[i] == comp[j]))

        nar = nar_cache.get(label)
        if nar:
            rec["narrows"] = nar
            mid = ((nar["p"][0] + nar["q"][0]) / 2, (nar["p"][1] + nar["q"][1]) / 2)
            lm_p, lm_q = shore_lm[label]
            rec["narrows"]["shores_distinct_landmass"] = bool(lm_p != lm_q)
            for side, other, lm_s, key in ((nar["p"], nar["q"], lm_p, "shore_p"),
                                           (nar["q"], nar["p"], lm_q, "shore_q")):
                on_side, same_lm = nearest_city_on_side(tree, latlon, lm_city, lm_s,
                                                        side, other)
                rec[key] = dict(
                    nearest_city=(None if on_side is None
                                  else str(df.name.iloc[on_side[0]])),
                    dist_km=(None if on_side is None else on_side[1]),
                    same_landmass_city=(None if same_lm is None
                                        else str(df.name.iloc[same_lm[0]])),
                    same_landmass_dist_km=(None if same_lm is None else same_lm[1]))
            near = tree.query_radius(np.radians([mid]),
                                     r=args.shore_search_km / EARTH_R_KM)[0]
            best_any = best_cand = None
            cand_set = {(int(a), int(b)) for a, b in P}
            for u_i in range(len(near)):
                for v_i in range(u_i + 1, len(near)):
                    u, v = int(near[u_i]), int(near[v_i])
                    gcuv, _, wm = cache.get(int(gid[u]), int(gid[v]))
                    if wm <= 0.0:
                        continue
                    if not spans_narrows(lm_city[u], lm_city[v], lm_p, lm_q,
                                         latlon, u, v, nar["p"], nar["q"], mid, wm,
                                         args.near_km):
                        continue
                    row = dict(wet_max_km=float(wm), a=str(df.name.iloc[u]),
                               b=str(df.name.iloc[v]), gc_km=float(gcuv))
                    if best_any is None or wm < best_any["wet_max_km"]:
                        best_any = row
                    if (min(u, v), max(u, v)) in cand_set and \
                            (best_cand is None or wm < best_cand["wet_max_km"]):
                        best_cand = row
            rec["min_wet_hop"] = best_any
            rec["min_wet_hop_candidate_edge"] = best_cand
            # Report the budget decision as a distance, not a verdict. The 1:50m
            # coastline resolves at roughly a kilometre, so a margin inside +-1 km is
            # inside the error bar of the input geometry and is not a geographic claim.
            if best_any is not None and np.isfinite(args.w_km):
                rec["margin_km"] = float(args.w_km - best_any["wet_max_km"])
                rec["inside_coastline_error"] = bool(abs(rec["margin_km"]) <= 1.0)
        if not rec["same_component"]:
            rec["status"] = "no_path"
            rows.append(rec); continue

        dist, pred = dijkstra(g, directed=False, indices=i, return_predecessors=True)
        path = [j]
        cur = j
        while cur != i:
            cur = int(pred[cur])
            path.append(cur)
        path = path[::-1]
        rec["status"] = "path"
        rec["path_km"] = float(dist[j]); rec["detour"] = float(dist[j] / gc)
        rec["hops"] = len(path) - 1
        rec["path_names"] = [str(df.name.iloc[c]) for c in path]
        if nar:
            via = False
            whops = []
            mid = ((nar["p"][0] + nar["q"][0]) / 2, (nar["p"][1] + nar["q"][1]) / 2)
            lm_p, lm_q = shore_lm[label]
            for u, v in zip(path[:-1], path[1:]):
                wm = cache.get(int(gid[u]), int(gid[v]))[2]
                if wm > 0:
                    crosses = spans_narrows(lm_city[u], lm_city[v], lm_p, lm_q,
                                            latlon, u, v, nar["p"], nar["q"], mid, wm,
                                            args.near_km)
                    whops.append(dict(a=str(df.name.iloc[u]), b=str(df.name.iloc[v]),
                                      wet_max_km=float(wm), spans_narrows=crosses))
                    via = via or crosses
            rec["via_narrows"] = via
            rec["water_hops"] = whops
        rows.append(rec)
    cache.commit()

    out = dict(tag=args.tag, cities=args.cities, n_cities=int(idx.n), k=args.k,
               cap_km=args.cap_km, w_km=args.w_km, near_km=args.near_km,
               n_components=int(ncomp), rows=rows)
    path_out = RUNS/"aug19"/f"crossing_audit_{args.tag}.json"
    path_out.parent.mkdir(parents=True, exist_ok=True)
    path_out.write_text(json.dumps(out, indent=2, default=float))

    def fmt(v, spec, dash="-"):
        return dash if v is None else format(v, spec)

    print(f"\n{'crossing':19s}{'want':5s}{'path':6s}{'detour':>7s}{'via':>5s}"
          f"{'narrows':>9s}{'minhop':>8s}{'margin':>9s}{'shoreA':>8s}{'shoreB':>8s}")
    print("-" * 95)
    for r in rows:
        if r.get("status") == "city_absent":
            print(f"{r['crossing']:19s}{r['intent']:5s}  -- absent: "
                  f"{','.join(r['absent'])}")
            continue
        nar = r.get("narrows")
        mh = r.get("min_wet_hop")
        via = r.get("via_narrows")
        print(f"{r['crossing']:19s}{r['intent']:5s}"
              f"{('yes' if r['same_component'] else 'NO'):6s}"
              f"{fmt(r.get('detour'), '7.2f'):>7s}"
              f"{('Y' if via else 'n' if via is not None else '-'):>5s}"
              f"{fmt(nar['gap_km'] if nar else None, '9.0f'):>9s}"
              f"{fmt(mh['wet_max_km'] if mh else None, '8.1f'):>8s}"
              f"{(fmt(r.get('margin_km'), '+8.1f') + ('*' if r.get('inside_coastline_error') else ' ')):>9s}"
              f"{fmt(r['shore_p']['dist_km'] if 'shore_p' in r else None, '8.0f'):>8s}"
              f"{fmt(r['shore_q']['dist_km'] if 'shore_q' in r else None, '8.0f'):>8s}")

    scored = [r for r in rows if r.get("intent") != "drop"]
    hit = sum(1 for r in scored
              if r.get("status") != "city_absent"
              and bool(r.get("same_component")) == (r["intent"] == "open"))
    print(f"\n* margin within the ~1 km resolution of the 1:50m coastline -- inside the "
          f"error bar of the input, not a geographic verdict")
    print(f"tally: {hit}/{len(scored)} scored rows match intent "
          f"({len(rows)-len(scored)} dropped, "
          f"{sum(1 for r in rows if r.get('status')=='city_absent')} city absent)")
    print(f"components: {ncomp}   wrote {path_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
