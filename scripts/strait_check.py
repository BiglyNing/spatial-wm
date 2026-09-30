#!/usr/bin/env python3
"""
Does W = 50 km admit the crossings it was chosen to admit?

  python3 scripts/strait_check.py

W was set to 50 km so that narrow, genuinely-crossed straits stay passable and open
water does not. That intent has never been checked against the *corpus*, only against
the water mask (Gate G1 measures strait widths in isolation). The two are not the same
question, and the difference is the point of this script:

  G1 asks   "how wide is the Oresund?"                       -> a fact about geography
  here we ask "is Copenhagen-Malmo an admissible edge?"      -> a fact about the corpus

An edge is judged on the water along the *great circle between two cities*, not along
the road, and not at the strait's narrowest point. A 3 km strait does not help a city
pair whose straight line happens to cross the sea 80 km further out. So the crossings
below are named by the fixed link or ferry that exists in reality, and each is tested
through the actual vocabulary cities that would have to carry it.

Verdicts are reported under both water rules, since the max rule is what changed.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from swm.cities import CityIndex                       # noqa: E402
from swm.geo import WaterMask, WetCache, haversine_km  # noqa: E402

CACHE, RAW, RUNS = ROOT/"data"/"cache", ROOT/"data"/"raw", ROOT/"runs"

# (crossing, city A, city B, what exists in reality, intended verdict)
CROSSINGS = [
    ("Oresund",          "Copenhagen", "Malmö",        "bridge, 16 km",        "open"),
    ("Great Belt",       "Copenhagen", "Århus",        "bridge, 18 km",        "open"),
    ("Fehmarn Belt",     "Copenhagen", "Kiel",         "ferry, 19 km",         "open"),
    ("Bosphorus",        "Istanbul",   "Ümraniye",     "bridge, 1 km",         "open"),
    ("Izmit bay",        "Istanbul",   "Gebze",        "bridge / land",        "open"),
    ("Gibraltar",        "Málaga",     "Tangier",      "ferry, 14 km",         "open"),
    ("Gibraltar (short)","Málaga",     "Tétouan",      "ferry, 14 km",         "open"),
    ("Dover",            "London",     "Gent",         "tunnel, 34 km",        "open"),
    ("Seto Inland Sea",  "Okayama",    "Takamatsu",    "bridge, 16 km",        "open"),
    ("Kanmon",           "Fukuoka",    "Hiroshima",    "tunnel, 1 km",         "open"),
    ("Tsugaru",          "Aomori",     "Hakodate",     "tunnel, 23 km",        "open"),
    ("Sunda",            "Cilegon",    "Bandar Lampung","ferry, 30 km",        "open"),
    ("Bali",             "Situbondo",  "Denpasar",     "ferry, 5 km",          "open"),
    ("Johor",            "Singapore",  "Johor Bahru",  "causeway, 1 km",       "open"),
    ("Penang",           "Sungai Petani","Ipoh",       "land",                 "open"),
    ("Bahrain causeway", "Manama",     "Dammam",       "causeway, 25 km",      "open"),
    ("Hong Kong-Zhuhai", "Hong Kong",  "Zhuhai",       "bridge, 55 km",        "open"),
    # --- intended to stay shut ---
    ("Irish Sea",        "Dublin",     "Liverpool",    "ferry only, 190 km",   "shut"),
    ("North Channel",    "Belfast",    "Glasgow",      "ferry only",           "shut"),
    ("Taiwan Strait",    "Xiamen",     "Taichung",     "none, 130 km",         "shut"),
    ("Korea Strait",     "Busan",      "Fukuoka",      "ferry only, 190 km",   "shut"),
    ("Florida Strait",   "Miami",      "Havana",       "none, 150 km",         "shut"),
    ("Adriatic",         "Bari",       "Tirana",       "ferry only",           "shut"),
    ("Tyrrhenian",       "Palermo",    "Naples",       "ferry only",           "shut"),
    ("Aegean",           "Athens",     "Izmir",        "ferry only",           "shut"),
    ("Bering",           "Anchorage",  "Komsomolsk-on-Amur", "none",           "shut"),
]

def main() -> int:
    idx = CityIndex.load(CACHE / "cities_cities15000_pop250000.parquet")
    df = idx.df
    lat, lon = df.lat.to_numpy(), df.lon.to_numpy()
    name_to_row = {}
    for i, nm in enumerate(df.name.to_numpy()):
        name_to_row.setdefault(str(nm), i)
    water = WaterMask.load_or_build(RAW, CACHE, "50m")
    cache = WetCache(CACHE / "wet_50m.sqlite", water, lat, lon)

    W = 50.0
    rows, missing = [], []
    for label, a, b, reality, intent in CROSSINGS:
        if a not in name_to_row or b not in name_to_row:
            missing.append((label, a if a not in name_to_row else b))
            continue
        i, j = name_to_row[a], name_to_row[b]
        gc, ws, wm = cache.get(int(i), int(j))
        rows.append(dict(crossing=label, a=a, b=b, reality=reality, intent=intent,
                         gc_km=float(gc), wet_sum=float(ws), wet_max=float(wm),
                         open_sum=bool(ws <= W), open_max=bool(wm <= W)))
    cache.commit()

    print(f"W = {W:.0f} km, water rule verdicts on real vocabulary city pairs\n")
    hdr = (f"{'crossing':19s}{'city pair':34s}{'gc':>7s}{'sum':>8s}{'max':>8s}"
           f"  {'sum?':5s}{'max?':5s}{'want':>6s}")
    print(hdr); print("-" * len(hdr))
    agree = disagree = 0
    for r in rows:
        want_open = r["intent"] == "open"
        ok = (r["open_max"] == want_open)
        agree += ok; disagree += (not ok)
        print(f"{r['crossing']:19s}{r['a'][:15]+'-'+r['b'][:15]:34s}"
              f"{r['gc_km']:7.0f}{r['wet_sum']:8.1f}{r['wet_max']:8.1f}  "
              f"{'open' if r['open_sum'] else 'shut':5s}"
              f"{'open' if r['open_max'] else 'shut':5s}"
              f"{r['intent']:>6s}{'' if ok else '   <-- MISMATCH'}")
    print(f"\nmax rule matches intent on {agree}/{agree+disagree} crossings")
    flips = [r for r in rows if r["open_max"] != r["open_sum"]]
    print(f"crossings the rule change reopened: {len(flips)}"
          + ("" if not flips else "  (" + ", ".join(r["crossing"] for r in flips) + ")"))
    if missing:
        print(f"\nnot in vocabulary, skipped: " +
              ", ".join(f"{lab} ({c})" for lab, c in missing))
    (RUNS / "strait_check.json").write_text(json.dumps(rows, indent=2))
    print(f"\nwrote {RUNS/'strait_check.json'}")
    return 0

if __name__ == "__main__":
    sys.exit(main())
