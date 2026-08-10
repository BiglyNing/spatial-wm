#!/usr/bin/env python3
"""
Fetch and hash the two external inputs the whole project is conditioned on.

  * GeoNames cities dump  -- the point set (§3.1)
  * Natural Earth 1:50m ocean + lakes -- the water mask (§3.1)

Both are written to data/raw/ with a PROVENANCE.md recording SHA256 and fetch date.
GeoNames is a rolling dump with no version tag, so the hash is the only version
identifier that exists; Natural Earth is pinned to a release tag.

  python3 scripts/download_data.py                 # cities15000 + NE 50m
  python3 scripts/download_data.py --cities cities5000
  python3 scripts/download_data.py --also-10m      # for the §6.3 resolution ceiling
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"

GEONAMES = "https://download.geonames.org/export/dump/{name}.zip"

# Pinned Natural Earth release.  naciscdn is the canonical CDN; the GitHub mirror
# below is the fallback when it is unreachable.
NE_TAG = "v5.1.2"
NE_CDN = "https://naciscdn.org/naturalearth/{res}/physical/{layer}.zip"
NE_MIRROR = ("https://github.com/nvkelso/natural-earth-vector/raw/"
             f"{NE_TAG}/zips/{{layer}}.zip")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(urls: list[str], dest: Path) -> Path:
    """Try each URL in order; keep the first that works."""
    if dest.exists():
        print(f"  have {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)")
        return dest
    last = None
    for url in urls:
        try:
            print(f"  fetching {url}")
            with urllib.request.urlopen(url, timeout=120) as r:
                data = r.read()
            dest.write_bytes(data)
            print(f"  wrote {dest.name} ({len(data) / 1e6:.1f} MB)")
            return dest
        except Exception as e:  # noqa: BLE001 -- report and try the mirror
            print(f"    failed: {type(e).__name__}: {e}")
            last = e
    raise RuntimeError(f"all sources failed for {dest.name}") from last


def unzip(path: Path, into: Path) -> list[str]:
    into.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        z.extractall(into)
    return names


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cities", default="cities15000",
                   choices=["cities500", "cities1000", "cities5000", "cities15000"],
                   help="GeoNames population threshold (default cities15000, ~26k pts)")
    p.add_argument("--also-10m", action="store_true",
                   help="also fetch 1:10m coastline, for the §6.3 resolution ceiling")
    args = p.parse_args(argv)

    RAW.mkdir(parents=True, exist_ok=True)
    records: list[tuple[str, str, str]] = []

    print(f"GeoNames: {args.cities}")
    z = fetch([GEONAMES.format(name=args.cities)], RAW / f"{args.cities}.zip")
    members = unzip(z, RAW / args.cities)
    records.append((f"{args.cities}.zip", sha256(z), f"members: {', '.join(members)}"))

    layers = [("50m", "ne_50m_ocean"), ("50m", "ne_50m_lakes")]
    if args.also_10m:
        layers += [("10m", "ne_10m_ocean"), ("10m", "ne_10m_lakes")]

    for res, layer in layers:
        print(f"Natural Earth {NE_TAG}: {layer}")
        z = fetch([NE_CDN.format(res=res, layer=layer),
                   NE_MIRROR.format(layer=layer)], RAW / f"{layer}.zip")
        unzip(z, RAW / layer)
        records.append((f"{layer}.zip", sha256(z), f"Natural Earth {NE_TAG}"))

    prov = RAW / "PROVENANCE.md"
    lines = [f"# Data provenance",
             f"",
             f"Fetched {datetime.now(timezone.utc).isoformat()} by `scripts/download_data.py`.",
             f"",
             f"Labels are a deterministic function of these files. Any change to a hash",
             f"below invalidates every cached water computation and every generated shard.",
             f"",
             f"| file | sha256 | note |",
             f"|---|---|---|"]
    for name, h, note in records:
        lines.append(f"| `{name}` | `{h}` | {note} |")
    prov.write_text("\n".join(lines) + "\n")

    print(f"\nwrote {prov}")
    for name, h, _ in records:
        print(f"  {name:24s} {h[:16]}…")
    return 0


if __name__ == "__main__":
    sys.exit(main())
