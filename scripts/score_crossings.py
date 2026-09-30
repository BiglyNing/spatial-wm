#!/usr/bin/env python3
"""
Score the path-level crossing audits and put the thresholds side by side.

  python3 scripts/score_crossings.py runs/aug18/crossing_audit_*.json

Verdict rule, stated once:

  intended open -- PASS if a path exists and some hop of it crosses the narrows; or, for
                   a crossing whose "reality" column is land, if a path exists at all.
  intended shut -- PASS if no path crosses the narrows. A path that routes *around* the
                   water is a pass, not a failure: the corpus should still hold a travel
                   distance for Bari-Tirana, just a long one.

Crossings whose cities are absent from a vocabulary are excluded from that column's
denominator and reported separately.
"""
from __future__ import annotations
import json, sys
from pathlib import Path

ORDER = ["pop250k", "pop100k", "pop50k", "pop15k", "coastaug"]


def verdict(r) -> str | None:
    if r.get("status") == "city_absent":
        return None
    # only Penang is genuinely a land route; "bridge / land" at Izmit is a bridge
    land = r.get("reality", "").strip() == "land"
    if r["intent"] == "open":
        if r.get("status") != "path":
            return "fail"
        if land:
            return "pass"
        return "pass" if r.get("via_narrows") else "fail"
    return "fail" if (r.get("status") == "path" and r.get("via_narrows")) else "pass"


def main(argv) -> int:
    files = [Path(a) for a in argv]
    reps = {}
    for f in files:
        d = json.loads(f.read_text())
        reps[d["tag"]] = d
    tags = [t for t in ORDER if t in reps] + [t for t in reps if t not in ORDER]

    names = [r["crossing"] for r in reps[tags[0]]["rows"]]
    print(f"{'crossing':19s}{'want':6s}" + "".join(f"{t:>22s}" for t in tags))
    print("-" * (25 + 22 * len(tags)))
    for i, nm in enumerate(names):
        row = f"{nm:19s}{reps[tags[0]]['rows'][i]['intent']:6s}"
        for t in tags:
            r = reps[t]["rows"][i]
            v = verdict(r)
            if v is None:
                cell = "absent"
            else:
                det = r.get("detour")
                cell = ("PASS" if v == "pass" else "fail")
                if r.get("status") == "path":
                    cell += f" {det:.2f}"
                    if r.get("via_narrows"):
                        cell += " via"
                else:
                    mh = r.get("min_wet_hop")
                    cell += f" hop {mh['wet_max_km']:.0f}" if mh else " no hop"
            row += f"{cell:>22s}"
        print(row)
    print()
    print(f"{'':25s}" + "".join(f"{t:>22s}" for t in tags))
    out = {}
    for t in tags:
        rows = reps[t]["rows"]
        vs = [verdict(r) for r in rows]
        n = sum(v is not None for v in vs)
        ok = sum(v == "pass" for v in vs)
        out[t] = dict(n_testable=n, n_pass=ok, n_cities=reps[t]["n_cities"],
                      n_components=reps[t]["n_components"],
                      absent=[r["crossing"] for r, v in zip(rows, vs) if v is None],
                      failures=[r["crossing"] for r, v in zip(rows, vs) if v == "fail"])
    cells = [f"{out[t]['n_pass']}/{out[t]['n_testable']}" for t in tags]
    print(f"{'verdict':25s}" + "".join(f"{c:>22s}" for c in cells))
    for t in tags:
        print(f"\n{t}: {out[t]['n_cities']:,} cities, {out[t]['n_components']} components")
        print(f"  failures: {', '.join(out[t]['failures']) or 'none'}")
        print(f"  absent:   {', '.join(out[t]['absent']) or 'none'}")
    Path("runs/aug18/crossing_scores.json").write_text(json.dumps(out, indent=2))
    print("\nwrote runs/aug18/crossing_scores.json")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
