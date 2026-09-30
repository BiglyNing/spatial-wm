#!/usr/bin/env python3
"""
Task 51, Block A -- sum whatever replay shards are on disk.

Reads every `shard*.npz` in the replay directory, sums the three pair matrices and the
three per-city degree vectors, and writes the merged tallies plus a manifest saying
exactly which shards contributed and how many examples each had reached. Shards are
snapshotted every 50k accepted examples, so this is meaningful at any point: a merge run
at 40% completion is a smaller but unbiased tally, not a broken one.

Shards are also merged SEPARATELY for group A (even shards) and group B (odd), each with
its own RNG stream. Those two are the independent subsamples the headline result has to
be shown stable across.

  python3 scripts/t51_merge_replay.py
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from swm.locks import single_writer, write_json_guarded                # noqa: E402

SRC = Path("/tmp/rnx2bc_swm/t51_replay")
OUT = ROOT / "runs" / "sep04" / "t51_replay_merged"
V = 9521


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(SRC))
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)
    src, out = Path(a.src), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    files = sorted(glob.glob(str(src / "shard*.npz")))
    if not files:
        raise SystemExit(f"no shards in {src}")
    groups = {"ALL": np.zeros(0), "A": None, "B": None}
    acc = {g: {k: np.zeros((V, V), dtype=np.int64) for k in ("win", "lab", "path")}
           for g in ("ALL", "A", "B")}
    lsum = {g: np.zeros((V, V), dtype=np.float64) for g in ("ALL", "A", "B")}
    deg = {g: {k: np.zeros(V, dtype=np.int64) for k in ("win_deg", "lab_deg", "path_deg")}
           for g in ("ALL", "A", "B")}
    metas, tot = [], {"ALL": 0, "A": 0, "B": 0}
    t0 = time.time()
    for f in files:
        try:
            z = np.load(f)
            m = json.loads(bytes(z["meta"]).decode())
        except Exception as e:                                          # noqa: BLE001
            print(f"  !! {f}: unreadable ({e!r}) -- skipped", flush=True)
            continue
        g = m["group"]
        for k in ("win", "lab", "path"):
            arr = z[k]
            acc["ALL"][k] += arr
            acc[g][k] += arr
        if "labsum" in z.files:
            ls = z["labsum"].astype(np.float64)
            lsum["ALL"] += ls
            lsum[g] += ls
        for k in ("win_deg", "lab_deg", "path_deg"):
            deg["ALL"][k] += z[k]
            deg[g][k] += z[k]
        tot["ALL"] += m["accepted"]; tot[g] += m["accepted"]
        metas.append(m)
        print(f"  + {Path(f).name} group {g} accepted {m['accepted']:,} "
              f"verify_fail {m['verify_failures']}", flush=True)

    for g in ("ALL", "A", "B"):
        if tot[g] == 0:
            continue
        np.savez(out / f"tally_{g}.npz",
                 win=acc[g]["win"], lab=acc[g]["lab"], path=acc[g]["path"],
                 labsum=lsum[g],
                 **{k: deg[g][k] for k in deg[g]})
    man = {"task": 51, "block": "A", "unit": "merge_replay",
           "schema": "t51.merge.v2", "src": str(src),
           "n_shards": len(metas), "accepted_total": tot,
           "verify_failures_total": int(sum(m["verify_failures"] for m in metas)),
           "verify_calls_total": int(sum(m["verify_calls_done"] for m in metas)),
           "all_complete": all(m["complete"] for m in metas),
           "shards": metas, "seconds": round(time.time() - t0, 1),
           "host": os.uname().nodename, "written": time.strftime("%F %T")}
    dest = out / "manifest.json"
    with single_writer(dest):
        write_json_guarded(dest, man)
    print(f"\nmerged {len(metas)} shards, {tot['ALL']:,} accepted examples "
          f"(A {tot['A']:,} / B {tot['B']:,}), verify failures "
          f"{man['verify_failures_total']}/{man['verify_calls_total']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
