#!/usr/bin/env python3
"""
Task 51, Block A prep -- replay the PRODUCTION generator and tally, per city pair, the
three exposure quantities the regression battery needs.

There is no saved corpus at this operating point: `regime = fresh_per_batch`, so window
co-occurrence, on-path co-occurrence and label counts exist only as a property of the
stream. §6's `exposure.npz` tallies are per *city*, not per pair, and no per-pair tally
has ever been written. This produces one.

Nothing here re-implements generation. The spec is rebuilt from
`runs/t39_d64_transformer_seed0/config.json`, the centre split is asserted against that
run's recorded sha, and every example comes from `Generator.attempt()` unmodified. The
only hook is on `graph.on_path_exposure`, replaced by a version that computes the SAME
per-city counts (checked element-for-element against the original on the first
`--verify-calls` invocations, then trusted) and additionally records the pair-level
route co-occurrence the original throws away.

Counted quantities, all symmetric V x V int32:
  WIN   pairs drawn into the same 250-city subset          (window co-occurrence)
  LAB   pairs that received a label, (source, destination)  (supervision count)
  LABSUM sum of log(travel km) over those labels            (so LABSUM/LAB is the mean
        label the model was actually trained on for that pair). Added after an audit
        found that `t43_globalD`, the global k-NN shortest path Block A had been using
        as its travel term, ranks pairs only at Spearman 0.77-0.90 against the real
        subset-specific label WITHIN a distance band -- see `t51_travelcheck.py`.
  PATH  pairs both lying on one shortest path from the source, counted once per
        destination whose route contains both               (on-path co-occurrence)

PATH is computed from the shortest-path tree rather than by enumerating path vertex
pairs. For u an ancestor of v in the tree, the number of destinations t whose route
contains both is exactly the number of destinations routed through v, so one upward walk
per node gives every pair at O(sum of depths) instead of O(sum of path lengths squared).
The per-city intermediate count the production tally uses falls out of the same pass as
`pass_count[v] - 1`, which is what the verify check compares.

Snapshots are written every `--snap-every` accepted examples, atomically, so a shard
killed at 40% leaves 40% readable. Each shard is self-describing; `t51_merge_replay.py`
sums whatever is on disk.

  python3 scripts/t51_replay.py --shard 0 --nshards 24 --target 200000
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import swm.generate as GEN                                             # noqa: E402
from swm.generate import GenConfig                                     # noqa: E402
from swm.graph import EdgeRules, path_to                               # noqa: E402
from swm.graph import on_path_exposure as ORIG_ON_PATH                 # noqa: E402
from swm.stream import StreamSpec, _sha_of, build_generator, split_centres  # noqa: E402

CACHE = ROOT / "data" / "cache"
FRAME = "cities_cities15000_wdedup_pop50000.parquet"
REF_RUN = ROOT / "runs" / "t39_d64_transformer_seed0"
LOCAL = Path("/tmp/rnx2bc_swm")
OUT = ROOT / "runs" / "sep04" / "t51_replay"
V = 9521

# --------------------------------------------------------------------------- the hook
_SINK = {"pairs_u": [], "pairs_v": [], "pairs_w": [],
         "verify_left": 0, "verify_fail": 0, "verify_done": 0}


def hooked_on_path_exposure(g, source, dist, pred):
    """Production-identical per-city counts, plus the pair-level route tally.

    `pass_count[v]` = number of reachable destinations t (t != source) whose shortest
    route from `source` contains v, counting t == v itself. The production quantity --
    appearances as an *intermediate* city, endpoints excluded -- is `pass_count[v] - 1`
    for every reachable v, and 0 elsewhere.
    """
    n = g.n
    reach = np.isfinite(dist)
    reach[source] = False
    cnt = reach.astype(np.int64)                 # each destination is its own endpoint
    # accumulate up the tree, deepest first: dist is monotone along a shortest path, so
    # sorting by dist descending guarantees a child is processed before its parent.
    order = np.argsort(np.where(np.isfinite(dist), dist, -np.inf))[::-1]
    for v in order:
        if v == source or not reach[v]:
            continue
        p = pred[v]
        if p >= 0:
            cnt[p] += cnt[v]
    counts = np.zeros(n, dtype=np.int32)
    m = reach & (cnt > 0)
    counts[m] = (cnt[m] - 1).astype(np.int32)
    counts[source] = 0

    if _SINK["verify_left"] > 0:
        ref = ORIG_ON_PATH(g, source, dist, pred)
        _SINK["verify_left"] -= 1
        _SINK["verify_done"] += 1
        if not np.array_equal(ref, counts):
            _SINK["verify_fail"] += 1

    # pair tally: every (ancestor, node) pair, weighted by that node's pass count.
    # `g.city_ids` IS the local -> global map: `build_subset_graph` is called with the
    # drawn `rows` and defines local index order by it, so no plumbing is needed to
    # recover it inside the hook.
    rows = g.city_ids
    uu, vv, ww = [], [], []
    for v in range(n):
        if v == source or not reach[v]:
            continue
        w = int(cnt[v])
        a = pred[v]
        rv = rows[v]
        while a >= 0:
            uu.append(rows[a]); vv.append(rv); ww.append(w)
            if a == source:
                break
            a = pred[a]
    if uu:
        _SINK["pairs_u"].append(np.asarray(uu, dtype=np.int32))
        _SINK["pairs_v"].append(np.asarray(vv, dtype=np.int32))
        _SINK["pairs_w"].append(np.asarray(ww, dtype=np.int32))
    return counts


# --------------------------------------------------------------------------- accumulate
def flush_path(flat, sink):
    if not sink["pairs_u"]:
        return
    u = np.concatenate(sink["pairs_u"]).astype(np.int64)
    v = np.concatenate(sink["pairs_v"]).astype(np.int64)
    w = np.concatenate(sink["pairs_w"]).astype(np.int64)
    sink["pairs_u"].clear(); sink["pairs_v"].clear(); sink["pairs_w"].clear()
    lo = np.minimum(u, v); hi = np.maximum(u, v)
    idx = lo * V + hi
    o = np.argsort(idx, kind="stable")
    idx = idx[o]; w = w[o]
    keys, start = np.unique(idx, return_index=True)
    tot = np.add.reduceat(w, start)
    flat[keys] += tot.astype(np.int64)      # keys are unique, so plain fancy-index
                                            # accumulation is correct and ~50x faster
                                            # than np.add.at


def build_spec():
    cfgj = json.loads((REF_RUN / "config.json").read_text())
    st = cfgj["stream"]; er = st["edge_rules"]; gc = st["gen_config"]
    if st.get("pair_holdout") or st.get("aux"):
        raise SystemExit("reference run carries a pair holdout or an auxiliary mix; "
                         "this replay reproduces the plain t39 stream only")
    rules = EdgeRules(k=er["k"], alpha=er["alpha"], w_km=er["w_km"], water_rule="max",
                      cap_mode=er["cap_mode"], cap_c=er["cap_c"], cap_f=er["cap_f"])
    cfg = GenConfig(n_min=gc["n_min"], n_max=gc["n_max"], pool_min=gc["pool_min"],
                    radius_km_lo=gc["radius_km_lo"], radius_km_hi=gc["radius_km_hi"],
                    detour_tau=gc["detour_tau"], min_reach_frac=gc["min_reach_frac"],
                    min_travel_km=gc["min_travel_km"])
    train_c, _ = split_centres(V, 0.10, seed=0)
    got = _sha_of(train_c)
    if len(train_c) != st["n_centres"] or got != st["centres_sha"]:
        raise SystemExit(f"centre split does not reproduce t39: {len(train_c)}/{got} "
                         f"vs {st['n_centres']}/{st['centres_sha']}")
    wet = LOCAL / "wet_50m.sqlite"
    if not wet.exists():
        wet = CACHE / "wet_50m.sqlite"
        print(f"!! local wet cache absent, falling back to NFS ({wet}) -- slow", flush=True)
    spec = StreamSpec(cities_path=CACHE / FRAME, cache_dir=CACHE, raw_dir=ROOT / "data" / "raw",
                      wet_cache_path=wet, rules=rules, cfg=cfg, centres=train_c,
                      window_scales_stem=st["window_scales"],
                      batch_size=st["batch_size"], n_max=st["n_max"], seed=st["seed"],
                      n_workers=st["n_workers"])
    return spec, cfgj, got


def snapshot(dest: Path, WIN, LAB, LABSUM, PATHflat, deg, meta):
    tmp = dest.with_suffix(".tmp.npz")
    np.savez(tmp, win=WIN, lab=LAB, labsum=LABSUM, path=PATHflat.reshape(V, V),
             win_deg=deg["win"], lab_deg=deg["lab"], path_deg=deg["path"],
             meta=np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8))
    os.replace(tmp, dest)
    (dest.parent / (dest.stem + ".meta.json")).write_text(json.dumps(meta, indent=2))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, required=True)
    ap.add_argument("--nshards", type=int, required=True)
    ap.add_argument("--target", type=int, default=200_000,
                    help="accepted examples this shard aims for")
    ap.add_argument("--snap-every", type=int, default=10_000)
    ap.add_argument("--flush-every", type=int, default=2_000)
    ap.add_argument("--verify-calls", type=int, default=300)
    ap.add_argument("--out-dir", default=str(OUT))
    a = ap.parse_args(argv)

    spec, cfgj, csha = build_spec()
    # Group A / B: even and odd shards, independent RNG streams, merged separately so
    # the headline can be shown stable across two independent subsamples (§A stats).
    group = "A" if a.shard % 2 == 0 else "B"
    # worker_id keys the RNG exactly as a training worker's does; shards use ids well
    # past the 20 the trained run used, so no shard replays a training worker's stream
    # (that would double-count, not add).
    worker_id = 1000 + a.shard
    gen = build_generator(spec, worker_id=worker_id)

    WIN = np.zeros((V, V), dtype=np.int32)
    LAB = np.zeros((V, V), dtype=np.int32)
    LABSUM = np.zeros((V, V), dtype=np.float32)
    PATH = np.zeros(V * V, dtype=np.int64)
    deg = {"win": np.zeros(V, np.int64), "lab": np.zeros(V, np.int64),
           "path": np.zeros(V, np.int64)}

    GEN.on_path_exposure = hooked_on_path_exposure
    _SINK["verify_left"] = a.verify_calls

    outd = Path(a.out_dir); outd.mkdir(parents=True, exist_ok=True)
    dest = outd / f"shard{a.shard:03d}.npz"

    t0 = time.time(); acc = 0; last_flush = 0
    while acc < a.target:
        ex = gen.attempt()
        if ex is None:
            continue
        acc += 1
        rows = ex.city_ids.astype(np.int64)
        WIN[np.ix_(rows, rows)] += 1
        deg["win"][rows] += 1
        src = int(rows[ex.source_pos])
        tg = rows[ex.valid]
        if tg.size:
            LAB[src, tg] += 1
            LAB[tg, src] += 1
            ld = ex.log_dist[ex.valid].astype(np.float32)
            LABSUM[src, tg] += ld
            LABSUM[tg, src] += ld
            deg["lab"][src] += tg.size
            deg["lab"][tg] += 1             # rows are unique within an example
        if acc - last_flush >= a.flush_every:
            flush_path(PATH, _SINK)
            last_flush = acc
        if acc % a.snap_every == 0:
            flush_path(PATH, _SINK); last_flush = acc
            _write(dest, WIN, LAB, LABSUM, PATH, deg, gen, a, acc, t0, csha, cfgj,
                   group, worker_id, complete=False)
            print(f"[shard {a.shard}] {acc:,}/{a.target:,} accepted  "
                  f"{(time.time()-t0)/acc*1000:.1f} ms/acc  "
                  f"rate {gen.stats.acceptance_rate:.3f}", flush=True)

    flush_path(PATH, _SINK)
    _write(dest, WIN, LAB, LABSUM, PATH, deg, gen, a, acc, t0, csha, cfgj, group,
           worker_id, complete=(acc >= a.target))
    print(f"[shard {a.shard}] DONE {acc:,} accepted in {(time.time()-t0)/60:.1f} min",
          flush=True)
    return 0


def _write(dest, WIN, LAB, LABSUM, PATH, deg, gen, a, acc, t0, csha, cfgj, group,
           worker_id, complete):
    deg["path"][:] = 0
    for cid, c in gen.stats.exposure.items():
        deg["path"][int(cid)] = int(c)
    meta = {"task": 51, "block": "A", "schema": "t51.replay.v2",
            "shard": a.shard, "nshards": a.nshards, "group": group,
            "worker_id": worker_id, "accepted": int(acc),
            "attempted": int(gen.stats.attempted),
            "acceptance_rate": float(gen.stats.acceptance_rate),
            "rejections": dict(gen.stats.rejected),
            "target": a.target, "complete": bool(complete),
            "seconds": round(time.time() - t0, 1),
            "centres_sha": csha, "ref_run": str(REF_RUN),
            "ref_centres_sha": cfgj["stream"]["centres_sha"],
            "edge_rules": cfgj["stream"]["edge_rules"],
            "gen_config": cfgj["stream"]["gen_config"],
            "verify_calls_done": _SINK["verify_done"],
            "verify_failures": _SINK["verify_fail"],
            "host": os.uname().nodename, "pid": os.getpid(),
            "written": time.strftime("%F %T")}
    snapshot(dest, WIN, LAB, LABSUM, PATH, deg, meta)


if __name__ == "__main__":
    raise SystemExit(main())
