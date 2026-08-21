#!/usr/bin/env python3
"""
Characterize the cumulative and max-crossing water rules side by side, on *paired*
attempts, before any corpus is regenerated or any model retrained.

  python3 scripts/compare_water_rule.py --attempts 600000 --workers 36

Why paired: every rule-independent draw in `Generator.attempt` -- window centre, window
radius, subset size, subset membership, source -- happens strictly before water is
consulted, and rejection consumes no randomness. One RNG stream therefore produces the
identical sequence of attempts under either rule, and the two corpora differ *only* in
which edges the water budget admitted. Every difference reported here is caused by the
rule and nothing else, so no distributional matching or reweighting is needed.

What it answers, in the order the diagnostics matter:

  1. acceptance rate as a function of window radius. The cumulative rule prunes long
     edges hardest -- a longer segment accumulates more grazing incidents purely by
     being long -- so if it is localizing the corpus, its acceptance must fall off with
     radius while the max rule's holds up.
  2. the surviving radius distribution against the log-uniform [1500, 6000] km draw
     the config asks for. A median collapsed toward 1,500 means the effective corpus is
     far more local than the config implies.
  3. post-acceptance subset geometry: spatial extent and median nearest-neighbour
     distance.
  4. long-range supervision: co-occurrence and label coverage by true separation band,
     in particular beyond 5,000 km.
  5. masked-position rate -- unreachable destination slots, the §7.1 exclusion budget.
  6. detour-ratio distribution and per-pair label variance -- Gate G2, which the new
     corpus has to pass on its own terms rather than inheriting a pass.

Coverage measures (4) depend on corpus size, so they are reported twice: at equal
attempt budget (what the generator actually costs) and at equal accepted-example count
(what the model actually sees).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

RAW = ROOT / "data" / "raw"
CACHE = ROOT / "data" / "cache"
RUNS = ROOT / "runs"

# "none" is W = inf: the same subsets with water switched off entirely. It is the
# reference the two water rules have to be read against -- without it, an acceptance
# rate that falls with window radius under *both* rules cannot be attributed to water
# rather than to the k-NN graph simply running out of stepping stones.
RULES = ("sum", "max", "none")
REJECT_CODES = {"accepted": 0, "disconnected": 1, "no_detour": 2}
BANDS = [(0, 1000), (1000, 2500), (2500, 5000), (5000, 10000), (10000, 40000)]


# --------------------------------------------------------------------------
# worker: paired attempts
# --------------------------------------------------------------------------

def run_worker(args) -> None:
    from swm.cities import CityIndex, EARTH_R_KM
    from swm.generate import GenConfig, Generator
    from swm.geo import WaterMask, WetCache
    from swm.graph import (EdgeRules, build_subset_graph, candidate_mask,
                           detour_ratios, shortest_paths)

    index = CityIndex.load(Path(args.cities))
    water = WaterMask.load_or_build(RAW, CACHE, resolution=args.resolution)
    lat = index.df["lat"].to_numpy(dtype=np.float64)
    lon = index.df["lon"].to_numpy(dtype=np.float64)
    cache = WetCache(Path(args.wet_cache), water, lat, lon)

    cfg = GenConfig(n_min=args.n_min, n_max=args.n_max,
                    radius_km_lo=args.radius_lo, radius_km_hi=args.radius_hi,
                    detour_tau=args.detour_tau, min_reach_frac=args.min_reach_frac)
    rules = {r: EdgeRules(k=args.k, alpha=args.alpha,
                          w_km=np.inf if r == "none" else args.w_km,
                          water_rule="max" if r == "none" else r)
             for r in RULES}
    # The generator is used only for its sampling machinery: one RNG stream, shared.
    gen = Generator(index, cache, rules["sum"], cfg, seed=args.seed)

    A = args.attempts
    att = {k: np.zeros(A, dtype=np.float32) for k in
           ("radius", "n", "extent", "med_nn", "pool")}
    per = {r: {"code": np.zeros(A, dtype=np.int8),
               "reach_frac": np.full(A, np.nan, dtype=np.float32),
               "max_detour": np.full(A, np.nan, dtype=np.float32),
               "n_edges": np.zeros(A, dtype=np.int32),
               "n_candidates": np.zeros(A, dtype=np.int32),
               "n_unreach": np.zeros(A, dtype=np.int16)} for r in RULES}
    keep = {r: [] for r in RULES}

    n_att = 0
    t0 = time.time()
    while n_att < A:
        win = gen._sample_window()
        if win is None:
            continue                      # empty_window: rule-independent, not counted
        pool, radius, centre = win
        n = int(gen.rng.integers(cfg.n_min, cfg.n_max + 1))
        n = min(n, len(pool))
        rows = np.sort(gen.rng.choice(pool, size=n, replace=False))
        source = int(gen.rng.integers(n))

        first = None
        for r in RULES:
            g = build_subset_graph(rows, gen.latlon[rows], gen._wet_lookup, rules[r])
            if first is None:             # gc, extent, median NN are water-independent
                first = g
                att["radius"][n_att] = radius
                att["n"][n_att] = n
                att["extent"][n_att] = float(g.gc.max())
                att["med_nn"][n_att] = g.median_nn_km
                att["pool"][n_att] = len(pool)

            # How many edges the rule actually buys, against the water-free ceiling.
            # If these two rules produce the same edge count the change is not wired
            # in, and every downstream number would be a coincidence.
            per[r]["n_edges"][n_att] = int(g.adj.sum() // 2)
            per[r]["n_candidates"][n_att] = int(candidate_mask(
                g.gc, rules[r], g.median_nn_km).sum() // 2)

            dist, pred = shortest_paths(g, source)
            reach = np.isfinite(dist)
            reach[source] = False
            per[r]["reach_frac"][n_att] = reach.sum() / max(1, n - 1)
            per[r]["n_unreach"][n_att] = int((n - 1) - reach.sum())
            if reach.sum() < cfg.min_reach_frac * (n - 1):
                per[r]["code"][n_att] = REJECT_CODES["disconnected"]
                continue
            ratios = detour_ratios(g, source, dist)
            finite = ratios[np.isfinite(ratios)]
            md = float(finite.max()) if finite.size else 0.0
            per[r]["max_detour"][n_att] = md
            if md < cfg.detour_tau:
                per[r]["code"][n_att] = REJECT_CODES["no_detour"]
                continue
            per[r]["code"][n_att] = REJECT_CODES["accepted"]

            travel = np.where(reach, np.maximum(dist, cfg.min_travel_km), np.nan)
            keep[r].append((rows.astype(np.int32), source, np.log(travel), reach,
                            g.gc[source], radius, n_att))

        n_att += 1
        if n_att % 2000 == 0:
            rate = n_att / (time.time() - t0)
            print(f"  [w{args.worker}] {n_att}/{A} {rate:.0f} att/s "
                  f"eta {(A - n_att) / rate / 60:.1f} min "
                  f"(cache hit {cache.hit_rate:.1%})", flush=True)

    cache.commit()
    out: dict = {f"att_{k}": v for k, v in att.items()}
    for r in RULES:
        for k, v in per[r].items():
            out[f"{r}_{k}"] = v
        # accepted examples, padded to n_max
        K = len(keep[r])
        nm = cfg.n_max
        cid = np.full((K, nm), -1, dtype=np.int32)
        ld = np.full((K, nm), np.nan, dtype=np.float32)
        gk = np.full((K, nm), np.nan, dtype=np.float32)
        vd = np.zeros((K, nm), dtype=bool)
        sp = np.zeros(K, dtype=np.int16)
        nn = np.zeros(K, dtype=np.int16)
        ai = np.zeros(K, dtype=np.int32)
        for e, (ids, src, logd, val, gc0, rad, idx_att) in enumerate(keep[r]):
            m = len(ids)
            cid[e, :m] = ids
            ld[e, :m] = logd
            gk[e, :m] = gc0
            vd[e, :m] = val
            sp[e] = src
            nn[e] = m
            ai[e] = idx_att
        out.update({f"{r}_ex_city_ids": cid, f"{r}_ex_log_dist": ld,
                    f"{r}_ex_gc_km": gk, f"{r}_ex_valid": vd,
                    f"{r}_ex_source_pos": sp, f"{r}_ex_n": nn,
                    f"{r}_ex_attempt": ai})
    np.savez_compressed(args.out, **out)
    print(f"  [w{args.worker}] done {A} attempts in {(time.time()-t0)/60:.1f} min",
          flush=True)


# --------------------------------------------------------------------------
# aggregation
# --------------------------------------------------------------------------

def quant(a, qs=(0.05, 0.25, 0.5, 0.75, 0.95)) -> dict:
    a = np.asarray(a, dtype=np.float64)
    a = a[np.isfinite(a)]
    if not a.size:
        return {}
    d = {f"p{int(q*100)}": float(np.quantile(a, q)) for q in qs}
    d["mean"] = float(a.mean())
    return d


def pair_keys(cid, valid, src_pos, n_cities):
    """(sorted-pair key, log-index) for every labelled (source, destination) slot."""
    E = cid.shape[0]
    e, t = np.nonzero(valid)
    s = cid[np.arange(E), src_pos.astype(np.int64)][e]
    d = cid[e, t]
    lo = np.minimum(s, d).astype(np.int64)
    hi = np.maximum(s, d).astype(np.int64)
    return lo * n_cities + hi, e, t


def coverage_by_band(cid, valid, src_pos, n, gc_all, n_cities):
    """
    Per separation band: what share of the vocabulary's city pairs ever co-occur in a
    subset, and what share ever carry a label. Distinct-pair counts over the whole
    vocabulary, matching the §2 table -- the question is whether the corpus poses
    long-range comparisons at all, not how often.

    Marked in flat [n_cities^2] boolean arrays rather than key sets: 4.4M bits is
    nothing, and it keeps the per-example work to one vectorized scatter.
    """
    E = cid.shape[0]
    co_seen = np.zeros(n_cities * n_cities, dtype=bool)
    for e in range(E):
        ids = np.sort(cid[e, :int(n[e])].astype(np.int64))
        a, b = np.triu_indices(len(ids), k=1)
        co_seen[ids[a] * n_cities + ids[b]] = True

    lab_keys, _, _ = pair_keys(cid, valid, src_pos, n_cities)
    lab_seen = np.zeros(n_cities * n_cities, dtype=bool)
    lab_seen[lab_keys] = True

    iu, ju = np.triu_indices(n_cities, k=1)
    key_all = iu.astype(np.int64) * n_cities + ju
    d_all = gc_all[iu, ju]
    co_all = co_seen[key_all]
    lb_all = lab_seen[key_all]

    out = []
    for lo, hi in BANDS:
        m = (d_all >= lo) & (d_all < hi)
        tot = int(m.sum())
        out.append({"band_km": [lo, hi], "n_pairs": tot,
                    "ever_co_occur": float(co_all[m].mean()) if tot else 0.0,
                    "ever_labelled": float(lb_all[m].mean()) if tot else 0.0,
                    "n_labelled_pairs": int(lb_all[m].sum())})
    return out


def analyse(d: dict, rule: str, gc_all, n_cities, subsample=None, rng=None) -> dict:
    cid = d[f"{rule}_ex_city_ids"]
    ld = d[f"{rule}_ex_log_dist"]
    gk = d[f"{rule}_ex_gc_km"]
    vd = d[f"{rule}_ex_valid"]
    sp = d[f"{rule}_ex_source_pos"]
    nn = d[f"{rule}_ex_n"]
    if subsample is not None and subsample < len(nn):
        sel = rng.choice(len(nn), size=subsample, replace=False)
        cid, ld, gk, vd, sp, nn = (x[sel] for x in (cid, ld, gk, vd, sp, nn))

    res: dict = {"n_examples": int(len(nn))}

    # detour ratio over labelled slots
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(vd, np.exp(ld) / gk, np.nan)
    flat = ratio[np.isfinite(ratio)]
    res["detour_ratio"] = {"n_labelled": int(flat.size), "quantiles": quant(
        flat, (0.5, 0.75, 0.9, 0.99)),
        "frac_ge_1.05": float((flat >= 1.05).mean()),
        "frac_ge_1.3": float((flat >= 1.3).mean()),
        "frac_ge_2.0": float((flat >= 2.0).mean())}

    # masked positions: destination slots with no label
    real = cid >= 0
    src_m = np.zeros_like(real)
    src_m[np.arange(len(nn)), sp.astype(np.int64)] = True
    dest = real & ~src_m
    unreach = dest & ~vd
    res["masked"] = {"n_destination_slots": int(dest.sum()),
                     "masked_frac": float(unreach.sum() / max(1, dest.sum())),
                     "examples_with_any": float(unreach.any(axis=1).mean())}

    # per-pair label variance
    keys, e_i, t_i = pair_keys(cid, vd, sp, n_cities)
    y = ld[e_i, t_i].astype(np.float64)
    uk, inv = np.unique(keys, return_inverse=True)
    cnt = np.bincount(inv)
    s1 = np.bincount(inv, weights=y)
    s2 = np.bincount(inv, weights=y * y)
    mean = s1 / cnt
    var = np.maximum(s2 / cnt - mean ** 2, 0.0)
    rep = cnt > 1
    res["pair_variance"] = {
        "n_distinct_pairs": int(len(uk)),
        "n_repeated_pairs": int(rep.sum()),
        "repeat_fraction": float(rep.mean()),
        "mean_obs_per_pair": float(cnt.mean()),
        "median_within_pair_std": float(np.median(np.sqrt(var[rep]))) if rep.any() else 0.0,
        "within_pair_std": quant(np.sqrt(var[rep])) if rep.any() else {},
    }

    res["coverage_by_band"] = coverage_by_band(cid, vd, sp, nn, gc_all, n_cities)
    res["labels_per_example"] = float(vd.sum(axis=1).mean())
    return res


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--attempts", type=int, default=600_000)
    p.add_argument("--workers", type=int, default=36)
    p.add_argument("--seed", type=int, default=77_000)
    p.add_argument("--cities", default=str(CACHE / "cities_cities15000_pop250000.parquet"))
    p.add_argument("--resolution", default="50m")
    p.add_argument("--wet-cache", default=str(CACHE / "wet_50m.sqlite"))
    p.add_argument("--scratch", default="/tmp")
    p.add_argument("--out", default=str(RUNS / "water_rule_compare"))
    # rules / generation, matched to the main2k corpus
    p.add_argument("--k", type=int, default=6)
    p.add_argument("--alpha", type=float, default=3.0)
    p.add_argument("--w-km", type=float, default=50.0)
    p.add_argument("--n-min", type=int, default=20)
    p.add_argument("--n-max", type=int, default=50)
    p.add_argument("--radius-lo", type=float, default=1500.0)
    p.add_argument("--radius-hi", type=float, default=6000.0)
    p.add_argument("--detour-tau", type=float, default=1.3)
    p.add_argument("--min-reach-frac", type=float, default=0.5)
    p.add_argument("--worker", type=int, default=None, help=argparse.SUPPRESS)
    args = p.parse_args(argv)

    if args.worker is not None:
        run_worker(args)
        return 0

    scratch = Path(args.scratch)
    per_worker = -(-args.attempts // args.workers)
    outs = [scratch / f"swm_wrcmp_{w}.npz" for w in range(args.workers)]
    caches = [scratch / f"swm_wrcmp_wet_{w}.sqlite" for w in range(args.workers)]
    t0 = time.time()
    print(f"{args.attempts:,} paired attempts over {args.workers} workers "
          f"({per_worker:,} each)")

    import shutil
    from swm.geo import WetCache
    WetCache(Path(args.wet_cache))              # migrate before copying
    procs = []
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
    for w in range(args.workers):
        shutil.copy(args.wet_cache, caches[w])
        cmd = [sys.executable, "-u", str(Path(__file__).resolve()),
               "--worker", str(w), "--attempts", str(per_worker),
               "--seed", str(args.seed + 1000 * (w + 1)),
               "--cities", args.cities, "--resolution", args.resolution,
               "--wet-cache", str(caches[w]), "--out", str(outs[w]),
               "--k", str(args.k), "--alpha", str(args.alpha),
               "--w-km", str(args.w_km), "--n-min", str(args.n_min),
               "--n-max", str(args.n_max), "--radius-lo", str(args.radius_lo),
               "--radius-hi", str(args.radius_hi),
               "--detour-tau", str(args.detour_tau),
               "--min-reach-frac", str(args.min_reach_frac)]
        log = open(ROOT / "logs" / f"wrcmp_p{w}.log", "w")
        procs.append(subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                                      env=env))
        time.sleep(0.2)
    failed = [w for w, pr in enumerate(procs) if pr.wait() != 0]
    if failed:
        print(f"!! workers {failed} failed -- see logs/wrcmp_p*.log")
        return 1
    print(f"attempts done in {(time.time() - t0) / 60:.1f} min")

    # ---- merge worker output ------------------------------------------
    parts = [np.load(o) for o in outs]
    d: dict = {}
    for k in parts[0].files:
        arrs = [p[k] for p in parts]
        if arrs[0].ndim == 2:
            width = max(a.shape[1] for a in arrs)
            arrs = [np.pad(a, ((0, 0), (0, width - a.shape[1])),
                           constant_values=(-1 if a.dtype == np.int32 else 0))
                    if a.shape[1] < width else a for a in arrs]
        d[k] = np.concatenate(arrs, axis=0)
    for o, c in zip(outs, caches):
        o.unlink(missing_ok=True)
        c.unlink(missing_ok=True)

    from swm.cities import CityIndex
    from swm.geo import pairwise_haversine_km
    index = CityIndex.load(Path(args.cities))
    latlon = index.df[["lat", "lon"]].to_numpy(dtype=np.float64)
    gc_all = pairwise_haversine_km(latlon)
    n_cities = index.n

    A = len(d["att_radius"])
    report: dict = {"attempts": int(A), "n_cities": int(n_cities),
                    "config": {k: v for k, v in vars(args).items()
                               if k not in ("worker", "out", "scratch")},
                    "rules": {}}

    # ---- 1. acceptance overall and against window radius ---------------
    edges = np.array([1500, 1900, 2400, 3000, 3800, 4700, 6000], dtype=float)
    rad = d["att_radius"].astype(float)
    binned = np.digitize(rad, edges) - 1
    for r in RULES:
        code = d[f"{r}_code"]
        acc = code == REJECT_CODES["accepted"]
        rr = {"acceptance_rate": float(acc.mean()),
              "n_accepted": int(acc.sum()),
              "reject_disconnected": float((code == REJECT_CODES["disconnected"]).mean()),
              "reject_no_detour": float((code == REJECT_CODES["no_detour"]).mean()),
              "acceptance_by_radius": [],
              "radius_accepted": quant(rad[acc]),
              "radius_prior": quant(rad),
              "extent_accepted": quant(d["att_extent"][acc]),
              "extent_prior": quant(d["att_extent"]),
              "median_nn_accepted": quant(d["att_med_nn"][acc]),
              "median_nn_prior": quant(d["att_med_nn"]),
              "reach_frac_all_attempts": quant(d[f"{r}_reach_frac"]),
              "edges_per_subset": quant(d[f"{r}_n_edges"].astype(float)),
              "candidate_edges_per_subset": quant(
                  d[f"{r}_n_candidates"].astype(float)),
              "edges_kept_frac": float(d[f"{r}_n_edges"].sum()
                                       / max(1, d[f"{r}_n_candidates"].sum())),
              }
        for b in range(len(edges) - 1):
            m = binned == b
            if not m.any():
                continue
            rr["acceptance_by_radius"].append(
                {"lo": float(edges[b]), "hi": float(edges[b + 1]),
                 "n_attempts": int(m.sum()),
                 "acceptance": float(acc[m].mean()),
                 "reject_disconnected": float(
                     (d[f"{r}_code"][m] == REJECT_CODES["disconnected"]).mean()),
                 "mean_reach_frac": float(np.nanmean(d[f"{r}_reach_frac"][m]))})
        report["rules"][r] = rr

    # ---- 2. corpus-level metrics, at equal attempts and equal size -----
    n_min_acc = min(int((d[f"{r}_code"] == 0).sum()) for r in RULES)
    rng = np.random.default_rng(0)
    for r in RULES:
        report["rules"][r]["equal_attempts"] = analyse(d, r, gc_all, n_cities)
        report["rules"][r]["equal_size"] = analyse(d, r, gc_all, n_cities,
                                                   subsample=n_min_acc, rng=rng)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "compare.json").write_text(json.dumps(report, indent=2, default=float))
    np.savez_compressed(out_dir / "attempts.npz",
                        **{k: v for k, v in d.items() if not k.endswith(
                            ("_ex_city_ids", "_ex_log_dist", "_ex_gc_km", "_ex_valid"))})
    print(f"wrote {out_dir / 'compare.json'}")

    # ---- console summary ----------------------------------------------
    names = {"sum": "sum (cumulative)", "max": "max (crossing)", "none": "no water"}
    print("\n" + f"{'':22s}" + "".join(f"{names[r]:>20s}" for r in RULES))

    def row(label, f):
        print(f"{label:22s}" + "".join(f"{f(r):>20s}" for r in RULES))
    R = report["rules"]
    row("acceptance", lambda r: f"{R[r]['acceptance_rate']:.1%}")
    row("edges/subset", lambda r: f"{R[r]['edges_per_subset']['mean']:.1f}")
    row("edges kept of cand.", lambda r: f"{R[r]['edges_kept_frac']:.1%}")
    row("rej disconnected", lambda r: f"{R[r]['reject_disconnected']:.1%}")
    row("radius median", lambda r: f"{R[r]['radius_accepted']['p50']:,.0f} km")
    row("extent median", lambda r: f"{R[r]['extent_accepted']['p50']:,.0f} km")
    row("masked frac", lambda r: f"{R[r]['equal_attempts']['masked']['masked_frac']:.1%}")
    row("detour p50", lambda r: f"{R[r]['equal_attempts']['detour_ratio']['quantiles']['p50']:.3f}")
    row(">=5000km labelled", lambda r: f"{R[r]['equal_size']['coverage_by_band'][3]['ever_labelled']:.1%}")
    print(f"\nprior radius median {np.median(rad):,.0f} km "
          f"(log-uniform [{args.radius_lo:,.0f}, {args.radius_hi:,.0f}])")
    print(f"\nacceptance by window radius")
    print(f"  {'band':>16s}" + "".join(f"{r:>10s}" for r in RULES))
    for b, e in enumerate(R["sum"]["acceptance_by_radius"]):
        print(f"  {e['lo']:,.0f}-{e['hi']:,.0f}".rjust(18)
              + "".join(f"{R[r]['acceptance_by_radius'][b]['acceptance']:>10.1%}"
                        for r in RULES))
    print(f"\nmean reach fraction by window radius (all attempts, pre-acceptance)")
    print(f"  {'band':>16s}" + "".join(f"{r:>10s}" for r in RULES))
    for b, e in enumerate(R["sum"]["acceptance_by_radius"]):
        print(f"  {e['lo']:,.0f}-{e['hi']:,.0f}".rjust(18)
              + "".join(f"{R[r]['acceptance_by_radius'][b]['mean_reach_frac']:>10.3f}"
                        for r in RULES))
    print(f"\nTOTAL {(time.time() - t0) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
