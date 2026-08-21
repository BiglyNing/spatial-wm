#!/usr/bin/env python3
"""
Corpus-design sweep for the relative length cap. Structural evidence only -- nothing
here trains or scores a model, because accuracy is not comparable across corpus
definitions.

  python3 scripts/cap_sweep.py --stage stability
  python3 scripts/cap_sweep.py --stage health --attempts 300000 --workers 30

Stage `stability` asks whether a cap definition is even usable. The cap is alpha times
a statistic of the subset's nearest-neighbour distances, and subsets hold only 20-50
points, so a tail statistic will swing with whichever isolated cities happened to be
drawn. A definition whose realized cap moves a lot across resamples of the *same
window* makes the label for a fixed pair depend on subset composition for reasons that
have nothing to do with geometry -- which inflates label variance, lowers the
label-stability ceiling, and adds exactly the composition dependence that already
needed centroid subtraction to control elsewhere. Disqualifying, whatever its coverage
numbers look like.

Stage `health` runs alpha x {median, p75, p90} on paired attempts -- one RNG stream,
every configuration sees identical draws -- and records every metric against the
*realized cap in km*, not against the (percentile, alpha) label, because those two
knobs are confounded: p90 at alpha=3 can land on the same realized cap as median at
alpha=4.
"""
from __future__ import annotations
import argparse, json, os, subprocess, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
RAW, CACHE, RUNS = ROOT/"data"/"raw", ROOT/"data"/"cache", ROOT/"runs"

ALPHAS = [2.0, 3.0, 4.0, 6.0]
STATS = ["median", "p75", "p90"]
# Two reference statistics that do not depend on which cities were drawn.
#
#   winmed -- alpha x median NN over *every* eligible city inside the window radius.
#             Deterministic given (centre, radius), so its within-window spread is
#             1.00x like an absolute cap, while its level still tracks local density
#             the way the adaptive definitions do. This is the arm that tests whether
#             those two properties can be had at once.
#   fixmed -- the same statistic over a fixed 1,000 km band around the centre,
#             ignoring the window radius. It is the control on winmed: if the two
#             agree, the window-level reference adds nothing beyond local density, and
#             the radius-adaptivity that flattens acceptance is doing the work.
REF_RADIUS_KM = 1000.0
REF_STATS = ["winmed", "fixmed"]
# The reference statistic is computed over the *whole* within-window vocabulary, which
# is far denser than a 20-50 city subset -- its median NN is 61 km against the subset's
# 223 km. It therefore needs its own alpha grid to land on the same realized caps in km
# as the other arms, which is the axis everything is plotted against.
REF_ALPHAS = [6.0, 11.0, 17.0, 23.0, 34.0]
# Absolute caps in km carry the same grid as a fourth "definition". They are the
# zero-spread comparator: an absolute cap cannot move across resamples of a window, so
# if the adaptive definitions buy nothing at matched realized cap, this is what the
# decision rule collapses to. Values chosen to span the realized-cap range the
# adaptive definitions cover.
ABS_CAPS = [350.0, 550.0, 700.0, 900.0, 1400.0]
CONFIGS = ([(s, a) for s in STATS for a in ALPHAS]
           + [("abs", c) for c in ABS_CAPS]
           + [(s, a) for s in REF_STATS for a in REF_ALPHAS])
RADIUS_EDGES = np.array([1500., 2400., 3800., 6000.])
BANDS = [(0, 500), (500, 2000), (2000, 5000), (5000, 40000)]
W_KM = 50.0
K = 6


def nn_stat(gc: np.ndarray, which: str) -> float:
    """The subset statistic the cap is relative to."""
    d = gc.copy()
    np.fill_diagonal(d, np.inf)
    nn = d.min(axis=1)
    if which == "median":
        return float(np.median(nn))
    if which == "p75":
        return float(np.quantile(nn, 0.75))
    if which == "p90":
        return float(np.quantile(nn, 0.90))
    raise ValueError(which)


# ---------------------------------------------------------------- stability
def stage_stability(args) -> dict:
    from swm.cities import CityIndex, EARTH_R_KM
    from swm.geo import pairwise_haversine_km

    idx = CityIndex.load(Path(args.cities))
    latlon = idx.df[["lat", "lon"]].to_numpy(dtype=np.float64)
    tree = idx.tree()
    latlon_rad = idx.latlon_rad
    rng = np.random.default_rng(args.seed)

    per_stat = {s: [] for s in STATS + REF_STATS}     # within-window p95/p5, per centre
    per_stat_iqr = {s: [] for s in STATS + REF_STATS}  # within-window IQR / median
    per_stat_lvl = {s: [] for s in STATS + REF_STATS}  # the statistic itself, pooled

    centres = 0
    while centres < args.centres:
        c = int(rng.integers(idx.n))
        radius = float(np.exp(rng.uniform(np.log(1500.), np.log(6000.))))
        pool = tree.query_radius(latlon_rad[c:c+1], r=radius / EARTH_R_KM)[0]
        if len(pool) < 20:
            continue
        vals = {s: [] for s in STATS + REF_STATS}
        ref_pool = tree.query_radius(latlon_rad[c:c+1], r=radius / EARTH_R_KM)[0]
        from sklearn.neighbors import BallTree as _BT
        _t = _BT(latlon_rad[ref_pool], metric="haversine")
        _d, _ = _t.query(latlon_rad[ref_pool], k=2)
        _winmed = float(np.median(_d[:, 1]) * EARTH_R_KM)
        _fp = tree.query_radius(latlon_rad[c:c+1], r=REF_RADIUS_KM / EARTH_R_KM)[0]
        if len(_fp) >= 2:
            _t2 = _BT(latlon_rad[_fp], metric="haversine")
            _d2, _ = _t2.query(latlon_rad[_fp], k=2)
            _fixmed = float(np.median(_d2[:, 1]) * EARTH_R_KM)
        else:
            _fixmed = _winmed
        for _ in range(args.resamples):
            n = min(int(rng.integers(20, 51)), len(pool))
            rows = rng.choice(pool, size=n, replace=False)
            gc = pairwise_haversine_km(latlon[rows])
            for s in STATS:
                vals[s].append(nn_stat(gc, s))
            vals["winmed"].append(_winmed)
            vals["fixmed"].append(_fixmed)
        for s in STATS + REF_STATS:
            v = np.array(vals[s])
            per_stat[s].append(np.quantile(v, .95) / max(1e-9, np.quantile(v, .05)))
            per_stat_iqr[s].append((np.quantile(v, .75) - np.quantile(v, .25))
                                   / max(1e-9, np.median(v)))
            per_stat_lvl[s].extend(v.tolist())
        centres += 1

    out = {"centres": args.centres, "resamples": args.resamples, "by_stat": {}}
    print(f"cap stability: {args.centres} window centres x {args.resamples} resamples "
          f"of the same window\n")
    print(f"{'statistic':10s}{'median km':>11s}{'p5 km':>9s}{'p95 km':>9s}"
          f"{'within-window p95/p5':>22s}{'within-window IQR/med':>23s}")
    for s in STATS + REF_STATS:
        lvl = np.array(per_stat_lvl[s])
        r = float(np.median(per_stat[s])); q = float(np.median(per_stat_iqr[s]))
        out["by_stat"][s] = {
            "level_median_km": float(np.median(lvl)),
            "level_p5_km": float(np.quantile(lvl, .05)),
            "level_p95_km": float(np.quantile(lvl, .95)),
            "within_window_p95_p5_ratio_median": r,
            "within_window_iqr_over_median_median": q,
            "realized_cap_median_km": {
                str(a): float(np.median(lvl) * a)
                for a in (REF_ALPHAS if s in REF_STATS else ALPHAS)},
        }
        print(f"{s:10s}{np.median(lvl):>11.0f}{np.quantile(lvl,.05):>9.0f}"
              f"{np.quantile(lvl,.95):>9.0f}{r:>22.2f}{q:>23.2f}")
    print("\n(the p95/p5 ratio is invariant to alpha -- alpha is a constant multiplier,\n"
          " so it rescales the cap without changing its relative spread)")
    return out


# ---------------------------------------------------------------- health
def health_worker(args) -> None:
    from swm.cities import CityIndex, EARTH_R_KM
    from swm.generate import GenConfig, Generator
    from swm.geo import WaterMask, WetCache
    from swm.graph import (EdgeRules, knn_union_mask, shortest_paths,
                           detour_ratios, SubsetGraph)
    from swm.geo import pairwise_haversine_km

    idx = CityIndex.load(Path(args.cities))
    water = WaterMask.load_or_build(RAW, CACHE, "50m")
    lat, lon = idx.df.lat.to_numpy(), idx.df.lon.to_numpy()
    cache = WetCache(Path(args.wet_cache), water, lat, lon)
    cfg = GenConfig(n_min=20, n_max=50, radius_km_lo=1500., radius_km_hi=6000.,
                    detour_tau=1.3, min_reach_frac=0.5)
    gen = Generator(idx, cache, EdgeRules(water_rule="max"), cfg, seed=args.seed)
    V = idx.n
    from sklearn.neighbors import BallTree
    from swm.cities import EARTH_R_KM as _ER

    ref_memo: dict[tuple[int, int], float] = {}

    def window_median_nn(centre: int, radius_km: float) -> float:
        """Median NN distance over every eligible city within `radius_km` of `centre`.

        Memoized on (centre, radius rounded to 25 km). The statistic is a smooth
        function of radius, so the rounding is far below the level at which it moves
        the cap, and it turns a per-example BallTree build into a per-window one."""
        key = (centre, int(round(radius_km / 25.0)))
        v = ref_memo.get(key)
        if v is not None:
            return v
        pool = gen.tree.query_radius(gen.latlon_rad[centre:centre + 1],
                                     r=radius_km / _ER)[0]
        if len(pool) < 2:
            v = float(radius_km)
        else:
            t = BallTree(gen.latlon_rad[pool], metric="haversine")
            dd, _ = t.query(gen.latlon_rad[pool], k=2)
            v = float(np.median(dd[:, 1]) * _ER)
        ref_memo[key] = v
        return v

    keys = [f"{s}_{a:g}" for s, a in CONFIGS]
    Z = {k: dict(att=0, acc=0, acc_band=np.zeros(3), att_band=np.zeros(3),
                 cap=[], extent=[], hop=[], det_med=[], det=[], det_hi=np.zeros(V),
                 det_n=np.zeros(V), masked=0, dest=0, quota=0,
                 lab=np.zeros(V * V, dtype=bool)) for k in keys}

    t0 = time.time(); done = 0
    while done < args.attempts:
        w = gen._sample_window()
        if w is None:
            continue
        pool, radius, centre = w
        n = min(int(gen.rng.integers(20, 51)), len(pool))
        rows = np.sort(gen.rng.choice(pool, size=n, replace=False))
        src = int(gen.rng.integers(n))
        done += 1
        b = int(np.digitize(radius, RADIUS_EDGES)) - 1
        if not (0 <= b < 3):
            continue
        gc = pairwise_haversine_km(gen.latlon[rows])
        knn = knn_union_mask(gc, K); np.fill_diagonal(knn, False); knn &= knn.T
        stats = {s: nn_stat(gc, s) for s in STATS}
        stats["winmed"] = window_median_nn(centre, radius)
        stats["fixmed"] = window_median_nn(centre, REF_RADIUS_KM)
        caps = {(s, a): (a if s == "abs" else a * stats[s]) for s, a in CONFIGS}
        # water is a function of the pair only, so fetch once for the widest cap
        widest = knn & (gc <= max(caps.values()))
        wet = np.zeros_like(gc)
        ii, jj = np.triu_indices(n, 1)
        for a_, b_ in zip(ii[widest[ii, jj]], jj[widest[ii, jj]]):
            wet[a_, b_] = wet[b_, a_] = cache.get(int(rows[a_]), int(rows[b_]))[2]
        water_ok = wet <= W_KM

        for (s, alpha), key in zip(CONFIGS, keys):
            z = Z[key]; z["att"] += 1; z["att_band"][b] += 1
            cap = caps[(s, alpha)]; z["cap"].append(cap)
            adj = knn & (gc <= cap) & water_ok
            np.fill_diagonal(adj, False)
            g = SubsetGraph(city_ids=rows, gc=gc, wet=wet, adj=adj,
                            median_nn_km=stats.get(s, cap), water_rule="max")
            d, _ = shortest_paths(g, src)
            r = np.isfinite(d); r[src] = False
            z["dest"] += n - 1; z["masked"] += int((n - 1) - r.sum())
            if r.sum() < cfg.min_reach_frac * (n - 1):
                continue
            ra = detour_ratios(g, src, d); f = ra[np.isfinite(ra)]
            if not f.size or float(f.max()) < cfg.detour_tau:
                continue
            z["acc"] += 1; z["acc_band"][b] += 1
            z["extent"].append(float(gc.max()))
            z["hop"].append(float(gc[adj].max()) if adj.any() else 0.0)
            rr = ra[r]; rr = rr[np.isfinite(rr)]
            z["det_med"].append(float(np.median(rr)) if rr.size else np.nan)
            if rr.size:
                z["det"].append(rr.astype(np.float32))
            dest_ids = rows[r]
            np.add.at(z["det_n"], dest_ids, 1.0)
            np.add.at(z["det_hi"], dest_ids, (ra[r] >= 1.5).astype(float))
            if z["quota"] < args.quota:
                z["quota"] += 1
                sid = int(rows[src]); dj = rows[r].astype(np.int64)
                lo = np.minimum(sid, dj); hi = np.maximum(sid, dj)
                z["lab"][lo * V + hi] = True
        if done % 1000 == 0:
            rate = done / (time.time() - t0)
            print(f"  [w{args.worker}] {done}/{args.attempts} {rate:.0f}/s "
                  f"eta {(args.attempts-done)/rate/60:.1f}m", flush=True)
    cache.commit()
    out = {}
    for k in keys:
        z = Z[k]
        det = np.concatenate(z["det"]) if z["det"] else np.zeros(0, np.float32)
        if det.size > 400000:
            det = np.random.default_rng(0).choice(det, 400000, replace=False)
        out[f"{k}|scalar"] = np.array([z["att"], z["acc"], z["masked"], z["dest"],
                                       z["quota"]], dtype=np.int64)
        out[f"{k}|accband"] = z["acc_band"]; out[f"{k}|attband"] = z["att_band"]
        out[f"{k}|cap"] = np.array(z["cap"], np.float32)
        out[f"{k}|extent"] = np.array(z["extent"], np.float32)
        out[f"{k}|hop"] = np.array(z["hop"], np.float32)
        out[f"{k}|det"] = det
        out[f"{k}|detn"] = z["det_n"]; out[f"{k}|dethi"] = z["det_hi"]
        out[f"{k}|lab"] = np.packbits(z["lab"])
    np.savez_compressed(args.out, **out)
    print(f"  [w{args.worker}] done in {(time.time()-t0)/60:.1f}m", flush=True)


def stage_health(args) -> dict:
    from swm.cities import CityIndex
    from swm.geo import pairwise_haversine_km, WetCache
    import shutil

    scratch = Path(args.scratch)
    per = -(-args.attempts // args.workers)
    outs = [scratch / f"swm_caps_{w}.npz" for w in range(args.workers)]
    caches = [scratch / f"swm_caps_wet_{w}.sqlite" for w in range(args.workers)]
    WetCache(Path(args.wet_cache))
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
    procs = []
    t0 = time.time()
    print(f"{args.attempts:,} paired attempts x {len(CONFIGS)} cap configs "
          f"over {args.workers} workers")
    for w in range(args.workers):
        shutil.copy(args.wet_cache, caches[w])
        cmd = [sys.executable, "-u", str(Path(__file__).resolve()), "--stage", "health",
               "--worker", str(w), "--attempts", str(per), "--quota", str(args.quota),
               "--seed", str(args.seed + 1000*(w+1)), "--cities", args.cities,
               "--wet-cache", str(caches[w]), "--out", str(outs[w])]
        log = open(ROOT/"logs"/f"capsweep_p{w}.log", "w")
        procs.append(subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env))
        time.sleep(0.15)
    bad = [w for w, p in enumerate(procs) if p.wait() != 0]
    if bad:
        raise SystemExit(f"workers {bad} failed -- see logs/capsweep_p*.log")
    print(f"attempts done in {(time.time()-t0)/60:.1f} min")

    idx = CityIndex.load(Path(args.cities))
    V = idx.n
    latlon = idx.df[["lat", "lon"]].to_numpy(dtype=np.float64)
    gc_all = pairwise_haversine_km(latlon)
    iu, ju = np.triu_indices(V, 1)
    d_all = gc_all[iu, ju]; key_all = iu.astype(np.int64) * V + ju

    keys = [f"{s}_{a:g}" for s, a in CONFIGS]
    agg = {k: dict(scalar=np.zeros(5, np.int64), accband=np.zeros(3),
                   attband=np.zeros(3), cap=[], extent=[], hop=[], det=[],
                   detn=np.zeros(V), dethi=np.zeros(V),
                   lab=np.zeros(V*V, dtype=bool)) for k in keys}
    for o in outs:
        z = np.load(o)
        for k in keys:
            a = agg[k]
            a["scalar"] += z[f"{k}|scalar"]; a["accband"] += z[f"{k}|accband"]
            a["attband"] += z[f"{k}|attband"]
            for f in ("cap", "extent", "hop", "det"):
                a[f].append(z[f"{k}|{f}"])
            a["detn"] += z[f"{k}|detn"]; a["dethi"] += z[f"{k}|dethi"]
            a["lab"] |= np.unpackbits(z[f"{k}|lab"], count=V*V).astype(bool)
        del z
        o.unlink(missing_ok=True)
    for c in caches:
        c.unlink(missing_ok=True)

    rep = {"attempts": int(args.attempts), "quota_per_worker": args.quota,
           "n_cities": int(V), "configs": {}}
    for (s, alpha), k in zip(CONFIGS, keys):
        a = agg[k]
        att, acc, masked, dest, quota = a["scalar"]
        cap = np.concatenate(a["cap"]); ext = np.concatenate(a["extent"])
        hop = np.concatenate(a["hop"]); det = np.concatenate(a["det"])
        lab = a["lab"][key_all]
        cov = {}
        for lo, hi in BANDS:
            m = (d_all >= lo) & (d_all < hi)
            cov[f"{lo}-{hi}"] = dict(n_pairs=int(m.sum()),
                                     labelled=float(lab[m].mean()) if m.any() else 0.,
                                     n_labelled=int(lab[m].sum()))
        # spatial concentration of detour: share of >=1.5 detour observations carried
        # by the top decile of destination cities
        hi_by_city = a["dethi"]; order = np.argsort(hi_by_city)[::-1]
        top = order[:max(1, V // 10)]
        conc = float(hi_by_city[top].sum() / max(1.0, hi_by_city.sum()))
        rep["configs"][k] = dict(
            stat=s, alpha=(None if s == "abs" else alpha),
            abs_cap_km=(alpha if s == "abs" else None),
            realized_cap_km_median=float(np.median(cap)),
            realized_cap_km_p5=float(np.quantile(cap, .05)),
            realized_cap_km_p95=float(np.quantile(cap, .95)),
            acceptance=float(acc/att),
            acceptance_by_radius=[float(a["accband"][i]/max(1, a["attband"][i]))
                                  for i in range(3)],
            masked_frac=float(masked/max(1, dest)),
            extent_median=float(np.median(ext)), extent_p95=float(np.quantile(ext, .95)),
            hop_median=float(np.median(hop)), hop_p95=float(np.quantile(hop, .95)),
            hop_max=float(hop.max()),
            detour_median=float(np.median(det)), detour_p95=float(np.quantile(det, .95)),
            detour_max=float(det.max()), detour_ge13=float((det >= 1.3).mean()),
            detour_top_decile_share=conc,
            n_examples_for_coverage=int(quota),
            coverage=cov)
    return rep


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", required=True,
                   choices=["stability", "health"])
    p.add_argument("--cities", default=str(CACHE/"cities_cities15000_pop250000.parquet"))
    p.add_argument("--wet-cache", default=str(CACHE/"wet_50m.sqlite"))
    p.add_argument("--attempts", type=int, default=300_000)
    p.add_argument("--quota", type=int, default=1000)
    p.add_argument("--workers", type=int, default=30)
    p.add_argument("--centres", type=int, default=300)
    p.add_argument("--resamples", type=int, default=40)
    p.add_argument("--seed", type=int, default=20260817)
    p.add_argument("--scratch", default="/tmp")
    p.add_argument("--out-name", default="cap_sweep2")
    p.add_argument("--worker", type=int, default=None, help=argparse.SUPPRESS)
    p.add_argument("--out", default=None, help=argparse.SUPPRESS)
    args = p.parse_args(argv)

    RUNS.mkdir(exist_ok=True)
    if args.stage == "health" and args.worker is not None:
        health_worker(args); return 0
    rep = stage_stability(args) if args.stage == "stability" else stage_health(args)
    path = RUNS / "aug18" / f"{args.out_name}_{args.stage}.json"
    path.write_text(json.dumps(rep, indent=2, default=float))
    print(f"\nwrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
