#!/usr/bin/env python3
"""
Task 51, Block A -- WHAT ORGANISES THE STRUCTURE.

For every city pair, regress embedding similarity on competing explanations and see
which survives. The project has ruled out a great deal (§33 coverage, §37 reachability,
§42 cost, §43/§44 capacity, §46 scale) and has never made a positive mechanism claim.
This is the measurement that would support one.

## The three explanations, and what separates them

  GEOGRAPHY   great-circle distance, entered NONPARAMETRICALLY (quantile-binned within
              each band) because the falloff is certainly not linear in km and forcing
              linearity understates geography.
  ROUTING     travel distance, detour, and on-path co-occurrence -- how often two cities
              lie on one shortest path. If this dominates, cities cluster because they
              share routes and position is incidental (prediction A2).
  SAMPLING    window co-occurrence and label count. If this dominates, the structure is
              an artifact of the 3,000 km window radius (prediction A3). The radius is a
              HARD CLIFF for co-occurrence and SMOOTH for geography, so the discontinuity
              at 3,000 km is a natural experiment and is tested explicitly.

DEGREE controls (per-city window and on-path appearance totals) are in every model: a hub
city is similar to everything, and that is not a pair effect.

## Statistics

~45M pairs and they are NOT independent -- every city appears in 9,520 of them. Ordinary
standard errors would make everything significant. Every interval here is a CITY-LEVEL
bootstrap: cities are resampled with replacement and a pair is kept only when BOTH its
endpoints survive, which is the vertex bootstrap for dyadic data. Resampling unit and
replicate count are stamped on every table. Effect sizes, not p-values.

Pairs are subsampled by distance band (equal n per band, since every headline is
stratified by band anyway); exact band populations are recorded so any pooled statement
can be reweighted. Two independent replicate samples are drawn and the headline is
reported for both.

  python3 scripts/t51_blockA.py design
  python3 scripts/t51_blockA.py fit --table ck_t39_d64_transformer_seed0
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

from swm import frames as F                                            # noqa: E402
from swm.cities import CityIndex, EARTH_R_KM                           # noqa: E402
from swm.locks import single_writer, write_json_guarded                # noqa: E402
from task45_stage0 import CACHE, FRAME, REGION_FILE, RUNS, R_SEED      # noqa: E402

OUT = ROOT / "runs" / "sep04"
DESIGN = OUT / "t51_blockA_design.npz"
TALLY = OUT / "t51_replay_merged"
LOCAL = Path("/tmp/rnx2bc_swm")
V = 9521
BANDS = [(0, 100), (100, 300), (300, 600), (600, 1200), (1200, 3000), (3000, 1e9)]
BAND_NAMES = ["0-100", "100-300", "300-600", "600-1200", "1200-3000", "3000+"]
PER_BAND = 200_000
N_BOOT = 200
# the 3,000 km cliff: co-occurrence is impossible beyond twice the window radius and
# geography is smooth through it, so a discontinuity here is diagnostic (A3)
CLIFF_BANDS = [(5400, 5700), (5700, 6000), (6000, 6300), (6300, 6600)]


# --------------------------------------------------------------------- design
def _gc_block(xyz, s, e):
    return np.arccos(np.clip(xyz[s:e] @ xyz.T, -1.0, 1.0)) * EARTH_R_KM


def cmd_design(a):
    idx = CityIndex.load(CACHE / FRAME)
    xyz = idx.xyz
    rng = np.random.default_rng(a.seed)
    B = 512

    # pass 1 -- exact band populations over the 45,319,960 upper-triangle pairs
    edges = np.array([b[0] for b in BANDS] + [BANDS[-1][1]])
    cliff_edges = np.array([c[0] for c in CLIFF_BANDS] + [CLIFF_BANDS[-1][1]])
    pop = np.zeros(len(BANDS), dtype=np.int64)
    cliff_pop = np.zeros(len(CLIFF_BANDS), dtype=np.int64)
    for s in range(0, V, B):
        e = min(V, s + B)
        g = _gc_block(xyz, s, e)
        keep = np.arange(s, e)[:, None] < np.arange(V)[None, :]
        gv = g[keep]
        pop += np.histogram(gv, bins=edges)[0].astype(np.int64)
        cliff_pop += np.histogram(gv, bins=cliff_edges)[0].astype(np.int64)
    total = int(pop.sum())
    print(f"band populations {dict(zip(BAND_NAMES, pop.tolist()))}  total {total:,}",
          flush=True)

    # pass 2 -- Bernoulli sample at p = n_target / population, per band, twice
    want = {}
    for rep in (0, 1):
        I, J, BND = [], [], []
        p = np.minimum(1.0, PER_BAND / np.maximum(pop, 1))
        pc = np.minimum(1.0, 60_000 / np.maximum(cliff_pop, 1))
        r2 = np.random.default_rng(a.seed + 1000 + rep)
        cI, cJ, cB = [], [], []
        for s in range(0, V, B):
            e = min(V, s + B)
            g = _gc_block(xyz, s, e)
            ii, jj = np.nonzero(np.arange(s, e)[:, None] < np.arange(V)[None, :])
            gv = g[ii, jj]
            bi = np.searchsorted(edges, gv, side="right") - 1
            bi = np.clip(bi, 0, len(BANDS) - 1)
            u = r2.random(len(gv))
            m = u < p[bi]
            I.append((ii + s)[m]); J.append(jj[m]); BND.append(bi[m])
            ci = np.searchsorted(cliff_edges, gv, side="right") - 1
            ok = (ci >= 0) & (ci < len(CLIFF_BANDS))
            u2 = r2.random(len(gv))
            m2 = ok & (u2 < np.where(ok, pc[np.clip(ci, 0, len(CLIFF_BANDS) - 1)], 0))
            cI.append((ii + s)[m2]); cJ.append(jj[m2]); cB.append(ci[m2])
        want[rep] = (np.concatenate(I), np.concatenate(J), np.concatenate(BND),
                     np.concatenate(cI), np.concatenate(cJ), np.concatenate(cB))
        print(f"  replicate {rep}: {len(want[rep][0]):,} banded pairs, "
              f"{len(want[rep][3]):,} cliff pairs", flush=True)

    # ---- predictors that do not need the replay -----------------------------------
    gid = idx.df["global_id"].to_numpy(np.int64)
    land = np.load(CACHE / "city_landmass_full_wd.npz")["landmass"][gid]
    coast = np.load(CACHE / "city_coast_dist_wd.npz")["d_coast_km"][gid]
    region = np.load(REGION_FILE)["region"].astype(int)
    strat = idx.df["density_stratum"].to_numpy(int)
    Dp = LOCAL / "t43_globalD.npy"
    D = np.load(Dp if Dp.exists() else CACHE / "t43_globalD.npy", mmap_mode="r")

    store = {"band_population": pop, "band_edges": edges,
             "cliff_population": cliff_pop, "cliff_edges": cliff_edges,
             "total_pairs": total}
    for rep in (0, 1):
        I, J, BND, cI, cJ, cB = want[rep]
        for tag, (ii, jj, bb) in (("", (I, J, BND)), ("cliff_", (cI, cJ, cB))):
            gc = np.arccos(np.clip((xyz[ii] * xyz[jj]).sum(1), -1, 1)) * EARTH_R_KM
            o = np.argsort(ii, kind="stable")           # row locality on the mmap
            trav = np.empty(len(ii), dtype=np.float64)
            trav[o] = np.asarray(D[ii[o], jj[o]], dtype=np.float64)
            store[f"{tag}i_{rep}"] = ii.astype(np.int32)
            store[f"{tag}j_{rep}"] = jj.astype(np.int32)
            store[f"{tag}band_{rep}"] = bb.astype(np.int8)
            store[f"{tag}gc_{rep}"] = gc
            store[f"{tag}travel_{rep}"] = trav
            store[f"{tag}same_landmass_{rep}"] = (land[ii] == land[jj])
            store[f"{tag}same_region_{rep}"] = (region[ii] == region[jj])
            store[f"{tag}min_stratum_{rep}"] = np.minimum(strat[ii], strat[jj]).astype(np.int8)
            store[f"{tag}same_stratum_{rep}"] = (strat[ii] == strat[jj])
            store[f"{tag}coast_min_{rep}"] = np.minimum(coast[ii], coast[jj])
    np.savez_compressed(DESIGN, **store)
    man = {"task": 51, "block": "A", "unit": "design", "schema": "t51.a.design.v1",
           "seed": a.seed, "per_band_target": PER_BAND,
           "bands": BAND_NAMES, "band_population": pop.tolist(),
           "total_upper_triangle_pairs": total,
           "cliff_bands": [list(c) for c in CLIFF_BANDS],
           "cliff_population": cliff_pop.tolist(),
           "n_sampled": {str(r): int(len(want[r][0])) for r in (0, 1)},
           "n_cliff": {str(r): int(len(want[r][3])) for r in (0, 1)},
           "travel_source": str(Dp if Dp.exists() else CACHE / "t43_globalD.npy"),
           "note": "equal-n-per-band Bernoulli sampling; band_population lets any "
                   "pooled statement be reweighted to the true marginal",
           "complete": True, "host": os.uname().nodename,
           "written": time.strftime("%F %T")}
    with single_writer(OUT / "t51_blockA_design.json"):
        write_json_guarded(OUT / "t51_blockA_design.json", man)
    print(f"wrote {DESIGN}")
    return 0


# --------------------------------------------------------------------- helpers
def rankit(x):
    """Rank transform to [0,1). Spearman throughout, as specified."""
    o = np.argsort(x, kind="stable")
    r = np.empty(len(x))
    r[o] = np.arange(len(x))
    return r / max(1, len(x))


class Gram:
    """A design whose R^2 for ANY subset of its columns costs one 60x60 solve.

    The battery asks for the same regression with one family of predictors removed, five
    families x six bands x two replicates x five similarity measures, and then 200 city
    bootstrap replicates of all of that. Refitting by `lstsq` on the full 200,000 x 61
    design each time is ~1.5 s a fit and puts one table at roughly six hours, which is
    not a budget this can be run at.

    Every one of those fits is a subset of the SAME normal equations, so the cross-product
    matrix is formed once per (stratum, bootstrap replicate) and each drop is then a
    solve on a submatrix. Columns are centred and scaled to unit sd first: forming X'X
    squares the condition number, and the 39-column step basis is collinear enough that
    it matters. `lstsq` on the small system rather than `solve` keeps a rank-deficient
    submatrix from raising instead of returning the minimum-norm answer.
    """

    def __init__(self, cols, y, names=None):
        self.names = list(cols) if names is None else list(names)
        X = np.column_stack([cols[k] for k in self.names]).astype(np.float64)
        X -= X.mean(0)
        sd = X.std(0)
        self.dead = sd < 1e-12          # constant inside this stratum; carries no R^2
        X[:, self.dead] = 0.0
        X /= np.where(self.dead, 1.0, sd)
        yc = np.asarray(y, dtype=np.float64) - float(np.mean(y))
        self.G = X.T @ X
        self.b = X.T @ yc
        self.yy = float(yc @ yc)
        self.n = len(yc)
        self._ix = {k: i for i, k in enumerate(self.names)}

    def r2(self, keys) -> float:
        idx = [self._ix[k] for k in keys if not self.dead[self._ix[k]]]
        if not idx:
            return 0.0
        G = self.G[np.ix_(idx, idx)]
        b = self.b[idx]
        beta, *_ = np.linalg.lstsq(G, b, rcond=None)
        rss = self.yy - 2.0 * float(b @ beta) + float(beta @ G @ beta)
        return float(1.0 - rss / max(1e-30, self.yy))


def r2_ols(X, y):
    """In-sample R^2 of an OLS fit. Kept for the VIF pass, which fits one column at a
    time and does not benefit from a shared Gram."""
    X = np.c_[X, np.ones(len(X))]
    c, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ c
    return float(1.0 - (res @ res) / max(1e-30, ((y - y.mean()) ** 2).sum()))


def similarity(E, i, j, kind):
    a, b = E[i], E[j]
    if kind == "dot":
        return (a * b).sum(1)
    if kind == "cosine":
        return ((a * b).sum(1) /
                np.maximum(1e-12, np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)))
    if kind == "neg_euclidean":
        return -np.linalg.norm(a - b, axis=1)
    if kind == "neg_euclidean_centred":
        c = E - E.mean(0, keepdims=True)
        return -np.linalg.norm(c[i] - c[j], axis=1)
    if kind == "rank_cosine":
        return rankit(similarity(E, i, j, "cosine"))
    raise ValueError(kind)


SIMS = ("cosine", "neg_euclidean", "neg_euclidean_centred", "dot", "rank_cosine")


def families(cols):
    return {"GEO": [k for k in cols if k.startswith("geo_")],
            "ROUTING": [k for k in cols if k.startswith("route_")],
            "SAMPLING": [k for k in cols if k.startswith("samp_")],
            "DEGREE": [k for k in cols if k.startswith("deg_")],
            "BARRIER": [k for k in cols if k.startswith("barr_")]}


def build_features(d, sel, rep, tally, tag="", travel_source="proxy"):
    """The predictor block for one stratum. Every column is rank-transformed, so every
    coefficient and every R^2 below is a Spearman-scale quantity."""
    i = d[f"{tag}i_{rep}"][sel].astype(np.int64)
    j = d[f"{tag}j_{rep}"][sel].astype(np.int64)
    gc = d[f"{tag}gc_{rep}"][sel]
    trav = d[f"{tag}travel_{rep}"][sel]
    fin = np.isfinite(trav) & (trav > 0)
    # unreachable pairs: keep them, flagged. Dropping them would silently restrict every
    # routing statement to the connected part of the graph, which is the population the
    # routing hypothesis is most favoured on.
    tr = np.where(fin, trav, np.nan)
    det = np.where(fin, tr / np.maximum(gc, 1.0), np.nan)
    win = tally["win"][i, j].astype(np.float64)
    lab = tally["lab"][i, j].astype(np.float64)
    pth = tally["path"][i, j].astype(np.float64)
    # The mean log travel label the model was ACTUALLY trained on for this pair, where
    # the pair was ever labelled. `travel_source` swaps which of the two fills the
    # routing family's travel column; nothing else about the design changes, so the two
    # runs differ in the CONTENT of one variable and not in its composition.
    lmean = None
    if tally.get("labsum") is not None:
        ls = tally["labsum"][i, j].astype(np.float64)
        with np.errstate(invalid="ignore", divide="ignore"):
            lmean = np.where(lab > 0, ls / np.maximum(lab, 1.0), np.nan)
    wd, ld, pd_ = tally["win_deg"], tally["lab_deg"], tally["path_deg"]

    def z(v):
        v = np.asarray(v, dtype=np.float64)
        bad = ~np.isfinite(v)
        if bad.any():
            v = v.copy(); v[bad] = np.nanmedian(v[~bad]) if (~bad).any() else 0.0
        return rankit(v)

    cols = {}
    # Geography, entered as nonparametrically as the design allows: rank of gc, log gc,
    # and a 40-knot within-stratum step basis.
    #
    # THE KNOT COUNT IS NOT A DETAIL. A first pass used 10 knots and the T1 control --
    # a table that IS pure geography by construction -- attributed more partial R^2 to
    # SAMPLING (+0.0665) than to GEOGRAPHY (+0.0293). Window co-occurrence is a smooth
    # monotone function of separation, so against a coarse step basis it acts as a
    # FINER distance variable and absorbs geography's own partial. With geography given
    # 40 knots the families compete on equal footing, and T1's decomposition is the
    # calibration that says whether they do: a SAMPLING partial at or below T1's is not
    # evidence of sampling, because T1 contains none.
    cols["geo_gc_rank"] = z(gc)
    cols["geo_log_gc"] = z(np.log(np.maximum(gc, 1.0)))
    q = np.unique(np.quantile(gc, np.linspace(0, 1, 41)[1:-1]))
    for b in range(len(q)):
        cols[f"geo_bin{b}"] = (gc >= q[b]).astype(np.float64)
    proxy_log = np.log(np.where(fin, tr, np.nan))
    if travel_source == "label":
        if lmean is None:
            raise SystemExit("--travel-source label needs a tally carrying `labsum`; "
                             "re-run t51_replay.py (schema v2) and t51_merge_replay.py")
        # unlabelled pairs fall back to the proxy. `samp_ever_labelled` already carries
        # the missingness, so no separate indicator is added -- one would be perfectly
        # collinear with it and would move variance between the two families for a
        # reason that has nothing to do with either explanation.
        cols["route_log_travel"] = z(np.where(np.isfinite(lmean), lmean, proxy_log))
    else:
        cols["route_log_travel"] = z(proxy_log)
    cols["route_detour_ratio"] = z(det)
    cols["route_unreachable"] = (~fin).astype(np.float64)
    cols["route_onpath_count"] = z(np.log1p(pth))
    cols["samp_window_count"] = z(np.log1p(win))
    cols["samp_label_count"] = z(np.log1p(lab))
    cols["samp_ever_labelled"] = (lab > 0).astype(np.float64)
    cols["deg_win_sum"] = z(np.log1p(wd[i]) + np.log1p(wd[j]))
    cols["deg_win_diff"] = z(np.abs(np.log1p(wd[i]) - np.log1p(wd[j])))
    cols["deg_path_sum"] = z(np.log1p(pd_[i]) + np.log1p(pd_[j]))
    cols["deg_path_diff"] = z(np.abs(np.log1p(pd_[i]) - np.log1p(pd_[j])))
    cols["deg_lab_sum"] = z(np.log1p(ld[i]) + np.log1p(ld[j]))
    cols["barr_same_landmass"] = d[f"{tag}same_landmass_{rep}"][sel].astype(np.float64)
    cols["barr_coast_min"] = z(d[f"{tag}coast_min_{rep}"][sel])
    return cols, i, j, gc, fin, win, lab, pth


def partials(cols, y, gram=None):
    names = list(cols)
    G = gram if gram is not None else Gram(cols, y)
    full = G.r2(names)
    fam = families(names)
    out = {"R2_full": full, "partial_R2": {}, "univariate_spearman": {}}
    for fname, keys in fam.items():
        if not keys:
            continue
        keep = [k for k in names if k not in keys]
        red = G.r2(keep) if keep else 0.0
        out["partial_R2"][fname] = full - red
        out["R2_without_" + fname] = red
    for k in names:
        out["univariate_spearman"][k] = _cc(cols[k], y)
    # nested ladder: geography alone | geography+routing | routing alone, DEGREE always in
    deg = fam["DEGREE"]
    g, r_, s_ = fam["GEO"], fam["ROUTING"], fam["SAMPLING"]
    def fit(keys):
        return G.r2(keys + deg)
    out["nested"] = {
        "degree_only": fit([]), "geography": fit(g), "routing": fit(r_),
        "sampling": fit(s_), "geography_plus_routing": fit(g + r_),
        "geography_plus_sampling": fit(g + s_), "all": full}
    out["nested"]["incremental_routing_over_geography"] = (
        out["nested"]["geography_plus_routing"] - out["nested"]["geography"])
    out["nested"]["incremental_geography_over_routing"] = (
        out["nested"]["geography_plus_routing"] - out["nested"]["routing"])
    return out


def city_bootstrap(cols, y, i, j, n_boot, seed):
    """Vertex bootstrap: resample CITIES with replacement, keep a pair only when both
    endpoints survive. The resampling unit is the city, never the pair."""
    rng = np.random.default_rng(seed)
    names = list(cols)
    fam = families(names)
    keys = [k for k in ("GEO", "ROUTING", "SAMPLING", "DEGREE", "BARRIER") if fam[k]]
    acc = {k: [] for k in keys}
    kept = []
    for _ in range(n_boot):
        alive = np.zeros(V, dtype=bool)
        alive[rng.integers(0, V, V)] = True
        m = alive[i] & alive[j]
        if m.sum() < 500:
            continue
        kept.append(int(m.sum()))
        G = Gram({k: cols[k][m] for k in names}, y[m], names)
        full = G.r2(names)
        for fk in keys:
            drop = set(fam[fk])
            kp = [k for k in names if k not in drop]
            acc[fk].append(full - (G.r2(kp) if kp else 0.0))
    return {"_pairs_retained_mean": float(np.mean(kept)) if kept else None,
            **{k: {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)),
                "p2.5": float(np.percentile(v, 2.5)),
                   "p97.5": float(np.percentile(v, 97.5)), "n_replicates": len(v)}
               for k, v in acc.items() if v}}


def _cc(u, v):
    """Correlation, or None for a column that is constant inside this stratum -- which
    happens (every 0-100 km pair is on one landmass) and would otherwise emit a nan
    through a divide-by-zero warning and land in the artifact as a number."""
    if np.std(u) < 1e-12 or np.std(v) < 1e-12:
        return None
    return float(np.corrcoef(u, v)[0, 1])


def vif(cols):
    names = [k for k in cols if not k.startswith("geo_bin")]
    out = {}
    for k in names:
        others = [c for c in names if c != k]
        r2 = r2_ols(np.column_stack([cols[c] for c in others]), cols[k])
        out[k] = float(1.0 / max(1e-9, 1.0 - r2))
    return out


# --------------------------------------------------------------------- fit
def cmd_fit(a):
    from t51_blockC import get_table
    d = dict(np.load(DESIGN))
    tz = np.load(TALLY / f"tally_{a.group}.npz")
    tally = {k: tz[k] for k in ("win", "lab", "path", "win_deg", "lab_deg", "path_deg")}
    tally["labsum"] = tz["labsum"] if "labsum" in tz.files else None
    man = json.loads((TALLY / "manifest.json").read_text())
    E, label, sha = get_table(a.table)
    E = np.asarray(E, dtype=float)

    rec = {"task": 51, "block": "A", "unit": "fit", "schema": "t51.a.fit.v1",
           "table": a.table, "checkpoint": label, "sha256": sha,
           "tally_group": a.group,
           "travel_source": a.travel_source,
           "travel_source_note": (
               "proxy = log t43_globalD, the global k-NN shortest path; label = the mean "
               "log travel label the model was trained on for that pair, falling back to "
               "the proxy where the pair was never labelled. The two rank pairs at "
               "Spearman 0.77-0.90 WITHIN a distance band (t51_travelcheck.json), so "
               "which one fills the routing family's travel column is not cosmetic."),
           "tally_accepted_examples": man["accepted_total"][a.group],
           "tally_shards": man["n_shards"],
           "tally_verify_failures": man["verify_failures_total"],
           "resampling_unit": "city (vertex bootstrap; a pair is kept only when both "
                              "endpoints are resampled)",
           "n_bootstrap": N_BOOT, "replicates": [0, 1],
           "band_population": d["band_population"].tolist(),
           "total_upper_triangle_pairs": int(d["total_pairs"]),
           "bands": {}, "cliff": {}, "complete": False,
           "host": os.uname().nodename, "written": time.strftime("%F %T")}
    suffix = "" if a.travel_source == "proxy" else f"__{a.travel_source}"
    dest = OUT / "t51_a_fit" / f"{a.table}__{a.group}{suffix}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)

    def save():
        rec["written"] = time.strftime("%F %T")
        with single_writer(dest):
            write_json_guarded(dest, rec)

    for bi, bname in enumerate(BAND_NAMES):
        rec["bands"][bname] = {}
        # The three closest bands hold fewer pairs than the per-band target, so the
        # Bernoulli sampler takes ALL of them and the two "independent replicates" are
        # the same complete enumeration. Saying so is more useful than reporting an
        # identical row twice as if it were a stability check -- the stability check is
        # real only for 600-1200, 1200-3000 and 3000+, where the sample is a genuine
        # subsample of 1.3M / 5.1M / 38.2M pairs.
        saturated = int(d["band_population"][bi]) <= PER_BAND
        reps = (0,) if saturated else (0, 1)
        rec["bands"][bname]["_sampling"] = {
            "band_population": int(d["band_population"][bi]),
            "per_band_target": PER_BAND, "fully_enumerated": bool(saturated),
            "replicates_run": list(reps),
            "note": ("all pairs in this band are used; rep1 would be identical, so it "
                     "is not run and no stability claim is made from it")
            if saturated else "two independent Bernoulli subsamples"}
        for rep in reps:
            sel = np.nonzero(d[f"band_{rep}"] == bi)[0]
            if len(sel) < 2000:
                rec["bands"][bname][f"rep{rep}"] = {"n": int(len(sel)),
                                                    "skipped": "too few pairs"}
                continue
            cols, i, j, gc, fin, win, lab, pth = build_features(
                d, sel, rep, tally, travel_source=a.travel_source)
            blk = {"n_pairs": int(len(sel)),
                   "band_population": int(d["band_population"][bi]),
                   "frac_zero_window_cooccurrence": float((win == 0).mean()),
                   "frac_zero_onpath": float((pth == 0).mean()),
                   "frac_ever_labelled": float((lab > 0).mean()),
                   "frac_travel_finite": float(fin.mean()),
                   "frac_same_landmass": float(cols["barr_same_landmass"].mean()),
                   "predictor_variance": {k: float(np.var(v)) for k, v in cols.items()}}
            if rep == 0:
                blk["vif"] = vif(cols)
                keep_c = [k for k in cols if not k.startswith("geo_bin")]
                blk["predictor_correlation"] = {
                    k: {k2: _cc(cols[k], cols[k2]) for k2 in keep_c if k2 >= k}
                    for k in keep_c}
                blk["predictor_correlation_note"] = (
                    "the geo_bin step-basis columns are omitted here: they are a basis "
                    "for one variable, not 39 separate explanations")
            for sim in SIMS:
                y = rankit(similarity(E, i, j, sim))
                blk[sim] = partials(cols, y)
                blk[sim]["n"] = int(len(y))
            # bootstrap and GBM on the headline outcome only
            y = rankit(similarity(E, i, j, "cosine"))
            blk["cosine"]["city_bootstrap"] = city_bootstrap(cols, y, i, j, N_BOOT,
                                                             seed=1234 + bi * 10 + rep)
            if a.gbm:
                blk["cosine"]["gbm"] = gbm_importance(cols, y, seed=7 + rep)
            # barrier stratum: same landmass vs not, inside the band
            for tagname, m in (("same_landmass", cols["barr_same_landmass"] > 0.5),
                               ("cross_landmass", cols["barr_same_landmass"] <= 0.5),
                               ("same_region", d[f"same_region_{rep}"][sel]),
                               ("cross_region", ~d[f"same_region_{rep}"][sel])):
                if m.sum() < 2000:
                    continue
                sub = {k: v[m] for k, v in cols.items() if not k.startswith("barr_")}
                blk[f"stratum_{tagname}"] = {
                    "n": int(m.sum()), **partials(sub, y[m])}
            # density stratum (RQ4)
            ms = d[f"min_stratum_{rep}"][sel]
            for s in np.unique(ms):
                m = ms == s
                if m.sum() < 2000:
                    continue
                sub = {k: v[m] for k, v in cols.items()}
                blk[f"stratum_density_min{int(s)}"] = {"n": int(m.sum()),
                                                       **partials(sub, y[m])}
            rec["bands"][bname][f"rep{rep}"] = blk
            print(f"  {a.table:34s} band {bname:9s} rep{rep}  "
                  f"R2 {blk['cosine']['R2_full']:.4f}  GEO "
                  f"{blk['cosine']['partial_R2']['GEO']:+.4f}  ROUTE "
                  f"{blk['cosine']['partial_R2']['ROUTING']:+.4f}  SAMP "
                  f"{blk['cosine']['partial_R2']['SAMPLING']:+.4f}", flush=True)
            save()

    # the 3,000 km cliff (pair separations 5,400-6,600 km, i.e. either side of twice the
    # window radius): co-occurrence has a hard edge there, geography does not
    for ci, (lo, hi) in enumerate(CLIFF_BANDS):
        rec["cliff"][f"{lo}-{hi}"] = {}
        for rep in (0,) if int(d["cliff_population"][ci]) <= 60_000 else (0, 1):
            sel = np.nonzero(d[f"cliff_band_{rep}"] == ci)[0]
            if len(sel) < 1000:
                continue
            cols, i, j, gc, fin, win, lab, pth = build_features(
                d, sel, rep, tally, tag="cliff_", travel_source=a.travel_source)
            y = rankit(similarity(E, i, j, "cosine"))
            rec["cliff"][f"{lo}-{hi}"][f"rep{rep}"] = {
                "n": int(len(sel)),
                "mean_cosine": float(similarity(E, i, j, "cosine").mean()),
                "median_cosine": float(np.median(similarity(E, i, j, "cosine"))),
                "frac_zero_window_cooccurrence": float((win == 0).mean()),
                "mean_window_count": float(win.mean()),
                "frac_ever_labelled": float((lab > 0).mean()),
                **partials(cols, y)}
        save()
    rec["complete"] = True
    save()
    print(f"wrote {dest}")
    return 0


def gbm_importance(cols, y, seed=0, n=40_000, n_repeats=5):
    """Gradient-boosted fit on the same predictors, with PERMUTATION IMPORTANCE BY
    FAMILY rather than by column.

    Two reasons, and the second is the one that matters. Speed: permuting 60 columns
    five times each is 300 evaluations of the fitted model per stratum, which put one
    table at roughly two and a half hours. Correctness: geography is entered as a
    40-knot step basis, so permuting one knot column while its 39 neighbours stay intact
    measures almost nothing -- under collinearity a per-column permutation understates
    exactly the families represented by many columns, which here is geography and only
    geography. Permuting a whole family at once asks the question the block is actually
    about: how much worse does the model get when this explanation is destroyed?

    Per-column importances are still reported for the non-geographic predictors, where
    each column is one variable and the per-column reading means something.
    """
    from sklearn.ensemble import HistGradientBoostingRegressor
    names = list(cols)
    X = np.column_stack([cols[k] for k in names])
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    half = len(y) // 2
    tr = idx[:min(n, half)]
    te = idx[half:half + min(n, half)]
    m = HistGradientBoostingRegressor(max_iter=250, random_state=seed).fit(X[tr], y[tr])
    base = float(m.score(X[te], y[te]))
    fam = families(names)
    ix = {k: i for i, k in enumerate(names)}
    Xte = X[te]
    yte = y[te]

    def drop(colset, reps):
        vals = []
        for r in range(reps):
            Xp = Xte.copy()
            pm = np.random.default_rng(seed * 1000 + r).permutation(len(te))
            for k in colset:
                Xp[:, ix[k]] = Xp[pm, ix[k]]
            vals.append(base - float(m.score(Xp, yte)))
        return {"mean": float(np.mean(vals)),
                "sd": float(np.std(vals, ddof=1)) if reps > 1 else None}

    by_family = {f: drop(ks, n_repeats) for f, ks in fam.items() if ks}
    per_col = {k: drop([k], 3)["mean"] for k in names if not k.startswith("geo_bin")}
    return {"test_r2": base,
            "by_family": {f: v["mean"] for f, v in by_family.items()},
            "by_family_sd": {f: v["sd"] for f, v in by_family.items()},
            "permutation_importance_non_geo_columns": per_col,
            "importance_unit": "drop in held-out R^2 when the family is permuted jointly",
            "n_train": int(len(tr)), "n_test": int(len(te)),
            "n_repeats_family": n_repeats, "n_repeats_column": 3}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("design"); p.add_argument("--seed", type=int, default=51)
    p.set_defaults(fn=cmd_design)
    p = sub.add_parser("fit")
    p.add_argument("--table", required=True)
    p.add_argument("--group", default="ALL", choices=["ALL", "A", "B"])
    p.add_argument("--travel-source", default="proxy", choices=["proxy", "label"],
                   help="what fills the routing family's travel column")
    p.add_argument("--gbm", action="store_true", default=True)
    p.add_argument("--no-gbm", dest="gbm", action="store_false")
    p.set_defaults(fn=cmd_fit)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
