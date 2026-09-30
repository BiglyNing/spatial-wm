#!/usr/bin/env python3
"""
Task 52 -- UMAP THE EMBEDDINGS.

**EVERY FIGURE HERE IS AN ILLUSTRATION, NOT A GLOBAL-STRUCTURE TEST.** UMAP optimises
local neighbourhood preservation and explicitly discards global structure, so it cannot
distinguish T1 from T3 from the model, and no claim about global structure may be
supported by anything in this file. Block B's PCA / classical MDS / Isomap remain the
instruments for that. This is here to SEE the local structure Block A says is organised
by exposure and routing.

Two controls make the pictures readable rather than decorative:

  T6 (random rows, norms matched)  -- UMAP's repulsion term manufactures convincing
      clusters out of pure noise. Without T6 beside every panel there is no way to tell
      a blob from an artifact of the algorithm. It is not optional.

  THE PAIR-MLP NULL (ck_t39_d64_pairmlp_seed0) -- Task 51 c3 put it INSIDE the model's
      own three-seed spread (+0.2147 vs +0.2251 linear, +0.9643 vs +0.9714 MLP, 462 vs
      728 km). If its UMAP looks like the model's, the local structure is a byproduct of
      regressing distance, not of the transformer's task competence.

Units:
  vars    freeze the colouring variables to one npz, so every later stage colours by
          identical bytes
  pc1     the five-minute question Task 51 left open: is PC1 (25.7% of variance,
          correlated with nothing geographic) exposure frequency? Run BEFORE the UMAP.
  embed   one UMAP fit -> 2-D coords + trustworthiness + neighbour km + correlations
  figs    the figure grids
  manifest  assemble, with declared keys for stage_check.py

  python3 scripts/task52_umap.py vars
  python3 scripts/task52_umap.py pc1
  python3 scripts/task52_umap.py embed --table ck_t39_d64_transformer_seed0 \
      --metric cosine --nn 15 --min-dist 0.1 --seed 0
  python3 scripts/task52_umap.py sweep --workers 12
  python3 scripts/task52_umap.py figs
  python3 scripts/task52_umap.py manifest
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

OUT = ROOT / "runs" / "sep04"
UMAP_DIR = OUT / "t52_umap"
FIG = OUT / "t52_figs"
VARS = OUT / "t52_vars.npz"

# ---------------------------------------------------------------- the ladder
MODEL = "ck_t39_d64_transformer_seed0"
NULL = "ck_t39_d64_pairmlp_seed0"
TABLES = [MODEL,
          "ck_t39_d64_transformer_seed1",
          "ck_t39_d64_transformer_seed2",
          NULL,
          "T1_global", "T3_charts", "T7_redundant", "T8_nonlinear",
          "T6_random", "ck_untrained"]
# A SECOND NULL, because the first has one seed. §48d's grid comparison found the
# pair-MLP null cleaner than the model at 22 of 24 cells, which is only a reading if the
# null has a spread to compare against. `t39b_d64_pairmlp_seed0` is a second training run
# at the identical config (1,808,417 params, hidden 742) and a DISTINCT table
# (max|diff| 0.345), and t46nw128 is §46's width-matched null at three seeds -- a
# different matching rule, so it is labelled as such and never pooled with the other two.
NULL2 = "ck_t39b_d64_pairmlp_seed0"
NULL_W = ["ck_t46nw128_pairmlp_seed0", "ck_t46nw128_pairmlp_seed1",
          "ck_t46nw128_pairmlp_seed2"]
NICE = {MODEL: "model seed0", "ck_t39_d64_transformer_seed1": "model seed1",
        "ck_t39_d64_transformer_seed2": "model seed2",
        NULL: "PAIR-MLP NULL", "T1_global": "T1 global frame",
        "T3_charts": "T3 per-region rot.", "T7_redundant": "T7 redundant 7-dim",
        "T8_nonlinear": "T8 nonlinear", "T6_random": "T6 random (ARTIFACT CTRL)",
        "ck_untrained": "untrained",
        NULL2: "pair-MLP null run 2",
        "ck_t46nw128_pairmlp_seed0": "width-matched null s0",
        "ck_t46nw128_pairmlp_seed1": "width-matched null s1",
        "ck_t46nw128_pairmlp_seed2": "width-matched null s2"}

# The sweep the brief names. n_components is 2 throughout.
NN_GRID = (5, 15, 50, 200)
MD_GRID = (0.0, 0.1, 0.5)
METRICS = ("cosine", "euclidean")
REP = {"metric": "cosine", "nn": 15, "min_dist": 0.1, "seed": 0}   # representative cell
UMAP_SEEDS = (0, 1, 2)
TRUST_K = 15
COASTAL_KM = 25.0                 # `coastal_augment.py --coast-km` default


def tag(table, metric, nn, md, seed):
    return f"{table}__{metric}__nn{nn:03d}__md{md:g}__s{seed}"


# ---------------------------------------------------------------- variables
def build_vars():
    """Every colouring variable, frozen to one npz. `kind` is 'cont' or 'cat'; the
    statistics reported per panel differ between the two and guessing from dtype is how
    a categorical silently acquires a Pearson r."""
    from swm.cities import CityIndex
    from task45_stage0 import CACHE, FRAME, REGION_FILE
    from t51_blockB import mean_log_label

    idx = CityIndex.load(CACHE / FRAME)
    n = idx.n
    gid = idx.df["global_id"].to_numpy(int)
    region = np.load(REGION_FILE)["region"].astype(int)
    lat = idx.df["lat"].to_numpy(float)
    lon = idx.df["lon"].to_numpy(float)
    pop = idx.df["population"].to_numpy(float)
    comp = np.load(CACHE / "t45_component.npz")["component"].astype(int)
    land = np.load(CACHE / "city_landmass_full_wd.npz")["landmass"][gid].astype(int)
    dcoast = np.load(CACHE / "city_coast_dist_wd.npz")["d_coast_km"][gid].astype(float)
    mll = mean_log_label(n)

    # exposure: per-city appearance totals from the SAME 2.4M-example replay tally that
    # Block A's DEGREE family was built from, so "appearance count" means one thing
    # across Tasks 51 and 52.
    t = np.load(OUT / "t51_replay_merged" / "tally_ALL.npz")
    win_deg, path_deg, lab_deg = t["win_deg"], t["path_deg"], t["lab_deg"]

    v = {
        "region": (region, "cat"),
        "latitude": (lat, "cont"),
        "longitude": (lon, "circ"),
        "log_population": (np.log10(np.maximum(pop, 1.0)), "cont"),
        "log_win_deg": (np.log1p(win_deg.astype(float)), "cont"),
        "log_path_deg": (np.log1p(path_deg.astype(float)), "cont"),
        "mean_log_label": (mll, "cont"),
        "component": (comp, "cat"),
        "landmass": (land, "cat"),
        "coastal": ((dcoast <= COASTAL_KM).astype(int), "cat"),
    }
    payload = {k: a for k, (a, _) in v.items()}
    payload["_kinds"] = np.array([f"{k}:{kd}" for k, (_, kd) in v.items()])
    payload["d_coast_km"] = dcoast
    payload["win_deg"] = win_deg
    payload["path_deg"] = path_deg
    payload["lab_deg"] = lab_deg
    payload["xyz"] = idx.xyz
    payload["gid"] = gid
    return payload, idx


def load_vars():
    z = np.load(VARS, allow_pickle=False)
    kinds = {s.split(":")[0]: s.split(":")[1] for s in z["_kinds"]}
    cols = {k: z[k] for k in kinds}
    return cols, kinds, z


def cmd_vars(a):
    from swm.locks import single_writer
    payload, idx = build_vars()
    UMAP_DIR.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with single_writer(VARS):
        np.savez_compressed(VARS, **payload)
    print(f"wrote {VARS}  ({len(payload['_kinds'])} colourings, V={idx.n})")
    for s in payload["_kinds"]:
        k = s.split(":")[0]
        arr = payload[k]
        print(f"   {s:26s} finite={int(np.isfinite(arr.astype(float)).sum()):5d} "
              f"distinct={len(np.unique(arr)):5d}")
    return 0



def knn_idx(E, k, metric="euclidean", block=512):
    """Index of each row's k nearest neighbours, self excluded. `emb_nn` in
    `t51_blockB` with a metric switch; kept here so this unit does not depend on that
    module's matplotlib import path."""
    E = np.asarray(E, float)
    n = len(E)
    if metric == "cosine":
        E = E / np.maximum(1e-12, np.linalg.norm(E, axis=1, keepdims=True))
    out = np.zeros((n, k), dtype=np.int64)
    sq = (E ** 2).sum(1)
    for s in range(0, n, block):
        e = min(n, s + block)
        d = sq[s:e, None] - 2.0 * (E[s:e] @ E.T) + sq[None, :]
        d[np.arange(e - s), np.arange(s, e)] = np.inf
        idx = np.argpartition(d, k, axis=1)[:, :k]
        rows = np.arange(e - s)[:, None]
        out[s:e] = np.take_along_axis(idx, np.argsort(d[rows, idx], axis=1), axis=1)
    return out


def knn_loo_r2(nn, y):
    """Leave-one-out R^2 of predicting `y` by the mean of its k neighbours in whatever
    space `nn` was built in. This is the nonparametric local-predictability number, and
    it is the only form in which the model table and a geographic baseline can be
    compared on equal footing -- a 64-dim LINEAR R^2 against a 3-dim linear R^2 is a
    comparison of function classes, not of representations."""
    y = np.asarray(y, float)
    m = np.isfinite(y)
    pred = np.nanmean(np.where(np.isfinite(y[nn]), y[nn], np.nan), axis=1)
    ok = m & np.isfinite(pred)
    yy = y[ok]
    return float(1.0 - ((pred[ok] - yy) ** 2).sum() / ((yy - yy.mean()) ** 2).sum())


# ---------------------------------------------------------------- pc1
def pcs(E, k=3):
    """b3's convention exactly: mean-centre, SVD, project. Signs of PCs are arbitrary,
    so every correlation below is reportable only up to sign."""
    z = np.asarray(E, float) - np.asarray(E, float).mean(0)
    u, s, vt = np.linalg.svd(z, full_matrices=False)
    return z @ vt[:k].T, (s ** 2 / (s ** 2).sum())


def cmd_pc1(a):
    """THE FIVE-MINUTE QUESTION, run before any UMAP.

    §47's sharpest open item: PC1 carries 25.7% of the trained table's variance and
    correlates with nothing tested (+0.038 latitude, -0.028 longitude, -0.033 mean log
    label, 0.107 with the best true coordinate axis). The obvious untested candidate is
    EXPOSURE -- Block A found DEGREE (per-city window and on-path appearance totals) the
    largest predictor family at every distance band. If PC1 is exposure frequency, that
    closes it.

    Reported both ways: Pearson on log1p(count), which is the form Block A entered these
    in, and Spearman on the raw count, which is invariant to that choice.
    """
    from scipy.stats import pearsonr, spearmanr
    from swm.locks import single_writer, write_json_guarded
    from t51_blockC import get_table
    from swm import frames as F
    from task45_stage0 import CACHE, FRAME, REGION_FILE

    cols, kinds, z = load_vars()
    xyz = z["xyz"]
    lat, lon, mll = cols["latitude"], cols["longitude"], cols["mean_log_label"]
    exposure = {"win_deg": z["win_deg"].astype(float),
                "path_deg": z["path_deg"].astype(float),
                "lab_deg": z["lab_deg"].astype(float)}
    ok_mll = np.isfinite(mll)

    which = [MODEL, "ck_t39_d64_transformer_seed1", "ck_t39_d64_transformer_seed2",
             NULL, "T1_global", "T3_charts", "T7_redundant", "T8_nonlinear",
             "T6_random", "ck_untrained"]
    res = {}
    for name in which:
        E, label, sha = get_table(name)
        E = np.asarray(E, float)
        pc, vf = pcs(E, 3)
        rn = np.linalg.norm(E, axis=1)
        entry = {"checkpoint": label, "sha256": sha, "var_frac": [float(x) for x in vf[:3]],
                 "pc": {}, "row_norm": {}}
        for pi in range(3):
            p = pc[:, pi]
            e = {"latitude": float(pearsonr(p, lat).statistic),
                 "longitude": float(pearsonr(p, lon).statistic),
                 "mean_log_label": float(pearsonr(p[ok_mll], mll[ok_mll]).statistic),
                 "best_true_axis": float(max(abs(pearsonr(p, xyz[:, d]).statistic)
                                             for d in range(3))),
                 "row_norm": float(pearsonr(p, rn).statistic),
                 "var_frac": float(vf[pi])}
            for en, ev in exposure.items():
                e[f"pearson_log1p_{en}"] = float(pearsonr(p, np.log1p(ev)).statistic)
                e[f"spearman_{en}"] = float(spearmanr(p, ev).statistic)
            entry["pc"][f"PC{pi+1}"] = e
        # how much of exposure the WHOLE table carries, as the ceiling the single-PC
        # correlations are read against
        for en, ev in exposure.items():
            y = np.log1p(ev)
            y = y - y.mean()
            for nm, B in (("pc123", pc), ("full64", np.asarray(E, float) - E.mean(0))):
                A = np.c_[B, np.ones(len(B))]
                c, *_ = np.linalg.lstsq(A, y, rcond=None)
                r2 = 1.0 - ((A @ c - y) ** 2).sum() / (y ** 2).sum()
                entry.setdefault("R2_log1p", {}).setdefault(en, {})[nm] = float(r2)
            entry["row_norm"][f"spearman_{en}"] = float(spearmanr(rn, ev).statistic)
        # LOCAL predictability of exposure from this table, k=15, both metrics. The
        # linear R^2 above asks whether exposure is a linear coordinate of the table;
        # this asks whether cities with similar exposure are NEIGHBOURS in it, which is
        # the property a UMAP colouring would show.
        for met in ("euclidean", "cosine"):
            nn = knn_idx(E, TRUST_K, met)
            for en, ev in exposure.items():
                entry.setdefault("knn15_R2", {}).setdefault(en, {})[met] = \
                    knn_loo_r2(nn, np.log1p(ev))
            for cn in ("latitude", "log_population", "mean_log_label"):
                entry.setdefault("knn15_R2", {}).setdefault(cn, {})[met] = \
                    knn_loo_r2(nn, cols[cn])
        res[name] = entry

    # ---- THE CONTROL THAT MAKES THE ABOVE READABLE -------------------------------
    # Exposure is itself geographically structured: a city in a dense region falls in
    # more windows and on more paths. So any correlation between a table and exposure is
    # confounded by position, and a table that encoded position PERFECTLY and exposure
    # not at all would still score above zero. `geography` is that floor, measured in
    # exactly the same form as the tables: k=15 neighbours in TRUE 3-D position.
    geo_nn = knn_idx(xyz, TRUST_K, "euclidean")
    geo = {en: knn_loo_r2(geo_nn, np.log1p(ev)) for en, ev in exposure.items()}
    Ax = np.c_[xyz, np.ones(len(xyz))]
    for en, ev in exposure.items():
        y = np.log1p(ev); y = y - y.mean()
        c, *_ = np.linalg.lstsq(Ax, y, rcond=None)
        geo[f"{en}__linear_xyz_R2"] = float(1.0 - ((Ax @ c - y) ** 2).sum() / (y ** 2).sum())

    man = {"task": 52, "unit": "pc1", "schema": "t52.pc1.v1",
           "geography_floor": geo,
           "geography_floor_note": ("k=15 leave-one-out neighbourhood R^2 in TRUE 3-D "
                                    "position, and linear-in-xyz R^2. Exposure is "
                                    "geographically structured, so this is the score a "
                                    "table gets for encoding position alone."),
           "question": ("is PC1 exposure frequency? (§47 open item: 25.7% of variance, "
                        "correlated with nothing geographic)"),
           "exposure_source": str((OUT / "t51_replay_merged" / "tally_ALL.npz")),
           "exposure_note": ("per-city totals over the 2,400,000-example Task 51 replay "
                             "tally, the same counts Block A's DEGREE family used"),
           "sign_note": "PC signs are arbitrary; only |r| is reportable",
           "frame": FRAME, "V": int(len(lat)), "vars_sha256": F.sha256_file(VARS),
           "tables": res, "complete": True,
           "host": os.uname().nodename, "written": time.strftime("%F %T")}
    dest = OUT / "t52_pc1.json"
    with single_writer(dest):
        write_json_guarded(dest, man)

    # ---- the six numbers, first, plainly
    print("\nTHE SIX NUMBERS -- model seed0, PC1/PC2/PC3 x {window, on-path} appearances")
    m = res[MODEL]["pc"]
    print(f"{'':6s}{'r(log1p win)':>14s}{'rho(win)':>11s}"
          f"{'r(log1p path)':>15s}{'rho(path)':>11s}{'var frac':>10s}")
    for pi in (1, 2, 3):
        e = m[f"PC{pi}"]
        print(f"PC{pi}   {e['pearson_log1p_win_deg']:+14.4f}{e['spearman_win_deg']:+11.4f}"
              f"{e['pearson_log1p_path_deg']:+15.4f}{e['spearman_path_deg']:+11.4f}"
              f"{e['var_frac']:10.4f}")
    print(f"\nceiling: log1p(win_deg) ~ all 64 dims  R2 = "
          f"{res[MODEL]['R2_log1p']['win_deg']['full64']:.4f}   "
          f"~ PC1-3 only R2 = {res[MODEL]['R2_log1p']['win_deg']['pc123']:.4f}")
    print(f"         log1p(path_deg) ~ all 64 dims R2 = "
          f"{res[MODEL]['R2_log1p']['path_deg']['full64']:.4f}   "
          f"~ PC1-3 only R2 = {res[MODEL]['R2_log1p']['path_deg']['pc123']:.4f}")
    print(f"\nrow norm vs win_deg  rho = {res[MODEL]['row_norm']['spearman_win_deg']:+.4f};"
          f"  r(PC1, row norm) = {m['PC1']['row_norm']:+.4f}")
    print("\nsame six, every other table (Pearson on log1p):")
    print(f"{'table':34s}{'PC1 win':>9s}{'PC2 win':>9s}{'PC3 win':>9s}"
          f"{'PC1 path':>10s}{'PC2 path':>10s}{'PC3 path':>10s}")
    for nm in which:
        e = res[nm]["pc"]
        print(f"{NICE.get(nm, nm):34s}"
              + "".join(f"{e[f'PC{i}']['pearson_log1p_win_deg']:+9.3f}" for i in (1, 2, 3))
              + "".join(f"{e[f'PC{i}']['pearson_log1p_path_deg']:+10.3f}" for i in (1, 2, 3)))
    print("\nEXPOSURE, LOCALLY (k=15 leave-one-out R2 of log1p(count) from the table's "
          "own neighbours)")
    print(f"{'table':34s}{'win eucl':>10s}{'win cos':>9s}{'path eucl':>11s}"
          f"{'path cos':>10s}{'lab eucl':>10s}")
    print(f"{'TRUE POSITION (the floor)':34s}{geo['win_deg']:10.4f}{'-':>9s}"
          f"{geo['path_deg']:11.4f}{'-':>10s}{geo['lab_deg']:10.4f}")
    for nm in which:
        k = res[nm]["knn15_R2"]
        print(f"{NICE.get(nm, nm):34s}{k['win_deg']['euclidean']:10.4f}"
              f"{k['win_deg']['cosine']:9.4f}{k['path_deg']['euclidean']:11.4f}"
              f"{k['path_deg']['cosine']:10.4f}{k['lab_deg']['euclidean']:10.4f}")
    print("\nEXPOSURE, LINEARLY (R2 of log1p(count) on all 64 dims)")
    print(f"{'table':34s}{'win':>9s}{'path':>9s}{'lab':>9s}")
    print(f"{'TRUE POSITION, linear in xyz':34s}{geo['win_deg__linear_xyz_R2']:9.4f}"
          f"{geo['path_deg__linear_xyz_R2']:9.4f}{geo['lab_deg__linear_xyz_R2']:9.4f}")
    for nm in which:
        R = res[nm]["R2_log1p"]
        print(f"{NICE.get(nm, nm):34s}{R['win_deg']['full64']:9.4f}"
              f"{R['path_deg']['full64']:9.4f}{R['lab_deg']['full64']:9.4f}")
    print(f"\nwrote {dest}")
    return 0


# ---------------------------------------------------------------- panel metrics
EARTH_R_KM_ = 6371.0088


def gc_km(a, b):
    return np.arccos(np.clip((a * b).sum(-1), -1, 1)) * EARTH_R_KM_


def multiple_R(Y, y):
    """Correlation between a variable and its best linear predictor from the 2-D
    layout. Rotation-invariant, which r(u1, y) is not -- UMAP's axes have no meaning and
    a per-axis Pearson r would change with the seed."""
    m = np.isfinite(y)
    A = np.c_[Y[m], np.ones(int(m.sum()))]
    yy = np.asarray(y, float)[m]
    c, *_ = np.linalg.lstsq(A, yy - yy.mean(), rcond=None)
    pred = A @ c
    ss = ((yy - yy.mean()) ** 2).sum()
    return float(np.sqrt(max(0.0, 1.0 - ((pred - (yy - yy.mean())) ** 2).sum() / ss)))


def cat_purity(nn, lab):
    """Mean fraction of a city's 2-D neighbours carrying its own label, against the
    chance rate sum(p_c^2). A categorical has no Pearson r and reporting one is how a
    5-level k-means index acquires a spurious correlation."""
    lab = np.asarray(lab)
    same = (lab[nn] == lab[:, None]).mean()
    _, cnt = np.unique(lab, return_counts=True)
    p = cnt / cnt.sum()
    return float(same), float((p ** 2).sum())


def circ_knn_r2(nn, lon_deg):
    """Local predictability of longitude, done on the circle. Longitude is cyclic, so a
    plain squared error charges a 359-degrees-vs-1-degree neighbour pair an enormous
    residual for being 2 degrees apart."""
    th = np.deg2rad(np.asarray(lon_deg, float))
    c, s_ = np.cos(th), np.sin(th)
    pc, ps = c[nn].mean(1), s_[nn].mean(1)
    pred = np.arctan2(ps, pc)
    err = np.abs(np.angle(np.exp(1j * (th - pred))))
    mu = np.arctan2(s_.mean(), c.mean())
    tot = np.abs(np.angle(np.exp(1j * (th - mu))))
    return float(1.0 - (err ** 2).sum() / (tot ** 2).sum())


def panel_metrics(E, Y, xyz, cols, kinds, metric):
    """Everything reported alongside a picture. Pictures alone are not a result."""
    from sklearn.manifold import trustworthiness
    out = {}
    out["trustworthiness_k15"] = float(
        trustworthiness(np.asarray(E, float), Y, n_neighbors=TRUST_K, metric=metric))

    nn_hi = knn_idx(E, TRUST_K, metric)
    nn_2d = knn_idx(Y, TRUST_K, "euclidean")
    out["knn15_overlap"] = float(np.mean([len(set(a) & set(b)) for a, b in
                                          zip(nn_hi, nn_2d)]) / TRUST_K)

    # THE NUMBER COMPARABLE TO b2 (model 43.6 km, T1 26.5, T6 9,449, untrained 7,738):
    # great-circle km between a city and its NEAREST neighbour in the layout.
    d1 = gc_km(xyz, xyz[nn_2d[:, 0]])
    d15 = gc_km(xyz[:, None, :], xyz[nn_2d])
    out["nn_km_2d"] = {"median": float(np.median(d1)), "mean": float(d1.mean()),
                       "p90": float(np.percentile(d1, 90)),
                       "median_over_k15": float(np.median(d15))}
    dh = gc_km(xyz, xyz[nn_hi[:, 0]])
    out["nn_km_64d"] = {"median": float(np.median(dh)), "mean": float(dh.mean()),
                        "metric": metric}

    corr = {}
    for k, kd in kinds.items():
        v = cols[k]
        if kd == "cat":
            pur, base = cat_purity(nn_2d, v)
            corr[k] = {"kind": "cat", "knn15_purity": pur, "chance_purity": base,
                       "purity_lift": pur - base}
        elif kd == "circ":
            corr[k] = {"kind": "circ",
                       "multiple_R_sin": multiple_R(Y, np.sin(np.deg2rad(v))),
                       "multiple_R_cos": multiple_R(Y, np.cos(np.deg2rad(v))),
                       "knn15_circular_R2": circ_knn_r2(nn_2d, v)}
        else:
            corr[k] = {"kind": "cont", "multiple_R": multiple_R(Y, v),
                       "knn15_R2": knn_loo_r2(nn_2d, v)}
    out["colourings"] = corr
    return out


# ---------------------------------------------------------------- embed
def umap_fit(E, metric, nn, md, seed):
    import umap
    t0 = time.time()
    red = umap.UMAP(n_neighbors=int(nn), min_dist=float(md), n_components=2,
                    metric=metric, random_state=int(seed), init="spectral",
                    verbose=False)
    Y = np.asarray(red.fit_transform(np.asarray(E, float)), dtype=float)
    return Y, time.time() - t0


def one_cell(table, metric, nn, md, seed, force=False):
    from t51_blockC import get_table
    from swm import frames as F
    dest = UMAP_DIR / f"{tag(table, metric, nn, md, seed)}.json"
    npz = UMAP_DIR / f"{tag(table, metric, nn, md, seed)}.npz"
    if dest.exists() and npz.exists() and not force:
        return json.loads(dest.read_text())
    cols, kinds, z = load_vars()
    xyz = z["xyz"]
    E, label, sha = get_table(table)
    E = np.asarray(E, float)
    Y, secs = umap_fit(E, metric, nn, md, seed)
    import umap as _u
    rec = {"task": 52, "unit": "embed", "schema": "t52.umap.v1",
           "table": table, "checkpoint": label, "sha256": sha,
           "params": {"metric": metric, "n_neighbors": int(nn), "min_dist": float(md),
                      "n_components": 2, "random_state": int(seed), "init": "spectral",
                      "umap_version": _u.__version__},
           "V": int(len(E)), "d_embed": int(E.shape[1]),
           "vars_sha256": F.sha256_file(VARS), "seconds": round(secs, 1),
           "ILLUSTRATION": "NOT A GLOBAL-STRUCTURE TEST",
           "metrics": panel_metrics(E, Y, xyz, cols, kinds, metric),
           "complete": True, "host": os.uname().nodename,
           "written": time.strftime("%F %T")}
    UMAP_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(npz, Y=Y)
    dest.write_text(json.dumps(rec, indent=1))
    return rec


def cmd_embed(a):
    r = one_cell(a.table, a.metric, a.nn, a.min_dist, a.seed, a.force)
    m = r["metrics"]
    print(f"{r['table']:34s} {a.metric:9s} nn={a.nn:3d} md={a.min_dist:g} seed={a.seed}  "
          f"trust={m['trustworthiness_k15']:.4f}  overlap={m['knn15_overlap']:.4f}  "
          f"nn-km(2D)={m['nn_km_2d']['median']:9.1f}  "
          f"nn-km(64D)={m['nn_km_64d']['median']:9.1f}  {r['seconds']}s")
    return 0


# ---------------------------------------------------------------- sweep
def cells(full_grid_tables=None, extra_seed_tables=None):
    """The full sweep, as one explicit list, so what was and was not run is readable
    from the code rather than inferred from which files happen to exist."""
    full = list(TABLES) if full_grid_tables is None else list(full_grid_tables)
    extra = [MODEL, NULL, "T6_random"] if extra_seed_tables is None else extra_seed_tables
    out = []
    for t in TABLES + [NULL2]:
        for met in METRICS:
            for nn in NN_GRID:
                for md in MD_GRID:
                    if t in full or t == NULL2 or (met == REP["metric"]
                                                    and nn == REP["nn"]
                                                    and md == REP["min_dist"]):
                        out.append((t, met, nn, md, 0))
    for t in NULL_W:
        for met in METRICS:
            out.append((t, met, REP["nn"], REP["min_dist"], 0))
    # UMAP is stochastic. At least two more seeds on the panels anybody will read, so
    # nobody takes meaning from a layout that changes between runs.
    for t in extra:
        for met in METRICS:
            for nn in NN_GRID:
                for md in MD_GRID:
                    for sd in UMAP_SEEDS[1:]:
                        out.append((t, met, nn, md, sd))
    return out


def _work(args):
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    t, met, nn, md, sd = args
    try:
        r = one_cell(t, met, nn, md, sd)
        m = r["metrics"]
        return (args, True, f"trust={m['trustworthiness_k15']:.4f} "
                            f"nn-km={m['nn_km_2d']['median']:8.1f}")
    except Exception as exc:                                            # noqa: BLE001
        return (args, False, repr(exc)[:200])


def cmd_sweep(a):
    import multiprocessing as mp
    todo = cells()
    todo = [c for c in todo
            if a.force or not (UMAP_DIR / f"{tag(*c)}.json").exists()
            or not (UMAP_DIR / f"{tag(*c)}.npz").exists()]
    print(f"{len(todo)} cells to run on {a.workers} workers", flush=True)
    UMAP_DIR.mkdir(parents=True, exist_ok=True)
    ok = bad = 0
    t0 = time.time()
    with mp.get_context("spawn").Pool(a.workers) as pool:
        for i, (args, good, msg) in enumerate(pool.imap_unordered(_work, todo), 1):
            ok, bad = ok + good, bad + (not good)
            t, met, nn, md, sd = args
            print(f"[{i:4d}/{len(todo)}] {'ok ' if good else 'FAIL'} "
                  f"{t:34s} {met:9s} nn={nn:3d} md={md:g} s{sd}  {msg}", flush=True)
    print(f"\n{ok} ok, {bad} failed, {time.time() - t0:.0f}s")
    return 1 if bad else 0


# ---------------------------------------------------------------- figures
BANNER = "ILLUSTRATION, NOT A GLOBAL-STRUCTURE TEST"


def prov_line(extra=""):
    """The stamped tuple, adapted. `swm.frames.provenance` describes a PROBE (fold
    design, reader, alignment); a UMAP layout has none of those, and filling those
    fields with placeholder values would make this figure look like a probe result. The
    fields that do apply are named explicitly instead."""
    from swm import frames as F
    from task45_stage0 import FRAME, REGION_FILE
    rsha = F.sha256_file(REGION_FILE)[:16]
    import umap as _u
    return (f"(site=embed_table; V=9521; d_embed=64; frame={FRAME}; "
            f"region_file={REGION_FILE.name}@{rsha}; vars@{F.sha256_file(VARS)[:16]}; "
            f"umap={_u.__version__}; n_components=2; init=spectral{extra})")


def prov_wrapped(extra="", per_line=2):
    """The provenance tuple, broken across lines. A stamp that runs off the canvas is not
    a stamp -- f5 and f0 both shipped once with it clipped at both edges."""
    body = prov_line(extra).strip("()")
    parts = [x.strip() for x in body.split(";")]
    n = max(1, (len(parts) + per_line - 1) // per_line)
    return "\n".join("; ".join(parts[i:i + n]) for i in range(0, len(parts), n))


def load_cell(table, metric, nn, md, seed):
    t = tag(table, metric, nn, md, seed)
    j = UMAP_DIR / f"{t}.json"
    n = UMAP_DIR / f"{t}.npz"
    if not (j.exists() and n.exists()):
        return None, None
    return np.load(n)["Y"], json.loads(j.read_text())


def paint(ax, Y, v, kind, s=1.1):
    import matplotlib.pyplot as plt
    if Y is None:
        ax.text(0.5, 0.5, "not run", ha="center", va="center", fontsize=7,
                transform=ax.transAxes)
        ax.set_xticks([]); ax.set_yticks([])
        return None
    if kind == "cat":
        u = np.unique(v)
        if len(u) > 20:
            # components and landmasses: rank by size so the big ones get stable colours
            _, cnt = np.unique(v, return_counts=True)
            order = u[np.argsort(-cnt)]
            rank = {x: i for i, x in enumerate(order)}
            c = np.array([min(rank[x], 19) for x in v])
            cm, hi = "tab20", 19
        else:
            c = np.searchsorted(u, v)
            cm, hi = ("tab10", 9) if len(u) <= 10 else ("tab20", 19)
        sc = ax.scatter(Y[:, 0], Y[:, 1], c=c, s=s, cmap=cm, vmin=0, vmax=hi,
                        linewidths=0)
    elif kind == "circ":
        sc = ax.scatter(Y[:, 0], Y[:, 1], c=v, s=s, cmap="twilight", vmin=-180,
                        vmax=180, linewidths=0)
    else:
        m = np.isfinite(v)
        lo, hi = np.percentile(v[m], [2, 98])
        sc = ax.scatter(Y[m, 0], Y[m, 1], c=v[m], s=s, cmap="viridis", vmin=lo, vmax=hi,
                        linewidths=0)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_linewidth(0.4)
    return sc


def stamp(ax, rec, fs=5.2):
    if rec is None:
        return
    m = rec["metrics"]
    ax.text(0.02, 0.02,
            f"T={m['trustworthiness_k15']:.3f}  {m['nn_km_2d']['median']:,.0f} km",
            transform=ax.transAxes, fontsize=fs, family="monospace",
            bbox=dict(fc="white", ec="none", alpha=0.65, pad=0.8))


def cmd_figs(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols, kinds, z = load_vars()
    FIG.mkdir(parents=True, exist_ok=True)
    reg, rk = cols["region"], "cat"
    made = []



    # ---- f0: THE PICTURE. One table, one setting, full size -------------------------
    # Every other figure here is a small-multiple grid, in which the model's layout is
    # 180 px wide. That is a comparison instrument, not a picture, and somebody who asks
    # to see the UMAP is not asking for a contact sheet.
    for src, tagname in ((MODEL, "f0_model_umap.png"), (NULL, "f0_null_umap.png")):
        Y, rec = load_cell(src, REP["metric"], REP["nn"], REP["min_dist"], 0)
        if Y is None:
            continue
        fig, ax = plt.subplots(figsize=(11, 10.4))
        u = np.unique(reg)
        cm = plt.get_cmap("tab10")
        for k, rv in enumerate(u):
            m_ = reg == rv
            ax.scatter(Y[m_, 0], Y[m_, 1], s=5.5, color=cm(k), linewidths=0,
                       label=f"region {rv}  (n={int(m_.sum()):,})", alpha=0.9)
        ax.set_xticks([]); ax.set_yticks([])
        ax.legend(fontsize=9, markerscale=3, loc="upper right", framealpha=0.9)
        m = rec["metrics"]
        c = m["colourings"]
        ax.text(0.012, 0.012,
                f"trustworthiness (k=15) = {m['trustworthiness_k15']:.4f}\n"
                f"median km to 2-D nearest neighbour = {m['nn_km_2d']['median']:,.1f}\n"
                f"  (same table in 64-d: {m['nn_km_64d']['median']:,.1f} km)\n"
                f"15-NN region purity = {c['region']['knn15_purity']:.3f}   "
                f"(chance {c['region']['chance_purity']:.3f})",
                transform=ax.transAxes, fontsize=8.5, family="monospace", va="bottom",
                bbox=dict(fc="white", ec="0.8", alpha=0.92, pad=4))
        ax.set_title(
            f"{BANNER}\n"
            f"UMAP of the {NICE[src]} d=64 embedding table, coloured by region "
            f"(5 k-means clusters)\n"
            f"metric={REP['metric']}, n_neighbors={REP['nn']}, "
            f"min_dist={REP['min_dist']:g}, n_components=2, random_state=0\n"
            f"Axes are meaningless and rearrange with the seed (f4). Distance between "
            f"far-apart filaments carries NO information —\nUMAP discards global "
            f"structure by construction. Only who-is-next-to-whom is a reading.",
            fontsize=10.5, linespacing=1.35)
        fig.text(0.5, 0.006, prov_wrapped(f"; metric={REP['metric']}; umap_seed=0", 3),
                 ha="center", va="bottom", fontsize=6.5, family="monospace",
                 linespacing=1.4)
        fig.tight_layout(rect=[0, 0.042, 1, 1])
        f = FIG / tagname
        fig.savefig(f, dpi=150); plt.close(fig); made.append(f.name)
        print("wrote", f)

    # ---- f1: THE FULL GRID, model over its two indispensable controls ---------------
    # The number of visible clusters is substantially a function of (n_neighbors,
    # min_dist), so no single setting is reportable; and T6 is on the same page because
    # UMAP's repulsion manufactures clusters out of noise, so a blob is uninterpretable
    # without the noise panel beside it at the SAME setting.
    grid_rows = [MODEL, NULL, "T6_random"]
    ladder = TABLES[:4] + [NULL2] + TABLES[4:]
    for met in METRICS:
        fig, axes = plt.subplots(len(grid_rows), len(NN_GRID) * len(MD_GRID),
                                 figsize=(1.55 * len(NN_GRID) * len(MD_GRID),
                                          1.75 * len(grid_rows) + 1.1))
        for r, t in enumerate(grid_rows):
            for c, (nn, md) in enumerate([(n, m) for n in NN_GRID for m in MD_GRID]):
                Y, rec = load_cell(t, met, nn, md, 0)
                ax = axes[r, c]
                paint(ax, Y, reg, rk, s=0.8)
                stamp(ax, rec)
                if r == 0:
                    ax.set_title(f"nn={nn}\nmin_dist={md:g}", fontsize=6.5)
                if c == 0:
                    ax.set_ylabel(NICE[t], fontsize=7)
        fig.suptitle(f"f1 · {BANNER}\nUMAP({met}) of the d=64 embedding table over the "
                     f"full (n_neighbors x min_dist) grid, coloured by region (5 k-means "
                     f"clusters).\nRow 2 is the PAIR-MLP NULL; row 3 is T6, random rows "
                     f"with norms matched to the model's. T6 renders as a FEATURELESS "
                     f"DISC at all 12 settings -- at this V and these parameters UMAP "
                     f"does not invent visible cluster structure,\nwhich is what "
                     f"licenses reading rows 1-2 as real. (HDBSCAN still partitions that "
                     f"disc into up to 6 pieces; those are sub-visual and sit at the "
                     f"one-blob purity floor.)\n"
                     f"Panel stamp: T = trustworthiness at k=15; km = median great-circle "
                     f"distance to the layout's nearest neighbour.", fontsize=8)
        fig.text(0.5, 0.005, prov_line(f"; metric={met}; umap_seed=0"), ha="center",
                 fontsize=5.5, family="monospace")
        fig.tight_layout(rect=[0, 0.015, 1, 0.955])
        f = FIG / f"f1_grid_{met}.png"
        fig.savefig(f, dpi=170); plt.close(fig); made.append(f.name)
        print("wrote", f)

    # ---- f2: the whole ladder at one representative setting --------------------------
    fig, axes = plt.subplots(len(METRICS), len(ladder),
                             figsize=(1.7 * len(ladder), 1.9 * len(METRICS) + 1.2))
    for r, met in enumerate(METRICS):
        for c, t in enumerate(ladder):
            Y, rec = load_cell(t, met, REP["nn"], REP["min_dist"], 0)
            ax = axes[r, c]
            paint(ax, Y, reg, rk, s=0.8)
            stamp(ax, rec)
            if r == 0:
                ax.set_title(NICE[t], fontsize=6.5)
            if c == 0:
                ax.set_ylabel(met, fontsize=8)
    fig.suptitle(f"f2 · {BANNER}\nThe ladder at one representative setting, "
                 f"n_neighbors={REP['nn']}, min_dist={REP['min_dist']:g}, umap_seed=0, "
                 f"coloured by region.\nThe synthetic frames (T1/T3/T7/T8) render as "
                 f"FEWER, CHUNKIER masses; the model and the nulls render as many thin "
                 f"filaments. That difference is real and is NOT a global-structure "
                 f"reading:\ntrustworthiness separates none of them (0.993-1.000), and "
                 f"UMAP discards global structure by construction. T6 and untrained are "
                 f"featureless discs.", fontsize=8.5)
    fig.text(0.5, 0.005, prov_line("; umap_seed=0"), ha="center", fontsize=5.5,
             family="monospace")
    fig.tight_layout(rect=[0, 0.015, 1, 0.93])
    f = FIG / "f2_ladder_representative.png"
    fig.savefig(f, dpi=170); plt.close(fig); made.append(f.name)
    print("wrote", f)

    # ---- f3: SAME LAYOUT, RECOLOURED -------------------------------------------------
    order = ["region", "latitude", "longitude", "log_population", "log_win_deg",
             "log_path_deg", "mean_log_label", "component", "landmass", "coastal"]
    fig, axes = plt.subplots(len(order), len(ladder),
                             figsize=(1.7 * len(ladder), 1.7 * len(order) + 1.4))
    for r, cn in enumerate(order):
        for c, t in enumerate(ladder):
            Y, rec = load_cell(t, REP["metric"], REP["nn"], REP["min_dist"], 0)
            ax = axes[r, c]
            paint(ax, Y, cols[cn], kinds[cn], s=0.7)
            if r == 0:
                ax.set_title(NICE[t], fontsize=6.5)
            if c == 0:
                ax.set_ylabel(cn, fontsize=7)
            if rec is not None:
                cc = rec["metrics"]["colourings"][cn]
                lab = (f"R={cc['multiple_R']:.2f} kR2={cc['knn15_R2']:.2f}"
                       if cc["kind"] == "cont" else
                       f"pur={cc['knn15_purity']:.2f}/{cc['chance_purity']:.2f}"
                       if cc["kind"] == "cat" else
                       f"cR2={cc['knn15_circular_R2']:.2f}")
                ax.text(0.02, 0.02, lab, transform=ax.transAxes, fontsize=4.6,
                        family="monospace",
                        bbox=dict(fc="white", ec="none", alpha=0.65, pad=0.6))
    fig.suptitle(f"f3 · {BANNER}\nOne layout per column ({REP['metric']}, "
                 f"n_neighbors={REP['nn']}, min_dist={REP['min_dist']:g}, umap_seed=0), "
                 f"recoloured ten ways.\nlog_win_deg is TOTAL WINDOW APPEARANCE COUNT, "
                 f"Block A's largest predictor family. Stamp: R = multiple correlation "
                 f"of the variable with the 2-D position; kR2 = k=15 leave-one-out "
                 f"neighbourhood R^2; pur = 15-NN label purity against its chance rate.",
                 fontsize=8.5)
    fig.text(0.5, 0.004, prov_line(f"; metric={REP['metric']}; umap_seed=0"),
             ha="center", fontsize=5.5, family="monospace")
    fig.tight_layout(rect=[0, 0.008, 1, 0.962])
    f = FIG / "f3_colourings.png"
    fig.savefig(f, dpi=155); plt.close(fig); made.append(f.name)
    print("wrote", f)

    # ---- f4: UMAP is stochastic ------------------------------------------------------
    fig, axes = plt.subplots(len(grid_rows), len(METRICS) * len(UMAP_SEEDS),
                             figsize=(1.75 * len(METRICS) * len(UMAP_SEEDS),
                                      1.9 * len(grid_rows) + 1.1))
    for r, t in enumerate(grid_rows):
        for c, (met, sd) in enumerate([(m, s_) for m in METRICS for s_ in UMAP_SEEDS]):
            Y, rec = load_cell(t, met, REP["nn"], REP["min_dist"], sd)
            ax = axes[r, c]
            paint(ax, Y, reg, rk, s=0.8)
            stamp(ax, rec)
            if r == 0:
                ax.set_title(f"{met}\nrandom_state={sd}", fontsize=6.5)
            if c == 0:
                ax.set_ylabel(NICE[t], fontsize=7)
    fig.suptitle(f"f4 · {BANNER}\nThe same table and settings under three UMAP random "
                 f"seeds. Layout is not stable across seeds; the reported statistics "
                 f"are.\nn_neighbors={REP['nn']}, min_dist={REP['min_dist']:g}, "
                 f"coloured by region.", fontsize=8.5)
    fig.text(0.5, 0.005, prov_line(), ha="center", fontsize=5.5, family="monospace")
    fig.tight_layout(rect=[0, 0.015, 1, 0.93])
    f = FIG / "f4_seed_stability.png"
    fig.savefig(f, dpi=170); plt.close(fig); made.append(f.name)
    print("wrote", f)

    # ---- f5: THE DEGREE PICTURE, across n_neighbors -----------------------------------
    fig, axes = plt.subplots(4, len(NN_GRID),
                             figsize=(2.6 * len(NN_GRID), 1.9 * 4 + 2.0))
    rows = [(MODEL, "log_win_deg"), (MODEL, "log_path_deg"),
            (NULL, "log_win_deg"), ("T6_random", "log_win_deg")]
    for r, (t, cn) in enumerate(rows):
        for c, nn in enumerate(NN_GRID):
            Y, rec = load_cell(t, REP["metric"], nn, REP["min_dist"], 0)
            ax = axes[r, c]
            paint(ax, Y, cols[cn], kinds[cn], s=0.8)
            if r == 0:
                ax.set_title(f"n_neighbors={nn}", fontsize=7)
            if c == 0:
                ax.set_ylabel(f"{NICE[t]}\n{cn}", fontsize=6.5)
            if rec is not None:
                cc = rec["metrics"]["colourings"][cn]
                ax.text(0.02, 0.02, f"R={cc['multiple_R']:.2f} "
                        f"kR2={cc['knn15_R2']:.2f}", transform=ax.transAxes,
                        fontsize=5, family="monospace",
                        bbox=dict(fc="white", ec="none", alpha=0.65, pad=0.7))
    fig.suptitle(f"f5 · {BANNER}\nDoes UMAP position track APPEARANCE COUNT?\n"
                 f"Block A found DEGREE the largest predictor family at every band.\n"
                 f"metric={REP['metric']}, min_dist={REP['min_dist']:g}, umap_seed=0.\n"
                 f"Read against the geographic floor in t52_pc1.json: exposure is\n"
                 f"itself a smooth function of position, so a table encoding position\n"
                 f"and nothing else would still colour smoothly here.", fontsize=7.5)
    fig.text(0.5, 0.004, prov_line(f"; metric={REP['metric']}; umap_seed=0"),
             ha="center", fontsize=4.2, family="monospace", wrap=True)
    fig.tight_layout(rect=[0, 0.02, 1, 0.90])
    f = FIG / "f5_degree_colouring.png"
    fig.savefig(f, dpi=170); plt.close(fig); made.append(f.name)
    print("wrote", f)

    # ---- f6: the numbers behind the pictures -----------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    marks = {"cosine": "o", "euclidean": "s"}
    cmap = plt.get_cmap("tab10")
    for i, t in enumerate(TABLES):
        for met in METRICS:
            xs, tr, km = [], [], []
            for nn in NN_GRID:
                _, rec = load_cell(t, met, nn, REP["min_dist"], 0)
                if rec is None:
                    continue
                xs.append(nn)
                tr.append(rec["metrics"]["trustworthiness_k15"])
                km.append(rec["metrics"]["nn_km_2d"]["median"])
            if not xs:
                continue
            axes[0].plot(xs, tr, marks[met] + "-", color=cmap(i % 10), ms=3.5, lw=0.9,
                         alpha=0.85, label=NICE[t] if met == "cosine" else None)
            axes[1].plot(xs, km, marks[met] + "-", color=cmap(i % 10), ms=3.5, lw=0.9,
                         alpha=0.85)
    axes[0].set_xscale("log"); axes[0].set_xticks(NN_GRID)
    axes[0].set_xticklabels(NN_GRID); axes[0].set_xlabel("n_neighbors")
    axes[0].set_ylabel("trustworthiness (k=15)")
    axes[0].set_title("how much of the 64-d neighbourhood survives", fontsize=8)
    axes[1].set_xscale("log"); axes[1].set_yscale("log")
    axes[1].set_xticks(NN_GRID); axes[1].set_xticklabels(NN_GRID)
    axes[1].set_xlabel("n_neighbors")
    axes[1].set_ylabel("median km to 2-D nearest neighbour")
    axes[1].axhline(43.6, color="0.4", ls=":", lw=0.9)
    axes[1].text(5.3, 46, "b2: 43.6 km, model in 64-d", fontsize=6, color="0.3")
    axes[1].set_title("geography of the layout's neighbourhoods", fontsize=8)
    axes[0].legend(fontsize=5.5, ncol=2, loc="lower left")
    # colouring correlations at REP, model vs null vs T6
    cont = [c for c in order if kinds[c] == "cont"]
    w = 0.26
    for k, t in enumerate(grid_rows):
        _, rec = load_cell(t, REP["metric"], REP["nn"], REP["min_dist"], 0)
        if rec is None:
            continue
        vals = [rec["metrics"]["colourings"][c]["knn15_R2"] for c in cont]
        axes[2].bar(np.arange(len(cont)) + (k - 1) * w, vals, w, label=NICE[t])
    axes[2].set_xticks(np.arange(len(cont)))
    axes[2].set_xticklabels(cont, rotation=35, ha="right", fontsize=6)
    axes[2].set_ylabel("k=15 neighbourhood R² in the 2-D layout")
    axes[2].axhline(0, color="0.5", lw=0.6)
    axes[2].legend(fontsize=6)
    axes[2].set_title(f"what the layout's neighbourhoods know\n({REP['metric']}, "
                      f"nn={REP['nn']}, min_dist={REP['min_dist']:g})", fontsize=8)
    fig.suptitle(f"f6 · {BANNER} — the numeric backing. Marker: circle=cosine, "
                 f"square=euclidean. min_dist={REP['min_dist']:g}, umap_seed=0.",
                 fontsize=9)
    fig.text(0.5, 0.002, prov_line(), ha="center", fontsize=5.5, family="monospace")
    fig.tight_layout(rect=[0, 0.03, 1, 0.92])
    f = FIG / "f6_metrics.png"
    fig.savefig(f, dpi=170); plt.close(fig); made.append(f.name)
    print("wrote", f)

    print(f"\n{len(made)} figures in {FIG}")
    return 0


# ---------------------------------------------------------------- manifest
FIGURES = ["f0_model_umap.png", "f0_null_umap.png", "f1_grid_cosine.png", "f1_grid_euclidean.png",
           "f2_ladder_representative.png", "f3_colourings.png",
           "f4_seed_stability.png", "f5_degree_colouring.png", "f6_metrics.png"]


def cmd_manifest(a):
    """Assemble every cell's numbers into one file with DECLARED KEYS, so that
    `stage_check.py`'s §47n test -- a current, well-formed artifact that quietly lost
    content -- has something to assert against."""
    from swm.locks import single_writer, write_json_guarded
    from swm import frames as F
    import umap as _u

    want = cells()
    have, miss = {}, []
    for c in want:
        t = tag(*c)
        j = UMAP_DIR / f"{t}.json"
        if not j.exists() or not (UMAP_DIR / f"{t}.npz").exists():
            miss.append(t)
            continue
        r = json.loads(j.read_text())
        have[t] = {"table": r["table"], "checkpoint": r["checkpoint"],
                   "params": r["params"], "metrics": r["metrics"],
                   "seconds": r["seconds"]}

    # by_table view, keyed so a reader can ask one question without walking 383 cells
    by_table = {}
    for t, r in have.items():
        pr = r["params"]
        by_table.setdefault(r["table"], {}).setdefault(pr["metric"], {})[
            f"nn{pr['n_neighbors']}_md{pr['min_dist']:g}_s{pr['random_state']}"] = {
                "trustworthiness_k15": r["metrics"]["trustworthiness_k15"],
                "knn15_overlap": r["metrics"]["knn15_overlap"],
                "median_nn_km_2d": r["metrics"]["nn_km_2d"]["median"],
                "median_nn_km_64d": r["metrics"]["nn_km_64d"]["median"]}

    # the representative-cell headline table, the one a caption quotes
    headline = {}
    for tb in TABLES + [NULL2] + NULL_W:
        row = {}
        for met in METRICS:
            _, rec = load_cell(tb, met, REP["nn"], REP["min_dist"], 0)
            if rec is None:
                continue
            m = rec["metrics"]
            row[met] = {"trustworthiness_k15": m["trustworthiness_k15"],
                        "knn15_overlap": m["knn15_overlap"],
                        "median_nn_km_2d": m["nn_km_2d"]["median"],
                        "median_nn_km_64d": m["nn_km_64d"]["median"],
                        "colourings": m["colourings"]}
        headline[tb] = row

    pc1 = json.loads((OUT / "t52_pc1.json").read_text())
    side = {}
    for nm, fn in (("clusters", "t52_clusters.json"), ("nullcmp", "t52_nullcmp.json")):
        f_ = OUT / fn
        side[nm] = json.loads(f_.read_text()) if f_.exists() else None
    man = {"task": 52, "schema": "t52.report.v1",
           "title": "UMAP the embeddings",
           "ILLUSTRATION": ("Every figure and every number in this file is an "
                            "ILLUSTRATION, NOT A GLOBAL-STRUCTURE TEST. UMAP optimises "
                            "local neighbourhood preservation and explicitly discards "
                            "global structure; it cannot distinguish T1 from T3 from "
                            "the model, and nothing here may be used to support a claim "
                            "about global structure."),
           "environment": {"umap_learn": _u.__version__,
                           "note": ("umap-learn and its numba/pynndescent dependencies "
                                    "were added to the `swm` conda env for this task; "
                                    "numpy/scipy/scikit-learn/torch were NOT changed")},
           "design": {"n_components": 2, "init": "spectral",
                      "n_neighbors_grid": list(NN_GRID),
                      "min_dist_grid": list(MD_GRID), "metrics": list(METRICS),
                      "umap_seeds": list(UMAP_SEEDS),
                      "full_grid_tables": TABLES,
                      "extra_seed_tables": [MODEL, NULL, "T6_random"],
                      "representative_cell": REP, "trust_k": TRUST_K,
                      "tables": {t: NICE[t] for t in TABLES}},
           "vars_sha256": F.sha256_file(VARS),
           "units": {"pc1": pc1, "clusters": side["clusters"],
                     "nullcmp": side["nullcmp"], "sweep": {"n_requested": len(want),
                                           "n_present": len(have),
                                           "missing": miss, "cells": have,
                                           "by_table": by_table},
                     "headline": headline,
                     "figures": {f: str((FIG / f).relative_to(ROOT)) for f in FIGURES
                                 if (FIG / f).exists()}},
           "complete": (not miss and all((FIG / f).exists() for f in FIGURES)
                        and all(side.values())),
           "host": os.uname().nodename, "written": time.strftime("%F %T")}
    dest = OUT / "t52_report.json"
    with single_writer(dest):
        write_json_guarded(dest, man)
    print(f"wrote {dest}  ({len(have)}/{len(want)} cells, "
          f"{len(man['units']['figures'])}/{len(FIGURES)} figures, "
          f"complete={man['complete']})")
    if miss:
        print(f"  MISSING {len(miss)}: {miss[:4]}")
    return 0


def cmd_table(a):
    """The headline table, printed. Nothing computed here."""
    r = json.loads((OUT / "t52_report.json").read_text())
    h = r["units"]["headline"]
    print(f"REPRESENTATIVE CELL: metric={REP['metric']}, n_neighbors={REP['nn']}, "
          f"min_dist={REP['min_dist']:g}, umap_seed=0, n_components=2   [{BANNER}]")
    print(f"\n{'table':28s}{'trust':>8s}{'ovlp':>7s}{'2-D nn km':>11s}"
          f"{'64-D nn km':>11s}{'reg pur':>9s}{'winR2':>7s}{'pathR2':>8s}"
          f"{'latR2':>7s}{'lonR2':>7s}")
    for tb in TABLES + [NULL2] + NULL_W:
        for met in METRICS:
            if met not in h.get(tb, {}):
                continue
            v = h[tb][met]
            c = v["colourings"]
            print(f"{(NICE[tb] + ' / ' + met[:4]):28s}"
                  f"{v['trustworthiness_k15']:8.4f}{v['knn15_overlap']:7.3f}"
                  f"{v['median_nn_km_2d']:11,.1f}{v['median_nn_km_64d']:11,.1f}"
                  f"{c['region']['knn15_purity']:9.3f}"
                  f"{c['log_win_deg']['knn15_R2']:7.3f}"
                  f"{c['log_path_deg']['knn15_R2']:8.3f}"
                  f"{c['latitude']['knn15_R2']:7.3f}"
                  f"{c['longitude']['knn15_circular_R2']:7.3f}")
    print(f"\nregion chance purity = "
          f"{h[MODEL]['cosine']['colourings']['region']['chance_purity']:.3f}")
    return 0


# ---------------------------------------------------------------- clusters
def cmd_clusters(a):
    """HOW MANY BLOBS DOES A READER SEE, AND DO THEY MEAN ANYTHING?

    The brief's warning is that the number of visible clusters is substantially a
    function of (n_neighbors, min_dist), so a single setting is not reportable. That is a
    checkable statement rather than a caveat, so it is checked: HDBSCAN over every stored
    layout, counting clusters and asking whether their members share a region.

    T6 is the whole point of the exercise. The expectation going in was that UMAP's
    repulsion term would produce convincing blobs in pure noise. AT THIS V AND THESE
    PARAMETERS IT DOES NOT: T6 and untrained render as a single featureless disc in all
    24 cells. HDBSCAN still cuts that disc into as many as 47 pieces, which is the useful
    part of running it -- the count alone would have been read as structure, and the
    purity column is what says it is not.
    """
    from sklearn.cluster import HDBSCAN
    from swm.locks import single_writer, write_json_guarded
    from swm import frames as F
    cols, kinds, z = load_vars()
    reg = cols["region"]
    _, cnt = np.unique(reg, return_counts=True)
    pr = cnt / cnt.sum()
    chance = float((pr ** 2).sum())
    # THE BASELINE THAT APPLIES TO *THIS* STATISTIC. `chance` (sum p_c^2 = 0.272) is the
    # rate at which two RANDOM CITIES share a region, and it is the right baseline for
    # the k-NN purity reported per panel. It is the WRONG baseline here: a clustering
    # that puts everything in one blob scores max_c p_c = 0.409, not 0.272, because the
    # blob is credited with its most common region. T6 lands on 0.409 exactly, and read
    # against 0.272 that would have looked like signal.
    one_blob = float(pr.max())
    out = {}
    todo = [(t, m, nn, md, 0) for t in TABLES + [NULL2] for m in METRICS
            for nn in NN_GRID for md in MD_GRID]
    for i, c in enumerate(todo, 1):
        Y, rec = load_cell(*c)
        if Y is None:
            continue
        lab = HDBSCAN(min_cluster_size=a.min_cluster_size).fit_predict(Y)
        k = lab.max() + 1
        keep = lab >= 0
        pur = 0.0
        if k > 0 and keep.sum():
            # purity: size-weighted share of each cluster's most common region
            tot = 0
            for cl in range(k):
                m_ = lab == cl
                if m_.sum():
                    tot += np.bincount(reg[m_]).max()
            pur = float(tot / keep.sum())
        out[tag(*c)] = {"table": c[0], "metric": c[1], "n_neighbors": c[2],
                        "min_dist": c[3], "n_clusters": int(k),
                        "noise_frac": float((lab < 0).mean()),
                        "region_purity_of_clusters": pur}
        if i % 24 == 0:
            print(f"  {i}/{len(todo)}", flush=True)
    man = {"task": 52, "unit": "clusters", "schema": "t52.clusters.v1",
           "method": f"sklearn HDBSCAN(min_cluster_size={a.min_cluster_size}) on the "
                     f"stored 2-D layout; no refit",
           "region_chance_purity_two_random_cities": chance,
           "region_purity_of_one_big_blob": one_blob,
           "baseline_note": ("compare cluster purity to region_purity_of_one_big_blob "
                             "(0.409), NOT to the two-random-cities rate (0.272): a "
                             "single all-inclusive cluster already scores the former"),
           "umap_seed": 0,
           "vars_sha256": F.sha256_file(VARS), "cells": out, "complete": True,
           "host": os.uname().nodename, "written": time.strftime("%F %T")}
    dest = OUT / "t52_clusters.json"
    with single_writer(dest):
        write_json_guarded(dest, man)

    print(f"\nCLUSTER COUNT vs (n_neighbors, min_dist) -- umap_seed=0, "
          f"HDBSCAN min_cluster_size={a.min_cluster_size}")
    print(f"baseline: one big blob scores {one_blob:.3f} (largest region's share); "
          f"two random cities share a region at {chance:.3f}\n")
    for met in METRICS:
        print(f"-- {met} " + "-" * 60)
        hdr = "".join(f"nn{nn}/md{md:g}".rjust(11) for nn in NN_GRID for md in MD_GRID)
        print(f"{'table':30s}{hdr}")
        for t in TABLES + [NULL2]:
            row = ""
            for nn in NN_GRID:
                for md in MD_GRID:
                    e = out.get(tag(t, met, nn, md, 0))
                    row += ("-".rjust(11) if e is None else
                            f"{e['n_clusters']:4d}/{e['region_purity_of_clusters']:.2f}"
                            .rjust(11))
            print(f"{NICE[t]:30s}{row}")
        print()
    print("cells are  <n clusters>/<region purity of those clusters>")
    print(f"wrote {dest}")
    return 0


# ---------------------------------------------------------------- null comparison
def cmd_nullcmp(a):
    """Is the pair-MLP null's local structure inside the model's three-seed spread?

    §47i's scalars said yes. This asks the same question of the layout statistics at every
    grid cell, against TWO independently trained param-matched nulls -- because a
    one-seed null cannot support a statement about a gap, and the first pass here made
    exactly that mistake before `t39b_d64_pairmlp_seed0` was found to be a distinct table.
    §46's width-matched nulls are carried alongside at the representative cell as a
    second, differently matched family; they are never pooled with the other two.
    """
    from swm.locks import single_writer, write_json_guarded
    MODELS = [MODEL, "ck_t39_d64_transformer_seed1", "ck_t39_d64_transformer_seed2"]
    FIELDS = ["trustworthiness_k15", "region_purity", "median_nn_km_2d"]

    def read(t, met, nn, md, sd=0):
        _, r = load_cell(t, met, nn, md, sd)
        if r is None:
            return None
        m = r["metrics"]
        return {"trustworthiness_k15": m["trustworthiness_k15"],
                "region_purity": m["colourings"]["region"]["knn15_purity"],
                "median_nn_km_2d": m["nn_km_2d"]["median"],
                "knn15_overlap": m["knn15_overlap"]}

    grid, tally = [], {n: {f: {"inside": 0, "above": 0, "below": 0} for f in FIELDS}
                       for n in (NULL, NULL2)}
    for met in METRICS:
        for nn in NN_GRID:
            for md in MD_GRID:
                ms = [read(t, met, nn, md) for t in MODELS]
                if any(x is None for x in ms):
                    continue
                cell = {"metric": met, "n_neighbors": nn, "min_dist": md,
                        "model": {f: {"min": min(x[f] for x in ms),
                                      "max": max(x[f] for x in ms)} for f in FIELDS},
                        "nulls": {}}
                for nm in (NULL, NULL2):
                    v = read(nm, met, nn, md)
                    if v is None:
                        continue
                    cell["nulls"][nm] = {f: v[f] for f in FIELDS}
                    for f in FIELDS:
                        lo, hi = cell["model"][f]["min"], cell["model"][f]["max"]
                        k = "inside" if lo <= v[f] <= hi else ("above" if v[f] > hi
                                                               else "below")
                        tally[nm][f][k] += 1
                grid.append(cell)

    rep = {t: read(t, REP["metric"], REP["nn"], REP["min_dist"]) for t in
           MODELS + [NULL, NULL2] + NULL_W}
    rep_eu = {t: read(t, "euclidean", REP["nn"], REP["min_dist"]) for t in
              MODELS + [NULL, NULL2] + NULL_W}
    man = {"task": 52, "unit": "nullcmp", "schema": "t52.nullcmp.v1",
           "question": ("does the pair-MLP null's LAYOUT sit inside the model's "
                        "three-seed spread, as its scalars do (§47i)?"),
           "models": MODELS, "param_matched_nulls": [NULL, NULL2],
           "width_matched_nulls": NULL_W,
           "matching_note": ("NULL and NULL2 are two training runs at the identical "
                             "1,808,417-param config and are distinct tables; NULL_W is "
                             "§46's width-matched rule (659,009 params) and is a "
                             "different family -- reported beside, never pooled"),
           "n_cells": len(grid), "tally": tally,
           "representative": {"cosine": rep, "euclidean": rep_eu},
           "grid": grid, "complete": True,
           "host": os.uname().nodename, "written": time.strftime("%F %T")}
    dest = OUT / "t52_nullcmp.json"
    with single_writer(dest):
        write_json_guarded(dest, man)

    print(f"Over {len(grid)} grid cells, where does each null fall relative to the "
          f"model's 3-seed range?\n")
    for nm in (NULL, NULL2):
        print(f"  {NICE[nm]}")
        for f in FIELDS:
            t = tally[nm][f]
            print(f"    {f:24s} inside {t['inside']:2d}  above {t['above']:2d}  "
                  f"below {t['below']:2d}")
    print(f"\nrepresentative cell ({REP['metric']} / euclidean), region purity:")
    for t in MODELS + [NULL, NULL2] + NULL_W:
        if rep.get(t):
            print(f"  {NICE[t]:26s}{rep[t]['region_purity']:8.3f}"
                  f"{rep_eu[t]['region_purity']:8.3f}")
    print(f"\nwrote {dest}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("vars")
    sub.add_parser("pc1")
    e = sub.add_parser("embed")
    e.add_argument("--table", required=True)
    e.add_argument("--metric", default="cosine", choices=list(METRICS))
    e.add_argument("--nn", type=int, default=15)
    e.add_argument("--min-dist", type=float, default=0.1)
    e.add_argument("--seed", type=int, default=0)
    e.add_argument("--force", action="store_true")
    sw = sub.add_parser("sweep")
    sw.add_argument("--workers", type=int, default=12)
    sw.add_argument("--force", action="store_true")
    sub.add_parser("figs")
    cl = sub.add_parser("clusters")
    cl.add_argument("--min-cluster-size", type=int, default=25)
    sub.add_parser("nullcmp")
    sub.add_parser("manifest")
    sub.add_parser("table")
    a = ap.parse_args(argv)
    return {"vars": cmd_vars, "pc1": cmd_pc1, "embed": cmd_embed,
            "sweep": cmd_sweep, "figs": cmd_figs, "manifest": cmd_manifest,
            "clusters": cmd_clusters, "nullcmp": cmd_nullcmp,
            "table": cmd_table}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
