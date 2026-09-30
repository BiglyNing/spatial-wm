#!/usr/bin/env python3
"""
Task 53 -- aggregation. Reads only artifacts; writes one JSON per unit plus a combined
`t53_report.json`. Safe to re-run at any time: it reports on whatever has landed and
records how much that was.

Every unit that produces a number attaches (subject, direction_basis, sweep_range,
n_windows) as the brief requires.

  python scripts/t53_report.py            # everything on disk
  python scripts/t53_report.py --unit b1
"""
from __future__ import annotations
import argparse, glob, json, sys, time
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
import t53_common as C                                                  # noqa: E402
from swm.geo import haversine_km                                        # noqa: E402

OUT = C.OUT
SUBJ = ["transformer_seed0", "transformer_seed1", "transformer_seed2",
        "pairmlp_seed0", "untrained", "pinned_seed0"]
RANDOM_COS_NULL = None      # filled per width by `random_cos_null`


def random_cos_null(n: int, d: int = 64, seed: int = 0):
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal((n, d)); Z /= np.linalg.norm(Z, axis=1, keepdims=True)
    iu, ju = np.triu_indices(n, 1)
    cs = np.abs(Z @ Z.T)[iu, ju]
    Cm = Z.T @ Z / n; ev = np.linalg.eigvalsh(Cm)[::-1]
    return {"abs_cos_mean": float(cs.mean()), "abs_cos_p99": float(np.percentile(cs, 99)),
            "PR": float((ev.sum() ** 2) / (ev ** 2).sum()), "n": n, "d": d}


def keep_component(finite: np.ndarray) -> np.ndarray:
    from scipy.sparse.csgraph import connected_components
    from scipy.sparse import csr_matrix
    nc, lab = connected_components(csr_matrix(finite), directed=False)
    return np.nonzero(lab == np.bincount(lab).argmax())[0]


def gradients(U, files, key="central"):
    """The local gradient of log predicted km w.r.t. the substituted 64-d vector, fitted
    from all directional derivatives at once. Its fit R2 is itself the measurement: if the
    response is locally linear, ONE direction carries the whole response and 'how many
    directions matter' is answered as 'one, locally', with the interesting quantity being
    how that one moves across contexts."""
    G, R2, extra = [], [], []
    for f in files:
        z = np.load(f)
        c = z[key]
        g, _, _, _ = np.linalg.lstsq(U, c, rcond=None)
        p = U @ g
        ss = ((c - c.mean()) ** 2).sum()
        R2.append(float(1 - ((c - p) ** 2).sum() / max(ss, 1e-30)))
        G.append(g)
        extra.append(z)
    return np.array(G), np.array(R2), extra


def basis_for(sub_name, meta):
    sub = C.Subject(sub_name)
    U, lab, bmeta = C.build_bases(sub, C.world()["xyz"], meta["basis"]["n_rand"],
                                  len(meta["basis"]["diff_sep_km"]),
                                  include_pinned=("pin1" in meta["labels"]))
    return sub, U, np.array(meta["labels"]), bmeta


# --------------------------------------------------------------------------
def unit_b1():
    out = {}
    for s in SUBJ:
        od = OUT / "t53_b" / "b1" / s
        mp = od / "_meta.json"
        if not mp.exists():
            continue
        meta = json.loads(mp.read_text())
        fs = sorted(od.glob("ctx*.npz"))
        if not fs:
            continue
        sub, U, lab, _ = basis_for(s, meta)
        G, R2, zs = gradients(U, fs)
        Cabs = np.abs(np.stack([z["central"] for z in zs]))
        A = Cabs.mean(0)
        order = np.argsort(-A)
        fam = np.array(["pca" if x.startswith("pca") else
                        "pin" if x.startswith("pin") else
                        "rand" if x.startswith("rand") else "diff" for x in lab])
        gn = np.linalg.norm(G, axis=1); Gu = G / np.maximum(gn[:, None], 1e-12)
        P, var = C.pca_dirs(sub.table, 64)
        al = np.abs(Gu @ P.T)
        Cm = Gu.T @ Gu / len(Gu); ev = np.linalg.eigvalsh(Cm)[::-1]
        y0 = np.array([float(z["y0"][0]) for z in zs])
        ok = np.isfinite(y0) & (gn > 0)
        sl = np.polyfit(y0[ok], np.log(gn[ok]), 1) if ok.sum() > 5 else [np.nan] * 2
        ind = np.stack([z["in_dist"] for z in zs])
        out[s] = {
            "prov": C.provenance(s, "pca1-20 + %d random + %d real-pair differences%s"
                                 % (meta["basis"]["n_rand"],
                                    len(meta["basis"]["diff_sep_km"]),
                                    " + 3 pinned" if "pin1" in lab.tolist() else ""),
                                 meta["sweep_range"], meta["n_windows"]),
            "n_contexts": len(fs), "rownorm_rms": meta["rownorm_rms"],
            "ranking_top20": [{"dir": str(lab[i]), "rank": int(k),
                               "mean_abs_central": float(A[i])}
                              for k, i in enumerate(order[:20])],
            "by_family": {k: {"n": int((fam == k).sum()),
                              "mean": float(A[fam == k].mean()),
                              "median": float(np.median(A[fam == k])),
                              "max": float(A[fam == k].max())}
                          for k in np.unique(fam)},
            "pc_ranks": {f"pca{i+1}": {"rank": int(list(order).index(i)),
                                       "mean_abs_central": float(A[i]),
                                       "var_frac": float(var[i])}
                         for i in range(min(10, len(var)))},
            "pin_ranks": ({str(lab[i]): int(list(order).index(i))
                           for i in np.nonzero(fam == "pin")[0]}
                          if (fam == "pin").any() else None),
            "median_abs_central_all": float(np.median(A)),
            "local_linearity": {"grad_fit_r2_mean": float(R2.mean()),
                                "grad_fit_r2_median": float(np.median(R2)),
                                "grad_fit_r2_p10": float(np.percentile(R2, 10)),
                                "n_directional_derivatives": int(U.shape[0])},
            "gradient_norm": {"median": float(np.median(gn)),
                              "log_slope_vs_log_pred_km": float(sl[0]),
                              "pearson": float(np.corrcoef(y0[ok],
                                                           np.log(gn[ok]))[0, 1]),
                              "spearman": float(spearmanr(y0[ok],
                                                          np.log(gn[ok])).statistic),
                              "metric_prediction": -1.0},
            "gradient_pc_alignment": {f"pca{k+1}": float(al[:, k].mean())
                                      for k in range(8)},
            "gradient_pc_alignment_null": float(np.sqrt(1.0 / 64)),
            "gradient_pc_rank_by_alignment": {
                f"pca{k+1}": int(np.argsort(-al.mean(0)).tolist().index(k))
                for k in range(5)},
            "gradient_set": {"PR": float((ev.sum() ** 2) / (ev ** 2).sum()),
                             "dims_95": int(np.searchsorted(
                                 np.cumsum(ev) / ev.sum(), 0.95) + 1),
                             "cum_var": np.round(np.cumsum(ev) / ev.sum(), 4)[:10].tolist(),
                             "null": random_cos_null(len(Gu))},
            "ood": {"frac_v_in_distribution": float(ind.mean()),
                    "frac_in_dist_at_pm0.125rms": float(
                        ind[:, :, [8, 12]].mean()) if ind.ndim == 3 else None,
                    "reference": meta["ood_reference"]},
        }
        np.savez_compressed(OUT / f"t53_b/b1/{s}/_gradients.npz", G=G, R2=R2, y0=y0)
    return out


def unit_b1_indist():
    """b5's second half: the whole b1 ranking recomputed from the +-0.0625 RMS pair, the
    most in-distribution slope available, so the ranking can be read both ways."""
    out = {}
    for s in SUBJ:
        od = OUT / "t53_b" / "b1" / s
        if not (od / "_meta.json").exists():
            continue
        meta = json.loads((od / "_meta.json").read_text())
        fs = sorted(od.glob("ctx*.npz"))
        if not fs:
            continue
        sub, U, lab, _ = basis_for(s, meta)
        res = {}
        # Labels are dot-free on purpose: `stage_check.hollow` addresses required keys by
        # a dotted path, so a key containing a '.' is unreachable and reads as missing.
        # It caught exactly that here.
        for key, nm in (("central_fine", "pm0p0625rms"), ("central", "pm0p125rms"),
                        ("central_wide", "pm0p25rms"), ("lin", "OLS_over_pm3rms")):
            A = np.abs(np.stack([np.load(f)[key] for f in fs])).mean(0)
            o = np.argsort(-A)
            G, R2, _ = gradients(U, fs, key=key)
            gn = np.linalg.norm(G, axis=1); Gu = G / np.maximum(gn[:, None], 1e-12)
            Cm = Gu.T @ Gu / len(Gu); ev = np.linalg.eigvalsh(Cm)[::-1]
            res[nm] = {"top5": [str(lab[i]) for i in o[:5]],
                       "pc1_rank": int(list(o).index(0)),
                       "grad_fit_r2_median": float(np.median(R2)),
                       "gradient_PR": float((ev.sum() ** 2) / (ev ** 2).sum())}
        out[s] = res
    return out


def unit_b2():
    out = {}
    w = C.world(); ll = w["latlon"]; reg = w["region"]; xyz = w["xyz"]
    for s in SUBJ:
        od = OUT / "t53_b" / "b2" / s
        mp = od / "_meta.json"
        if not mp.exists():
            continue
        meta = json.loads(mp.read_text())
        fs = sorted(od.glob("city*.npz"))
        if len(fs) < 20:
            continue
        sub = C.Subject(s)
        P, _ = C.pca_dirs(sub.table, 20)
        U = np.concatenate([P, C.random_dirs(64, len(meta["labels"]) - 20)], 0)
        G, R2, _ = gradients(U, fs)
        cities = np.array(meta["cities"])[:len(fs)]
        sources = np.array(meta["sources"])[:len(fs)]
        gn = np.linalg.norm(G, axis=1); Gu = G / np.maximum(gn[:, None], 1e-12)
        n = len(Gu)
        iu, ju = np.triu_indices(n, 1)
        S = np.abs(Gu @ Gu.T)[iu, ju]; Ss = (Gu @ Gu.T)[iu, ju]
        sep = haversine_km(ll[cities[iu], 0], ll[cities[iu], 1],
                           ll[cities[ju], 0], ll[cities[ju], 1])
        cross = sources[iu] != sources[ju]
        bands = {}
        for k, (lo, hi) in enumerate(C.BANDS):
            m = (sep >= lo) & (sep < hi)
            if m.sum() < 5:
                continue
            bands[C.BAND_NAMES[k]] = {"n": int(m.sum()), "abs_cos_mean": float(S[m].mean()),
                                      "abs_cos_median": float(np.median(S[m])),
                                      "signed_cos_mean": float(Ss[m].mean())}
        rp = {}
        for a in np.unique(reg[cities]):
            for b in np.unique(reg[cities]):
                if a > b:
                    continue
                m = ((reg[cities[iu]] == a) & (reg[cities[ju]] == b)) | \
                    ((reg[cities[iu]] == b) & (reg[cities[ju]] == a))
                if m.sum() >= 20:
                    rp[f"{int(a)}-{int(b)}"] = {"n": int(m.sum()),
                                                "abs_cos_mean": float(S[m].mean())}
        Cm = Gu.T @ Gu / n; ev = np.linalg.eigvalsh(Cm)[::-1]
        mu = Gu.mean(0); mun = float(np.linalg.norm(mu))
        muu = mu / max(mun, 1e-12)
        Gp = Gu - np.outer(Gu @ muu, muu)
        Gp /= np.maximum(np.linalg.norm(Gp, axis=1, keepdims=True), 1e-12)
        evp = np.linalg.eigvalsh(Gp.T @ Gp / n)[::-1]
        # does the shared subspace encode source->city bearing?
        ug = xyz[cities] - xyz[sources]
        ug = ug / np.maximum(np.linalg.norm(ug, axis=1, keepdims=True), 1e-12)
        rng = np.random.default_rng(0); perm = rng.permutation(n)
        folds = {"random5": [perm[i::5] for i in range(5)],
                 "region_blocked": [np.nonzero(reg[cities] == r)[0]
                                    for r in np.unique(reg[cities])]}
        bear = {}
        for nm, fo in folds.items():
            r2 = []
            for te in fo:
                tr = np.ones(n, bool); tr[te] = False
                if tr.sum() < 10 or len(te) < 5:
                    continue
                M, _, _, _ = np.linalg.lstsq(ug[tr], Gu[tr], rcond=None)
                p = ug[te] @ M
                ss = ((Gu[te] - Gu[tr].mean(0)) ** 2).sum()
                r2.append(float(1 - ((Gu[te] - p) ** 2).sum() / ss))
            bear[nm] = {"heldout_r2_mean": float(np.mean(r2)), "per_fold": r2}
        shuf = ug[rng.permutation(n)]
        r2s = []
        for te in folds["random5"]:
            tr = np.ones(n, bool); tr[te] = False
            M, _, _, _ = np.linalg.lstsq(shuf[tr], Gu[tr], rcond=None)
            r2s.append(float(1 - ((Gu[te] - shuf[te] @ M) ** 2).sum() /
                             ((Gu[te] - Gu[tr].mean(0)) ** 2).sum()))
        bear["shuffled_bearing_control"] = {"heldout_r2_mean": float(np.mean(r2s))}
        out[s] = {
            "prov": C.provenance(s, "pca1-20 + %d random (shared across cities)"
                                 % (len(meta["labels"]) - 20),
                                 [meta["ts"][0], meta["ts"][-1]], meta["n_windows"]),
            "n_cities": n, "grad_fit_r2_median": float(np.median(R2)),
            "by_separation": bands, "by_region_pair": rp,
            "cross_window_pairs": {"n": int(cross.sum()),
                                   "abs_cos_mean": float(S[cross].mean())},
            "cross_window_over_3000km": {
                "n": int((cross & (sep > 3000)).sum()),
                "abs_cos_mean": float(S[cross & (sep > 3000)].mean())
                if (cross & (sep > 3000)).any() else None},
            "gradient_set": {"PR": float((ev.sum() ** 2) / (ev ** 2).sum()),
                             "dims_95": int(np.searchsorted(
                                 np.cumsum(ev) / ev.sum(), 0.95) + 1),
                             "cum_var": np.round(np.cumsum(ev) / ev.sum(),
                                                 4)[:10].tolist()},
            "common_direction": {"norm_of_mean_unit_gradient": mun,
                                 "abs_cos_after_removal": float(
                                     np.abs(Gp @ Gp.T)[iu, ju].mean()),
                                 "residual_PR": float((evp.sum() ** 2) /
                                                      (evp ** 2).sum())},
            "bearing_regression": bear,
            "null": random_cos_null(n),
        }
        np.savez_compressed(od / "_gradients.npz", G=G, cities=cities, sources=sources)
    return out


def unit_b3():
    """Coherence of displacement (§8B). Displace the SOURCE token: every one of the ~249
    destination predictions then reads the displaced object at once, so "do many distances
    move together" is answered by a profile rather than by one number.

    A displacement is COHERENT if ONE relocation explains the whole post-displacement
    profile. The measure is the best correlation, over every real window city taken as a
    candidate location, between the predicted profile and that candidate's own true travel
    profile. The undisplaced case (t = 0) is the ceiling this instrument can reach, and
    the identity of the best-fitting city is what says whether the displacement MOVED the
    source somewhere coherent or merely perturbed it."""
    out = {}
    for s in SUBJ:
        od = OUT / "t53_b" / "b3" / s
        if not (od / "_meta.json").exists():
            continue
        meta = json.loads((od / "_meta.json").read_text())
        fs = sorted(od.glob("win*.npz"))
        if not fs:
            continue
        rows = []
        for f in fs:
            z = np.load(f)
            y = z["y"]; T = z["T"].astype(float); sp = int(z["source_pos"][0])
            n = T.shape[0]
            labs = [str(x) for x in z["dir_labels"]]
            fin = np.isfinite(T) & (T > 0)
            # one common destination set and one common candidate set, so every candidate
            # is scored on the same destinations -- otherwise the argmax is partly a
            # choice of which destinations each candidate got to be scored on
            # Every candidate must be scored on the SAME destinations, or the argmax is
            # partly a choice of which destinations each candidate got scored on. Inside
            # the largest connected component every pair has a finite travel distance, so
            # that is the set: destinations = LCC minus the source, candidates = LCC.
            comp = keep_component(fin)
            if sp not in comp or len(comp) < 40:
                continue
            dest = np.array([c for c in comp if c != sp])
            cand = np.asarray(comp)
            LT = np.log(np.maximum(T[np.ix_(cand, dest)], 1.0))
            LTz = (LT - LT.mean(1, keepdims=True))
            LTz /= np.maximum(np.linalg.norm(LTz, axis=1, keepdims=True), 1e-12)
            K, Tn = y.shape[0], y.shape[1]
            Yd = y[:, :, dest].reshape(K * Tn, len(dest))
            Yz = Yd - Yd.mean(1, keepdims=True)
            Yz /= np.maximum(np.linalg.norm(Yz, axis=1, keepdims=True), 1e-12)
            R = Yz @ LTz.T                                   # [K*Tn, n_cand]
            bi = np.argmax(R, 1)
            best_r = R[np.arange(len(bi)), bi]
            best_city = cand[bi]
            sp_pos = int(np.nonzero(cand == sp)[0][0]) if (cand == sp).any() else -1
            r_at_source = R[:, sp_pos] if sp_pos >= 0 else np.full(len(bi), np.nan)
            for k in range(K):
                for t in range(Tn):
                    i = k * Tn + t
                    rows.append({"window": int(f.stem[3:]), "dir": labs[k],
                                 "t_index": int(t),
                                 "frac_rms": float(meta["ts"][t] /
                                                   max(1e-12, meta["ts"][-1] / 3)),
                                 "best_r": float(best_r[i]),
                                 "r_at_source": float(r_at_source[i]),
                                 "best_is_source": bool(best_city[i] == sp),
                                 "best_km_from_source": float(T[sp, best_city[i]])
                                 if np.isfinite(T[sp, best_city[i]]) else None,
                                 "n_dest": int(len(dest)), "n_cand": int(len(cand)),
                                 "in_dist": bool(z["in_dist"][k, t])})
        # summarise by displacement magnitude
        byt = {}
        for r in rows:
            # keyed in thousandths of an RMS, as an integer string: a float key would
            # carry a '.', which `stage_check.hollow`'s dotted key paths cannot address.
            key = str(int(round(r["frac_rms"] * 1000)))
            byt.setdefault(key, []).append(r)
        summ = {}
        for k in sorted(byt, key=lambda x: int(x)):
            rs = byt[k]
            km = [r["best_km_from_source"] for r in rs
                  if r["best_km_from_source"] is not None]
            summ[k] = {
                "n": len(rs),
                "best_r_mean": float(np.mean([r["best_r"] for r in rs])),
                "best_r_median": float(np.median([r["best_r"] for r in rs])),
                "frac_best_is_source": float(np.mean([r["best_is_source"] for r in rs])),
                "median_km_of_best_from_source": float(np.median(km)) if km else None,
                "r_at_source_mean": float(np.nanmean([r["r_at_source"] for r in rs])),
                "frac_in_dist": float(np.mean([r["in_dist"] for r in rs]))}
        out[s] = {"prov": C.provenance(s, "top-|central| from b1 + pca1 + 2 random",
                                       [meta["ts"][0], meta["ts"][-1]],
                                       meta["n_windows"]),
                  "n_rows": len(rows), "by_displacement": summ,
                  "note": "best_r at frac_rms 0 is the ceiling: the model's own "
                          "undisplaced profile against the true travel profile of the "
                          "real source."}
        C.atomic_json(od / "_rows.json", rows)
    return out


def unit_b4(sub_dir="b4"):
    """Level sets. A metric-like computation around the source gives NESTED shells: the
    predicted distance rises monotonically along every ray from the minimum. The break
    radius is the smallest predicted distance at which that fails for >10% of rays."""
    out = {}
    for s in SUBJ:
        od = OUT / "t53_b" / sub_dir / s
        if not (od / "_meta.json").exists():
            continue
        meta = json.loads((od / "_meta.json").read_text())
        fs = sorted(od.glob("win*.npz"))
        if not fs:
            continue
        rows = []
        for f in fs:
            z = np.load(f)
            Y = z["y"]; ax = z["axis"]; g = len(ax)
            ii, jj = np.unravel_index(np.argmin(Y), Y.shape)
            c = np.array([ax[ii], ax[jj]])
            nray, nr = 72, 40
            rmax = float(np.abs(ax).max())
            rr = np.linspace(0, rmax, nr)
            th = np.linspace(0, 2 * np.pi, nray, endpoint=False)
            from scipy.interpolate import RegularGridInterpolator
            it = RegularGridInterpolator((ax, ax), Y, bounds_error=False,
                                         fill_value=np.nan)
            prof = np.full((nray, nr), np.nan)
            for a in range(nray):
                pts = c[None, :] + rr[:, None] * np.array([np.cos(th[a]),
                                                           np.sin(th[a])])[None, :]
                prof[a] = it(pts)
            # monotone-so-far fraction at each radius, and the predicted distance there
            mono = np.ones(nray, bool)
            brk = None
            lev = []
            for r in range(1, nr):
                step = prof[:, r] - prof[:, r - 1]
                mono &= np.isnan(step) | (step > -1e-9)
                frac = float(np.nanmean(mono))
                med = float(np.nanmedian(np.exp(prof[:, r])))
                lev.append({"r_units": float(rr[r]), "monotone_frac": frac,
                            "median_pred_km": med})
                if brk is None and frac < 0.90:
                    brk = med
            # a FLAT surface passes a monotonicity test trivially, so the dynamic range
            # is reported beside the break radius and a break is only meaningful when the
            # surface actually varies. The untrained control is exactly this case.
            rng_log = float(Y.max() - Y.min())
            # the in-distribution disk: constructed v stays within the p99 nearest-real-row
            # distance of a real row only inside a small central disk of this grid
            idm = z["in_dist"]
            r_in = None
            if idm.any():
                gi, gj = np.nonzero(idm)
                r_in = float(np.max(np.hypot(ax[gi] - c[0], ax[gj] - c[1])))
            # A second, IN-DISTRIBUTION reading, on its own terms. The in-distribution
            # region is a disk about the SLICE CENTRE (the real row), radius = the p99
            # nearest-real-row distance; it is 7-8% of a +-3 RMS grid's area, so the
            # full-grid contour picture is mostly extrapolation and says so. Here rays run
            # from the slice centre out to that radius only.
            mono_in = pred_km_at_in_edge = None
            if idm.any():
                gi, gj = np.nonzero(idm)
                r_in = float(np.max(np.hypot(ax[gi], ax[gj])))
                rr2 = np.linspace(0, r_in, 12)
                pin = np.full((nray, len(rr2)), np.nan)
                for aa in range(nray):
                    pts = rr2[:, None] * np.array([np.cos(th[aa]), np.sin(th[aa])])[None, :]
                    pin[aa] = it(pts)
                st = np.diff(pin, axis=1)
                mono_in = float(np.mean(np.all(np.isnan(st) | (st > -1e-9), axis=1)))
                pred_km_at_in_edge = float(np.nanmedian(np.exp(pin[:, -1])))
            rows.append({"window": int(f.stem[3:]),
                         "min_pred_km": float(np.exp(Y.min())),
                         "max_pred_km": float(np.exp(Y.max())),
                         "range_log": rng_log,
                         "true_km": float(z["true_km"][0]),
                         "break_pred_km": brk,
                         "monotone_frac_at_rmax": float(np.nanmean(mono)),
                         "in_dist_radius_units": r_in,
                         "in_dist_radius_rms": (r_in / (rmax / 3.0)) if r_in else None,
                         "monotone_frac_within_in_dist_from_centre": mono_in,
                         "pred_km_at_in_dist_edge": pred_km_at_in_edge,
                         "in_dist_frac": float(z["in_dist"].mean()),
                         "levels": lev})
        out[s] = {"prov": C.provenance(s, "2-D slice of the top-2 b1 directions",
                                       [-3 * meta["rownorm_rms"],
                                        3 * meta["rownorm_rms"]], meta["n_windows"]),
                  "grid": meta["grid"], "dir_labels": meta["dir_labels"], "rows": rows}
    return out


def unit_c():
    out = {}
    for s in SUBJ:
        od = OUT / "t53_c" / s
        pj = od / "_progress.jsonl"
        if not pj.exists():
            continue
        recs = [json.loads(l) for l in open(pj)]
        meta = json.loads((od / "_meta.json").read_text())
        by = {}
        for r in recs:
            cat = r["pair"]["category"]
            by.setdefault(cat, []).append(r)
        cats = {}
        for cat, rs in by.items():
            def col(k, alpha_idx):
                v = [x["rows"][alpha_idx].get(k) for x in rs]
                v = [y for y in v if y is not None]
                return (float(np.mean(v)), float(np.median(v)), len(v)) if v else (None, None, 0)
            cats[cat] = {
                "n": len(rs),
                "sep_km_median": float(np.median([x["pair"]["sep_km"] for x in rs])),
                "alpha0_rho_i": col("spearman_i", 0), "alpha0_rho_j": col("spearman_j", 0),
                "alpha1_rho_i": col("spearman_i", 4), "alpha1_rho_j": col("spearman_j", 4),
                "alpha1_gc_rho_i": col("gc_spearman_i", 4),
                "alpha1_gc_rho_j": col("gc_spearman_j", 4),
                "alpha1_med_abs_log_err_j": col("median_abs_log_err_j", 4),
                "alpha0_med_abs_log_err_i": col("median_abs_log_err_i", 0),
            }
        # c3: smoothness of the traverse
        tr = []
        for r in recs:
            gi = [x.get("gc_spearman_i") for x in r["rows"]]
            gj = [x.get("gc_spearman_j") for x in r["rows"]]
            if any(v is None for v in gi + gj):
                continue
            d = np.diff(gj)
            tr.append({"category": r["pair"]["category"], "gc_rho_j": gj,
                       "gc_rho_i": gi,
                       "max_step": float(np.abs(d).max()),
                       "monotone": bool(np.all(d >= -0.02) or np.all(d <= 0.02)),
                       "step_ratio_max_to_mean": float(np.abs(d).max() /
                                                       max(1e-9, np.abs(d).mean()))})
        out[s] = {"prov": C.provenance(s, "wholesale row substitution E_i <- E_j, "
                                       "and alpha*E_j+(1-alpha)*E_i", [0.0, 1.0],
                                       meta["n_windows"]),
                  "n_pairs": len(recs), "by_category": cats,
                  "interpolation": {
                      "n": len(tr),
                      "max_step_median": float(np.median([x["max_step"] for x in tr]))
                      if tr else None,
                      "monotone_frac": float(np.mean([x["monotone"] for x in tr]))
                      if tr else None,
                      "step_ratio_median": float(np.median(
                          [x["step_ratio_max_to_mean"] for x in tr])) if tr else None,
                      "mean_curve_gc_rho_j": (np.mean([x["gc_rho_j"] for x in tr], 0)
                                              .tolist() if tr else None),
                      "mean_curve_gc_rho_i": (np.mean([x["gc_rho_i"] for x in tr], 0)
                                              .tolist() if tr else None)}}
    return out


def unit_e():
    out = {}
    for s in SUBJ:
        od = OUT / "t53_e" / s
        rj = od / "_rows.jsonl"
        if not rj.exists():
            continue
        recs = [json.loads(l) for l in open(rj)]
        meta = json.loads((od / "_meta.json").read_text())
        def agg(fn):
            v = [fn(r) for r in recs]
            v = [x for x in v if x is not None and np.isfinite(x)]
            return {"mean": float(np.mean(v)), "sd": float(np.std(v)),
                    "median": float(np.median(v)), "n": len(v)} if v else None
        bandtri = {}
        for k in C.BAND_NAMES:
            v = [r["selfconsistency"]["tri_by_band"][k]["rate"] for r in recs
                 if r["selfconsistency"]["tri_by_band"][k]["rate"] is not None]
            nn = [r["selfconsistency"]["tri_by_band"][k]["n"] for r in recs]
            bandtri[k] = {"rate_mean": float(np.mean(v)) if v else None,
                          "n_triples": int(np.sum(nn))}
        bandsym = {}
        for k in C.BAND_NAMES:
            v = [r["sym_by_band"][k]["median"] for r in recs
                 if r["sym_by_band"][k]["median"] is not None]
            bandsym[k] = {"median_mean": float(np.mean(v)) if v else None,
                          "n_windows": len(v)}
        scree = {}
        for k in [2, 3, 4, 6, 10, 20]:
            for tag in ("pred", "true"):
                v = [r["e2_scree"][f"resid_var_{tag}"][str(k)] for r in recs
                     if "e2_scree" in r]
                scree.setdefault(tag, {})[str(k)] = float(np.mean(v)) if v else None
        neg = {tag: float(np.mean([r["e2_scree"][f"neg_eig_frac_{tag}"]
                                   for r in recs if "e2_scree" in r]))
               for tag in ("pred", "true")}
        eig = {tag: np.mean([r["e2_scree"][f"eig_{tag}_top30"]
                             for r in recs if "e2_scree" in r], 0).tolist()
               for tag in ("pred", "true")}
        e5 = {}
        for tag in ("pred", "true"):
            for e in [0.005, 0.01, 0.02, 0.04, 0.08, 0.16]:
                rows = [x for r in recs for x in r["e5"]
                        if x["src"] == tag and x["eps"] == e]
                if not rows:
                    continue
                tp = sum(x["tp"] for x in rows); ns = sum(x["n_surv"] for x in rows)
                nt = sum(x["n_true"] for x in rows)
                e5[f"{tag}_eps{e}"] = {"precision": tp / max(1, ns),
                                       "recall": tp / max(1, nt), "n_pairs": len(rows)}
        out[s] = {
            "prov": C.provenance(s, "n/a (behavioural; no constructed vectors)",
                                 "n/a", meta["n_windows"]),
            "n_windows_done": len(recs), "stitch_scheme": meta["stitch_scheme"],
            "a1_symmetry": {"rel_median": agg(lambda r: r["selfconsistency"]["sym_rel_median"]),
                            "rel_p90": agg(lambda r: r["selfconsistency"]["sym_rel_p90"]),
                            "by_band": bandsym},
            "a2_triangle": {"rate": agg(lambda r: r["selfconsistency"]["tri_rate"]),
                            "rate_true_graph": agg(
                                lambda r: r["selfconsistency_true"]["tri_rate"]),
                            "excess_median": agg(
                                lambda r: r["selfconsistency"]["tri_excess_median"]),
                            "by_band": bandtri},
            "e2_resid_var": scree, "e2_neg_eig_frac": neg, "e2_mean_eig_top30": eig,
            "e3": {k: agg(lambda r, k=k: r.get("e3", {}).get(k))
                   for k in ("disp_pred_vs_truetravel", "disp_pred_vs_globe",
                             "disp_truetravel_vs_globe", "disp_gc_vs_globe_ceiling")},
            "e4": {k: agg(lambda r, k=k: r["e4"].get(k))
                   for k in ("joint_r2", "solo_r_log_travel", "solo_r_log_gc",
                             "solo_r_onpath", "solo_rho_log_travel", "solo_rho_log_gc",
                             "solo_rho_onpath", "beta_log_travel", "beta_log_gc",
                             "beta_onpath")},
            "e4_true_ceiling": {k: agg(lambda r, k=k: r["e4_true_ceiling"].get(k))
                                for k in ("joint_r2", "beta_log_travel", "beta_log_gc",
                                          "beta_onpath")},
            "e5_path_recovery": e5,
        }
    return out


def unit_d():
    """d2. Two controls make this readable and neither is optional.

    THE DONOR. A constructed row is span(R) part + a complement, and the complement has to
    come from somewhere. `nearest` takes the geographically nearest real city's, which for
    a model with no frame leaves the vector within ~0.16 of a real row -- below the 0.187
    nearest-real-row spacing -- so a good prediction there can just be "it is near that
    city". `zero` and `random` are the clean conditions: there, the frame is the only
    source of location information.

    THE SNAP BASELINE. "Predicts the invented city's distance well" is only interesting if
    it beats "predicts as though the invented city were the nearest real city". Both are
    scored below; the invented point is 25-900 km from its nearest real neighbour, so the
    two targets are genuinely different."""
    rj = OUT / "t53_d" / "_rows.jsonl"
    if not rj.exists():
        return {}
    recs = [json.loads(l) for l in open(rj)]
    meta = json.loads((OUT / "t53_d" / "_meta.json").read_text())
    W = {int(p.stem.split("_")[1]): np.load(p)
         for p in (OUT / "t53_windows").glob("win_*.npz")}
    out = {"role": meta["role"], "frame_assertions": meta["frame"],
           "subject_assertions": meta["subjects"], "n_invented": len(recs),
           "donor_note": "nearest = the geographically nearest real city's complement "
                         "(NOT a clean control: the vector then starts from a real row); "
                         "zero and random are the clean conditions."}
    for kind in ("land", "water_crossed"):
        rs = [r for r in recs if r["kind"] == kind]
        if not rs:
            continue
        # the snap baseline: true travel from the source to the invented point's nearest
        # REAL neighbour inside the window
        snap, dist_to_nn = [], []
        for r in rs:
            f = OUT / "t53_d" / f"win{r['window']:05d}_{kind}.npz"
            if not f.exists():
                snap.append(np.nan); dist_to_nn.append(np.nan); continue
            z = np.load(f)
            gcn = z["gc_to_new"]; tt = z["true_to_new"]; sp = int(z["source_pos"][0])
            k = int(np.argmin(gcn))
            Tm = W[r["window"]]["T"].astype(float)
            snap.append(float(Tm[sp, k])); dist_to_nn.append(float(gcn[k]))
        per = {}
        for sname in rs[0]["subjects"]:
            for donor in ("nearest", "random", "zero"):
                pred = np.array([r["subjects"][sname]["pred_km_by_donor"][donor]
                                 for r in rs])
                tru = np.array([r["subjects"][sname]["true_travel_km"] for r in rs])
                gcv = np.array([r["subjects"][sname]["gc_km"] for r in rs])
                sn = np.array(snap)
                ok = np.isfinite(tru) & (tru > 0) & np.isfinite(pred) & (pred > 0)
                lt = np.abs(np.log(pred[ok]) - np.log(tru[ok]))
                lg = np.abs(np.log(pred[ok]) - np.log(np.maximum(gcv[ok], 1.0)))
                ok2 = ok & np.isfinite(sn) & (sn > 0)
                ls = (np.abs(np.log(pred[ok2]) - np.log(sn[ok2]))
                      if ok2.any() else np.array([np.nan]))
                per[f"{sname}|{donor}"] = {
                    "n": int(ok.sum()),
                    "median_abs_log_err_vs_travel": float(np.median(lt)),
                    "x_factor_vs_travel": float(np.exp(np.median(lt))),
                    "median_abs_log_err_vs_greatcircle": float(np.median(lg)),
                    "x_factor_vs_greatcircle": float(np.exp(np.median(lg))),
                    "median_abs_log_err_vs_snap_to_nearest_real_city":
                        float(np.median(ls)),
                    "beats_snap_baseline_frac": float(np.mean(
                        np.abs(np.log(pred[ok2]) - np.log(tru[ok2])) < ls))
                    if ok2.any() else None}
            per[f"{sname}|sweep_range_log"] = {
                "frame_3_dirs": float(np.median(
                    [r["subjects"][sname]["frame_sweep_range_log"] for r in rs])),
                "complement_61_dirs": float(np.median(
                    [r["subjects"][sname]["complement_sweep_range_log"] for r in rs])),
                "caveat": "ranges over 3x6 vs 61x6 points; the sample sizes differ, so "
                          "the clean version of this control is d1's span(R) fraction"}
        # A third baseline, and the one that explains the transformer's `zero` row: a
        # model handed an uninformative token can still score well by emitting its
        # corpus-mean default, exp(y_mean) = 1,838 km. Where the truth happens to be near
        # 1,838 km that default looks accurate and means nothing.
        const_km = float(np.exp(C.Y_MEAN))
        tru_all = np.array([r["subjects"][list(rs[0]["subjects"])[0]]["true_travel_km"]
                            for r in rs])
        ok_t = np.isfinite(tru_all) & (tru_all > 0)
        out[kind] = {
            "n": len(rs),
            "constant_baseline_km": const_km,
            "constant_baseline_x_factor_vs_travel": float(np.exp(np.median(
                np.abs(np.log(const_km) - np.log(tru_all[ok_t]))))),
            "constant_baseline_x_factor_vs_greatcircle": float(np.exp(np.median(
                np.abs(np.log(const_km) - np.log(np.maximum(np.array(
                    [r["subjects"][list(rs[0]["subjects"])[0]]["gc_km"]
                     for r in rs])[ok_t], 1.0)))))),
            "true_travel_km_median": float(np.median(tru_all[ok_t])),
            "detour_ratio_median": float(np.median(
                [r["subjects"][list(rs[0]["subjects"])[0]]["detour_ratio"] for r in rs])),
            "km_to_nearest_real_city_median": float(np.nanmedian(dist_to_nn)),
            "snap_baseline_true_km_median": float(np.nanmedian(snap)),
            "per_subject_donor": per}
    return out


def unit_e4b():
    """e4 with the SAMPLING family restored. Within one window every reported pair
    co-occurs by construction, so window co-occurrence is not identifiable there -- a real
    consequence of the stitching scheme, not an omission. §47's 2,400,000-example replay
    tally carries the CORPUS-level pair counts, which do vary within a window, so §47
    Block A's families -- GEO, ROUTING, SAMPLING -- can all be entered against behaviour
    on the footing they were entered against the table."""
    T = np.load(C.RUNS / "sep04" / "t51_replay_merged" / "tally_ALL.npz")
    WIN_CO, PATH_CO = T["win"], T["path"]
    out = {}
    for s in SUBJ:
        od = OUT / "t53_e" / s
        fs = sorted(od.glob("win*.npz"))
        if not fs:
            continue
        rows = []
        for f in fs:
            z = np.load(f)
            P = z["P"].astype(float); ids = z["ids"].astype(int)
            w = np.load(OUT / "t53_windows" / f"win_{f.stem[3:]}.npz")
            Tt = w["T"].astype(float); gc = w["gc"].astype(float)
            op = w["onpath"].astype(float)
            wc = WIN_CO[np.ix_(ids, ids)].astype(float)
            pc = PATH_CO[np.ix_(ids, ids)].astype(float)
            m = np.isfinite(Tt) & (Tt > 0) & np.isfinite(P)
            np.fill_diagonal(m, False)
            y = np.log(P[m])
            X = {"log_travel": np.log(np.maximum(Tt[m], 1.0)),
                 "log_gc": np.log(np.maximum(gc[m], 1.0)),
                 "log_onpath_window": np.log1p(op[m]),
                 "log_window_cooc": np.log1p(wc[m]),
                 "log_onpath_corpus": np.log1p(pc[m])}
            keys = list(X)
            A = np.stack([X[k] for k in keys], 1)
            ok = np.isfinite(y) & np.isfinite(A).all(1)
            A, yy = A[ok], y[ok]
            if len(yy) < 500:
                continue
            A = (A - A.mean(0)) / np.maximum(A.std(0), 1e-12)
            Ac = np.concatenate([np.ones((len(A), 1)), A], 1)
            beta, *_ = np.linalg.lstsq(Ac, yy, rcond=None)
            sst = max(1e-30, ((yy - yy.mean()) ** 2).sum())
            r2 = 1 - ((yy - Ac @ beta) ** 2).sum() / sst
            part = {}
            for i, k in enumerate(keys):
                Ad = np.delete(A, i, axis=1)
                Ad = np.concatenate([np.ones((len(Ad), 1)), Ad], 1)
                b2, *_ = np.linalg.lstsq(Ad, yy, rcond=None)
                part[k] = float(r2 - (1 - ((yy - Ad @ b2) ** 2).sum() / sst))
            rows.append({"window": int(f.stem[3:]), "n": int(len(yy)), "r2": float(r2),
                         **{f"beta_{k}": float(b)
                            for k, b in zip(["const"] + keys, beta)},
                         **{f"partial_r2_{k}": v for k, v in part.items()}})
        if not rows:
            continue

        def ag(k):
            v = [r[k] for r in rows if np.isfinite(r.get(k, np.nan))]
            return {"mean": float(np.mean(v)), "sd": float(np.std(v)), "n": len(v)}
        out[s] = {"prov": C.provenance(s, "n/a (behavioural)", "n/a", len(rows)),
                  "n_windows": len(rows),
                  **{k: ag(k) for k in rows[0] if k not in ("window", "n")}}
    return out


def unit_d1():
    """d1, in the form that is actually a test of the method.

    The literal question -- "do pin1/pin2/pin3 top the b1 ranking?" -- asks the wrong
    thing, and answering it literally produces a false alarm. Those three are an ARBITRARY
    orthonormal basis of ONE 3-d frame; the direction of largest response inside a frame is
    a combination of them and no single axis need rank first. The frame is what §42 froze,
    so the statistic is the fraction of the local gradient's squared norm lying inside
    span(R). Null for a random 64-d unit direction is 3/64 = 0.0469.

    If this fires on the pinned model and not on the others, the instrument detects a
    spatial direction exactly when one provably exists -- the role T1 plays for the
    probes -- and it also supplies the 61-complement control in its cleanest form."""
    R = np.asarray(np.load(C.RUNS / "aug30" / "t46_pin" /
                           "pin_f0.90_seed0.npz")["R"], float)
    Q, _ = np.linalg.qr(R)
    b1all = (json.loads((OUT / "t53_b1.json").read_text())
             if (OUT / "t53_b1.json").exists() else {})
    out = {"null_fraction": 3.0 / 64.0,
           "frame": "span(R) from runs/aug30/t46_pin/pin_f0.90_seed0.npz",
           "note": "METHOD VALIDATION. Every non-pinned row is a negative control: those "
                   "models never saw this frame. Carries no claim about the trained "
                   "model."}
    for s in SUBJ:
        f = OUT / "t53_b" / "b1" / s / "_gradients.npz"
        if not f.exists():
            continue
        G = np.load(f)["G"]
        Gu = G / np.maximum(np.linalg.norm(G, axis=1, keepdims=True), 1e-12)
        fr = ((Gu @ Q) ** 2).sum(1)
        sub = C.Subject(s)
        P, var = C.pca_dirs(sub.table, 3)
        out[s] = {"grad_frac_in_span_R_mean": float(fr.mean()),
                  "grad_frac_in_span_R_median": float(np.median(fr)),
                  "grad_frac_in_span_R_p90": float(np.percentile(fr, 90)),
                  "times_null": float(fr.mean() / (3.0 / 64.0)),
                  "complement_61_dims_times_null": float(
                      (1 - fr.mean()) / (61.0 / 64.0)),
                  "table_PC_in_span_R": [float(((P[k] @ Q) ** 2).sum())
                                         for k in range(3)],
                  "table_PC_var_frac": [float(v) for v in var[:3]],
                  "pin_axis_ranks": b1all.get(s, {}).get("pin_ranks"),
                  "n_contexts": int(len(G))}
    return out


UNITS = {"d1": unit_d1, "e4b": unit_e4b, "b1": unit_b1, "b4s": lambda: unit_b4("b4s"), "b1_indist": unit_b1_indist, "b2": unit_b2, "b3": unit_b3,
         "b4": unit_b4, "c": unit_c, "e": unit_e, "d": unit_d}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--unit", default="all")
    a = ap.parse_args(argv)
    names = list(UNITS) if a.unit == "all" else a.unit.split(",")
    report = {}
    rp = OUT / "t53_report.json"
    if rp.exists():
        report = json.loads(rp.read_text())
    for n in names:
        t = time.time()
        try:
            report[n] = UNITS[n]()
            print(f"{n}: ok ({time.time()-t:.0f}s)", flush=True)
        except Exception as ex:
            print(f"{n}: FAILED {type(ex).__name__}: {ex}", flush=True)
            report[n] = {"error": f"{type(ex).__name__}: {ex}"}
        C.atomic_json(OUT / f"t53_{n}.json", report[n])
    report["_meta"] = {"written": time.strftime("%Y-%m-%dT%H:%M:%S"),
                       "host": C.host_stall(), "units": names}
    C.atomic_json(rp, report)
    print(f"wrote {rp}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
