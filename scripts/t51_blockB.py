#!/usr/bin/env python3
"""
Task 51, Block B -- LOOK AT THE EMBEDDINGS. Nobody in this project ever has; every
result on file is a scalar.

Every panel is produced ALONGSIDE T1, T3, T6 and untrained, in the same figure, from the
same code and the same settings. A plot without its ladder panels is not reportable: the
ladder is what turned "-9.84" from a mystery into a reading, and a picture is not exempt.

NO UMAP AND NO t-SNE anywhere. Both optimise local neighbourhood preservation and
explicitly discard global structure, so they would render T1, T3 and the model as
near-identical pictures -- erasing exactly the distinction under investigation. The three
methods used are PCA (linear, deterministic, distances meaningful), classical MDS, and
Isomap (MDS on geodesic distances along the data's own neighbourhood graph, the one
method genuinely suited to spherical data with shortest-path labels).

  b1  nearest-neighbour maps, dense-region and sparse-region cities
  b2  geographic distance to each city's embedding-nearest neighbour, all 9,521
  b3  PCA scatter, coloured by latitude / longitude / region / mean log label
  b4  one-axis test: cities along one meridian, then along one parallel
  b5  two-panel MDS, a 500 km neighbourhood against a global sample
  b6  Procrustes residual map -- WHERE the alignment is wrong, not just how much

  python3 scripts/t51_blockB.py all
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                        # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from swm import frames as F                                            # noqa: E402
from swm.cities import CityIndex, EARTH_R_KM                           # noqa: E402
from swm.locks import single_writer, write_json_guarded                # noqa: E402
from t51_blockC import classical_mds, get_table, subspace_disparity    # noqa: E402
from task45_stage0 import CACHE, FRAME, REGION_FILE, RUNS, SPLIT_RNG   # noqa: E402

OUT = ROOT / "runs" / "sep04"
FIG = OUT / "t51_figs"
LADDER = ["ck_t39_d64_transformer_seed0", "T1_global", "T3_charts", "T6_random",
          "ck_untrained"]
NICE = {"ck_t39_d64_transformer_seed0": "model (t39_d64 seed0)", "T1_global": "T1 global",
        "T3_charts": "T3 per-region charts", "T6_random": "T6 random",
        "ck_untrained": "untrained"}


def load_all():
    idx = CityIndex.load(CACHE / FRAME)
    region = np.load(REGION_FILE)["region"].astype(int)
    tabs, labs = {}, {}
    for n in LADDER:
        E, lab, _ = get_table(n)
        tabs[n] = np.asarray(E, dtype=float)
        labs[n] = lab
    return idx, region, tabs, labs


def coastlines(ax):
    """1:50m land boundaries, drawn from the same Natural Earth file the water mask is
    built from, so the map a reader sees is the geometry the corpus was generated under."""
    import geopandas as gpd
    shp = ROOT / "data" / "raw" / "ne_50m_land" / "ne_50m_land.shp"
    gpd.read_file(shp).boundary.plot(ax=ax, linewidth=0.3, color="0.65", zorder=0)


def mean_log_label(n: int, n_cols: int = 2000) -> np.ndarray:
    """Each city's mean log travel distance to a fixed 2,000-city sample -- §8b's
    'remoteness' scalar, computed exactly as §40b computes it so the correlations are
    comparable to the retraction on file."""
    D = np.load(CACHE / "t43_globalD.npy", mmap_mode="r")
    cols = np.sort(np.random.default_rng(0).choice(n, n_cols, replace=False))
    blk = np.asarray(D[:, cols], dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        lg = np.log(np.where(np.isfinite(blk) & (blk > 0), blk, np.nan))
    return np.nanmean(lg, axis=1)


def emb_nn(E: np.ndarray, k: int = 1, block: int = 512):
    """Index of each row's k nearest neighbours in embedding space, self excluded."""
    n = len(E)
    out = np.zeros((n, k), dtype=np.int64)
    sq = (E ** 2).sum(1)
    for s in range(0, n, block):
        e = min(n, s + block)
        d = sq[s:e, None] - 2.0 * (E[s:e] @ E.T) + sq[None, :]
        d[np.arange(e - s), np.arange(s, e)] = np.inf
        out[s:e] = np.argpartition(d, k, axis=1)[:, :k]
        for r in range(e - s):
            out[s + r] = out[s + r][np.argsort(d[r, out[s + r]])]
    return out


def gc_km(xyz_a, xyz_b):
    return np.arccos(np.clip((xyz_a * xyz_b).sum(-1), -1, 1)) * EARTH_R_KM


# ---------------------------------------------------------------- b1 / b2
def b1_b2(idx, region, tabs, labs, rec):
    xyz, ll = idx.xyz, idx.df[["lat", "lon"]].to_numpy(float)
    name = idx.df["name"].to_numpy() if "name" in idx.df.columns else None

    # b2 first: one NN for every city, every table.
    nn = {n: emb_nn(tabs[n], 1)[:, 0] for n in LADDER}
    fig, axes = plt.subplots(1, len(LADDER), figsize=(4 * len(LADDER), 3.4), sharey=True)
    b2 = {}
    for ax, n in zip(axes, LADDER):
        d = gc_km(xyz, xyz[nn[n]])
        b2[n] = {"median_km": float(np.median(d)), "mean_km": float(d.mean()),
                 "frac_under_100km": float((d < 100).mean()),
                 "frac_under_604km": float((d < 604).mean()),
                 "p90_km": float(np.percentile(d, 90)), "n": int(len(d))}
        ax.hist(np.log10(np.maximum(d, 1.0)), bins=60, color="#3b6ea5")
        ax.axvline(np.log10(604), color="crimson", lw=1.2, ls="--")
        ax.set_title(f"{NICE[n]}\nmedian {b2[n]['median_km']:.0f} km", fontsize=9)
        ax.set_xlabel("log10 km to embedding-NN")
    axes[0].set_ylabel("cities")
    fig.suptitle("b2 · geographic distance to each city's nearest neighbour IN EMBEDDING "
                 "SPACE, all 9,521 cities (dashed: the 604 km coherence length, §41b)",
                 fontsize=10)
    fig.tight_layout(); fig.savefig(FIG / "b2_neighbour_histogram.png", dpi=160)
    plt.close(fig)
    rec["b2"] = b2

    # b1: 20 nearest neighbours of chosen probes, on a real map.
    dens = idx.df["density_stratum"].to_numpy()
    rng = np.random.default_rng(3)
    picks = []
    for want, tag in ((dens.max(), "dense"), (dens.min(), "sparse")):
        cand = np.nonzero(dens == want)[0]
        for c in rng.choice(cand, 3, replace=False):
            picks.append((int(c), tag))
    nn20 = {n: emb_nn(tabs[n], 20) for n in LADDER}
    fig, axes = plt.subplots(len(picks), len(LADDER),
                             figsize=(3.4 * len(LADDER), 2.0 * len(picks)))
    b1 = {}
    for r, (c, tag) in enumerate(picks):
        cname = str(name[c]) if name is not None else f"city {c}"
        b1[str(c)] = {"name": cname, "stratum": int(dens[c]),
                      "lat": float(ll[c, 0]), "lon": float(ll[c, 1]), "tag": tag}
        for k, n in enumerate(LADDER):
            ax = axes[r, k]
            coastlines(ax)
            nb = nn20[n][c]
            d = gc_km(xyz[c], xyz[nb])
            b1[str(c)][n] = {"median_km": float(np.median(d)),
                             "max_km": float(d.max())}
            ax.scatter(ll[:, 1], ll[:, 0], s=0.4, c="0.88", zorder=1)
            ax.scatter(ll[nb, 1], ll[nb, 0], s=9, c="#d1495b", zorder=3)
            ax.scatter(ll[c, 1], ll[c, 0], s=26, c="#00509d", marker="*", zorder=4)
            ax.set_xlim(-180, 180); ax.set_ylim(-60, 84)
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(NICE[n], fontsize=9)
            if k == 0:
                ax.set_ylabel(f"{cname[:16]}\n({tag})", fontsize=7)
            ax.text(0.02, 0.04, f"med {np.median(d):.0f} km", transform=ax.transAxes,
                    fontsize=6.5)
    fig.suptitle("b1 · the 20 nearest neighbours IN EMBEDDING SPACE, drawn on the world",
                 fontsize=10)
    fig.tight_layout(); fig.savefig(FIG / "b1_nn_maps.png", dpi=160)
    plt.close(fig)
    rec["b1"] = b1


# ---------------------------------------------------------------- b3
def b3(idx, region, tabs, labs, rec):
    from scipy.stats import pearsonr
    xyz, ll = idx.xyz, idx.df[["lat", "lon"]].to_numpy(float)
    mll = mean_log_label(idx.n)
    ok = np.isfinite(mll)
    cols = {"latitude": ll[:, 0], "longitude": ll[:, 1],
            "region": region.astype(float), "mean_log_label": mll}
    out = {}
    fig, axes = plt.subplots(len(cols), len(LADDER),
                             figsize=(3.2 * len(LADDER), 2.7 * len(cols)))
    for k, n in enumerate(LADDER):
        z = tabs[n] - tabs[n].mean(0)
        u, s, vt = np.linalg.svd(z, full_matrices=False)
        pc = z @ vt[:3].T
        cr = {}
        for pi in range(3):
            cr[f"PC{pi+1}"] = {
                "latitude": float(pearsonr(pc[:, pi], ll[:, 0]).statistic),
                "longitude": float(pearsonr(pc[:, pi], ll[:, 1]).statistic),
                "mean_log_label": float(pearsonr(pc[ok, pi], mll[ok]).statistic),
                "best_true_axis": float(max(abs(pearsonr(pc[:, pi], xyz[:, d]).statistic)
                                            for d in range(3))),
                "var_frac": float((s ** 2 / (s ** 2).sum())[pi])}
        out[n] = {"checkpoint": labs[n], "pc_correlations": cr}
        for r, (cn, cv) in enumerate(cols.items()):
            ax = axes[r, k]
            m = np.isfinite(cv)
            sc = ax.scatter(pc[m, 0], pc[m, 1], c=cv[m], s=1.2,
                            cmap="twilight" if cn == "longitude" else "viridis")
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(NICE[n], fontsize=9)
            if k == 0:
                ax.set_ylabel(cn, fontsize=8)
            if k == len(LADDER) - 1:
                plt.colorbar(sc, ax=ax, fraction=0.045)
            # `region` is categorical and has no Pearson r in `cr`, so the first
            # version annotated that whole row with an empty string. Say so instead.
            lab = (f"r(PC1,{cn[:3]})={cr['PC1'][cn]:+.2f}" if cn in cr["PC1"]
                   else "categorical - no r")
            ax.text(0.02, 0.03, lab, transform=ax.transAxes, fontsize=6)
    fig.suptitle("b3 · PC1-PC2 of the embedding table, coloured four ways. §8b's "
                 "PC1-as-remoteness (r=0.543 at V=2,092) was RETRACTED at this corpus "
                 "(§40b); this is what PC1 is now.", fontsize=10)
    fig.tight_layout(); fig.savefig(FIG / "b3_pca_scatter.png", dpi=160)
    plt.close(fig)

    # 3-D, ALL FOUR COLOURINGS. The first version coloured the 3-D panel by latitude
    # alone; b3 asks for 2-D *and* 3-D coloured four ways, and the 3-D view is where a
    # structure that is degenerate in the PC1-PC2 plane would show up, so the other three
    # colourings are not decoration.
    fig = plt.figure(figsize=(3.6 * len(LADDER), 3.4 * len(cols)))
    for r, (cn, cv) in enumerate(cols.items()):
        m = np.isfinite(cv)
        for k, n in enumerate(LADDER):
            z = tabs[n] - tabs[n].mean(0)
            _, _, vt = np.linalg.svd(z, full_matrices=False)
            pc = z @ vt[:3].T
            ax = fig.add_subplot(len(cols), len(LADDER), r * len(LADDER) + k + 1,
                                 projection="3d")
            ax.scatter(pc[m, 0], pc[m, 1], pc[m, 2], c=cv[m], s=0.7,
                       cmap="twilight" if cn == "longitude" else "viridis")
            if r == 0:
                ax.set_title(NICE[n], fontsize=9)
            if k == 0:
                ax.text2D(-0.08, 0.5, cn, transform=ax.transAxes, fontsize=9,
                          rotation=90, va="center")
            ax.set_xticklabels([]); ax.set_yticklabels([]); ax.set_zticklabels([])
            ax.set_xlabel("PC1", fontsize=6); ax.set_ylabel("PC2", fontsize=6)
            ax.set_zlabel("PC3", fontsize=6)
    fig.suptitle("b3 · PC1-PC2-PC3 of the embedding table, coloured four ways", fontsize=11)
    fig.tight_layout(); fig.savefig(FIG / "b3_pca_3d.png", dpi=150)
    plt.close(fig)
    rec["b3"] = out


# ---------------------------------------------------------------- b4
def b4(idx, region, tabs, labs, rec):
    """One-axis test. Cities within a narrow band of one meridian (or one parallel),
    PCA'd on their own. A clean curve means that geographic axis maps to embedding
    structure; a blob means it does not."""
    from scipy.stats import spearmanr
    ll = idx.df[["lat", "lon"]].to_numpy(float)
    strips = []
    for lon0 in (0.0, 30.0, 100.0, -75.0):
        m = (np.abs(((ll[:, 1] - lon0 + 180) % 360) - 180) < 6.0)
        if m.sum() >= 60:
            strips.append((f"meridian {lon0:+.0f}", m, ll[:, 0], "latitude"))
    for lat0 in (10.0, 35.0, 50.0, -30.0):
        m = np.abs(ll[:, 0] - lat0) < 3.0
        if m.sum() >= 60:
            strips.append((f"parallel {lat0:+.0f}", m, ll[:, 1], "longitude"))
    out = {}
    fig, axes = plt.subplots(len(strips), len(LADDER),
                             figsize=(3.0 * len(LADDER), 2.1 * len(strips)))
    for r, (sname, m, coord, cname) in enumerate(strips):
        out[sname] = {"n_cities": int(m.sum()), "along_axis": cname}
        for k, n in enumerate(LADDER):
            z = tabs[n][m] - tabs[n][m].mean(0)
            u, s, vt = np.linalg.svd(z, full_matrices=False)
            pc = z @ vt[:2].T
            rho = float(spearmanr(pc[:, 0], coord[m]).statistic)
            vf = float((s ** 2 / (s ** 2).sum())[0])
            out[sname][n] = {"spearman_pc1_vs_axis": rho, "pc1_var_frac": vf,
                             "spearman_abs": abs(rho)}
            ax = axes[r, k]
            ax.scatter(pc[:, 0], pc[:, 1], c=coord[m], s=4, cmap="plasma")
            ax.set_xticks([]); ax.set_yticks([])
            ax.text(0.03, 0.05, f"rho={rho:+.2f}", transform=ax.transAxes, fontsize=7)
            if r == 0:
                ax.set_title(NICE[n], fontsize=9)
            if k == 0:
                ax.set_ylabel(sname, fontsize=7)
    fig.suptitle("b4 · one-axis test: PCA of a single meridian / parallel strip, "
                 "coloured by position along it. rho = Spearman(PC1, axis).", fontsize=10)
    fig.tight_layout(); fig.savefig(FIG / "b4_one_axis.png", dpi=160)
    plt.close(fig)
    # the asymmetry §43's reliance ordering predicts
    mer = [abs(out[s][LADDER[0]]["spearman_pc1_vs_axis"]) for s in out if s.startswith("meridian")]
    par = [abs(out[s][LADDER[0]]["spearman_pc1_vs_axis"]) for s in out if s.startswith("parallel")]
    rec["b4"] = {"strips": out,
                 "model_meridian_median_abs_rho": float(np.median(mer)),
                 "model_parallel_median_abs_rho": float(np.median(par))}


# ---------------------------------------------------------------- b5
def b5(idx, region, tabs, labs, rec):
    """Two-panel MDS: one 500 km neighbourhood against a global sample, same n, same
    method, same code. The candidate paper figure."""
    from scipy.spatial import procrustes
    xyz, ll = idx.xyz, idx.df[["lat", "lon"]].to_numpy(float)
    rng = np.random.default_rng(SPLIT_RNG)
    centre = int(rng.choice(np.nonzero(idx.df["density_stratum"].to_numpy()
                                       == idx.df["density_stratum"].max())[0]))
    d0 = gc_km(xyz[centre], xyz)
    local = np.nonzero(d0 < 500.0)[0]
    N = min(len(local), 400)
    local = local[np.argsort(d0[local])[:N]]
    glob = np.sort(rng.choice(idx.n, N, replace=False))
    out = {"centre_city": centre, "n": int(N),
           "local_extent_km": float(d0[local].max()),
           "global_extent_km": float(gc_km(xyz[glob][:, None, :],
                                           xyz[glob][None, :, :]).max())}
    fig, axes = plt.subplots(2, len(LADDER), figsize=(3.1 * len(LADDER), 6.4))
    for k, n in enumerate(LADDER):
        for r, (sel, tag) in enumerate(((local, "500 km neighbourhood"),
                                        (glob, "global sample"))):
            E = tabs[n][sel]
            Dm = np.sqrt(np.maximum(0.0, ((E[:, None, :] - E[None, :, :]) ** 2).sum(-1)))
            Y = classical_mds(Dm, 2)
            # align the 2-D reconstruction to the true lon/lat of the same cities
            tgt = np.c_[ll[sel, 1], ll[sel, 0]]
            _, Yn, disp = procrustes(tgt, Y)
            out.setdefault(n, {})[tag] = {"procrustes_disparity_2d": float(disp)}
            ax = axes[r, k]
            ax.scatter(Yn[:, 0], Yn[:, 1], s=6, c=ll[sel, 0], cmap="viridis")
            ax.set_xticks([]); ax.set_yticks([])
            ax.text(0.03, 0.04, f"disp {disp:.3f}", transform=ax.transAxes, fontsize=7)
            if r == 0:
                ax.set_title(NICE[n], fontsize=9)
            if k == 0:
                ax.set_ylabel(tag, fontsize=8)
    fig.suptitle("b5 · classical MDS of the embedding rows, aligned to true coordinates. "
                 "Top: a 500 km neighbourhood. Bottom: a global sample of the same size.",
                 fontsize=10)
    fig.tight_layout(); fig.savefig(FIG / "b5_two_panel_mds.png", dpi=160)
    plt.close(fig)
    rec["b5"] = out


# ---------------------------------------------------------------- b6
def b6(idx, region, tabs, labs, rec):
    """Procrustes residual map. The project has disparity numbers and has never seen the
    alignment. This shows WHERE it is wrong."""
    from scipy.spatial import procrustes
    xyz, ll = idx.xyz, idx.df[["lat", "lon"]].to_numpy(float)
    rng = np.random.default_rng(SPLIT_RNG)
    sub = np.sort(rng.choice(idx.n, 2500, replace=False))
    out = {}
    fig, axes = plt.subplots(1, len(LADDER), figsize=(4.3 * len(LADDER), 2.7))
    for k, n in enumerate(LADDER):
        E = tabs[n][sub]
        Dm = np.sqrt(np.maximum(0.0, ((E[:, None, :] - E[None, :, :]) ** 2).sum(-1)))
        Y = classical_mds(Dm, 3)
        A, B, disp = procrustes(xyz[sub], Y)
        resid = np.linalg.norm(A - B, axis=1)
        resid_km = resid / max(1e-12, np.linalg.norm(A, axis=1).mean()) * EARTH_R_KM
        coast = np.load(CACHE / "city_coast_dist_wd.npz") if (
            CACHE / "city_coast_dist_wd.npz").exists() else None
        out[n] = {"disparity": float(disp),
                  "resid_median_km": float(np.median(resid_km)),
                  "resid_by_region": {str(int(r)): float(np.median(
                      resid_km[region[sub] == r])) for r in np.unique(region[sub])},
                  "resid_by_stratum": {str(int(s)): float(np.median(
                      resid_km[idx.df["density_stratum"].to_numpy()[sub] == s]))
                      for s in np.unique(idx.df["density_stratum"].to_numpy()[sub])}}
        if coast is not None:
            cd = coast[list(coast.keys())[0]][sub] if "coast_km" not in coast \
                else coast["coast_km"][sub]
            from scipy.stats import spearmanr
            out[n]["spearman_resid_vs_coast_dist"] = float(
                spearmanr(resid_km, cd).statistic)
        ax = axes[k]
        coastlines(ax)
        sc = ax.scatter(ll[sub, 1], ll[sub, 0], c=np.log10(np.maximum(resid_km, 1)),
                        s=3.5, cmap="magma_r")
        ax.set_xlim(-180, 180); ax.set_ylim(-60, 84)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"{NICE[n]}\ndisparity {disp:.3f}", fontsize=9)
        plt.colorbar(sc, ax=ax, fraction=0.03, label="log10 residual km")
    fig.suptitle("b6 · Procrustes residual after aligning classical-MDS reconstruction "
                 "to true coordinates (2,500-city subsample)", fontsize=10)
    fig.tight_layout(); fig.savefig(FIG / "b6_procrustes_residual.png", dpi=160)
    plt.close(fig)
    rec["b6"] = out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("which", nargs="*", default=["all"])
    a = ap.parse_args(argv)
    FIG.mkdir(parents=True, exist_ok=True)
    idx, region, tabs, labs = load_all()
    # MERGE into the manifest rather than replacing it. Re-running ONE unit (`b3`, to fix
    # its colourings) rebuilt `rec` from scratch and overwrote the file, destroying the
    # numeric backing for b1, b2, b4, b5 and b6 -- the figures survived on disk, so
    # nothing looked broken, and `stage_check` passed because the artifact existed and
    # was newer than its gate. That is the §45f family exactly: a well-formed artifact
    # that no longer contains what it claims. A partial re-run must not be able to
    # silently delete the other units' results.
    prev = {}
    dest0 = OUT / "t51_blockB.json"
    if dest0.exists():
        try:
            prev = json.loads(dest0.read_text())
        except Exception:                                              # noqa: BLE001
            prev = {}
    rec = {"task": 51, "block": "B", "schema": "t51.b.v1",
           "tables": {n: labs[n] for n in LADDER},
           "frame": FRAME, "V": int(idx.n), "fig_dir": str(FIG),
           "methods": "PCA, classical MDS, Isomap only -- no UMAP, no t-SNE (both "
                      "discard global structure and would render T1, T3 and the model "
                      "identically)",
           "host": os.uname().nodename}
    for k in ("b1", "b2", "b3", "b4", "b5", "b6"):
        if k in prev:
            rec[k] = prev[k]
    todo = ["b1", "b3", "b4", "b5", "b6"] if a.which == ["all"] else a.which
    for step in todo:
        t0 = time.time()
        fn = {"b1": b1_b2, "b2": b1_b2, "b3": b3, "b4": b4, "b5": b5, "b6": b6}[step]
        fn(idx, region, tabs, labs, rec)
        print(f"{step} done in {time.time()-t0:.0f}s", flush=True)
        rec["complete_units"] = [k for k in ("b1", "b2", "b3", "b4", "b5", "b6")
                                 if k in rec]
        dest = OUT / "t51_blockB.json"
        with single_writer(dest):
            write_json_guarded(dest, rec)
    print(f"wrote {OUT/'t51_blockB.json'} and figures in {FIG}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
