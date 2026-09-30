#!/usr/bin/env python3
"""
Task 53 figures. Every panel carries its ladder -- the pair-MLP null and the untrained
control in the same axes as the model -- because §47/§48's lesson is that a model panel
without its controls is not readable.

  python scripts/t53_figs.py
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                          # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
import t53_common as C                                                   # noqa: E402

OUT = C.OUT
FIG = OUT / "t53_figs"
LAD = ["transformer_seed0", "transformer_seed1", "transformer_seed2",
       "pairmlp_seed0", "untrained", "pinned_seed0"]
NICE = {"transformer_seed0": "model s0", "transformer_seed1": "model s1",
        "transformer_seed2": "model s2", "pairmlp_seed0": "pair-MLP null",
        "untrained": "untrained", "pinned_seed0": "pinned (method val.)"}
COL = {"transformer_seed0": "#1f77b4", "transformer_seed1": "#5599cc",
       "transformer_seed2": "#88bbdd", "pairmlp_seed0": "#d62728",
       "untrained": "#888888", "pinned_seed0": "#2ca02c"}


def J(name):
    p = OUT / f"t53_{name}.json"
    return json.loads(p.read_text()) if p.exists() else {}


def f1_ranking():
    b1 = J("b1")
    if not b1:
        return
    ks = [k for k in LAD if k in b1]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    ax = axes[0]
    for k in ks:
        od = OUT / "t53_b" / "b1" / k
        g = np.load(od / "_gradients.npz")
        A = np.abs(np.stack([np.load(f)["central"] for f in sorted(od.glob("ctx*.npz"))]))
        m = np.sort(A.mean(0))[::-1]
        ax.plot(np.arange(1, len(m) + 1), m / m[0], color=COL[k], label=NICE[k], lw=1.6)
    ax.set_xscale("log"); ax.set_xlabel("direction, ranked"); ax.set_yscale("log")
    ax.set_ylabel("mean |d log km / dt|, normalised to rank 1")
    ax.set_title("b1  sensitivity ranking\n316 directions, 96 contexts")
    ax.legend(fontsize=7); ax.grid(alpha=.3)

    ax = axes[1]
    w = 0.8 / max(1, len(ks))
    fams = ["pca", "rand", "diff"]
    for i, k in enumerate(ks):
        v = [b1[k]["by_family"].get(f, {}).get("mean", np.nan) /
             b1[k]["median_abs_central_all"] for f in fams]
        ax.bar(np.arange(3) + i * w, v, w, color=COL[k], label=NICE[k])
    ax.set_xticks(np.arange(3) + 0.4)
    ax.set_xticklabels(["PCA 1-20", "200 random", "real-pair\ndifferences"])
    ax.axhline(1, color="k", ls=":", lw=1)
    ax.set_ylabel("family mean / median over all directions")
    ax.set_title("b1  which family of directions the\ncomputation responds to")
    ax.legend(fontsize=7); ax.grid(alpha=.3, axis="y")

    ax = axes[2]
    for k in ks:
        al = [b1[k]["gradient_pc_alignment"][f"pca{i+1}"] for i in range(8)]
        ax.plot(np.arange(1, 9), al, "o-", color=COL[k], label=NICE[k], ms=4)
    ax.axhline(b1[ks[0]]["gradient_pc_alignment_null"], color="k", ls="--", lw=1,
               label="random-direction null")
    ax.set_xlabel("PC of the embedding table")
    ax.set_ylabel("|cos(local gradient, PC)|")
    ax.set_title("b1  PC1's position: is the computation\nblind to the table's top PC?")
    ax.legend(fontsize=7); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(FIG / "f1_b1_ranking.png", dpi=150)
    plt.close(fig)


def f2_consistency():
    b2 = J("b2")
    if not b2:
        return
    ks = [k for k in LAD if k in b2]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    x = np.arange(len(C.BAND_NAMES))
    for k in ks:
        v = [b2[k]["by_separation"].get(b, {}).get("abs_cos_mean", np.nan)
             for b in C.BAND_NAMES]
        ax.plot(x, v, "o-", color=COL[k], label=NICE[k], ms=4)
    ax.axhline(b2[ks[0]]["null"]["abs_cos_mean"], color="k", ls="--", lw=1,
               label="random 64-d pair null")
    ax.axhline(b2[ks[0]]["null"]["abs_cos_p99"], color="k", ls=":", lw=1, label="null p99")
    ax.set_xticks(x); ax.set_xticklabels(C.BAND_NAMES, rotation=30)
    ax.set_xlabel("geographic separation of the two cities (km)")
    ax.set_ylabel("|cos| between their local gradients")
    ax.set_ylim(0, 1.05)
    ax.set_title("b2  is the response basis SHARED across cities?")
    ax.legend(fontsize=7); ax.grid(alpha=.3)

    ax = axes[1]
    for i, k in enumerate(ks):
        cv = b2[k]["gradient_set"]["cum_var"]
        ax.plot(np.arange(1, len(cv) + 1), cv, "o-", color=COL[k], ms=4,
                label=f"{NICE[k]}  PR {b2[k]['gradient_set']['PR']:.2f}")
    ax.axhline(0.95, color="k", ls=":", lw=1)
    ax.set_xlabel("dimension of the gradient set")
    ax.set_ylabel("cumulative variance of the gradient directions")
    ax.set_title("b2  dimensionality of the response basis\n(table PR 7.17, dim_95 44)")
    ax.legend(fontsize=7); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(FIG / "f2_b2_consistency.png", dpi=150)
    plt.close(fig)


def f3_levelsets():
    for tag, title in (("b4", "+-3 RMS (mostly OUT of distribution)"),
                       ("b4s", "+-0.79 RMS (in distribution)")):
        subs = [k for k in LAD if (OUT / "t53_b" / tag / k / "_meta.json").exists()]
        if not subs:
            continue
        subs = subs[:4]
        fs = sorted((OUT / "t53_b" / tag / subs[0]).glob("win*.npz"))[:4]
        if not fs:
            continue
        fig, axes = plt.subplots(len(subs), len(fs),
                                 figsize=(3.0 * len(fs), 3.0 * len(subs)),
                                 squeeze=False)
        for r, s in enumerate(subs):
            for c, f0 in enumerate(fs):
                f = OUT / "t53_b" / tag / s / f0.name
                ax = axes[r][c]
                if not f.exists():
                    ax.axis("off"); continue
                z = np.load(f); Y = np.exp(z["y"]); ax_v = z["axis"]
                lv = np.percentile(Y, np.linspace(2, 98, 14))
                lv = np.unique(np.round(lv, 3))
                cs = ax.contour(ax_v, ax_v, Y.T, levels=lv, linewidths=0.8,
                                cmap="viridis")
                ax.plot(0, 0, "r+", ms=9, mew=1.6)
                if z["in_dist"].any():
                    ax.contour(ax_v, ax_v, z["in_dist"].T.astype(float), levels=[0.5],
                               colors="k", linewidths=1.0, linestyles="--")
                ax.set_title(f"{NICE[s]}  win {f.stem[3:]}\n"
                             f"{Y.min():.0f}-{Y.max():.0f} km", fontsize=7)
                ax.tick_params(labelsize=6)
        fig.suptitle(f"b4  level sets of predicted distance on a 2-D slice, {title}\n"
                     "dashed = boundary of the in-distribution region; "
                     "+ = the real row", fontsize=10)
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        fig.savefig(FIG / f"f3_{tag}_levelsets.png", dpi=140)
        plt.close(fig)


def f4_b3():
    b3 = J("b3")
    if not b3:
        return
    ks = [k for k in LAD if k in b3]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for k in ks:
        d = b3[k]["by_displacement"]
        kk = sorted(d, key=lambda z: int(z))
        x = np.array([int(z) / 1000.0 for z in kk])
        axes[0].plot(x, [d[z]["best_r_mean"] for z in kk], "o-",
                     color=COL[k], ms=3, label=NICE[k])
        axes[0].plot(x, [d[z]["r_at_source_mean"] for z in kk], "--",
                     color=COL[k], lw=1, alpha=.6)
        km = [d[z]["median_km_of_best_from_source"] for z in kk]
        axes[1].plot(x, [np.nan if v is None else v for v in km], "o-",
                     color=COL[k], ms=3, label=NICE[k])
    axes[0].set_xlabel("source displacement (units of the table's row-norm RMS)")
    axes[0].set_ylabel("correlation of the 249-destination profile")
    axes[0].set_title("b3  does ONE relocation explain ALL the distances?\n"
                      "solid = best explaining real city; dashed = the original source")
    axes[1].set_xlabel("source displacement (RMS)")
    axes[1].set_ylabel("true travel km from the original source")
    axes[1].set_title("b3  where the implied location moves to")
    for a in axes:
        a.legend(fontsize=7); a.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(FIG / "f4_b3_coherence.png", dpi=150)
    plt.close(fig)


def f5_c():
    c = J("c")
    if not c:
        return
    ks = [k for k in LAD if k in c]
    cats = list(c[ks[0]]["by_category"])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    ax = axes[0]
    w = 0.8 / max(1, len(ks))
    for i, k in enumerate(ks):
        v = [c[k]["by_category"][x]["alpha1_rho_j"][0] or np.nan for x in cats]
        ax.bar(np.arange(len(cats)) + i * w, v, w, color=COL[k], label=NICE[k])
    ax.set_xticks(np.arange(len(cats)) + 0.4)
    ax.set_xticklabels([x.replace("_", "\n") for x in cats], fontsize=7)
    ax.set_ylabel(r"Spearman(prediction, j's true profile) after $E_i \leftarrow E_j$")
    ax.set_title("c1/c2  does the prediction follow j's geography?")
    ax.legend(fontsize=7); ax.grid(alpha=.3, axis="y"); ax.axhline(0, color="k", lw=.8)
    ax = axes[1]
    al = [0, .25, .5, .75, 1.0]
    for k in ks:
        ax.plot(al, c[k]["interpolation"]["mean_curve_gc_rho_i"], "o--", color=COL[k],
                ms=4, alpha=.6)
        ax.plot(al, c[k]["interpolation"]["mean_curve_gc_rho_j"], "o-", color=COL[k],
                ms=4, label=NICE[k])
    ax.set_xlabel(r"$\alpha$ in $\alpha E_j + (1-\alpha) E_i$")
    ax.set_ylabel("Spearman vs great-circle profile")
    ax.set_title("c3  interpolation: smooth traverse or a jump?\n"
                 "solid = toward j, dashed = away from i")
    ax.legend(fontsize=7); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(FIG / "f5_c_substitution.png", dpi=150)
    plt.close(fig)


def f6_e():
    e = J("e")
    if not e:
        return
    ks = [k for k in LAD if k in e]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    ax = axes[0]
    dims = [2, 3, 4, 6, 10, 20]
    for k in ks:
        v = [e[k]["e2_resid_var"]["pred"][str(d)] for d in dims]
        ax.plot(dims, v, "o-", color=COL[k], ms=4, label=NICE[k])
    ax.plot(dims, [e[ks[0]]["e2_resid_var"]["true"][str(d)] for d in dims], "k^--",
            ms=5, label="TRUE travel matrix (ceiling)")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("MDS output dimension"); ax.set_ylabel("residual variance")
    ax.set_title("e2  intrinsic dimension of the model's OWN space\n(3 is not assumed)")
    ax.legend(fontsize=7); ax.grid(alpha=.3)

    ax = axes[1]
    keys = ["disp_pred_vs_truetravel", "disp_pred_vs_globe", "disp_truetravel_vs_globe"]
    w = 0.8 / max(1, len(ks))
    for i, k in enumerate(ks):
        v = [(e[k]["e3"].get(x) or {}).get("mean", np.nan) for x in keys]
        sd = [(e[k]["e3"].get(x) or {}).get("sd", 0) for x in keys]
        ax.bar(np.arange(3) + i * w, v, w, yerr=sd, color=COL[k], label=NICE[k],
               error_kw=dict(lw=.8))
    ax.set_xticks(np.arange(3) + 0.4)
    ax.set_xticklabels(["predicted vs\nTRUE TRAVEL", "predicted vs\nglobe",
                        "true travel vs\nglobe"], fontsize=7)
    ax.set_ylabel("Procrustes disparity (0 = same shape)")
    ax.set_title("e3  behavioural reconstruction\n(§12 read 0.105 at V=2,092)")
    ax.legend(fontsize=7); ax.grid(alpha=.3, axis="y")

    ax = axes[2]
    x = np.arange(len(C.BAND_NAMES))
    for k in ks:
        v = [e[k]["a2_triangle"]["by_band"][b]["rate_mean"] for b in C.BAND_NAMES]
        ax.plot(x, v, "o-", color=COL[k], ms=4, label=NICE[k])
    ax.axvline(np.interp(604, [50, 200, 450, 900, 2100, 6000], x), color="k", ls="--",
               lw=1, label="604 km coherence length (§41b)")
    ax.set_xticks(x); ax.set_xticklabels(C.BAND_NAMES, rotation=30)
    ax.set_xlabel("true travel distance band (km)")
    ax.set_ylabel("triangle-inequality violation rate")
    ax.set_title("a2  do violations cluster past 604 km?")
    ax.legend(fontsize=7); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(FIG / "f6_e_behaviour.png", dpi=150)
    plt.close(fig)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    for fn in (f1_ranking, f2_consistency, f3_levelsets, f4_b3, f5_c, f6_e):
        try:
            fn(); print(f"{fn.__name__}: ok", flush=True)
        except Exception as ex:
            print(f"{fn.__name__}: FAILED {type(ex).__name__}: {ex}", flush=True)
    print(sorted(p.name for p in FIG.glob("*.png")))


if __name__ == "__main__":
    main()
