#!/usr/bin/env python3
"""
§7.3 -- behavioural reconstruction. Is the model's OUTPUT geometry-consistent?

  python3 scripts/behavioural_recon.py --tag main2k --run full --seed 0

The probes ask what a representation contains. This asks what the model *does*, and it
needs no labels at all, so it cannot fail for a parameterization reason.

Take one fixed subset. Tag each city as the source in turn and read off the model's
predicted distance to every other city. That yields a full predicted distance matrix
built entirely from the model's behaviour. Then ask three things of it:

  * **Reconstruction.** MDS the predicted matrix, and Procrustes it against MDS of the
    TRUE TRAVEL matrix -- not against real coordinates. Travel distances are distorted
    by detours, so even a perfect predictor reconstructs the *travel* geometry, not the
    globe; aligning to real coordinates would charge the model for a distortion the task
    itself contains. The true-travel reconstruction is the correct ceiling.
  * **Triangle violations.** d(i,k) > d(i,j) + d(j,k) is impossible for shortest paths
    on a graph. Every violation is the model contradicting itself.
  * **Symmetry.** d(i,j) and d(j,i) come from two independent forward passes with a
    different token tagged. The true graph is undirected, so any disagreement is
    inconsistency the model has no excuse for.

The last two are label-free self-consistency checks: a lookup table with no coherent
underlying geometry can score well on average error and still fail them.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

from swm.cities import load_for_corpus  # noqa: E402
from swm.dataset import load_corpus  # noqa: E402
from swm.geo import WaterMask, WetCache  # noqa: E402
from swm.graph import EdgeRules, build_subset_graph, shortest_paths  # noqa: E402
from swm.recover import keep_component  # noqa: E402
from swm.model import ModelConfig, SetTransformer  # noqa: E402

EXAMPLES = ROOT / "data" / "examples"
CACHE = ROOT / "data" / "cache"
RUNS = ROOT / "runs"


@torch.no_grad()
def predicted_matrix(model, city_ids, y_mean, y_std, device) -> np.ndarray:
    """[n, n] predicted travel km, row = source. Diagonal nan."""
    n = len(city_ids)
    ids = torch.from_numpy(np.tile(city_ids.astype(np.int64), (n, 1))).to(device)
    pad = torch.ones_like(ids, dtype=torch.bool)
    src = torch.zeros_like(pad)
    src[torch.arange(n), torch.arange(n)] = True
    out = model(ids, src, pad).float().cpu().numpy() * y_std + y_mean
    D = np.exp(out)
    np.fill_diagonal(D, np.nan)
    return D


def true_travel_matrix(g) -> np.ndarray:
    n = g.n
    D = np.full((n, n), np.inf)
    for s in range(n):
        D[s] = shortest_paths(g, s)[0]
    np.fill_diagonal(D, np.nan)
    return D


def triangle_violation_rate(D: np.ndarray, tol: float = 1e-6):
    """Fraction of ordered triples with d(i,k) > d(i,j) + d(j,k), and the median relative
    excess among violators."""
    n = len(D)
    M = np.where(np.isfinite(D), D, np.nan)
    viol = 0
    total = 0
    excess = []
    for j in range(n):
        s = M[:, j][:, None] + M[j, :][None, :]        # d(i,j) + d(j,k)
        ok = np.isfinite(s) & np.isfinite(M)
        np.fill_diagonal(ok, False)
        ok[:, j] = False
        ok[j, :] = False
        v = ok & (M > s * (1 + tol))
        viol += int(v.sum())
        total += int(ok.sum())
        if v.any():
            excess.append(((M[v] - s[v]) / s[v]))
    med = float(np.median(np.concatenate(excess))) if excess else 0.0
    return (viol / total if total else float("nan")), med, total


def symmetry_stats(D: np.ndarray):
    iu, ju = np.triu_indices(len(D), 1)
    a, b = D[iu, ju], D[ju, iu]
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    rel = np.abs(a - b) / np.maximum(1e-9, 0.5 * (a + b))
    return float(np.median(rel)), float(np.percentile(rel, 90)), int(ok.sum())


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tag", default="main2k")
    p.add_argument("--run", default="full")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--subsets", type=int, default=40)
    p.add_argument("--device", default="cuda")
    args = p.parse_args(argv)

    device = args.device if torch.cuda.is_available() else "cpu"
    corpus = load_corpus(EXAMPLES / args.tag)
    idx = load_for_corpus(corpus.meta, CACHE)
    latlon = idx.df[["lat", "lon"]].to_numpy(dtype=np.float64)

    rd = RUNS / f"{args.tag}_{args.run}_seed{args.seed}"
    ck = torch.load(rd / "ckpt_final.pt", map_location=device, weights_only=False)
    model = SetTransformer(ModelConfig(**ck["config"])).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    cfg = json.loads((rd / "config.json").read_text())
    y_mean, y_std = cfg["y_mean"], cfg["y_std"]

    rules = EdgeRules.from_meta(corpus.meta["edge_rules"])
    water = WaterMask.load_or_build(ROOT / "data" / "raw", CACHE,
                                    corpus.meta["water_resolution"])
    res = corpus.meta["water_resolution"]
    cands = sorted(CACHE.glob(f"wet_{res}*.sqlite"))
    if not cands:
        raise SystemExit(f"no wet cache matching wet_{res}*.sqlite in {CACHE}")
    print(f"wet cache: {cands[0].name}")
    wet = WetCache(cands[0], water, latlon[:, 0], latlon[:, 1])

    from sklearn.manifold import MDS
    from scipy.spatial import procrustes

    rng = np.random.default_rng(0)
    ex = rng.choice(corpus.n_examples, args.subsets * 4, replace=False)
    rows = []
    done = 0
    for ei in ex:
        if done >= args.subsets:
            break
        ids = corpus.city_ids[ei]
        ids = ids[ids >= 0].astype(np.int64)
        g = build_subset_graph(ids, latlon[ids], lambda a, b: wet.get(a, b)[1:], rules)
        T = true_travel_matrix(g)
        finite = np.isfinite(T)
        np.fill_diagonal(finite, False)
        # min_reach_frac is only 0.5, so most subsets are genuinely fragmented and a
        # "matrix is near-complete" filter throws nearly all of them away. Reconstruct
        # the largest connected component instead -- distances between components are
        # undefined, not merely missing, so no reconstruction of them is possible.
        comp = keep_component(finite)
        if len(comp) < 15:
            continue
        P = predicted_matrix(model, ids, y_mean, y_std, device)

        # symmetrize for reconstruction only; the asymmetry itself is reported separately
        Ps = 0.5 * (P + P.T)
        Ts = 0.5 * (T + T.T)
        Pk = Ps[np.ix_(comp, comp)].copy()
        Tk = Ts[np.ix_(comp, comp)].copy()
        off = ~np.eye(len(Tk), dtype=bool)      # both diagonals are nan by construction
        if not (np.isfinite(Pk[off]).all() and np.isfinite(Tk[off]).all()):
            continue
        keep = comp
        np.fill_diagonal(Pk, 0.0)
        np.fill_diagonal(Tk, 0.0)

        mds = lambda D: MDS(n_components=3, dissimilarity="precomputed",
                            random_state=0, n_init=2, max_iter=300,
                            normalized_stress=False).fit_transform(D)
        Yp, Yt = mds(Pk), mds(Tk)
        _, _, disp_true = procrustes(Yt, Yp)
        _, _, disp_geo = procrustes(idx.xyz[ids[keep]], Yp)
        _, _, disp_ceil = procrustes(idx.xyz[ids[keep]], Yt)

        tv_p, ex_p, _ = triangle_violation_rate(P)
        tv_t, _, _ = triangle_violation_rate(T)
        sm, s90, _ = symmetry_stats(P)
        err = np.abs(P[finite] - T[finite]) / T[finite]
        rows.append(dict(n=int(len(keep)),
                         disp_pred_vs_true=disp_true, disp_pred_vs_globe=disp_geo,
                         disp_true_vs_globe=disp_ceil,
                         tri_pred=tv_p, tri_true=tv_t, tri_excess=ex_p,
                         sym_median=sm, sym_p90=s90,
                         mape=float(np.median(err))))
        done += 1
        if done % 10 == 0:
            print(f"  {done}/{args.subsets} subsets", flush=True)

    def agg(k):
        v = np.array([r[k] for r in rows])
        return v.mean(), v.std()

    print("\n" + "=" * 76)
    print(f"BEHAVIOURAL RECONSTRUCTION -- {len(rows)} subsets, "
          f"median size {int(np.median([r['n'] for r in rows]))}")
    print("=" * 76)
    print("\nProcrustes disparity (0 = identical shape, 1 = unrelated):")
    for k, lab in (("disp_pred_vs_true", "predicted vs TRUE TRAVEL  <-- the right test"),
                   ("disp_true_vs_globe", "true travel vs real globe (the distortion)"),
                   ("disp_pred_vs_globe", "predicted vs real globe")):
        m, s = agg(k)
        print(f"  {lab:44s} {m:.4f} +- {s:.4f}")
    print("\nSelf-consistency (label-free):")
    m, s = agg("tri_pred"); print(f"  triangle violation rate, PREDICTED      {m:.4f} +- {s:.4f}")
    m, s = agg("tri_true"); print(f"  triangle violation rate, TRUE (must be 0){m:.4f} +- {s:.4f}")
    m, s = agg("tri_excess"); print(f"  median relative excess when violated    {m:.4f}")
    m, s = agg("sym_median"); print(f"  |d(i,j)-d(j,i)| / mean, median          {m:.4f} +- {s:.4f}")
    m, s = agg("sym_p90"); print(f"                                  p90     {m:.4f}")
    m, s = agg("mape"); print(f"\n  median relative error vs true travel     {m:.4f}")

    out = RUNS / f"probes_{args.tag}" / f"behavioural_seed{args.seed}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    from swm.locks import single_writer, write_json_guarded
    with single_writer(out):
        write_json_guarded(out, {"rows": rows})
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
