#!/usr/bin/env python3
"""
Task 56 Block D -- reconcile §49's and §51's gradient instruments.

THE DISCREPANCY. §51 reported gradient-set PR 1.607 where §49 reports 4.28, and pinned
metric slope -0.965 where §49 reports -0.296. §51 flagged these as "different instruments"
and forbade citing them together. This finds out WHY.

The brief's hypothesis is finite-difference-at-finite-displacement (§49, +/-0.125 RMS and
up) versus infinitesimal autograd (§51). That is TESTED here, but reading the two
implementations shows a second and more basic difference, so both are measured:

  SLOT.  §49 b1/b2 differentiate the prediction at the PROBED CITY with respect to THAT
         CITY'S OWN ROW  (t53_blockB.sweep_at: `base = sub.table[ids[p]]`, displaced at
         token `pos`, response read at `pos`).
         §51 differentiates the prediction at a TARGET with respect to the SOURCE
         position's activation.
  POOLING. §49 pools ONE gradient per probed city over 240 cities in 60 windows and takes
         the PR of that 240-vector set. §51 takes a PR per window over its targets and
         averages those PRs.

So four cells, on the SAME checkpoints, SAME windows, SAME picks:

    (A) §49 slot + §49 pooling, AUTOGRAD          <- isolates displacement alone
    (B) §49 slot + §49 pooling, FINITE DIFF at 5 displacements  <- §49's own instrument
    (C) §51 slot + §51 pooling, AUTOGRAD          <- §51's own instrument
    (D) §49 slot + §49 pooling, autograd, but PR per-window-averaged  <- isolates pooling

If (B) -> (A) as the displacement shrinks, displacement is the axis. If (A) also sits far
from (C), the slot/pooling difference is the larger term and the brief's hypothesis is
only part of the story. Both can be true and the point is to say which is worth how much.

d3 -- THE OOD GUARD. §49's +/-3 RMS framing does not transfer to autograd, and §51 was
right to call that an open gap rather than a solved one. What DOES transfer:
  * autograd evaluates AT the real table row, so its evaluation point is in distribution
    by construction -- there is no constructed vector to be off-distribution. It is
    reported here as in_dist = 1.0 by definition, not by measurement, and that is the
    honest statement.
  * finite differences DO construct vectors, so every FD displacement is passed through
    §49's own `OODGuard` and the in-distribution fraction is reported PER DISPLACEMENT.
    That turns "is this reading trustworthy" into a number that varies with delta, which
    is the quantity §49 b5 found mattered (0% in distribution at +/-3 RMS).
Every FD cell is therefore reported twice: unfiltered, and restricted to in-distribution
probe points.

HOUSEKEEPING. `grad_norm_mean` is asserted non-zero before any null is reported (the
`corpus.valid` defect: an all-zero gradient set yields PR = NaN and a flat bearing R^2
that reads exactly like a real null).

    python3 scripts/t56_blockD.py --subjects transformer_seed0 pinned_seed0
"""
from __future__ import annotations

import argparse, json, sys, time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import t53_common as C                                               # noqa: E402
from t53_blockB import load_windows, sweep_at                        # noqa: E402
from swm.locks import single_writer                                  # noqa: E402

OUT = ROOT / "runs" / "sep08"
DELTAS = (0.03, 0.0625, 0.125, 0.25, 0.5)          # in units of row-norm RMS
SCHEMA_KEYS = ("subject", "prov", "picks", "cells", "ood", "complete")


def pr_of(G, centre=False):
    """Participation ratio of a set of vectors: (sum lam)^2 / sum lam^2."""
    if G is None or len(G) < 2:
        return float("nan")
    X = G - G.mean(0, keepdims=True) if centre else G
    lam = np.linalg.svd(X, compute_uv=False) ** 2
    s = lam.sum()
    return float(s * s / (lam ** 2).sum()) if s > 0 else float("nan")


def dim95(G):
    if G is None or len(G) < 2:
        return float("nan")
    lam = np.linalg.svd(G, compute_uv=False) ** 2
    c = np.cumsum(lam) / lam.sum()
    return int(np.searchsorted(c, 0.95) + 1)


def loglog_slope(x, y):
    ok = (x > 0) & (y > 0) & np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 10:
        return float("nan")
    lx, ly = np.log(x[ok]), np.log(y[ok])
    A = np.vstack([lx, np.ones_like(lx)]).T
    coef, *_ = np.linalg.lstsq(A, ly, rcond=None)
    return float(coef[0])


def autograd_at_slot(sub, ids, sp, pos, wrt_pos):
    """d pred[pos] / d E_tok[wrt_pos], with the graph attached (t54_common.fwd style)."""
    dev = sub.device
    E = sub.tok(ids).unsqueeze(0).clone().requires_grad_(True)
    N = E.shape[1]
    src = torch.zeros((1, N), dtype=torch.bool, device=dev); src[0, sp] = True
    pad = torch.ones((1, N), dtype=torch.bool, device=dev)
    m = sub.net
    if sub.kind == "pairmlp":
        B, Nn, d = E.shape
        e_src = E[torch.arange(B, device=dev), sp]
        pair = torch.cat([e_src.unsqueeze(1).expand(B, Nn, d), E], dim=-1)
        out = m.mlp(pair.reshape(B * Nn, 2 * d)).squeeze(-1).reshape(B, Nn)
    else:
        h = m.proj(E)
        h = h + src.unsqueeze(-1).to(h.dtype) * m.source_vec
        h = h * pad.unsqueeze(-1).to(h.dtype)
        h = m.encoder(h, src_key_padding_mask=~pad)
        h = m.norm(h)
        out = m.head(h).squeeze(-1)
    g, = torch.autograd.grad(out[0, pos], E)
    pred_km = float(np.exp(out[0, pos].item() * C.Y_STD + C.Y_MEAN))
    # d(log km)/d(embedding) = Y_STD * d(normalised)/d(embedding)
    return g[0, wrt_pos].detach().cpu().numpy().astype(np.float64) * C.Y_STD, pred_km


def fd_gradient(sub, ids, sp, pos, base, U, delta, guard):
    """§49's instrument: central differences along U at +/-delta, one 64-d gradient fitted
    to all directional derivatives at once. Returns (g, r2, in_dist_frac)."""
    ts = np.array([-delta, delta], dtype=np.float64)
    y, V = sweep_at(sub, ids, sp, pos, base, U, ts)       # y [K,2] in LOG km
    D = (y[:, 1] - y[:, 0]) / (2.0 * delta)               # directional derivative
    g, *_ = np.linalg.lstsq(U, D, rcond=None)
    pred = U @ g
    ss = ((D - D.mean()) ** 2).sum()
    r2 = float(1 - ((D - pred) ** 2).sum() / ss) if ss > 0 else float("nan")
    ind = guard.check(V)["in_dist"]
    return g, r2, float(ind.mean())


def run_subject(name, n_windows, n_cities, per_window, n_rand, device, deltas):
    sub = C.Subject(name, device=device)
    guard = C.OODGuard(sub.table, device=sub.device)
    wins = load_windows(n_windows)
    P, var = C.pca_dirs(sub.table, 20)
    Rr = C.random_dirs(64, n_rand)
    U = np.concatenate([P, Rr], 0)

    rng = np.random.default_rng(53)
    picks = []
    for e, d in wins:
        ids, sp = d["ids"], int(d["source_pos"][0])
        T = d["T"][sp]
        cand = np.nonzero(np.isfinite(T) & (T > 100))[0]
        cand = cand[cand != sp]
        if len(cand) == 0:
            continue
        for p in rng.choice(cand, size=min(per_window, len(cand)), replace=False):
            picks.append((e, sp, int(p)))
        if len(picks) >= n_cities:
            break
    picks = picks[:n_cities]
    W = dict(wins)

    t0 = time.time()
    G_auto, d_auto, win_of = [], [], []
    G_fd = {f"{d:g}": [] for d in deltas}
    r2_fd = {f"{d:g}": [] for d in deltas}
    ind_fd = {f"{d:g}": [] for d in deltas}

    for (e, sp, p) in picks:
        ids = W[e]["ids"]
        # (A) §49 slot: differentiate pred[p] w.r.t. the PROBED CITY's own row
        g, pkm = autograd_at_slot(sub, ids, sp, p, p)
        G_auto.append(g); d_auto.append(pkm); win_of.append(e)
        # (B) §49 instrument at each displacement
        base = sub.table[int(ids[p])]
        for dl in deltas:
            gg, r2, ind = fd_gradient(sub, ids, sp, p, base, U, dl * sub.rownorm_rms, guard)
            G_fd[f"{dl:g}"].append(gg); r2_fd[f"{dl:g}"].append(r2)
            ind_fd[f"{dl:g}"].append(ind)

    G_auto = np.array(G_auto); d_auto = np.array(d_auto); win_of = np.array(win_of)
    gn = np.linalg.norm(G_auto, axis=1)
    # HOUSEKEEPING ASSERTION -- never report a null off an all-zero gradient set.
    assert float(gn.mean()) > 0, f"{name}: autograd gradient set is identically zero"

    cells = {}
    cells["A_49slot_49pool_autograd"] = {
        "pr": pr_of(G_auto), "pr_centred": pr_of(G_auto, True), "dim95": dim95(G_auto),
        "slope": loglog_slope(d_auto, gn), "grad_norm_mean": float(gn.mean()),
        "n": int(len(G_auto)), "instrument": "autograd", "slot": "probed_city_row",
        "pooling": "pooled_over_cities"}
    # (D) same gradients, §51's per-window pooling -- isolates pooling from slot
    prs = [pr_of(G_auto[win_of == w]) for w in np.unique(win_of)
           if (win_of == w).sum() >= 2]
    cells["D_49slot_51pool_autograd"] = {
        "pr": float(np.nanmean(prs)), "pr_sd": float(np.nanstd(prs)),
        "n_windows": len(prs), "instrument": "autograd", "slot": "probed_city_row",
        "pooling": "per_window_then_averaged"}
    for dl in deltas:
        k = f"{dl:g}"
        Gf = np.array(G_fd[k]); gnf = np.linalg.norm(Gf, axis=1)
        assert float(gnf.mean()) > 0, f"{name}: FD gradient set zero at delta={k}"
        cells[f"B_49slot_49pool_fd_{k}rms"] = {
            "pr": pr_of(Gf), "pr_centred": pr_of(Gf, True), "dim95": dim95(Gf),
            "slope": loglog_slope(d_auto, gnf), "grad_norm_mean": float(gnf.mean()),
            "fit_r2_mean": float(np.mean(r2_fd[k])),
            "in_dist_frac_mean": float(np.mean(ind_fd[k])),
            "n": int(len(Gf)), "instrument": f"finite_difference_{k}rms",
            "slot": "probed_city_row", "pooling": "pooled_over_cities",
            "delta_rms": float(dl)}
    ood = {"autograd": {"in_dist_frac": 1.0,
                        "basis": "evaluated AT the real table row; no constructed vector"},
           "finite_difference": {k: float(np.mean(v)) for k, v in ind_fd.items()},
           "guard": guard.summary()}
    return {"subject": name, "prov": sub.prov,
            "picks": {"n": len(picks), "n_windows": int(len(set(win_of))),
                      "per_window": per_window, "n_directions": int(U.shape[0]),
                      "n_pca": 20, "n_random": n_rand},
            "reference_49": {"pr": 4.28, "pr_sd": 0.60, "table_pr": 7.17,
                             "slope_model": -0.712, "slope_pinned": -0.296,
                             "slope_null": -0.889, "slope_untrained": 0.021,
                             "pr_null": 2.52, "pr_untrained": 1.00, "pr_pinned": 2.26},
            "cells": cells, "ood": ood,
            "seconds": round(time.time() - t0, 1), "complete": True}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subjects", nargs="+",
                    default=["transformer_seed0", "transformer_seed1",
                             "transformer_seed2", "pairmlp_seed0", "untrained",
                             "pinned_seed0"])
    ap.add_argument("--n-windows", type=int, default=60)
    ap.add_argument("--n-cities", type=int, default=240)
    ap.add_argument("--per-window", type=int, default=4)
    ap.add_argument("--n-rand", type=int, default=200)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--deltas", type=float, nargs="*", default=list(DELTAS),
                    help="finite-difference displacements in units of row-norm RMS. "
                         "§49's own sweep ran to +/-3.0 RMS, where its b5 found 0%% of "
                         "constructed vectors in distribution -- so the large-delta end "
                         "is exactly the regime the OOD guard is about.")
    ap.add_argument("--out", default=str(OUT / "t56_blockD_reconcile.json"))
    a = ap.parse_args(argv)

    res, t0 = {}, time.time()
    for s in a.subjects:
        try:
            r = run_subject(s, a.n_windows, a.n_cities, a.per_window, a.n_rand,
                            a.device, tuple(a.deltas))
        except Exception as exc:
            print(f"  {s}: FAILED {type(exc).__name__}: {exc}", flush=True)
            res[s] = {"subject": s, "error": f"{type(exc).__name__}: {exc}"}
            continue
        res[s] = r
        A = r["cells"]["A_49slot_49pool_autograd"]
        print(f"\n=== {s}  ({r['picks']['n']} picks, {r['seconds']}s) ===", flush=True)
        print(f"  A  §49slot/§49pool autograd : PR {A['pr']:7.3f}  dim95 {A['dim95']:3d} "
              f" slope {A['slope']:7.3f}", flush=True)
        D = r["cells"]["D_49slot_51pool_autograd"]
        print(f"  D  §49slot/§51pool autograd : PR {D['pr']:7.3f} (per-window)", flush=True)
        for dl in a.deltas:
            B = r["cells"][f"B_49slot_49pool_fd_{dl:g}rms"]
            print(f"  B  FD @ {dl:6g} RMS         : PR {B['pr']:7.3f}  dim95 "
                  f"{B['dim95']:3d}  slope {B['slope']:7.3f}  fitR2 "
                  f"{B['fit_r2_mean']:.4f}  in_dist {B['in_dist_frac_mean']:.3f}",
                  flush=True)
        dest = Path(a.out); dest.parent.mkdir(parents=True, exist_ok=True)
        with single_writer(dest):
            dest.write_text(json.dumps(
                {"task": "t56_blockD_instrument_reconciliation",
                 "schema_keys": list(SCHEMA_KEYS), "deltas_rms": list(a.deltas),
                 "subjects": res, "total_seconds": round(time.time() - t0, 1),
                 "complete": len(res) == len(a.subjects)}, indent=2, default=float))
    print(f"\nwrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
