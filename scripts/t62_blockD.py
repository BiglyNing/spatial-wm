#!/usr/bin/env python3
"""
Task 62 Block D (GATED, exploratory) -- CHARACTERISING THE CONSUMED DIRECTION.

Task 61 found that `realdir_L1` -- the empirical relocation direction, built from the
source slot's ACTUAL L1 activation change when a city ~m km away is substituted --
returns slope **+0.183** at real scale (whitened norm 10.64 against a real activation's
10.93), while every probe direction returns **+0.000**. The two are orthogonal
(cos +0.006) and differ in norm by 26x.

So a partially-consumed direction EXISTS and least-squares does not find it.

THE HYPOTHESIS THIS BLOCK TESTS. Standard probes optimise for VARIANCE EXPLAINED. If the
model keeps its position signal in LOW-VARIANCE directions, a least-squares reader will
systematically miss it -- and the §57 gradient-fraction result says exactly that: the
probe's readout subspace carries 0.0073 of the source-slot gradient against a random
3-d subspace's 0.0265, i.e. 3.6x LESS than chance. A reader weighted by GRADIENT
SENSITIVITY rather than by variance should therefore do better, if the signal is there
to be found.

WHAT IS BUILT.
  1. What `realdir_L1` correlates with: its projection onto the probe subspace, its
     gradient share against the 0.0265 random-subspace reference, and its variance share
     in the L1 activation distribution.
  2. `gradw_L1` -- a reader fitted INSIDE THE TOP-GRADIENT SUBSPACE. The top-k
     eigenvectors of E[g g^T], g = d pred / d h_L1[source], define a k-dim subspace; the
     position target is regressed on the activation PROJECTED INTO IT, and the resulting
     direction is injected with the SAME harness as every Task 61 arm.
  3. The matched random control AT EQUAL NORM, without which a positive is uninterpretable.
  4. Consumption slope across magnitudes and both signs, as in Task 61.

PRE-REGISTERED. If `gradw_L1` returns a materially higher slope than `pinv_L1`'s +0.000
AND beats its own matched random control, the project's finding becomes *why* standard
probes fail. If it does not, the null is reported and the direction stays uncharacterised.
A null here costs nothing; this file does not get a second night.

    scripts/gpurun python scripts/t62_blockD.py --subject model_seed0
"""
from __future__ import annotations

import argparse, json, socket, sys, time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import t53_common as C                                                  # noqa: E402
import t61_common as T61                                                # noqa: E402
from t61_blockB import (fit_direction, tangent, relocate, gc_km,        # noqa: E402
                        residual_at, forward_inject, SITE_INDEX, T60_ACTS)
from swm.cities import CityIndex                                        # noqa: E402
from swm.probes import city_folds                                       # noqa: E402

OUT = ROOT / "runs" / "sep15"
MAGS_KM = (-1000.0, -500.0, -250.0, -100.0, 100.0, 250.0, 500.0, 1000.0)
GRAD_K = (3, 8, 16)          # gradient-subspace ranks to try; 3 matches the probe's rank


def grad_covariance(sub, corpus, device, layer=1, n_windows=60, n_targets=16, seed=5):
    """E[g g^T] over source-slot gradients g = d pred[j] / d h_L1[source], plus the
    activation covariance at the same slot, so variance-weighting and
    gradient-weighting can be compared on the same footing."""
    net = sub.net
    table = torch.as_tensor(sub.table, dtype=torch.float32, device=device)
    rng = np.random.default_rng(seed)
    G = np.zeros((128, 128)); A = np.zeros((128, 128))
    acts, gnorms, ng_tot = [], [], 0
    for wi in range(min(n_windows, corpus.n_examples)):
        N = int(np.asarray(corpus.n)[wi])
        ids_np = corpus.city_ids[wi:wi + 1, :N].astype(np.int64)
        sp = int(np.asarray(corpus.source_pos)[wi])
        valid = np.asarray(corpus.valid)[wi, :N].astype(bool)
        cand = np.nonzero(valid)[0]; cand = cand[cand != sp]
        if len(cand) < 8:
            continue
        tsel = rng.choice(cand, min(n_targets, len(cand)), replace=False)
        idt = torch.as_tensor(np.clip(ids_np, 0, None), dtype=torch.long, device=device)
        pad = torch.as_tensor(ids_np >= 0, device=device)
        is_src = torch.zeros(1, N, dtype=torch.bool, device=device)
        is_src[0, sp] = True
        E_tok = table[idt].clone().requires_grad_(True)
        h = net.proj(E_tok)
        h = h + is_src.unsqueeze(-1).to(h.dtype) * net.source_vec
        h = h * pad.unsqueeze(-1).to(h.dtype)
        kp = ~pad
        site_t = None
        for i, lyr in enumerate(net.encoder.layers):
            h = lyr(h, src_key_padding_mask=kp)
            if (i + 1) == layer:
                h.retain_grad(); site_t = h
        pred = net.head(net.norm(h)).squeeze(-1)
        acts.append(site_t[0, sp].detach().float().cpu().numpy())
        for j in tsel:
            if site_t.grad is not None:
                site_t.grad = None
            pred[0, int(j)].backward(retain_graph=True)
            g = site_t.grad[0, sp].detach().float().cpu().numpy().astype(np.float64)
            n = float(np.linalg.norm(g))
            if n > 0:
                G += np.outer(g, g); gnorms.append(n); ng_tot += 1
    assert ng_tot and float(np.mean(gnorms)) > 0.0, \
        "grad_covariance: grad_norm_mean == 0 -- §13 pad-mask failure"
    G /= ng_tot
    Aarr = np.asarray(acts)
    Ac = Aarr - Aarr.mean(0)
    A = (Ac.T @ Ac) / max(1, len(Ac))
    return G, A, {"n_grads": ng_tot, "grad_norm_mean": float(np.mean(gnorms)),
                  "n_windows_used": len(acts)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subject", default="model_seed0")
    ap.add_argument("--acts", default=None)
    ap.add_argument("--n-windows", type=int, default=40)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=62)
    a = ap.parse_args(argv)

    device = a.device if torch.cuda.is_available() else "cpu"
    key, role, _ = T61.SUBJECTS[a.subject]
    sub = C.Subject(key, device=device)
    net = sub.net
    corpus, wprov = C.windows(T61.EVAL_WHICH)
    acts_name = a.acts or a.subject

    z = np.load(T60_ACTS / "sites.npz")
    cid = z["cid"]
    Y = {"pos_vs_setmean": z["y_pos_vs_setmean"],
         "source_rel_xyz": z["y_source_rel_xyz"]}
    # activations live in the PER-SUBJECT file; sites.npz holds only the targets/ids
    za = np.load(T60_ACTS / f"{acts_name}.npz", allow_pickle=True)
    X_L1 = za[f"s{SITE_INDEX['L1']}"].astype(np.float64)

    # ---- the probe direction, exactly as Task 61 built it ----
    spec = fit_direction(acts_name, "L1", "pos_vs_setmean", cid, Y)
    assert spec["test_r2"] > 0.0, f"probe fit failed: test R2 {spec['test_r2']}"
    Qp, _ = np.linalg.qr(spec["raw_dir"])                      # probe readout basis

    # ---- gradient and activation covariance at the same slot ----
    G, A, gmeta = grad_covariance(sub, corpus, device)
    evG, evecG = np.linalg.eigh(G)
    order = np.argsort(evG)[::-1]
    evG, evecG = evG[order], evecG[:, order]
    evA, evecA = np.linalg.eigh(A)
    oA = np.argsort(evA)[::-1]
    evA, evecA = evA[oA], evecA[:, oA]

    # random 3-d reference, measured the same way Task 61 measured it
    rr = np.random.default_rng(99).standard_normal((128, 3))
    Qr, _ = np.linalg.qr(rr)

    # ---------------- (1) what realdir_L1 correlates with ----------------
    idx = CityIndex.load(ROOT / "data" / "cache" / C.FRAME)
    xyz = idx.xyz
    rng = np.random.default_rng(a.seed)

    # build realdir at +250 km east on a batch, as Task 61 does
    n_ex = min(a.n_windows, corpus.n_examples)
    realdirs = []
    for s in range(0, n_ex, a.batch):
        b = np.arange(s, min(s + a.batch, n_ex))
        N = int(np.asarray(corpus.n)[b].max())
        ids_np = corpus.city_ids[b, :N].astype(np.int64)
        sp = np.asarray(corpus.source_pos)[b].astype(np.int64)
        ids = torch.as_tensor(np.clip(ids_np, 0, None), device=device)
        pad = torch.as_tensor(ids_np >= 0, device=device)
        is_src = torch.zeros(len(b), N, dtype=torch.bool, device=device)
        is_src[torch.arange(len(b)), torch.as_tensor(sp)] = True
        tok = torch.as_tensor(sp, device=device)
        s_ids = ids_np[np.arange(len(b)), sp]
        x_s = xyz[s_ids]
        d_all = gc_km(x_s[:, None, :], xyz[None, :, :])
        pk = np.array([int(np.argmin(np.abs(d_all[i] - 250.0))) for i in range(len(b))])
        i2 = ids_np.copy(); i2[np.arange(len(b)), sp] = pk
        i2t = torch.as_tensor(np.clip(i2, 0, None), device=device)
        h0 = residual_at(net, ids, is_src, pad, 1)
        h1 = residual_at(net, i2t, is_src, pad, 1)
        ar = torch.arange(len(b), device=device)
        realdirs.append((h1[ar, tok] - h0[ar, tok]).float().cpu().numpy())
    RD = np.concatenate(realdirs).astype(np.float64)
    rd_mean = RD.mean(0)
    rd_unit = rd_mean / np.linalg.norm(rd_mean)

    def share(Q, v):
        v = v / np.linalg.norm(v)
        return float(np.linalg.norm(Q.T @ v) ** 2)

    charact = {
        "realdir_projection_onto_probe_subspace": share(Qp, rd_unit),
        "realdir_projection_onto_random_3d": share(Qr, rd_unit),
        "realdir_gradient_share": float(rd_unit @ G @ rd_unit / np.trace(G) * 128.0 / 128.0),
        "realdir_gradient_rayleigh": float(rd_unit @ G @ rd_unit),
        "grad_trace_over_128": float(np.trace(G) / 128.0),
        "realdir_gradient_share_vs_random_ref": float(
            (rd_unit @ G @ rd_unit) / (np.trace(G) / 128.0)),
        "realdir_variance_share_of_L1": float(
            (rd_unit @ A @ rd_unit) / (np.trace(A) / 128.0)),
        "probe_subspace_gradient_share": float(
            np.trace(Qp.T @ G @ Qp) / np.trace(G)),
        "random_3d_gradient_share": float(np.trace(Qr.T @ G @ Qr) / np.trace(G)),
        "grad_eigenvalue_top10_frac": [float(x) for x in (evG[:10] / evG.sum())],
        "act_eigenvalue_top10_frac": [float(x) for x in (evA[:10] / evA.sum())],
        "cos_realdir_to_top_grad_evec": float(abs(rd_unit @ evecG[:, 0])),
        "cos_realdir_to_top_act_evec": float(abs(rd_unit @ evecA[:, 0])),
        **gmeta,
    }
    print(json.dumps(charact, indent=2)[:1400], flush=True)

    # ---------------- (2) the gradient-weighted reader ----------------
    # Fit the position target INSIDE the top-k gradient subspace, on the same
    # city-disjoint folds and the same 20,000-token budget as the probe.
    folds = city_folds(int(cid.max()) + 1, 3, seed=0)
    fit_c, _ = folds[0]
    fmask = np.isin(cid, fit_c)
    r2 = np.random.default_rng(0)
    fi = r2.choice(np.nonzero(fmask)[0], 20000, replace=False)
    ei = r2.choice(np.nonzero(~fmask)[0], 10000, replace=False)
    y = Y["pos_vs_setmean"]

    readers = {}
    for k in GRAD_K:
        Qg = evecG[:, :k]                                   # top-k gradient subspace
        Xg = X_L1 @ Qg                                      # project activations into it
        Zf = np.hstack([Xg[fi], np.ones((len(fi), 1))])
        W, *_ = np.linalg.lstsq(Zf, y[fi], rcond=None)
        Ze = np.hstack([Xg[ei], np.ones((len(ei), 1))])
        pred_e = Ze @ W
        ss = 1.0 - ((y[ei] - pred_e) ** 2).sum() / ((y[ei] - y[ei].mean(0)) ** 2).sum()
        Wk = W[:k].T                                        # [3, k]
        # minimum-norm activation change realising readout shift dx, inside the subspace
        Winv = Wk.T @ np.linalg.inv(Wk @ Wk.T)              # [k, 3]
        readers[k] = {"Qg": Qg, "Winv": Winv, "test_r2": float(ss),
                      "train_r2": float(1.0 - ((y[fi] - Zf @ W) ** 2).sum()
                                        / ((y[fi] - y[fi].mean(0)) ** 2).sum())}
        print(f"gradw k={k}: train R2 {readers[k]['train_r2']:+.4f}  "
              f"test R2 {ss:+.4f}", flush=True)

    best_k = max(readers, key=lambda k: readers[k]["test_r2"])
    print(f"best gradient-subspace rank: k={best_k} "
          f"(test R2 {readers[best_k]['test_r2']:+.4f}) against the probe's "
          f"{spec['test_r2']:+.4f}", flush=True)

    # ---------------- (3)+(4) inject, with matched random control ----------------
    ARMS = [("gradw_L1", "gradw", 1.0), ("randg_L1", "randg", 1.0),
            ("gradw_L1_x10", "gradw", 10.0)]
    rows = []
    for s in range(0, n_ex, a.batch):
        b = np.arange(s, min(s + a.batch, n_ex))
        N = int(np.asarray(corpus.n)[b].max())
        ids_np = corpus.city_ids[b, :N].astype(np.int64)
        pad_np = ids_np >= 0
        sp = np.asarray(corpus.source_pos)[b].astype(np.int64)
        valid = np.asarray(corpus.valid)[b, :N].astype(bool)
        ids = torch.as_tensor(np.clip(ids_np, 0, None), device=device)
        pad = torch.as_tensor(pad_np, device=device)
        is_src = torch.zeros(len(b), N, dtype=torch.bool, device=device)
        is_src[torch.arange(len(b)), torch.as_tensor(sp)] = True
        tok = torch.as_tensor(sp, device=device)
        base_km = np.exp(forward_inject(net, ids, is_src, pad).float().cpu().numpy()
                         * C.Y_STD + C.Y_MEAN)
        s_ids = ids_np[np.arange(len(b)), sp]
        x_s = xyz[s_ids]; x_j = xyz[np.clip(ids_np, 0, None)]
        e_hat, n_hat = tangent(x_s)
        gc0 = gc_km(x_s[:, None, :], x_j)
        R = readers[best_k]
        for axis in ("east", "north"):
            av = e_hat if axis == "east" else n_hat
            for m_km in MAGS_KM:
                x_s2 = relocate(x_s, av, np.full(len(b), m_km))
                dx = x_s2 - x_s
                for arm, kind, kap in ARMS:
                    coef = dx @ R["Winv"].T                  # [B, k]
                    use = coef @ R["Qg"].T                   # back to R^128
                    if kind == "randg":
                        g = rng.standard_normal(use.shape)
                        use = g * (np.linalg.norm(use, axis=1, keepdims=True)
                                   / np.linalg.norm(g, axis=1, keepdims=True))
                    use = use * kap
                    km1 = np.exp(forward_inject(
                        net, ids, is_src, pad, layer_after=1, tok=tok,
                        delta=torch.as_tensor(use, dtype=torch.float32, device=device)
                    ).float().cpu().numpy() * C.Y_STD + C.Y_MEAN)
                    gc1 = gc_km(x_s2[:, None, :], x_j)
                    ok = valid & (gc0 > 1.0) & (gc1 > 1.0) & np.isfinite(base_km) \
                        & np.isfinite(km1)
                    if not ok.any():
                        continue
                    rows.append({
                        "arm": arm, "axis": axis, "mag_km": m_km,
                        "obs": (np.log(km1) - np.log(base_km))[ok].astype(np.float32),
                        "pred": (np.log(gc1) - np.log(gc0))[ok].astype(np.float32),
                        "dh_norm": float(np.linalg.norm(use, axis=1).mean()),
                        "dh_whitened": float(np.linalg.norm(
                            use @ spec["whiten"], axis=1).mean()),
                        "whitened_real": spec["whitened_real_norm"]})

    # ---- aggregate slopes exactly as Task 61 does ----
    def slope_of(sel):
        o = np.concatenate([r["obs"] for r in rows if sel(r)])
        p = np.concatenate([r["pred"] for r in rows if sel(r)])
        if len(o) < 10:
            return None
        A_ = np.vstack([p, np.ones_like(p)]).T
        coef, *_ = np.linalg.lstsq(A_, o, rcond=None)
        resid = o - A_ @ coef
        r2_ = 1.0 - (resid ** 2).sum() / max(1e-12, ((o - o.mean()) ** 2).sum())
        return {"slope": float(coef[0]), "fit_r2": float(r2_),
                "corr": float(np.corrcoef(p, o)[0, 1]), "n": int(len(o))}

    result = {}
    for arm, _, _ in ARMS:
        result[arm] = {"all": slope_of(lambda r, A_=arm: r["arm"] == A_)}
        for m in MAGS_KM:
            result[arm][f"m{int(m)}"] = slope_of(
                lambda r, A_=arm, M=m: r["arm"] == A_ and r["mag_km"] == M)
        dh = [r["dh_whitened"] for r in rows if r["arm"] == arm]
        result[arm]["dh_whitened_mean"] = float(np.mean(dh)) if dh else None

    out = {
        "task": 62, "block": "D", "subject": a.subject, "role": role,
        "gate": "ran only after Blocks A-C were complete and reporting",
        "site": "L1", "target": "pos_vs_setmean",
        "windows": wprov, "n_windows": int(n_ex),
        "host": socket.gethostname(),
        "probe_reference": {
            "test_r2": spec["test_r2"], "train_r2": spec["train_r2"],
            "whitened_real_norm": spec["whitened_real_norm"]},
        "characterisation_of_realdir_L1": charact,
        "gradient_readers": {str(k): {kk: vv for kk, vv in v.items()
                                      if kk not in ("Qg", "Winv")}
                             for k, v in readers.items()},
        "best_k": best_k,
        "injection": result,
        "task61_references": {
            "pinv_L1_slope": 0.000, "rand_L1_slope": 0.000,
            "realdir_L1_slope": 0.183, "real_city_slope": 1.059,
            "probe_subspace_grad_share": 0.0073,
            "random_3d_grad_share": 0.0265},
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"t62_blockD_{a.subject}.json").write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps(result, indent=2, default=float)[:1200])
    print(f'wrote {OUT / f"t62_blockD_{a.subject}.json"}')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
