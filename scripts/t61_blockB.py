#!/usr/bin/env python3
"""
Task 61 Block B -- CAUSAL CONSUMPTION AT L1.

Task 60 gated L4 out: there T6-frozen, T3-50, NLPIN-b and T6-perm all read within 0.65
seed sd of the model.  L1 is where the depth curve keeps its power (T6-frozen -14.2 sd
under `linear`, -79.9 sd under `mlp`), so L1 is the direction worth intervening on.

THE QUESTION.  A probe shows a READER can extract position.  It does not show the MODEL
uses it.  So: displace a city's L1 activation along the direction corresponding to a
known spatial displacement, and ask whether the model's own predicted distances move the
way a genuine relocation would.

TWO CONSTRUCTIONS OF "THE DIRECTION", because they are not the same vector and a null
from one of them alone would be uninterpretable:

  pinv   THE PROBE'S OWN INVERSE.  The probe is RidgeCV on standardised activations,
         y_hat = W (h - mu)/sigma + b.  The minimum-norm activation change realising a
         readout shift of exactly dx is  dh = sigma * W^T (W W^T)^-1 dx.  This is "the
         direction recovered by the L1 linear probe" read literally.  It is also, by
         construction, the SMALLEST push that moves the readout -- so on its own a null
         is ambiguous between "not consumed" and "too small to matter".
  mreg   THE DATA-MATCHED DIRECTION.  Regress the activation ON the position,
         h ~ M y + c, and take dh = M dx.  This is where a genuinely relocated city's
         activation actually sits, in the least-squares sense, and its norm is set by
         the data rather than minimised.

PLUS a norm sweep (x1, x3, x10, x30) on the pinv direction, since §52e's lesson is that
effects in this project appear at large displacements and out of distribution, and both
halves of that have to be reported together.

POSITIVE CONTROL, required before any null is reportable.  Substitute a REAL city ~m km
from the source into the source slot and run the identical regression.  If that does not
return a slope near 1, the observable cannot see a relocation and the null means nothing.

CONTROLS, all four the brief asks for:
  rand_L1    a random direction of MATCHED NORM at L1
  *_L4       the same constructions at L4, which Task 60 showed does not separate from
             random rows.  L4 vs L1 is confounded by depth (two remaining attention
             layers against five), which is why rand_L4 is carried: the within-site
             contrast probe-vs-random is not confounded and is the one that is read.
  srcrel_L1  the SOURCE-RELATIVE L1 direction -- Block C's caveat, since at L1 the two
             targets are 0.013 apart in probe score.

MECHANISM DIAGNOSTIC.  §49 d1's gradient-fraction test, asked here: what share of
||d pred / d h_L1[source]|| lies inside the probe's 3-d readout subspace?  Chance for a
random 3-d subspace of R^128 is 3/128 = 2.34%.  This says whether the model's own
computation even looks at what the probe reads, and is what turns a null into a
mechanism.

    scripts/gpurun python scripts/t61_blockB.py --subject model_seed0
"""
from __future__ import annotations

import argparse, json, os, socket, sys, time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import t53_common as C                                                  # noqa: E402
import t61_common as T61                                                # noqa: E402
from swm.cities import CityIndex, EARTH_R_KM                            # noqa: E402
from swm.locks import single_writer                                     # noqa: E402
from swm.probes import _fit_model, _r2, city_folds                      # noqa: E402

T60_ACTS = ROOT / "runs" / "sep13" / "t60_acts"
SITE_INDEX = {"L1": 1, "L2": 2, "L3": 3, "L4": 4, "L5": 5, "L6": 6}
MAGS_KM = (-1000.0, -500.0, -250.0, -100.0, 100.0, 250.0, 500.0, 1000.0)
AXES = ("east", "north")
KAPPA = (1.0, 3.0, 10.0, 30.0)


def fit_direction(acts_name, site, target, cid, Y, fold=0, n_fit=20000, seed=0):
    """Task 60's linear probe at one site, with its weights kept, plus the data-matched
    reverse map.  Same estimator, same city-disjoint folds, same 20,000-token budget as
    `t60_probe.py`; the only difference is that the fitted object is returned."""
    z = np.load(T60_ACTS / f"{acts_name}.npz", allow_pickle=True)
    X = z[f"s{SITE_INDEX[site]}"].astype(np.float64)
    folds = city_folds(int(cid.max()) + 1, 3, seed=0)
    fit_c, _ = folds[fold]
    fmask = np.isin(cid, fit_c)
    rng = np.random.default_rng(seed)
    fi = rng.choice(np.nonzero(fmask)[0], n_fit, replace=False)
    ei = rng.choice(np.nonzero(~fmask)[0], 10000, replace=False)
    y = Y[target]
    sc, m = _fit_model(X[fi], y[fi], "regression", "linear", 0)
    W = np.asarray(m.coef_)
    sg = np.asarray(sc.scale_, float)
    Winv = W.T @ np.linalg.inv(W @ W.T)
    # reverse map h ~ M y + c, fitted on the same tokens
    Yf = np.hstack([y[fi], np.ones((len(fi), 1))])
    coef, *_ = np.linalg.lstsq(Yf, X[fi], rcond=None)
    M = coef[:3].T                                            # [128, 3]
    Xc = X[fi] - X[fi].mean(0)
    cov = (Xc.T @ Xc) / len(Xc)
    ev, evec = np.linalg.eigh(cov)
    whiten = evec @ np.diag(1.0 / np.sqrt(np.maximum(ev, 1e-10))) @ evec.T
    return {"W": W, "sigma": sg, "Winv": Winv, "M": M, "whiten": whiten,
            "train_r2": float(_r2(y[fi], m.predict(sc.transform(X[fi])))),
            "test_r2": float(_r2(y[ei], m.predict(sc.transform(X[ei])))),
            "n_fit": int(len(fi)), "n_eval": int(len(ei)),
            "act_rms": float(np.sqrt((X ** 2).sum(1).mean())),
            "whitened_real_norm": float(np.linalg.norm(Xc[:2000] @ whiten, axis=1).mean()),
            "raw_dir": np.asarray((W / sg[None, :])).T}     # [128,3] raw-coord weights


def tangent(x):
    z = np.zeros_like(x); z[..., 2] = 1.0
    e = np.cross(z, x)
    ne = np.linalg.norm(e, axis=-1, keepdims=True)
    e = e / np.maximum(ne, 1e-12)
    n = np.cross(x, e)
    return e, n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)


def relocate(x, av, km):
    th = km / EARTH_R_KM
    return x * np.cos(th)[..., None] + av * np.sin(th)[..., None]


def gc_km(a, b):
    return np.arccos(np.clip((a * b).sum(-1), -1.0, 1.0)) * EARTH_R_KM


@torch.no_grad()
def residual_at(net, ids, is_src, pad, layer):
    """Residual stream after encoder layer `layer` (1-indexed), [B, N, d_model]."""
    h = net.embed_tokens(ids, is_src, pad)
    kp = ~pad
    for i, lyr in enumerate(net.encoder.layers):
        h = lyr(h, src_key_padding_mask=kp)
        if (i + 1) == layer:
            return h
    return h


@torch.no_grad()
def forward_inject(net, ids, is_src, pad, layer_after=None, tok=None, delta=None):
    h = net.embed_tokens(ids, is_src, pad)
    kp = ~pad
    for i, layer in enumerate(net.encoder.layers):
        h = layer(h, src_key_padding_mask=kp)
        if layer_after is not None and (i + 1) == layer_after:
            h = h.clone()
            h[torch.arange(h.shape[0], device=h.device), tok] += delta
            h = h * pad.unsqueeze(-1).to(h.dtype)
    h = net.norm(h)
    return net.head(h).squeeze(-1)


def grad_fraction(sub, corpus, dirs, device, n_windows=40, n_targets=16, seed=3):
    """§49 d1's test, asked at L1 and L4: what share of the source-slot gradient lies in
    the probe's 3-d readout subspace?  Chance for a random 3-d subspace of R^128 is
    3/128 = 0.0234."""
    net = sub.net
    table = torch.as_tensor(sub.table, dtype=torch.float32, device=device)
    rng = np.random.default_rng(seed)
    # random-3-d-subspace reference, measured rather than quoted: the analytic 3/128 is
    # the EXPECTATION, and the spread matters when the comparison is a factor of two.
    rr = np.random.default_rng(99).standard_normal((128, 3))
    Qr, _ = np.linalg.qr(rr)
    out = {}
    for site, spec in dirs.items():
        Q, _ = np.linalg.qr(spec["raw_dir"])          # orthonormal basis of the readout
        L = SITE_INDEX[site.split("@")[1]]
        frac, rfrac, gnorms = [], [], []
        for wi in range(n_windows):
            N = int(np.asarray(corpus.n)[wi])
            ids_np = corpus.city_ids[wi:wi + 1, :N].astype(np.int64)
            sp = int(np.asarray(corpus.source_pos)[wi])
            valid = np.asarray(corpus.valid)[wi, :N].astype(bool)
            cand = np.nonzero(valid)[0]
            cand = cand[cand != sp]
            if len(cand) < 8:
                continue
            tsel = rng.choice(cand, min(n_targets, len(cand)), replace=False)
            idt = torch.as_tensor(np.clip(ids_np, 0, None), dtype=torch.long,
                                  device=device)
            pad = torch.as_tensor(ids_np >= 0, device=device)
            is_src = torch.zeros(1, N, dtype=torch.bool, device=device)
            is_src[0, sp] = True
            # the leaf has to be the embedding tensor itself: Subject sets
            # requires_grad_(False) on every parameter, so nn.Embedding's output does
            # not carry a graph and retain_grad would refuse.  Same manual path as
            # t61_blockA.sites_forward.
            E_tok = table[idt].clone().requires_grad_(True)
            h = net.proj(E_tok)
            h = h + is_src.unsqueeze(-1).to(h.dtype) * net.source_vec
            h = h * pad.unsqueeze(-1).to(h.dtype)
            kp = ~pad
            site_t = None
            for i, layer in enumerate(net.encoder.layers):
                h = layer(h, src_key_padding_mask=kp)
                if (i + 1) == L:
                    h.retain_grad()
                    site_t = h
            pred = net.head(net.norm(h)).squeeze(-1)
            for j in tsel:
                if site_t.grad is not None:
                    site_t.grad = None
                pred[0, int(j)].backward(retain_graph=True)
                g = site_t.grad[0, sp].detach().float().cpu().numpy()
                ng = float(np.linalg.norm(g))
                if ng > 0:
                    frac.append(float((np.linalg.norm(Q.T @ g) / ng) ** 2))
                    rfrac.append(float((np.linalg.norm(Qr.T @ g) / ng) ** 2))
                    gnorms.append(ng)
        assert gnorms and float(np.mean(gnorms)) > 0.0, (
            f"grad_fraction/{site}: grad_norm_mean == 0 -- §13 pad-mask failure")
        out[site] = {"grad_fraction_in_probe_subspace": float(np.mean(frac)),
                     "sd": float(np.std(frac)), "n_grads": len(frac),
                     "grad_norm_mean": float(np.mean(gnorms)),
                     "random_3d_subspace_measured": float(np.mean(rfrac)),
                     "chance_3_of_128": 3.0 / 128.0}
    return out


def run(subject, acts_name, n_windows, batch, device, seed=61, dump=None):
    key, role, _ = T61.SUBJECTS[subject]
    sub = C.Subject(key, device=device)
    net = sub.net
    corpus, wprov = C.windows(T61.EVAL_WHICH)
    z = np.load(T60_ACTS / "sites.npz")
    cid = z["cid"]
    Y = {"pos_vs_setmean": z["y_pos_vs_setmean"], "source_rel_xyz": z["y_source_rel_xyz"]}

    D = {"centroid@L1": fit_direction(acts_name, "L1", "pos_vs_setmean", cid, Y),
         "centroid@L4": fit_direction(acts_name, "L4", "pos_vs_setmean", cid, Y),
         "srcrel@L1":   fit_direction(acts_name, "L1", "source_rel_xyz", cid, Y)}
    A = D["centroid@L1"]["Winv"] * D["centroid@L1"]["sigma"][:, None]
    B = D["srcrel@L1"]["Winv"] * D["srcrel@L1"]["sigma"][:, None]
    QA, _ = np.linalg.qr(A); QB, _ = np.linalg.qr(B)
    overlap = {"per_axis_cosine": [float(np.dot(A[:, k], B[:, k])
                                        / (np.linalg.norm(A[:, k])
                                           * np.linalg.norm(B[:, k]))) for k in range(3)],
               "principal_cosines": [float(x) for x in
                                     np.linalg.svd(QA.T @ QB, compute_uv=False)]}

    idx = CityIndex.load(ROOT / "data" / "cache" / C.FRAME)
    if idx.n != C.V_EXPECT:
        raise SystemExit(f"V={idx.n}, expected {C.V_EXPECT}")
    xyz = idx.xyz

    # ARMS: (name, direction key, layer, construction, kappa)
    ARMS = [("pinv_L1", "centroid@L1", 1, "pinv", 1.0),
            ("mreg_L1", "centroid@L1", 1, "mreg", 1.0),
            ("rand_L1", "centroid@L1", 1, "rand", 1.0),
            ("pinv_L1_x3", "centroid@L1", 1, "pinv", 3.0),
            ("pinv_L1_x10", "centroid@L1", 1, "pinv", 10.0),
            ("pinv_L1_x30", "centroid@L1", 1, "pinv", 30.0),
            ("mreg_L1_x10", "centroid@L1", 1, "mreg", 10.0),
            ("pinv_L4", "centroid@L4", 4, "pinv", 1.0),
            ("mreg_L4", "centroid@L4", 4, "mreg", 1.0),
            ("rand_L4", "centroid@L4", 4, "rand", 1.0),
            ("pinv_srcrel_L1", "srcrel@L1", 1, "pinv", 1.0),
            ("mreg_srcrel_L1", "srcrel@L1", 1, "mreg", 1.0),
            # THE EMPIRICAL RELOCATION DIRECTION.  Take the source slot's ACTUAL L1
            # activation change when a real city ~m km away is substituted, and inject
            # exactly that.  It is not the same experiment as the substitution -- the
            # swap also changes every OTHER token's L1 through attention, and this
            # injects the source slot alone -- which is precisely the question: does the
            # source slot at this site carry the relocation?  A slope near 1 says the
            # site carries it and the probe direction is simply not it; a slope near 0
            # says the relocation is not in that slot at all.
            ("realdir_L1", "centroid@L1", 1, "realdir", 1.0),
            ("realdir_L4", "centroid@L4", 4, "realdir", 1.0),
            ("real_city", None, None, "swap", 1.0)]

    rng = np.random.default_rng(seed)
    rows, t0 = [], time.time()
    n_ex = min(n_windows, corpus.n_examples)
    for s in range(0, n_ex, batch):
        b = np.arange(s, min(s + batch, n_ex))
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
        x_s = xyz[s_ids]
        x_j = xyz[np.clip(ids_np, 0, None)]
        e_hat, n_hat = tangent(x_s)
        gc0 = gc_km(x_s[:, None, :], x_j)
        d_all = gc_km(x_s[:, None, :], xyz[None, :, :])

        for axis in AXES:
            av = e_hat if axis == "east" else n_hat
            for m_km in MAGS_KM:
                x_s2 = relocate(x_s, av, np.full(len(b), m_km))
                dx = x_s2 - x_s
                for arm, dk, layer, kind, kap in ARMS:
                    # the swap-derived arms depend on |m| only (the replacement city is
                    # the nearest real city at that separation, in whatever direction it
                    # lies), so they are scored on one axis and not double-counted.
                    if kind in ("swap", "realdir") and axis != "east":
                        continue
                    if kind in ("swap", "realdir"):
                        pk = np.array([int(np.argmin(np.abs(d_all[i] - abs(m_km))))
                                       for i in range(len(b))])
                        xs2 = xyz[pk]
                        i2 = ids_np.copy(); i2[np.arange(len(b)), sp] = pk
                        i2t = torch.as_tensor(np.clip(i2, 0, None), device=device)
                    if kind == "realdir":
                        spec = D[dk]
                        h0 = residual_at(net, ids, is_src, pad, layer)
                        h1 = residual_at(net, i2t, is_src, pad, layer)
                        ar = torch.arange(len(b), device=device)
                        dreal = (h1[ar, tok] - h0[ar, tok])
                        use = dreal.float().cpu().numpy() * kap
                        km1 = np.exp(forward_inject(
                            net, ids, is_src, pad, layer_after=layer, tok=tok,
                            delta=dreal.to(torch.float32)
                        ).float().cpu().numpy() * C.Y_STD + C.Y_MEAN)
                        dhn = float(np.linalg.norm(use, axis=1).mean())
                        dhr = dhn / spec["act_rms"]
                        wn = float(np.linalg.norm(use @ spec["whiten"], axis=1).mean())
                        # how much of the REAL relocation direction does the probe
                        # direction recover?  cosine against both constructions.
                        dxr = xs2 - x_s
                        pv = (dxr @ spec["Winv"].T) * spec["sigma"][None, :]
                        mv = dxr @ spec["M"].T
                        cs = lambda A_, B_: float(np.mean(
                            (A_ * B_).sum(1) / (np.linalg.norm(A_, axis=1)
                                                * np.linalg.norm(B_, axis=1) + 1e-12)))
                        rows.append({
                            "arm": arm + "__cos", "axis": axis, "mag_km": m_km,
                            "obs": np.array([], np.float32),
                            "pred": np.array([], np.float32),
                            "win": np.array([], np.int64),
                            "cos_pinv": cs(use, pv), "cos_mreg": cs(use, mv),
                            "norm_real": dhn,
                            "norm_pinv": float(np.linalg.norm(pv, axis=1).mean()),
                            "norm_mreg": float(np.linalg.norm(mv, axis=1).mean()),
                            "dh_norm": dhn, "dh_over_act": dhr, "dh_whitened": wn,
                            "whitened_real": spec["whitened_real_norm"]})
                    elif kind == "swap":
                        # the positive control: a REAL city at |m| km, nearest match
                        pk = np.array([int(np.argmin(np.abs(d_all[i] - abs(m_km))))
                                       for i in range(len(b))])
                        xs2 = xyz[pk]
                        i2 = ids_np.copy(); i2[np.arange(len(b)), sp] = pk
                        km1 = np.exp(forward_inject(net, i2t, is_src, pad)
                                     .float().cpu().numpy() * C.Y_STD + C.Y_MEAN)
                        dhn = dhr = wn = float("nan")
                    else:
                        spec = D[dk]
                        if kind == "pinv":
                            use = (dx @ spec["Winv"].T) * spec["sigma"][None, :]
                        elif kind == "mreg":
                            use = dx @ spec["M"].T
                        else:
                            ref = (dx @ spec["Winv"].T) * spec["sigma"][None, :]
                            g = rng.standard_normal(ref.shape)
                            use = g * (np.linalg.norm(ref, axis=1, keepdims=True)
                                       / np.linalg.norm(g, axis=1, keepdims=True))
                        use = use * kap
                        xs2 = x_s2
                        km1 = np.exp(forward_inject(
                            net, ids, is_src, pad, layer_after=layer, tok=tok,
                            delta=torch.as_tensor(use, dtype=torch.float32,
                                                  device=device)
                        ).float().cpu().numpy() * C.Y_STD + C.Y_MEAN)
                        dhn = float(np.linalg.norm(use, axis=1).mean())
                        dhr = dhn / spec["act_rms"]
                        wn = float(np.linalg.norm(use @ spec["whiten"], axis=1).mean())
                    gc1 = gc_km(xs2[:, None, :], x_j)
                    ok = valid & (gc0 > 1.0) & (gc1 > 1.0) & np.isfinite(base_km) \
                        & np.isfinite(km1)
                    if not ok.any():
                        continue
                    rows.append({
                        "arm": arm, "axis": axis, "mag_km": m_km,
                        "obs": (np.log(km1) - np.log(base_km))[ok].astype(np.float32),
                        "pred": (np.log(gc1) - np.log(gc0))[ok].astype(np.float32),
                        "win": np.repeat(b, ok.sum(1)),
                        "dh_norm": dhn, "dh_over_act": dhr,
                        "dh_whitened": wn,
                        "whitened_real": (float("nan") if kind == "swap"
                                          else D[dk]["whitened_real_norm"])})
        # ---------------- the DESTINATION arm ------------------------------------
        # The probe is fitted on DESTINATION tokens (t60_collect keeps `corpus.valid`,
        # which excludes the source), so applying its direction at the SOURCE slot is a
        # transfer the null could be blamed on.  Here the same directions are applied at
        # the slot they were fitted on: displace ONE destination token and read that
        # token's own prediction.  One observable per window instead of 249, so this arm
        # is lower-powered by construction and is a validity check on the arms above
        # rather than the headline.
        dpick = np.array([int(rng.choice(np.nonzero(valid[i])[0]))
                          if valid[i].any() else -1 for i in range(len(b))])
        dok = dpick >= 0
        if dok.any():
            dtok = torch.as_tensor(np.clip(dpick, 0, None), device=device)
            x_d = xyz[ids_np[np.arange(len(b)), np.clip(dpick, 0, None)]]
            e_d, n_d = tangent(x_d)
            gcd0 = gc_km(x_s, x_d)
            base_d = base_km[np.arange(len(b)), np.clip(dpick, 0, None)]
            for axis in AXES:
                av = e_d if axis == "east" else n_d
                for m_km in MAGS_KM:
                    x_d2 = relocate(x_d, av, np.full(len(b), m_km))
                    dxd = x_d2 - x_d
                    gcd1 = gc_km(x_s, x_d2)
                    okd = dok & (gcd0 > 1.0) & (gcd1 > 1.0) & np.isfinite(base_d)
                    if not okd.any():
                        continue
                    for arm, dk, kind in (("pinv_L1_dest", "centroid@L1", "pinv"),
                                          ("mreg_L1_dest", "centroid@L1", "mreg"),
                                          ("rand_L1_dest", "centroid@L1", "rand"),
                                          ("pinv_srcrel_L1_dest", "srcrel@L1", "pinv"),
                                          ("mreg_srcrel_L1_dest", "srcrel@L1", "mreg")):
                        spec = D[dk]
                        if kind == "pinv":
                            use = (dxd @ spec["Winv"].T) * spec["sigma"][None, :]
                        elif kind == "mreg":
                            use = dxd @ spec["M"].T
                        else:
                            ref = (dxd @ spec["Winv"].T) * spec["sigma"][None, :]
                            g = rng.standard_normal(ref.shape)
                            use = g * (np.linalg.norm(ref, axis=1, keepdims=True)
                                       / np.linalg.norm(g, axis=1, keepdims=True))
                        km1 = np.exp(forward_inject(
                            net, ids, is_src, pad, layer_after=1, tok=dtok,
                            delta=torch.as_tensor(use, dtype=torch.float32,
                                                  device=device)
                        ).float().cpu().numpy() * C.Y_STD + C.Y_MEAN)
                        k1 = km1[np.arange(len(b)), np.clip(dpick, 0, None)]
                        rows.append({
                            "arm": arm, "axis": axis, "mag_km": m_km,
                            "obs": (np.log(k1) - np.log(base_d))[okd].astype(np.float32),
                            "pred": (np.log(gcd1) - np.log(gcd0))[okd].astype(np.float32),
                            "win": b[okd],
                            "dh_norm": float(np.linalg.norm(use, axis=1).mean()),
                            "dh_over_act": float(np.linalg.norm(use, axis=1).mean()
                                                 / spec["act_rms"]),
                            "dh_whitened": float(np.linalg.norm(use @ spec["whiten"],
                                                                axis=1).mean()),
                            "whitened_real": spec["whitened_real_norm"]})
        if device == "cuda":
            torch.cuda.empty_cache()

    def agg(sel):
        if not sel:
            return None
        o = np.concatenate([r["obs"] for r in sel]).astype(np.float64)
        p = np.concatenate([r["pred"] for r in sel]).astype(np.float64)
        w = np.concatenate([r["win"] for r in sel])
        m = np.isfinite(o) & np.isfinite(p)
        o, p, w = o[m], p[m], w[m]
        if len(o) < 50 or p.std() == 0:
            return None
        A_ = np.vstack([p, np.ones_like(p)]).T
        c, *_ = np.linalg.lstsq(A_, o, rcond=None)
        r2 = float(1 - ((o - A_ @ c) ** 2).sum() / ((o - o.mean()) ** 2).sum())
        uq = np.unique(w); by = {u: np.nonzero(w == u)[0] for u in uq}
        rg = np.random.default_rng(7); bs = []
        for _ in range(300):
            ii = np.concatenate([by[u] for u in rg.choice(uq, len(uq), replace=True)])
            AA = np.vstack([p[ii], np.ones(len(ii))]).T
            cc, *_ = np.linalg.lstsq(AA, o[ii], rcond=None)
            bs.append(cc[0])
        return {"slope": float(c[0]), "intercept": float(c[1]), "fit_r2": r2,
                "ci_lo": float(np.percentile(bs, 2.5)),
                "ci_hi": float(np.percentile(bs, 97.5)),
                "corr": float(np.corrcoef(p, o)[0, 1]),
                "n": int(len(o)), "n_windows": int(len(uq)),
                "obs_sd": float(o.std()), "pred_sd": float(p.std())}

    arms = [a[0] for a in ARMS] + ["pinv_L1_dest", "mreg_L1_dest", "rand_L1_dest",
                                   "pinv_srcrel_L1_dest", "mreg_srcrel_L1_dest"]
    res = {"overall": {}, "by_mag": {}, "by_axis": {}, "by_sign": {}, "cosines": {}}
    for a in ("realdir_L1", "realdir_L4"):
        cr = [r for r in rows if r["arm"] == a + "__cos"]
        if cr:
            res["cosines"][a] = {
                "cos_probe_pinv_vs_real": float(np.mean([r["cos_pinv"] for r in cr])),
                "cos_probe_mreg_vs_real": float(np.mean([r["cos_mreg"] for r in cr])),
                "norm_real": float(np.mean([r["norm_real"] for r in cr])),
                "norm_pinv": float(np.mean([r["norm_pinv"] for r in cr])),
                "norm_mreg": float(np.mean([r["norm_mreg"] for r in cr]))}
    rows = [r for r in rows if not r["arm"].endswith("__cos")]
    for a in arms:
        sel = [r for r in rows if r["arm"] == a]
        g = agg(sel)
        if g is None:
            continue
        def _m(kk):
            v = [r[kk] for r in sel if np.isfinite(r[kk])]
            return float(np.mean(v)) if v else float("nan")
        g["dh_over_act"] = _m("dh_over_act")
        g["dh_whitened"] = _m("dh_whitened")
        g["whitened_real_norm"] = _m("whitened_real")
        res["overall"][a] = g
        res["by_mag"][a] = {}
        for mk in MAGS_KM:
            gg = agg([r for r in sel if r["mag_km"] == mk])
            if gg:
                vv = [r["dh_norm"] for r in sel
                      if r["mag_km"] == mk and np.isfinite(r["dh_norm"])]
                gg["dh_norm"] = float(np.mean(vv)) if vv else float("nan")
            res["by_mag"][a][str(mk)] = gg
        res["by_axis"][a] = {ax: agg([r for r in sel if r["axis"] == ax]) for ax in AXES}
        res["by_sign"][a] = {
            f"{ax}_{sg}": agg([r for r in sel if r["axis"] == ax
                               and (r["mag_km"] > 0 if sg == "pos" else r["mag_km"] < 0)])
            for ax in AXES for sg in ("pos", "neg")}

    if dump is not None:
        # a subsample of the raw (predicted, observed) pairs, so the deliverable can show
        # a SCATTER rather than a slope taken on trust.  Written separately from the
        # summary artifact; nothing downstream reads it except the figure.
        keep = ("pinv_L1", "mreg_L1", "rand_L1", "realdir_L1", "real_city",
                "pinv_L4", "pinv_srcrel_L1")
        rg = np.random.default_rng(5)
        blob = {}
        for a_ in keep:
            sel = [r for r in rows if r["arm"] == a_]
            if not sel:
                continue
            o = np.concatenate([r["obs"] for r in sel])
            q = np.concatenate([r["pred"] for r in sel])
            mg = np.concatenate([np.full(len(r["obs"]), r["mag_km"]) for r in sel])
            m_ = np.isfinite(o) & np.isfinite(q)
            o, q, mg = o[m_], q[m_], mg[m_]
            ii = rg.choice(len(o), min(8000, len(o)), replace=False)
            blob[f"{a_}__obs"] = o[ii]
            blob[f"{a_}__pred"] = q[ii]
            blob[f"{a_}__mag"] = mg[ii]
        Path(dump).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(dump, **blob)

    gf = grad_fraction(sub, corpus, D, device)
    return {"subject": subject, "t53_key": key, "prov": sub.prov,
            "trained_on": T61.TRAINED_ON[subject], "evaluated_on": T61.EVALUATED_ON,
            "windows_prov": wprov, "n_windows": n_ex, "displaced_token": "SOURCE",
            "mags_km": list(MAGS_KM), "axes": list(AXES),
            "directions": {k: {kk: v[kk] for kk in ("train_r2", "test_r2", "n_fit",
                                                    "n_eval", "act_rms",
                                                    "whitened_real_norm")}
                           for k, v in D.items()},
            "centroid_vs_srcrel": overlap, "grad_fraction": gf,
            "results": res, "seconds": round(time.time() - t0, 1)}


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--subject", default="model_seed0")
    p.add_argument("--acts", default=None)
    p.add_argument("--windows", type=int, default=200)
    p.add_argument("--batch", type=int, default=20)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", default=None)
    p.add_argument("--dump-points", default=None,
                   help="npz of a (predicted, observed) subsample, for the scatter")
    a = p.parse_args(argv)
    dev = a.device if torch.cuda.is_available() else "cpu"
    r = run(a.subject, a.acts or a.subject, a.windows, a.batch, dev,
            dump=a.dump_points)
    dest = Path(a.out) if a.out else (T61.OUT / "t61_blockB" / f"{a.subject}.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with single_writer(dest):
        dest.write_text(json.dumps(
            {"task": "t61_blockB_causal_L1", "schema": "t61.B.v2",
             "written": time.strftime("%F %T"), "host": socket.gethostname(),
             "pid": os.getpid(), "subject": r}, indent=2, default=float))
    print(f"\n=== {a.subject} probe fits (Task 60's estimator, weights kept) ===")
    for k, v in r["directions"].items():
        print(f"  {k:14s} train R2 {v['train_r2']:+.3f}  test R2 {v['test_r2']:+.3f}")
    ov = r["centroid_vs_srcrel"]
    print(f"  centroid vs source-relative L1 direction: per-axis cos "
          f"{['%.3f' % c for c in ov['per_axis_cosine']]}  principal cos "
          f"{['%.3f' % c for c in ov['principal_cosines']]}")
    print(f"\n=== gradient fraction inside the probe's 3-d readout subspace "
          f"(chance {3/128:.4f}) ===")
    for k, v in r["grad_fraction"].items():
        print(f"  {k:14s} {v['grad_fraction_in_probe_subspace']:.4f} "
              f"(sd {v['sd']:.4f}, n {v['n_grads']})")
    for a, v in r["results"].get("cosines", {}).items():
        print(f"\n=== {a}: the EMPIRICAL relocation direction at that site ===")
        print(f"  cosine(real relocation dh, probe pinv dh)  {v['cos_probe_pinv_vs_real']:+.3f}")
        print(f"  cosine(real relocation dh, probe mreg dh)  {v['cos_probe_mreg_vs_real']:+.3f}")
        print(f"  ||dh||  real {v['norm_real']:.3f}   pinv {v['norm_pinv']:.3f}   "
              f"mreg {v['norm_mreg']:.3f}")
    print(f"\n=== predicted-vs-observed log-distance shift, SOURCE displaced ===")
    print(f"  {'arm':16s} {'slope':>8s} {'95% CI':>18s} {'R2':>7s} {'corr':>7s} "
          f"{'N':>8s} {'|dh|/RMS':>9s} {'whiten':>8s}")
    for k, v in r["results"]["overall"].items():
        print(f"  {k:16s} {v['slope']:8.3f} [{v['ci_lo']:+.3f},{v['ci_hi']:+.3f}] "
              f"{v['fit_r2']:7.3f} {v['corr']:7.3f} {v['n']:8d} "
              f"{v['dh_over_act']:9.3f} {v['dh_whitened']:8.2f}")
    print(f"\nwrote {dest}  [{r['seconds']}s]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
