#!/usr/bin/env python3
"""
Task 55 Block B -- WHERE IN DEPTH the distance function is computed.

§49/§54 establish that the geometry is not in the embedding table and is in the output.
Six layers sit between and nobody has looked. §49's b1 computed the gradient of predicted
distance w.r.t. the INPUT embedding -- one 64-d vector explaining 99.8% of the local
response. This computes the same three signatures at EVERY residual-stream site.

AUTOGRAD, not finite differences: one backward pass from a single target position yields
the gradient w.r.t. every site at once, so porting §49's 316-direction finite-difference
sweep literally would have multiplied cost by ~7 for no gain (the brief's instruction).

SITES, in order. `embed` is the 64-d input embedding and is the one that reproduces §49's
layer-0 reference values; every other site lives in d_model and is NOT dimensionally
comparable to it, which is why the raw PR is reported next to a dimension-normalised PR.
    embed  -> E_tok                    [d_embed]
    L0     -> after proj + source_vec  [d_model]   (pre-encoder residual stream)
    L1..Ln -> after each encoder layer [d_model]
    final  -> after the output LayerNorm

THE THREE SIGNATURES, each with a layer-0 value already on file (§49):
  b1  gradient-set participation ratio.  4.28 at input (table PR 7.17). Collapse toward 1
      with depth = many coordinates becoming one scalar, and the layer it collapses at is
      where distance is computed.
  b2  bearing decodability. At input, ABSENT: region-blocked held-out R^2 -0.147 +/- 0.033
      against a shuffled-bearing control -0.125 +/- 0.021. If bearing becomes decodable at
      layer 2 or 3, that is where relative position is constructed.
  b3  metric scaling slope: log-log slope of ||grad log d|| vs predicted distance.
      -0.712 at input; a true metric is -1.000; null -0.889; pinned -0.296; untrained
      +0.021. Walking toward -1.000 with depth = the metric being assembled.

All gradients are taken w.r.t. the SOURCE position's activation, which is the quantity
§49 b1 differentiated and the only one whose displacement has a common meaning across
sites.

    python3 scripts/t55_blockB.py --subjects transformer_seed0 --windows 40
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
from swm.locks import single_writer                                  # noqa: E402

OUT = ROOT / "runs" / "sep07"

SITE_KEYS = ("site", "d", "pr", "pr_sd", "pr_uncentred", "pr_uncentred_sd",
             "pr_over_d", "slope", "slope_r2", "bearing_r2", "bearing_r2_shuffled",
             "grad_norm_mean", "structurally_zero", "n_grads")


def sites_forward(sub, E_tok, is_source, pad_mask):
    """Forward pass returning (prediction, [(name, tensor), ...]) with the graph attached.

    Transcribed from `t54_common.fwd` for the same reason that one was transcribed from
    `Subject._fwd_transformer`: the Subject methods carry @torch.no_grad() and would
    silently return graph-less tensors (§50a).
    """
    m = sub.net
    if sub.kind == "pairmlp":
        # Set-blind: pred at t is f([e_source ; e_t]); there is no residual stream over
        # tokens, so a per-LAYER sweep is undefined for it. Its hidden activations are
        # per-(source,target) PAIR, not per-token, so "the gradient w.r.t. the source's
        # slot at layer k" has no referent. Only the `embed` site is defined -- and that
        # is the site §49's b1/b2/b3 references were measured at anyway, so the null
        # still discriminates exactly where the brief needs it to. Same asymmetry §50c
        # flagged: a set-blind model cannot take a set-level test.
        B, N, d = E_tok.shape
        src_idx = is_source.float().argmax(dim=1)
        e_src = E_tok[torch.arange(B, device=E_tok.device), src_idx]
        pair = torch.cat([e_src.unsqueeze(1).expand(B, N, d), E_tok], dim=-1)
        out = m.mlp(pair.reshape(B * N, 2 * d)).squeeze(-1).reshape(B, N)
        E_tok.retain_grad()
        return out, [("embed", E_tok)]
    sites = [("embed", E_tok)]
    h = m.proj(E_tok)
    h = h + is_source.unsqueeze(-1).to(h.dtype) * m.source_vec
    h = h * pad_mask.unsqueeze(-1).to(h.dtype)
    sites.append(("L0", h))
    kp = ~pad_mask
    for i, layer in enumerate(m.encoder.layers):
        h = layer(h, src_key_padding_mask=kp)
        sites.append((f"L{i+1}", h))
    h = m.norm(h)
    sites.append(("final", h))
    for _, t in sites:
        t.retain_grad()
    return m.head(h).squeeze(-1), sites


def participation_ratio(G, centre: bool):
    """PR of a gradient set: (sum lam)^2 / sum lam^2 of the second-moment spectrum.

    BOTH conventions are reported, because they answer different questions and §49 does
    not state which it used. Uncentred PR counts the shared mean direction as a dimension
    and is the standard "effective dimensionality of a set of vectors"; centred PR asks
    how many dimensions the gradient VARIES in across targets. A set of near-identical
    vectors has uncentred PR ~1 and centred PR ~1 for different reasons, so the pair is
    what distinguishes "one direction" from "one direction plus noise".
    """
    if G.shape[0] < 2:
        return float("nan")
    X = G - G.mean(0, keepdims=True) if centre else G
    lam = np.linalg.svd(X, compute_uv=False) ** 2
    s = lam.sum()
    return float(s * s / (lam ** 2).sum()) if s > 0 else float("nan")


def loglog_slope(x, y):
    ok = (x > 0) & (y > 0) & np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 10:
        return float("nan"), float("nan")
    lx, ly = np.log(x[ok]), np.log(y[ok])
    A = np.vstack([lx, np.ones_like(lx)]).T
    coef, *_ = np.linalg.lstsq(A, ly, rcond=None)
    pred = A @ coef
    ss = ((ly - ly.mean()) ** 2).sum()
    r2 = 1.0 - ((ly - pred) ** 2).sum() / ss if ss > 0 else float("nan")
    return float(coef[0]), float(r2)


def blocked_bearing_r2(G, bearing, region, rng, n_folds=5, ridge=1e3):
    """Region-BLOCKED held-out R^2 for predicting (cos, sin) of bearing from the gradient.

    Blocked by the TARGET city's region, so no region appears in both train and test --
    the same discipline §49 b2 used, and the reason its input-layer answer was allowed to
    be 'absent' rather than 'weak'.
    """
    regs = np.unique(region)
    if len(regs) < 2:
        return float("nan")
    rng.shuffle(regs)
    folds = np.array_split(regs, min(n_folds, len(regs)))
    Y = np.stack([np.cos(bearing), np.sin(bearing)], 1)
    num = den = 0.0
    for f in folds:
        te = np.isin(region, f)
        tr = ~te
        if tr.sum() < 20 or te.sum() < 5:
            continue
        Xtr, Xte = G[tr], G[te]
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
        Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
        Xtr = np.hstack([Xtr, np.ones((Xtr.shape[0], 1))])
        Xte = np.hstack([Xte, np.ones((Xte.shape[0], 1))])
        A = Xtr.T @ Xtr + ridge * np.eye(Xtr.shape[1])
        W = np.linalg.solve(A, Xtr.T @ Y[tr])
        P = Xte @ W
        num += ((Y[te] - P) ** 2).sum()
        den += ((Y[te] - Y[tr].mean(0)) ** 2).sum()
    return float(1.0 - num / den) if den > 0 else float("nan")


def bearings(latlon, s, t):
    """Initial great-circle bearing from city s to city t, radians."""
    la1, lo1 = np.radians(latlon[s, 0]), np.radians(latlon[s, 1])
    la2, lo2 = np.radians(latlon[t, 0]), np.radians(latlon[t, 1])
    dlo = lo2 - lo1
    return np.arctan2(np.sin(dlo) * np.cos(la2),
                      np.cos(la1) * np.sin(la2) - np.sin(la1) * np.cos(la2) * np.cos(dlo))


def run_subject(name, n_windows, n_targets, device, seed=0):
    sub = C.Subject(name, device=device)
    corpus, wprov = C.windows("seenwin")
    W = C.world()
    latlon, region = W["latlon"], W["region"]
    rng = np.random.default_rng(seed)

    table = torch.as_tensor(sub.table, dtype=torch.float32, device=sub.device)
    per_site = {}
    t0 = time.time()
    n_used = 0

    for wi in range(min(n_windows, corpus.n_examples)):
        ids = np.asarray(corpus.city_ids[wi])
        # `corpus.valid` is documented in swm/dataset.py as "reachable, non-source,
        # non-pad" -- it EXCLUDES the source, so it is the TARGET mask, not the padding
        # mask. Using it as pad_mask zeroes the source token and masks it out of
        # attention, which makes d(pred)/d(source activation) identically zero at every
        # site. That is what the first pilot measured. The padding mask is `n`.
        n_real = int(np.asarray(corpus.n)[wi])
        pad = np.zeros(len(ids), bool); pad[:n_real] = True
        valid = np.asarray(corpus.valid[wi]).astype(bool)
        src_pos = int(np.asarray(corpus.source_pos)[wi])
        cand = np.where(valid)[0]
        cand = cand[cand != src_pos]
        if len(cand) < 8:
            continue
        tsel = rng.choice(cand, size=min(n_targets, len(cand)), replace=False)

        N = len(ids)
        idt = torch.as_tensor(ids, dtype=torch.long, device=sub.device)
        E_tok = table[idt].unsqueeze(0).clone().requires_grad_(True)
        is_source = torch.zeros(1, N, dtype=torch.bool, device=sub.device)
        is_source[0, src_pos] = True
        pad_mask = torch.as_tensor(pad, device=sub.device).unsqueeze(0)

        pred, sites = sites_forward(sub, E_tok, is_source, pad_mask)
        pred_km = np.exp(pred.detach().cpu().numpy()[0] * C.Y_STD + C.Y_MEAN)

        grads = {nm: [] for nm, _ in sites}
        for j in tsel:
            for _, t in sites:
                if t.grad is not None:
                    t.grad = None
            pred[0, int(j)].backward(retain_graph=True)
            for nm, t in sites:
                grads[nm].append(t.grad[0, src_pos].detach().cpu().numpy().copy())

        b = bearings(latlon, ids[src_pos], ids[tsel])
        d_km = pred_km[tsel]
        for nm, _ in sites:
            G = np.stack(grads[nm])
            e = per_site.setdefault(nm, {"G": [], "d": [], "bear": [], "reg": [],
                                         "pr": [], "pru": []})
            e["pr"].append(participation_ratio(G, True))
            e["pru"].append(participation_ratio(G, False))
            e["G"].append(G); e["d"].append(d_km); e["bear"].append(b)
            e["reg"].append(region[ids[tsel]])
        n_used += 1

    rows = []
    for nm, e in per_site.items():
        G = np.concatenate(e["G"]); d = np.concatenate(e["d"])
        bear = np.concatenate(e["bear"]); reg = np.concatenate(e["reg"])
        # ||grad log d||: the model emits normalised log, so log d = y*Y_STD + Y_MEAN
        gn = np.linalg.norm(G, axis=1) * C.Y_STD
        slope, r2 = loglog_slope(d, gn)
        r2_true = blocked_bearing_r2(G, bear, reg, np.random.default_rng(7))
        perm = np.random.default_rng(11).permutation(len(bear))
        r2_shuf = blocked_bearing_r2(G, bear[perm], reg, np.random.default_rng(7))
        pr = np.array(e["pr"], float); pru = np.array(e["pru"], float)
        gmean = float(np.mean(gn))
        # A site whose source-gradient is identically zero is STRUCTURALLY zero, not
        # missing: after the last encoder layer the head is position-wise, so pred[j]
        # depends on h[j] alone and the source slot cannot influence it. Flagged so the
        # reader does not read a NaN as a failed measurement.
        rows.append({"site": nm, "d": int(G.shape[1]),
                     "pr": float(np.nanmean(pr)), "pr_sd": float(np.nanstd(pr)),
                     "pr_uncentred": float(np.nanmean(pru)),
                     "pr_uncentred_sd": float(np.nanstd(pru)),
                     "pr_over_d": float(np.nanmean(pr) / G.shape[1]),
                     "slope": slope, "slope_r2": r2,
                     "bearing_r2": r2_true, "bearing_r2_shuffled": r2_shuf,
                     "grad_norm_mean": gmean,
                     "structurally_zero": bool(gmean == 0.0),
                     "n_grads": int(G.shape[0])})
    return {"subject": name, "prov": sub.prov, "windows_prov": wprov,
            "n_windows_used": n_used, "n_targets_per_window": n_targets,
            "seconds": round(time.time() - t0, 1), "sites": rows}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--subjects", nargs="+",
                   default=["transformer_seed0", "transformer_seed1",
                            "transformer_seed2", "pairmlp_seed0", "untrained",
                            "pinned_seed0"])
    p.add_argument("--windows", type=int, default=40)
    p.add_argument("--targets", type=int, default=24)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", default=str(OUT / "t55_blockB_depth.json"))
    a = p.parse_args(argv)

    res, t0 = {}, time.time()
    for s in a.subjects:
        try:
            r = run_subject(s, a.windows, a.targets, a.device)
        except Exception as exc:                      # keep partial results on disk
            print(f"  {s}: FAILED {type(exc).__name__}: {exc}", flush=True)
            res[s] = {"subject": s, "error": f"{type(exc).__name__}: {exc}"}
            continue
        res[s] = r
        print(f"\n=== {s}  ({r['n_windows_used']} windows, {r['seconds']}s) ===",
              flush=True)
        print(f"  {'site':6s} {'d':>4s} {'PRunc':>7s} {'PRctr':>7s} {'slope':>8s} "
              f"{'bearR2':>8s} {'shufR2':>8s} {'|g|':>10s}", flush=True)
        for row in r["sites"]:
            tag = "  <- structurally zero" if row["structurally_zero"] else ""
            print(f"  {row['site']:6s} {row['d']:4d} {row['pr_uncentred']:7.3f} "
                  f"{row['pr']:7.3f} {row['slope']:8.3f} "
                  f"{row['bearing_r2']:8.3f} {row['bearing_r2_shuffled']:8.3f} "
                  f"{row['grad_norm_mean']:10.3e}{tag}", flush=True)
        # write after EVERY subject: partial results must survive a kill
        dest = Path(a.out); dest.parent.mkdir(parents=True, exist_ok=True)
        with single_writer(dest):
            dest.write_text(json.dumps(
                {"task": "t55_blockB_depth_localisation", "site_keys": list(SITE_KEYS),
                 "reference_layer0": {"pr_input": 4.28, "table_pr": 7.17,
                                      "bearing_r2_input": -0.147,
                                      "bearing_r2_input_shuffled": -0.125,
                                      "slope_input": -0.712, "slope_true_metric": -1.000,
                                      "slope_null": -0.889, "slope_pinned": -0.296,
                                      "slope_untrained": 0.021},
                 "subjects": res, "total_seconds": round(time.time() - t0, 1),
                 "complete": len(res) == len(a.subjects)},
                indent=2, default=float))
    print(f"\nwrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
