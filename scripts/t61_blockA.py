#!/usr/bin/env python3
"""
Task 61 Block A -- THE GRADIENT WALK, RUN THROUGH THE CALIBRATION LADDER.

§51 b3 measured the log-log slope of ||grad log d-hat|| against separation at every
residual-stream site and found it walking from -0.792 (embed) toward -1.351 (L5),
crossing the true-metric value of -1.000 between L2 and L3.  That is now the project's
primary depth evidence and it has never been run against a foil.  Tasks 58, 59 and 60
each calibrated an instrument and each found it degenerate where it was being quoted.

WHAT IS NEW HERE, against t55_blockB.py:
  * the ladder            -- T1 / T3-50 / NLPIN-b / T6-frozen / T6-perm, none ever run
  * heldwin, not seenwin  -- the brief's operating point (t28_heldwin)
  * TRUE separation       -- §51 regressed on the model's own PREDICTION; all three
                             regressors (travel label, great circle, prediction) are
                             computed in every cell so the two are comparable
  * fit quality           -- log-log R2 in every cell; a slope off a bad fit is void
  * a CI                  -- 300x window-level bootstrap, the window being the unit of
                             independence
  * batched backward      -- B windows share one forward; the backward on
                             sum_b pred[b, j_b] gives each window its own source
                             gradient, since window b's output depends only on row b.
                             ~40x fewer graph traversals than the per-window loop.

THE §13 GRADIENT ASSERTION.  `corpus.valid` is the TARGET mask (it excludes the source),
and passing it as a pad mask zeroes d(pred)/d(source) at every site silently -- producing
exactly the flat profile a null produces.  `grad_norm_mean` is asserted non-zero for
every non-structurally-zero site before any slope is reported.

    scripts/gpurun python scripts/t61_blockA.py --subjects model_seed0 --windows 300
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
from swm.locks import single_writer                                     # noqa: E402

REGRESSORS = ("travel_km", "gc_km", "pred_km")


# ----------------------------------------------------------------- forward with graph
def sites_forward(sub, E_tok, is_source, pad_mask):
    """[(name, tensor), ...] with the graph attached, plus the prediction.

    Transcribed from t55_blockB.sites_forward for the reason that one was transcribed
    from t54_common.fwd: the Subject methods carry @torch.no_grad() and would silently
    hand back graph-less tensors (§50a).
    """
    m = sub.net
    if sub.kind == "pairmlp":
        import torch.nn as nn
        B, N, d = E_tok.shape
        src_idx = is_source.float().argmax(dim=1)
        e_src = E_tok[torch.arange(B, device=E_tok.device), src_idx]
        pair = torch.cat([e_src.unsqueeze(1).expand(B, N, d), E_tok], dim=-1)
        h = pair.reshape(B * N, 2 * d)
        # The set-blind asymmetry, stated rather than worked around (§50c, §51's note).
        # Hidden activations are per-(source,destination) PAIR, not per-token, so "the
        # gradient w.r.t. the SOURCE's slot at layer k" HAS NO REFERENT past the input.
        # The brief asks for input/h1/h2/h3 anyway, so the hidden sites are read at the
        # PAIR's own slot (slot kind "pair") while the input site is read at the source
        # token's slot (kind "source"), which is the one directly comparable to the
        # transformer's.  The kinds are recorded per row so the table cannot silently
        # compare two different quantities.
        sites = [("embed", E_tok, "source")]
        k = 0
        for mod in m.mlp:
            h = mod(h)
            if isinstance(mod, nn.GELU):
                k += 1
                sites.append((f"h{k}", h, "pair"))
        for _, t, _k in sites:
            t.retain_grad()
        return h.squeeze(-1).reshape(B, N), sites
    sites = [("embed", E_tok, "source")]
    h = m.proj(E_tok)
    h = h + is_source.unsqueeze(-1).to(h.dtype) * m.source_vec
    h = h * pad_mask.unsqueeze(-1).to(h.dtype)
    sites.append(("L0", h, "source"))
    kp = ~pad_mask
    for i, layer in enumerate(m.encoder.layers):
        h = layer(h, src_key_padding_mask=kp)
        sites.append((f"L{i+1}", h, "source"))
    h = m.norm(h)
    sites.append(("final", h, "source"))
    for _, t, _k in sites:
        t.retain_grad()
    return m.head(h).squeeze(-1), sites


def run_subject(name, n_windows, n_targets, batch, device, seed=0, which=None):
    key, role, block = T61.SUBJECTS[name]
    sub = C.Subject(key, device=device)
    corpus, wprov = C.windows(which or T61.EVAL_WHICH)
    rng = np.random.default_rng(seed)
    table = torch.as_tensor(sub.table, dtype=torch.float32, device=sub.device)

    n_ex = min(n_windows, corpus.n_examples)
    ex_idx = np.arange(n_ex)                 # the first n windows, in file order
    store, n_used, t0 = {}, 0, time.time()

    for s in range(0, n_ex, batch):
        bidx = ex_idx[s:s + batch]
        N = int(np.asarray(corpus.n)[bidx].max())
        ids = corpus.city_ids[bidx, :N].astype(np.int64)
        pad_np = ids >= 0
        src_pos = np.asarray(corpus.source_pos)[bidx].astype(np.int64)
        valid = np.asarray(corpus.valid)[bidx, :N].astype(bool)

        # per-window target draw: n_targets labelled, non-source destinations
        picks = []
        for b in range(len(bidx)):
            cand = np.nonzero(valid[b] & np.isfinite(corpus.log_dist[bidx[b], :N]))[0]
            cand = cand[cand != src_pos[b]]
            if len(cand) < 8:
                picks.append(None)
                continue
            picks.append(rng.choice(cand, size=min(n_targets, len(cand)),
                                    replace=False))
        keep = [b for b, p in enumerate(picks) if p is not None]
        if not keep:
            continue
        T = min(len(picks[b]) for b in keep)
        keep = np.asarray(keep)

        idt = torch.as_tensor(np.clip(ids, 0, None), dtype=torch.long, device=sub.device)
        E_tok = table[idt].clone().requires_grad_(True)
        is_source = torch.zeros(len(bidx), N, dtype=torch.bool, device=sub.device)
        is_source[torch.arange(len(bidx)), torch.as_tensor(src_pos)] = True
        pad_mask = torch.as_tensor(pad_np, device=sub.device)

        pred, sites = sites_forward(sub, E_tok, is_source, pad_mask)
        pred_km = np.exp(pred.detach().float().cpu().numpy() * C.Y_STD + C.Y_MEAN)
        arange_b = torch.as_tensor(keep, device=sub.device)
        srcs = torch.as_tensor(src_pos[keep], device=sub.device)

        for t in range(T):
            jnp_ = np.array([picks[b][t] for b in keep])
            jj = torch.as_tensor(jnp_, device=sub.device)
            for _, tens, _k in sites:
                tens.grad = None
            pred[arange_b, jj].sum().backward(retain_graph=(t < T - 1))
            for nm, tens, slot in sites:
                if tens.grad is None:
                    raise SystemExit(f"{name}/{nm}: grad is None -- site detached")
                gt = tens.grad
                if gt.dim() == 2 and sub.kind == "pairmlp" and slot == "pair":
                    gt = gt.view(len(bidx), N, -1)       # [B*N, H] -> [B, N, H]
                idxr = srcs if slot == "source" else jj
                g = gt[arange_b, idxr].detach().float().cpu().numpy().copy()
                e = store.setdefault(nm, {"G": [], "w": [], "travel": [], "gc": [],
                                          "pred": [], "slot": slot})
                e["G"].append(g)
                e["w"].append(bidx[keep])
                e["travel"].append(np.exp(corpus.log_dist[bidx[keep], jnp_]
                                          .astype(np.float64)))
                e["gc"].append(corpus.gc_km[bidx[keep], jnp_].astype(np.float64))
                e["pred"].append(pred_km[keep, jnp_])
        n_used += len(keep)
        del pred, sites, E_tok
        if sub.device == "cuda":
            torch.cuda.empty_cache()

    n_layers = (len(sub.net.encoder.layers) if sub.kind != "pairmlp" else -1)
    rows = []
    for nm, e in store.items():
        G = np.concatenate(e["G"]); win = np.concatenate(e["w"])
        gn = np.linalg.norm(G, axis=1) * C.Y_STD         # ||grad log d-hat||
        gmean = float(np.mean(gn))
        # The source slot at site k can reach pred[j!=src] only if an ATTENTION layer
        # still lies between them.  The head is position-wise, so after the last encoder
        # layer -- site `L6` for this 6-layer body, and `final` after the output LayerNorm
        # -- pred[j] depends on h[j] alone and d(pred)/d(source slot) is IDENTICALLY ZERO
        # by construction.  That is a structural property of the architecture, not a
        # failed measurement, and it means the gradient walk has SEVEN readable sites
        # (embed, L0, L1..L5) where the depth probe has seven DIFFERENT ones
        # (embedding=L0, L1..L6).  §51 b3's published table stops at L5 for this reason.
        # Everywhere else a zero is the §13 pad-mask defect and the assertion fires.
        structural = nm in ("final", f"L{n_layers}")
        if not structural:
            assert gmean > 0.0, (f"{name}/{nm}: grad_norm_mean == 0 -- the §13 pad-mask "
                                 f"failure. Refusing to report a slope.")
        # A second degenerate case, distinct from the zero one and just as important to
        # label: the pair MLP's LAST hidden site feeds a single Linear(->1), so
        # d(pred)/d(h3) is that layer's weight vector for EVERY pair.  ||grad|| is then
        # constant, the log-log regressand has no variance, and the "slope 0.000" it
        # returns is an identity, not a reading.
        rel_sd = float(np.std(gn) / gmean) if gmean > 0 else 0.0
        row = {"site": nm, "site_alias": T61.alias(nm), "d": int(G.shape[1]),
               "slot": e["slot"],
               "grad_norm_mean": gmean, "grad_norm_min": float(gn.min()),
               "grad_norm_rel_sd": rel_sd,
               "structurally_zero": bool(gmean == 0.0),
               "structurally_constant": bool(gmean > 0 and rel_sd < 1e-9),
               "n_pairs": int(len(gn)),
               "n_windows": int(len(np.unique(win)))}
        for reg, kk in (("travel_km", "travel"), ("gc_km", "gc"), ("pred_km", "pred")):
            x = np.concatenate(e[kk])
            slope, r2, nfit = T61.loglog_slope(x, gn)
            lo, hi = (float("nan"), float("nan"))
            if np.isfinite(slope):
                lo, hi, _ = T61.window_bootstrap_slope(x, gn, win)
            ok = (x > 0) & (gn > 0) & np.isfinite(x) & np.isfinite(gn)
            row[reg] = {
                "slope": slope, "fit_r2": r2, "ci_lo": lo, "ci_hi": hi, "n_fit": nfit,
                "sep_lo_km": float(np.min(x[ok])) if ok.any() else float("nan"),
                "sep_hi_km": float(np.max(x[ok])) if ok.any() else float("nan"),
                "sep_p5_km": float(np.percentile(x[ok], 5)) if ok.any() else float("nan"),
                "sep_p95_km": float(np.percentile(x[ok], 95)) if ok.any() else float("nan"),
            }
        rows.append(row)
    order = {n: i for i, n in enumerate(
        ["embed", "L0", "L1", "L2", "L3", "L4", "L5", "L6", "final",
         "h1", "h2", "h3"])}
    rows.sort(key=lambda r: order.get(r["site"], 99))
    return {"subject": name, "t53_key": key, "role": role, "block": block,
            "prov": sub.prov, "trained_on": T61.TRAINED_ON[name],
            "evaluated_on": T61.EVALUATED_ON, "windows_prov": wprov,
            "eval_which": which or T61.EVAL_WHICH,
            "n_windows_used": n_used, "n_targets_per_window": n_targets,
            "seconds": round(time.time() - t0, 1), "sites": rows}


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--subjects", nargs="+", default=list(T61.SUBJECTS))
    p.add_argument("--windows", type=int, default=300)
    p.add_argument("--targets", type=int, default=32)
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--device", default="cuda")
    p.add_argument("--which", default=None)
    p.add_argument("--out", default=None)
    a = p.parse_args(argv)

    T61.OUT.mkdir(parents=True, exist_ok=True)
    dest = Path(a.out) if a.out else (T61.OUT / "t61_blockA"
                                      / f"{a.subjects[0]}.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    res, t0 = {}, time.time()
    for s in a.subjects:
        r = run_subject(s, a.windows, a.targets, a.batch, a.device, which=a.which)
        res[s] = r
        print(f"\n=== {s} [{r['role']}]  {r['n_windows_used']} windows, "
              f"{r['seconds']}s ===", flush=True)
        print(f"  {'site':7s} {'d':>4s} {'N':>7s} {'slope(true)':>12s} {'R2':>6s} "
              f"{'95% CI':>18s} {'slope(pred)':>12s} {'R2':>6s} {'|g|':>10s}", flush=True)
        for row in r["sites"]:
            tv, pd_ = row["travel_km"], row["pred_km"]
            tag = "  <- structurally zero" if row["structurally_zero"] else ""
            print(f"  {row['site']:7s} {row['d']:4d} {row['n_pairs']:7d} "
                  f"{tv['slope']:12.3f} {tv['fit_r2']:6.3f} "
                  f"[{tv['ci_lo']:+.3f},{tv['ci_hi']:+.3f}] "
                  f"{pd_['slope']:12.3f} {pd_['fit_r2']:6.3f} "
                  f"{row['grad_norm_mean']:10.3e}{tag}", flush=True)
        with single_writer(dest):
            dest.write_text(json.dumps(
                {"task": "t61_blockA_gradient_walk", "schema": "t61.A.v1",
                 "written": time.strftime("%F %T"),
                 "host": socket.gethostname(), "pid": os.getpid(),
                 "regressors": list(REGRESSORS),
                 "published_s51_b3": {"embed": -0.792, "L0": -0.646, "L1": -0.931,
                                      "L2": -0.984, "L3": -1.020, "L4": -1.182,
                                      "L5": -1.351, "eval": "seenwin",
                                      "regressor": "pred_km", "true_metric": -1.000},
                 "subjects": res, "total_seconds": round(time.time() - t0, 1),
                 "complete": len(res) == len(a.subjects)}, indent=2, default=float))
    print(f"\nwrote {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
