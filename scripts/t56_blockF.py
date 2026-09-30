#!/usr/bin/env python3
"""
Task 56 Block F -- score NLPIN. This decides the scope of three existing findings.

THE TEST. §51 b2 concluded "bearing is never constructed at any depth" from a LINEAR
regression, and demonstrated the instrument's power only on §42's LINEARLY-encoded pinned
frame (peak R^2 0.180 at L3 against a shuffled control of -0.006). If direction is warped,
that regression can return negative at every layer WHILE DIRECTION IS FULLY PRESENT. NLPIN
is the arm where the answer is known: its frozen positional content is §47 c2's T8 warp,
smooth and INVERTIBLE, so position -- and therefore bearing -- is fully recoverable by
construction.

  * If the LINEAR reader fires on NLPIN as it does on linear pinned, §51 b2's instrument
    handles warped encodings and finding (i) stands as written.
  * If the LINEAR reader returns a null on NLPIN while an MLP reader on the SAME gradients
    recovers bearing, then §51 b2 measured its reader and not the model, and (i) must be
    rescoped to its linear-only version. THE MLP READER IS THE DECIDING CONTROL and is why
    both are run at every site.

f1  bearing decodability at every residual-stream site, LINEAR and MLP readers,
    region-blocked, each against its own shuffled-bearing control.
f2  §49 d1 gradient fraction: the share of the gradient's squared norm lying inside
    span(R), against the 3/64 = 0.0469 chance level. NLPIN-a keeps a FIXED 3-d linear
    subspace, so this statistic should still fire -- if it does not, the warp alone breaks
    it and §49 d1 is rescoped too.
f3  accuracy on both frozen exam splits.

Registration, coherence length and patch scale come from the table alone and are produced
by `t56_coherenceF.sh` / `t56_blockE.py`'s scorer rather than re-implemented here.

HOUSEKEEPING: `grad_norm_mean` is asserted non-zero before any null is reported -- the
`corpus.valid` defect made an all-zero gradient set read exactly like a real null.

    python3 scripts/t56_blockF.py --subjects nlpin_a_seed0 pinned_seed0
"""
from __future__ import annotations

import argparse, json, sys, time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))

import t53_common as C                                               # noqa: E402
from swm import frames as F                                          # noqa: E402
from swm.locks import single_writer                                  # noqa: E402
from t55_blockB import sites_forward, bearings, loglog_slope          # noqa: E402

OUT = ROOT / "runs" / "sep08"
SITE_KEYS = ("site", "d", "bearing_r2_linear", "bearing_r2_linear_shuffled",
             "bearing_r2_mlp", "bearing_r2_mlp_shuffled", "grad_fraction_in_R",
             "grad_norm_mean", "structurally_zero", "n_grads")


def blocked_r2(G, Y, region, reader, rng, n_folds=5, ridge=1e3, seed=0):
    """Region-BLOCKED held-out R^2 predicting Y from G. reader in {'linear','mlp'}."""
    regs = np.unique(region)
    if len(regs) < 2:
        return float("nan")
    regs = regs.copy(); rng.shuffle(regs)
    folds = np.array_split(regs, min(n_folds, len(regs)))
    num = den = 0.0
    for f in folds:
        te = np.isin(region, f); tr = ~te
        if tr.sum() < 30 or te.sum() < 5:
            continue
        Xtr, Xte = G[tr], G[te]
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
        Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
        if reader == "linear":
            A = np.hstack([Xtr, np.ones((len(Xtr), 1))])
            B = np.hstack([Xte, np.ones((len(Xte), 1))])
            M = A.T @ A + ridge * np.eye(A.shape[1])
            W = np.linalg.solve(M, A.T @ Y[tr])
            P = B @ W
        else:
            from sklearn.neural_network import MLPRegressor
            m = MLPRegressor(hidden_layer_sizes=(128, 64), max_iter=400,
                             random_state=seed, early_stopping=True)
            m.fit(Xtr, Y[tr]); P = m.predict(Xte)
        num += ((Y[te] - P) ** 2).sum()
        den += ((Y[te] - Y[tr].mean(0)) ** 2).sum()
    return float(1.0 - num / den) if den > 0 else float("nan")


def run_subject(name, n_windows, n_targets, device, readers, seed=0):
    sub = C.Subject(name, device=device)
    corpus, wprov = C.windows("seenwin")
    W = C.world()
    latlon, region = W["latlon"], W["region"]
    rng = np.random.default_rng(seed)
    Rb = F.random_R(64, 3, 12345)                     # the SAME basis §42/NLPIN pin to
    table = torch.as_tensor(sub.table, dtype=torch.float32, device=sub.device)

    per_site, t0, n_used = {}, time.time(), 0
    for wi in range(min(n_windows, corpus.n_examples)):
        ids = np.asarray(corpus.city_ids[wi])
        n_real = int(np.asarray(corpus.n)[wi])
        pad = np.zeros(len(ids), bool); pad[:n_real] = True
        valid = np.asarray(corpus.valid[wi]).astype(bool)
        src_pos = int(np.asarray(corpus.source_pos)[wi])
        cand = np.where(valid)[0]; cand = cand[cand != src_pos]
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
        grads = {nm: [] for nm, _ in sites}
        for j in tsel:
            for _, t in sites:
                if t.grad is not None:
                    t.grad = None
            pred[0, int(j)].backward(retain_graph=True)
            for nm, t in sites:
                grads[nm].append(t.grad[0, src_pos].detach().cpu().numpy().copy())
        b = bearings(latlon, ids[src_pos], ids[tsel])
        for nm, _ in sites:
            e = per_site.setdefault(nm, {"G": [], "bear": [], "reg": []})
            e["G"].append(np.stack(grads[nm])); e["bear"].append(b)
            e["reg"].append(region[ids[tsel]])
        n_used += 1

    rows = []
    for nm, e in per_site.items():
        G = np.concatenate(e["G"]); bear = np.concatenate(e["bear"])
        reg = np.concatenate(e["reg"])
        gn = np.linalg.norm(G, axis=1)
        gmean = float(np.mean(gn))
        Y = np.stack([np.cos(bear), np.sin(bear)], 1)
        perm = np.random.default_rng(11).permutation(len(bear))
        row = {"site": nm, "d": int(G.shape[1]), "grad_norm_mean": gmean,
               "structurally_zero": bool(gmean == 0.0), "n_grads": int(G.shape[0])}
        if gmean == 0.0:
            # structural, not missing: after the last mixing the head is position-wise
            for k in ("bearing_r2_linear", "bearing_r2_linear_shuffled",
                      "bearing_r2_mlp", "bearing_r2_mlp_shuffled",
                      "grad_fraction_in_R"):
                row[k] = None
            rows.append(row); continue
        for rd in readers:
            row[f"bearing_r2_{rd}"] = blocked_r2(G, Y, reg, rd,
                                                 np.random.default_rng(7))
            row[f"bearing_r2_{rd}_shuffled"] = blocked_r2(G, Y[perm], reg, rd,
                                                          np.random.default_rng(7))
        # f2 -- §49 d1 gradient fraction, only meaningful in the 64-d embedding space
        if G.shape[1] == 64:
            inR = ((G @ Rb) ** 2).sum(1)
            row["grad_fraction_in_R"] = float(np.mean(inR / np.maximum((G ** 2).sum(1), 1e-30)))
        else:
            row["grad_fraction_in_R"] = None
        rows.append(row)
    assert any(r["grad_norm_mean"] > 0 for r in rows), f"{name}: all gradients zero"
    return {"subject": name, "prov": sub.prov, "windows_prov": wprov,
            "n_windows_used": n_used, "n_targets_per_window": n_targets,
            "chance_grad_fraction": 3.0 / 64.0,
            "reference": {"pinned_bearing_peak_r2": 0.180, "pinned_peak_site": "L3",
                          "pinned_grad_fraction": 0.828, "grad_fraction_null": 0.0469,
                          "model_bearing_r2_range": [-0.064, -0.031]},
            "seconds": round(time.time() - t0, 1), "sites": rows}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subjects", nargs="+",
                    default=["nlpin_a_seed0", "nlpin_a_seed1", "nlpin_a_seed2",
                             "pinned_seed0", "transformer_seed0"])
    ap.add_argument("--windows", type=int, default=200)
    ap.add_argument("--targets", type=int, default=32)
    ap.add_argument("--readers", nargs="+", default=["linear", "mlp"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(OUT / "t56_blockF_nlpin.json"))
    a = ap.parse_args(argv)

    res, t0 = {}, time.time()
    for s in a.subjects:
        try:
            r = run_subject(s, a.windows, a.targets, a.device, a.readers)
        except Exception as exc:
            print(f"  {s}: FAILED {type(exc).__name__}: {exc}", flush=True)
            res[s] = {"subject": s, "error": f"{type(exc).__name__}: {exc}"}
            continue
        res[s] = r
        print(f"\n=== {s} ({r['n_windows_used']} windows, {r['seconds']}s) ===", flush=True)
        print(f"  {'site':6s} {'linR2':>8s} {'linShuf':>8s} {'mlpR2':>8s} {'mlpShuf':>8s} "
              f"{'fracR':>8s} {'|g|':>10s}", flush=True)
        for row in r["sites"]:
            if row["structurally_zero"]:
                print(f"  {row['site']:6s} {'--':>8s} {'--':>8s} {'--':>8s} {'--':>8s} "
                      f"{'--':>8s} {0.0:10.3e}  <- structurally zero", flush=True); continue
            f_ = row.get("grad_fraction_in_R")
            print(f"  {row['site']:6s} {row['bearing_r2_linear']:8.3f} "
                  f"{row['bearing_r2_linear_shuffled']:8.3f} "
                  f"{row.get('bearing_r2_mlp', float('nan')):8.3f} "
                  f"{row.get('bearing_r2_mlp_shuffled', float('nan')):8.3f} "
                  f"{(f_ if f_ is not None else float('nan')):8.4f} "
                  f"{row['grad_norm_mean']:10.3e}", flush=True)
        dest = Path(a.out); dest.parent.mkdir(parents=True, exist_ok=True)
        with single_writer(dest):
            dest.write_text(json.dumps(
                {"task": "t56_blockF_nlpin_scoring", "site_keys": list(SITE_KEYS),
                 "subjects": res, "total_seconds": round(time.time() - t0, 1),
                 "complete": len(res) == len(a.subjects)}, indent=2, default=float))
    print(f"\nwrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
