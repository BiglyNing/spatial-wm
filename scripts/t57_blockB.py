#!/usr/bin/env python3
"""
Task 57 Block B -- BUILD A BEARING READER THAT VALIDATES. GATES BLOCKS C AND D.

§52's nonlinear reader failed on EVERY subject INCLUDING THE KNOWN POSITIVE: R^2 -0.20
to -0.79 on the LINEAR pinned model, where the linear reader already reads +0.180 at L3.
A reader that fails on a known positive is measuring itself. It produced no evidence
either way, and Blocks C and D must not repeat that mistake.

WHAT THIS DOES. It runs §51 b2's bearing measurement -- same gradients, same sites, same
targets -- over a FAMILY of readers (swm.readers) and, crucially, over FOUR PROTOCOLS,
because region blocking has been doing two jobs at once and only one of them is wanted:

  random_row      plain random K-fold over gradient rows. In-distribution, but rows from
                  one source city land on both sides, so city identity can leak.
  random_source   PRIMARY. K-fold GROUPED BY SOURCE CITY: no source appears on both
                  sides, so identity cannot leak, and the reader still operates INSIDE
                  the input range it was fitted on. This is the split the design point
                  in the brief asks for, with the leakage channel closed by grouping
                  rather than by geography.
  shuffled_guard  GUARD. The random_source split, refit against PERMUTED bearings. A
                  wide gap between primary and guard means the reader is decoding; a
                  narrow one means it is memorising.
  region_blocked  SECONDARY. §51/§52's protocol exactly, by TARGET region. It is a
                  leakage guard AND it forces extrapolation, and it is the extrapolation
                  that killed the MLP. Kept, reported, and never quoted as the primary.

Every cell carries `eval_input_outside_fit_range_frac` so the extrapolation burden under
each protocol is VISIBLE rather than inferred, and every reader carries its own
`pred_norm_ratio_p99` so "this reader exploded" is a number.

THE TWO GATES.
  b2  A reader is ADMISSIBLE only if, on the LINEAR pinned model, it recovers bearing at
      or above the linear reader's +0.180 at L3. Reported for every candidate BEFORE any
      reading on NLPIN or on the trained model is quoted anywhere.
  b3  An admissible reader SHOULD also fire on NLPIN-a, where a complete warped frame
      provably exists. If it does, the instrument works and its reading on the model is
      meaningful. If it nulls there while passing b2, warped bearing is undetectable by
      this whole family -- a weaker but honest conclusion, and a LIMIT ON THE PROJECT,
      not a finding about the model.

HOUSEKEEPING, project-wide and non-negotiable. `grad_norm_mean` is asserted non-zero
before any null is reported. The `corpus.valid` defect -- the target mask passed as
pad_mask, zeroing the source gradient -- produced a flat ~0.005 bearing R^2 at every
site, a silent failure in exactly the direction that looks like the expected finding.

Gradients are cached per subject, so re-scoring with another reader costs nothing and a
fresh session can pick up where this one stopped.

    python3 scripts/t57_blockB.py --subjects pinned_seed0 --stage grads
    python3 scripts/t57_blockB.py --subjects pinned_seed0 --stage score
"""
from __future__ import annotations

import argparse, json, os, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from swm import readers as RD                                        # noqa: E402
from swm.locks import single_writer                                  # noqa: E402

OUT = ROOT / "runs" / "sep09" / "t57_blockB"
GRADS = OUT / (os.environ.get("T57_GRAD_DIR") or "grads")
# §51 b2's linear reader, verbatim: ridge 1e3 on standardised gradients with an intercept
# column. Kept as its own reader name so the GATE VALUE (+0.180 at L3 on the pinned arm)
# is reproduced by the same estimator that produced it, not by a near-equivalent.
LEGACY = "ridge1e3"
ALL_READERS = (LEGACY,) + RD.READERS
PROTOCOLS = ("random_source", "random_row", "shuffled_guard", "region_blocked")
GATE_VALUE, GATE_SITE, GATE_SUBJECT = 0.180, "L3", "pinned_seed0"


# ---------------------------------------------------------------- stage 1: gradients
def collect(name, n_windows, n_targets, device, seed=0):
    """§51 b2 / §55 b's gradient collection, imported not re-specified."""
    import torch
    import t53_common as C
    from t55_blockB import sites_forward, bearings

    sub = C.Subject(name, device=device)
    corpus, wprov = C.windows("seenwin")
    W = C.world()
    latlon, region = W["latlon"], W["region"]
    rng = np.random.default_rng(seed)
    table = torch.as_tensor(sub.table, dtype=torch.float32, device=sub.device)
    per_site, n_used, t0 = {}, 0, time.time()

    for wi in range(min(n_windows, corpus.n_examples)):
        ids = np.asarray(corpus.city_ids[wi])
        n_real = int(np.asarray(corpus.n)[wi])
        pad = np.zeros(len(ids), bool); pad[:n_real] = True      # the PADDING mask
        valid = np.asarray(corpus.valid[wi]).astype(bool)        # the TARGET mask
        src_pos = int(np.asarray(corpus.source_pos)[wi])
        cand = np.where(valid)[0]; cand = cand[cand != src_pos]
        if len(cand) < 8:
            continue
        tsel = rng.choice(cand, size=min(n_targets, len(cand)), replace=False)
        idt = torch.as_tensor(ids, dtype=torch.long, device=sub.device)
        E_tok = table[idt].unsqueeze(0).clone().requires_grad_(True)
        is_source = torch.zeros(1, len(ids), dtype=torch.bool, device=sub.device)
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
            e = per_site.setdefault(nm, {"G": [], "bear": [], "reg": [], "src": []})
            e["G"].append(np.stack(grads[nm])); e["bear"].append(b)
            e["reg"].append(region[ids[tsel]])
            e["src"].append(np.full(len(tsel), int(ids[src_pos])))
        n_used += 1

    GRADS.mkdir(parents=True, exist_ok=True)
    payload, meta = {}, {}
    for nm, e in per_site.items():
        G = np.concatenate(e["G"]).astype(np.float32)
        payload[f"{nm}__G"] = G
        payload[f"{nm}__bear"] = np.concatenate(e["bear"]).astype(np.float64)
        payload[f"{nm}__reg"] = np.concatenate(e["reg"]).astype(np.int32)
        payload[f"{nm}__src"] = np.concatenate(e["src"]).astype(np.int64)
        gm = float(np.mean(np.linalg.norm(G.astype(np.float64), axis=1)))
        meta[nm] = {"d": int(G.shape[1]), "n": int(G.shape[0]), "grad_norm_mean": gm,
                    "structurally_zero": bool(gm == 0.0)}
    dest = GRADS / f"{name}.npz"
    with single_writer(dest):
        np.savez_compressed(dest, **payload)
    man = {"task": 57, "block": "B", "unit": "grads", "schema": "t57.b.grads.v1",
           "subject": name, "prov": sub.prov, "windows_prov": wprov,
           "n_windows_used": n_used, "n_targets_per_window": n_targets,
           "sites": meta, "path": str(dest), "host": os.uname().nodename,
           "seconds": round(time.time() - t0, 1),
           "written": time.strftime("%F %T"), "complete": True}
    (GRADS / f"{name}.json").write_text(json.dumps(man, indent=2, default=float))
    print(json.dumps({k: v["grad_norm_mean"] for k, v in meta.items()}, indent=2))
    return man


# ------------------------------------------------------------------- stage 2: scoring
def _folds(protocol, n, src, reg, k=5, seed=7):
    rng = np.random.default_rng(seed)
    if protocol == "region_blocked":
        regs = np.unique(reg); rng.shuffle(regs)
        return [(~np.isin(reg, f), np.isin(reg, f))
                for f in np.array_split(regs, min(k, len(regs)))]
    if protocol == "random_row":
        idx = rng.permutation(n)
        return [(~np.isin(np.arange(n), f), np.isin(np.arange(n), f))
                for f in np.array_split(idx, k)]
    # random_source / shuffled_guard: group by SOURCE CITY
    us = np.unique(src); rng.shuffle(us)
    return [(~np.isin(src, f), np.isin(src, f)) for f in np.array_split(us, k)]


def _r2_multi(y, p):
    ss = ((y - y.mean(0)) ** 2).sum()
    return float(1.0 - ((y - p) ** 2).sum() / ss) if ss > 0 else float("nan")


def score_site(G, bear, reg, src, reader, protocol, seed=7):
    """One (site, reader, protocol) cell. Pooled held-out R^2 over the folds."""
    from swm import frames as F
    n = len(bear)
    b = (bear[np.random.default_rng(11).permutation(n)]
         if protocol == "shuffled_guard" else bear)
    Y = np.stack([np.cos(b), np.sin(b)], 1)
    folds = _folds(protocol, n, src, reg, seed=seed)
    num = den = 0.0
    params, wit, outr, t0 = {}, [], [], time.time()
    for tr, te in folds:
        if tr.sum() < 20 or te.sum() < 5:
            continue
        Xtr, Xte, Ytr, Yte = G[tr], G[te], Y[tr], Y[te]
        if reader == LEGACY:
            mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
            A = np.hstack([(Xtr - mu) / sd, np.ones((tr.sum(), 1))])
            B = np.hstack([(Xte - mu) / sd, np.ones((te.sum(), 1))])
            Wm = np.linalg.solve(A.T @ A + 1e3 * np.eye(A.shape[1]), A.T @ Ytr)
            P = B @ Wm
            sc = float(np.median(np.linalg.norm(Ytr, axis=1))) or 1.0
            nrm = np.linalg.norm(P, axis=1)
            wit.append({"pred_norm_ratio_p50": float(np.median(nrm) / sc),
                        "pred_norm_ratio_p99": float(np.percentile(nrm, 99) / sc),
                        "pred_norm_ratio_max": float(nrm.max() / sc)})
            params = {"ridge": 1e3}
        else:
            rdr = RD.fit_reader(reader, Xtr, Ytr, seed, params=params or None)
            if not params:
                params = RD.reusable(rdr.meta)
            P = rdr.predict(Xte)
            wit.append(rdr.witness(P))
        outr.append(F.eval_input_outside_fit_range_frac(Xtr, Xte))
        num += ((Yte - P) ** 2).sum()
        den += ((Yte - Ytr.mean(0)) ** 2).sum()
    agg = lambda k: float(np.median([w[k] for w in wit])) if wit else float("nan")
    return {"reader": reader, "protocol": protocol,
            "bearing_r2": float(1.0 - num / den) if den > 0 else float("nan"),
            "n_folds": len(folds), "n_rows": int(n),
            "eval_input_outside_fit_range_frac": (float(np.mean(outr))
                                                  if outr else float("nan")),
            "pred_norm_ratio_p50": agg("pred_norm_ratio_p50"),
            "pred_norm_ratio_p99": agg("pred_norm_ratio_p99"),
            "pred_norm_ratio_max": agg("pred_norm_ratio_max"),
            "reader_params": params, "seconds": round(time.time() - t0, 1)}


def append_jsonl(path: Path, rec: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with single_writer(path):
        with path.open("a") as fh:
            fh.write(json.dumps(rec, default=float) + "\n")
            fh.flush(); os.fsync(fh.fileno())


def score(name, readers, protocols, out: Path):
    man = json.loads((GRADS / f"{name}.json").read_text())
    z = np.load(GRADS / f"{name}.npz")
    sites = [k[:-3] for k in z.files if k.endswith("__G")]
    order = {"embed": 0, "L0": 1, "final": 99}
    sites.sort(key=lambda s: order.get(s, 2 + (int(s[1:]) if s[1:].isdigit() else 50)))
    for site in sites:
        gm = man["sites"][site]["grad_norm_mean"]
        # HOUSEKEEPING ASSERTION, before any null from this site is reportable.
        if gm == 0.0:
            print(f"  {name} {site}: grad_norm_mean == 0 (structurally zero) -- "
                  f"no null reported from this site", flush=True)
            continue
        G = z[f"{site}__G"].astype(np.float64)
        bear, reg, src = z[f"{site}__bear"], z[f"{site}__reg"], z[f"{site}__src"]
        for reader in readers:
            for proto in protocols:
                cell = score_site(G, bear, reg, src, reader, proto)
                rec = {"task": 57, "block": "B", "schema": "t57.b.cell.v1",
                       "subject": name, "site": site, "d": int(G.shape[1]),
                       "grad_norm_mean": gm, "structurally_zero": False,
                       "prov": man["prov"], "host": os.uname().nodename,
                       "provenance": {"subject": name, "site": site,
                                      "seed": man["prov"].get("seed"),
                                      "reader": reader, "protocol": proto,
                                      "encoding_variant": name,
                                      "instrument": "t57_blockB/bearing_r2"},
                       "written": time.strftime("%F %T"), **cell}
                append_jsonl(out, rec)
                print(f"  {name:16s} {site:6s} {reader:9s} {proto:15s} "
                      f"R2 {cell['bearing_r2']:+.4f}  outrange "
                      f"{cell['eval_input_outside_fit_range_frac']:.3f}  "
                      f"p99 {cell['pred_norm_ratio_p99']:6.2f}  "
                      f"{cell['seconds']:5.1f}s", flush=True)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--subjects", nargs="+", default=[GATE_SUBJECT])
    p.add_argument("--stage", choices=["grads", "score", "both"], default="both")
    p.add_argument("--readers", nargs="+", default=["all"])
    p.add_argument("--protocols", nargs="+", default=["all"])
    p.add_argument("--windows", type=int, default=40)
    p.add_argument("--targets", type=int, default=20)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", default=str(OUT / "cells.jsonl"))
    a = p.parse_args(argv)
    readers = list(ALL_READERS) if a.readers == ["all"] else a.readers
    protos = list(PROTOCOLS) if a.protocols == ["all"] else a.protocols
    OUT.mkdir(parents=True, exist_ok=True)
    for name in a.subjects:
        if a.stage in ("grads", "both"):
            if (GRADS / f"{name}.json").exists():
                print(f"{name}: gradients already cached", flush=True)
            else:
                print(f"{name}: collecting gradients", flush=True)
                collect(name, a.windows, a.targets, a.device)
        if a.stage in ("score", "both"):
            score(name, readers, protos, Path(a.out))
    print("BLOCK B STAGE COMPLETE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
