#!/usr/bin/env python3
"""
Task 57 Block D -- THE COHERENCE SWEEP, RE-RUN WITH READERS THAT VALIDATE.

This is the block that decides whether 604 +/- 88 km survives.

EVERY point on that curve, for every table INCLUDING T1 and T8, is LINEAR-READER ONLY.
A linear map applied to a curved encoding degrades with distance from where it was
fitted -- which is exactly the shape §41b measured and called a coherence length. If a
warped-but-complete frame (T8) ALSO crosses zero around 600 km under the linear reader,
then 604 measures the READER's ability to track a curved encoding, not the table's
structure. That is d2, the deciding comparison, and it is the lead of the write-up.

T8's existing "+0.9575 blocked, no finite coherence length to 1,546 km" came from the
BLOCKED-DIAGONAL test, not from the swept ladder with a bootstrap. It is not an answer
to this question.

PROTOCOL. §41's A2 protocol UNCHANGED -- the same SWEEP point-set, the same
`blocked_folds`/`city_folds` construction, the same MAX_FOLDS, the same city-level
bootstrap, the same log-space crossing interpolation -- imported from
`task46_a2_coherence` rather than re-specified, so a difference in the numbers cannot be
a difference in the protocol. The ONE change is the reader, which comes from
`swm.readers` and is swept over the whole family.

THE GUARD. Alongside the primary fit, every cell is refitted against a SHUFFLED target
(the fit block's positions permuted). Region blocking is doing two jobs at once -- it is
a leakage guard AND it forces extrapolation -- and only the second one killed §52's MLP.
The shuffled control is the leakage guard on its own terms: a reader that scores well on
shuffled targets is memorising, not decoding. Reported at every point, at half the folds.

EXTRAPOLATION IS REPORTED, NOT INFERRED. `outside_fit_extent_frac`,
`eval_input_outside_fit_range_frac`, and each reader's own `pred_norm_ratio_p99` go into
every record, so "this reader exploded outside the fitted range" is a number rather than
a diagnosis.

INCREMENTAL BY CONSTRUCTION. One JSONL line per (table, sweep point, reader, protocol),
appended under a lock the moment the cell finishes, plus an .npz of the per-region
(y_true, y_pred) so the bootstrap and the crossing can be recomputed by a session that
has never seen this one. If this dies at 20%, 20% is on disk and readable.

    python3 scripts/t57_blockD.py --tables T1_global T8_nonlinear --readers all
"""
from __future__ import annotations

import argparse, json, os, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from swm import frames as F                                          # noqa: E402
from swm import readers as RD                                        # noqa: E402
from swm.cities import CityIndex                                     # noqa: E402
from swm.locks import single_writer                                  # noqa: E402
from swm.probes import _r2                                           # noqa: E402
# §41's A2 protocol, imported not re-specified.
from task46_a2_coherence import SWEEP, MAX_FOLDS, N_BOOT, folds_at, crossing  # noqa: E402

CACHE, RUNS = ROOT / "data" / "cache", ROOT / "runs"
OUT = RUNS / "sep09" / "t57_blockD"
FRAME = "cities_cities15000_wdedup_pop50000.parquet"
REGION_FILE = CACHE / "t43_region.npz"
REGION_SHA = "da1ccf45741825eb"
SPLIT_RNG, SYN_SEED, R_SEED, D = 0, 7, 12345, 64
GUARD_FOLDS = 3            # the shuffled control runs at half the folds


def world():
    idx = CityIndex.load(CACHE / FRAME)
    X, kpu = F.unit_rms(idx.xyz)
    return idx, np.load(REGION_FILE)["region"].astype(int), idx.xyz, X, kpu


def _ck(run, snap="ckpt_final.pt"):
    import torch
    p = RUNS / run / snap
    W = torch.load(p, map_location="cpu",
                   weights_only=False)["model"]["embed.weight"].float().numpy()
    return np.ascontiguousarray(W, float), f"{run}/{snap}#sha256={F.sha256_file(p)[:16]}"


def _npy(p):
    p = Path(p)
    return np.load(p).astype(float), f"{p}#sha256={F.sha256_file(p)[:16]}"


def get_table(name: str):
    """Every subject Block D sweeps. §45 A7: hash every checkpoint at load."""
    idx, region, xyz, X, kpu = world()
    R = F.random_R(D, 3, R_SEED)
    if name == "T1_global":
        return F.table_global(X, R), "synthetic:T1_global"
    if name == "T3_charts":
        E, _ = F.table_charts(X, R, region, SYN_SEED)
        return E, "synthetic:T3_charts"
    if name == "T6_random":
        ref, lab = _ck("t39_d64_transformer_seed0")
        return (F.table_random(idx.n, D, np.linalg.norm(ref, axis=1), SYN_SEED),
                f"synthetic:T6_random(rows matched to {lab})")
    if name in ("T7_redundant", "T8_nonlinear", "T8_hi"):
        return _npy(RUNS / "sep04" / "t51_tables" / f"{name}.npy")
    if name == "untrained":
        import torch
        from swm.model import ModelConfig, SetTransformer
        cfg = json.loads((RUNS / "t39_d64_transformer_seed0" / "config.json").read_text())
        torch.manual_seed(R_SEED)
        W = SetTransformer(ModelConfig(**cfg["model"])).embed.weight.detach().numpy()
        return (np.ascontiguousarray(W, float),
                f"untrained(SetTransformer, d_embed={D}, torch.manual_seed={R_SEED})")
    if name.endswith("[complement]"):
        E, lab = get_table(name[:-len("[complement]")])
        Rt = F.random_R(D, 3, R_SEED)
        return E - (E @ Rt) @ Rt.T, f"{lab}#projected_off_R(random_R({D},3,{R_SEED}))"
    if name.startswith("model_seed"):
        return _ck(f"t39_d64_transformer_seed{name[-1]}")
    if name.startswith("pinned_linear_seed"):
        return _ck(f"t46sp_transformer_seed{name[-1]}")
    if name.startswith("pairmlp_null_seed"):
        return _ck(f"t39_d64_pairmlp_seed{name[-1]}")
    if name.startswith("NLPINa_seed"):
        return _npy(RUNS / "sep08" / "t56_tables_nlpin" / f"NLPINa_s{name[-1]}_060000.npy")
    if name.startswith("NLPINb_init_seed"):
        # The FROZEN table before any training -- the validity check the brief requires
        # before NLPIN-b is used as a control at all. If a reader cannot recover position
        # from the curved frame itself at every radius, the arm is not a positive control
        # and Block C's d1/d2 half is void. Run BEFORE the arms land, deliberately.
        s_ = name[-1]
        pin = RUNS / "sep09" / "t57_nlpinb" / f"nlpin_b_f0.90_s0.75_seed{s_}.npz"
        E = np.load(pin)["E_init"].astype(float)
        return E, f"{pin.name}:E_init#sha256={F.sha256_file(pin)[:16]}"
    if name.startswith("NLPINb_seed"):
        s = name[-1]
        for cand in (RUNS / "sep09" / "t57_tables_nlpinb" / f"NLPINb_s{s}_060000.npy",
                     RUNS / f"t57_NLPINb_transformer_seed{s}" / "emb" / "emb_060000.npy"):
            if Path(cand).exists():
                return _npy(cand)
        raise SystemExit(f"{name}: NLPIN-b table not on disk yet (Block A still running)")
    raise SystemExit(f"unknown table {name!r}")


ALL_TABLES = ["model_seed0", "model_seed1", "model_seed2",
              "T1_global", "T3_charts", "T7_redundant", "T8_nonlinear", "T6_random",
              "untrained", "pairmlp_null_seed0",
              "pinned_linear_seed0", "pinned_linear_seed0[complement]",
              "NLPINa_seed0"]


def sweep_point(E, xyz, region, design, k, rng, reader, params, shuffled, max_folds):
    """One (table, sweep point, reader, protocol) cell."""
    nfs, cpb, ext, hull, outrange, wit, chosen = [], [], [], [], [], [], dict(params)
    per_region, secs = {}, time.time()
    for r in np.unique(region):
        m = np.nonzero(region == r)[0]
        if len(m) < 40:
            continue
        folds = folds_at(design, k, xyz[m])
        nfs.append(F.nearest_fit_km(xyz[m], folds))
        cpb.append(float(np.mean([len(e) for _, e in folds])))
        pick = (np.arange(len(folds)) if len(folds) <= max_folds
                else rng.choice(len(folds), max_folds, replace=False))
        yt, yp = [], []
        for fi in pick:
            fit_i, ev_i = folds[fi]
            if len(fit_i) < 20 or len(ev_i) < 2:
                continue
            xf, xe = E[m][fit_i], E[m][ev_i]
            yf, ye = xyz[m][fit_i], xyz[m][ev_i]
            if shuffled:
                # THE LEAKAGE GUARD. Permute the FIT block's targets only; the geometry,
                # the fold construction and the eval labels are untouched, so any score
                # left is the reader exploiting city identity rather than decoding.
                yf = yf[np.random.default_rng(9000 + int(r) * 97 + int(fi)).permutation(len(yf))]
            rdr = RD.fit_reader(reader, xf, yf, SPLIT_RNG, params=chosen or None)
            if not chosen:
                chosen = RD.reusable(rdr.meta)      # pay for selection once per cell
            p = rdr.predict(xe)
            wit.append(rdr.witness(p))
            yt.append(ye); yp.append(p)
            if len(ev_i) > 1:
                sub = xyz[m][ev_i]
                ext.append(float(np.arccos(np.clip(sub @ sub.T, -1, 1)).max()
                                 * F.EARTH_R_KM))
            hull.append(F.outside_fit_extent_frac(yf, p))
            outrange.append(F.eval_input_outside_fit_range_frac(xf, xe))
        if yt:
            per_region[int(r)] = (np.concatenate(yt), np.concatenate(yp))
    r2s = [_r2(a, b) for a, b in per_region.values()]
    agg = lambda key: float(np.median([w[key] for w in wit])) if wit else float("nan")
    return {
        "design": design, "k": int(k), "reader": reader,
        "protocol": "shuffled_guard" if shuffled else "primary",
        "nearest_fit_km": float(np.median(nfs)) if nfs else float("nan"),
        "cities_per_block": float(np.mean(cpb)) if cpb else float("nan"),
        "block_extent_km_median": float(np.median(ext)) if ext else float("nan"),
        "outside_fit_extent_frac": float(np.mean(hull)) if hull else float("nan"),
        "eval_input_outside_fit_range_frac": (float(np.mean(outrange))
                                              if outrange else float("nan")),
        "pred_norm_ratio_p50": agg("pred_norm_ratio_p50"),
        "pred_norm_ratio_p99": agg("pred_norm_ratio_p99"),
        "pred_norm_ratio_max": agg("pred_norm_ratio_max"),
        "r2_median_over_regions": float(np.median(r2s)) if r2s else float("nan"),
        "r2_per_region": {str(a): float(_r2(*b)) for a, b in per_region.items()},
        "n_regions": len(r2s), "reader_params": chosen,
        "seconds": round(time.time() - secs, 1),
    }, per_region, chosen


def bootstrap_crossing(xs, boots, seed=777, n=N_BOOT):
    rb = np.random.default_rng(seed)
    cls = []
    for _ in range(n):
        yb = []
        for per_region in boots:
            rs = []
            for yt, yp in per_region.values():
                i = rb.integers(0, len(yt), len(yt))
                rs.append(_r2(yt[i], yp[i]))
            yb.append(float(np.median(rs)) if rs else float("nan"))
        c = crossing(xs, yb)
        if c is not None:
            cls.append(c)
    ci = ([float(np.percentile(cls, 2.5)), float(np.percentile(cls, 97.5))]
          if len(cls) >= 20 else None)
    return ci, len(cls)


def append_jsonl(path: Path, rec: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with single_writer(path):
        with path.open("a") as fh:
            fh.write(json.dumps(rec, default=float) + "\n")
            fh.flush()
            os.fsync(fh.fileno())


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tables", nargs="+", default=["all"])
    p.add_argument("--readers", nargs="+", default=["all"])
    p.add_argument("--no-guard", action="store_true")
    p.add_argument("--out", default=str(OUT / "cells.jsonl"))
    p.add_argument("--tag", default="")
    a = p.parse_args(argv)

    tables = ALL_TABLES if a.tables == ["all"] else a.tables
    readers = list(RD.READERS) if a.readers == ["all"] else a.readers
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    idx, region, xyz, X, kpu = world()
    host = os.uname().nodename
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            try:
                r = json.loads(line)
                done.add((r["table"], r["reader"], r["protocol"], r["design"], r["k"]))
            except Exception:
                pass
    print(f"{host}: {len(tables)} tables x {len(readers)} readers x {len(SWEEP)} points; "
          f"{len(done)} cells already on disk", flush=True)

    for tname in tables:
        try:
            E, label = get_table(tname)
        except SystemExit as e:
            print(f"  SKIP {tname}: {e}", flush=True)
            continue
        E = np.asarray(E, float)
        for reader in readers:
            protos = [False] if a.no_guard else [False, True]
            for shuffled in protos:
                proto = "shuffled_guard" if shuffled else "primary"
                params, pts, boots = {}, [], []
                t0 = time.time()
                for design, k in SWEEP:
                    key = (tname, reader, proto, design, int(k))
                    rng = np.random.default_rng(4242)
                    cell, per_region, params = sweep_point(
                        E, xyz, region, design, k, rng, reader, params, shuffled,
                        GUARD_FOLDS if shuffled else MAX_FOLDS)
                    pts.append(cell); boots.append(per_region)
                    if key not in done:
                        append_jsonl(out, {"task": 57, "block": "D",
                                           "schema": "t57.d.cell.v1", "table": tname,
                                           "checkpoint": label, "host": host,
                                           "region_file": REGION_FILE.name,
                                           "region_sha": REGION_SHA,
                                           "split_rng": SPLIT_RNG, "d_embed": D,
                                           "km_per_unit": kpu, "V": int(idx.n),
                                           "written": time.strftime("%F %T"), **cell})
                    print(f"  {tname:28s} {reader:9s} {proto:14s} {design:12s} k={k:<5d} "
                          f"nf {cell['nearest_fit_km']:7.1f}  "
                          f"R2 {cell['r2_median_over_regions']:+.4f}  "
                          f"p99 {cell['pred_norm_ratio_p99']:6.2f}  "
                          f"{cell['seconds']:5.1f}s", flush=True)
                xs = [c["nearest_fit_km"] for c in pts]
                ys = [c["r2_median_over_regions"] for c in pts]
                cl = crossing(xs, ys)
                regime = ("crosses" if cl is not None else
                          "above_range" if min(ys) > 0 else
                          "below_floor" if max(ys) <= 0 else "non_monotonic")
                ci, nb = bootstrap_crossing(xs, boots)
                curve = {"task": 57, "block": "D", "schema": "t57.d.curve.v1",
                         "table": tname, "checkpoint": label, "reader": reader,
                         "protocol": proto, "host": host,
                         "coherence_length_km": cl, "regime": regime,
                         "coherence_length_ci95_km": ci, "bootstrap_n_crossing": nb,
                         "bootstrap_n": N_BOOT,
                         "nearest_fit_km": xs, "r2": ys,
                         "outside_fit_extent_frac":
                             [c["outside_fit_extent_frac"] for c in pts],
                         "eval_input_outside_fit_range_frac":
                             [c["eval_input_outside_fit_range_frac"] for c in pts],
                         "pred_norm_ratio_p99": [c["pred_norm_ratio_p99"] for c in pts],
                         "reader_params": params,
                         "provenance": {"subject": tname, "site": "embed_table",
                                        "seed": tname[-1] if tname[-1].isdigit() else None,
                                        "reader": reader, "protocol": proto,
                                        "encoding_variant": tname,
                                        "instrument": "t57_blockD/A2_sweep"},
                         "seconds": round(time.time() - t0, 1),
                         "written": time.strftime("%F %T"), "complete": True}
                append_jsonl(out.with_name(out.stem + "_curves.jsonl"), curve)
                np.savez_compressed(
                    OUT / f"boot_{tname.replace('[','_').replace(']','')}_{reader}_{proto}.npz",
                    xs=np.array(xs),
                    **{f"p{i}_r{r}_{w}": v
                       for i, per in enumerate(boots) for r, ab in per.items()
                       for w, v in (("yt", ab[0]), ("yp", ab[1]))})
                print(f"  == {tname} {reader} {proto}: coherence "
                      f"{'none (' + regime + ')' if cl is None else f'{cl:.1f} km'} "
                      f"CI {ci} [{round(time.time()-t0)}s]", flush=True)
    print("BLOCK D COMPLETE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
