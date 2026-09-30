#!/usr/bin/env python3
"""
Task 48 §4 -- score one trained arm's embedding trajectory.

Identical protocol to Tasks 45-47 so the cells are comparable: every number comes from
`task43_transfer.transfer_blocked` / `transfer_matrix` and `swm.frames.diagonal`, the
same functions Stage 0's ladder is scored through. Nothing here re-implements a scorer.

Read at the §4 snapshot steps: 0, 250, 500, 1k, 2k, 5k, 10k, 20k, 40k, 60k.

PRIMARY CELL, all headline numbers:
    (embed_table, four_fit_one, linear, ecef_abs, align_from_fit)

Admissibility, settled by Task 45 Stage 0 and ENFORCED here rather than documented:
  * one_fit_one + MLP is INVALID for cross-region transfer (T1 reads -5.017, 1/20)
  * ecef_centroid_sub and latlon are INVALID transfer targets (T1 -14.09 / -2.78)
  * relative_rotation_deg is NON-DISCRIMINATING (A1) and is not computed
  * cell counting is not an inference; magnitude against the ladder carries it

A width's registration is read against THAT WIDTH's ladder and never against d=64's --
`--ladder-dir` defaults to the per-width directory and the script refuses a ladder whose
`d` does not match the checkpoint's.

    python3 scripts/t48_score.py --run-dir runs/t48_d16_transformer_seed0
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from swm import frames as F                                            # noqa: E402
from swm.cities import CityIndex                                       # noqa: E402
from swm.locks import single_writer, write_json_guarded                # noqa: E402
from task43_transfer import transfer_blocked, transfer_matrix          # noqa: E402
from task45_stage0 import (CACHE, FRAME, REGION_FILE, RUNS,            # noqa: E402
                           SPLIT_RNG, summarise)

SNAP_STEPS = (0, 250, 500, 1000, 2000, 5000, 10000, 20000, 40000, 60000)
PRIMARY = "four_fit_one|linear|ecef_abs|align_from_fit"


def procrustes_disparity(E: np.ndarray, xyz: np.ndarray) -> float:
    """Orthogonal Procrustes of the table onto true coordinates, scale- and
    centroid-free, reported as the residual share of variance. 0 = perfect similarity
    transform, 1 = no better than the centroid."""
    A = E - E.mean(0)
    B = xyz - xyz.mean(0)
    # project the table onto its own top-3 subspace first: a d-dim table cannot be
    # compared to a 3-dim target without choosing 3 directions, and the top-3 PCs are
    # the choice that is most favourable to the table.
    U, S, Vt = np.linalg.svd(A, full_matrices=False)
    A3 = U[:, :3] * S[:3]
    a = A3 / max(1e-12, np.linalg.norm(A3))
    b = B / max(1e-12, np.linalg.norm(B))
    u, s, vt = np.linalg.svd(a.T @ b)
    return float(max(0.0, 1.0 - float(s.sum()) ** 2))


def effective_dim(E: np.ndarray) -> dict:
    """PCA spectrum and three effective-dimensionality readings.

    DEFECT REPAIRED (Task 49 §4). The first version asked `F.pca_spectrum` for keys it
    does not return — it yields `top10_var_frac`, `var_frac_top3` and
    `participation_ratio`, and has no `dim_95` and no eigenvalue key at all. `dict.get`
    therefore emitted `dim_95: null` and skipped `entropy_dim` entirely, silently, with no
    error, for every snapshot scored. A reader that returns null for a requested field
    without failing is the same silent-failure family as a gate that never re-fires: the
    artifact looks complete and is not.

    The spectrum is now computed here from the table itself, so nothing is inferred from
    a dict that was never going to contain it. `participation_ratio` is still taken from
    the production function and cross-checked against the local computation, so the two
    cannot drift apart unnoticed."""
    sp = F.pca_spectrum(E)
    z = E - E.mean(0, keepdims=True)
    s = np.linalg.svd(z, compute_uv=False)
    ev = s ** 2
    p = ev / max(1e-30, float(ev.sum()))
    csum = np.cumsum(p)
    dim_95 = int(np.searchsorted(csum, 0.95) + 1)
    pp = p[p > 0]
    pr_local = float(1.0 / (p ** 2).sum())
    out = {
        "participation_ratio": sp["participation_ratio"],
        "participation_ratio_recomputed": pr_local,
        "pr_agrees": bool(abs(pr_local - sp["participation_ratio"]) < 1e-6),
        "dim_95": dim_95,
        "entropy_dim": float(np.exp(-(pp * np.log(pp)).sum())),
        "var_frac_top3": sp["var_frac_top3"],
        "top10_var_frac": sp["top10_var_frac"],
        "n_components": int(ev.size),
    }
    return out


def score_table_at(E, xyz, region, d_expected: int) -> dict:
    if E.shape[1] != d_expected:
        raise SystemExit(f"table is d={E.shape[1]}, expected d={d_expected}")
    res = {}
    # PRIMARY plus the admissible companions. one_fit_one+mlp is deliberately absent.
    for design, fn in (("four_fit_one", transfer_blocked),
                       ("one_fit_one", transfer_matrix)):
        for reader in ("linear", "mlp"):
            if design == "one_fit_one" and reader == "mlp":
                continue                      # INADMISSIBLE (§35, P1)
            for align, aname in ((True, "align_from_fit"), (False, "none")):
                cells = fn(E, xyz, region, reader, seed=SPLIT_RNG, align=align)
                res[f"{design}|{reader}|ecef_abs|{aname}"] = {
                    "cells": cells, "summary": summarise(cells, design)}
    # A1: both city-fold diagonals, both designs.
    diag = {}
    for design in ("city_random", "city_blocked"):
        diag[design] = F.diagonal(E, xyz, xyz, region, design, seed=SPLIT_RNG)
    return {"results": res, "diagonals": diag,
            "procrustes_disparity_global": procrustes_disparity(E, xyz),
            "procrustes_disparity_per_region": {
                int(r): procrustes_disparity(E[region == r], xyz[region == r])
                for r in np.unique(region)},
            "pca": effective_dim(E),
            "row_norms": F.row_norm_report(E, region)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--ladder-dir", default=None)
    ap.add_argument("--steps", type=int, nargs="*", default=list(SNAP_STEPS))
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)

    rd = Path(a.run_dir)
    man_p = rd / "manifest.json"
    if not man_p.exists():
        raise SystemExit(f"{rd} has no manifest.json. §7: success is read from the "
                         f"manifest and from nothing else -- refusing to score.")
    man = json.loads(man_p.read_text())
    if not man.get("complete"):
        raise SystemExit(f"{rd} manifest says complete=false; refusing to score.")
    d = int(man["d_embed"])
    seed = int(man["seed"])

    ladder = Path(a.ladder_dir) if a.ladder_dir else (
        RUNS / "aug29" / "t45_s0" if d == 64 else RUNS / "sep02" / f"t48_ladder_d{d}")
    t1 = ladder / "T1_global.json"
    if not t1.exists():
        raise SystemExit(f"no ladder at {ladder}: a width's registration is only "
                         f"interpretable against ITS OWN ladder.")
    lad = json.loads(t1.read_text())
    if int(lad["d"]) != d:
        raise SystemExit(f"ladder at {ladder} is d={lad['d']} but the run is d={d}. "
                         f"Reading a width against another width's ladder is the one "
                         f"thing §6 forbids outright.")

    idx = CityIndex.load(CACHE / FRAME)
    region = np.load(REGION_FILE)["region"].astype(int)
    xyz = idx.xyz
    region_sha = F.sha256_file(REGION_FILE)

    hist = json.loads((rd / "history.json").read_text())
    out = {"task": 48, "schema": "t48.score.v1", "run_dir": str(rd),
           "d_embed": d, "seed": seed, "host": man.get("host"),
           "manifest_config_sha256": man.get("config_sha256"),
           "ladder_dir": str(ladder), "ladder_T1_primary":
               lad["results"][PRIMARY]["summary"]["off_diagonal"]["median"],
           "provenance": F.provenance("embed_table", "four_fit_one", "linear",
                                      "ecef_abs", "align_from_fit", SPLIT_RNG,
                                      REGION_FILE.name, region_sha,
                                      str(man_p), seed),
           "stall": man.get("stall"), "steps": {}}

    # The d=64 arm is REUSED from t39 (§3), and t39 predates `--emb-snapshots`, so it has
    # no trajectory on disk -- only ckpt_final.pt. Rather than silently returning nothing
    # for the one width that anchors the whole curve, fall back to the final checkpoint
    # and record that the trajectory is unavailable. §4's step-wise reading is therefore
    # available at the five NEW widths and at the endpoint only for d=64; that asymmetry
    # is reported, not papered over.
    snap_dir = rd / "emb"
    have_traj = snap_dir.exists() and any(snap_dir.glob("emb_*.npy"))
    out["trajectory_available"] = bool(have_traj)
    if not have_traj:
        out["trajectory_note"] = (
            "no emb_*.npy snapshots: this run predates --emb-snapshots. Scored at "
            "ckpt_final.pt only, recorded as step 60000.")

    def score_one(E, step, sha, source):
        t0 = time.time()
        blk = score_table_at(E, xyz, region, d)
        blk["emb_sha256"] = sha
        blk["source"] = source
        blk["seconds"] = time.time() - t0
        out["steps"][str(step)] = blk
        print(f"  d={d} seed={seed} step {step:6d}  primary "
              f"{blk['results'][PRIMARY]['summary']['off_diagonal']['median']:+8.4f}  "
              f"PR {blk['pca']['participation_ratio']:.2f}  "
              f"({blk['seconds']/60:.1f} min)", flush=True)

    if not have_traj:
        import torch
        cp = rd / "ckpt_final.pt"
        sha = F.sha256_file(cp)
        rec = man.get("checkpoints", {}).get(cp.name)
        if rec and rec["sha256"] != sha:
            raise SystemExit(f"{cp} hash != manifest. §41e defect. Refusing.")
        E = torch.load(cp, map_location="cpu",
                       weights_only=False)["model"]["embed.weight"].float().numpy()
        score_one(np.asarray(E, dtype=float), 60000, sha, str(cp.name))

    for st in (a.steps if have_traj else []):
        p = snap_dir / f"emb_{st:06d}.npy"
        if not p.exists():
            continue
        sha = F.sha256_file(p)
        rec = man.get("emb_snapshots", {}).get(p.name)
        if rec and rec["sha256"] != sha:
            raise SystemExit(f"{p} hash {sha[:16]} != manifest {rec['sha256'][:16]}. "
                             f"§41e: an artifact scored from a checkpoint that has since "
                             f"been overwritten is exactly the A7 defect. Refusing.")
        score_one(np.load(p).astype(float), st, sha, p.name)

    # §4 performance block, read from history (the run's own record).
    losses = [(h["step"], h["train_loss"]) for h in hist if "train_loss" in h]
    # Accuracy is quoted ADVERSARIAL-only as the headline, with overall beside it: §28h's
    # standing rule is that the overall column is what a straight-line predictor already
    # gets, so quoting it alone flatters every arm. Both exam splits are labelled by
    # (trained-on, evaluated-on) as §4 requires -- both arms train on `seenwin` centres;
    # `heldwin` is drawn from centres never trained on at all.
    evs = [h for h in hist if "seenwin_adv_triplet" in h]
    last_ev = evs[-1] if evs else {}
    out["performance"] = {
        "final_train_loss": losses[-1][1] if losses else None,
        "steps_to_loss_0.10": next((s for s, l in losses if l < 0.10), None),
        "accuracy": {
            "seenwin_adversarial": last_ev.get("seenwin_adv_triplet"),
            "heldwin_adversarial": last_ev.get("heldwin_adv_triplet"),
            "seenwin_overall": last_ev.get("seenwin_triplet"),
            "heldwin_overall": last_ev.get("heldwin_triplet"),
            "labels": {"trained_on": "seenwin centres (8,569), fresh-per-batch",
                       "seenwin_evaluated_on": "frozen seenwin exam, 6,239 adversarial",
                       "heldwin_evaluated_on": "frozen heldwin exam, 5,882 adversarial "
                                               "(centres never trained on)"},
            "at_step": last_ev.get("step"),
        },
        "accuracy_curve": [{"step": h["step"],
                            "seenwin_adv": h.get("seenwin_adv_triplet"),
                            "heldwin_adv": h.get("heldwin_adv_triplet")} for h in evs],
        "loss_curve": [{"step": s, "loss": l} for s, l in losses],
    }
    outp = Path(a.out) if a.out else rd / "t48_score.json"
    with single_writer(outp):
        write_json_guarded(outp, out)
    print(f"wrote {outp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
