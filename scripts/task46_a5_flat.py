#!/usr/bin/env python3
"""
Task 46 A5 -- the flat-direction scatter.

Exam accuracy against the primary registration cell, across every Task 45 arm and every
one of the ten checkpoints. If accuracy is flat over a registration range of ~11 points,
the scatter IS the claim: a global frame is not what the task pays for.

Reports the OLS slope with a bootstrap CI over points, the residual sd, and the same fit
with `prior_injected` seed 0 excluded -- that arm is the accuracy outlier (0.8107 against
0.8275/0.8298) and drives the seed sd threefold, so a reader has to be able to see
whether it is carrying the line.

Registration is `four_fit_one | linear | ecef_abs | align_from_fit` -- the primary cell,
the only combination Stage 1b has at every checkpoint. Accuracy is the seenwin
adversarial triplet accuracy, labelled (trained-on = its own arm's corpus,
evaluated-on = the frozen seenwin exam).
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from swm.locks import single_writer                                  # noqa: E402

OUT = ROOT / "runs" / "aug30"
TRAJ = ROOT / "runs" / "aug29"


def ols_with_ci(x, y, n_boot=5000, seed=0):
    x, y = np.asarray(x, float), np.asarray(y, float)
    A = np.vstack([x, np.ones_like(x)]).T
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    resid = y - A @ beta
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n_boot):
        i = rng.integers(0, len(x), len(x))
        if np.ptp(x[i]) < 1e-12:
            continue
        b, *_ = np.linalg.lstsq(np.vstack([x[i], np.ones(len(i))]).T, y[i], rcond=None)
        bs.append(b[0])
    return {
        "slope": float(beta[0]), "intercept": float(beta[1]),
        "slope_ci95": [float(np.percentile(bs, 2.5)),
                       float(np.percentile(bs, 97.5))] if bs else None,
        "residual_sd": float(resid.std(ddof=2)) if len(x) > 2 else float("nan"),
        "n": int(len(x)),
        "registration_range": [float(x.min()), float(x.max())],
        "registration_span": float(x.max() - x.min()),
        "accuracy_range": [float(y.min()), float(y.max())],
        "accuracy_span": float(y.max() - y.min()),
        "pearson_r": float(np.corrcoef(x, y)[0, 1]) if np.ptp(x) > 0 else float("nan"),
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", default="seenwin_adv_triplet")
    p.add_argument("--out", default=str(OUT / "t46_a5_flat.json"))
    a = p.parse_args(argv)

    pts = []
    for f in sorted(glob.glob(str(TRAJ / "t45_traj_*.json"))):
        d = json.loads(Path(f).read_text())
        run = d["run"]
        for step, s in d["steps"].items():
            reg, acc = s.get("registration_index"), s.get(a.split)
            if reg is None or acc is None:
                continue
            pts.append({"run": run, "step": int(step), "registration": float(reg),
                        "accuracy": float(acc),
                        "is_prior_seed0": run == "t45pi_transformer_seed0"})
    if not pts:
        raise SystemExit("no (registration, accuracy) pairs found")

    # Converged-only set. Mixing mid-training checkpoints into one scatter conflates
    # two different things: WITHIN an arm registration falls while accuracy rises, but
    # that is training time moving both, not registration buying accuracy. The claim is
    # about converged models, so the 60k set is fitted separately and is the one to
    # quote. Baselines are added here because Stage 1's trajectory artifacts do not
    # contain them -- registration from Stage 0's stored cells, accuracy from each run's
    # own summary.json.
    import numpy as _np
    s0 = json.loads((TRAJ / "t45_stage0_calibration.json").read_text())["tables"]
    for sd in (0, 1, 2):
        cells = s0[f"ck_t39_d64_seed{sd}"]["results"][
            "four_fit_one|linear|ecef_abs|align_from_fit"]["cells"]
        summ = json.loads((ROOT / "runs" / f"t39_d64_transformer_seed{sd}"
                           / "summary.json").read_text())
        pts.append({"run": f"baseline_seed{sd}", "step": 60000,
                    "registration": float(_np.median([v["r2"] for v in cells.values()])),
                    "accuracy": float(summ["seenwin"]["adversarial_triplet_acc"]),
                    "is_prior_seed0": False})

    x = [q["registration"] for q in pts]
    y = [q["accuracy"] for q in pts]
    full = ols_with_ci(x, y)
    conv = [q for q in pts if q["step"] == 60000]
    conv_fit = ols_with_ci([q["registration"] for q in conv],
                           [q["accuracy"] for q in conv])
    conv_np = [q for q in conv if not q["is_prior_seed0"]]
    conv_fit_np = ols_with_ci([q["registration"] for q in conv_np],
                              [q["accuracy"] for q in conv_np])
    keep = [q for q in pts if not q["is_prior_seed0"]]
    drop = ols_with_ci([q["registration"] for q in keep],
                       [q["accuracy"] for q in keep])

    res = {"task": "t46_a5_flat_direction", "split": a.split,
           "registration_cell": "four_fit_one|linear|ecef_abs|align_from_fit",
           "n_points": len(pts), "n_arms": len({q["run"] for q in pts}),
           "fit_all": full, "fit_excluding_prior_seed0": drop,
           "fit_converged_60k": conv_fit,
           "fit_converged_60k_excluding_prior_seed0": conv_fit_np,
           "converged_points": conv, "points": pts}

    dest = Path(a.out)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with single_writer(dest):
        dest.write_text(json.dumps(res, indent=2, default=float))

    print(f"{len(pts)} checkpoints across {res['n_arms']} arms\n")
    for tag, r in (("all checkpoints", full), ("all, excl prior s0", drop),
                   ("CONVERGED 60k", conv_fit),
                   ("CONVERGED excl pr s0", conv_fit_np)):
        ci = r["slope_ci95"]
        print(f"{tag:22s} n={r['n']:3d}  registration spans {r['registration_span']:.2f} "
              f"({r['registration_range'][0]:+.2f} .. {r['registration_range'][1]:+.2f})")
        print(f"{'':22s} accuracy spans {r['accuracy_span']:.4f} "
              f"({r['accuracy_range'][0]:.4f} .. {r['accuracy_range'][1]:.4f})")
        if ci:
            print(f"{'':22s} slope {r['slope']:+.6f} /registration-point"
                  f"  CI95 [{ci[0]:+.6f}, {ci[1]:+.6f}]")
        print(f"{'':22s} residual sd {r['residual_sd']:.4f}   "
              f"pearson r {r['pearson_r']:+.3f}\n")
    print(f"wrote {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
