#!/usr/bin/env python3
"""
Task 47, Q-DOSE -- the dilution trajectory, on the embedding snapshots.

Task 46 reported the energy FRACTION in span(R) falling 0.900 -> 0.302 and called it
dilution. A fraction can fall two ways and they mean different things:

  the numerator is held fixed by the pin, so the fraction can only fall by the
  DENOMINATOR growing -- the complement inflating around a frame of constant size;

  or, at another f_init, the fraction could fall further or not at all while the
  absolute energy in span(R_r) does something else entirely.

So both are recorded at every checkpoint, plus the complement's Frobenius norm:

  energy_frac_in_R   ||E R_r||_F^2 / ||E||_F^2      the Task 46 quantity
  energy_abs_in_R    ||E R_r||_F^2                  frozen by construction; reported so
                                                    that is visible rather than assumed
  complement_fro     ||E - (E R_r) R_r^T||_F        Task 46: grew 4.6x
  total_fro          ||E||_F

The recorded prediction (task spec §4): if f_init in {0.3, 0.6, 0.9} converge to a
common value at 60k the objective has a target; if f=0.3 stays near 0.3 while f=0.9
falls to 0.302, dilution is capacity-driven rather than target-driven.

R_r comes from the arm's OWN pin file, never from a re-derivation -- a rank-1 arm and a
rank-3 arm do not share a basis, and the capacity cells are not even 64-dimensional.

    python3 scripts/task47_dilution.py --run t47a1_transformer_seed0 \
        --pin runs/aug31/t47_pin/pin_r1_f0.90_d64_seed0.npz
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from swm import frames as F                                        # noqa: E402
from swm.locks import single_writer                                # noqa: E402

RUNS = ROOT / "runs"
OUT = RUNS / "aug31"


def measure_run(run: str, pin: str | None) -> dict:
    d = RUNS / run
    cfg = json.loads((d / "config.json").read_text())
    pin = pin or (cfg.get("model") or {}).get("embed_pin")
    rec = {"run": run, "d_embed": cfg["model"]["d_embed"], "pin": pin, "steps": {}}
    if pin:
        z = np.load(pin)
        R = z["R"].astype(np.float64)
        meta = json.loads(str(z["meta"]))
        rec.update({"rank": R.shape[1], "f_init": meta["f"],
                    "n_free_dims": meta["n_free_dims"],
                    "pin_sha256": F.sha256_file(pin)[:16]})
    else:                                   # the C3 capacity control has no pinned frame
        R = None
        rec.update({"rank": 0, "f_init": None,
                    "n_free_dims": cfg["model"]["d_embed"]})

    for f in sorted((d / "emb").glob("emb_*.npy")):
        step = int(f.stem.split("_")[1])
        E = np.load(f).astype(np.float64)
        tot = float((E ** 2).sum())
        row = {"total_fro": float(np.sqrt(tot)),
               "row_norm_rms": float(np.sqrt((E ** 2).sum(1).mean())),
               "snapshot_sha256": F.sha256_file(f)[:16]}
        if R is not None:
            onR = float(((E @ R) ** 2).sum())
            row.update({"energy_abs_in_R": onR,
                        "energy_frac_in_R": onR / tot if tot else float("nan"),
                        "complement_fro": float(np.sqrt(max(tot - onR, 0.0)))})
        rec["steps"][step] = row
    return rec


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--pin", default=None,
                   help="override the pin file; by default the run's own config is used")
    p.add_argument("--out", default=str(OUT / "t47_dilution.json"))
    a = p.parse_args(argv)

    out = {}
    for run in a.runs:
        if not (RUNS / run / "config.json").exists():
            print(f"  {run}: no config.json, skipped", flush=True)
            continue
        r = measure_run(run, a.pin if len(a.runs) == 1 else None)
        out[run] = r
        s = r["steps"]
        if r["rank"]:
            k0, k1 = min(s), max(s)
            print(f"  {run:34s} rank={r['rank']} f={r['f_init']} free={r['n_free_dims']}"
                  f"  frac {s[k0]['energy_frac_in_R']:.4f} -> {s[k1]['energy_frac_in_R']:.4f}"
                  f"  abs {s[k0]['energy_abs_in_R']:.4f} -> {s[k1]['energy_abs_in_R']:.4f}"
                  f"  compl x{s[k1]['complement_fro']/s[k0]['complement_fro']:.2f}",
                  flush=True)
        else:
            k0, k1 = min(s), max(s)
            print(f"  {run:34s} capacity control, no pinned frame; "
                  f"||E|| {s[k0]['total_fro']:.3f} -> {s[k1]['total_fro']:.3f}", flush=True)

    dest = Path(a.out)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with single_writer(dest):
        dest.write_text(json.dumps({"task": "t47_dilution", "runs": out,
                                    "complete": True}, indent=2, default=float))
    print(f"\nwrote {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
