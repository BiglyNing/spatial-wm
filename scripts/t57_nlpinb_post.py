#!/usr/bin/env python3
"""
Task 57 Block C c4 -- the table-level and exam-level cells for NLPIN-b.

The direct analogue of `t56_nlpin_post.py`, using the SAME project functions so the
numbers are comparable without a conversion: `task46_b_ablate.score` for accuracy (so
0.8243 +/- 0.0033 is the comparison) and `t48_score.score_table_at` for registration (so
-2.181 +/- 0.503 is). Coherence length comes from the A2 protocol via `t57_blockD.py`.

ONE STATISTIC HAS TO CHANGE, and it is the interesting one. §42's frame-usage diagnostic
is "share of first-layer input weight mass landing on the pinned subspace", and on a
CURVED manifold there is no single pinned subspace to land on -- the frame is a different
3-plane at every city. The honest analogue is the MEAN OVER CITIES of the same ratio
against each city's OWN local frame, with the null 4/64 = 0.0625 (NLPIN-b freezes 4
dimensions per row: the position and its tangent space -- see t57_nlpinb.py). The
tangent-only 3-D restriction is reported alongside with null 3/64 = 0.0469, so the
comparison against the linear pinned arm's 0.41-0.43 and NLPIN-a's 0.33 is direct.

    python3 scripts/t57_nlpinb_post.py
"""
from __future__ import annotations
import json, os, sys, time
from pathlib import Path
import numpy as np, torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from swm import frames as F                                          # noqa: E402
from swm.locks import single_writer                                  # noqa: E402
from swm.model import ModelConfig, SetTransformer                    # noqa: E402
from swm.cities import CityIndex                                     # noqa: E402
from task46_b_ablate import exams, score                             # noqa: E402
from t48_score import score_table_at, PRIMARY                        # noqa: E402
from task45_stage0 import CACHE, FRAME, REGION_FILE                  # noqa: E402

RUNS, OUT = ROOT / "runs", ROOT / "runs" / "sep09"
PIN = RUNS / "sep09" / "t57_nlpinb" / "nlpin_b_f0.90_s0.75_seed{}.npz"
FLOOR = -7.8016


def main() -> int:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    idx = CityIndex.load(CACHE / FRAME); xyz = idx.xyz
    region = np.load(REGION_FILE)["region"].astype(int)
    Rb = F.random_R(64, 3, 12345)              # NLPIN-a's fixed subspace, for contrast
    rows, t0 = {}, time.time()
    for s in (0, 1, 2):
        run = f"t57_NLPINb_transformer_seed{s}"
        ck = RUNS / run / "ckpt_final.pt"
        if not ck.exists():
            print(f"  {run}: no ckpt_final.pt, skipped", flush=True); continue
        pin = Path(str(PIN).format(s))
        d = np.load(pin)
        U = np.asarray(d["R"], float)              # (V,64,4) frozen per-row frame
        T = np.asarray(d["T_tangent"], float)      # (V,64,3) tangent only
        cfg = json.loads((RUNS / run / "config.json").read_text())
        model = SetTransformer(ModelConfig(**cfg["model"])).to(dev)
        blob = torch.load(ck, map_location=dev, weights_only=False)
        model.load_state_dict(blob["model"]); model.eval()
        acc = score(model, exams("t28"), cfg["y_mean"], cfg["y_std"], dev)
        E = blob["model"]["embed.weight"].float().cpu().numpy().astype(np.float64)
        st = score_table_at(E, xyz, region, 64)
        raw = st["results"][PRIMARY]["summary"]["off_diagonal"]["median"]
        Wp = model.proj.weight.detach().cpu().numpy().astype(np.float64)   # [d_model,64]
        tot = float((Wp ** 2).sum())
        # PER-CITY frame usage: the mean over cities of ||W_proj U_i||^2 / ||W_proj||^2
        mass_U = float((np.einsum('hd,vdk->vhk', Wp, U) ** 2).sum(axis=(1, 2)).mean() / tot)
        mass_T = float((np.einsum('hd,vdk->vhk', Wp, T) ** 2).sum(axis=(1, 2)).mean() / tot)
        mass_R = float(((Wp @ Rb) ** 2).sum() / tot)
        hist = json.loads((RUNS / run / "history.json").read_text())
        resid = [h.get("pin_frame_residual") for h in hist
                 if h.get("pin_frame_residual") is not None]
        # the frame-intact check, recomputed from the FINAL table rather than trusted
        frozen_now = np.einsum('vd,vdk->vk', E, U)
        frozen_want = np.einsum('vd,vdk->vk', np.asarray(d["P"], float), U)
        rows[run] = {
            "seed": s, "encoding_variant": "NLPIN-b", "body": "128x6",
            "steps": cfg["train"]["steps"], "checkpoint_sha256": F.sha256_file(ck)[:16],
            "pin_file": f"{pin.name}#sha256={F.sha256_file(pin)[:16]}",
            "accuracy": acc,
            "registration_raw": float(raw), "registration_gap": float(raw - FLOOR),
            "pca_pr": float(st["pca"]["participation_ratio"]),
            "dim_95": int(st["pca"]["dim_95"]),
            "frame_weight_mass_local_U4": mass_U, "null_U4": 4 / 64,
            "frame_weight_mass_local_tangent3": mass_T, "null_tangent3": 3 / 64,
            "frame_weight_mass_span_R_linear_ref": mass_R,
            "pin_frame_residual_max": float(max(resid)) if resid else None,
            "pin_frame_residual_n": len(resid),
            "frame_intact_final_residual": float(
                np.linalg.norm(frozen_now - frozen_want) / np.linalg.norm(frozen_want)),
            "table_energy_in_local_U4": float(
                (np.einsum('vd,vdk->vk', E, U) ** 2).sum() / (E ** 2).sum()),
            "table_energy_in_span_R_linear_ref": float(((E @ Rb) ** 2).sum() / (E ** 2).sum()),
            "provenance": {"subject": run, "site": "embed_table", "seed": s,
                           "reader": "none", "protocol": "n/a",
                           "encoding_variant": "NLPIN-b",
                           "instrument": "t57_nlpinb_post/c4"},
        }
        r = rows[run]
        print(f"\n=== {run} sha {r['checkpoint_sha256']} ===")
        print(f"  accuracy seen {acc['seenwin']:.4f} held {acc['heldwin']:.4f}")
        print(f"  registration gap {r['registration_gap']:+.3f} (raw {raw:.3f})")
        print(f"  frame weight mass local U4 {mass_U:.4f} (null {4/64:.4f})  "
              f"T3 {mass_T:.4f} (null {3/64:.4f})  spanR {mass_R:.4f}")
        print(f"  pin residual max {r['pin_frame_residual_max']:.3e} over "
              f"{r['pin_frame_residual_n']} checks; final {r['frame_intact_final_residual']:.3e}",
              flush=True)
    dest = OUT / "t57_c4_nlpinb_table.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    man = {"task": 57, "block": "C", "unit": "c4", "schema": "t57.c.c4.v1",
           "floor": FLOOR,
           "reference": {"baseline_accuracy": 0.8243, "accuracy_sd": 0.0033,
                         "baseline_registration_gap": -2.181, "gap_sd": 0.503,
                         "nlpin_a_accuracy": 0.7878, "nlpin_a_registration_gap": 5.727,
                         "nlpin_a_weight_mass": 0.33,
                         "pinned_linear_frame_weight_mass": [0.434, 0.411],
                         "frame_weight_mass_null_3of64": 3 / 64,
                         "frame_weight_mass_null_4of64": 4 / 64},
           "arms": rows, "host": os.uname().nodename,
           "total_seconds": round(time.time() - t0, 1),
           "written": time.strftime("%F %T"), "complete": len(rows) == 3}
    with single_writer(dest):
        dest.write_text(json.dumps(man, indent=2, default=float))
    print(f"\nwrote {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
