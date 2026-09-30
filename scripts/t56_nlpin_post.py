#!/usr/bin/env python3
"""
Task 56 Block F -- the table-level and exam-level cells for NLPIN: accuracy, registration,
and §42's end-of-training frame-usage diagnostic.

Block F proper (`t56_blockF.py`) measures the gradient signatures. This adds the rest of
the brief's list for NLPIN, using the SAME functions the rest of the project uses:
`task46_b_ablate.score` for accuracy (so 0.8243 +/- 0.0033 is comparable) and
`t48_score.score_table_at` for registration (so -2.181 +/- 0.503 is comparable). Coherence
length and patch scale come from the A2 protocol in `t56_waitF.sh`.

The frame-usage row is the one that says whether a WARPED frame is exploited like a linear
one: §42's linear pinned arm puts 43.4% / 41.1% of first-layer input weight mass on the
pinned 3 of 64 dimensions against a 4.69% null.
"""
from __future__ import annotations
import json, sys, time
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

RUNS, OUT = ROOT / "runs", ROOT / "runs" / "sep08"
FLOOR = -7.8016


def main() -> int:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    idx = CityIndex.load(CACHE / FRAME); xyz = idx.xyz
    region = np.load(REGION_FILE)["region"].astype(int)
    Rb = F.random_R(64, 3, 12345)
    rows, t0 = {}, time.time()
    for s in (0, 1, 2):
        run = f"t56_NLPINa_transformer_seed{s}"
        ck = RUNS / run / "ckpt_final.pt"
        if not ck.exists():
            print(f"  {run}: no ckpt_final.pt, skipped"); continue
        cfg = json.loads((RUNS / run / "config.json").read_text())
        mcfg = ModelConfig(**cfg["model"])
        model = SetTransformer(mcfg).to(dev)
        blob = torch.load(ck, map_location=dev, weights_only=False)
        model.load_state_dict(blob["model"]); model.eval()
        acc = score(model, exams("t28"), cfg["y_mean"], cfg["y_std"], dev)
        E = blob["model"]["embed.weight"].float().cpu().numpy().astype(np.float64)
        st = score_table_at(E, xyz, region, 64)
        raw = st["results"][PRIMARY]["summary"]["off_diagonal"]["median"]
        # frame usage: share of first-layer input weight mass on the pinned 3 dims
        Wp = model.proj.weight.detach().cpu().numpy().astype(np.float64)   # [d_model, 64]
        tot = float((Wp ** 2).sum())
        inR = float(((Wp @ Rb) ** 2).sum())
        hist = json.loads((RUNS / run / "history.json").read_text())
        resid = [h.get("pin_frame_residual") for h in hist
                 if h.get("pin_frame_residual") is not None]
        rows[run] = {
            "seed": s, "encoding_variant": "NLPIN-a", "body": "128x6",
            "steps": cfg["train"]["steps"], "checkpoint_sha256": F.sha256_file(ck)[:16],
            "accuracy": acc,
            "registration_raw": float(raw), "registration_gap": float(raw - FLOOR),
            "pca_pr": float(st["pca"]["participation_ratio"]),
            "dim_95": int(st["pca"]["dim_95"]),
            "frame_weight_mass": inR / tot, "frame_weight_mass_null": 3.0 / 64.0,
            "pin_frame_residual_max": float(max(resid)) if resid else None,
            "pin_frame_residual_n": len(resid),
            "table_energy_in_R": float(((E @ Rb) ** 2).sum() / (E ** 2).sum()),
        }
        r = rows[run]
        print(f"\n=== {run} sha {r['checkpoint_sha256']} ===")
        print(f"  accuracy seen {acc['seenwin']:.4f} held {acc['heldwin']:.4f}")
        print(f"  registration gap {r['registration_gap']:+.3f} (raw {r['registration_raw']:.3f})")
        print(f"  frame weight mass {r['frame_weight_mass']:.4f} (null {3/64:.4f})  "
              f"table energy in R {r['table_energy_in_R']:.4f}")
        print(f"  pin residual max {r['pin_frame_residual_max']:.3e} over "
              f"{r['pin_frame_residual_n']} checks")
    dest = OUT / "t56_blockF_nlpin_table.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with single_writer(dest):
        dest.write_text(json.dumps(
            {"task": "t56_blockF_nlpin_table_and_exam", "floor": FLOOR,
             "reference": {"baseline_accuracy": 0.8243, "accuracy_sd": 0.0033,
                           "baseline_registration_gap": -2.181, "gap_sd": 0.503,
                           "pinned_linear_frame_weight_mass": [0.434, 0.411],
                           "frame_weight_mass_null": 3.0 / 64.0},
             "arms": rows, "total_seconds": round(time.time() - t0, 1),
             "complete": len(rows) == 3}, indent=2, default=float))
    print(f"\nwrote {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
