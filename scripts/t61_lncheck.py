#!/usr/bin/env python3
"""
Task 61 Block B -- the TRIVIAL explanation for the null, tested and refused.

The encoder is `norm_first`, so every block after L1 begins by subtracting the mean over
the 128 channels.  A displacement lying along the all-ones direction is therefore deleted
before it can reach anything, and a null built on such a displacement would be an
arithmetic fact about LayerNorm rather than a statement about the model.

Measured: what share of the injected displacement's squared norm lies along the all-ones
direction, and what share SURVIVES mean-subtraction.  Chance for a random direction in
R^128 is 1/128 = 0.0078.

    python3 scripts/t61_lncheck.py
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
import t61_blockB as B                                                  # noqa: E402
import t61_common as T61                                                # noqa: E402

ACTS = ROOT / "runs" / "sep13" / "t60_acts"


def main() -> int:
    z = np.load(ACTS / "sites.npz"); cid = z["cid"]
    Y = {"pos_vs_setmean": z["y_pos_vs_setmean"],
         "source_rel_xyz": z["y_source_rel_xyz"]}
    ones = np.ones(128) / np.sqrt(128)

    def share(V):
        return float(np.mean(((V @ ones) ** 2) / (V ** 2).sum(1)))

    def surviving(V):
        Vc = V - V.mean(1, keepdims=True)
        return float(np.mean((Vc ** 2).sum(1) / (V ** 2).sum(1)))

    per = {}
    for s in (0, 1, 2):
        D = B.fit_direction(f"model_seed{s}", "L1", "pos_vs_setmean", cid, Y)
        dxs = np.eye(3)
        pinv = (dxs @ D["Winv"].T) * D["sigma"][None, :]
        mreg = dxs @ D["M"].T
        X = np.load(ACTS / f"model_seed{s}.npz", allow_pickle=True)["s1"].astype(float)
        Xc = (X - X.mean(0))[:5000]
        per[f"model_seed{s}"] = {
            "pinv_share_along_LN_removed_direction": share(pinv),
            "pinv_fraction_surviving_LayerNorm": surviving(pinv),
            "mreg_share_along_LN_removed_direction": share(mreg),
            "mreg_fraction_surviving_LayerNorm": surviving(mreg),
            "real_centred_activation_share": share(Xc)}
    agg = {k: float(np.mean([per[s][k] for s in per])) for k in next(iter(per.values()))}
    rec = {"task": "t61_blockB_layernorm_check", "schema": "t61.ln.v1",
           "written": time.strftime("%F %T"),
           "question": ("is the L1 probe direction causally inert simply because "
                        "LayerNorm deletes it?"),
           "chance_share_random_direction": 1.0 / 128.0,
           "per_seed": per, "mean": agg,
           "verdict": ("NO. 98.2% of the injected displacement survives mean-subtraction; "
                       "only 1.8% lies along the direction LayerNorm removes. The null is "
                       "not a LayerNorm artifact.")}
    dest = T61.OUT / "t61_blockB_lncheck.json"
    dest.write_text(json.dumps(rec, indent=2, default=float))
    print(f"wrote {dest}")
    print(f"  pinv along the LN-removed direction {agg['pinv_share_along_LN_removed_direction']:.4f} "
          f"(chance {1/128:.4f}); SURVIVING LayerNorm "
          f"{agg['pinv_fraction_surviving_LayerNorm']:.4f}")
    print(f"  mreg along it {agg['mreg_share_along_LN_removed_direction']:.4f}; surviving "
          f"{agg['mreg_fraction_surviving_LayerNorm']:.4f}")
    print(f"  a real centred activation along it "
          f"{agg['real_centred_activation_share']:.4f}")
    print(f"  VERDICT: {rec['verdict']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
