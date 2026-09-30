#!/usr/bin/env python3
"""
Task 65 Block C -- the frozen tables for TRANSPLANT-s{1,2} and FROZEN-OWN-s{1,2}.

Reuses the Task 62 A4 / Task 64 B builders unchanged (same pin device, same R_SEED, same
witnesses); the ONLY thing set here is each builder's source table and output path.

  TRANSPLANT-s<k>  : null (pair-MLP, hidden 742) seed k's table IF IT EXISTS, else seed 0's.
                     At the frozen operating point only `t39_d64_pairmlp_seed0` exists
                     (`t46nw128_pairmlp_*` is hidden 128, not parameter-matched;
                     `t39b_d64_pairmlp_seed0` trains on a pair-holdout stream), so both
                     transplant seeds vary the BODY only; table-seed variance on the null
                     side stays unmeasured.
  FROZEN-OWN-s<k>  : `t39_d64_transformer_seed<k>/ckpt_final.pt` embed.weight at step 60k.

    python3 scripts/t65_tables.py --seeds 1 2
"""
from __future__ import annotations

import argparse, hashlib, json, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import t62_transplant as TP                                        # noqa: E402
import t64_frozenown as FO                                         # noqa: E402

RUNS = ROOT / "runs"
OUT = RUNS / "sep29" / "t65_tables"
SEENWIN_FLOOR = 0.6572    # T6-frozen seenwin (runs/t60_T6frozen_transformer_seed0)


def sha16(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a, dtype=np.float32).tobytes()).hexdigest()[:16]


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2])
    a = p.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    report = {}
    for s in a.seeds:
        # TRANSPLANT: null seed s if it exists, else seed 0
        cand = RUNS / f"t39_d64_pairmlp_seed{s}" / "embedding_table.npy"
        TP.NULL_TABLE = cand if cand.exists() else RUNS / "t39_d64_pairmlp_seed0" / "embedding_table.npy"
        E, P, R, meta = TP.build(s)
        meta.update(arm="t65_transplant", source_table=str(TP.NULL_TABLE.relative_to(ROOT)),
                    source_run=TP.NULL_TABLE.parent.name,
                    null_seed_exists=cand.exists(), table_sha16_f32=sha16(P),
                    seenwin_floor=SEENWIN_FLOOR)
        np.savez(OUT / f"transplant_seed{s}.npz", E_init=E.astype(np.float32),
                 P=P.astype(np.float32), R=R.astype(np.float32), meta=json.dumps(meta))
        report[f"transplant_s{s}"] = {k: meta[k] for k in
            ("source_run", "null_seed_exists", "table_sha16_f32", "pin_collapse_max_err",
             "R_orthonormality_max_err", "global_linear_reader_r2_on_TRUE_coords")}

        # FROZEN-OWN: the baseline model's own seed-s table
        FO.OWN_CKPT = RUNS / f"t39_d64_transformer_seed{s}" / "ckpt_final.pt"
        E, P, R, meta = FO.build(s)
        meta.update(arm="t65_frozenown", source_run=f"t39_d64_transformer_seed{s}",
                    table_sha16_f32=sha16(P), seenwin_floor=SEENWIN_FLOOR,
                    table_usefulness_denominator=None)
        np.savez(OUT / f"frozenown_seed{s}.npz", E_init=E.astype(np.float32),
                 P=P.astype(np.float32), R=R.astype(np.float32), meta=json.dumps(meta))
        report[f"frozenown_s{s}"] = {k: meta[k] for k in
            ("source_run", "source_step", "table_sha16_f32", "pin_collapse_max_err",
             "R_orthonormality_max_err", "global_linear_reader_r2_on_TRUE_coords")}
    print(json.dumps(report, indent=2))
    (OUT / "build_report.json").write_text(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
