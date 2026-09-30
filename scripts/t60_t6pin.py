#!/usr/bin/env python3
"""
Task 60 Block B -- T6, the FLOOR of the calibration ladder, trained.

WHY TWO ARMS. The brief asks for "T6 (random rows), trained", on the rationale that
"its embedding rows carry no position, so any rise across depth on T6 is produced by
attention mixing and the target's construction, not by learned geometry."

That rationale is NOT delivered by the ladder's usual pin. `train.py`'s `--embed-pin`
freezes only span(R) -- 3 of 64 dimensions -- and leaves the other 61 FREE. An arm built
that way would learn position in the free complement exactly as the baseline does, read
at the baseline, and close the Block D gate for a construction reason rather than a real
one. That is precisely the failure mode §55e found for T3-5: a control made vacuous by a
construction choice that was never checked. So BOTH arms are built and both are reported:

  mode=perm    f=0.900, 3 of 64 dims pinned.  S = normalise( X[perm] @ R.T ).
               ONE change from `task46_pin.build` (§42's subspace_pinned / T1): the
               city -> position assignment is SHUFFLED. Distributionally identical to
               T1 in every respect -- same frame geometry, same row norms, same PCA
               spectrum, same pin budget, same free complement -- and carries no true
               position. This is the arm MATCHED to T1 / T3-50 / NLPIN-b, and it bounds
               "no GIVEN frame, same pin budget".

  mode=frozen  ALL 64 dims pinned.  P = frames.table_random(...), which is bit-for-bit
               `t58_common.get_table("T6_random")` -- the SAME T6 table §48/§55/§58
               scored. R = random_R(64, 64) is a full orthonormal basis, so
               `_apply_pin`'s  E <- E - (E R) R^T + P  collapses to  E <- P  exactly:
               the embedding is a frozen random code per city for all 60k steps and
               NOTHING positional can ever enter it. This is the brief's stated floor,
               and it bounds "no position in the embedding at all".

The two together separate "the floor is low" from "the floor is low because the arm was
crippled". Task performance is reported for both: an arm that cannot do the task at all
is not a subject, and that has to be read off the numbers rather than assumed.

    python3 scripts/t60_t6pin.py --mode perm   --f 0.9 --seed 0
    python3 scripts/t60_t6pin.py --mode frozen --seed 0
"""
from __future__ import annotations

import argparse, json, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from swm import frames as F                                       # noqa: E402
from swm.cities import CityIndex                                  # noqa: E402
from swm.locks import single_writer                               # noqa: E402
from task45_init import baseline_row_norm_rms                     # noqa: E402

CACHE, RUNS = ROOT / "data" / "cache", ROOT / "runs"
FRAME = "cities_cities15000_wdedup_pop50000.parquet"
OUT_DIR = RUNS / "sep13" / "t60_t6pin"

SYN_SEED = 7          # task45_stage0.SYN_SEED -- the frozen T6 noise stream
R_SEED = 12345        # frames.random_R basis, §42/§45/§56/§59 all use it
PERM_SEED = 60        # the ONE new random choice in mode=perm


def _t6_canonical(n: int) -> np.ndarray:
    """`t58_common.get_table("T6_random")`, recomputed here from the same two calls so
    this file has no import cycle. Asserted bit-identical below."""
    import torch
    ck = torch.load(RUNS / "t39_d64_transformer_seed0" / "ckpt_final.pt",
                    map_location="cpu", weights_only=False)
    ref = ck["model"]["embed.weight"].detach().numpy().astype(np.float64)
    return np.asarray(F.table_random(n, 64, np.linalg.norm(ref, axis=1), SYN_SEED),
                      float)


def build_perm(f: float, seed: int):
    """T1 with the city->position map shuffled. One change from task46_pin.build."""
    idx = CityIndex.load(CACHE / FRAME)
    X, km_per_unit = F.unit_rms(idx.xyz)
    R = F.random_R(64, 3, R_SEED)

    S_lin = X @ R.T
    S_lin = S_lin / np.sqrt((S_lin ** 2).sum(1).mean())

    # THE ONE CHANGE against task46_pin.build: the rows are permuted, so the frame is
    # geometrically identical to T1 and positionally meaningless.
    perm = np.random.default_rng(PERM_SEED + seed).permutation(idx.n)
    S = X[perm] @ R.T
    S = S / np.sqrt((S ** 2).sum(1).mean())

    c, base_meta = baseline_row_norm_rms()
    a = c
    b = c / np.sqrt(S.shape[1])
    pinned = np.sqrt(f) * a * S

    N = np.random.default_rng(1000 + seed).normal(size=S.shape)
    N = N * np.sqrt(N.shape[1]) / np.sqrt((N ** 2).sum(1).mean())
    Fc = np.sqrt(1.0 - f) * b * N
    Fc = Fc - (Fc @ R) @ R.T
    cur = float((Fc ** 2).sum(1).mean())
    want = (1.0 - f) * c ** 2
    s = np.sqrt(want / cur) if cur > 0 else 0.0
    Fc = Fc * s

    E = pinned + Fc
    rn = np.linalg.norm(E, axis=1)

    # The witness that makes this T6 rather than T1: a global linear reader recovers the
    # TRUE coordinates from the frame at chance, while the frame is still an exact rigid
    # image of the (permuted) coordinate cloud.
    Z = np.hstack([X, np.ones((X.shape[0], 1))])
    W_ls, *_ = np.linalg.lstsq(Z, S, rcond=None)
    lin_r2_true = float(1.0 - ((S - Z @ W_ls) ** 2).sum() / ((S - S.mean(0)) ** 2).sum())
    Zp = np.hstack([X[perm], np.ones((X.shape[0], 1))])
    W_p, *_ = np.linalg.lstsq(Zp, S, rcond=None)
    lin_r2_perm = float(1.0 - ((S - Zp @ W_p) ** 2).sum() / ((S - S.mean(0)) ** 2).sum())

    meta = {
        "arm": "t6_perm_pinned", "encoding_variant": "T6-perm",
        "mode": "perm", "perm_seed": PERM_SEED + seed, "n_pinned_dims": 3,
        "f": f, "a": float(a), "b": float(b), "seed": seed,
        "R_seed": R_SEED, "noise_seed": 1000 + seed,
        "complement_rescale": float(s),
        "baseline_row_norm_rms": c, "baseline_init": base_meta,
        "achieved_row_norm_rms": float(np.sqrt((rn ** 2).mean())),
        "achieved_row_norm_mean": float(rn.mean()),
        "achieved_row_norm_sd": float(rn.std()),
        "achieved_signal_fraction": float(((E @ R) ** 2).sum() / (E ** 2).sum()),
        "pinned_row_norm_rms": float(np.sqrt((pinned ** 2).sum(1).mean())),
        "complement_row_norm_rms": float(np.sqrt((Fc ** 2).sum(1).mean())),
        "init_frame_residual": float(
            np.linalg.norm(E @ R - pinned @ R) / np.linalg.norm(pinned @ R)),
        "complement_leak": float(np.abs(Fc @ R).max()),
        "n_free_dims": int(S.shape[1] - R.shape[1]),
        "km_per_unit": km_per_unit,
        "frame_in_span_R_residual": float(
            np.linalg.norm(pinned - (pinned @ R) @ R.T) / np.linalg.norm(pinned)),
        # witnesses
        "global_linear_reader_r2_on_TRUE_coords": lin_r2_true,
        "global_linear_reader_r2_on_PERMUTED_coords": lin_r2_perm,
        "pca": F.pca_spectrum(E),
    }
    return E, pinned, R, meta


def build_frozen(seed: int):
    """The project's canonical T6 table, frozen WHOLE for the entire run."""
    idx = CityIndex.load(CACHE / FRAME)
    X, km_per_unit = F.unit_rms(idx.xyz)
    P = _t6_canonical(idx.n)
    # A full orthonormal basis of R^64: the pin then reads E <- E - (E R) R^T + P == P.
    R = F.random_R(64, 64, R_SEED)
    E = P.copy()
    rn = np.linalg.norm(E, axis=1)

    Z = np.hstack([X, np.ones((X.shape[0], 1))])
    W_ls, *_ = np.linalg.lstsq(Z, E, rcond=None)
    lin_r2_true = float(1.0 - ((E - Z @ W_ls) ** 2).sum() / ((E - E.mean(0)) ** 2).sum())

    meta = {
        "arm": "t6_frozen_whole", "encoding_variant": "T6-frozen",
        "mode": "frozen", "n_pinned_dims": 64, "n_free_dims": 0,
        "f": 1.0, "seed": seed, "R_seed": R_SEED, "syn_seed": SYN_SEED,
        "table_source": "frames.table_random(V,64,row_norms(t39_d64_transformer_seed0),7)"
                        " == t58_common.get_table('T6_random')",
        "achieved_row_norm_rms": float(np.sqrt((rn ** 2).mean())),
        "achieved_row_norm_mean": float(rn.mean()),
        "achieved_row_norm_sd": float(rn.std()),
        "km_per_unit": km_per_unit,
        "pin_is_identity_on_full_space": float(
            np.linalg.norm(R @ R.T - np.eye(64))),
        "global_linear_reader_r2_on_TRUE_coords": lin_r2_true,
        "pca": F.pca_spectrum(E),
    }
    return E, P, R, meta


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", required=True, choices=("perm", "frozen"))
    p.add_argument("--f", type=float, default=0.9)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = (OUT_DIR / f"t6_perm_f{a.f:.2f}_seed{a.seed}.npz" if a.mode == "perm"
           else OUT_DIR / f"t6_frozen_seed{a.seed}.npz")
    with single_writer(out):
        E, P, R, meta = (build_perm(a.f, a.seed) if a.mode == "perm"
                         else build_frozen(a.seed))
        np.savez(out, E_init=E.astype(np.float32), P=P.astype(np.float32),
                 R=R.astype(np.float32), meta=json.dumps(meta))

    if a.mode == "perm":
        # The assertions that make this §42's arm with only the encoding changed.
        assert abs(meta["achieved_row_norm_rms"] - 0.15986) < 1e-4, meta["achieved_row_norm_rms"]
        assert abs(meta["achieved_signal_fraction"] - a.f) < 1e-3, meta["achieved_signal_fraction"]
        assert meta["init_frame_residual"] < 1e-6, meta["init_frame_residual"]
        assert meta["frame_in_span_R_residual"] < 1e-6, meta["frame_in_span_R_residual"]
        # And the one that makes it T6 rather than T1: no true position in the frame.
        assert meta["global_linear_reader_r2_on_TRUE_coords"] < 0.01, \
            meta["global_linear_reader_r2_on_TRUE_coords"]
        assert meta["global_linear_reader_r2_on_PERMUTED_coords"] > 0.999, \
            meta["global_linear_reader_r2_on_PERMUTED_coords"]
    else:
        assert meta["pin_is_identity_on_full_space"] < 1e-10, \
            meta["pin_is_identity_on_full_space"]
        assert meta["global_linear_reader_r2_on_TRUE_coords"] < 0.01, \
            meta["global_linear_reader_r2_on_TRUE_coords"]
        # bit-identity with the T6 every other section scored
        import importlib
        sys.path.insert(0, str(ROOT / "scripts"))
        t58 = importlib.import_module("t58_common")
        E_ref, lab, _ = t58.get_table("T6_random")
        assert np.array_equal(E.astype(np.float64), np.asarray(E_ref, float)), \
            "T6 table is NOT bit-identical to t58_common.get_table('T6_random')"
        meta["bit_identical_to"] = lab
        print(f"bit-identity with t58_common.get_table('T6_random'): OK  [{lab}]")

    print(json.dumps(meta, indent=2, default=float))
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
