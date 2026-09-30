#!/usr/bin/env python3
"""
Task 57 Block A -- NLPIN-b, the CURVED-MANIFOLD positive control.

WHY. NLPIN-a (§56) warps the coordinates but still writes them into the FIXED linear
3-D subspace span(R). §49 d1's gradient-fraction statistic projects onto exactly such a
subspace, so it was always going to fire there (0.868 vs 0.0469 chance). NLPIN-b removes
the fixed subspace: the positional content lies on a CURVED 3-manifold in R^64 whose
tangent space varies from city to city. It is the actual test of d1 and d2.

CONSTRUCTION -- exactly ONE change from NLPIN-a: the lift.

    u        = the SAME warped coordinates NLPIN-a uses
               (frames.smooth_warp seed=7, n_blocks=3, strength=0.6, freq=3.0, then
               centred and rescaled to the raw coordinate RMS -- i.e. the interior of
               frames.table_nonlinear, lifted out so the lift can be replaced)
    NLPIN-a  S = normalise( u @ R.T )                 <- LINEAR lift, image = span(R)
    NLPIN-b  S = normalise( g(u) ),  g(u) = A @ psi(u)   <- CURVED lift

    psi(u) = [ u ; s * sin(K u + p) ] in R^(3+q),  A: 64 x (3+q) orthonormal columns

`psi` has the identity as its first three components, so it is injective by inspection
and g = A psi is injective because A has orthonormal columns. The image is a smooth
3-manifold that is NOT contained in any 3-D linear subspace -- that is the whole point.

THE TANGENT SPACE, ANALYTIC.
    J_psi(u) = [ I_3 ; s * diag(cos(K u + p)) K ]      (3+q) x 3
    J_g(u)   = A @ J_psi(u)                            64 x 3
The warp is a diffeomorphism of R^3, so the tangent space of the IMAGE at city i does
not depend on whether it is parametrised by x or by u -- no need to differentiate the
warp. T_i = colspace(J_g(u_i)), obtained by QR.

THE FROZEN SUBSPACE, AND A DELIBERATE DEVIATION FROM THE BRIEF.
The brief says: constrain F per row orthogonal to the LOCAL TANGENT SPACE. Tangent-only
is not sufficient for the frame-intact assertion to MEAN anything. The pin freezes the
row's projection onto the pinned subspace and leaves the complement free; if the pinned
subspace is T_i alone, then the component of the position S_i lying OUTSIDE T_i is
unfrozen and training is free to destroy it. The frame would then not be intact in any
sense the assertion could check.

So the frozen per-row subspace is
    U_i = orth([ S_i , J_g(u_i) ])                     64 x 4 (generically)
which CONTAINS the tangent space (so the brief's constraint holds, strictly stronger)
and contains the position itself (so proj_{U_i}(E_i) == sqrt(f) a S_i exactly, and the
frame is provably intact at every step). Consequence for §49 d1: the correct null is
4/64 = 0.0625, not 3/64 = 0.0469. Both are reported -- the 4-D statistic with its own
null, and the 3-D tangent-only restriction with null 0.0469 for direct comparability to
NLPIN-a's 0.868 and the linear pinned arm's 0.828.

EVERYTHING ELSE MATCHES §42 / §56 EXACTLY -- f=0.900, a from baseline_row_norm_rms(),
the same complement noise seed (1000+seed), the same project-then-rescale order, the
same npz field names. `R` is written with ndim 3 (V, 64, k): src/swm/train.py detects
that and applies the pin per row.

    python3 scripts/t57_nlpinb.py --f 0.9 --seed 0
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
OUT_DIR = RUNS / "sep09" / "t57_nlpinb"

# §47 c2 / t51_blockC.py T8_nonlinear / §56 NLPIN-a, verbatim.
WARP = dict(seed=7, n_blocks=3, strength=0.6, freq=3.0)
# The curved lift.
LIFT = dict(seed=31337, q=12, freq=6.0)   # chosen on the curvature probe: see t57_nlpinb_probe.txt


def warped_coords(X: np.ndarray, ret_ops: bool = False):
    """The interior of frames.table_nonlinear, up to but not including `@ R.T`.

    `ret_ops` additionally returns everything needed to map a NEW point through the same
    warp -- the coupling ops and the centre/scale constants, which are computed from the
    full city set and must NOT be recomputed for a single new point. Block C's invented
    city depends on this: an invented row has to be CONSTRUCTED from the frame, exactly,
    not fitted."""
    z, meta, ops = F.smooth_warp(X, seed=WARP["seed"], n_blocks=WARP["n_blocks"],
                                 strength=WARP["strength"], freq=WARP["freq"])
    ctr = z.mean(0, keepdims=True)
    scl = np.sqrt((X ** 2).sum(1).mean()) / np.sqrt(((z - ctr) ** 2).sum(1).mean())
    z = (z - ctr) * scl
    return (z, meta, {"ops": ops, "centre": ctr, "scale": float(scl)}) if ret_ops \
        else (z, meta)


def warp_new(Xnew: np.ndarray, wmap: dict) -> np.ndarray:
    """Push a NEW coordinate through the SAME warp and the SAME centre/scale."""
    z = np.asarray(Xnew, float).copy()
    for Q, A, k, ph in wmap["ops"]:
        z = z @ Q.T
        w = z.copy()
        w[:, 1] += A[0] * np.sin(k[0] * z[:, 0] + ph[0])
        w[:, 2] += (A[1] * np.sin(k[1] * z[:, 0] + ph[1])
                    + A[2] * np.sin(k[2] * z[:, 1] + ph[2]))
        z = w
    return (z - wmap["centre"]) * wmap["scale"]


def lift_params(s: float, d: int = 64) -> dict:
    rng = np.random.default_rng(LIFT["seed"])
    q = LIFT["q"]
    K = rng.normal(scale=LIFT["freq"] / np.sqrt(3.0), size=(q, 3))
    p = rng.uniform(0, 2 * np.pi, size=q)
    A = np.linalg.qr(rng.normal(size=(d, 3 + q)))[0][:, :3 + q]     # orthonormal columns
    return {"K": K, "p": p, "A": A, "s": float(s), "q": q, "d": d}


def lift(u: np.ndarray, s: float, d: int = 64):
    """g(u) = A psi(u), with the analytic Jacobian. Returns G (n,d), Jg (n,d,3)."""
    lp = lift_params(s, d)
    K, p, A, q = lp["K"], lp["p"], lp["A"], lp["q"]
    th = u @ K.T + p                                                # (n,q)
    psi = np.hstack([u, s * np.sin(th)])                            # (n,3+q)
    G = psi @ A.T                                                   # (n,d)
    # J_psi = [I3 ; s diag(cos th) K]  -> (n, 3+q, 3)
    n = u.shape[0]
    Jpsi = np.zeros((n, 3 + q, 3))
    Jpsi[:, :3, :] = np.eye(3)
    Jpsi[:, 3:, :] = s * np.cos(th)[:, :, None] * K[None, :, :]
    Jg = np.einsum('dm,nmk->ndk', A, Jpsi)                          # (n,d,3)
    return G, Jg, dict(K_shape=list(K.shape), s=float(s), q=q,
                       lift_seed=LIFT["seed"], lift_freq=LIFT["freq"])


def curvature_report(S: np.ndarray, T: np.ndarray) -> dict:
    """Is this actually a curved manifold, or a linear subspace in disguise?"""
    Sc = S - S.mean(0)
    ev = np.linalg.svd(Sc, compute_uv=False) ** 2
    ev = ev / ev.sum()
    # principal angles between per-city tangent spaces and the GLOBAL best 3-D subspace
    Vg = np.linalg.svd(Sc, full_matrices=False)[2][:3].T            # (d,3)
    ang = np.degrees(np.arccos(np.clip(
        np.linalg.svd(np.einsum('ndk,dm->nkm', T, Vg), compute_uv=False), -1, 1)))
    # pairwise tangent-space disagreement, 2000 random city pairs
    rng = np.random.default_rng(5)
    i = rng.integers(0, len(T), 2000); j = rng.integers(0, len(T), 2000)
    pang = np.degrees(np.arccos(np.clip(
        np.linalg.svd(np.einsum('ndk,ndm->nkm', T[i], T[j]), compute_uv=False), -1, 1)))
    return {
        "linear_3d_var_share": float(ev[:3].sum()),
        "linear_4d_var_share": float(ev[:4].sum()),
        "linear_10d_var_share": float(ev[:10].sum()),
        "n_dims_for_95pct_var": int(np.searchsorted(np.cumsum(ev), 0.95) + 1),
        "tangent_vs_global3d_max_principal_angle_deg_mean": float(ang[:, -1].mean()),
        "tangent_pairwise_max_principal_angle_deg_mean": float(pang[:, -1].mean()),
        "tangent_pairwise_max_principal_angle_deg_p90": float(np.percentile(pang[:, -1], 90)),
    }


def build(f: float, seed: int, s: float):
    idx = CityIndex.load(CACHE / FRAME)
    X, km_per_unit = F.unit_rms(idx.xyz)
    u, warp_meta, wmap = warped_coords(X, ret_ops=True)
    R_lin = F.random_R(64, 3, 12345)

    # NLPIN-a's frame, for the one-change comparison.
    S_a = u @ R_lin.T
    S_a = S_a / np.sqrt((S_a ** 2).sum(1).mean())

    G, Jg, lift_meta = lift(u, s)
    S = G / np.sqrt((G ** 2).sum(1).mean())                 # row-RMS exactly 1
    Jg = Jg / np.sqrt((G ** 2).sum(1).mean())               # same scaling, so T unchanged

    # per-row orthonormal tangent basis T_i (d,3) and frozen basis U_i (d,4)
    T = np.linalg.qr(Jg)[0]                                             # (n,d,3)
    aug = np.concatenate([S[:, :, None], Jg], axis=2)                   # (n,d,4)
    U, Rq = np.linalg.qr(aug)                                           # (n,d,4)
    # sign/rank hygiene: a column of Rq with tiny diagonal means rank deficiency
    rank_min = float(np.abs(np.einsum('nkk->nk', Rq)).min())

    c, base_meta = baseline_row_norm_rms()
    a = c
    b = c / np.sqrt(S.shape[1])
    pinned = np.sqrt(f) * a * S

    N = np.random.default_rng(1000 + seed).normal(size=S.shape)
    N = N * np.sqrt(N.shape[1]) / np.sqrt((N ** 2).sum(1).mean())
    Fc = np.sqrt(1.0 - f) * b * N
    # THE per-row constraint: F_i orthogonal to U_i (which contains T_i).
    Fc = Fc - np.einsum('nk,ndk->nd', np.einsum('nd,ndk->nk', Fc, U), U)
    cur = float((Fc ** 2).sum(1).mean())
    want = (1.0 - f) * c ** 2
    sc = np.sqrt(want / cur) if cur > 0 else 0.0
    Fc = Fc * sc

    E = pinned + Fc
    rn = np.linalg.norm(E, axis=1)

    cos_a = float(np.mean(np.sum(S * S_a, 1)
                          / (np.linalg.norm(S, axis=1) * np.linalg.norm(S_a, axis=1))))
    Z = np.hstack([u, np.ones((u.shape[0], 1))])
    W_ls, *_ = np.linalg.lstsq(Z, S, rcond=None)
    lin_r2 = float(1.0 - ((S - Z @ W_ls) ** 2).sum() / ((S - S.mean(0)) ** 2).sum())
    Zx = np.hstack([X, np.ones((X.shape[0], 1))])
    Wx, *_ = np.linalg.lstsq(Zx, S, rcond=None)
    lin_r2_x = float(1.0 - ((S - Zx @ Wx) ** 2).sum() / ((S - S.mean(0)) ** 2).sum())

    # injectivity, empirically: no two cities collide, and the bi-Lipschitz ratio
    rng = np.random.default_rng(11)
    ii = rng.integers(0, len(X), 20000); jj = rng.integers(0, len(X), 20000)
    m = ii != jj
    ii, jj = ii[m], jj[m]
    du = np.linalg.norm(u[ii] - u[jj], axis=1)
    dS = np.linalg.norm(S[ii] - S[jj], axis=1)
    ratio = dS / np.maximum(du, 1e-12)

    frozen = np.einsum('nd,ndk->nk', E, U)
    frozen_p = np.einsum('nd,ndk->nk', pinned, U)

    meta = {
        "arm": "nlpin_b_curved_manifold", "encoding_variant": "NLPIN-b",
        "warp": dict(WARP), "warp_meta": warp_meta, "lift": lift_meta,
        "lift_amplitude_s": float(s),
        "f": f, "a": float(a), "b": float(b), "seed": seed,
        "R_seed_linear_reference": 12345, "noise_seed": 1000 + seed,
        "pin_k_per_row": int(U.shape[2]), "pin_null_fraction": float(U.shape[2] / 64),
        "tangent_k_per_row": 3, "tangent_null_fraction": 3 / 64,
        "qr_min_abs_diag": rank_min,
        "complement_rescale": float(sc),
        "baseline_row_norm_rms": c, "baseline_init": base_meta,
        "achieved_row_norm_rms": float(np.sqrt((rn ** 2).mean())),
        "achieved_row_norm_mean": float(rn.mean()),
        "achieved_row_norm_sd": float(rn.std()),
        "achieved_signal_fraction": float((pinned ** 2).sum() / (E ** 2).sum()),
        "pinned_row_norm_rms": float(np.sqrt((pinned ** 2).sum(1).mean())),
        "complement_row_norm_rms": float(np.sqrt((Fc ** 2).sum(1).mean())),
        # the frame-intact quantity the training loop asserts on
        "init_frame_residual": float(np.linalg.norm(frozen - frozen_p)
                                     / np.linalg.norm(frozen_p)),
        "complement_leak": float(np.abs(np.einsum('nd,ndk->nk', Fc, U)).max()),
        "position_recoverable_from_frozen_resid": float(
            np.linalg.norm(np.einsum('nk,ndk->nd', frozen_p, U) - pinned)
            / np.linalg.norm(pinned)),
        "n_free_dims": int(S.shape[1] - U.shape[2]),
        "km_per_unit": km_per_unit,
        # nonlinearity / curvature witnesses
        "curved_vs_nlpin_a_row_cosine": cos_a,
        "global_linear_reader_r2_on_frame_from_warped_u": lin_r2,
        "global_linear_reader_r2_on_frame_from_true_x": lin_r2_x,
        "frame_in_span_R_residual_LINEAR_REF": float(
            np.linalg.norm(pinned - (pinned @ R_lin) @ R_lin.T) / np.linalg.norm(pinned)),
        "injective_min_pair_dist": float(dS.min()),
        "bilipschitz_ratio_min": float(ratio.min()),
        "bilipschitz_ratio_max": float(ratio.max()),
        "pca": F.pca_spectrum(E),
    }
    meta.update(curvature_report(S, T))
    # THE MAP, so Block C can construct an invented city's row exactly rather than fit it.
    gmap = {"wmap": wmap, "lift": lift_params(s), "G_rms": float(np.sqrt((G ** 2).sum(1).mean())),
            "unit_rms_km_per_unit": km_per_unit, "a": float(a), "f": f,
            "xyz_mean_unused": None}
    return E, pinned, U, T, meta, gmap


def row_for(xyz_new: np.ndarray, gmap: dict):
    """The NLPIN-b frozen row, and its local frame, for a location NOT in the vocabulary.

    Exactly the construction `build` applies to the 9,521 real cities: the same warp, the
    same centre/scale, the same lift, the same global RMS normaliser. Verified in
    `--check-map` by reproducing P bit-for-bit on the real cities.
    """
    u = warp_new(np.atleast_2d(xyz_new), gmap["wmap"])
    lp = gmap["lift"]
    K, p, A, s, q = lp["K"], lp["p"], lp["A"], lp["s"], lp["q"]
    th = u @ K.T + p
    G = np.hstack([u, s * np.sin(th)]) @ A.T
    n = u.shape[0]
    Jpsi = np.zeros((n, 3 + q, 3))
    Jpsi[:, :3, :] = np.eye(3)
    Jpsi[:, 3:, :] = s * np.cos(th)[:, :, None] * K[None, :, :]
    Jg = np.einsum('dm,nmk->ndk', A, Jpsi) / gmap["G_rms"]
    S = G / gmap["G_rms"]
    pinned = np.sqrt(gmap["f"]) * gmap["a"] * S
    U = np.linalg.qr(np.concatenate([S[:, :, None], Jg], axis=2))[0]
    T = np.linalg.qr(Jg)[0]
    return pinned, U, T


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--f", type=float, default=0.9)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--s", type=float, default=0.75, help="curved-lift amplitude")
    p.add_argument("--probe", action="store_true", help="report curvature only, no write")
    p.add_argument("--check-map", action="store_true",
                   help="verify row_for() reproduces the real cities' P bit-for-bit")
    p.add_argument("--freq", type=float, default=None, help="override lift frequency")
    a = p.parse_args(argv)

    if a.freq is not None:
        LIFT["freq"] = a.freq
    if a.probe:
        for s in [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]:
            _, _, _, _, m, _ = build(a.f, a.seed, s)
            print(f"s={s:4.2f} lin3d_var={m['linear_3d_var_share']:.4f} "
                  f"lin_r2_u={m['global_linear_reader_r2_on_frame_from_warped_u']:.4f} "
                  f"n95={m['n_dims_for_95pct_var']:3d} "
                  f"tang_pair_ang={m['tangent_pairwise_max_principal_angle_deg_mean']:6.2f} "
                  f"biLip=[{m['bilipschitz_ratio_min']:.3f},{m['bilipschitz_ratio_max']:.3f}] "
                  f"cos_a={m['curved_vs_nlpin_a_row_cosine']:+.3f}")
        return 0

    if a.check_map:
        # The map must reproduce the TABLE, or an invented city's row is not the frame's
        # value at that location and c2 measures nothing.
        E, P, U, T, meta, gmap = build(a.f, a.seed, a.s)
        idx = CityIndex.load(CACHE / FRAME)
        X, _ = F.unit_rms(idx.xyz)
        P2, U2, T2 = row_for(X, gmap)
        dP = float(np.abs(P2 - P).max())
        dU = float(np.abs(np.abs(np.einsum('ndk,ndm->nkm', U2, U)) - np.eye(U.shape[2])).max())
        dT = float(np.abs(np.abs(np.einsum('ndk,ndm->nkm', T2, T)) - np.eye(3)).max())
        print(json.dumps({"P_max_abs_diff": dP, "U_subspace_max_dev": dU,
                          "T_subspace_max_dev": dT}, indent=2))
        assert dP < 1e-12, dP
        assert dU < 1e-8 and dT < 1e-8, (dU, dT)
        print("MAP VERIFIED: row_for() reproduces the table exactly")
        return 0

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"nlpin_b_f{a.f:.2f}_s{a.s:.2f}_seed{a.seed}.npz"
    with single_writer(out):
        E, P, U, T, meta, gmap = build(a.f, a.seed, a.s)
        np.savez(out, E_init=E.astype(np.float32), P=P.astype(np.float32),
                 R=U.astype(np.float32), T_tangent=T.astype(np.float32),
                 meta=json.dumps(meta))
    assert abs(meta["achieved_row_norm_rms"] - 0.15986) < 1e-4, meta["achieved_row_norm_rms"]
    assert abs(meta["achieved_signal_fraction"] - a.f) < 1e-3, meta["achieved_signal_fraction"]
    assert meta["init_frame_residual"] < 1e-6, meta["init_frame_residual"]
    assert meta["position_recoverable_from_frozen_resid"] < 1e-6, \
        meta["position_recoverable_from_frozen_resid"]
    assert meta["injective_min_pair_dist"] > 0, "lift collided two cities"
    print(json.dumps(meta, indent=2, default=float))
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
