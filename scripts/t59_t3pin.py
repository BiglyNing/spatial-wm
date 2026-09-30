#!/usr/bin/env python3
"""
Task 59 Block B -- T3-k, the FRAGMENTATION positive control, trained.

WHY. T3 has only ever been scored as a FROZEN table (§45 Stage 0, §48, §58). The
fragmentation hypothesis the coherence sweep is being calibrated against is about what a
TRAINED model does, and §53 found the frozen/trained delta large for NLPIN-b. So T3
needs the same treatment NLPIN-a/b got: freeze the chart frame into the embedding table,
pin it, and train normally on top.

CONSTRUCTION -- exactly ONE change from `task46_pin.build` (§42's subspace_pinned arm),
the same one-change discipline `t56_nlpin.build` follows:

    task46_pin   S = normalise( X @ R.T )                      <- ONE global frame  (T1)
    t56_nlpin    S = normalise( table_nonlinear(X, R, ...) )   <- warped, same subspace
    THIS         S = normalise( table_charts(X, R, region) )   <- per-region charts (T3)

`table_charts` is `swm.frames.table_charts`, UNMODIFIED, called with SYN_SEED=7 exactly
as `t58_common.get_table("T3_charts")` calls it -- so the k=5 arm's frame is bit-for-bit
the frozen T3 that §48/§58 scored. The ONLY thing that varies across the three arms is
the `region` array handed in.

REGIONS. `Frame.region_labels` (`task43_crossregion.py`) is already parameterised by k:
    KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(xyz)
so k=20 and k=50 need NO code change to any builder -- only a different region file.
k=5 reproduces `t43_region.npz` (@da1ccf45741825eb) bit-for-bit; asserted below.

NOTE ON THE SUBSPACE. T3's per-region rotation acts in the 3-D coordinate space BEFORE
the lift through R, so the frame still lies in span(R), a FIXED 3-D subspace -- the pin
is the global (64,3) basis, ndim 2, exactly §42's. T3 is a fragmented frame, not a
curved one; that is the whole point of running it against NLPIN-b.

EVERYTHING ELSE MATCHES §42 / §56 EXACTLY -- f=0.900, a from baseline_row_norm_rms(),
the same R (frames.random_R(64, 3, 12345)), the same complement noise seed (1000+seed),
the same project-then-rescale order, the same npz field names.

    python3 scripts/t59_t3pin.py --k 5  --f 0.9 --seed 0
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
OUT_DIR = RUNS / "sep12" / "t59_t3pin"

SYN_SEED = 7          # task45_stage0.SYN_SEED -- the frozen T3 rotation stream
R_SEED = 12345        # frames.random_R basis, §42/§45/§56 all use it
FROZEN_K5_SHA = "da1ccf45741825eb"


def region_for(k: int) -> tuple[np.ndarray, str, str]:
    """The k-means partition at cluster count k. k=5 is the frozen file; 20/50 are the
    same call at a different k, cached alongside it."""
    if k == 5:
        p = CACHE / "t43_region.npz"
    else:
        p = CACHE / f"t59_region_k{k}.npz"
    if not p.exists():
        raise SystemExit(f"{p} absent -- run t59_mkregions.py first")
    z = np.load(p, allow_pickle=True)
    if int(z["k"]) != k:
        raise SystemExit(f"{p} holds k={int(z['k'])}, asked for {k}")
    sha = F.sha256_file(p)[:16]
    if k == 5 and sha != FROZEN_K5_SHA:
        raise SystemExit(f"k=5 region sha {sha} != frozen {FROZEN_K5_SHA}")
    return z["region"].astype(int), p.name, sha


def build(k: int, f: float, seed: int):
    idx = CityIndex.load(CACHE / FRAME)
    X, km_per_unit = F.unit_rms(idx.xyz)
    R = F.random_R(64, 3, R_SEED)
    region, region_file, region_sha = region_for(k)
    if len(region) != idx.n:
        raise SystemExit(f"region has {len(region)} labels, corpus V={idx.n}")

    # The T1 reference, for the one-change comparison.
    S_lin = X @ R.T
    S_lin = S_lin / np.sqrt((S_lin ** 2).sum(1).mean())

    # THE ONE CHANGE against task46_pin.build: S comes from the per-region charts.
    S, chart_meta = F.table_charts(X, R, region, SYN_SEED)
    S = S / np.sqrt((S ** 2).sum(1).mean())                 # row-RMS exactly 1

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

    # Fragmentation witnesses. A global linear reader must FAIL on T3 (each chart is its
    # own rotation) while a per-region one succeeds exactly -- that is what makes this
    # the fragmentation control rather than another global frame.
    cos = float(np.mean(np.sum(S * S_lin, 1)
                        / (np.linalg.norm(S, axis=1) * np.linalg.norm(S_lin, axis=1))))
    Z = np.hstack([X, np.ones((X.shape[0], 1))])
    W_ls, *_ = np.linalg.lstsq(Z, S, rcond=None)
    lin_r2 = float(1.0 - ((S - Z @ W_ls) ** 2).sum() / ((S - S.mean(0)) ** 2).sum())
    per_reg = []
    for r in np.unique(region):
        m = region == r
        if int(m.sum()) < 10:
            continue
        Zr = np.hstack([X[m], np.ones((int(m.sum()), 1))])
        Wr, *_ = np.linalg.lstsq(Zr, S[m], rcond=None)
        ss = ((S[m] - S[m].mean(0)) ** 2).sum()
        per_reg.append(float(1.0 - ((S[m] - Zr @ Wr) ** 2).sum() / ss) if ss > 0 else np.nan)
    cnt = np.bincount(region)

    meta = {
        "arm": f"t3_charts_k{k}_pinned", "encoding_variant": f"T3-{k}",
        "k_regions": int(k), "region_file": region_file, "region_sha256_16": region_sha,
        "region_sizes": sorted(cnt.tolist()),
        "region_size_min": int(cnt.min()), "region_size_max": int(cnt.max()),
        "region_size_median": float(np.median(cnt)),
        "syn_seed": SYN_SEED, "chart_meta_n": len(chart_meta),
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
        # fragmentation witnesses
        "charts_vs_global_row_cosine": cos,
        "global_linear_reader_r2_on_frame": lin_r2,
        "per_region_linear_reader_r2_mean": float(np.nanmean(per_reg)),
        "per_region_linear_reader_r2_min": float(np.nanmin(per_reg)),
        "n_regions_scored": len(per_reg),
        "frame_in_span_R_residual": float(
            np.linalg.norm(pinned - (pinned @ R) @ R.T) / np.linalg.norm(pinned)),
        "pca": F.pca_spectrum(E),
    }
    return E, pinned, R, meta


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--k", type=int, required=True, choices=(5, 20, 50))
    p.add_argument("--f", type=float, default=0.9)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"t3_k{a.k}_f{a.f:.2f}_seed{a.seed}.npz"
    with single_writer(out):
        E, P, R, meta = build(a.k, a.f, a.seed)
        np.savez(out, E_init=E.astype(np.float32), P=P.astype(np.float32),
                 R=R.astype(np.float32), meta=json.dumps(meta))
    # The assertions that make this §42's arm with only the encoding changed.
    assert abs(meta["achieved_row_norm_rms"] - 0.15986) < 1e-4, meta["achieved_row_norm_rms"]
    assert abs(meta["achieved_signal_fraction"] - a.f) < 1e-3, meta["achieved_signal_fraction"]
    assert meta["init_frame_residual"] < 1e-6, meta["init_frame_residual"]
    assert meta["frame_in_span_R_residual"] < 1e-6, meta["frame_in_span_R_residual"]
    # And the ones that make it T3 rather than T1: fragmented globally, exact locally.
    assert meta["per_region_linear_reader_r2_min"] > 0.999, \
        meta["per_region_linear_reader_r2_min"]
    assert meta["global_linear_reader_r2_on_frame"] < 0.9, \
        meta["global_linear_reader_r2_on_frame"]
    print(json.dumps(meta, indent=2, default=float))
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
