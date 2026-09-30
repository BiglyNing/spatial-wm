#!/usr/bin/env python3
"""
Task 63 Block B -- the separation curve.  GATED on Block A's power gate.

Scores the PAIR-HOLDOUT readout as a function of TRUE separation, in the brief's five
bands: to 1,000 km, 1,000-2,000, 2,000-3,000, 3,000-4,500, beyond 4,500.

WHAT THIS TESTS THAT THE EXISTING SWEEP CANNOT.  A frame has no range limit -- a bilinear
readout from a complete frame should work as well at 6,000 km as at 100.  A structure
built from training CO-OCCURRENCE should decay, and the window radius is where the
prediction sharpens: beyond 3,000 km no single window ever contains both cities, so no
gradient ever related them directly.

  The one refinement §13 forces (row: "every example is a 250-city subset... no gradient
  ever relates a city in one region to another" -- FALSE AS STATED).  A 3,000 km RADIUS
  window admits pairs up to 6,000 km apart.  So the co-occurrence cliff is NOT at 3,000
  km; it is at 6,000.  What 3,000 km marks is where co-occurrence starts to THIN, not
  where it stops.  `cooccur_frac` is therefore measured per band rather than assumed, and
  the pre-registered reading is evaluated against the measured curve.

PRE-REGISTERED (the brief's four branches, evaluated in t63_report.py):
  T1 flat, model decaying              -> decay is a property of the MODEL
  T1 also decays                       -> readout cannot test range; WITHDRAW Block B
  model decays smoothly, no 3,000 feature -> consistent with BOTH accounts; say so
  model degrades sharply at the window radius where T1 does not -> the first evidence
                                          separating co-occurrence from a frame

§47 found row similarity moves smoothly across 3,000 km with no discontinuity
(+0.0217 / +0.0255 / +0.0219).  This measures a DIFFERENT quantity -- readout accuracy,
not similarity -- so whether it agrees is reported explicitly.

  scripts/gpurun python scripts/t63_blockB.py --subject model_seed0
"""
from __future__ import annotations

import argparse, json, socket, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import t63_common as T                                                  # noqa: E402


def cooccurrence(pairs):
    """Per-pair TRAINING-stream exposure: `win` (drawn into the same 250-city subset)
    and `lab` (actually received a (source, destination) label).

    The exam's own co-occurrence is not the informative quantity: a pair in the pair
    table co-occurred in an EXAM window by construction, since that is how it acquired a
    label.  What Block B's prediction is about is whether a gradient ever related the two
    cities DURING TRAINING, which is §51's replay tally -- the one §47 reports at corpus
    level.  Returns None (and the band rows omit the columns) if it is not on disk.
    """
    p = ROOT / "runs" / "sep04" / "t51_replay_merged" / "tally_ALL.npz"
    if not p.exists():
        return None
    i, j = pairs["i"].astype(np.int64), pairs["j"].astype(np.int64)
    # 2.9 GB of int64 per field; mmap and take the two fields needed rather than
    # materialising the whole archive.
    with np.load(p, mmap_mode="r") as z:
        W = np.asarray(z["win"][i, j], dtype=np.float64)
        L = np.asarray(z["lab"][i, j], dtype=np.float64)
    return {"win": W, "lab": L}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", required=True, choices=list(T.SUBJECTS))
    ap.add_argument("--separation", default="travel", choices=["travel", "gc"],
                    help="which separation defines the bands")
    ap.add_argument("--n-boot", type=int, default=200)
    ap.add_argument("--seed", type=int, default=63)
    a = ap.parse_args(argv)

    T.OUT.mkdir(parents=True, exist_ok=True)
    pairs = T.load_pairs()
    splits = T.make_splits(pairs["i"], pairs["j"], seed=a.seed)
    i, j = pairs["i"].astype(np.int64), pairs["j"].astype(np.int64)
    y = pairs["y"]

    key, role = T.SUBJECTS[a.subject]
    E, prov = T.load_table(key)
    tsha = T.sha16(E)
    fit = splits["fit"]
    predict, diag = T.fit_bilinear(E, i[fit], j[fit], y[fit])

    ev = splits["pair_holdout"]
    yp = predict(i[ev], j[ev])
    sep = np.exp(y[ev]) if a.separation == "travel" else pairs["gc"][ev]
    co = cooccurrence(pairs)

    bands = []
    for lo, hi in T.BANDS:
        m = (sep >= lo) & (sep < hi)
        if m.sum() < 50:
            bands.append({"band": T.band_label(lo, hi), "n_pairs": int(m.sum()),
                          "insufficient": True})
            continue
        idx = ev[m]
        r2, kmerr = T.score(y[idx], yp[m])
        # THE BAND-APPROPRIATE STATISTIC.  Within-band R2 is dominated by variance
        # RESTRICTION, not by readout quality: the target's sd falls from 0.728 (0-1000
        # km) to 0.116 (2000-3000) in log units, a 6x drop, so R2 against each band's own
        # mean punishes a band for being narrow.  T1 -- a PROVABLY perfect frame -- goes
        # negative in every band above 1,000 km for exactly this reason, which would
        # trip the brief's "T1 also decays" branch on an artifact of the metric.
        # Log-error sd and median |log ratio| are scale-free and are what the
        # pre-registered reading is evaluated on; R2 is retained for continuity.
        resid = y[idx] - yp[m]
        log_err_sd = float(resid.std())
        med_abs_log = float(np.median(np.abs(resid)))
        rel = float(np.median(np.abs(np.expm1(resid))))     # median relative km error
        lo_r2, hi_r2, lo_km, hi_km = T.city_bootstrap(i[idx], j[idx], y[idx], yp[m],
                                                      n_boot=a.n_boot, seed=a.seed)
        row = {"band": T.band_label(lo, hi), "n_pairs": int(m.sum()),
               "r2": r2, "median_km_err": kmerr,
               "log_err_sd": log_err_sd, "median_abs_log_err": med_abs_log,
               "median_rel_err": rel, "target_sd_in_band": float(y[idx].std()),
               "r2_ci95": [lo_r2, hi_r2], "km_err_ci95": [lo_km, hi_km],
               "median_separation_km": float(np.median(sep[m]))}
        if co is not None:
            # `co` is indexed over the FULL pair table; `idx` are its rows for this band
            # (`m` is a mask over the eval subset, not over the pair table).
            w, l = co["win"][idx], co["lab"][idx]
            row["cooccur_frac"] = float((w > 0).mean())
            row["cooccur_median_count"] = float(np.median(w))
            row["labelled_frac"] = float((l > 0).mean())
            row["labelled_median_count"] = float(np.median(l))
        bands.append(row)

    assert T.sha16(E) == tsha, f"{a.subject}: embedding table changed during scoring"
    res = {"schema": "t63.blockB.v1", "subject": a.subject, "role": role,
           "separation_axis": a.separation,
           "trained_on": T.TRAINED_ON[a.subject], "evaluated_on": T.EVALUATED_ON,
           "table_sha16": tsha, "provenance": prov, "fit": diag,
           "holdout_design": "pair_holdout (both cities in the fit set)",
           "bands": bands,
           "cooccurrence_source": (
               "runs/sep04/t51_replay_merged/tally_ALL.npz -- the §47/§51 per-pair "
               "TRAINING-stream tally: `win` = drawn into the same 250-city subset, "
               "`lab` = actually received a (source,destination) label"
               if co is not None else "ABSENT -- per-pair training tally not on disk"),
           "exam": pairs["exam"],
           "host": socket.gethostname(),
           "written": time.strftime("%Y-%m-%d %H:%M:%S"), "complete": True}
    p = T.OUT / f"t63_blockB_{a.subject}.json"
    p.write_text(json.dumps(res, indent=2))

    print(f"[{a.subject}] fitR2={diag['fit_r2']:.4f}  (pair-holdout, by {a.separation})")
    for b in bands:
        if b.get("insufficient"):
            print(f"   {b['band']:>10s}  n={b['n_pairs']:<7d} INSUFFICIENT")
            continue
        cc = f" cooc={b['cooccur_frac']:.3f} lab={b['labelled_frac']:.3f}" if "cooccur_frac" in b else ""
        print(f"   {b['band']:>10s}  n={b['n_pairs']:<7d} relerr={b['median_rel_err']:.4f} "
              f"logsd={b['log_err_sd']:.4f} medkm={b['median_km_err']:.0f} "
              f"R2={b['r2']:+.3f}{cc}")
    print(f"-> {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
