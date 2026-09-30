#!/usr/bin/env python3
"""
Task 63 Block A -- the pairwise readout, and what its ceiling is.

Fits the bilinear readout (t63_common.fit_bilinear) from FROZEN embedding rows to log
travel distance, under both holdout designs, for one subject.  The kernel arm runs
alongside as the nonlinear reference and is never the headline.

THE POWER GATE.  The brief:  "Run T1 first and report its number before anything else.
If T1 does not clear the T6 floor by a wide margin, the instrument has no power -- report
that and stop."  T1 will NOT read 1.000: squared Euclidean distance is bilinear plus norm
terms, but the target is LOG TRAVEL distance, which is not bilinear even from perfect
coordinates.  What T1 measures is the instrument's ceiling, and a model reading of 0.6 is
uninterpretable without it.

  scripts/gpurun python scripts/t63_blockA.py --subject T1_trained
"""
from __future__ import annotations

import argparse, json, socket, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import t63_common as T                                                  # noqa: E402


def run_subject(name: str, pairs, splits, target: str = "travel",
                do_kernel: bool = True, n_boot: int = 300, seed: int = 63) -> dict:
    key, role = T.SUBJECTS[name]
    E, prov = T.load_table(key)
    assert E.shape == (T.V_EXPECT, T.D_EMBED), f"{name}: table {E.shape}"
    tsha = T.sha16(E)

    i, j = pairs["i"].astype(np.int64), pairs["j"].astype(np.int64)
    y = pairs["y"] if target == "travel" else np.log(np.maximum(pairs["gc"], 1e-6))
    fit = splits["fit"]

    out = {"subject": name, "role": role, "target": target,
           "trained_on": T.TRAINED_ON[name], "evaluated_on": T.EVALUATED_ON,
           "table_sha16": tsha, "provenance": prov, "readers": {}}

    for reader, fitter in (("bilinear", T.fit_bilinear),
                           ("kernel_rbf", T.fit_kernel) if do_kernel else (None, None)):
        if reader is None:
            continue
        t0 = time.time()
        predict, diag = fitter(E, i[fit], j[fit], y[fit])
        cell = {"fit": diag, "seconds": round(time.time() - t0, 1)}
        for design in ("pair_holdout", "city_holdout"):
            ev = splits[design]
            yp = predict(i[ev], j[ev])
            r2, kmerr = T.score(y[ev], yp)
            lo_r2, hi_r2, lo_km, hi_km = T.city_bootstrap(i[ev], j[ev], y[ev], yp,
                                                          n_boot=n_boot, seed=seed)
            cell[design] = {"n_pairs": int(len(ev)), "r2": r2, "median_km_err": kmerr,
                            "r2_ci95": [lo_r2, hi_r2], "km_err_ci95": [lo_km, hi_km]}
        cell["gap_r2_pair_minus_city"] = (cell["pair_holdout"]["r2"]
                                          - cell["city_holdout"]["r2"])
        out["readers"][reader] = cell

    # The table is READ-ONLY here: assert it did not move during scoring (standing
    # requirement -- "no embedding table moved, bitwise identical at load and at scoring").
    assert T.sha16(E) == tsha, f"{name}: embedding table changed during scoring"
    out["table_sha16_after"] = T.sha16(E)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", required=True, choices=list(T.SUBJECTS))
    ap.add_argument("--target", default="travel", choices=["travel", "gc"])
    ap.add_argument("--no-kernel", action="store_true")
    ap.add_argument("--n-boot", type=int, default=300)
    ap.add_argument("--seed", type=int, default=63)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)

    T.OUT.mkdir(parents=True, exist_ok=True)
    pairs = T.load_pairs()
    splits = T.make_splits(pairs["i"], pairs["j"], seed=a.seed)
    res = run_subject(a.subject, pairs, splits, target=a.target,
                      do_kernel=not a.no_kernel, n_boot=a.n_boot, seed=a.seed)
    res["exam"] = pairs["exam"]
    res["n_unique_pairs"] = int(len(pairs["y"]))
    res["n_observations"] = int(pairs["n_observations_total"])
    res["splits"] = {k: int(len(splits[k])) for k in
                     ("fit", "pair_holdout", "city_holdout")}
    res["splits"].update({k: splits[k] for k in
                          ("n_cities_total", "n_cities_held", "seed",
                           "frac_pair", "frac_city")})
    res["host"] = socket.gethostname()
    res["written"] = time.strftime("%Y-%m-%d %H:%M:%S")
    res["schema"] = "t63.blockA.v1"
    res["complete"] = True

    suffix = "" if a.target == "travel" else f"_{a.target}"
    p = Path(a.out) if a.out else T.OUT / f"t63_blockA_{a.subject}{suffix}.json"
    p.write_text(json.dumps(res, indent=2))

    b = res["readers"]["bilinear"]
    print(f"[{a.subject}] target={a.target} fitR2={b['fit']['fit_r2']:.4f} "
          f"params={b['fit']['n_params']} pairs={b['fit']['n_fit_pairs']}")
    for d in ("pair_holdout", "city_holdout"):
        c = b[d]
        print(f"   {d:13s} R2={c['r2']:+.4f} [{c['r2_ci95'][0]:+.4f},{c['r2_ci95'][1]:+.4f}] "
              f"medkm={c['median_km_err']:.0f} n={c['n_pairs']}")
    if "kernel_rbf" in res["readers"]:
        k = res["readers"]["kernel_rbf"]
        print(f"   kernel(nonlinear arm): pair R2={k['pair_holdout']['r2']:+.4f} "
              f"city R2={k['city_holdout']['r2']:+.4f}")
    print(f"-> {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
