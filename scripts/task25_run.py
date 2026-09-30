#!/usr/bin/env python3
"""
Driver for Tasks 25 and 26: the (n x vocabulary) grid and the n-vs-(radius, cap) ladder.

  python3 scripts/task25_run.py --phase calib
  python3 scripts/task25_run.py --phase grid
  python3 scripts/task25_run.py --phase mem --structure runs/aug21/task25_structure.json

Three phases because two of them depend on the one before:

  calib   measures each (frame, n) cell's *base* cap -- the mean of max(s_i, s_j) over
          the k-NN locality edges the cap adjudicates -- at alpha = 1. The `winlocal`
          statistic is referenced to the window pool, so it shrinks as ~1/sqrt(V);
          holding alpha at the 3.801 calibrated on pop>=250k would hand pop>=15k a 3.3x
          tighter cap and charge the difference to "vocabulary". The alpha ladder is
          therefore specified in *realized cap km* and converted per cell.

  grid    runs the ladder, every alpha paired inside the same draw.

  mem     runs the memorisation arms at the alpha the structural pass selected, sizing
          attempts so each arm carries ~30 M labelled observations -- §22b's convention,
          which holds repeat count roughly level while n and V move.
"""
from __future__ import annotations
import argparse, json, subprocess, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CACHE, RUNS = ROOT/"data"/"cache", ROOT/"runs"
OUT = RUNS/"aug21"
PY = sys.executable

# realized-cap ladder, km. Geometric in sqrt(2) so the admissible boundary is bracketed
# to ~20% wherever it falls; 300 km is below any cell's p95 hop budget by construction
# and 1,697 km is above the largest cap that could pass it.
CAP_LADDER = [400., 566., 800., 1131., 1600.]

FRAMES = {
    "pop250k": dict(V=2117, cities=str(CACHE/"cities_cities15000_wdedup_pop250000.parquet"),
                    wetmat=str(RUNS/"aug19"/"wetmat_pop250k_wd_full.npz"), gcmat=""),
    "pop100k": dict(V=5034, cities=str(CACHE/"cities_cities15000_wdedup_pop100000.parquet"),
                    wetmat=str(RUNS/"aug19"/"wetmat_pop100k_wd.npz"), gcmat=""),
    "pop50k":  dict(V=9521, cities=str(CACHE/"cities_cities15000_wdedup_pop50000.parquet"),
                    wetmat=str(RUNS/"aug19"/"wetmat_pop50k_wd.npy"),
                    gcmat=str(OUT/"gc_pop50k.npy")),
    "pop15k":  dict(V=23147, cities=str(CACHE/"cities_cities15000_wdedup_pop15000.parquet"),
                    wetmat=str(RUNS/"aug19"/"wetmat_pop15k_wd.npy"),
                    gcmat=str(OUT/"gc_pop15k.npy")),
}


def cells():
    """(tag, frame, kwargs) for every cell in the batch."""
    C = []
    # -- Task 25: n x vocabulary, r = 3,000, corrected (window-referenced) cap
    for frame in ("pop250k", "pop100k", "pop50k"):
        for n in (50, 100, 150, 250):
            C.append((f"g_{frame}_n{n}", frame, dict(n=n, cap_mode="winlocal")))
    # -- Task 25: the unselectable endpoint
    for n in (50, 100):
        C.append((f"g_pop15k_n{n}", "pop15k", dict(n=n, cap_mode="winlocal")))
    # -- Task 26: the two n values between the corpus and n=250 not covered above
    for n in (75, 125):
        C.append((f"g_pop250k_n{n}", "pop250k", dict(n=n, cap_mode="winlocal")))
    # -- Task 26: the ladder from the corpus to the corrected setup, one change at a time
    C.append(("g_ref_corpus", "pop250k",
              dict(n=20, n_max=50, radius=1500., radius_hi=6000.,
                   cap_mode="median", fixed_alphas=[3.0])))
    C.append(("g_ref_r3000", "pop250k",
              dict(n=20, n_max=50, cap_mode="median", fixed_alphas=[3.0])))
    C.append(("g_ref_r3000_win", "pop250k",
              dict(n=20, n_max=50, cap_mode="winlocal")))
    return C


def run(cmd, log):
    print("  $ " + " ".join(str(c) for c in cmd), flush=True)
    with open(log, "w") as fh:
        r = subprocess.run([str(c) for c in cmd], stdout=fh,
                           stderr=subprocess.STDOUT)
    if r.returncode:
        raise SystemExit(f"failed ({r.returncode}); see {log}")


def base_cap(tag):
    import glob
    fs = glob.glob(str(OUT/"grid"/f"{tag}_w*.npz"))
    cap = np.concatenate([np.load(f)["cap"][0] for f in fs])
    return float(np.nanmean(cap))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--phase", required=True,
                   choices=["calib", "grid", "mem"])
    p.add_argument("--attempts", type=int, default=72000)
    p.add_argument("--calib-attempts", type=int, default=4000)
    p.add_argument("--workers", type=int, default=40)
    p.add_argument("--only", nargs="*", default=None)
    p.add_argument("--structure", default=str(OUT/"task25_structure.json"))
    p.add_argument("--target-obs", type=float, default=30e6,
                   help="labelled observations per arm; §22b's convention, which holds "
                        "repeat count roughly level while n and V move")
    p.add_argument("--max-attempts", type=float, default=4.5e6,
                   help="cells with low acceptance x low labels-per-example would need "
                        "tens of millions of attempts to hit --target-obs; they are "
                        "capped here and the shortfall is visible in n_obs")
    a = p.parse_args(argv)

    (ROOT/"logs"/"aug22").mkdir(parents=True, exist_ok=True)
    C = [c for c in cells() if a.only is None or c[0] in a.only]
    calib_path = OUT/"grid_calib.json"

    if a.phase == "calib":
        calib = json.loads(calib_path.read_text()) if calib_path.exists() else {}
        for tag, frame, kw in C:
            if kw.get("fixed_alphas"):
                continue
            f = FRAMES[frame]
            cmd = [PY, "-u", ROOT/"scripts"/"vocab_grid.py", "--tag", f"cal_{tag}",
                   "--cities", f["cities"], "--wetmat", f["wetmat"],
                   "--gcmat", f["gcmat"],
                   "--windows", str(OUT/f"win_{frame}_r3000_c4"),
                   "--n", kw.get("n", 100), "--n-max", kw.get("n_max", 0),
                   "--radius", kw.get("radius", 3000.),
                   "--radius-hi", kw.get("radius_hi", 0.),
                   "--cap-mode", kw["cap_mode"], "--alphas", 1.0,
                   "--attempts", a.calib_attempts, "--workers", a.workers]
            run(cmd, ROOT/"logs"/"aug22"/f"cal_{tag}.log")
            calib[tag] = base_cap(f"cal_{tag}")
            print(f"  {tag}: base cap {calib[tag]:.1f} km at alpha=1 -> "
                  f"alphas {[round(t/calib[tag],4) for t in CAP_LADDER]}", flush=True)
            calib_path.write_text(json.dumps(calib, indent=2))
        return 0

    if a.phase == "grid":
        calib = json.loads(calib_path.read_text())
        man = (json.loads((OUT/"grid_manifest.json").read_text())
               if (OUT/"grid_manifest.json").exists() else {})
        for tag, frame, kw in C:
            f = FRAMES[frame]
            alphas = kw.get("fixed_alphas") or [t/calib[tag] for t in CAP_LADDER]
            cmd = [PY, "-u", ROOT/"scripts"/"vocab_grid.py", "--tag", tag,
                   "--cities", f["cities"], "--wetmat", f["wetmat"],
                   "--gcmat", f["gcmat"],
                   "--windows", str(OUT/f"win_{frame}_r3000_c4"),
                   "--n", kw.get("n", 100), "--n-max", kw.get("n_max", 0),
                   "--radius", kw.get("radius", 3000.),
                   "--radius-hi", kw.get("radius_hi", 0.),
                   "--cap-mode", kw["cap_mode"], "--alphas", *alphas,
                   "--attempts", a.attempts, "--workers", a.workers]
            t0 = time.time()
            run(cmd, ROOT/"logs"/"aug22"/f"grid_{tag}.log")
            man[tag] = dict(frame=frame, V=f["V"],
                            n=(f"{kw['n']}-{kw['n_max']}" if kw.get("n_max")
                               else kw.get("n", 100)),
                            radius=(f"{kw.get('radius',3000.):.0f}-{kw['radius_hi']:.0f}"
                                    if kw.get("radius_hi") else "3000"),
                            cap_mode=kw["cap_mode"], alphas=list(alphas),
                            attempts=a.attempts, wall_min=(time.time()-t0)/60)
            (OUT/"grid_manifest.json").write_text(json.dumps(man, indent=2))
            print(f"  {tag} done {(time.time()-t0)/60:.1f} min", flush=True)
        return 0

    # ---- phase mem -------------------------------------------------------
    S = json.loads(Path(a.structure).read_text())
    calib = json.loads(calib_path.read_text())
    man = (json.loads((OUT/"mem_manifest.json").read_text())
           if (OUT/"mem_manifest.json").exists() else {})
    for tag, frame, kw in C:
        f = FRAMES[frame]
        cell = S[tag]
        sel = cell["selected"] or cell["alphas"][0]
        yield_per_attempt = sel["acceptance"] * sel["labels_per_example"]
        att = int(min(a.max_attempts,
                      max(2e5, a.target_obs / max(yield_per_attempt, 1e-9))))
        att = int(np.ceil(att / a.workers) * a.workers)
        mtag = "m" + tag[1:]
        cmd = [PY, "-u", ROOT/"scripts"/"label_memorisation.py", "--tag", mtag,
               "--cities", f["cities"], "--wetmat", f["wetmat"],
               "--gcmat", f["gcmat"],
               "--windows", str(OUT/f"win_{frame}_r3000_c4"),
               "--n", kw.get("n", 100), "--n-max", kw.get("n_max", 0),
               "--radius", kw.get("radius", 3000.),
               "--radius-hi", kw.get("radius_hi", 0.),
               "--cap-mode", kw["cap_mode"], "--alpha", sel["alpha"],
               "--attempts", att, "--workers", a.workers]
        t0 = time.time()
        run(cmd, ROOT/"logs"/"aug22"/f"mem_{mtag}.log")
        man[mtag] = dict(frame=frame, V=f["V"],
                         n=(f"{kw['n']}-{kw['n_max']}" if kw.get("n_max")
                            else kw.get("n", 100)),
                         radius=(f"{kw.get('radius',3000.):.0f}-{kw['radius_hi']:.0f}"
                                 if kw.get("radius_hi") else "3000"),
                         grid_tag=tag, alpha=sel["alpha"],
                         realized_cap=sel["cap"], cap_mode=kw["cap_mode"],
                         attempts=att, target_obs=a.target_obs,
                         wall_min=(time.time()-t0)/60)
        (OUT/"mem_manifest.json").write_text(json.dumps(man, indent=2))
        print(f"  {mtag}: alpha {sel['alpha']:.4f} cap {sel['cap']:.0f} km "
              f"attempts {att:,} -> {(time.time()-t0)/60:.1f} min", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
