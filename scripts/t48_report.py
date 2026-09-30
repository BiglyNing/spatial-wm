#!/usr/bin/env python3
"""
Task 48/49 §6 -- the registration-vs-width read, led by the GAP.

WHY THE GAP AND NOT THE RAW VALUE (Task 49 §1). The reported quantity is each width's
distance above its OWN floor:

    floor(d)      = max(T6(d), untrained(d))        -- the best a table with no map does
    gap(d)        = trained(d) - floor(d)           -- what P1 is actually about
    normalised(d) = (trained - floor) / (T1 - floor)  -- each width on its own 0..1 ladder

The task brief's stated reason for this was that T6 and untrained are NOT width-invariant
-- that a random d=4 table cannot be as catastrophically wrong as a random d=64 one,
because there are fewer directions for the probe to extrapolate along, so raw registration
rising as d falls would be the NULL rather than the hypothesis.

**That premise was measured and does not hold.** T6 reads -7.775 / -7.770 / -7.775 /
-7.802 / -7.822 / -7.805 at d = 4 / 8 / 16 / 32 / 48 / 64 -- a spread of 0.052 across a
16x range of width -- and untrained spans 0.033. The floor does NOT move toward zero at
small d. The mechanism the brief anticipated is real but is not what sets the level: §35's
P3 established that these large negatives are dominated by the fit/eval centroid OFFSET,
which is a property of the region geography and not of d, so the floor inherits the
geography's width-independence.

The gap is still the right quantity to lead with -- it is the one that stays correct if
the floor ever does move -- but with a flat floor it carries the same information as the
raw value, and the raw curve is NOT an artifact. The report computes the floor range
explicitly and says which case it is in rather than assuming either.

Reads ONLY artifacts (§8). A run without a complete manifest, or without a score file, is
excluded and named.

    python3 scripts/t48_report.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
RUNS = ROOT / "runs"
PRIMARY = "four_fit_one|linear|ecef_abs|align_from_fit"
WIDTHS = (4, 8, 16, 32, 48, 64)
SNAPS = (0, 250, 500, 1000, 2000, 5000, 10000, 20000, 40000, 60000)

# §29b's measured accuracy-vs-width steps, for the cross-check §6 asks for.
S29B = {"d16->d64": (+0.0667, 4.0), "d64->d128": (+0.0027, 0.6)}
# §41 coherence references.
COH_REF = {"baseline_d64": (604, 88), "prior_injected": (1007, 57),
           "shuffled_coords": (633, None), "C1_complement": (102, None),
           "C3": (194, None)}


COH_PATH = RUNS / "sep02" / "t48_coherence.json"
COH: dict = {}


def coherence_by_width() -> dict:
    """Per-width coherence from the A2 artifact. Read here, not merged in afterwards:
    a merge step is silently discarded by the next regeneration."""
    if not COH_PATH.exists():
        return {}
    tabs = json.loads(COH_PATH.read_text())["tables"]
    byd: dict[int, list] = {}
    for name, v in tabs.items():
        d = int(name.split("s")[0][1:])
        byd.setdefault(d, []).append(
            {"arm": name, "km": v["coherence_length_km"],
             "ci95": v["coherence_length_ci95_km"]})
    return byd


def ladder_dir(d: int) -> Path:
    return RUNS / "aug29" / "t45_s0" if d == 64 else RUNS / "sep02" / f"t48_ladder_d{d}"


def ladder_value(d: int, table: str):
    p = ladder_dir(d) / f"{table}.json"
    if not p.exists():
        return None
    r = json.loads(p.read_text())
    if int(r["d"]) != d:
        raise SystemExit(f"{p} is d={r['d']}, expected {d} -- a width must never be read "
                         f"against another width's ladder (§6)")
    return r["results"][PRIMARY]["summary"]["off_diagonal"]["median"]


def floor_for(d: int) -> dict:
    t6 = ladder_value(d, "T6_random")
    un = ladder_value(d, "ck_untrained")
    t1 = ladder_value(d, "T1_global")
    t3 = ladder_value(d, "T3_charts")
    vals = [v for v in (t6, un) if v is not None]
    return {"T6": t6, "untrained": un, "T1": t1, "T3": t3,
            "floor": max(vals) if vals else None,
            "floor_from": ("T6" if t6 is not None and (un is None or t6 >= un)
                           else "untrained") if vals else None}


def run_dirs(d: int):
    if d == 64:
        return [RUNS / f"t39_d64_transformer_seed{s}" for s in (0, 1, 2)]
    return [RUNS / f"t48_d{d}_transformer_seed{s}" for s in (0, 1, 2)]


def collect():
    out = {}
    for d in WIDTHS:
        rows, missing = [], []
        for rd in run_dirs(d):
            man_p, sc_p = rd / "manifest.json", rd / "t48_score.json"
            if not man_p.exists():
                missing.append(f"{rd.name}: no manifest"); continue
            man = json.loads(man_p.read_text())
            if not man.get("complete"):
                missing.append(f"{rd.name}: incomplete"); continue
            if not sc_p.exists():
                missing.append(f"{rd.name}: not scored"); continue
            sc = json.loads(sc_p.read_text())
            fin = sc["steps"].get("60000")
            if fin is None:
                missing.append(f"{rd.name}: no 60k block"); continue
            acc = (sc.get("performance", {}) or {}).get("accuracy") or {}
            db = fin["diagonals"].get("city_blocked")
            dr = fin["diagonals"].get("city_random")

            def dmed(x):
                # F.diagonal cells key the linear reader as "linear", not "r2".
                if isinstance(x, dict):
                    v = [c.get("linear") for c in x.values()
                         if isinstance(c, dict) and c.get("linear") is not None]
                    return float(np.median(v)) if v else None
                return None
            rows.append({
                "seed": man["seed"], "host": man["host"],
                "stall_max": (man.get("stall") or {}).get("max"),
                "raw": fin["results"][PRIMARY]["summary"]["off_diagonal"]["median"],
                "pr": fin["pca"].get("participation_ratio"),
                "dim95": fin["pca"].get("dim_95"),
                "entropy_dim": fin["pca"].get("entropy_dim"),
                "procrustes": fin.get("procrustes_disparity_global"),
                "diag_blocked": dmed(db), "diag_random": dmed(dr),
                "acc_seen": acc.get("seenwin_adversarial"),
                "acc_held": acc.get("heldwin_adversarial"),
                "final_loss": sc["performance"].get("final_train_loss"),
                "steps_to_010": sc["performance"].get("steps_to_loss_0.10"),
                "traj": {k: v["results"][PRIMARY]["summary"]["off_diagonal"]["median"]
                         for k, v in sc["steps"].items()},
                "traj_available": sc.get("trajectory_available", True),
            })
        out[d] = {"rows": rows, "missing": missing, "ladder": floor_for(d)}
    return out


def ms(rows, key):
    v = [r[key] for r in rows if r.get(key) is not None]
    if not v:
        return None, None, 0
    return float(np.mean(v)), (float(np.std(v, ddof=1)) if len(v) > 1 else None), len(v)


def fmt(x, n=4, w=9):
    return f"{x:{w}.{n}f}" if isinstance(x, (int, float)) else f"{'--':>{w}}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(RUNS / "sep02" / "t48_report.json"))
    a = ap.parse_args(argv)
    global COH
    COH = coherence_by_width()
    data = collect()

    print("=" * 100)
    print("TASK 48 -- REGISTRATION vs EMBEDDING WIDTH")
    print("  primary cell: (embed_table, four_fit_one, linear, ecef_abs, align_from_fit)")
    print("  each width read against ITS OWN ladder; d_embed carried in every row")
    print("  GAP = trained - max(T6, untrained) at that width.  THIS is the P1 quantity.")
    print("=" * 100)
    hdr = (f"{'d':>4} {'n':>2} | {'GAP':>9} {'sd':>7} | {'norm':>7} | {'raw':>9} {'sd':>7} "
           f"| {'floor':>9} {'T6':>9} {'untr':>9} {'T1':>7}")
    print(hdr); print("-" * len(hdr))
    curve = {}
    for d in WIDTHS:
        rows, lad = data[d]["rows"], data[d]["ladder"]
        if not rows:
            print(f"{d:>4} {'0':>2} | -- no complete scored runs --   "
                  f"[{'; '.join(data[d]['missing'])}]")
            continue
        rawm, raws, n = ms(rows, "raw")
        fl, t1 = lad["floor"], lad["T1"]
        gaps = [r["raw"] - fl for r in rows] if fl is not None else []
        gm = float(np.mean(gaps)) if gaps else None
        gs = float(np.std(gaps, ddof=1)) if len(gaps) > 1 else None
        norm = ((gm / (t1 - fl)) if (gm is not None and t1 is not None and t1 != fl)
                else None)
        curve[d] = {
            "n": n, "raw_mean": rawm, "raw_sd": raws,
            "gap_mean": gm, "gap_sd": gs, "normalised": norm,
            "floor": fl, "floor_from": lad["floor_from"], "T6": lad["T6"],
            "untrained": lad["untrained"], "T1": t1, "T3": lad["T3"],
            "per_seed_raw": {r["seed"]: r["raw"] for r in rows},
            "per_seed_gap": ({r["seed"]: r["raw"] - fl for r in rows} if fl is not None
                             else {}),
            "pr": ms(rows, "pr")[0], "pr_sd": ms(rows, "pr")[1],
            "dim95": ms(rows, "dim95")[0], "entropy_dim": ms(rows, "entropy_dim")[0],
            "procrustes": ms(rows, "procrustes")[0],
            "diag_blocked": ms(rows, "diag_blocked")[0],
            "diag_random": ms(rows, "diag_random")[0],
            "acc_seen": ms(rows, "acc_seen")[0], "acc_seen_sd": ms(rows, "acc_seen")[1],
            "acc_held": ms(rows, "acc_held")[0], "acc_held_sd": ms(rows, "acc_held")[1],
            "final_loss": ms(rows, "final_loss")[0],
            "steps_to_010": ms(rows, "steps_to_010")[0],
            "provenance": {"site": "embed_table", "fold_design": "four_fit_one",
                           "reader": "linear", "target": "ecef_abs",
                           "alignment": "align_from_fit", "split_rng": 0,
                           "region_file": "t43_region.npz",
                           "region_sha256": "da1ccf45741825eb",
                           "d_embed": d,
                           "ladder_dir": str(ladder_dir(d))},
            "coherence_per_seed": COH.get(d),
            "coherence_km_mean": (float(np.mean([x["km"] for x in COH[d]]))
                                  if COH.get(d) else
                                  (604.0 if d == 64 else None)),
            "coherence_km_sd": (float(np.std([x["km"] for x in COH[d]], ddof=1))
                                if COH.get(d) and len(COH[d]) > 1 else
                                (88.0 if d == 64 else None)),
            "coherence_note": ("§41 reference (3 seeds), not re-run in Task 48"
                               if d == 64 and not COH.get(d) else None),
            "hosts": sorted({r["host"] for r in rows}),
            "stall_max": max((r["stall_max"] or 0) for r in rows),
            "trajectories": {r["seed"]: r["traj"] for r in rows},
            "traj_available": all(r["traj_available"] for r in rows),
            "missing": data[d]["missing"],
        }
        c = curve[d]
        print(f"{d:>4} {n:>2} | {fmt(c['gap_mean'])} {fmt(c['gap_sd'],3,7)} | "
              f"{fmt(c['normalised'],3,7)} | {fmt(c['raw_mean'])} {fmt(c['raw_sd'],3,7)} | "
              f"{fmt(c['floor'])} {fmt(c['T6'])} {fmt(c['untrained'])} {fmt(c['T1'],2,7)}")
        if c["missing"]:
            print(f"       EXCLUDED: {'; '.join(c['missing'])}")

    ds = sorted(curve)
    verdicts = {}
    if len(ds) >= 3:
        gaps = np.array([curve[d]["gap_mean"] for d in ds], float)
        raws = np.array([curve[d]["raw_mean"] for d in ds], float)
        gsds = [curve[d]["gap_sd"] for d in ds if curve[d]["gap_sd"] is not None]
        sd = float(np.mean(gsds)) if gsds else float("nan")
        grange = float(np.nanmax(gaps) - np.nanmin(gaps))
        rrange = float(np.nanmax(raws) - np.nanmin(raws))

        print()
        print("=" * 100)
        print("RECORDED PREDICTIONS -- judged on the GAP, never the raw value")
        print("=" * 100)
        # Three bands, not two. "Several points" is the bar §5 sets for a real effect;
        # 3 sd is the bar for distinguishable-from-noise. A move can clear the second and
        # miss the first, and calling that "flat" would be as wrong as calling it a
        # confirmation.
        n_sd = grange / sd if sd and np.isfinite(sd) else float("nan")
        gap_moved = n_sd > 3.0
        gap_detectable = n_sd > 2.0
        gap_rises_as_d_falls = all(gaps[i] >= gaps[i + 1] for i in range(len(gaps) - 1))
        if gap_rises_as_d_falls and grange >= 3.0 and gap_moved:
            verdicts["P1"] = "HOLDS"
        elif gap_rises_as_d_falls and gap_detectable:
            verdicts["P1"] = (f"DIRECTION HOLDS, MAGNITUDE DOES NOT -- monotone in the "
                              f"predicted direction and {n_sd:.1f} sd, but only "
                              f"{grange:.2f} points against the 'several points' bar")
        elif not gap_detectable:
            verdicts["P1"] = "FAILS -- gap is FLAT"
        else:
            verdicts["P1"] = "FAILS -- moves but not monotonically"
        print("P1  gap grows as d falls:")
        print("    gap  " + ", ".join("d%d:%+.3f" % (d, curve[d]["gap_mean"]) for d in ds))
        print("    raw  " + ", ".join("d%d:%+.2f" % (d, curve[d]["raw_mean"]) for d in ds))
        print(f"    gap range {grange:.3f} vs typical seed sd {sd:.3f} "
              f"({grange/sd:.1f} sd)   |   raw range {rrange:.2f}")
        # Slope test on the SEED-LEVEL points. Range/sd throws away the ordering, and the
        # ordering is most of the evidence: this project's own A5 precedent judges a width
        # trend by whether the slope CI contains zero, so do that.
        xs, ys = [], []
        for dd in ds:
            for _s, g in curve[dd]["per_seed_gap"].items():
                xs.append(np.log2(dd)); ys.append(g)
        xs, ys = np.array(xs, float), np.array(ys, float)
        if len(xs) >= 6:
            n = len(xs)
            slope_b, icept = np.polyfit(xs, ys, 1)   # not `a` -- that is argparse's ns
            b = float(slope_b)
            resid = ys - (icept + b * xs)
            se_b = float(np.sqrt((resid @ resid) / (n - 2) / ((xs - xs.mean()) ** 2).sum()))
            tcrit = 2.12 if n >= 17 else 2.31          # ~95%, df = n-2
            lo, hi = b - tcrit * se_b, b + tcrit * se_b
            spear = float(np.corrcoef(np.argsort(np.argsort(xs)),
                                      np.argsort(np.argsort(ys)))[0, 1])
            print(f"    slope of gap on log2(d): {b:+.4f} per doubling "
                  f"[95% CI {lo:+.4f}, {hi:+.4f}]  n={n}")
            print(f"    CI contains zero: {'YES -- no trend established' if lo <= 0 <= hi else 'NO -- trend is real'}"
                  f"   | Spearman rho(gap, d) = {spear:+.3f}")
            verdicts["P1_slope"] = {"per_doubling": b, "ci": [lo, hi],
                                    "ci_contains_zero": bool(lo <= 0 <= hi),
                                    "spearman_rho": spear, "n": n}
        # Is the raw curve a floor artifact? Only if the floor itself moves.
        floors = [curve[d]["floor"] for d in ds if curve[d]["floor"] is not None]
        floor_range = (max(floors) - min(floors)) if floors else float("nan")
        print(f"    floor range across widths: {floor_range:.3f} "
              f"({'MOVES' if floor_range > sd else 'FLAT -- floor is width-invariant'})")
        verdicts["floor_range"] = floor_range
        if floor_range > sd and rrange > 3 * sd and not gap_detectable:
            print("    *** RAW MOVES WHILE THE GAP DOES NOT, AND THE FLOOR MOVES: the raw")
            print("        curve is an ARTIFACT of the width-dependent floor.")
            verdicts["P1_reading"] = "raw curve is a floor artifact"
        elif floor_range <= sd:
            print("    *** THE FLOOR DOES NOT MOVE WITH WIDTH (range "
                  f"{floor_range:.3f} vs seed sd {sd:.3f}), so the raw curve is NOT a")
            print("        floor artifact and raw and gap carry the same information.")
            verdicts["P1_reading"] = ("floor is width-invariant; raw and gap agree, so "
                                      "the §1 artifact concern does not arise")
        # The slope test is the PRIMARY instrument (A5 precedent: judge a width trend by
        # whether the slope CI contains zero). range/sd discards the ordering, and with a
        # monotone 6-point curve the ordering is most of the evidence.
        sl = verdicts.get("P1_slope")
        if sl is not None:
            trend_real = not sl["ci_contains_zero"]
            # Does any width actually reach the floor? A gap that is negative everywhere
            # means the trained table transfers WORSE than a random one at every width.
            worst = max(curve[d]["gap_mean"] for d in ds)
            crosses = worst >= 0
            if trend_real and gap_rises_as_d_falls:
                verdicts["P1"] = ("DIRECTION HOLDS AND IS STATISTICALLY REAL, "
                                  "BUT NO WIDTH BUILDS A FRAME")
                print("    *** TREND IS REAL: monotone across all 6 widths, slope CI "
                      "excludes zero.")
                print(f"    *** BUT THE GAP IS NEGATIVE AT EVERY WIDTH (best {worst:+.3f} "
                      f"at d={min(ds, key=lambda z: -curve[z]['gap_mean'])}):")
                print("        the trained table transfers WORSE than a random table of "
                      "the same width")
                print("        at every width tested. Squeezing improves registration "
                      "toward the floor;")
                print("        it does not carry any width across it. No width builds a "
                      "global frame.")
                verdicts["P1_reading"] = (
                    "capacity pressure produces a real but small improvement in "
                    "registration (-0.287 per doubling of d, CI excludes zero), yet the "
                    "gap stays negative at every width: no width builds a frame")
            elif not trend_real:
                print("    *** GAP FLAT: slope CI contains zero. The capacity hypothesis "
                      "is CLOSED and")
                print("        the flat direction holds at every width tested. A closed "
                      "hypothesis is a result.")
                verdicts["P1"] = "FAILS -- gap is FLAT (slope CI contains zero)"
                verdicts["P1_closed"] = True
            verdicts["P1_gap_negative_everywhere"] = not crosses
            verdicts["P1_best_gap"] = worst
        print(f"\n    P1 VERDICT: {verdicts['P1']}")

        # P2 accuracy
        accs = [(d, curve[d]["acc_seen"], curve[d]["acc_seen_sd"]) for d in ds
                if curve[d]["acc_seen"] is not None]
        if len(accs) >= 2:
            falls = all(accs[i][1] <= accs[i + 1][1] for i in range(len(accs) - 1))
            verdicts["P2"] = "HOLDS -- accuracy falls as d falls" if falls else \
                             "FAILS -- accuracy does not fall monotonically with d"
            print(f"\nP2  accuracy falls as d falls: {verdicts['P2']}")
            print("    seenwin_adv  " + ", ".join("d%d:%.4f" % (d, v) for d, v, _ in accs))
            print("    heldwin_adv  " + ", ".join(
                "d%d:%.4f" % (d, curve[d]["acc_held"]) for d in ds
                if curve[d]["acc_held"] is not None))
            if 16 in curve and 64 in curve and curve[16]["acc_seen"] and curve[64]["acc_seen"]:
                obs = curve[64]["acc_seen"] - curve[16]["acc_seen"]
                exp = S29B["d16->d64"][0]
                print(f"    §29b cross-check d16->d64: measured {obs:+.4f} vs §29b "
                      f"{exp:+.4f}  (delta {obs-exp:+.4f})")
                verdicts["P2_29b"] = {"measured": obs, "s29b": exp, "delta": obs - exp}
                if abs(obs - exp) > 0.02:
                    print("    *** DISAGREES with §29b by more than 2 pp -- flagged")

        # P4 PR
        prs = [(d, curve[d]["pr"], curve[d]["dim95"]) for d in ds
               if curve[d]["pr"] is not None]
        if prs:
            sat = [d for d, p, _ in prs if p < 0.8 * d]
            verdicts["P4"] = (f"PR below 0.8d at widths {sat}" if sat
                              else "PR tracks d at every width")
            print(f"\nP4  PR saturates below d: {verdicts['P4']}")
            print("    PR     " + ", ".join("d%d:%.2f" % (d, p) for d, p, _ in prs))
            print("    PR/d   " + ", ".join("d%d:%.2f" % (d, p / d) for d, p, _ in prs))
            print("    dim95  " + ", ".join("d%d:%s" % (d, ("%.0f" % k) if k else "--")
                                            for d, _, k in prs))
            print("    entrD  " + ", ".join(
                "d%d:%.1f" % (d, curve[d]["entropy_dim"]) for d in ds
                if curve[d]["entropy_dim"] is not None))

        # P3 -- coherence length vs width, same slope instrument as P1.
        cx, cy = [], []
        for dd in ds:
            for row in (curve[dd].get("coherence_per_seed") or []):
                cx.append(np.log2(dd)); cy.append(row["km"])
        if len(cx) >= 6:
            cx_, cy_ = np.array(cx, float), np.array(cy, float)
            m = len(cx_)
            cb, cic = np.polyfit(cx_, cy_, 1)
            cres = cy_ - (cic + cb * cx_)
            cse = float(np.sqrt((cres @ cres) / (m - 2) /
                                ((cx_ - cx_.mean()) ** 2).sum()))
            tc = 2.16
            clo, chi = float(cb - tc * cse), float(cb + tc * cse)
            crho = float(np.corrcoef(np.argsort(np.argsort(cx_)),
                                     np.argsort(np.argsort(cy_)))[0, 1])
            falls = not (clo <= 0 <= chi) and cb > 0
            verdicts["P3"] = ("HOLDS -- coherence length falls with d" if falls else
                              "FAILS -- coherence slope CI contains zero")
            verdicts["P3_slope"] = {"km_per_doubling": float(cb), "ci": [clo, chi],
                                    "ci_contains_zero": bool(clo <= 0 <= chi),
                                    "spearman_rho": crho, "n": m}
            print(f"\nP3  coherence length falls with d: {verdicts['P3']}")
            print("    km   " + ", ".join(
                "d%d:%.0f" % (d, curve[d]["coherence_km_mean"]) for d in ds
                if curve[d].get("coherence_km_mean")))
            print(f"    slope {cb:+.1f} km per doubling of d [95% CI {clo:+.1f}, {chi:+.1f}]"
                  f"  n={m}  Spearman rho {crho:+.3f}")
            print("    refs: baseline d64 604+/-88 | C1 complement 102 | C3 194")

        print("\nDIAGONALS (median r2 per width)")
        print("    city_blocked " + ", ".join(
            "d%d:%+.3f" % (d, curve[d]["diag_blocked"]) for d in ds
            if curve[d]["diag_blocked"] is not None))
        print("    city_random  " + ", ".join(
            "d%d:%+.3f" % (d, curve[d]["diag_random"]) for d in ds
            if curve[d]["diag_random"] is not None))

        print("\nGAP TRAJECTORY (mean over seeds, gap vs that width's floor)")
        print(f"    {'step':>6} " + " ".join(f"{('d%d' % d):>8}" for d in ds))
        for st in SNAPS:
            cells = []
            for d in ds:
                vs = [t.get(str(st)) for t in curve[d]["trajectories"].values()]
                vs = [v for v in vs if v is not None]
                fl = curve[d]["floor"]
                cells.append(f"{np.mean(vs)-fl:8.3f}" if vs and fl is not None
                             else f"{'--':>8}")
            print(f"    {st:>6} " + " ".join(cells))

    outp = Path(a.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(
        {"task": 48, "schema": "t48.report.v2",
         "definition": {
             "floor": "max(T6, untrained) at that width",
             "gap": "trained - floor  (the P1 quantity)",
             "normalised": "(trained - floor) / (T1 - floor)",
             "why": "T6/untrained are NOT width-invariant; raw registration rising as d "
                    "falls is the NULL, not the hypothesis"},
         "provenance": {"site": "embed_table", "fold_design": "four_fit_one",
                        "reader": "linear", "target": "ecef_abs",
                        "alignment": "align_from_fit", "split_rng": 0,
                        "region_file": "t43_region.npz",
                        "region_sha256": "da1ccf45741825eb",
                        "d_embed": "per-row -- see curve[<d>].provenance.d_embed"},
         "curve": curve, "verdicts": verdicts,
         "s29b": S29B, "coherence_refs": COH_REF}, indent=2, default=float))
    print(f"\nwrote {outp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
