#!/usr/bin/env python3
"""
Tasks 25 and 26 -- the assembled report: task validity, structure, trainability.

  python3 scripts/task25_report.py

Reads the three products of the batch and emits the grouped tables plus the two tests
the task framing names:

  * the **collapse test** -- if co-draw probability is the whole story, cells with equal
    co-draw show equal flip rate and equal bound no matter which axis produced it. The
    curve is fitted on the pop>=250k column (where only n moves) and the other frames are
    scored as residuals against it, in units of their own block sd.

  * the **selection rule**, applied exactly as written before the numbers were seen:
    flip rate >= corpus, bound <= corpus, acceptance and constrained water share >=
    corpus. The corpus row is measured in this batch, not quoted.

Trainability holds **total labelled supervision** fixed rather than step count. §19c's
budget is 30,000 steps x 256 = 7.68 M example presentations times the labelled positions
per accepted example; at the corpus operating point that is S0 labelled target-slots, and
every cell is quoted at the same S0, with the step count each cell needs to reach it.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"runs"/"aug21"
PRESENTATIONS = 30000 * 256          # §19c's fixed step budget
TRAIN_S_PER_SEED = 1455.0            # runs/main2k_full_seed{0,1,2}, 30k steps, mean


def fmt(x, d=2, pct=False):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "n/a"
    return f"{x*100:.{d}f}" if pct else f"{x:.{d}f}"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--structure", default=str(OUT/"task25_structure.json"))
    p.add_argument("--mem10", default=str(OUT/"task25_mem_obs10.json"))
    p.add_argument("--mem2", default=str(OUT/"task25_mem_obs2.json"))
    p.add_argument("--out", default=str(OUT/"task25_report.json"))
    p.add_argument("--ref", default="g_ref_corpus")
    a = p.parse_args(argv)

    S = json.loads(Path(a.structure).read_text())
    M10 = json.loads(Path(a.mem10).read_text())
    M2 = json.loads(Path(a.mem2).read_text()) if Path(a.mem2).exists() else {}
    man = json.loads((OUT/"mem_manifest.json").read_text())

    rows = []
    for tag, cell in S.items():
        mtag = "m" + tag[1:]
        m10 = M10.get(mtag, {}); m2 = M2.get(mtag, {})
        sel = cell["selected"] or cell["alphas"][0]
        meta = cell["meta"]
        r = dict(tag=tag, mtag=mtag, frame=meta.get("frame"), V=meta.get("V"),
                 n=meta.get("n"), radius=meta.get("radius"),
                 cap_mode=meta.get("cap_mode"),
                 alpha=sel["alpha"], cap_km=sel["cap"],
                 admissible=sel["admissible"],
                 admissible_strict=sel.get("admissible_strict", False),
                 water_strict=(cell.get("selected_strict") or {}).get("water_share"),
                 cap_strict=(cell.get("selected_strict") or {}).get("cap"),
                 pool_median=cell["pool_median"], pool_mean=cell["pool_mean"],
                 nsub_mean=cell["nsub_mean"],
                 codraw=cell["codraw_0_25"], codraw_sd=cell["codraw_0_25_sd"],
                 codraw_far=cell["codraw_200_400"],
                 codraw_pred=cell["codraw_pred_n_over_pool"],
                 codraw_pred_hyp=cell["codraw_pred_hypergeom"],
                 acceptance=sel["acceptance"], acceptance_sd=sel["acceptance_sd"],
                 water=sel["water_share"], water_sd=sel["water_share_sd"],
                 lcc=sel["lcc_w"], lcc_sd=sel["lcc_w_sd"],
                 p95=sel["hop_p95"], p95_sd=sel["hop_p95_sd"],
                 maxhop=sel["hop_longest"],
                 labels_per_example=sel["labels_per_example"],
                 cap_reject=sel["cap_reject_frac"],
                 detour_water=sel["detour_excess_water_share"],
                 alphas=cell["alphas"], codraw_curve=cell["codraw"],
                 lazy=cell["lazy"])
        for src, suf in ((m10, ""), (m2, "_o2")):
            if not src:
                continue
            r["flip" + suf] = src.get("ordering_flip_rate")
            r["flip%s_sd" % suf] = src.get("ordering_flip_rate_blocksd")
            r["bound" + suf] = src.get("bound_majority_loo")
            r["bound%s_sd" % suf] = src.get("bound_majority_loo_blocksd")
            r["lookup" + suf] = src.get("oracle_acc_recurring")
            r["lookup%s_sd" % suf] = src.get("oracle_acc_recurring_blocksd")
            r["ceiling" + suf] = src.get("ceiling_mean_loo")
            r["ceiling%s_sd" % suf] = src.get("ceiling_mean_loo_blocksd")
            r["sd_within" + suf] = src.get("sd_within_recurring")
            r["n_obs" + suf] = src.get("n_obs")
            r["n_pairs" + suf] = src.get("n_pairs")
            r["n_pairs_recurring" + suf] = src.get("n_pairs_recurring")
            r["bound_query_triples" + suf] = src.get("bound_query_triples")
            r["oracle_coverage" + suf] = src.get("oracle_coverage")
        r["mem_attempts"] = man.get(mtag, {}).get("attempts")
        rows.append(r)

    ref = next(r for r in rows if r["tag"] == a.ref)
    # ---- trainability at fixed total supervision -------------------------
    S0 = PRESENTATIONS * ref["labels_per_example"]
    for r in rows:
        r["S0"] = S0
        # (b) the framing's request: total supervision held fixed, so appearances per
        # city depends on V alone and the step count absorbs the difference.
        r["appearances_per_city"] = S0 / r["V"]
        r["steps_for_S0"] = S0 / (256.0 * r["labels_per_example"])
        r["wall_min_for_S0"] = TRAIN_S_PER_SEED / 60.0 * r["steps_for_S0"] / 30000.0
        # (a) §19c's own convention, and the operationally meaningful one: the *step*
        # budget is fixed, so a cell with more labelled positions per example delivers
        # more supervision for the same compute. Holding supervision fixed instead hides
        # that large n pays for large V -- at n=250 an accepted example carries ~8x the
        # labels of one at n in [20,50].
        r["appearances_per_city_fixed_steps"] = (
            PRESENTATIONS * r["labels_per_example"] / r["V"])
        # distinct recurring pairs, rescaled from the arm's own observation count to S0
        if r.get("n_obs"):
            r["recurring_pairs_at_S0"] = (r["n_pairs_recurring"] * S0 / r["n_obs"])

    # ---- the collapse test ----------------------------------------------
    # Two candidate x-axes, because the task framing conflates them. The *pair* co-draw
    # probability -- P(two given cities land in the same subset) -- goes as roughly
    # (n/pool)^2. The *node* sampling fraction n/pool is the share of the window's
    # vocabulary a single draw takes, and therefore the expected overlap between two
    # independent draws from the same window, which is what decides whether two subsets
    # offer the same stepping stones. They are different quantities and the curve is
    # fitted against each so the data can choose.
    coll = {}
    for xname, xget in (("codraw", lambda r: r["codraw"]),
                        ("frac_drawn", lambda r: r["codraw_pred"])):
        base = sorted([r for r in rows if r["frame"] == "pop250k"
                       and r["cap_mode"] == "winlocal" and r.get("flip") is not None],
                      key=xget)
        if len(base) < 3:
            continue
        x = np.log([xget(r) for r in base])
        for key in ("flip", "bound"):
            out = []
            for r in rows:
                if r.get(key) is None or r["cap_mode"] != "winlocal":
                    continue
                pred = float(np.interp(np.log(xget(r)), x, y := np.array(
                    [b[key] for b in base])))
                sd = r.get(key + "_sd") or np.nan
                out.append(dict(tag=r["tag"], frame=r["frame"], n=r["n"],
                                x=xget(r), value=r[key], pred=pred,
                                resid=r[key] - pred,
                                resid_sd=(r[key] - pred) / sd
                                if sd and np.isfinite(sd) and sd > 0 else None,
                                extrapolated=not (x.min() <= np.log(xget(r))
                                                  <= x.max())))
            coll[f"{key}_vs_{xname}"] = out
    # off-curve RMS: how far the non-pop250k frames sit from the pop250k curve
    coll["rms"] = {}
    for k, v in coll.items():
        if k == "rms":
            continue
        off = [c["resid"] for c in v
               if c["frame"] != "pop250k" and not c["extrapolated"]]
        coll["rms"][k] = dict(
            n=len(off),
            rms=float(np.sqrt(np.mean(np.square(off)))) if off else float("nan"),
            max_abs=float(np.max(np.abs(off))) if off else float("nan"))
    # ---- the selection rule ---------------------------------------------
    TH = dict(flip=ref.get("flip"), bound=ref.get("bound"),
              acceptance=ref["acceptance"], water=ref["water"],
              ceiling=ref.get("ceiling"))
    for r in rows:
        r["pass_flip"] = (r.get("flip") is not None and TH["flip"] is not None
                          and r["flip"] >= TH["flip"])
        r["pass_bound"] = (r.get("bound") is not None and TH["bound"] is not None
                           and r["bound"] <= TH["bound"])
        r["pass_bound_ceiling_reading"] = (
            r.get("bound") is not None and TH["ceiling"] is not None
            and r["bound"] <= TH["ceiling"])
        r["pass_acceptance"] = r["acceptance"] >= TH["acceptance"]
        r["pass_water"] = (np.isfinite(r["water"]) and r["water"] >= TH["water"]
                           and r["admissible"])
        r["pass_all"] = all((r["pass_flip"], r["pass_bound"],
                             r["pass_acceptance"], r["pass_water"]))

    rep = dict(rows=rows, thresholds=TH, collapse=coll, S0=S0,
               presentations=PRESENTATIONS, train_s_per_seed=TRAIN_S_PER_SEED)
    Path(a.out).write_text(json.dumps(rep, indent=2))

    # ---------------- printed tables --------------------------------------
    key = lambda r: (r["frame"] != "pop250k", r["frame"],
                     r["n"] if isinstance(r["n"], int) else -1)
    rows_s = sorted(rows, key=key)

    print("\n## Task validity\n")
    print("| cell | V | n | pool (med) | co-draw 0-25 | pred n/pool | co-draw 200-400 "
          "| flip rate | provable bound | lookup table |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for r in rows_s:
        print(f"| {r['tag']} | {r['V']:,} | {r['n']} | {r['pool_median']:,.0f} "
              f"| {fmt(r['codraw'],1,True)}% ±{fmt(r['codraw_sd'],2,True)} "
              f"| {fmt(r['codraw_pred'],1,True)}% "
              f"| {fmt(r['codraw_far'],1,True)}% "
              f"| {fmt(r.get('flip'),1,True)}% ±{fmt(r.get('flip_sd'),2,True)} "
              f"| {fmt(r.get('bound'),2,True)} ±{fmt(r.get('bound_sd'),2,True)} "
              f"| {fmt(r.get('lookup'),2,True)} ±{fmt(r.get('lookup_sd'),2,True)} |")

    print("\n## Structure (at the most generous admissible alpha)\n")
    print("| cell | alpha | realized cap | acceptance | water share | largest comp "
          "| p95 hop | longest hop | labels/example | admissible |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for r in rows_s:
        print(f"| {r['tag']} | {r['alpha']:.3f} | {r['cap_km']:,.0f} km "
              f"| {fmt(r['acceptance'],2,True)}% ±{fmt(r['acceptance_sd'],2,True)} "
              f"| {fmt(r['water'],1,True)}% ±{fmt(r['water_sd'],2,True)} "
              f"| {fmt(r['lcc'],3)} ±{fmt(r['lcc_sd'],3)} "
              f"| {r['p95']:,.0f} | {r['maxhop']:,.0f} "
              f"| {r['labels_per_example']:.1f} "
              f"| {'yes' if r['admissible'] else 'NO'} |")

    print("\n## Trainability\n")
    print(f"S0 = {S0/1e6:,.1f} M labelled slots = the corpus row's own supply at "
          f"{PRESENTATIONS:,} example presentations (30,000 steps x 256).\n")
    print("| cell | V | labels/example | appearances/city, **fixed 30k steps** "
          "| appearances/city, fixed supervision S0 | steps to reach S0 "
          "| GPU min/seed at S0 | distinct recurring pairs (measured) |")
    print("|---|---|---|---|---|---|---|---|")
    for r in rows_s:
        print(f"| {r['tag']} | {r['V']:,} | {r['labels_per_example']:.1f} "
              f"| {r['appearances_per_city_fixed_steps']:,.0f} "
              f"| {r['appearances_per_city']:,.0f} | {r['steps_for_S0']:,.0f} "
              f"| {r['wall_min_for_S0']:.1f} "
              f"| {r.get('n_pairs_recurring', 0):,} |")

    if coll:
        for xname, xlab in (("codraw", "pair co-draw 0-25 km"),
                            ("frac_drawn", "node sampling fraction n/pool")):
            if f"flip_vs_{xname}" not in coll:
                continue
            print(f"\n## Collapse test -- against {xlab}\n")
            print(f"| cell | {xlab} | flip | flip pred | resid | bound "
                  "| bound pred | resid |")
            print("|---|---|---|---|---|---|---|---|")
            fl = {c["tag"]: c for c in coll[f"flip_vs_{xname}"]}
            bd = {c["tag"]: c for c in coll[f"bound_vs_{xname}"]}
            for r in rows_s:
                if r["tag"] not in fl:
                    continue
                f_, b_ = fl[r["tag"]], bd[r["tag"]]
                ex = "*" if f_["extrapolated"] else ""
                print(f"| {r['tag']}{ex} | {fmt(f_['x'],1,True)}% "
                      f"| {fmt(f_['value'],1,True)} | {fmt(f_['pred'],1,True)} "
                      f"| {fmt(f_['resid'],1,True)} "
                      f"| {fmt(b_['value'],1,True)} | {fmt(b_['pred'],1,True)} "
                      f"| {fmt(b_['resid'],1,True)} |")
            for key in ("flip", "bound"):
                m = coll["rms"][f"{key}_vs_{xname}"]
                print(f"\noff-curve (non-pop250k, interpolated) {key}: "
                      f"RMS {fmt(m['rms'],2,True)} pp, max |resid| "
                      f"{fmt(m['max_abs'],2,True)} pp, n={m['n']}")

    print("\n## Selection rule\n")
    print(f"thresholds from {a.ref}: flip >= {fmt(TH['flip'],1,True)}%, "
          f"bound <= {fmt(TH['bound'],1,True)}% "
          f"(ceiling reading: <= {fmt(TH['ceiling'],1,True)}%), "
          f"acceptance >= {fmt(TH['acceptance'],2,True)}%, "
          f"water >= {fmt(TH['water'],1,True)}%")
    print("\n| cell | flip | bound | acceptance | water | all four |")
    print("|---|---|---|---|---|---|")
    for r in rows_s:
        m = lambda ok: "pass" if ok else "FAIL"
        print(f"| {r['tag']} | {m(r['pass_flip'])} | {m(r['pass_bound'])} "
              f"| {m(r['pass_acceptance'])} | {m(r['pass_water'])} "
              f"| {'**PASS**' if r['pass_all'] else '-'} |")
    print(f"\nwrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
