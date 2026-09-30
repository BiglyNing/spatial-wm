#!/usr/bin/env python3
"""
Task 45 Stage 0 -- render the calibration artifact as the §35 tables.

Every table carries the provenance tuple in its caption, per the Task 45 convention:
  (site, fold_design, reader, target, alignment, split_rng, region_file, checkpoint, seed)

  python3 scripts/task45_report.py > runs/aug29/t45_stage0_report.md
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
ART = ROOT / "runs" / "aug29" / "t45_stage0_calibration.json"

LADDER = ["T1_global", "T2_hi", "T2_mid", "T2_lo", "T3_charts",
          "T4_off0.1", "T4_off0.25", "T4_off0.5", "T4_off1.0", "T4_off2.0",
          "T5_scale0.1", "T5_scale0.25", "T5_scale0.5", "T5_scale1.0", "T6_random"]
REAL = ["ck_t39_d64_seed0", "ck_t39_d64_seed1", "ck_t39_d64_seed2",
        "ck_t43sk_seed0", "ck_t43dr_seed0", "ck_untrained"]
LABEL = {
    "T1_global": "T1  global frame, noiseless",
    "T2_hi": "T2  global + noise (R²→0.9)", "T2_mid": "T2  global + noise (R²→0.5)",
    "T2_lo": "T2  global + noise (R²→0.1)",
    "T3_charts": "T3  per-region rotation",
    "T6_random": "T6  random, row-norm matched",
    "ck_t39_d64_seed0": "baseline seed 0", "ck_t39_d64_seed1": "baseline seed 1",
    "ck_t39_d64_seed2": "baseline seed 2",
    "ck_t43sk_seed0": "skeleton_route seed 0", "ck_t43dr_seed0": "direct seed 0",
    "ck_untrained": "untrained",
}
for o in ("0.1", "0.25", "0.5", "1.0", "2.0"):
    LABEL[f"T4_off{o}"] = f"T4  rotation + offset {o}"
for c in ("0.1", "0.25", "0.5", "1.0"):
    LABEL[f"T5_scale{c}"] = f"T5  rotation + scale ±{c}"


def cell(tabs, name, design, reader, align="align_from_fit", target="ecef_abs",
         field="median", part="off_diagonal"):
    try:
        s = tabs[name]["results"][f"{design}|{reader}|{target}|{align}"]["summary"]
        v = s[part]
        return v.get(field) if v.get("n_cells") else None
    except KeyError:
        return None


def fmt(v, w=8, p=3):
    return f"{'—':>{w}}" if v is None or not np.isfinite(v) else f"{v:+{w}.{p}f}"


def npos(tabs, name, design, reader, align="align_from_fit", target="ecef_abs"):
    try:
        s = tabs[name]["results"][f"{design}|{reader}|{target}|{align}"]["summary"]
        o = s["off_diagonal"]
        return f"{o['n_positive']}/{o['n_cells']}"
    except KeyError:
        return "—"


def main() -> int:
    art = json.loads(ART.read_text())
    tabs, sig = art["tables"], art["sigmas"]
    any_t = next(iter(tabs.values()))
    rf = f"{Path(any_t['region_file']).name}@{any_t['region_sha256'][:16]}"
    prov = (f"site=embed_table; target=ecef_abs; alignment=align_from_fit; "
            f"split_rng={any_t['split_rng']}; region_file={rf}; "
            f"R_seed={any_t['R_seed']}; synthetic_seed={any_t['syn_seed']}; V={any_t['V']}")
    out = []
    P = out.append

    P("### 35a · The ladder: what each known geometry scores\n")
    P(f"*Provenance: ({prov}). Checkpoint and seed per row.*\n")
    P("Off-diagonal medians. `one_fit_one` fits on half of one region and predicts "
      "another (§11c/§33's design); `four_fit_one` fits on four regions and predicts the "
      "fifth, scored against **that region's own** variance (§29e's folds, not §29e's "
      "denominator — see §35e).\n")
    P("| table | 1f1 linear | 1f1 lin n+ | 1f1 MLP | 1f1 MLP n+ | 4f1 linear | "
      "4f1 lin n+ | 4f1 MLP | 4f1 MLP n+ |")
    P("|---|---|---|---|---|---|---|---|---|")
    for n in LADDER + REAL:
        if n not in tabs:
            continue
        P(f"| {LABEL.get(n, n)} | {fmt(cell(tabs,n,'one_fit_one','linear'))} | "
          f"{npos(tabs,n,'one_fit_one','linear')} | "
          f"{fmt(cell(tabs,n,'one_fit_one','mlp'))} | {npos(tabs,n,'one_fit_one','mlp')} | "
          f"{fmt(cell(tabs,n,'four_fit_one','linear'))} | "
          f"{npos(tabs,n,'four_fit_one','linear')} | "
          f"{fmt(cell(tabs,n,'four_fit_one','mlp'))} | {npos(tabs,n,'four_fit_one','mlp')} |")
    P("")
    P(f"T2 sigmas: {sig.get('hi'):.4f} / {sig.get('mid'):.4f} / {sig.get('lo'):.4f}, "
      f"targeting four_fit_one linear R² of {sig.get('hi_target')} / {sig.get('mid_target')}"
      f" / {sig.get('lo_target')} and achieving {sig.get('hi_achieved'):+.4f} / "
      f"{sig.get('mid_achieved'):+.4f} / {sig.get('lo_achieved'):+.4f}.\n")

    P("### 35b · Alignment ablation, every table (raw vs `align_from_fit`)\n")
    P(f"*Provenance: ({prov.replace('alignment=align_from_fit', 'alignment=both')}).*\n")
    P("| table | design | reader | raw | aligned | Δ | raw n+ | aligned n+ |")
    P("|---|---|---|---|---|---|---|---|")
    for n in ["T1_global", "T3_charts", "T6_random"] + REAL:
        if n not in tabs:
            continue
        for design in ("one_fit_one", "four_fit_one"):
            for reader in ("linear", "mlp"):
                r = cell(tabs, n, design, reader, "none")
                a = cell(tabs, n, design, reader, "align_from_fit")
                if r is None or a is None:
                    continue
                P(f"| {LABEL.get(n,n)} | {design} | {reader} | {fmt(r)} | {fmt(a)} | "
                  f"{fmt(a-r,6)} | {npos(tabs,n,design,reader,'none')} | "
                  f"{npos(tabs,n,design,reader,'align_from_fit')} |")
    P("")

    P("### 35c · Offset / orientation decomposition\n")
    P(f"*Provenance: ({prov}); linear reader.* (b) uses eval labels and is a "
      "**decomposition diagnostic**, never a headline. `spread` is the predicted "
      "spread over the true spread inside the eval region: (b) is only readable when it "
      "is not near zero. (c) uses no eval labels.\n")
    P("| table | design | (a) raw | (b) offset granted | spread | median offset (km) | "
      "(c) principal angle, mean° / max° |")
    P("|---|---|---|---|---|---|---|")
    for n in LADDER + REAL:
        if n not in tabs:
            continue
        oa = tabs[n].get("orientation_angles", {}).get("ecef_abs", {})
        ang = (f"{np.median([v['mean_deg'] for v in oa.values()]):.1f} / "
               f"{np.median([v['max_deg'] for v in oa.values()]):.1f}") if oa else "—"
        for design in ("one_fit_one", "four_fit_one"):
            a = cell(tabs, n, design, "linear")
            b = cell(tabs, n, design, "linear", field="median_offset_granted")
            sp = cell(tabs, n, design, "linear", field="median_pred_spread_ratio")
            km = cell(tabs, n, design, "linear", field="median_offset_km")
            if a is None:
                continue
            P(f"| {LABEL.get(n,n)} | {design} | {fmt(a)} | {fmt(b)} | "
              f"{'—' if sp is None else f'{sp:.3f}'} | "
              f"{'—' if km is None else f'{km:,.0f}'} | {ang if design=='one_fit_one' else '〃'} |")
    P("")

    P("### 35d · Diagonal calibration: how much of a diagonal is interpolation\n")
    P(f"*Provenance: (site=embed_table; fold_design=city_random | city_blocked; "
      f"reader=linear+mlp; target=ecef_abs; alignment=none; split_rng=0; region_file={rf}). "
      f"`run_probe`, unmodified; pooled over each region's own cities.*\n")
    P("| table | random: linear / MLP | random nearest-fit km | "
      "blocked: linear / MLP | blocked nearest-fit km | MLP drop |")
    P("|---|---|---|---|---|---|")
    for n in LADDER + REAL:
        t = tabs.get(n, {})
        kr, kb = "city_random|both|ecef_abs|none", "city_blocked|both|ecef_abs|none"
        if kr not in t.get("results", {}) or kb not in t.get("results", {}):
            continue
        pr, pb = t["results"][kr]["per_region"], t["results"][kb]["per_region"]
        f = lambda d, k: float(np.median([v[k] for v in d.values()]))
        P(f"| {LABEL.get(n,n)} | {f(pr,'linear'):+.3f} / {f(pr,'mlp'):+.3f} | "
          f"{f(pr,'nearest_fit_km_median'):,.0f} | "
          f"{f(pb,'linear'):+.3f} / {f(pb,'mlp'):+.3f} | "
          f"{f(pb,'nearest_fit_km_median'):,.0f} | "
          f"{f(pb,'mlp')-f(pr,'mlp'):+.3f} |")
    P("")

    P("### 35e · The three scales, reconciled\n")
    P("| table | §29e path: `run_probe` pooled | four_fit_one, per region | "
      "one_fit_one, per region |")
    P("|---|---|---|---|")
    for n in REAL + ["T1_global", "T3_charts", "T6_random"]:
        t = tabs.get(n, {})
        p = t.get("four_fit_one_pooled", {}).get("pooled")
        if not p:
            continue
        P(f"| {LABEL.get(n,n)} | {p['linear']:+.3f} / {p['mlp']:+.3f} | "
          f"{fmt(cell(tabs,n,'four_fit_one','linear'),6)} / "
          f"{fmt(cell(tabs,n,'four_fit_one','mlp'),6)} | "
          f"{fmt(cell(tabs,n,'one_fit_one','linear'),6)} / "
          f"{fmt(cell(tabs,n,'one_fit_one','mlp'),6)} |")
    P("\n(linear / MLP in each cell.)\n")

    P("### 35f · Health\n")
    P("| table | cond(design) | eval rows outside fit input range | "
      "predictions outside fit extent | row-norm RMS (centred) | participation ratio |")
    P("|---|---|---|---|---|---|")
    for n in LADDER + REAL:
        t = tabs.get(n)
        if not t or "health" not in t:
            continue
        cells = t["health"]["cells"]
        offd = [v for k, v in cells.items() if k.split("->")[0] != k.split("->")[1]]
        g = lambda k: float(np.median([c[k] for c in offd if k in c])) if offd else float("nan")
        P(f"| {LABEL.get(n,n)} | {np.median([c['cond_design'] for c in cells.values()]):.2e} | "
          f"{g('eval_input_outside_fit_range_frac'):.3f} | "
          f"{g('outside_fit_extent_frac'):.3f} | "
          f"{t['row_norms']['global']['centred_mean']:.4f} | "
          f"{t['pca']['participation_ratio']:.2f} |")
    P("")
    print("\n".join(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
