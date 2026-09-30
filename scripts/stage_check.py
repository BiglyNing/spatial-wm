#!/usr/bin/env python3
"""
Flag analysis stages whose GATE HAS PASSED but which never produced their output.

§45b. Task 48's post-sweep chain was gated on completed run manifests. The manifests
landed at 16:34; the parent process had already exited, so the gate never re-fired and
`t48_report.json` sat as a 1,017-byte stub reporting "no manifest" for fifteen runs that
had been complete for over an hour. Nothing was broken -- every component worked -- and
nothing noticed, because "gate not yet satisfied" and "gate satisfied, stage never ran"
look identical from outside.

This is the same family as `check_runs.py` reading a log another host had truncated
(§44b) and A7 scoring a checkpoint that had been replaced under it (§41e): in each case
the artifact exists, looks answerable, and is stale.

A stage is STALE if its gate is satisfied AND (its output is missing, OR its output is
older than the newest input the gate names). That is the condition that was invisible.

    python3 scripts/stage_check.py
    python3 scripts/stage_check.py --quiet   # exit 1 if anything is stale, print only those
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
sys.path.insert(0, str(ROOT / "scripts"))

T48_RUNS = [RUNS / f"t48_d{d}_transformer_seed{s}"
            for d in (4, 8, 16, 32, 48) for s in (0, 1, 2)]
ANCHOR_RUNS = [RUNS / f"t39_d64_transformer_seed{s}" for s in (0, 1, 2)]
LADDER_DIRS = [RUNS / "sep02" / f"t48_ladder_d{d}" for d in (4, 8, 16, 32, 48)]

# ---- Task 50 -------------------------------------------------------------------------
# Every Task 50 stage is registered here so that "gate passed, nothing produced" is a
# checkable condition for this task too -- §45b is the failure this file exists to catch,
# and a task that adds five gated stages without registering them reproduces it exactly.
SEP03 = RUNS / "sep03"
T50_RUNS = ([RUNS / f"t50_S_transformer_seed{s}" for s in (0, 1, 2)]
            + [RUNS / f"t50_M_transformer_seed{s}" for s in (0, 1)]
            + [RUNS / f"t50_D_transformer_seed{s}" for s in (0, 1)]
            + [RUNS / f"t50_L_transformer_seed{s}" for s in (0, 1)]
            + [RUNS / "t50_L60_transformer_seed0",
               RUNS / "t50_XL_transformer_seed0",
               RUNS / "t50_S180_transformer_seed0"])
T50_SCORE_STEPS = (30000, 50000, 60000, 90000, 120000, 150000, 180000)


def t50_table(rd: Path, step: int):
    """The one readable table for this run at this step, or None."""
    for cand in (rd / "emb" / f"emb_{step:06d}.npy", rd / f"ckpt_{step:06d}.pt"):
        if cand.exists():
            return cand
    return None


def t50_snapshots(step: int) -> list[Path]:
    """Every Task 50 arm that has a readable table at `step`."""
    return [t for rd in T50_RUNS if (t := t50_table(rd, step)) is not None]


def complete_manifests(dirs) -> list[Path]:
    out = []
    for rd in dirs:
        m = rd / "manifest.json"
        if m.exists():
            try:
                if json.loads(m.read_text()).get("complete"):
                    out.append(m)
            except Exception:
                pass
    return out


def newest(paths) -> float:
    """Newest mtime among the paths that EXIST.

    Task 58: `stage_pairwise` already tolerates a missing gate in its status logic
    (`o.exists() and g.exists()`) but reached this helper with the raw list, so a stage
    whose gate has not been produced yet -- an in-flight training run's later checkpoints
    -- crashed the whole checker with FileNotFoundError instead of reporting GATE OPEN.
    A checker that cannot run is worth less than one that cries wolf. §14"""
    return max((p.stat().st_mtime for p in paths if p.exists()), default=0.0)


def stage_pairwise(name, pairs, note=""):
    """
    Like `stage`, but each output is checked against ITS OWN gate input.

    `stage` takes the newest of ALL gate inputs, which is right when every output is
    derived from every input (a report over a whole sweep) and WRONG when the mapping is
    one-to-one. Task 50 scoring is one-to-one -- `t50_score_030000.json` for arm A is
    derived from arm A's 30k table and from nothing else -- so the max-over-inputs rule
    marked eleven perfectly current score files STALE the moment a slower arm (L, XL)
    wrote its own 30k snapshot five hours later. A checker that cries wolf is worth
    exactly as much as one that stays silent, so the pairing is made explicit.
    """
    pairs = [(g, o) for g, o in pairs if g is not None]
    missing = [o for g, o in pairs if not o.exists()]
    stale = [o for g, o in pairs
             if o.exists() and g.exists() and o.stat().st_mtime < g.stat().st_mtime]
    status = ("GATE OPEN" if not pairs
              else "NEVER RAN" if missing else "STALE" if stale else "OK")
    return {"name": name, "status": status, "gate_n": len(pairs),
            "missing": len(missing), "stale": len(stale),
            "gate_time": newest([g for g, _ in pairs]), "note": note,
            "examples": [str(x.relative_to(ROOT)) for x in (missing + stale)[:3]]}


def _dig(obj, dotted):
    """Follow a dotted key path into nested dicts. `*` matches any single key, so
    "bands.*.rep0" asserts every band carries a rep0."""
    cur = [obj]
    for part in dotted.split("."):
        nxt = []
        for c in cur:
            if not isinstance(c, dict):
                return False
            if part == "*":
                nxt.extend(c.values())
            elif part in c:
                nxt.append(c[part])
            else:
                return False
        if not nxt:
            return False
        cur = nxt
    return True


def hollow(path, require_keys):
    """Which of `require_keys` are absent from this JSON artifact.

    THE THIRD FAILURE MODE. `stage` began by testing existence and mtime only, which
    catches "never ran" and "input changed underneath" and is blind to the case that
    actually happened in Task 51: `t51_blockB.py`, re-run for one unit, rebuilt its
    manifest from scratch and wrote a file containing 1 of its 6 units. The file existed,
    was newer than its gate, parsed as valid JSON, and was reported **OK** -- while five
    units' results had been deleted. Same family as §45b's gate that never re-fired and
    §45f's reader that returned `null` for a field it never had: the artifact is
    well-formed, current, and does not contain what it claims.

    Existence and mtime cannot see content loss. Only opening the file can, so a stage
    that knows its own schema now says so and the check is made.
    """
    if not require_keys:
        return []
    try:
        blob = json.loads(Path(path).read_text())
    except Exception:                                                   # noqa: BLE001
        return ["<unparseable>"]
    return [k for k in require_keys if not _dig(blob, k)]


def stage(name, gate_paths, outputs, note="", require_keys=None):
    """gate_paths satisfied -> outputs must exist, be no older than the gate, AND still
    contain the keys they are supposed to contain."""
    gate_ok = bool(gate_paths)
    missing = [o for o in outputs if not o.exists()]
    gate_t = newest(gate_paths)
    stale = [o for o in outputs if o.exists() and o.stat().st_mtime < gate_t]
    empty = []
    if require_keys:
        for o in outputs:
            if o.exists() and o.suffix == ".json":
                lost = hollow(o, require_keys)
                if lost:
                    empty.append((o, lost))
    status = "OK"
    if not gate_ok:
        status = "GATE OPEN"
    elif missing:
        status = "NEVER RAN"
    elif stale:
        status = "STALE"
    elif empty:
        status = "HOLLOW"
    ex = [str(x.relative_to(ROOT)) for x in (missing + stale)[:3]]
    if empty:
        ex = [f"{o.relative_to(ROOT)} lost {lost}" for o, lost in empty[:3]]
    return {"name": name, "status": status, "gate_n": len(gate_paths),
            "missing": len(missing), "stale": len(stale), "hollow": len(empty),
            "gate_time": gate_t, "note": note, "examples": ex}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)

    mans = complete_manifests(T48_RUNS)
    anchor_mans = complete_manifests(ANCHOR_RUNS)
    ck_finals = [rd / "ckpt_final.pt" for rd in T48_RUNS if (rd / "ckpt_final.pt").exists()]

    stages = [
        stage("T6 per width", ck_finals,
              [d / "T6_random.json" for d in LADDER_DIRS],
              "gated on that width's trained table existing"),
        stage("t48 run scoring", mans,
              [rd / "t48_score.json" for rd in T48_RUNS],
              "gated on complete run manifests"),
        stage("d=64 anchor scoring", anchor_mans,
              [rd / "t48_score.json" for rd in ANCHOR_RUNS],
              "must be re-scored whenever the scorer changes"),
        stage("coherence sweep", mans,
              [RUNS / "sep02" / "t48_coherence.json"],
              "gated on complete run manifests"),
        stage("t48 report", mans,
              [RUNS / "sep02" / "t48_report.json"],
              "gated on complete run manifests"),
    ]

    # ---- Task 50 ---------------------------------------------------------------------
    tally4m = sorted(SEP03.glob("t50_tally/shard*_004000000.npz"))
    stages.append(stage("t50 Stage 1 set-blind", tally4m,
                        [SEP03 / "t50_stage1.json"],
                        "gated on the 8 tally shards reaching 4M examples each"))
    stages.append(stage("t50 Stage 2 pilot", sorted(SEP03.glob("t50_pilot/*.json")),
                        [SEP03 / "t50_pilot.json"],
                        "gated on the per-arm pilot readings"))
    for st in T50_SCORE_STEPS:
        pairs = [(t50_table(rd, st), rd / f"t50_score_{st:06d}.json") for rd in T50_RUNS]
        stages.append(stage_pairwise(
            f"t50 scoring @ {st//1000}k", pairs,
            "each score checked against ITS OWN run's table at that step"))
    scored_any = [o for rd in T50_RUNS for st in T50_SCORE_STEPS
                  if (o := rd / f"t50_score_{st:06d}.json").exists()]
    stages.append(stage("t50 coherence sweep", scored_any,
                        [SEP03 / "t50_coherence.json"],
                        "gated on at least one scored Task 50 checkpoint"))
    stages.append(stage("t50 report", scored_any, [SEP03 / "t50_report.json"],
                        "gated on at least one scored Task 50 checkpoint"))

    # ---- Task 51 ---------------------------------------------------------------------
    # Registered for the same reason Task 50's stages are: a task that adds gated stages
    # without registering them reproduces §45b exactly.
    SEP04 = RUNS / "sep04"
    T51_A_TABLES = ["ck_t39_d64_transformer_seed0", "ck_t39_d64_transformer_seed1",
                    "ck_t39_d64_transformer_seed2", "T1_global", "T3_charts",
                    "T6_random", "ck_untrained"]
    T51_C_TABLES = ["T1_global", "T3_charts", "T6_random", "ck_untrained",
                    "T7_redundant", "T8_nonlinear", "T8_hi",
                    "ck_t39_d64_transformer_seed0", "ck_t39_d64_transformer_seed1",
                    "ck_t39_d64_transformer_seed2"]
    shards = sorted(Path("/tmp/rnx2bc_swm/t51_replay").glob("shard*.npz"))
    stages.append(stage("t51 A replay merge", shards,
                        [SEP04 / "t51_replay_merged" / "manifest.json"],
                        "gated on the replay shard snapshots"))
    merged = [SEP04 / "t51_replay_merged" / "tally_ALL.npz"]
    merged = [m for m in merged if m.exists()]
    stages.append(stage("t51 A regression", merged,
                        [SEP04 / "t51_a_fit" / f"{t}__ALL.json" for t in T51_A_TABLES],
                        "gated on the merged pair tally",
                        require_keys=["complete", "cliff",
                                      "bands.*.rep0.cosine.partial_R2",
                                      "bands.*.rep0.cosine.nested",
                                      "bands.*.rep0.cosine.gbm.by_family",
                                      "bands.*.rep0.dot", "bands.*.rep0.neg_euclidean"]))
    stages.append(stage("t51 B figures", [SEP04 / "t51_c2_tables.json"],
                        [SEP04 / "t51_blockB.json"], "gated on the calibration tables",
                        require_keys=["b1", "b2", "b3", "b4", "b5", "b6",
                                      "b2.ck_t39_d64_transformer_seed0.median_km",
                                      "b3.T1_global.pc_correlations.PC1"]))
    stages.append(stage("t51 C2 tables", [ROOT / "src" / "swm" / "frames.py"],
                        [SEP04 / "t51_c2_tables.json"],
                        "gated on the table constructors"))
    tabs = [SEP04 / "t51_c2_tables.json"] if (SEP04 / "t51_c2_tables.json").exists() else []
    for unit, sub in (("C1 mds", "t51_c1"), ("C2 score", "t51_c2"), ("C3 global", "t51_c3")):
        stages.append(stage(f"t51 {unit}", tabs,
                            [SEP04 / sub / f"{t}.json" for t in T51_C_TABLES],
                            "gated on the frozen T7/T8 tables",
                            require_keys={"C1 mds": ["rows", "dims"],
                                          "C2 score": ["raw", "gap", "diagonals",
                                                       "pca.participation_ratio"],
                                          "C3 global": ["results.linear.per_seed",
                                                        "results.mlp.per_seed"]}[unit]))
    stages.append(stage("t51 D1 metrics", [RUNS / "t39_d64_transformer_seed0" / "summary.json"],
                        [SEP04 / "t51_d1_metrics.json"], "gated on the run summaries",
                        require_keys=["stored.seenwin.log_mae", "stored.heldwin.log_mae",
                                      "computed.seenwin.per_seed",
                                      "computed.heldwin.per_seed"]))
    stages.append(stage("t51 D2 probe km", tabs,
                        [SEP04 / "t51_d2" / f"{t}.json" for t in T51_C_TABLES],
                        "gated on the frozen tables",
                        require_keys=["results.city_random.per_region",
                                      "results.city_blocked.per_region"]))
    stages.append(stage("t51 D3 ceiling", [CACHE10 := (ROOT / "data" / "cache" / "water_10m.wkb")],
                        [SEP04 / "t51_d3" / f"shard{i:03d}.json" for i in range(8)],
                        "gated on the 1:10m water mask",
                        require_keys=["counts.adv", "counts.adv_agree",
                                      "ceiling_adversarial", "complete"]))
    stages.append(stage("t51 C2 coherence", tabs,
                        [SEP04 / "t51_c2_coherence.json"],
                        "gated on the frozen T7/T8 tables"))
    stages.append(stage("t51 A barrier", merged,
                        [SEP04 / "t51_a_barrier" / f"{t}__ALL.json" for t in
                         ("ck_t39_d64_transformer_seed0", "T1_global", "T3_charts",
                          "T6_random", "ck_untrained")],
                        "gated on the merged pair tally",
                        require_keys=["complete", "bands.*.frac_crosses_water",
                                      "bands.*.stratum_crosses_water",
                                      "bands.*.stratum_no_crossing"]))
    stages.append(stage("t51 A residuals", merged,
                        [SEP04 / "t51_a_residuals.json",
                         SEP04 / "t51_figs" / "a_residuals_vs_distance.png"],
                        "gated on the merged pair tally"))
    stages.append(stage("t51 C1 scree", tabs,
                        [SEP04 / "t51_figs" / "c1_mds_scree.png"],
                        "gated on the frozen T7/T8 tables"))
    stages.append(stage("t51 travel check",
                        [ROOT / "scripts" / "t51_travelcheck.py"],
                        [SEP04 / "t51_travelcheck.json"],
                        "is the global-graph proxy a faithful stand-in for the label?"))
    stages.append(stage("t51 A label refit", merged,
                        [SEP04 / "t51_a_fit" / f"{t}__ALL__label.json" for t in
                         ("ck_t39_d64_transformer_seed0", "ck_t39_d64_transformer_seed1",
                          "ck_t39_d64_transformer_seed2", "T1_global", "T6_random")],
                        "gated on the v2 tally carrying per-pair label sums",
                        require_keys=["complete", "travel_source",
                                      "bands.*.rep0.cosine.gbm.by_family"]))
    stages.append(stage("t51 D final losses",
                        [RUNS / f"t39_d64_transformer_seed{s}" / "history.json"
                         for s in (0, 1, 2)],
                        [SEP04 / "t51_d_final_losses.json"],
                        "gated on the run histories"))
    stages.append(stage("t51 report", merged, [SEP04 / "t51_report.json"],
                        "gated on the merged pair tally",
                        require_keys=["units.A.tables", "units.B.b1", "units.B.b6",
                                      "units.C.c1", "units.C.c2", "units.C.c3",
                                      "units.D.d1", "units.D.d2", "units.D.d3"]))

    # ---- Task 52 ---------------------------------------------------------------------
    # The UMAP sweep is 383 one-to-one cells, so it is registered pairwise against its
    # own frozen colouring file rather than as one all-or-nothing stage: a re-run of a
    # single cell must not mark the other 382 stale.
    SEP04 = RUNS / "sep04"
    T52_VARS = SEP04 / "t52_vars.npz"
    T52_FIG = SEP04 / "t52_figs"
    try:
        import task52_umap as T52                                       # noqa: PLC0415
        t52_cells = T52.cells()
        t52_figs = T52.FIGURES
    except Exception:                                                   # noqa: BLE001
        t52_cells, t52_figs = [], []
    stages.append(stage("t52 vars", [SEP04 / "t51_replay_merged" / "tally_ALL.npz"],
                        [T52_VARS],
                        "gated on the replay tally the appearance counts come from"))
    vars_gate = [T52_VARS] if T52_VARS.exists() else []
    stages.append(stage("t52 pc1", vars_gate, [SEP04 / "t52_pc1.json"],
                        "the PC1-is-exposure question, gated on the frozen colourings",
                        require_keys=["complete", "geography_floor",
                                      "tables.ck_t39_d64_transformer_seed0.pc.PC1",
                                      "tables.ck_t39_d64_transformer_seed0.R2_log1p",
                                      "tables.ck_t39_d64_transformer_seed0.knn15_R2",
                                      "tables.ck_t39_d64_pairmlp_seed0.pc.PC1"]))
    if t52_cells:
        pairs = []
        for c in t52_cells:
            t = T52.tag(*c)
            pairs.append((T52_VARS, SEP04 / "t52_umap" / f"{t}.json"))
            pairs.append((T52_VARS, SEP04 / "t52_umap" / f"{t}.npz"))
        stages.append(stage_pairwise("t52 umap sweep", pairs,
                                     "each cell checked against the frozen colourings"))
    cell_jsons = sorted((SEP04 / "t52_umap").glob("*.json")) if t52_cells else []
    stages.append(stage("t52 figures", cell_jsons,
                        [T52_FIG / f for f in t52_figs],
                        "gated on the UMAP cells"))
    stages.append(stage("t52 clusters", cell_jsons, [SEP04 / "t52_clusters.json"],
                        "HDBSCAN over the stored layouts; gated on the UMAP cells",
                        require_keys=["complete", "region_purity_of_one_big_blob",
                                      "region_chance_purity_two_random_cities",
                                      "cells"]))
    stages.append(stage("t52 nullcmp", cell_jsons, [SEP04 / "t52_nullcmp.json"],
                        "gated on the UMAP cells",
                        require_keys=["complete", "param_matched_nulls",
                                      "width_matched_nulls", "tally.*.region_purity",
                                      "representative.cosine", "grid"]))
    stages.append(stage("t52 report", cell_jsons, [SEP04 / "t52_report.json"],
                        "gated on the UMAP cells",
                        require_keys=["complete", "ILLUSTRATION", "design.tables",
                                      "units.pc1.geography_floor",
                                      "units.sweep.by_table."
                                      "ck_t39_d64_transformer_seed0.cosine",
                                      "units.sweep.by_table.T6_random.cosine",
                                      "units.sweep.by_table."
                                      "ck_t39_d64_pairmlp_seed0.cosine",
                                      "units.headline.ck_t39_d64_transformer_seed0."
                                      "cosine.colourings.log_win_deg",
                                      "units.clusters.cells",
                                      "units.nullcmp.tally",
                                      "units.figures"]))

    # ---- Task 53 -----------------------------------------------------------------
    # Every unit registered with the keys it must contain. §45b is the failure this file
    # exists to catch; §47's manifest rebuild is the other. Task 53 writes one JSON per
    # unit and never a shared manifest, so a re-run of one unit cannot destroy another
    # (§13 row 33) -- but "gate passed, unit never ran" is still invisible without this.
    SEP05 = RUNS / "sep05"
    T53W = SEP05 / "t53_windows"
    wins = sorted(T53W.glob("win_*.npz"))
    preds = sorted(T53W.glob("pred_*.npz"))
    CKPTS53 = ([RUNS / f"t39_d64_transformer_seed{i}" / "ckpt_final.pt" for i in (0, 1, 2)]
               + [RUNS / "t39_d64_pairmlp_seed0" / "ckpt_final.pt",
                  RUNS / "t46sp_transformer_seed0" / "ckpt_final.pt"])
    stages.append(stage("t53 windows", [p for p in CKPTS53 if p.exists()],
                        [T53W / "_manifest.json", T53W / "_selfcheck.jsonl"],
                        "true travel matrices; gated on the checkpoints under study",
                        require_keys=["windows", "eval_set", "edge_rules", "region_sha"]))
    if wins:
        stages.append(stage("t53 predecessors", wins,
                            [T53W / f"pred_{w.stem.split('_')[1]}.npz" for w in wins],
                            "e5's ground-truth path set; gated on the windows"))
    SUBJ53 = ["transformer_seed0", "transformer_seed1", "transformer_seed2",
              "pairmlp_seed0", "untrained", "pinned_seed0"]
    for u in ("b1", "b2", "b3", "b4", "b4s"):
        outs = [SEP05 / "t53_b" / u / s / "_meta.json" for s in SUBJ53]
        stages.append(stage(f"t53 {u} sweeps", wins, outs,
                            "one meta per subject; gated on the windows"))
    stages.append(stage("t53 C sweeps", wins,
                        [SEP05 / "t53_c" / s / "_meta.json" for s in SUBJ53],
                        "substitution + interpolation; gated on the windows"))
    stages.append(stage("t53 E sweeps", preds or wins,
                        [SEP05 / "t53_e" / s / "_rows.jsonl" for s in SUBJ53],
                        "behavioural matrix; gated on the predecessor matrices"))
    stages.append(stage("t53 D sweeps", wins,
                        [SEP05 / "t53_d" / "_meta.json", SEP05 / "t53_d" / "_rows.jsonl"],
                        "METHOD VALIDATION; gated on the windows",
                        require_keys=["role", "frame", "subjects", "pin_sha16"]))
    t53_report_gate = ([SEP05 / "t53_b" / u / s / "_meta.json"
                        for u in ("b1", "b2", "b3", "b4") for s in SUBJ53]
                       + [SEP05 / "t53_c" / s / "_meta.json" for s in SUBJ53]
                       + [SEP05 / "t53_e" / s / "_rows.jsonl" for s in SUBJ53])
    t53_report_gate = [p for p in t53_report_gate if p.exists()]
    T53_KEYS = {
        "t53_b1.json": ["transformer_seed0.local_linearity.grad_fit_r2_median",
                        "transformer_seed0.by_family.diff.mean",
                        "transformer_seed0.pc_ranks.pca1.rank",
                        "transformer_seed0.gradient_pc_alignment.pca1",
                        "transformer_seed0.gradient_set.PR",
                        "transformer_seed0.gradient_norm.log_slope_vs_log_pred_km",
                        "transformer_seed0.ood.reference",
                        "pairmlp_seed0.gradient_set.PR", "untrained.gradient_set.PR"],
        "t53_b1_indist.json": ["transformer_seed0.pm0p0625rms.pc1_rank",
                               "transformer_seed0.pm0p125rms.pc1_rank",
                               "transformer_seed0.OLS_over_pm3rms.pc1_rank"],
        "t53_b2.json": ["transformer_seed0.by_separation.3000+.abs_cos_mean",
                        "transformer_seed0.cross_window_over_3000km.abs_cos_mean",
                        "transformer_seed0.gradient_set.PR",
                        "transformer_seed0.common_direction."
                        "norm_of_mean_unit_gradient",
                        "transformer_seed0.bearing_regression.region_blocked."
                        "heldout_r2_mean",
                        "transformer_seed0.bearing_regression."
                        "shuffled_bearing_control.heldout_r2_mean",
                        "transformer_seed0.null.abs_cos_mean",
                        "pairmlp_seed0.gradient_set.PR", "untrained.gradient_set.PR"],
        "t53_b3.json": ["transformer_seed0.by_displacement.0.best_r_mean",
                        "transformer_seed0.by_displacement.3000.best_r_mean",
                        "transformer_seed0.by_displacement.0.frac_best_is_source",
                        "pairmlp_seed0.by_displacement.0.best_r_mean"],
        "t53_b4.json": ["transformer_seed0.rows", "transformer_seed0.dir_labels"],
        "t53_b4s.json": ["transformer_seed0.rows"],
        "t53_c.json": ["transformer_seed0.by_category.same_region_far.alpha1_rho_j",
                       "transformer_seed0.by_category.cross_region.alpha1_rho_j",
                       "transformer_seed0.interpolation.mean_curve_gc_rho_j",
                       "pinned_seed0.by_category.cross_region.alpha1_rho_j",
                       "untrained.by_category.cross_region.alpha1_rho_j"],
        "t53_e.json": ["transformer_seed0.a1_symmetry.rel_median.mean",
                       "transformer_seed0.a2_triangle.rate.mean",
                       "transformer_seed0.a2_triangle.by_band.3000+.rate_mean",
                       "transformer_seed0.e2_resid_var.pred.3",
                       "transformer_seed0.e2_resid_var.true.3",
                       "transformer_seed0.e3.disp_pred_vs_truetravel.mean",
                       "transformer_seed0.e4.beta_log_travel.mean",
                       "transformer_seed0.e5_path_recovery",
                       "transformer_seed0.stitch_scheme",
                       "pairmlp_seed0.e3.disp_pred_vs_truetravel.mean"],
        "t53_e4b.json": ["transformer_seed0.beta_log_travel.mean",
                         "transformer_seed0.beta_log_window_cooc.mean",
                         "transformer_seed0.partial_r2_log_travel.mean"],
        "t53_d1.json": ["null_fraction", "pinned_seed0.grad_frac_in_span_R_mean",
                        "pinned_seed0.times_null",
                        "transformer_seed0.grad_frac_in_span_R_mean"],
        "t53_d.json": ["role", "frame_assertions", "land.per_subject_donor",
                       "water_crossed.per_subject_donor",
                       "land.constant_baseline_km"],
    }
    for fn, keys in T53_KEYS.items():
        stages.append(stage(f"t53 report {fn.split('_', 1)[1][:-5]}", t53_report_gate,
                            [SEP05 / fn], "aggregation; gated on every landed sweep unit",
                            require_keys=keys))
    t53_figs = ["f1_b1_ranking.png", "f2_b2_consistency.png", "f3_b4_levelsets.png",
                "f3_b4s_levelsets.png", "f4_b3_coherence.png", "f5_c_substitution.png",
                "f6_e_behaviour.png"]
    stages.append(stage("t53 figures", [SEP05 / f for f in T53_KEYS],
                        [SEP05 / "t53_figs" / f for f in t53_figs],
                        "gated on the report JSONs"))

    # ---- Task 54 -----------------------------------------------------------------
    # Registered for the same reason Tasks 50-53 are: a task that adds gated stages
    # without registering them reproduces §45b exactly. Every stage below declares the
    # keys its artifact is supposed to carry, so §47n's failure -- a current, parseable
    # file that quietly lost five of six units -- is checkable here too.
    SEP06 = RUNS / "sep06"
    T54_TGT = SEP06 / "t54_targets"
    SUBJ54 = ["transformer_seed0", "transformer_seed1", "transformer_seed2",
              "L60_seed0", "pairmlp_seed0", "untrained", "pinned_seed0"]
    SUBJ54_B = ["transformer_seed0", "transformer_seed1", "transformer_seed2",
                "L60_seed0", "pairmlp_seed0", "untrained", "pinned_seed0"]
    tgts = sorted(T54_TGT.glob("*.npz"))
    stages.append(stage("t54 targets+truth", [ROOT / "scripts" / "t54_prep.py"],
                        [T54_TGT / "_meta.json"],
                        "subject-independent targets; gated on the prep script",
                        require_keys=["schema", "families", "n_held_windows",
                                      "edge_rules", "eval_seen", "region_sha"]))
    stages.append(stage_pairwise(
        "t54 Block A rows",
        [(T54_TGT / "_meta.json", SEP06 / "t54_a" / s / "_rows.jsonl") for s in SUBJ54],
        "one JSONL row per (target x n_train x arm), flushed as it lands"))
    stages.append(stage("t54 Block A report", tgts, [SEP06 / "t54_A.json"],
                        "gated on the target set",
                        require_keys=["schema", "subjects"]))
    stages.append(stage("t54 a5 manifold", tgts, [SEP06 / "t54_a5.json"],
                        "gated on the target set",
                        require_keys=["schema", "dims", "subjects"]))
    # Block B reads the TASK 53 windows (they carry the full 250x250 travel matrices),
    # NOT the t54 target set. Gating it on `t54_targets/_meta.json` marked all 14 cells
    # STALE the moment extra barrier targets were prepped for a4 -- an input Block B
    # never opens. Same class of false alarm the `stage_pairwise` docstring records for
    # Task 50, so the gate is corrected rather than the threshold widened.
    T53_WIN_MAN = RUNS / "sep05" / "t53_windows" / "_manifest.json"
    stages.append(stage_pairwise(
        "t54 Block B b1",
        [(T53_WIN_MAN, SEP06 / "t54_b" / s / "_done_b1.json") for s in SUBJ54_B],
        "one shared encoder per subject; gated on the Task 53 window matrices"))
    stages.append(stage_pairwise(
        "t54 Block B b2",
        [(T53_WIN_MAN, SEP06 / "t54_b" / s / "_done_b2.json") for s in SUBJ54_B],
        "leave-one-region-out, 5 folds; gated on the Task 53 window matrices"))
    b_done = [o for s in SUBJ54_B
              if (o := SEP06 / "t54_b" / s / "_done_b2.json").exists()]
    stages.append(stage("t54 Block B report", b_done, [SEP06 / "t54_B.json"],
                        "gated on the completed b2 folds",
                        require_keys=["schema", "subjects"]))
    stages.append(stage("t54 pin validation", [RUNS / "aug30" / "t46_pin" / "pin_f0.90_seed0.npz"],
                        [SEP06 / "t54_pincheck.json"],
                        "method validation; gated on §42's frozen frame",
                        require_keys=["schema", "a", "km_per_unit", "affine_residual",
                                      "subjects"]))
    stages.append(stage("t54 fold-design calibration",
                        [ROOT / "src" / "swm" / "frames.py"],
                        [SEP06 / "t54_folddesign.json"],
                        "five fold designs on T1/T3; gated on the table constructors",
                        require_keys=["schema", "designs", "results",
                                      "results.T1_global.four_fit_one.r2",
                                      "results.T3_charts.four_fit_one.r2",
                                      "results.T3_charts.pooled_random.r2"]))
    e_rows = [o for s in SUBJ54
              if (o := SEP05 / "t53_e" / s / "_rows.jsonl").exists()]
    stages.append(stage("t54 Block E behavioural", e_rows, [SEP06 / "t54_E.json"],
                        "gated on every scored subject's behavioural rows",
                        require_keys=["schema", "subjects", "frozen_gate",
                                      "frozen_gate.matches_frozen"]))
    # Blocks C/D: the large arm's own manifests, and the scoring that must follow them.
    T54_L60 = [RUNS / f"t50_L60_transformer_seed{s}" for s in (0, 1, 2)]
    for st in (30000, 60000):
        pairs = [(t50_table(rd, st), rd / f"t50_score_{st:06d}.json") for rd in T54_L60]
        stages.append(stage_pairwise(
            f"t54 C/D scoring @ {st//1000}k", pairs,
            "each score checked against ITS OWN seed's table at that step"))

    # ---- Task 55 -----------------------------------------------------------------
    # §51. Keys declared at launch, per the brief. The failures this guards against are
    # §45b (gate passed, stage never ran) and §47 (manifest rebuilt, five of six figure
    # units empty, existence-and-mtime checks all passing).
    SEP07 = RUNS / "sep07"
    CK55 = [RUNS / f"t39_d64_transformer_seed{i}" / "ckpt_final.pt" for i in (0, 1, 2)]
    CK55 = [c for c in CK55 if c.exists()]
    stages.append(stage(
        "t55 Block C PC ablation", CK55, [SEP07 / "t55_blockC_pc_ablation.json"],
        "PC1/PC2/PC3 + controls; gated on the three baseline checkpoints",
        require_keys=["complete", "arms",
                      "arms.baseline_seed0.baseline_accuracy.seenwin",
                      "arms.baseline_seed0.pc.pc1.drop.seenwin",
                      "arms.baseline_seed0.pc.pc1.table_energy",
                      "arms.baseline_seed0.pc.pc2.drop.seenwin",
                      "arms.baseline_seed0.control_random.drop_mean.seenwin",
                      "arms.baseline_seed0.table_var_frac",
                      "arms.baseline_seed0.checkpoint_sha256",
                      "arms.baseline_seed1.pc.pc1.drop.seenwin",
                      "arms.baseline_seed2.pc.pc1.drop.seenwin"]))
    stages.append(stage(
        "t55 Block B depth", CK55, [SEP07 / "t55_blockB_depth.json"],
        "per-layer autograd, 4 subject classes; gated on the baseline checkpoints",
        require_keys=["complete", "subjects", "reference_layer0", "site_keys",
                      "subjects.transformer_seed0.sites",
                      "subjects.transformer_seed0.prov.checkpoint",
                      "subjects.transformer_seed0.windows_prov.sha256_16",
                      "subjects.transformer_seed1.sites",
                      "subjects.transformer_seed2.sites",
                      "subjects.pairmlp_seed0.sites",
                      "subjects.untrained.sites",
                      "subjects.pinned_seed0.sites"]))
    # Block A: the two live arms. Scoring is gated on each arm's OWN manifest, so a
    # half-finished run cannot make the scoring stage look answerable.
    T55_ARMS = [RUNS / "t50_L72_transformer_seed0", RUNS / "t50_S72_transformer_seed0"]
    a55 = complete_manifests(T55_ARMS)
    stages.append(stage(
        "t55 Block A scoring", a55, [rd / "t50_score_072000.json" for rd in T55_ARMS],
        "gated on complete run manifests for L72 and S72 (~17.4 h from 03:15)",
        # `t50_score.py` writes `run_complete`, not `complete`. Declaring the wrong key
        # made this read HOLLOW while the artifacts were perfectly good -- the same
        # false-alarm class as the dotted FD cell names (§52k). A declared-key check that
        # cannot match its own key is indistinguishable from real data loss.
        require_keys=["run_complete", "steps.72000.gap", "ladder.floor"]))

    # ---- Task 56 -----------------------------------------------------------------
    # §52. Keys declared at launch. Guards §45b (gate passed, stage never ran) and §47
    # (manifest rebuilt, figure units empty, existence-and-mtime checks all passing).
    SEP08 = RUNS / "sep08"
    T56_72 = [RUNS / "t50_L72_transformer_seed0", RUNS / "t50_S72_transformer_seed0"]
    m72 = complete_manifests(T56_72)
    for st in (30000, 60000, 72000):
        stages.append(stage(
            f"t56 C scoring @ {st//1000}k", m72,
            [rd / f"t50_score_{st:06d}.json" for rd in T56_72],
            "gated on the 72k arms' own complete manifests",
            require_keys=["run_complete", f"steps.{st}.gap", f"steps.{st}.raw",
                          f"steps.{st}.pca.participation_ratio",
                          f"steps.{st}.emb_sha256", "ladder.floor"]))
    stages.append(stage(
        "t56 C coherence/patch", m72, [SEP08 / "t56_coherenceC.json"],
        "A2 protocol; R^2=0 crossing is the patch scale (§50k)",
        require_keys=["complete", "sweep", "tables",
                      "tables.L72s0_072000.coherence_length_km",
                      "tables.L72s0_072000.coherence_length_ci95_km",
                      "tables.L72s0_072000.points",
                      "tables.S72s0_072000.coherence_length_km"]))
    stages.append(stage(
        "t56 C tail/accuracy", m72, [SEP08 / "t56_blockC_tail_acc.json"],
        "tail slope is the number §52d left missing",
        require_keys=["complete", "arms",
                      "arms.t50_L72_transformer_seed0.accuracy.seenwin",
                      "arms.t50_L72_transformer_seed0.tail_slope_last20k.slope_per_1k",
                      "arms.t50_S72_transformer_seed0.tail_slope_last20k.slope_per_1k"]))
    e_rows56 = [o for s_ in ("L72_seed0", "S72_seed0")
                if (o := SEP05 / "t53_e" / s_ / "_rows.jsonl").exists()]
    stages.append(stage(
        "t56 C behavioural", e_rows56, [SEP08 / "t56_blockC_behavioural.json"],
        "gated on the per-window behavioural rows for both 72k arms; Task 56 keeps its "
        "OWN copy because t54_reportE.py takes no arguments and always rebuilds "
        "runs/sep06/t54_E.json from every subject on disk",
        require_keys=["schema", "subjects", "note_provenance",
                      "subjects.L72_seed0.procrustes_vs_truetravel",
                      "subjects.S72_seed0.procrustes_vs_truetravel",
                      "subjects.transformer_seed0.procrustes_vs_truetravel"]))
    CK56 = [c for c in
            [RUNS / f"t39_d64_transformer_seed{i}" / "ckpt_final.pt" for i in (0, 1, 2)]
            if c.exists()]
    stages.append(stage(
        "t56 D reconciliation", CK56, [SEP08 / "t56_blockD_reconcile.json"],
        "four cells isolating slot, pooling and displacement",
        require_keys=["complete", "subjects", "deltas_rms",
                      "subjects.transformer_seed0.cells.A_49slot_49pool_autograd.pr",
                      "subjects.transformer_seed0.cells.A_49slot_49pool_autograd.slope",
                      # NB: FD cell names contain a "." (delta in RMS), and `_dig`
                      # splits key paths on "." -- so a dotted cell name can never be
                      # found and reads as HOLLOW. Check a dot-free cell instead.
                      "subjects.transformer_seed0.cells.D_49slot_51pool_autograd.pr",
                      "subjects.transformer_seed0.ood",
                      "subjects.untrained.cells.A_49slot_49pool_autograd.pr",
                      "subjects.pinned_seed0.cells.A_49slot_49pool_autograd.slope"]))
    stages.append(stage(
        "t56 D wide-delta", CK56, [SEP08 / "t56_blockD_reconcile_wide.json"],
        "delta out to 3 RMS, where the OOD fraction collapses",
        require_keys=["complete", "subjects",
                      "subjects.transformer_seed0.cells.B_49slot_49pool_fd_1rms.pr",
                      "subjects.transformer_seed0.cells.B_49slot_49pool_fd_1rms."
                      "in_dist_frac_mean"]))
    for s_ in ("baseline_seed0", "baseline_seed1", "baseline_seed2", "pairmlp_null"):
        stages.append(stage(
            f"t56 E ablation {s_}", CK56, [SEP08 / f"t56_blockE_{s_}.json"],
            "representational half of the PC ablation, one process per subject",
            require_keys=["complete", "subjects", "e4_matched_control",
                          f"subjects.{s_}.conditions.none.registration_gap",
                          f"subjects.{s_}.conditions.pc1.registration_gap",
                          f"subjects.{s_}.conditions.pc1.city_random_median_km",
                          f"subjects.{s_}.conditions.random.registration_gap"]))
    NL = [RUNS / f"t56_NLPINa_transformer_seed{i}" for i in (0, 1, 2)]
    nlman = complete_manifests(NL)
    stages.append(stage(
        "t56 F NLPIN scoring", nlman, [SEP08 / "t56_blockF_nlpin.json"],
        "gated on the NLPIN arms' own complete manifests",
        require_keys=["complete", "subjects",
                      "subjects.nlpin_a_seed0.sites",
                      "subjects.pinned_seed0.sites"]))
    stages.append(stage(
        "t56 A training", [], [rd / "manifest.json" for rd in
                               [RUNS / "t50_L240_transformer_seed0",
                                RUNS / "t50_S240_transformer_seed0"] + NL],
        "L240 ~57.7 h, S240 ~19 h, NLPIN ~5-6 h; NOT scored in this task"))

    # ---- Task 57 -----------------------------------------------------------------
    # Every gated unit registered with the keys it must contain, per the brief. Task 57
    # writes JSONL cells plus one JSON manifest per unit, so a re-run of one unit cannot
    # destroy another; "gate passed, unit never ran" is what this catches.
    SEP09 = RUNS / "sep09"
    NLB = [RUNS / f"t57_NLPINb_transformer_seed{i}" for i in (0, 1, 2)]
    nlb_pins = [SEP09 / "t57_nlpinb" / f"nlpin_b_f0.90_s0.75_seed{i}.npz" for i in (0, 1, 2)]
    nlb_pins = [q for q in nlb_pins if q.exists()]
    nlb_man = complete_manifests(NLB)
    nlb_ck = [rd / "ckpt_final.pt" for rd in NLB if (rd / "ckpt_final.pt").exists()]

    # Block A -- the tables must exist before anything can be trained on them.
    stages.append(stage(
        "t57 A nlpinb tables", [ROOT / "scripts" / "t57_nlpinb.py"], nlb_pins,
        "the curved-manifold pin files; gated on the builder"))
    stages.append(stage(
        "t57 A training", nlb_pins, [rd / "manifest.json" for rd in NLB],
        "NLPIN-b 3 seeds x 60k, ~4.8 h at 3.5 it/s"))

    # Block B -- the GATE. Blocks C and D's nonlinear halves depend on it.
    B57 = SEP09 / "t57_blockB"
    for sub in ("pinned_seed0", "nlpin_a_seed0", "transformer_seed0",
                "transformer_seed1", "transformer_seed2", "pairmlp_seed0", "untrained"):
        stages.append(stage(
            f"t57 B {sub}", [ROOT / "src" / "swm" / "readers.py"],
            [B57 / "grads" / f"{sub}.json", B57 / f"cells_{sub}.jsonl"],
            "bearing reader family x 4 protocols; gated on the reader module",
            require_keys=["complete", "sites", "prov", "n_windows_used"]
            if sub == "pinned_seed0" else None))
    stages.append(stage(
        "t57 B nlpinb c3", nlb_ck,
        [B57 / f"cells_nlpin_b_seed{i}.jsonl" for i in (0, 1, 2)],
        "bearing on NLPIN-b; gated on Block A landing"))

    # Block C -- the causal tests on the curved control.
    C57 = SEP09 / "t57_blockC"
    stages.append(stage(
        "t57 C1 grad fraction", nlb_ck, [C57 / "t57_c1_grad_fraction.json"],
        "gradient fraction against the LOCAL tangent space; gated on Block A",
        require_keys=["complete", "rows", "reference",
                      "reference.linear_pinned_grad_fraction",
                      "reference.nlpin_a_grad_fraction"]))
    stages.append(stage(
        "t57 C2 invented city", nlb_ck, [C57 / "t57_c2_invented_seed0.jsonl"],
        "the 251st token built from the curved frame; gated on Block A"))
    stages.append(stage(
        "t57 C4 nlpinb table", nlb_man, [SEP09 / "t57_c4_nlpinb_table.json"],
        "accuracy, registration, per-city frame usage; gated on complete manifests",
        require_keys=["complete", "arms", "floor", "reference",
                      "reference.baseline_registration_gap",
                      "reference.nlpin_a_registration_gap"]))

    # Block D -- the coherence sweep, one JSONL shard per table.
    D57 = SEP09 / "t57_blockD"
    D57_TABLES = ["model_seed0", "model_seed1", "model_seed2", "T1_global", "T3_charts",
                  "T7_redundant", "T8_nonlinear", "T6_random", "untrained",
                  "pairmlp_null_seed0", "pinned_linear_seed0",
                  "pinned_linear_seed0complement", "NLPINa_seed0"]
    stages.append(stage(
        "t57 D sweep", [ROOT / "src" / "swm" / "readers.py"],
        [D57 / f"cells_{t}_curves.jsonl" for t in D57_TABLES],
        "A2 protocol x the whole reader family; gated on the reader module"))
    stages.append(stage(
        "t57 D linear refit", [ROOT / "src" / "swm" / "readers.py"],
        [D57 / f"linfix_{t}_curves.jsonl" for t in D57_TABLES],
        "the authoritative `linear` cells, alpha grid matched to swm.probes"))
    stages.append(stage(
        "t57 D nlpinb", nlb_ck, [D57 / "cells_NLPINb_seed0_curves.jsonl"],
        "coherence sweep on the curved control; gated on Block A"))

    # Block E -- pure artifact forensics, gated on the two artifacts it compares.
    stages.append(stage(
        "t57 E 604 vs 332",
        [RUNS / "aug30" / "t46_a2_coherence.json", RUNS / "sep03" / "t50_coherence.json"],
        [SEP09 / "t57_blockE.json"],
        "gated on both coherence artifacts",
        require_keys=["complete", "causes", "verdict", "protocol_identical",
                      "verdict.sections_affected", "sec41b_per_seed_km",
                      "s_arm_per_seed_km", "s52l_hypothesis_verdict"]))

    # Block F -- L240 lands ~2026-09-10 10:30, OUTSIDE this session. Registered so the
    # gate is checkable later; NOT expected to have run here.
    stages.append(stage(
        "t57 F L240/S240", [], [RUNS / "t50_L240_transformer_seed0" / "manifest.json",
                                RUNS / "t50_S240_transformer_seed0" / "manifest.json"],
        "L240 ETA 2026-09-10 10:30; the brief says do not partially score"))

    # ======================================================================== Task 58
    # SCHEMAS DECLARED UP FRONT, checked at the end -- the brief's requirement. Every
    # Task 58 artifact names the keys a downstream reader may rely on, so "the file
    # exists" and "the file says what it is supposed to say" are different verdicts.
    SEP10 = RUNS / "sep10"
    A58 = SEP10 / "t58_blockA"
    T58_SUBJECTS = ["T1_global", "T3_charts", "T6_random", "T7_redundant",
                    "T8_nonlinear", "ck_untrained", "pairmlp_seed0", "pinned_seed0",
                    "nlpin_a_seed0", "nlpin_a_seed1", "nlpin_a_seed2",
                    "nlpin_b_seed0", "nlpin_b_seed1", "nlpin_b_seed2",
                    "transformer_seed0", "transformer_seed1", "transformer_seed2",
                    "nlpin_b_init_seed0", "nlpin_b_init_seed1", "nlpin_b_init_seed2",
                    "nlpin_a_init_seed0"]
    READERS58 = [ROOT / "src" / "swm" / "readers.py",
                 ROOT / "scripts" / "t58_common.py"]
    stages.append(stage(
        "t58 A registration cells", READERS58,
        [A58 / f"summary_{t}.jsonl" for t in T58_SUBJECTS],
        "four_fit_one x the admissible reader family, one file per subject"))
    stages.append(stage(
        "t58 A report", [A58 / "summary_transformer_seed0.jsonl"],
        [SEP10 / "t58_blockA_report.json"],
        "the ladder, the per-reader floors, and the a3 separation test",
        require_keys=["complete", "gate", "floors", "cells", "ladder", "frozen_ladder",
                      "training_cost", "separation", "known_values_check",
                      "readers_admissible", "instrument.verified",
                      "frozen_operating_point.region_sha256_16",
                      "separation.krr_rbf.welch.p",
                      "ladder.krr_rbf.rungs", "floors.krr_rbf.floor"]))
    stages.append(stage(
        "t58 A a5 coherence cross-check", [SEP09 / "t57_report.json"],
        [SEP10 / "t58_blockA_a5.json"],
        "registration vs the sweep at the curved rung; local-vs-global",
        require_keys=["complete", "rungs", "extra", "verdict", "read_at_km",
                      "verdict.registration_curved_retention",
                      "verdict.sweep_curved_retention", "verdict.why",
                      "verdict.caveat"]))
    stages.append(stage(
        "t58 C corrected c2", [C57 / "t57_c2_calib2_seed0.jsonl"],
        [SEP10 / "t58_blockC_c2.json"],
        "the corrected invented-city run beside the broken first draft",
        require_keys=["arms", "reference", "arms.corrected.cells",
                      "arms.broken_first_draft.cells",
                      "reference.linear_pinned_land_travel"]))
    # Block B -- L240 lands ~2026-09-10 10:30. Registered so the gate is checkable by a
    # later session; the 210k/240k cells are EXPECTED to be missing until then. Task 58's
    # brief supersedes Task 57's "do not partially score": score incrementally and poll.
    L240D, S240D = RUNS / "t50_L240_transformer_seed0", RUNS / "t50_S240_transformer_seed0"
    stages.append(stage_pairwise(
        "t58 B t50_score cells",
        [(d / f"ckpt_{st:06d}.pt", d / f"t58_score_{st:06d}.json")
         for d in (L240D, S240D)
         for st in (30000, 60000, 90000, 120000, 150000, 180000, 210000, 240000)],
        "registration, both diagonals, PCA, loss curve, tail slope -- one file per cell"))
    stages.append(stage(
        "t58 B extra units", [ROOT / "scripts" / "t58_blockB_extra.py"],
        [SEP10 / "t58_blockB" / "accuracy.jsonl",
         SEP10 / "t58_blockB" / "registration_readers.jsonl"],
        "exam accuracy by forward pass; registration under the nonlinear reader"))
    stages.append(stage(
        "t58 B coherence", [ROOT / "scripts" / "task46_a2_coherence.py"],
        [SEP10 / "t58_coherence" / f"{tag}_{st:06d}.json"
         for tag in ("L240s0", "S240s0")
         for st in (30000, 60000, 90000, 120000, 150000, 180000, 210000, 240000)],
        "A2 protocol unchanged, one file per (arm, step)"))
    # PAIRWISE, not `stage`: each arm's behavioural set is derived from ITS OWN final
    # checkpoint and from nothing else, so the max-over-inputs rule marked S240's
    # perfectly current output STALE the moment L240 finished training eight hours later
    # -- the exact failure `stage_pairwise` was written for.
    stages.append(stage_pairwise(
        "t58 B behavioural",
        [(d / "ckpt_final.pt", RUNS / "sep05" / "t53_e" / f"{a}_seed0" / "_meta.json")
         for a, d in (("L240", L240D), ("S240", S240D))],
        "the §49/§52 behavioural set at each arm's final checkpoint"))
    stages.append(stage(
        "t58 B report", [SEP10 / "t58_blockB" / "registration_readers.jsonl"],
        [SEP10 / "t58_blockB_report.json"],
        "the assembled arm tables; regenerate after any Block B cell lands",
        require_keys=["arms", "seed_sd", "reference", "single_seed",
                      "arms.L240.registration_drift_per_30k_linear",
                      "arms.S240.registration_drift_per_30k_linear",
                      "arms.S240.performance.tail_slope_windows",
                      "arms.L240.performance.tail_slope_windows"]))

    # ======================================================================== Task 59
    # Fit-set controls and fragmentation calibration. The gates matter here: Block A/B
    # is gated on the reader module AND on the pin tables, and the three trained arms
    # are gated on their own checkpoints, which land hours after the frozen arms.
    SEP12 = RUNS / "sep12"
    CACHE59 = ROOT / "data" / "cache"
    PIN59 = SEP12 / "t59_t3pin"
    AB59 = SEP12 / "t59_blockAB"
    T59_KS = (5, 20, 50)
    stages.append(stage(
        "t59 regions", [CACHE59 / "t43_region.npz"],
        [CACHE59 / f"t59_region_k{k}.npz" for k in (20, 50)]
        + [SEP12 / "t59_regions.json"],
        "k=20/50 partitions; k=5 must reproduce the frozen file bit-for-bit",
        require_keys=["V", "k", "frozen_k5_sha"]))
    stages.append(stage(
        "t59 pin tables", [ROOT / "scripts" / "t59_t3pin.py"],
        [PIN59 / f"t3_k{k}_f0.90_seed0.npz" for k in T59_KS],
        "the T3-k pinned initialisers, one change from task46_pin.build"))
    stages.append(stage(
        "t59 A0 audit", [ROOT / "scripts" / "t59_blockA0.py"],
        [SEP12 / "t59_A0.json"],
        "what varies across the spacing sweep; Block A's design depends on it",
        require_keys=["sweep", "varies", "region_sha256_16",
                      "varies.N_fit_mean", "varies.grid500_occupancy_mean"]))
    # The frozen arms and the model arms -- gated on the reader module and the pins.
    T59_FROZEN = ["T1_global", "T3_charts", "T3k5_init", "T3k20_init", "T3k50_init",
                  "T6_random", "NLPINb_seed0", "pairmlp_null_seed0",
                  "model_seed0", "model_seed1", "model_seed2",
                  "unmatched_model_seed0", "unmatched_model_seed1",
                  "unmatched_model_seed2"]
    stages.append(stage(
        "t59 AB frozen", [ROOT / "src" / "swm" / "readers.py",
                          PIN59 / "t3_k5_f0.90_seed0.npz"],
        [AB59 / f"{t}_curves.jsonl" for t in T59_FROZEN],
        "matched-count sweep over the frozen ladder plus the unmatched reference"))
    # PAIRWISE: each trained arm's curve derives from ITS OWN checkpoint only, so the
    # max-over-inputs rule would mark an early-finishing arm STALE when a later one
    # lands. Same failure stage_pairwise exists for (t58 B behavioural).
    stages.append(stage_pairwise(
        "t59 AB trained",
        [(RUNS / f"t59_T3k{k}_transformer_seed0" / "ckpt_final.pt",
          AB59 / f"T3k{k}_trained_curves.jsonl") for k in T59_KS],
        "the fragmentation ladder trained; gated per arm on its own final checkpoint"))
    stages.append(stage(
        "t59 gradcheck",
        [RUNS / f"t59_T3k{k}_transformer_seed0" / "history.json" for k in T59_KS],
        [SEP12 / "t59_gradcheck.json"],
        "the §13 assertion: grad_norm non-zero at step 100 on every pinned arm",
        require_keys=["arms", "ALL_PASS", "arms.T3-5", "arms.T3-20", "arms.T3-50"]))
    stages.append(stage(
        "t59 report", [AB59 / "model_seed0_curves.jsonl"],
        [SEP12 / "t59_report.json"],
        "the deliverable; regenerate after any Block A/B curve lands",
        require_keys=["table", "crossings_matched", "crossings_unmatched",
                      "decision_41b", "frozen_trained_delta", "void_cells"]))

    # ---- Task 60 -----------------------------------------------------------------
    # The depth curve: recomputation (A), calibration ladder (B), centroid separability
    # (C) and the GATED causal block (D). Registered here because §45b's failure -- a
    # gate that passes after the parent has exited, so the stage never fires -- is
    # exactly the risk Block D carries: its gate is decided by Block B numbers that land
    # hours after the dispatcher returns.
    SEP13 = RUNS / "sep13"
    ACTS60 = SEP13 / "t60_acts"
    CELLS60 = SEP13 / "t60_cells"
    T60_A = ["model_seed0", "model_seed1", "model_seed2", "pairmlp_null", "untrained"]
    T60_B = ["T1_trained", "T3k50_trained", "NLPINb_trained",
             "T6frozen_trained", "T6perm_trained"]
    T60_DIR = {"model_seed0": "t39_d64_transformer_seed0",
               "model_seed1": "t39_d64_transformer_seed1",
               "model_seed2": "t39_d64_transformer_seed2",
               "pairmlp_null": "t39_d64_pairmlp_seed0",
               "untrained": "t39_d64_transformer_seed0",
               "T1_trained": "t46sp_transformer_seed0",
               "T3k50_trained": "t59_T3k50_transformer_seed0",
               "NLPINb_trained": "t57_NLPINb_transformer_seed0",
               "T6frozen_trained": "t60_T6frozen_transformer_seed0",
               "T6perm_trained": "t60_T6perm_transformer_seed0"}

    def _ck60(sub):
        c = RUNS / T60_DIR[sub] / "ckpt_final.pt"
        return c if c.exists() else None

    # PAIRWISE throughout: each subject's activations and cells derive from ITS OWN
    # checkpoint, so the max-over-inputs rule would mark every early subject STALE the
    # moment the last T6 arm finishes training.
    stages.append(stage_pairwise(
        "t60 collect",
        [(_ck60(s_), ACTS60 / f"{s_}.npz") for s_ in T60_A + T60_B],
        "residual-stream sites for every subject, all at one site_sha"))
    stages.append(stage_pairwise(
        "t60 cells A",
        [(ACTS60 / f"{s_}.npz" if (ACTS60 / f"{s_}.npz").exists() else None,
          CELLS60 / f"{s_}.jsonl") for s_ in T60_A],
        "the recomputed depth curve, 7 sites x 2 readers"))
    stages.append(stage_pairwise(
        "t60 cells B",
        [(ACTS60 / f"{s_}.npz" if (ACTS60 / f"{s_}.npz").exists() else None,
          CELLS60 / f"{s_}.jsonl") for s_ in T60_B],
        "the calibration ladder, scored through the Block A path"))
    stages.append(stage_pairwise(
        "t60 cells C4",
        [(ACTS60 / f"{s_}.npz" if (ACTS60 / f"{s_}.npz").exists() else None,
          CELLS60 / f"c4_{s_}.jsonl")
         for s_ in ("model_seed0", "model_seed1", "model_seed2")],
        "the source-displacement target, same path, for separability"))
    stages.append(stage(
        "t60 set-composition ref",
        [ACTS60 / "sites.npz"], [CELLS60 / "set_centroid.jsonl"],
        "the no-model leakage reference against BOTH targets"))
    stages.append(stage(
        "t60 blockC",
        [ACTS60 / "sites.npz"], [SEP13 / "t60_blockC.json"],
        "source-to-centroid geometry and how the source is drawn",
        require_keys=["c1", "c2", "c3", "c1.source_to_centroid_km",
                      "c2.r2_source_displacement_predicts_centroid_displacement",
                      "c3.lines"]))
    stages.append(stage(
        "t60 gradcheck",
        [RUNS / f"t60_T6{m}_transformer_seed0" / "history.json"
         for m in ("frozen", "perm")
         if (RUNS / f"t60_T6{m}_transformer_seed0" / "history.json").exists()],
        [SEP13 / "t60_gradcheck.json"],
        "the §13 assertion: grad_norm non-zero on both new T6 arms",
        require_keys=["arms", "ALL_PASS"]))
    # THE GATED STAGE. Its gate is Block B's L4 linear cells, which land hours after the
    # dispatcher exits -- §45b's exact condition. Registered so "gate passed, stage never
    # ran" is visible rather than silent.
    _rep_p = SEP13 / "t60_report.json"
    _decision = None
    if _rep_p.exists():
        try:
            _decision = json.loads(_rep_p.read_text())["gate"]["decision"]
        except Exception:
            _decision = None
    # The gate is OPEN unless the report says Block D should fire.
    _gate_d = ([CELLS60 / f"{s_}.jsonl" for s_ in T60_B
                if (CELLS60 / f"{s_}.jsonl").exists()]
               if _decision == "FIRE Block D" else [])
    stages.append(stage(
        "t60 blockD (GATED)", _gate_d,
        [SEP13 / f"t60_blockD_L{_s}_model_seed0.json" for _s in (4, 1)],
        f"runs ONLY if a calibration subject reads materially below the model at L4 "
        f"under the linear reader. Decision on record: {_decision!r}. GATE OPEN here "
        f"means the gate was evaluated and did NOT fire, which is a completed decision, "
        f"not a skipped stage",
        require_keys=["probe_direction", "random_direction", "specificity"]))
    stages.append(stage(
        "t60 report",
        [CELLS60 / f"{s_}.jsonl" for s_ in T60_A + T60_B
         if (CELLS60 / f"{s_}.jsonl").exists()],
        [SEP13 / "t60_report.json"],
        "the deliverable; regenerate after any cell lands",
        require_keys=["blockA", "blockB", "blockC", "blockC_separability", "gate",
                      "gate.decision", "gate.numbers", "references", "void_triage",
                      "old_corpus"]))

    # ---- Task 61 ---------------------------------------------------------------------
    # The gradient walk put through the calibration ladder, and the L1 causal
    # intervention it gates.  Registered for the same reason Task 50's and Task 60's
    # stages are: Block B's gate is decided by Block A numbers that land after the
    # dispatcher exits, which is §45b's exact condition.
    SEP14 = RUNS / "sep14"
    A61 = SEP14 / "t61_blockA"
    B61 = SEP14 / "t61_blockB"
    T61_SUBJ = ["model_seed0", "model_seed1", "model_seed2", "untrained", "T1_trained",
                "T3k50_trained", "NLPINb_trained", "T6frozen_trained", "T6perm_trained",
                "pairmlp_null"]
    T61_DIR = {"model_seed0": "t39_d64_transformer_seed0",
               "model_seed1": "t39_d64_transformer_seed1",
               "model_seed2": "t39_d64_transformer_seed2",
               "untrained": "t39_d64_transformer_seed0",
               "T1_trained": "t46sp_transformer_seed0",
               "T3k50_trained": "t59_T3k50_transformer_seed0",
               "NLPINb_trained": "t57_NLPINb_transformer_seed0",
               "T6frozen_trained": "t60_T6frozen_transformer_seed0",
               "T6perm_trained": "t60_T6perm_transformer_seed0",
               "pairmlp_null": "t39_d64_pairmlp_seed0"}

    def _ck61(sub):
        c = RUNS / T61_DIR[sub] / "ckpt_final.pt"
        return c if c.exists() else None

    # PAIRWISE: each cell derives from its own checkpoint, so a max-over-inputs gate
    # would mark every early subject STALE the moment the last one is rescored.
    stages.append(stage_pairwise(
        "t61 blockA heldwin",
        [(_ck61(s_), A61 / f"{s_}__heldwin.json") for s_ in T61_SUBJ],
        "the gradient walk on t28_heldwin, 7 readable sites x 3 regressors x 10 subjects"))
    stages.append(stage_pairwise(
        "t61 blockA seenwin",
        [(_ck61(s_), A61 / f"{s_}__seenwin.json")
         for s_ in ("model_seed0", "model_seed1", "model_seed2")],
        "§51 b3's own eval set, for the reproduction check"))
    # Two stages, not one: the table and the sigma matrix have DIFFERENT schemas, and
    # registering them under a single require_keys marked the sigma file HOLLOW for keys
    # it was never supposed to carry.  Caught by this checker on its first Task 61 run,
    # which is what it is for -- but a require_keys list is a claim about a schema and
    # has to be per-artifact.
    stages.append(stage(
        "t61 table+gate",
        [A61 / f"{s_}__heldwin.json" for s_ in T61_SUBJ
         if (A61 / f"{s_}__heldwin.json").exists()],
        [SEP14 / "t61_blockA_table.json"],
        "subject x site table and the PRE-REGISTERED gate, evaluated from artifacts",
        require_keys=["heldwin", "seenwin", "heldwin.gate", "heldwin.gate.decision",
                      "heldwin.gate.per_site", "heldwin.travel_km", "heldwin.pred_km"]))
    stages.append(stage(
        "t61 sigma",
        [SEP14 / "t61_blockA_table.json"] if (SEP14 / "t61_blockA_table.json").exists()
        else [],
        [SEP14 / "t61_sigma.json"],
        "the ladder in units of the model's own seed sd, and the §51 b3 reproduction",
        require_keys=["heldwin__travel_km", "heldwin__pred_km", "seenwin__pred_km",
                      "s51_reproduction", "s51_reproduction.rows",
                      "heldwin__travel_km.foils", "heldwin__travel_km.model_seed_sd"]))
    # THE GATED STAGE.  Block B runs ONLY if T6-frozen's slope profile differs from the
    # model's by more than 2 seed sd at a majority of sites.
    _t61p = SEP14 / "t61_blockA_table.json"
    _t61dec = None
    if _t61p.exists():
        try:
            _t61dec = json.loads(_t61p.read_text())["heldwin"]["gate"]["decision"]
        except Exception:
            _t61dec = None
    _gate_b61 = ([A61 / f"{s_}__heldwin.json" for s_ in T61_SUBJ
                  if (A61 / f"{s_}__heldwin.json").exists()]
                 if (_t61dec or "").startswith("FIRE") else [])
    stages.append(stage(
        "t61 blockB (GATED)", _gate_b61,
        [B61 / f"model_seed{i}.json" for i in (0, 1, 2)],
        f"causal consumption at L1. Decision on record: {_t61dec!r}. GATE OPEN here would "
        f"mean the gate was evaluated and did NOT fire, which is a completed decision and "
        f"not a skipped stage",
        require_keys=["subject", "subject.results", "subject.results.overall",
                      "subject.grad_fraction", "subject.centroid_vs_srcrel",
                      "subject.directions"]))
    stages.append(stage(
        "t61 lncheck",
        [B61 / f"model_seed{i}.json" for i in (0, 1, 2)
         if (B61 / f"model_seed{i}.json").exists()],
        [SEP14 / "t61_blockB_lncheck.json"],
        "the trivial explanation for Block B's null: does LayerNorm just delete the "
        "injected direction?",
        require_keys=["per_seed", "mean", "verdict",
                      "mean.pinv_fraction_surviving_LayerNorm"]))
    stages.append(stage(
        "t61 figs",
        [B61 / "model_seed0.json"] if (B61 / "model_seed0.json").exists() else [],
        [SEP14 / "t61_blockB_scatter.png", SEP14 / "t61_blockB_magnitude.png"],
        "the Block B scatter the brief asks for, and slope vs magnitude"))
    stages.append(stage(
        "t61 report",
        ([A61 / f"{s_}__heldwin.json" for s_ in T61_SUBJ
          if (A61 / f"{s_}__heldwin.json").exists()]
         + [B61 / f"model_seed{i}.json" for i in (0, 1, 2)
            if (B61 / f"model_seed{i}.json").exists()]),
        [SEP14 / "t61_report.json"],
        "the deliverable; regenerate after any cell lands",
        require_keys=["blockA", "blockA.table", "blockA.gate", "blockB",
                      "blockB.overall", "blockB.controls", "verdicts", "references",
                      "void_triage"]))

    # ---- Task 63: the pairwise readout -------------------------------------------
    # Registered for the same reason every prior task's stages are (§45b): a gate that
    # passes while nothing current is produced must be a CHECKABLE condition, and
    # `require_keys` is the §47n guard -- a partial re-run that drops a subject leaves a
    # well-formed artifact that has quietly lost content.
    SEP18 = RUNS / "sep18"
    T63_SUBJ = ["model_seed0", "model_seed1", "model_seed2", "pairmlp_null",
                "T1_trained", "T3k50_trained", "NLPINb_trained",
                "T6frozen_trained", "T6perm_trained", "untrained"]
    T63_CK = [RUNS / d / "ckpt_final.pt" for d in
              ("t39_d64_transformer_seed0", "t39_d64_transformer_seed1",
               "t39_d64_transformer_seed2", "t39_d64_pairmlp_seed0",
               "t46sp_transformer_seed0", "t59_T3k50_transformer_seed0",
               "t57_NLPINb_transformer_seed0", "t60_T6frozen_transformer_seed0",
               "t60_T6perm_transformer_seed0")]
    T63_CK = [c for c in T63_CK if c.exists()]
    stages.append(stage(
        "t63 blockA", T63_CK,
        [SEP18 / f"t63_blockA_{s_}.json" for s_ in T63_SUBJ],
        "the pairwise readout, both holdout designs, 10 subjects (the power gate is "
        "T1 vs T6-frozen and is evaluated in t63_report.json)",
        require_keys=["readers", "readers.bilinear", "table_sha16_after", "splits"]))
    stages.append(stage(
        "t63 blockA gc (C1)", T63_CK,
        [SEP18 / f"t63_blockA_{s_}_gc.json" for s_ in
         ("model_seed0", "model_seed1", "model_seed2", "pairmlp_null",
          "T1_trained", "T6frozen_trained")],
        "C1: the same readout against GREAT-CIRCLE distance",
        require_keys=["readers", "readers.bilinear"]))
    stages.append(stage(
        "t63 blockB", T63_CK,
        [SEP18 / f"t63_blockB_{s_}.json" for s_ in T63_SUBJ],
        "the separation curve, scored on median RELATIVE error (within-band R2 is void "
        "under variance restriction -- §59g)",
        require_keys=["bands", "cooccurrence_source"]))
    stages.append(stage(
        "t63 blockC2", T63_CK, [SEP18 / "t63_blockC2_mds.json"],
        "C2: UNSUPERVISED classical MDS on every table",
        require_keys=["subjects", "sample"]))
    stages.append(stage(
        "t63 blockD", [SEP09 / "t57_c4_behavioural.json", SEP06 / "t54_E.json"],
        [SEP18 / "t63_blockD_corrections.json"],
        "the correction pass; no compute, every value re-derived from an artifact",
        require_keys=["rows"]))
    stages.append(stage(
        "t63 report",
        [SEP18 / f"t63_blockA_{s_}.json" for s_ in T63_SUBJ
         if (SEP18 / f"t63_blockA_{s_}.json").exists()],
        [SEP18 / "t63_report.json"],
        "the deliverable; regenerate after any cell lands",
        require_keys=["power_gate", "blockA", "blockB", "blockB_gate", "blockC1",
                      "blockC2", "blockC3", "blockC3.gate", "blockD"]))

    # ---- Task 65 -------------------------------------------------------------------
    SEP29 = RUNS / "sep29"
    T65_B = ["model_seed0", "model_seed1", "model_seed2", "null_seed0", "T1_trained",
             "T3k50_trained", "NLPINb_trained", "T6frozen_trained", "T6perm_trained",
             "untrained", "T1_global_synthetic", "T3_charts_synthetic", "random_rows",
             "shuffled_rows_model_seed0"]
    T65_STEPS = (0, 250, 500, 1000, 2000, 5000, 10000, 15000, 20000, 25000, 30000,
                 40000, 50000, 60000)
    T65_A2 = [f"A2_s{k}_step{t}" for k in (0, 1, 2) for t in T65_STEPS]
    stages.append(stage(
        "t65 blockB probes", T63_CK, [SEP29 / "t65_probe" / f"{n}.json" for n in T65_B],
        "standard random 80/20 split, ridge-CV + 256-ReLU MLP, 5 split seeds",
        require_keys=["summary", "summary.linear", "summary.mlp", "cells", "table_sha16_f32"]))
    A2_CK = [RUNS / f"t45pi_transformer_seed{k}" / "ckpt_final.pt" for k in (0, 1, 2)]
    stages.append(stage(
        "t65 blockA probes", A2_CK, [SEP29 / "t65_probe" / f"{n}.json" for n in T65_A2],
        "the same harness on every A2 seed x step",
        require_keys=["summary", "summary.linear", "summary.mlp", "cells"]))
    stages.append(stage(
        "t65 blockA pairwise", A2_CK, [SEP29 / "t65_pairwise" / f"{n}.json" for n in T65_A2],
        "Task 63's bilinear readout on every A2 seed x step",
        require_keys=["bilinear", "bilinear.fit", "bilinear.pair_holdout", "bilinear.city_holdout"]))
    for r_ in ("t65_frozenown_transformer_seed1", "t65_frozenown_transformer_seed2",
               "t65_transplant_transformer_seed1", "t65_transplant_transformer_seed2"):
        ck_ = RUNS / r_ / "ckpt_final.pt"
        stages.append(stage(
            f"t65 blockC {r_}", [ck_] if ck_.exists() else [],
            [SEP29 / f"t65_armscore_{r_}.json"],
            "fired by the detached watcher (scripts/t65_watch.sh)",
            require_keys=["arm", "arm.seenwin", "arm.heldwin", "arm.freeze"]))
    stages.append(stage(
        "t65 report",
        [p_ for p_ in [SEP29 / f"t65_armscore_{r_}.json" for r_ in
                       ("t65_frozenown_transformer_seed1", "t65_frozenown_transformer_seed2",
                        "t65_transplant_transformer_seed1", "t65_transplant_transformer_seed2")]
         + [SEP29 / "t65_probe" / f"{n}.json" for n in T65_B + T65_A2]
         + [SEP29 / "t65_pairwise" / f"{n}.json" for n in T65_A2] if p_.exists()],
        [SEP29 / "t65_report.json"],
        "the deliverable; regenerate after any cell lands",
        require_keys=["blockB", "blockA", "blockC", "blockD", "E1_E2", "E3", "head_start"]))

    bad = [s for s in stages if s["status"] in ("NEVER RAN", "STALE", "HOLLOW")]
    for s in stages:
        if a.quiet and s["status"] not in ("NEVER RAN", "STALE"):
            continue
        gt = (time.strftime("%F %H:%M", time.localtime(s["gate_time"]))
              if s["gate_time"] else "-")
        print(f"  [{s['status']:9s}] {s['name']:22s} gate={s['gate_n']:2d} passed {gt}"
              + (f"  missing={s['missing']} stale={s['stale']} "
                 f"hollow={s.get('hollow', 0)}" if s["status"] != "OK" else ""))
        if s["examples"]:
            print(f"                e.g. {', '.join(s['examples'])}")
        if s["note"] and not a.quiet:
            print(f"                ({s['note']})")
    if bad:
        print(f"\n{len(bad)} stage(s) whose gate has PASSED but which have not produced "
              f"current, complete output. NEVER RAN/STALE are the §45b condition; "
              f"HOLLOW is the §47n one -- a current, well-formed artifact that lost "
              f"content a partial re-run was supposed to leave alone.")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
