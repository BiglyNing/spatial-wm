#!/usr/bin/env python3
"""
Gate G2 -- pre-training diagnostics (§3.4).

The proposal requires two distributions to be reported *before any training run*:

  1. the detour-ratio distribution -- few adversarial triples means the phenomenon has
     been removed, not simplified;
  2. per-pair label variance -- if dense subsets collapse the variance, the set-blind
     oracle approaches perfection and the task has degenerated into a lookup.

This script computes both, plus the acceptance rate, the set-blind oracle score computed
directly from the shards (so you know the ceiling you have to beat before training
anything), and per-stratum breakdowns for RQ4.

  python3 scripts/diagnose.py --tag main
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

EXAMPLES = ROOT / "data" / "examples"
RUNS = ROOT / "runs"

# Thresholds at which G2 is considered failed.  These are judgement calls, stated
# explicitly so the gate is falsifiable rather than vibes.
G2_MIN_DETOUR_FRAC = 0.15    # >=15% of labelled pairs should detour by >=1.3x
G2_MIN_REPEAT_FRAC = 0.10    # >=10% of pairs should be seen in more than one subset
G2_MIN_MEDIAN_STD = 0.02     # median within-pair std of log-distance, in log units
# Observations per co-occurring pair. The repeat fraction alone does NOT catch a
# too-large vocabulary: at V=4988 with 380k examples the projection was 1.9 obs/pair --
# a crippled set-blind oracle -- while the repeat fraction would still have read ~40%
# and passed. §3.6 recommends ~10; 5.0 is the floor below which the oracle stops being
# a meaningful baseline and the headline comparison stops meaning anything.
G2_MIN_OBS_PER_PAIR = 5.0


def load_tag(tag: str):
    d = EXAMPLES / tag
    shards = sorted(d.glob("shard_*.npz"))
    if not shards:
        raise SystemExit(f"no shards in {d} -- run scripts/build_dataset.py first")
    parts = [dict(np.load(s)) for s in shards]
    out = {k: np.concatenate([p[k] for p in parts], axis=0)
           for k in parts[0] if parts[0][k].ndim >= 1}
    meta_path = shards[0].with_suffix(".meta.json")
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    summary_path = d / "generation_summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    return out, meta, summary, len(shards)


def quant(a: np.ndarray, qs=(0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)) -> dict:
    a = a[np.isfinite(a)]
    if not a.size:
        return {}
    return {f"p{int(q * 100)}": float(np.quantile(a, q)) for q in qs}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tag", default="main")
    p.add_argument("--out", default=None, help="output dir (default runs/diag_<tag>)")
    p.add_argument("--no-plots", action="store_true")
    args = p.parse_args(argv)

    data, meta, summary, n_shards = load_tag(args.tag)
    out_dir = Path(args.out) if args.out else RUNS / f"diag_{args.tag}"
    out_dir.mkdir(parents=True, exist_ok=True)

    E = len(data["n"])
    valid = data["valid"]
    log_dist = data["log_dist"]
    gc_km = data["gc_km"]
    stratum = data["density_stratum"]
    city_ids = data["city_ids"]
    source_pos = data["source_pos"]

    print(f"corpus '{args.tag}': {E:,} examples in {n_shards} shard(s)")
    print(f"  city index {meta.get('city_index_sha256', '?')[:12]}… "
          f"water {meta.get('water_sha256', '?')[:12]}…")
    print(f"  edge rules {meta.get('edge_rules')}")

    report: dict = {"tag": args.tag, "n_examples": int(E), "n_shards": n_shards,
                    "meta": meta, "generation": summary}

    # ---------------------------------------------------------------
    # 1. detour-ratio distribution
    # ---------------------------------------------------------------
    travel = np.exp(log_dist)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(valid, travel / gc_km, np.nan)
    flat = ratio[np.isfinite(ratio)]

    frac = {f"ge_{t}": float((flat >= t).mean()) for t in (1.1, 1.3, 1.5, 2.0, 3.0)}
    report["detour_ratio"] = {"n_labelled_pairs": int(flat.size),
                              "quantiles": quant(flat), "fractions": frac,
                              "mean": float(flat.mean())}

    print(f"\n[1] detour ratio over {flat.size:,} labelled pairs")
    print(f"    quantiles {({k: round(v, 3) for k, v in quant(flat).items()})}")
    print(f"    fraction >=1.3: {frac['ge_1.3']:.1%}   >=1.5: {frac['ge_1.5']:.1%}"
          f"   >=2.0: {frac['ge_2.0']:.1%}")

    by_stratum = {}
    for s in np.unique(stratum):
        m = ratio[stratum == s]
        m = m[np.isfinite(m)]
        by_stratum[int(s)] = {"n": int(m.size), "mean": float(m.mean()),
                              "frac_ge_1.3": float((m >= 1.3).mean())}
    report["detour_ratio"]["by_stratum"] = by_stratum
    print(f"    by density stratum: "
          + "  ".join(f"{s}:{v['frac_ge_1.3']:.1%}" for s, v in by_stratum.items()))

    # ---------------------------------------------------------------
    # 2. per-pair label variance  (the §10 defence is empirical, not guaranteed)
    # ---------------------------------------------------------------
    pair_vals: dict[tuple[int, int], list[float]] = defaultdict(list)
    for e in range(E):
        n = int(data["n"][e])
        s_local = int(source_pos[e])
        s_id = int(city_ids[e, s_local])
        for t in range(n):
            if not valid[e, t]:
                continue
            t_id = int(city_ids[e, t])
            key = (s_id, t_id) if s_id < t_id else (t_id, s_id)
            pair_vals[key].append(float(log_dist[e, t]))

    counts = np.array([len(v) for v in pair_vals.values()])
    repeated = {k: v for k, v in pair_vals.items() if len(v) > 1}
    stds = np.array([float(np.std(v)) for v in repeated.values()]) if repeated \
        else np.array([])

    report["pair_variance"] = {
        "n_distinct_pairs": int(len(pair_vals)),
        "n_repeated_pairs": int(len(repeated)),
        "repeat_fraction": float(len(repeated) / max(1, len(pair_vals))),
        "observations_per_pair": quant(counts.astype(float)),
        "within_pair_log_std": quant(stds) if stds.size else {},
        "median_within_pair_std": float(np.median(stds)) if stds.size else 0.0,
        "mean_obs_per_pair": float(counts.mean()),
    }
    print(f"\n[2] per-pair label variance")
    print(f"    {len(pair_vals):,} distinct pairs, {len(repeated):,} seen >1 time "
          f"({len(repeated) / max(1, len(pair_vals)):.1%})")
    if stds.size:
        print(f"    within-pair std of log-distance: "
              f"median {np.median(stds):.4f}, p90 {np.quantile(stds, 0.9):.4f}")
        print(f"    (in km terms, a std of {np.median(stds):.3f} log units is a "
              f"~{(np.exp(np.median(stds)) - 1) * 100:.1f}% spread)")

    # ---------------------------------------------------------------
    # 3. set-blind oracle, computed directly from the shards (§5.2)
    # ---------------------------------------------------------------
    pair_mean = {k: float(np.mean(v)) for k, v in pair_vals.items()}
    global_mean = float(np.mean([x for v in pair_vals.values() for x in v]))

    se_oracle, se_global, se_hav, n_obs = 0.0, 0.0, 0.0, 0
    # haversine baseline needs a global log-scale fit: predict log(gc) + offset
    offs = []
    for e in range(E):
        n = int(data["n"][e])
        m = valid[e, :n]
        if m.any():
            offs.append(np.mean(log_dist[e, :n][m] - np.log(gc_km[e, :n][m])))
    hav_offset = float(np.mean(offs))

    for e in range(E):
        n = int(data["n"][e])
        s_id = int(city_ids[e, int(source_pos[e])])
        for t in range(n):
            if not valid[e, t]:
                continue
            y = float(log_dist[e, t])
            t_id = int(city_ids[e, t])
            key = (s_id, t_id) if s_id < t_id else (t_id, s_id)
            se_oracle += (y - pair_mean[key]) ** 2
            se_global += (y - global_mean) ** 2
            se_hav += (y - (np.log(gc_km[e, t]) + hav_offset)) ** 2
            n_obs += 1

    mse_oracle = se_oracle / n_obs
    mse_global = se_global / n_obs
    mse_hav = se_hav / n_obs
    report["oracle"] = {
        "set_blind_oracle_mse_log": mse_oracle,
        "global_mean_mse_log": mse_global,
        "haversine_mse_log": mse_hav,
        "haversine_log_offset": hav_offset,
        "oracle_r2_vs_global": 1 - mse_oracle / mse_global,
        "note": "in-sample oracle: a lower bound on its true error, so the model's "
                "target to beat is if anything slightly harder than this",
    }
    print(f"\n[3] set-blind oracle (in-sample, on log distance)")
    print(f"    oracle MSE      {mse_oracle:.5f}")
    print(f"    haversine MSE   {mse_hav:.5f}")
    print(f"    global-mean MSE {mse_global:.5f}")
    print(f"    -> the model must beat {mse_oracle:.5f} to have used set membership")

    # ---------------------------------------------------------------
    # 4. corpus shape
    # ---------------------------------------------------------------
    report["corpus"] = {
        "set_size": quant(data["n"].astype(float)),
        "window_radius_km": quant(data["window_radius_km"].astype(float)),
        "median_nn_km": quant(data["median_nn_km"].astype(float)),
        "labelled_per_example": float(valid.sum(axis=1).mean()),
        "reach_fraction": float((valid.sum(axis=1) / (data["n"] - 1)).mean()),
        "stratum_counts": {int(s): int((stratum == s).sum())
                           for s in np.unique(stratum)},
    }
    print(f"\n[4] corpus shape")
    print(f"    set size median {np.median(data['n']):.0f}, "
          f"labelled destinations/example {valid.sum(axis=1).mean():.1f}")
    print(f"    reach fraction  {report['corpus']['reach_fraction']:.1%}")
    print(f"    strata          {report['corpus']['stratum_counts']}")

    # ---------------------------------------------------------------
    # 5. unreachable positions -- the §7.1 exclusion budget
    # ---------------------------------------------------------------
    # These slots carry no label and no gradient, but the readout head still emits a
    # value at them. Any reconstruction that reads the head everywhere is fed this
    # fraction of invented entries, so the number has to be known before §7.1 runs and
    # reported alongside every reconstruction result (see src/swm/recover.py).
    real = city_ids >= 0
    src_m = np.zeros_like(real)
    src_m[np.arange(E), source_pos.astype(np.int64)] = True
    dest = real & ~src_m
    unreach = dest & ~valid
    comp_kept = valid.sum(axis=1) / np.maximum(1, dest.sum(axis=1))
    report["unreachable"] = {
        "n_destination_slots": int(dest.sum()),
        "n_unreachable": int(unreach.sum()),
        "unreachable_frac": float(unreach.sum() / max(1, dest.sum())),
        "examples_with_any_unreachable": float(unreach.any(axis=1).mean()),
        "component_strategy_kept_frac_mean": float(comp_kept.mean()),
        "note": "under recover.py's default strategy='component' the reconstruction "
                "keeps the source's connected component, so kept_frac is the share of "
                "destinations that survive; the rest have no distance to embed",
    }
    print(f"\n[5] unreachable positions (§7.1 exclusion budget)")
    print(f"    {unreach.sum():,} of {dest.sum():,} destination slots unreachable "
          f"({unreach.sum() / max(1, dest.sum()):.1%})")
    print(f"    {unreach.any(axis=1).mean():.1%} of examples contain at least one")
    print(f"    source-component reconstruction retains "
          f"{comp_kept.mean():.1%} of destinations on average")

    # ---------------------------------------------------------------
    # 6. the gate
    # ---------------------------------------------------------------
    checks = {
        "detour_mass": (frac["ge_1.3"] >= G2_MIN_DETOUR_FRAC,
                        f"{frac['ge_1.3']:.1%} of pairs detour >=1.3x "
                        f"(need >={G2_MIN_DETOUR_FRAC:.0%})"),
        "pair_repetition": (report["pair_variance"]["repeat_fraction"] >= G2_MIN_REPEAT_FRAC,
                            f"{report['pair_variance']['repeat_fraction']:.1%} of pairs "
                            f"recur (need >={G2_MIN_REPEAT_FRAC:.0%})"),
        "obs_per_pair": (report["pair_variance"]["mean_obs_per_pair"] >= G2_MIN_OBS_PER_PAIR,
                        f"{report['pair_variance']['mean_obs_per_pair']:.1f} observations "
                        f"per co-occurring pair (need >={G2_MIN_OBS_PER_PAIR}; §3.6 "
                        f"recommends ~10). Too low => the vocabulary is too large for "
                        f"the corpus size; add examples or shrink V."),
        "label_variance": (report["pair_variance"]["median_within_pair_std"] >= G2_MIN_MEDIAN_STD,
                           f"median within-pair std "
                           f"{report['pair_variance']['median_within_pair_std']:.4f} "
                           f"(need >={G2_MIN_MEDIAN_STD})"),
    }
    passed = all(ok for ok, _ in checks.values())
    report["gate_g2"] = {"passed": passed,
                         "checks": {k: {"passed": ok, "detail": d}
                                    for k, (ok, d) in checks.items()}}

    print(f"\n{'=' * 68}")
    print(f"GATE G2: {'PASS' if passed else 'FAIL'}")
    for k, (ok, detail) in checks.items():
        print(f"  [{'ok' if ok else '!!'}] {k:16s} {detail}")
    if not passed:
        print("\n  Remedy per §3.4: sparser subsets (larger windows, smaller n) raise")
        print("  label variance; a smaller W or wider windows raise detour mass.")
        print("  Do not train on a corpus that fails this gate.")
    print("=" * 68)

    (out_dir / "diagnostics.json").write_text(json.dumps(report, indent=2, default=float))
    print(f"\nwrote {out_dir / 'diagnostics.json'}")

    if not args.no_plots:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            fig, ax = plt.subplots(1, 3, figsize=(15, 4))
            ax[0].hist(np.clip(flat, 1.0, 4.0), bins=80, color="#4a7ebb")
            ax[0].axvline(1.3, color="crimson", ls="--", label="tau=1.3")
            ax[0].set_xlabel("detour ratio (travel / straight-line)")
            ax[0].set_ylabel("labelled pairs")
            ax[0].set_title("Detour-ratio distribution")
            ax[0].legend()

            if stds.size:
                ax[1].hist(stds, bins=80, color="#4a7ebb")
                ax[1].set_xlabel("within-pair std of log distance")
                ax[1].set_title("Per-pair label variance")
            ax[2].hist(data["n"], bins=range(int(data["n"].min()),
                                             int(data["n"].max()) + 2),
                       color="#4a7ebb")
            ax[2].set_xlabel("set size n")
            ax[2].set_title("Corpus set sizes")
            fig.tight_layout()
            fig.savefig(out_dir / "diagnostics.png", dpi=130)
            print(f"wrote {out_dir / 'diagnostics.png'}")
        except Exception as e:  # noqa: BLE001
            print(f"(plots skipped: {type(e).__name__}: {e})")

    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
