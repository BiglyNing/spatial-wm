#!/usr/bin/env python3
"""
Task 43, Stage 1 -- the memorisation accounting for variant (c).

Variant (c) supervises cross-cluster pairs with their *true full-graph* distance. That
label does not depend on which stepping stones were drawn, so it is memorisable: a
set-blind model emitting one number per pair gets it exactly right, every time. §22
showed that corpus-design changes must carry the memorisation bound as a standing column,
so the question here is not whether (c) costs anything -- it does -- but how much, and at
what mix fraction the cost is negligible.

Two separate accounts, because they answer different questions:

  corpus-wide -- if a bound is quoted over the whole training mix, the memorisable
      triples enter it directly. B(p) = (1 - p) * B0 + p, with p the share of the mix's
      triple population that a set-blind model can order from memorised labels alone.
      B0 is §5's 44.60% (whole-corpus population) and §22e's 59.49% (pairs seen in >= 10
      subsets); both are carried, per §26c's rule that no bound is quoted without its
      (triple population, recurrence threshold T).

  exam-side -- the exam is drawn from the *main* example type. Memorised cross-region
      labels reach it only through pairs the two types share. This measures that overlap
      directly: the share of main-corpus labelled pairs that meet variant (c)'s own cross
      criterion (different blocked-region fold, and more than --sep-min-km apart).

  python3 scripts/task43_memacct.py --attempts 4000
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from math import comb
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from swm.cities import CityIndex                                   # noqa: E402
from swm.generate import GenConfig, Generator, WindowScales        # noqa: E402
from swm.geo import WaterMask, WetCache                            # noqa: E402
from swm.graph import EdgeRules                                    # noqa: E402
from swm.locks import single_writer, write_json_guarded            # noqa: E402

RAW, CACHE, RUNS = ROOT/"data"/"raw", ROOT/"data"/"cache", ROOT/"runs"
SEL_CITIES = "cities_cities15000_wdedup_pop50000.parquet"
SEL_ALPHA = 19.0247

# §5 and §22e. Both are carried because they are different triple populations, not
# competing estimates of one quantity (§26c).
BOUNDS = {"sec5_whole_corpus_T1": 0.4460, "sec22e_T10_restricted": 0.5949}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cities", default=str(CACHE / SEL_CITIES))
    p.add_argument("--window-scales", default=str(RUNS/"aug21"/"win_pop50k_r3000_c4"))
    p.add_argument("--attempts", type=int, default=4000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--sep-min-km", type=float, default=3000.0)
    p.add_argument("--feasibility", default=str(RUNS/"aug28"/"t43_feasibility.json"))
    p.add_argument("--out", default=str(RUNS/"aug28"/"t43_memacct.json"))
    a = p.parse_args(argv)

    with single_writer(a.out):
        idx = CityIndex.load(Path(a.cities))
        water = WaterMask.load_or_build(RAW, CACHE, "50m")
        cache = WetCache.for_frame(CACHE/"wet_50m.sqlite", water, idx, CACHE)
        rules = EdgeRules(k=6, alpha=SEL_ALPHA, w_km=50.0, water_rule="max",
                          cap_mode="winlocal", cap_c=4, cap_f="max")
        cfg = GenConfig(n_min=250, n_max=250, pool_min=20,
                        radius_km_lo=3000.0, radius_km_hi=3000.0)
        ws = WindowScales.load(a.window_scales, 3000.0, 4)
        gen = Generator(idx, cache, rules, cfg, seed=a.seed, window_scales=ws)

        from sklearn.cluster import KMeans
        region = KMeans(n_clusters=5, n_init=10,
                        random_state=0).fit_predict(idx.xyz)

        # Which *pairs of regions* the supervision actually joins. A corpus can carry
        # plenty of cross-fold labels and still join only the fold pairs that happen to
        # share a window boundary, which registers neighbouring charts and says nothing
        # about the rest. Fifteen unordered pairs exist over five folds (ten distinct).
        from collections import Counter
        pair_counts: Counter = Counter()

        t0 = time.time()
        n_lab = n_cross = n_far = n_fold = 0
        tri_all = tri_any = tri_both = 0
        per_ex_lab, per_ex_cross, cross_gc = [], [], []
        for i in range(a.attempts):
            ex = gen.attempt()
            if ex is None:
                continue
            v = ex.valid
            ids = ex.city_ids[v]
            gc = ex.gc_km[v]
            src = int(ex.city_ids[ex.source_pos])
            fold = region[ids] != region[src]
            far = gc > a.sep_min_km
            cross = fold & far
            L, C = int(v.sum()), int(cross.sum())
            n_lab += L
            n_cross += C
            n_far += int(far.sum())
            n_fold += int(fold.sum())
            cross_gc.append(gc[cross])
            for r in region[ids][cross]:
                pair_counts[tuple(sorted((int(region[src]), int(r))))] += 1
            tri_all += comb(L, 2)
            tri_both += comb(C, 2)
            tri_any += comb(C, 2) + C * (L - C)
            per_ex_lab.append(L)
            per_ex_cross.append(C)
            if (i + 1) % 1000 == 0:
                print(f"  {i+1}/{a.attempts} attempts, {gen.stats.accepted} accepted "
                      f"({time.time()-t0:.0f}s)", flush=True)
        cache.commit()

        main_stats = {
            "attempts": gen.stats.attempted, "accepted": gen.stats.accepted,
            "acceptance": gen.stats.acceptance_rate,
            "realized_cap_km": gen.stats.realized_cap_km,
            "p95_hop_km": gen.stats.p95_hop_km,
            "labels_per_accepted_example": float(np.mean(per_ex_lab)),
            "triples_per_accepted_example": tri_all / max(1, len(per_ex_lab)),
            "cross_criterion_labels_per_example": float(np.mean(per_ex_cross)),
            "share_of_labels_meeting_cross_criterion": n_cross / max(1, n_lab),
            "share_of_triples_both_cross": tri_both / max(1, tri_all),
            "share_of_triples_any_cross": tri_any / max(1, tri_all),
            # How much cross-region supervision the MAIN corpus already carries. §30a's
            # account ("no gradient ever spans two regions") is a claim about this
            # quantity and it is measurable rather than structural: a 3,000 km-radius
            # window admits pairs up to 6,000 km apart, and the blocked-region folds are
            # continent-scale, so a window sited near a fold boundary straddles it.
            "share_of_labels_over_sep_min": n_far / max(1, n_lab),
            "share_of_labels_crossing_a_fold": n_fold / max(1, n_lab),
            "share_of_examples_with_any_cross_label": float(
                np.mean([c > 0 for c in per_ex_cross])),
            "cross_label_gc_km_p50": (float(np.percentile(np.concatenate(cross_gc), 50))
                                      if any(len(g) for g in cross_gc) else float("nan")),
            "cross_label_gc_km_p90": (float(np.percentile(np.concatenate(cross_gc), 90))
                                      if any(len(g) for g in cross_gc) else float("nan")),
            "cross_label_gc_km_max": (float(np.concatenate(cross_gc).max())
                                      if any(len(g) for g in cross_gc) else float("nan")),
        }
        print(json.dumps(main_stats, indent=2), flush=True)

        # The fold-pair distribution variant (c)'s centre rule induces, computed from
        # the frame directly rather than by sampling: for each city a, every eligible
        # partner b contributes one unit to its fold pair.
        latlon_rad = idx.latlon_rad
        lat, lon = latlon_rad[:, 0], latlon_rad[:, 1]
        aux_counts: Counter = Counter()
        for i in range(idx.n):
            dlat, dlon = lat - lat[i], lon - lon[i]
            h = np.sin(dlat/2)**2 + np.cos(lat)*np.cos(lat[i])*np.sin(dlon/2)**2
            dist = 2 * 6371.0088 * np.arcsin(np.sqrt(np.clip(h, 0, 1)))
            elig = (region != region[i]) & (dist > a.sep_min_km)
            if not elig.any():
                continue
            for r, c in zip(*np.unique(region[elig], return_counts=True)):
                aux_counts[tuple(sorted((int(region[i]), int(r))))] += int(c)

        def pair_table(counter: Counter) -> dict:
            tot = sum(counter.values()) or 1
            return {f"{i}-{j}": counter.get((i, j), 0) / tot
                    for i in range(5) for j in range(i, 5) if i != j}

        fold_pairs = {"main_corpus_share": pair_table(pair_counts),
                      "variant_c_share": pair_table(aux_counts),
                      "main_corpus_pairs_covered": sum(
                          1 for k, v in pair_counts.items() if k[0] != k[1] and v > 0),
                      "distinct_cross_fold_pairs": 10}

        feas = json.loads(Path(a.feasibility).read_text())
        c = feas["arms"]["c_direct"]
        T_main = main_stats["triples_per_accepted_example"]
        T_c = c["triples_per_accepted_example"]
        M_strict = c["memorisable_triples_strict"]
        M_cons = c["memorisable_triples_conservative"]

        def mix(f: float) -> dict:
            denom = f * T_c + (1 - f) * T_main
            row = {"mix_fraction_of_examples": f,
                   "share_of_triple_population_from_aux": f * T_c / denom}
            for tag, M in (("strict", M_strict), ("conservative", M_cons)):
                p = f * M / denom
                row[f"p_memorisable_{tag}"] = p
                for bname, b0 in BOUNDS.items():
                    row[f"bound_{tag}_{bname}"] = (1 - p) * b0 + p
                    row[f"delta_pp_{tag}_{bname}"] = 100 * p * (1 - b0)
            return row

        table = [mix(f) for f in (0.005, 0.01, 0.02, 0.05, 0.10, 0.20, 0.50)]

        def safe_f(tol_pp: float, tag: str = "conservative", b0key: str = "sec5_whole_corpus_T1") -> float:
            """Largest example-mix fraction whose bound erosion stays under `tol_pp`."""
            b0 = BOUNDS[b0key]
            lo, hi = 0.0, 1.0
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                if mix(mid)[f"delta_pp_{tag}_{b0key}"] <= tol_pp:
                    lo = mid
                else:
                    hi = mid
            return lo

        rep = {"frame": Path(a.cities).name,
               "operating_point": {"alpha": SEL_ALPHA, "k": 6, "w_km": 50.0,
                                   "n": 250, "radius_km": 3000.0,
                                   "cap_mode": "winlocal", "cap_c": 4, "cap_f": "max"},
               "bounds_used": BOUNDS,
               "cross_criterion": {"different_blocked_region_fold": True,
                                   "sep_min_km": a.sep_min_km},
               "main_corpus": main_stats,
               "fold_pair_coverage": fold_pairs,
               "variant_c": {"triples_per_accepted_example": T_c,
                             "memorisable_triples_strict": M_strict,
                             "memorisable_triples_conservative": M_cons,
                             "cross_labels_per_accepted_example":
                                 c["cross_labels_per_accepted_example"],
                             "finite_labels_per_accepted_example":
                                 c["finite_labels_per_accepted_example"]},
               "mixing_table": table,
               "safe_fraction": {
                   f"le_{tol}pp_{tag}": safe_f(tol, tag)
                   for tol in (0.25, 0.5, 1.0) for tag in ("strict", "conservative")},
               "assumption": "the adversarial-triple restriction (margin >= 0.10, "
                             "ordering contrary to great circle) is assumed to select "
                             "the same share of triples in both example types; p is "
                             "computed on the unrestricted triple population.",
               "wall_s": round(time.time() - t0, 1)}
        write_json_guarded(a.out, rep)
        print(f"\nwrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
