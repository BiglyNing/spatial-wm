#!/usr/bin/env python3
"""
Task 43, Stage 1 -- render the feasibility and memorisation artifacts as the tables
that go into FINDINGS.md.

Reads only the JSON written by `task43_crossregion.py` and `task43_memacct.py`; it
computes nothing itself, so a number appearing here appeared in an artifact first.

  python3 scripts/task43_report.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"

ORDER = ["base", "a_k12", "a_k18", "a_k24", "b_dense_corridor", "c_direct",
         "base_winf", "base_route", "a_k12_route", "a_k18_route", "a_k24_route",
         "b_route", "base_src", "c_direct_src", "base_route_src", "b_route_src"]
LABEL = {
    "base": "**base** — thin skeleton on the geodesic, k=6",
    "a_k12": "(a) k=12", "a_k18": "(a) k=18", "a_k24": "(a) k=24",
    "b_dense_corridor": "(b) dense corridor, geodesic band",
    "c_direct": "(c) direct cross-cluster supervision",
    "base_winf": "*diag:* base, water off (W=∞)",
    "base_route": "*diag:* thin skeleton on the **admissible route**",
    "a_k12_route": "*diag:* route + k=12", "a_k18_route": "*diag:* route + k=18",
    "a_k24_route": "*diag:* route + k=24",
    "b_route": "*diag:* dense corridor on the **admissible route**",
    # Source forced into a cluster: the fair per-example comparison of cross-label yield.
    "base_src": "*src:* base, source forced into a cluster",
    "c_direct_src": "*src:* (c), source forced into a cluster",
    "base_route_src": "*src:* route skeleton, source forced into a cluster",
    "b_route_src": "*src:* route corridor, source forced into a cluster",
}


def f(x, p=3, pct=False):
    if x is None or x != x:
        return "—"
    return f"{100*x:.1f}%" if pct else f"{x:.{p}f}"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--feasibility", default=str(RUNS/"aug28"/"t43_feasibility.json"))
    p.add_argument("--memacct", default=str(RUNS/"aug28"/"t43_memacct.json"))
    a = p.parse_args(argv)

    d = json.loads(Path(a.feasibility).read_text())
    arms = d["arms"]
    names = [n for n in ORDER if n in arms] + [n for n in arms if n not in ORDER]

    print(f"frame {d['frame']}, V={d['V']:,}; global proxy graph "
          f"{d['global_proxy']['n_edges']:,} edges, "
          f"{d['global_proxy']['n_components']} components, "
          f"LCC {d['global_proxy']['lcc_frac']:.1%}")
    print(f"blocked-region fold sizes {d['region_fold_sizes']}\n")

    print("### The three numbers\n")
    print("| arm | junction connectivity | cross-cluster coverage (component) | "
          "cross-cluster coverage (labelled) | acceptance | largest-component share |")
    print("|---|---|---|---|---|---|")
    for n in names:
        v = arms[n]
        print(f"| {LABEL.get(n, n)} | {f(v['junction_connectivity'], pct=True)} | "
              f"{f(v['cross_coverage_component'], pct=True)} | "
              f"{f(v['cross_coverage_labelled'], pct=True)} | "
              f"{f(v['acceptance'], pct=True)} | "
              f"{f(v['largest_component_share'], 3)} |")

    print("\n### Junction connectivity, read three ways\n")
    print("| arm | as specified (all skeleton nodes) | cluster-adjacent node only | "
          "rank-capture rate | union rescues a captured node |")
    print("|---|---|---|---|---|")
    for n in names:
        v = arms[n]
        if v["junction_nodes_total"] == 0:
            continue
        print(f"| {LABEL.get(n, n)} | {f(v['junction_connectivity'], pct=True)} | "
              f"{f(v['junction_connectivity_cluster_adjacent'], pct=True)} | "
              f"{f(v['rank_capture_rate'], pct=True)} | "
              f"{f(v['union_rescue_rate_of_captured'], pct=True)} |")

    print("\n### What the connector loses to, and what it costs\n")
    print("| arm | examples with any cross coverage | bridging edges cut by water | "
          "bridging edges cut by cap | mean n | mean skeleton nodes | "
          "cross labels / accepted example |")
    print("|---|---|---|---|---|---|---|")
    for n in names:
        v = arms[n]
        print(f"| {LABEL.get(n, n)} | "
              f"{f(v['frac_examples_any_cross_coverage'], pct=True)} | "
              f"{f(v['bridging_edges_cut_by_water'], 1)} | "
              f"{f(v['bridging_edges_cut_by_cap'], 1)} | "
              f"{f(v['mean_n'], 0)} | {f(v['mean_n_skeleton'], 1)} | "
              f"{f(v['cross_labels_per_accepted_example'], 1)} |")

    print("\n### Conditional on a land route existing between the two regions\n")
    print("| arm | share of draws with both centres in the global LCC | "
          "junction connectivity | cross coverage (component) | acceptance |")
    print("|---|---|---|---|---|")
    for n in names:
        v = arms[n]
        jl = (v["junction_connectivity_lcc_only"]
              if v["junction_nodes_total"] else float("nan"))
        print(f"| {LABEL.get(n, n)} | "
              f"{f(v['frac_both_centres_in_global_lcc'], pct=True)} | "
              f"{f(jl, pct=True)} | "
              f"{f(v['cross_coverage_component_lcc_only'], pct=True)} | "
              f"{f(v['acceptance_lcc_only'], pct=True)} |")

    mp = Path(a.memacct)
    if not mp.exists():
        print(f"\n({mp} not written yet — memorisation accounting omitted)")
        return 0
    m = json.loads(mp.read_text())
    ms = m["main_corpus"]
    print("\n### Main corpus at the operating point, for reference\n")
    print(f"- acceptance {ms['acceptance']:.2%} over {ms['attempts']:,} attempts; "
          f"realized cap {ms['realized_cap_km']:.0f} km, p95 hop "
          f"{ms['p95_hop_km']:.0f} km")
    print(f"- {ms['labels_per_accepted_example']:.1f} finite labels and "
          f"{ms['triples_per_accepted_example']:,.0f} triples per accepted example")
    print(f"- **{ms['share_of_labels_meeting_cross_criterion']:.2%} of its labelled "
          f"pairs already meet variant (c)'s cross criterion** (different "
          f"blocked-region fold and > "
          f"{m['cross_criterion']['sep_min_km']:.0f} km): "
          f"{ms['cross_criterion_labels_per_example']:.1f} per example, present in "
          f"{ms['share_of_examples_with_any_cross_label']:.1%} of accepted examples, "
          f"median separation {ms['cross_label_gc_km_p50']:.0f} km, max "
          f"{ms['cross_label_gc_km_max']:.0f} km")
    print(f"- {ms['share_of_labels_over_sep_min']:.2%} of labels exceed "
          f"{m['cross_criterion']['sep_min_km']:.0f} km regardless of fold; "
          f"{ms['share_of_labels_crossing_a_fold']:.2%} cross a fold regardless of "
          f"distance")

    # -- what the intervention is actually worth, per unit of mix ------------
    base_cross = ms["cross_criterion_labels_per_example"]
    print("\n### Cross-region supervision yield, against what the corpus already has\n")
    print(f"The main corpus already delivers **{base_cross:.1f}** cross-criterion labels "
          f"per accepted example. An auxiliary type is worth having only if it moves "
          f"that number, at a mix fraction its own memorisation cost permits.\n")
    print("| arm | cross labels / accepted example | per drawn city | "
          "max safe mix fraction | corpus cross-label yield at that fraction | uplift |")
    print("|---|---|---|---|---|---|")
    safe_c = m["safe_fraction"].get("le_0.5pp_conservative", float("nan"))
    for n in names:
        v = arms[n]
        y = v["cross_labels_per_accepted_example"]
        nn = v["mean_n"]
        # only (c) carries a memorisation cost; the geometric arms label cross pairs
        # with subset-specific Dijkstra distances and are unconstrained (§22).
        lim = safe_c if arms[n]["spec"]["variant"] == "c" else 1.0
        mixed = (1 - lim) * base_cross + lim * y
        print(f"| {LABEL.get(n, n)} | {f(y, 1)} | {f(y / nn, 3) if nn else '—'} | "
              f"{'≤ ' + format(lim, '.2%') if lim < 1 else 'unconstrained'} | "
              f"{f(mixed, 1)} | {f(mixed / base_cross - 1, pct=True)} |")
    print("\n_The geometric arms are shown at a full mix only to price the ceiling; the "
          "figure to read is the per-drawn-city column, which is the yield per unit of "
          "training compute._")

    print("\n### Variant (c): what fraction of the mix is safe\n")
    vc = m["variant_c"]
    print(f"Each accepted (c) example carries {vc['cross_labels_per_accepted_example']:.1f} "
          f"memorisable cross labels against "
          f"{vc['finite_labels_per_accepted_example']:.1f} finite labels total, "
          f"contributing {vc['memorisable_triples_strict']:,.0f} triples orderable from "
          f"memorised labels alone ({vc['memorisable_triples_conservative']:,.0f} if a "
          f"triple with one memorised label counts) out of "
          f"{vc['triples_per_accepted_example']:,.0f}.\n")
    print("| (c) share of examples | share of triple population from (c) | "
          "p memorisable (strict) | p memorisable (conservative) | "
          "bound vs §5 44.60% | bound vs §22e 59.49% |")
    print("|---|---|---|---|---|---|")
    for r in m["mixing_table"]:
        print(f"| {r['mix_fraction_of_examples']:.1%} | "
              f"{r['share_of_triple_population_from_aux']:.1%} | "
              f"{r['p_memorisable_strict']:.4f} | "
              f"{r['p_memorisable_conservative']:.4f} | "
              f"{r['bound_conservative_sec5_whole_corpus_T1']:.4f} "
              f"(+{r['delta_pp_conservative_sec5_whole_corpus_T1']:.2f} pp) | "
              f"{r['bound_conservative_sec22e_T10_restricted']:.4f} "
              f"(+{r['delta_pp_conservative_sec22e_T10_restricted']:.2f} pp) |")
    print("\nLargest safe example-mix fraction, conservative accounting, against §5's "
          "44.60%:")
    for tol in (0.25, 0.5, 1.0):
        k = f"le_{tol}pp_conservative"
        if k in m["safe_fraction"]:
            print(f"- erosion ≤ {tol} pp → **{m['safe_fraction'][k]:.2%}** of examples")
    print(f"\n_{m['assumption']}_")
    return 0


if __name__ == "__main__":
    sys.exit(main())
