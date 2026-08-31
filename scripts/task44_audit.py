#!/usr/bin/env python3
"""
Task 44 -- the single-seed audit.

Seed variance in this project exceeds several effects reported in it. The probe gap has
sd 0.1411 at d_embed 16 (§30c); task accuracy has sd 0.0287 at d16 and 0.0033 at d64
(§30e); `big`'s two seeds span 3.4 points (§28h). A gap-closing trend spanning 0.113 was
already retracted on exactly these grounds (§30c). This enumerates what else is exposed.

The rule applied: a reported difference smaller than the relevant seed sd is restated as
a non-difference, not left standing with a caveat. Where three seeds exist the sd is that
configuration's own; where they do not, the most similar configuration's sd is used and
the substitution is named, per §30c's convention.

  python3 scripts/task44_audit.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from swm.locks import single_writer, write_json_guarded          # noqa: E402

RUNS = ROOT / "runs"

# Configurations to inventory: label -> (run tag, arch, body description)
CONFIGS = {
    "d16 transformer 128x6":  ("t39_d16", "transformer"),
    "d32 transformer 128x6":  ("t39_d32", "transformer"),
    "d64 transformer 128x6":  ("t39_d64", "transformer"),
    "d128 transformer 128x6": ("t39_d128", "transformer"),
    "big transformer 256x8":  ("t28", "transformer"),
    "d16 null (pair MLP)":    ("t39_d16", "pairmlp"),
    "d32 null (pair MLP)":    ("t39_d32", "pairmlp"),
    "d64 null (pair MLP)":    ("t39_d64", "pairmlp"),
    "d128 null (pair MLP)":   ("t39_d128", "pairmlp"),
    "t43 skeleton_route d64": ("t43sk", "transformer"),
    "t43 direct d64":         ("t43dr", "transformer"),
}

# Claims currently resting on one seed, or on a difference near the seed spread.
# `effect_pp` is the difference the claim asserts, in accuracy points.
CLAIMS = [
    {"id": "29c-big-vs-d64",
     "claim": "§29c: `big` (256x8) beats the sweep's d64 (128x6) by +3.3 points, "
              "'+3.3 points for 5.3x the body'.",
     "a": "big transformer 256x8", "b": "d64 transformer 128x6",
     "effect_pp": 3.3, "load_bearing": 1,
     "why": "It is the body-size result the capacity section turns on, and it is "
            "quoted as an efficiency ordering against the d16->d64 step."},
    {"id": "29a-null-flat",
     "claim": "§29a: the null is flat in d_embed -- 0.4993-0.5084 across four widths, "
              "'a range of 0.9 points'.",
     "a": "d128 null (pair MLP)", "b": "d32 null (pair MLP)",
     "effect_pp": 0.9, "load_bearing": 2,
     "why": "One seed per width. Flatness is the premise for attributing the whole "
            "transformer margin to set use rather than to per-city capacity."},
    {"id": "29c-d64-vs-d128",
     "claim": "§29b: '+0.4 (64->128) is not readable at one seed each' -- now three "
              "seeds exist at both widths.",
     "a": "d128 transformer 128x6", "b": "d64 transformer 128x6",
     "effect_pp": 0.4, "load_bearing": 3,
     "why": "Explicitly flagged as unresolved when written; the seeds to resolve it "
            "have since been run."},
    {"id": "29c-d16-vs-d64",
     "claim": "§29b: '+7.0 (16->64) is real -- far outside the spread.'",
     "a": "d64 transformer 128x6", "b": "d16 transformer 128x6",
     "effect_pp": 7.0, "load_bearing": 4,
     "why": "Checked as a positive control: an audit that cannot confirm a real "
            "effect is not measuring anything."},
]


def probe_gaps(path: Path, fallback_sd: float) -> dict:
    """
    §29e reading 1 -- "the null's table stays the more MLP-decodable one at every width"
    -- audited against the seeds that exist.

    The transformer has three seeds at d16 and one at every other width; the null has one
    seed everywhere. So each width is a comparison of two means, at least one of which is
    a single draw, against a probe-gap sd of 0.1411 (§30c). The direction is what the
    section actually establishes; the magnitudes are not.
    """
    if not path.exists():
        return {}
    w = json.loads(path.read_text())["widths"]
    out = {}
    for k in sorted(w, key=int):
        e = w[k]
        tg = [v["probes"]["random_cities"]["gap"]
              for v in e.get("transformer_seeds", {}).values() if "probes" in v]
        nl = e.get("null") or {}
        ng = nl.get("probes", {}).get("random_cities", {}).get("gap")
        if not tg or ng is None:
            continue
        n_t = len(tg)
        sd_t = float(np.std(tg, ddof=1)) if n_t > 2 else fallback_sd
        se = float(np.sqrt(sd_t**2 / n_t + fallback_sd**2 / 1))
        diff = ng - float(np.mean(tg))
        out[f"d{k}"] = {
            "transformer_gaps": [round(x, 4) for x in tg],
            "transformer_n_seeds": n_t,
            "transformer_mean": float(np.mean(tg)),
            "null_gap": ng, "null_n_seeds": 1,
            "null_minus_transformer": diff,
            "se_of_diff": se, "sigma": abs(diff) / se if se else float("inf"),
            "direction_favours_null": bool(diff > 0),
            "verdict": ("SURVIVES" if abs(diff) / se >= 3 else
                        "MARGINAL" if abs(diff) / se >= 2 else "NON-DIFFERENCE"),
        }
    return out


def collect(tag: str, arch: str, seeds=range(6)) -> dict:
    out = {}
    for s in seeds:
        p = RUNS / f"{tag}_{arch}_seed{s}" / "summary.json"
        if not p.exists():
            continue
        try:
            j = json.loads(p.read_text())
        except Exception:
            continue
        if "seenwin" not in j:
            continue
        out[s] = {"seen": j["seenwin"]["adversarial_triplet_acc"],
                  "held": j["heldwin"]["adversarial_triplet_acc"],
                  "steps": j.get("steps")}
    return out


def stats(d: dict, key="seen") -> dict:
    v = [x[key] for x in d.values()]
    return {"n_seeds": len(v), "seeds": sorted(d),
            "values": [round(z, 4) for z in v],
            "mean": float(np.mean(v)) if v else float("nan"),
            "sd": float(np.std(v, ddof=1)) if len(v) > 1 else float("nan"),
            "range_pp": (100 * (max(v) - min(v))) if len(v) > 1 else float("nan")}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=str(RUNS/"aug28"/"t44_audit.json"))
    p.add_argument("--fallback-probe-sd", type=float, default=0.1411,
                   help="probe-gap seed sd from §30c's three d16 seeds, used for any "
                        "arm with fewer than three of its own")
    p.add_argument("--fallback-sd", type=float, default=0.0287,
                   help="seed sd to use where a configuration has fewer than 3 seeds; "
                        "default is §30e's d_embed 16 value, the most conservative "
                        "measured on this operating point")
    a = p.parse_args(argv)

    with single_writer(a.out):
        inv = {}
        for label, (tag, arch) in CONFIGS.items():
            d = collect(tag, arch)
            inv[label] = {"tag": tag, "arch": arch,
                          "seenwin": stats(d, "seen"), "heldwin": stats(d, "held")}
        print(f"{'configuration':26s} {'seeds':>5s} {'mean':>7s} {'sd':>8s} {'range pp':>9s}")
        for label, v in inv.items():
            s = v["seenwin"]
            print(f"{label:26s} {s['n_seeds']:5d} {s['mean']:7.4f} "
                  f"{s['sd']:8.4f} {s['range_pp']:9.2f}"
                  if s["n_seeds"] else f"{label:26s}     - (no runs)")

        verdicts = []
        for c in CLAIMS:
            sa, sb = inv.get(c["a"], {}).get("seenwin"), inv.get(c["b"], {}).get("seenwin")
            if not sa or not sb or not sa["n_seeds"] or not sb["n_seeds"]:
                verdicts.append({**c, "verdict": "UNRESOLVED", "why_verdict":
                                 "one side has no completed runs"})
                continue
            # Pooled sd, substituting the fallback for any side with <3 seeds.
            sds, sub = [], []
            for side, st in (("a", sa), ("b", sb)):
                if st["n_seeds"] >= 3 and st["sd"] == st["sd"]:
                    sds.append(st["sd"])
                else:
                    sds.append(a.fallback_sd)
                    sub.append(side)
            pooled = float(np.sqrt(np.mean(np.square(sds))))
            diff = sa["mean"] - sb["mean"]
            # sd of the difference of two means
            se = float(np.sqrt(sds[0]**2 / max(1, sa["n_seeds"])
                               + sds[1]**2 / max(1, sb["n_seeds"])))
            sigma = abs(diff) / se if se > 0 else float("inf")
            verdicts.append({
                **c,
                "measured_diff_pp": 100 * diff,
                "pooled_seed_sd_pp": 100 * pooled,
                "se_of_diff_pp": 100 * se,
                "sigma": sigma,
                "substituted_sd_for": sub,
                "n_seeds_a": sa["n_seeds"], "n_seeds_b": sb["n_seeds"],
                "values_a": sa["values"], "values_b": sb["values"],
                "verdict": ("NON-DIFFERENCE" if sigma < 2
                            else "SURVIVES" if sigma >= 3 else "MARGINAL"),
            })

        print("\nclaims:")
        for v in verdicts:
            if "sigma" not in v:
                print(f"  [{v['verdict']:>14s}] {v['id']}  ({v['why_verdict']})")
                continue
            print(f"  [{v['verdict']:>14s}] {v['id']:20s} "
                  f"measured {v['measured_diff_pp']:+.2f} pp  "
                  f"se {v['se_of_diff_pp']:.2f} pp  {v['sigma']:.1f}sigma  "
                  f"(claimed {v['effect_pp']:+.1f})")

        pg = probe_gaps(RUNS/"aug27"/"t39_report_seeds.json", a.fallback_probe_sd)
        if pg:
            n_pos = sum(1 for v in pg.values() if v["direction_favours_null"])
            print("\nprobe gap (MLP - linear), null vs transformer, per width:")
            for k, v in pg.items():
                print(f"  [{v['verdict']:>14s}] {k:5s} null {v['null_gap']:.4f} vs "
                      f"transformer {v['transformer_mean']:.4f} "
                      f"(n={v['transformer_n_seeds']})  diff "
                      f"{v['null_minus_transformer']:+.4f}  {v['sigma']:.2f}sigma")
            print(f"  direction favours the null at {n_pos}/{len(pg)} widths "
                  f"(sign test p={0.5**len(pg):.4f} one-sided) -- the *direction* is "
                  f"what survives, not any single width")

        rep = {"inventory": inv, "claims": verdicts, "probe_gaps": pg,
               "fallback_sd": a.fallback_sd,
               "rule": "a difference under 2 sigma against the seed-to-seed standard "
                       "error is restated as a non-difference in FINDINGS.md, not left "
                       "standing with a caveat"}
        write_json_guarded(a.out, rep)
        print(f"\nwrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
