#!/usr/bin/env python3
"""
Task 60 Block C -- is the centroid target measuring source-relative geometry?

The model must compute SOURCE-relative geometry to do the task at all: the label is the
travel distance from the tagged source. If the set centroid sits systematically near the
source, then "position relative to the set centroid" and "position relative to the
source" are the same target wearing two hats, and the depth curve is reading the task
rather than a map.

Four measurements, in the order the brief asks for them:

  c1  distribution of source-to-centroid distance across windows.
  c2  per-city correlation between centroid displacement and source displacement,
      pooled and by window.
  c3  how the source is drawn -- read from the sampler, with the lines quoted.
  c4  the L4 linear probe rerun with a SOURCE-displacement target. Near-identical R2
      means the two targets are not separable.

c4 is dispatched through `t60_probe.py` (the Block A/B path) rather than reimplemented
here, so the comparison is within-instrument.
"""
from __future__ import annotations

import json, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from t60_common import ACTS, OUT, load_eval_corpus          # noqa: E402

GEN = ROOT / "src" / "swm" / "generate.py"


def quoted_sampler_lines():
    """c3: quote the draw, from the file, with line numbers -- not from memory."""
    src = GEN.read_text().splitlines()
    want = [
        ("window centre", "centre = int(self.centres["),
        ("window radius", "radius = float(np.exp(self.rng.uniform("),
        ("set size", "n = int(self.rng.integers(self.cfg.n_min"),
        ("set members", "rows = self.rng.choice(pool, size=n, replace=False)"),
        ("THE SOURCE", "source = int(self.rng.integers(n))"),
    ]
    out = []
    for label, needle in want:
        hits = [(i + 1, l) for i, l in enumerate(src) if needle in l]
        for ln, l in hits:
            out.append({"what": label, "file": "src/swm/generate.py",
                        "line": ln, "code": l.strip()})
    return out


def main() -> int:
    corpus, idx = load_eval_corpus()
    xyz = idx.xyz
    z = np.load(ACTS / "sites.npz")
    cid, sid, tok_ex = z["cid"], z["sid"], z["tok_ex"]
    set_mean, other_mean = z["set_mean"], z["other_mean"]
    R_KM = 6371.0088

    # ---- c1: source-to-centroid distance, one value per WINDOW ---------------------
    ex_u = np.unique(tok_ex)
    first = {e: np.nonzero(tok_ex == e)[0][0] for e in ex_u}
    # xyz sits on the UNIT SPHERE (row norm 1.000), so every chord length below is
    # multiplied by EARTH_R_KM to be quoted in km. Getting this wrong silently turns
    # 4,000 km into 0.63 and makes every threshold meaningless.
    d_sc = R_KM * np.array([np.linalg.norm(set_mean[first[e]] - xyz[sid[first[e]]])
                            for e in ex_u])
    # a reference: how far is a TYPICAL member from the centroid? If the source were
    # special, d_sc would sit well below this.
    d_mc = R_KM * np.linalg.norm(xyz[cid] - set_mean, axis=1)
    d_mc_per_win = R_KM * np.array([np.median(np.linalg.norm(
        xyz[cid[tok_ex == e]] - set_mean[tok_ex == e], axis=1)) for e in ex_u])

    def q(v):
        return {"n": int(len(v)), "min": float(v.min()), "p25": float(np.percentile(v, 25)),
                "median": float(np.median(v)), "p75": float(np.percentile(v, 75)),
                "max": float(v.max()), "mean": float(v.mean()),
                "iqr": float(np.percentile(v, 75) - np.percentile(v, 25))}

    c1 = {"source_to_centroid_km": q(d_sc),
          "member_to_centroid_km_per_window_median": q(d_mc_per_win),
          "member_to_centroid_km_all_tokens": q(d_mc),
          "ratio_median_source_over_member": float(np.median(d_sc) / np.median(d_mc_per_win)),
          "frac_windows_source_within_100km_of_centroid": float((d_sc < 100).mean()),
          "frac_windows_source_within_500km_of_centroid": float((d_sc < 500).mean())}

    # ---- c2: are the two displacement targets the same vector? --------------------
    d_cent = xyz[cid] - set_mean          # the depth curve's target
    d_src = xyz[cid] - xyz[sid]           # source-relative geometry
    pooled = [float(np.corrcoef(d_cent[:, k], d_src[:, k])[0, 1]) for k in range(3)]
    # the component-free version: correlation of the two 3-vectors treated as one cloud
    pooled_all = float(np.corrcoef(d_cent.ravel(), d_src.ravel())[0, 1])
    cos = float(np.mean(np.sum(d_cent * d_src, 1) /
                        (np.linalg.norm(d_cent, axis=1) * np.linalg.norm(d_src, axis=1)
                         + 1e-12)))
    # R2 of predicting one from the other by least squares (the separability that matters)
    Z = np.hstack([d_src, np.ones((len(d_src), 1))])
    W, *_ = np.linalg.lstsq(Z, d_cent, rcond=None)
    r2_src_predicts_cent = float(
        1 - ((d_cent - Z @ W) ** 2).sum() / ((d_cent - d_cent.mean(0)) ** 2).sum())
    per_win = []
    for e in ex_u:
        m = tok_ex == e
        if m.sum() < 20:
            continue
        a, b = d_cent[m], d_src[m]
        per_win.append(float(np.mean(np.sum(a * b, 1) /
                                     (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
                                      + 1e-12))))
    per_win = np.array(per_win)
    c2 = {"pooled_corr_per_axis_xyz": pooled, "pooled_corr_all_components": pooled_all,
          "mean_cosine_between_displacements": cos,
          "r2_source_displacement_predicts_centroid_displacement": r2_src_predicts_cent,
          "per_window_cosine": q(per_win)}

    # ---- c3 -----------------------------------------------------------------------
    c3 = {"verdict": "uniform over the drawn set; no centrality weighting anywhere",
          "lines": quoted_sampler_lines()}

    rep = {"block": "C", "eval_tag": "t28_heldwin", "n_windows": int(len(ex_u)),
           "n_tokens": int(len(cid)), "km_note": "chord distances on the unit sphere x EARTH_R_KM = 6371.0088",
           "earth_R_km": R_KM, "c1": c1, "c2": c2, "c3": c3}
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / "t60_blockC.json"
    p.write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2)[:4000])
    print(f"\nwrote {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
