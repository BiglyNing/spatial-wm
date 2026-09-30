#!/usr/bin/env python3
"""
Task 60 Blocks A & B -- fit the depth-curve probes for ONE subject, all sites, both
readers, with a city-level bootstrap CI and the train fit reported in every cell.

THE STANDING REQUIREMENTS, implemented rather than promised:
  * test R2 with a CITY-LEVEL bootstrap CI  -- cities, not tokens, are the unit of
    independence here (one city contributes many tokens), so a token bootstrap would be
    anticonservative by roughly the tokens-per-city factor.
  * train R2 reported in EVERY cell and range-asserted. §13/§55h: a test null with a
    failed train fit is VOID, not a null. Cells below TRAIN_FLOOR are marked VOID.
  * N_fit / N_eval in tokens AND cities.
  * matched budget: any site wider than 128 is PCA'd to 128, the PCA fitted on FIT
    tokens only (§11a's width confound, and no eval leakage).

The set-composition reference is a subject here too (`set_centroid`), whose only feature
is the true mean position of the OTHER set members -- no model of any kind. Scored
against BOTH targets through this same path, it is the §11 leakage pair: 0.944 against
absolute position, 0.082 against the centroid-subtracted one, at the old corpus.

    python3 scripts/t60_probe.py --subject model_seed0
"""
from __future__ import annotations

import argparse, json, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from t60_common import ACTS, OUT, SUBJECTS, site_names, sha16      # noqa: E402
from swm.probes import _fit_model, _r2, city_folds                 # noqa: E402

TRAIN_FLOOR = 0.05        # §55h's VOID rule
MAX_WIDTH = 128           # the transformer's d_model -- the matched budget
TARGETS = ("pos_vs_setmean", "position_xyz")


def bootstrap_city_r2(y, pred, cities, n_boot, rng):
    """Resample EVAL CITIES with replacement; recompute R2 over their tokens."""
    uniq = np.unique(cities)
    by = {c: np.nonzero(cities == c)[0] for c in uniq}
    out = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.choice(uniq, len(uniq), replace=True)
        ii = np.concatenate([by[c] for c in pick])
        out[b] = _r2(y[ii], pred[ii])
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--subject", required=True)
    p.add_argument("--folds", type=int, default=3)
    p.add_argument("--fit-tokens", type=int, default=20_000)
    p.add_argument("--eval-tokens", type=int, default=10_000)
    p.add_argument("--n-boot", type=int, default=300)
    p.add_argument("--readers", default="linear,mlp")
    p.add_argument("--targets", default=",".join(TARGETS))
    p.add_argument("--out", default=None)
    a = p.parse_args(argv)

    z = np.load(ACTS / "sites.npz")
    cid, sid = z["cid"], z["sid"]
    Y = {t: z[f"y_{t}"] for t in a.targets.split(",")}

    if a.subject == "set_centroid":
        A = [z["other_mean"]]
        meta = {"subject": "set_centroid", "kind": "reference", "block": "A",
                "role": "set-composition-only reference (no model)",
                "checkpoint": "none - true mean position of the OTHER set members",
                "sites": ["other_set_mean"], "widths": [3]}
    elif a.subject in ("city_identity", "city_plus_source"):
        # THE IDENTITY-LEAKAGE REFERENCE, added after Block A's first cells showed the
        # pair-MLP's INPUT site -- literally [e_source ; e_dest], a pure function of the
        # two city identities with no set information at all -- reading +0.950 on the
        # centroid-subtracted target where the old corpus read 0.341.
        #
        # Centroid subtraction removes leakage FROM SET COMPOSITION. It does NOT remove
        # the fact that E[set centroid | city] is itself a smooth function of the city's
        # position: a city is only ever drawn into windows whose centres lie within the
        # window radius of it. A probe fitted on held-out cities cannot memorise a city's
        # own centroid, but it CAN learn that smooth function and generalise it. Whatever
        # this reference scores is obtainable from CITY IDENTITY ALONE, with no model, no
        # attention, and no in-context assembly of any kind -- so it is a floor under
        # every cell in the depth curve, exactly as the set-composition reference is.
        import sys as _s
        _s.path.insert(0, str(ROOT / "src"))
        from t60_common import load_eval_corpus
        _, _idx = load_eval_corpus()
        _xyz = _idx.xyz
        if a.subject == "city_identity":
            A = [_xyz[cid]]
            sites_, widths_ = ["true_xyz(token city)"], [3]
            role_ = "city-identity-only reference (no model, no set)"
        else:
            A = [np.hstack([_xyz[cid], _xyz[sid]])]
            sites_, widths_ = ["true_xyz(token city | source city)"], [6]
            role_ = "city+source-identity reference (no model, no set)"
        meta = {"subject": a.subject, "kind": "reference", "block": "A", "role": role_,
                "checkpoint": "none - TRUE coordinates, the upper bound on any "
                              "representation that is a pure function of city identity",
                "sites": sites_, "widths": widths_}
    else:
        zz = np.load(ACTS / f"{a.subject}.npz", allow_pickle=True)
        if str(zz["site_sha"]) != str(z["site_sha"]):
            raise SystemExit("site sha mismatch -- refusing to score")
        A = [zz[f"s{i}"] for i in range(int(zz["n_sites"]))]
        meta = json.loads(str(zz["meta"]))

    names = meta["sites"]
    n_cities = int(cid.max()) + 1
    folds = city_folds(n_cities, a.folds, seed=0)
    rng = np.random.default_rng(0)
    outp = Path(a.out) if a.out else (OUT / "t60_cells" / f"{a.subject}.jsonl")
    outp.parent.mkdir(parents=True, exist_ok=True)
    fh = outp.open("w")
    t0 = time.time()

    for li, X0 in enumerate(A):
        for tname, Yt in Y.items():
            for reader in a.readers.split(","):
                cells = []
                for fi_, (fit_c, ev_c) in enumerate(folds):
                    fmask = np.isin(cid, fit_c)
                    fi = np.nonzero(fmask)[0]
                    ei = np.nonzero(~fmask)[0]
                    if len(fi) < 500 or len(ei) < 200:
                        continue
                    fi = rng.choice(fi, min(a.fit_tokens, len(fi)), replace=False)
                    ei = rng.choice(ei, min(a.eval_tokens, len(ei)), replace=False)
                    Xf, Xe = X0[fi], X0[ei]
                    npc = 0
                    if Xf.shape[1] > MAX_WIDTH:          # matched budget, §11a
                        from sklearn.decomposition import PCA
                        pca = PCA(n_components=MAX_WIDTH, random_state=0).fit(Xf)
                        Xf, Xe, npc = pca.transform(Xf), pca.transform(Xe), MAX_WIDTH
                    sc, m = _fit_model(Xf, Yt[fi], "regression", reader, 0)
                    pr_f = m.predict(sc.transform(Xf))
                    pr_e = m.predict(sc.transform(Xe))
                    if pr_f.ndim == 1:
                        pr_f, pr_e = pr_f[:, None], pr_e[:, None]
                    cells.append({
                        "fold": fi_,
                        "train_r2": float(_r2(Yt[fi], pr_f)),
                        "test_r2": float(_r2(Yt[ei], pr_e)),
                        "n_fit": int(len(fi)), "n_eval": int(len(ei)),
                        "n_fit_cities": int(len(np.unique(cid[fi]))),
                        "n_eval_cities": int(len(np.unique(cid[ei]))),
                        "pca_dims": npc,
                        "boot": bootstrap_city_r2(Yt[ei], pr_e, cid[ei], a.n_boot,
                                                  np.random.default_rng(1000 + fi_)),
                    })
                if not cells:
                    continue
                bmean = np.mean([c["boot"] for c in cells], axis=0)
                tr = float(np.mean([c["train_r2"] for c in cells]))
                rec = {
                    "subject": a.subject, "block": meta["block"], "role": meta["role"],
                    "checkpoint": meta["checkpoint"],
                    "trained_on": meta.get("trained_on", "n/a"),
                    "evaluated_on": meta.get("evaluated_on", "n/a"),
                    "site_i": li, "site": names[li], "width": int(A[li].shape[1]),
                    "pca_dims": cells[0]["pca_dims"], "target": tname, "reader": reader,
                    "test_r2": float(np.mean([c["test_r2"] for c in cells])),
                    "test_r2_fold_sd": float(np.std([c["test_r2"] for c in cells])),
                    "ci_lo": float(np.percentile(bmean, 2.5)),
                    "ci_hi": float(np.percentile(bmean, 97.5)),
                    "train_r2": tr,
                    "train_r2_min": float(np.min([c["train_r2"] for c in cells])),
                    "n_fit": int(np.mean([c["n_fit"] for c in cells])),
                    "n_eval": int(np.mean([c["n_eval"] for c in cells])),
                    "n_fit_cities": int(np.mean([c["n_fit_cities"] for c in cells])),
                    "n_eval_cities": int(np.mean([c["n_eval_cities"] for c in cells])),
                    "n_folds": len(cells), "n_boot": a.n_boot,
                    "void": bool(tr < TRAIN_FLOOR),
                }
                # range assertion: a fit cannot explain more than all the variance
                assert np.isfinite(tr) and tr <= 1.0 + 1e-6, f"train_r2 out of range {tr}"
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
                print(f"  {a.subject:16s} {names[li]:20s} {tname:15s} {reader:6s} "
                      f"test {rec['test_r2']:+.3f} [{rec['ci_lo']:+.3f},{rec['ci_hi']:+.3f}] "
                      f"train {tr:.3f}" + ("  VOID" if rec["void"] else ""), flush=True)
    fh.close()
    print(f"COMPLETE {a.subject} in {time.time()-t0:.0f}s -> {outp}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
