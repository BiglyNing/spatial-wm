#!/usr/bin/env python3
"""
Task 43 Stage 2 -- per-fold-pair positional transfer.

The frame question, asked pairwise. Fit a positional probe on the cities of one region
and evaluate it on the cities of another. One global frame => it transfers. A patchwork
of per-region charts in unregistered orientations => the diagonal succeeds and every
off-diagonal fails. This is §11c's construction applied to the *embedding table* and to
the blocked-region folds (`probes.blocked_folds`, k-means k=5 on true xyz) rather than to
the residual stream and continents, so that it lines up with §31d's fold-pair supervision
accounting. Continents are reported alongside, because §11c's 40/40 result is stated in
those terms and a reader will want the two on the same page.

Cities are held disjoint identically in every cell including the diagonal: the fit set is
always half the fit-region's cities and evaluation always excludes them. The diagonal is
therefore a genuine held-out-city baseline and not a memorisation advantage the
off-diagonals do not also pay (§11c's rule, kept).

**What the six starved pairs are.** Of the ten unordered fold pairs, six have *no finite
travel distance at all* -- every Old World <-> New World pair, plus Africa<->South America
and Africa<->North America. The Americas are a separate component of the graph at every
(rule, W, cap) tested (§17). Those pairs are not under-supervised; the quantity is
undefined. No auxiliary example of any kind can change them, which makes them a within-run
control rather than the treatment: whatever moves there moved for reasons other than
cross-region supervision.

  python3 scripts/task43_transfer.py --runs t39_d64 t43sk t43dr --seeds 0 1 2
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from swm.cities import CityIndex                                      # noqa: E402
from swm.locks import single_writer, write_json_guarded               # noqa: E402
from swm.model import ModelConfig, SetTransformer                     # noqa: E402
from swm.frames import provenance, sha256_file                        # noqa: E402
from swm.probes import _fit_predict, _r2, align_from_fit, km_error    # noqa: E402

CACHE, RUNS = ROOT/"data"/"cache", ROOT/"runs"
FRAME = "cities_cities15000_wdedup_pop50000.parquet"

# §31d / this pass: which fold pairs a travel distance exists for at all.
CONNECTED = [(0, 1), (0, 3), (1, 3), (2, 4)]
FOLD_NAME = {0: "Asia", 1: "Europe/MENA", 2: "S.America", 3: "Africa",
             4: "N.America"}


def continents(df) -> np.ndarray:
    """Coarse continent label per city, from country code."""
    import pandas as pd
    eu = set("AL AD AT BY BE BA BG HR CY CZ DK EE FI FR DE GI GR HU IS IE IT XK LV LI "
             "LT LU MT MD MC ME NL MK NO PL PT RO RU SM RS SK SI ES SE CH UA GB VA".split())
    af = set("DZ AO BJ BW BF BI CM CV CF TD KM CD CG CI DJ EG GQ ER SZ ET GA GM GH GN "
             "GW KE LS LR LY MG MW ML MR MU YT MA MZ NA NE NG RE RW SH ST SN SC SL SO "
             "ZA SS SD TZ TG TN UG EH ZM ZW".split())
    na = set("AG AI AW BS BB BZ BM CA CR CU CW DM DO SV GD GL GP GT HT HN JM MQ MX MS "
             "NI PA PR BL KN LC MF PM VC SX TT TC US VG VI".split())
    sa = set("AR BO BR CL CO EC FK GF GY PE PY SR UY VE".split())
    oc = set("AS AU CK FJ PF GU KI MH FM NR NC NZ NU NF MP PW PG PN WS SB TK TO TV VU "
             "WF".split())
    cc = df["country"].fillna("").to_numpy()
    out = np.full(len(cc), "Asia", dtype=object)
    for names, tag in ((eu, "Europe"), (af, "Africa"), (na, "N.America"),
                       (sa, "S.America"), (oc, "Oceania")):
        out[np.isin(cc, list(names))] = tag
    return out


def transfer_matrix(x: np.ndarray, y: np.ndarray, labels: np.ndarray, reader: str,
                    seed: int = 0, min_cities: int = 40, align: bool = True) -> dict:
    """
    R^2 of a positional probe fitted on region i and evaluated on region j.

    The prediction is Procrustes-aligned using the *fit* region only (`align_from_fit`),
    never using the eval region, so a cell can be positive only if the two regions share
    an orientation. Without that step every off-diagonal would be negative trivially,
    for the uninteresting reason that the probe's output frame is arbitrary.

    `align=False` (Task 45) returns the same cells with the Procrustes step skipped, so
    §33d's alignment ablation is reproducible from the production path rather than from a
    one-off script. `align=True` is the default and is what §32/§33 report.
    """
    uniq = [u for u in np.unique(labels)
            if int((labels == u).sum()) >= min_cities]
    rng = np.random.default_rng(seed)
    fitsets, evsets = {}, {}
    for u in uniq:
        idx = np.nonzero(labels == u)[0]
        idx = idx[rng.permutation(len(idx))]
        h = len(idx) // 2
        fitsets[u], evsets[u] = np.sort(idx[:h]), np.sort(idx[h:])

    out = {}
    for u in uniq:
        pf = _fit_predict(x[fitsets[u]], y[fitsets[u]], x[fitsets[u]],
                          "regression", reader, seed)
        for v in uniq:
            ev = evsets[v]
            pe = _fit_predict(x[fitsets[u]], y[fitsets[u]], x[ev],
                              "regression", reader, seed)
            pa = align_from_fit(pf, y[fitsets[u]], pe) if align else pe
            out[f"{u}->{v}"] = _cell(y[ev], pa, len(fitsets[u]))
    return out


def _cell(y_ev: np.ndarray, pa: np.ndarray, n_fit: int) -> dict:
    """One scored cell. `r2` and `km_median` are unchanged from the §32/§33 definition
    -- verified bit-identical against `runs/aug28/t43_transfer.json` -- and the two
    decomposition fields are additions (Task 45 §S0).

    `r2_offset_granted` re-scores after shifting the predictions so their mean matches
    the eval region's. **It uses eval labels**, so it is a decomposition diagnostic and
    never a headline: it separates "the probe does not know where this region is" from
    "the probe does not know which way it faces". `offset_km` is the size of that shift.
    """
    shifted = pa + (y_ev.mean(0) - pa.mean(0))
    # Guard on reading `r2_offset_granted`. A probe that has collapsed to a near-constant
    # prediction scores ~0 there for the uninteresting reason that it predicted nothing,
    # not because the two regions agree about orientation. `pred_spread_ratio` is the
    # predicted spread over the true spread inside the eval region: near 1 means the
    # probe is making real, full-magnitude predictions and the offset-granted number is
    # about orientation; near 0 means it is not and that number means nothing.
    ps = float(np.sqrt(((pa - pa.mean(0)) ** 2).sum(1).mean()))
    ts = float(np.sqrt(((y_ev - y_ev.mean(0)) ** 2).sum(1).mean()))
    return {"r2": _r2(y_ev, pa),
            "km_median": float(np.median(km_error(pa, y_ev))),
            "r2_offset_granted": _r2(y_ev, shifted),
            "offset_km": float(np.linalg.norm(y_ev.mean(0) - pa.mean(0)) * 6371.0088),
            "pred_spread_ratio": ps / max(1e-30, ts),
            "n_eval": int(len(y_ev)), "n_fit": int(n_fit)}


def transfer_blocked(x: np.ndarray, y: np.ndarray, labels: np.ndarray, reader: str,
                     seed: int = 0, min_cities: int = 40, align: bool = True) -> dict:
    """
    `four_fit_one`: 5-fold cross-validation over regions -- fit on four, predict the
    fifth. This is §29e's `blocked_folds` design, and Task 45 makes it the primary
    transfer design because its scale is interpretable: a probe that has seen most of the
    world and is handed a random orientation in the held-out region scores about -1, not
    about -15. `transfer_matrix`'s one-region fit remains the harder secondary variant.

    Every eval city is outside the fit set by construction, so there is no diagonal here;
    the within-region baseline comes from `city_random` / `city_blocked` instead.
    """
    uniq = [u for u in np.unique(labels) if int((labels == u).sum()) >= min_cities]
    out = {}
    for v in uniq:
        ev = np.nonzero(labels == v)[0]
        fit = np.nonzero((labels != v) & np.isin(labels, uniq))[0]
        pf = _fit_predict(x[fit], y[fit], x[fit], "regression", reader, seed)
        pe = _fit_predict(x[fit], y[fit], x[ev], "regression", reader, seed)
        pa = align_from_fit(pf, y[fit], pe) if align else pe
        out[f"rest->{v}"] = _cell(y[ev], pa, len(fit))
    return out


def summarise_folds(cells: dict, design: str = "one_fit_one") -> dict:
    """Split the off-diagonal cells into the connected four and the starved six.

    The split is not cosmetic. The six starved pairs have **no finite travel distance at
    all** (§32a), so their cells are unanswerable rather than negative evidence, and the
    headline count is the connected set. Under `four_fit_one` every fit set spans both
    components, so the connected/starved split does not apply and the cells are reported
    whole."""
    conn, starved, diag = [], [], []
    for key, v in cells.items():
        i, j = key.split("->")
        if design == "four_fit_one":
            conn.append(v["r2"])
            continue
        if i == j:
            diag.append(v["r2"])
            continue
        pair = (min(int(i), int(j)), max(int(i), int(j)))
        (conn if pair in CONNECTED else starved).append(v["r2"])
    # The median and the positive-cell count are the readable statistics. An
    # off-diagonal R^2 is unbounded below -- predicting Asia's centroid for a South
    # American city scores about -(centroid gap)^2/variance, which reaches -20 and
    # swamps a mean without carrying extra information. §11c reported "40 of 40 cells
    # negative" for the same reason.
    f = lambda a: {"median": float(np.median(a)) if a else float("nan"),
                   "mean": float(np.mean(a)) if a else float("nan"),
                   "min": float(np.min(a)) if a else float("nan"),
                   "max": float(np.max(a)) if a else float("nan"),
                   "n_cells": len(a),
                   "n_positive": int(sum(1 for z in a if z > 0))}
    return {"diagonal": f(diag), "connected_pairs": f(conn),
            "starved_pairs": f(starved)}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="+", default=["t39_d64", "t43sk", "t43dr"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--readers", nargs="+", default=["linear", "mlp"])
    p.add_argument("--include-untrained", action="store_true", default=True)
    p.add_argument("--designs", nargs="+", default=["one_fit_one", "four_fit_one"],
                   help="Task 45 makes four_fit_one primary; one_fit_one is retained as "
                        "the harder secondary variant. Both are reported, never compared "
                        "across designs without saying so.")
    p.add_argument("--alignments", nargs="+", default=["align_from_fit", "none"])
    p.add_argument("--out", default=str(RUNS/"aug28"/"t43_transfer.json"))
    a = p.parse_args(argv)

    with single_writer(a.out):
        idx = CityIndex.load(CACHE/FRAME)
        xyz = idx.xyz
        region = np.load(CACHE/"t43_region.npz")["region"].astype(int)
        cont = continents(idx.df)
        region_sha = sha256_file(CACHE / "t43_region.npz")
        print(f"V={idx.n:,}  folds {np.bincount(region).tolist()}")

        rep = {"frame": FRAME, "V": int(idx.n),
               "fold_names": {str(k): v for k, v in FOLD_NAME.items()},
               "connected_fold_pairs": [list(p) for p in CONNECTED],
               "starved_fold_pairs": [[i, j] for i in range(5) for j in range(i+1, 5)
                                      if (i, j) not in CONNECTED],
               "site": "embed_table",
               "region_file": "data/cache/t43_region.npz",
               "region_sha256": region_sha,
               "note": "all arms are d_embed=64, body 128x6 -- identical site width, so "
                       "§11a's 764-vs-128 confound does not apply between these arms",
               "runs": {}}

        cfg0 = None
        for run in a.runs:
            for s in a.seeds:
                d = RUNS/f"{run}_transformer_seed{s}"
                ck_p = d/"ckpt_final.pt"
                if not ck_p.exists():
                    print(f"  skip {d.name}: no ckpt_final.pt")
                    continue
                ck = torch.load(ck_p, map_location="cpu", weights_only=False)
                cfg0 = cfg0 or ck["config"]
                W = ck["model"]["embed.weight"].float().numpy()
                if W.shape[0] != idx.n:
                    raise SystemExit(f"{d.name}: table has {W.shape[0]} rows, "
                                     f"corpus has {idx.n}")
                entry = {"d_embed": int(W.shape[1]), "seed": s, "run": run}
                sm = d/"summary.json"
                if sm.exists():
                    j = json.loads(sm.read_text())
                    entry["seenwin_adv"] = j["seenwin"]["adversarial_triplet_acc"]
                    entry["heldwin_adv"] = j["heldwin"]["adversarial_triplet_acc"]
                    entry["aux"] = j.get("aux")
                    entry["realized_mix"] = j.get("realized_mix")
                entry["checkpoint_sha256"] = sha256_file(ck_p)[:16]
                for reader in a.readers:
                    for design in a.designs:
                        fn = (transfer_matrix if design == "one_fit_one"
                              else transfer_blocked)
                        for al in a.alignments:
                            cells = fn(W, xyz, region, reader, seed=0,
                                       align=(al == "align_from_fit"))
                            tag = f"{design}|{reader}|{al}"
                            entry[f"fold::{tag}"] = cells
                            entry[f"summary::{tag}"] = summarise_folds(cells, design)
                            entry[f"prov::{tag}"] = provenance(
                                "embed_table", design, reader, "ecef_abs", al, 0,
                                "t43_region.npz", region_sha, f"{d.name}/ckpt_final.pt",
                                s)
                    # §11c is stated in continent terms; kept for that comparison only,
                    # under the primary design and alignment.
                    cells = transfer_matrix(W, xyz, cont, reader, seed=0)
                    entry[f"continent_{reader}"] = cells
                    # back-compat keys, so §33's reader can find what it expects
                    entry[f"fold_{reader}"] = entry[
                        f"fold::one_fit_one|{reader}|align_from_fit"]
                    entry[f"fold_{reader}_summary"] = summarise_folds(
                        entry[f"fold_{reader}"], "one_fit_one")
                rep["runs"][d.name] = entry
                key = f"fold_{a.readers[-1]}_summary"
                fs = entry[key]
                print(f"  {d.name:34s} diag {fs['diagonal']['median']:+.3f}  "
                      f"connected {fs['connected_pairs']['median']:+.3f} "
                      f"({fs['connected_pairs']['n_positive']}/"
                      f"{fs['connected_pairs']['n_cells']}+)  "
                      f"starved {fs['starved_pairs']['median']:+.3f} "
                      f"({fs['starved_pairs']['n_positive']}/"
                      f"{fs['starved_pairs']['n_cells']}+)", flush=True)

        if a.include_untrained and cfg0 is not None:
            torch.manual_seed(12345)
            W = SetTransformer(ModelConfig(**cfg0)).embed.weight.detach().numpy().copy()
            entry = {"d_embed": int(W.shape[1]), "seed": None, "run": "untrained"}
            for reader in a.readers:
                for design in a.designs:
                    fn = (transfer_matrix if design == "one_fit_one"
                          else transfer_blocked)
                    for al in a.alignments:
                        cells = fn(W, xyz, region, reader, seed=0,
                                   align=(al == "align_from_fit"))
                        entry[f"fold::{design}|{reader}|{al}"] = cells
                        entry[f"summary::{design}|{reader}|{al}"] = summarise_folds(
                            cells, design)
                entry[f"fold_{reader}"] = entry[
                    f"fold::one_fit_one|{reader}|align_from_fit"]
                entry[f"fold_{reader}_summary"] = summarise_folds(
                    entry[f"fold_{reader}"], "one_fit_one")
                entry[f"continent_{reader}"] = transfer_matrix(W, xyz, cont, reader, 0)
            rep["runs"]["untrained"] = entry
            fs = entry[f"fold_{a.readers[-1]}_summary"]
            print(f"  {'untrained':34s} diag {fs['diagonal']['median']:+.3f}  "
                  f"connected {fs['connected_pairs']['median']:+.3f}  "
                  f"starved {fs['starved_pairs']['median']:+.3f}")

        write_json_guarded(a.out, rep)
        print(f"\nwrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
