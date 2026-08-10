"""
Evaluation (§6).

Primary metric: adversarial triplet accuracy. From an anchor `a` and two candidates
`b`, `c` in the same example, keep only triples where the straight-line and travel
orderings *disagree*. Haversine then scores 0% by construction and chance is 50%, so a
naive distance heuristic is worse than guessing.

The triplet set is built once and frozen to disk. A metric whose evaluation set is
regenerated per run is not comparable across runs, and this one depends on a margin
threshold and an RNG.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from .dataset import Corpus
from .graph import EdgeRules, build_subset_graph, shortest_paths


@dataclass
class TripletSet:
    """
    Frozen triples, as indices into the corpus.

      example[i], anchor is the example's source, candidates b[i] and c[i]
      label[i] = 0 if b is truly closer by travel, 1 if c is

    `margin` is the relative difference in true travel distance, used for the §6.1
    margin stratification (coarse vs fine-grained geometry).
    """
    example: np.ndarray
    b: np.ndarray
    c: np.ndarray
    label: np.ndarray
    margin: np.ndarray
    adversarial: np.ndarray      # straight-line ordering disagrees with travel
    density_stratum: np.ndarray
    meta: dict
    water_determined: np.ndarray | None = None   # see `water_determined_mask`

    def __len__(self) -> int:
        return len(self.example)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, example=self.example, b=self.b, c=self.c,
                            label=self.label, margin=self.margin,
                            adversarial=self.adversarial,
                            density_stratum=self.density_stratum)
        path.with_suffix(".meta.json").write_text(json.dumps(self.meta, indent=2))
        if self.water_determined is not None:
            self.save_strata(path)

    # The barrier key lives in a *sidecar*, never inside the frozen triple file.
    # Cross-run comparability depends on every model being scored on the identical
    # exam, so `triplets_*.npz` must never be rewritten once it exists; annotating an
    # existing set has to be a strictly additive operation.
    def strata_path(self, path: Path) -> Path:
        return path.with_suffix(".strata.npz")

    def save_strata(self, path: Path) -> None:
        if self.water_determined is None:
            raise ValueError("no water_determined key to save")
        np.savez_compressed(self.strata_path(path),
                            water_determined=self.water_determined)

    @classmethod
    def load(cls, path: Path) -> "TripletSet":
        d = np.load(path)
        mp = path.with_suffix(".meta.json")
        ts = cls(example=d["example"], b=d["b"], c=d["c"], label=d["label"],
                 margin=d["margin"], adversarial=d["adversarial"],
                 density_stratum=d["density_stratum"],
                 meta=json.loads(mp.read_text()) if mp.exists() else {})
        sp = ts.strata_path(path)
        if sp.exists():
            ts.water_determined = np.load(sp)["water_determined"]
        return ts


def build_triplets(corpus: Corpus, example_idx: np.ndarray,
                   min_margin: float = 0.10, per_example: int = 40,
                   seed: int = 0, adversarial_only: bool = False,
                   position_mask: np.ndarray | None = None) -> TripletSet:
    """
    Sample candidate pairs from each example.

    `min_margin` (default 10%, per §6.1) removes near-ties, which are noise rather than
    geometry: below it, the "true" ordering is decided by coastline rasterization.

    `position_mask` restricts which destinations may serve as candidates. It is what
    makes a Split-B triplet set meaningful: without it, a "held-out pair" evaluation
    silently reuses the Split-A triples and reports the same accuracy twice.
    """
    rng = np.random.default_rng(seed)
    ex_l, b_l, c_l, y_l, m_l, adv_l, st_l = [], [], [], [], [], [], []
    allowed = corpus.valid if position_mask is None else (corpus.valid & position_mask)

    for e in np.asarray(example_idx, dtype=np.int64):
        cand = np.nonzero(allowed[e])[0]
        if len(cand) < 2:
            continue
        n_draw = min(per_example, len(cand) * (len(cand) - 1) // 2)
        for _ in range(n_draw):
            b, c = rng.choice(cand, size=2, replace=False)
            tb, tc = corpus.log_dist[e, b], corpus.log_dist[e, c]
            gb, gc_ = corpus.gc_km[e, b], corpus.gc_km[e, c]

            # relative margin in travel distance (labels are logs, so a log difference
            # is already relative)
            margin = abs(float(tb - tc))
            if margin < np.log1p(min_margin):
                continue

            travel_b_closer = tb < tc
            gc_b_closer = gb < gc_
            adversarial = travel_b_closer != gc_b_closer
            if adversarial_only and not adversarial:
                continue

            ex_l.append(e)
            b_l.append(b)
            c_l.append(c)
            y_l.append(0 if travel_b_closer else 1)
            m_l.append(margin)
            adv_l.append(adversarial)
            st_l.append(corpus.density_stratum[e])

    meta = {"min_margin": min_margin, "per_example": per_example, "seed": seed,
            "n_examples": int(len(example_idx)),
            "corpus_meta": corpus.meta}
    return TripletSet(example=np.asarray(ex_l, dtype=np.int64),
                      b=np.asarray(b_l, dtype=np.int64),
                      c=np.asarray(c_l, dtype=np.int64),
                      label=np.asarray(y_l, dtype=np.int8),
                      margin=np.asarray(m_l, dtype=np.float32),
                      adversarial=np.asarray(adv_l, dtype=bool),
                      density_stratum=np.asarray(st_l, dtype=np.int8),
                      meta=meta)


def water_determined_mask(corpus: Corpus, ts: TripletSet,
                          latlon: np.ndarray, rules: EdgeRules | None = None,
                          progress: bool = False) -> tuple[np.ndarray, dict]:
    """
    Split each triple into **water-determined** and **graph-determined**.

    Method: rebuild *that same subset's* graph with the water budget removed
    (`w_km = inf`, k and alpha unchanged), re-run Dijkstra from the same source, and ask
    whether the b/c ordering flips relative to the labelled W=50 ordering. A flip means
    water decided the answer; no flip means the sparse k-NN graph would have produced
    the same ordering with no barriers at all.

    Why this is not cosmetic. §9.1/§9.2 established that most travel-vs-straight-line
    disagreement in this corpus is *graph-induced* -- a path through a chain of k-nearest
    neighbours is longer than the straight line even with no water anywhere. §7.1 reads
    better agreement between embedding distance and travel distance as evidence that
    *barrier* structure entered the representation, and that inference does not follow
    without this key: without it, "the model learned about coastlines" and "the model
    learned that the graph is sparse" are the same measurement.

    Removing the water constraint only *adds* edges, so anything reachable at W=50 stays
    reachable and both candidates keep a finite counterfactual distance. Exact ties
    cannot flip an ordering and are counted as graph-determined; the count is returned.

    `latlon` is [n_cities, 2] degrees indexed by global `city_id`.
    """
    if rules is None:
        er = corpus.meta.get("edge_rules", {})
        rules = EdgeRules(k=int(er.get("k", 6)), alpha=float(er.get("alpha", 3.0)),
                          w_km=float("inf"))
    if np.isfinite(rules.w_km):
        raise ValueError("the counterfactual graph must be built at w_km = inf; "
                         f"got {rules.w_km}")

    def _no_water(i: int, j: int) -> float:
        # w_km = inf must short-circuit the water lookup entirely. If it does not, the
        # counterfactual is not the counterfactual.
        raise AssertionError("water was consulted while building the w_km=inf graph")

    out = np.zeros(len(ts), dtype=bool)
    n_tie = 0
    cached_e, dist = -1, None
    order = np.argsort(ts.example, kind="stable")       # rebuild each subset once
    n_rebuilt = 0
    for count, i in enumerate(order):
        e = int(ts.example[i])
        if e != cached_e:
            n = int(corpus.n[e])
            rows = corpus.city_ids[e, :n].astype(np.int64)
            g = build_subset_graph(rows, latlon[rows], _no_water, rules)
            dist, _ = shortest_paths(g, int(corpus.source_pos[e]))
            cached_e = e
            n_rebuilt += 1
            if progress and n_rebuilt % 5000 == 0:
                print(f"    rebuilt {n_rebuilt:,} subsets at w_km=inf", flush=True)
        db, dc = float(dist[int(ts.b[i])]), float(dist[int(ts.c[i])])
        if db == dc:
            n_tie += 1
            continue
        out[i] = (0 if db < dc else 1) != int(ts.label[i])

    adv = ts.adversarial
    stats = {
        "rules": rules.as_dict(),
        "n_subsets_rebuilt": n_rebuilt,
        "n_ties": n_tie,
        "water_determined_frac_all": float(out.mean()) if len(ts) else float("nan"),
        "water_determined_frac_adversarial":
            float(out[adv].mean()) if adv.any() else float("nan"),
    }
    return out, stats


def _barrier_block(pred: np.ndarray, ts: TripletSet, n_quartiles: int = 4) -> dict:
    """
    Accuracy on water-determined vs graph-determined adversarial triples, with a margin
    breakdown.

    The margin breakdown is the difficulty control: water-determined triples could score
    higher simply by being easier. Reporting the two medians and the within-quartile
    accuracies makes that confound checkable rather than assumed away.
    """
    adv = ts.adversarial
    wd = np.asarray(ts.water_determined, dtype=bool)
    block: dict = {
        "water_determined_frac_all": float(wd.mean()),
        "water_determined_frac_adversarial":
            float(wd[adv].mean()) if adv.any() else float("nan"),
    }
    for name, sel in (("water_determined", adv & wd), ("graph_determined", adv & ~wd)):
        block[name] = {
            "n": int(sel.sum()),
            "acc": triplet_accuracy(pred, ts, sel),
            "median_margin": float(np.median(ts.margin[sel])) if sel.any()
                             else float("nan"),
        }
    if adv.any():
        edges = np.quantile(ts.margin[adv], np.linspace(0, 1, n_quartiles + 1))
        quarts = []
        for i in range(n_quartiles):
            inb = adv & (ts.margin >= edges[i])
            inb &= (ts.margin <= edges[i + 1]) if i == n_quartiles - 1 \
                else (ts.margin < edges[i + 1])
            quarts.append({
                "lo": float(edges[i]), "hi": float(edges[i + 1]),
                "water_determined": {"n": int((inb & wd).sum()),
                                     "acc": triplet_accuracy(pred, ts, inb & wd)},
                "graph_determined": {"n": int((inb & ~wd).sum()),
                                     "acc": triplet_accuracy(pred, ts, inb & ~wd)},
            })
        block["by_margin_quartile"] = quarts
    return block


def triplet_accuracy(pred: np.ndarray, ts: TripletSet,
                     subset: np.ndarray | None = None) -> float:
    """Fraction of triples where the prediction orders the candidates correctly."""
    sel = np.ones(len(ts), dtype=bool) if subset is None else subset
    if not sel.any():
        return float("nan")
    pb = pred[ts.example[sel], ts.b[sel]]
    pc = pred[ts.example[sel], ts.c[sel]]
    chosen = np.where(pb < pc, 0, 1)
    return float((chosen == ts.label[sel]).mean())


def evaluate(pred: np.ndarray, corpus: Corpus, ts: TripletSet,
             mask: np.ndarray, n_margin_bins: int = 5) -> dict:
    """The §6 metric block for one predictor."""
    out: dict = {}

    out["adversarial_triplet_acc"] = triplet_accuracy(pred, ts, ts.adversarial)
    out["overall_triplet_acc"] = triplet_accuracy(pred, ts)
    out["n_adversarial"] = int(ts.adversarial.sum())
    out["n_triplets"] = int(len(ts))

    # margin stratification: coarse vs fine-grained geometry
    if len(ts):
        edges = np.quantile(ts.margin, np.linspace(0, 1, n_margin_bins + 1))
        bins = []
        for i in range(n_margin_bins):
            sel = ts.adversarial & (ts.margin >= edges[i])
            sel &= (ts.margin <= edges[i + 1]) if i == n_margin_bins - 1 \
                else (ts.margin < edges[i + 1])
            bins.append({"lo": float(edges[i]), "hi": float(edges[i + 1]),
                         "n": int(sel.sum()),
                         "acc": triplet_accuracy(pred, ts, sel)})
        out["margin_bins"] = bins

    # water-determined vs graph-determined (§9.2). Present whenever the sidecar key
    # has been computed; see `water_determined_mask` for why it is not optional.
    if ts.water_determined is not None and len(ts):
        out["by_barrier"] = _barrier_block(pred, ts)

    # density stratification (RQ4 / H5)
    out["by_stratum"] = {}
    for s in np.unique(ts.density_stratum):
        sel = ts.adversarial & (ts.density_stratum == s)
        out["by_stratum"][int(s)] = {"n": int(sel.sum()),
                                     "acc": triplet_accuracy(pred, ts, sel)}

    # regression metrics
    d = (pred - corpus.log_dist)[mask]
    out["log_mse"] = float(np.mean(d ** 2))
    out["log_mae"] = float(np.mean(np.abs(d)))
    out["km_mae"] = float(np.mean(np.abs(np.exp(pred[mask])
                                         - np.exp(corpus.log_dist[mask]))))

    # detour-ratio error
    with np.errstate(divide="ignore", invalid="ignore"):
        true_r = np.exp(corpus.log_dist) / corpus.gc_km
        pred_r = np.exp(pred) / corpus.gc_km
    out["detour_ratio_mae"] = float(np.mean(np.abs((pred_r - true_r)[mask])))

    # Spearman rho over destinations, per example, averaged
    rhos = []
    for e in range(corpus.n_examples):
        m = mask[e]
        if m.sum() < 3:
            continue
        r = spearmanr(pred[e][m], corpus.log_dist[e][m]).statistic
        if np.isfinite(r):
            rhos.append(r)
    out["spearman_mean"] = float(np.mean(rhos)) if rhos else float("nan")

    return out
