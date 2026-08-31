"""
Baselines (§5). Their job is to make the model's number mean something.

  Haversine        -- scores 0% on adversarial triplets *by construction*
  Set-blind oracle -- provable ceiling for any method ignoring set membership
  Pair MLP         -- set-blind neural baseline; shows the architecture is doing work
  Retrieval        -- nearest training example, answer copied; memorization control
  Graph oracle     -- construction check, NOT a ceiling

The graph oracle is run first, every time. It scores 100% on triplets trivially because
it *is* the label-generating process; anything below 100% means the eval harness and the
generator disagree (stale cache, wrong water mask, an off-by-one in source_pos). It is
the cheapest bug detector in the project -- Gate G3.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from .dataset import Corpus


class Predictor:
    """Predicts log travel distance for every labelled position of a corpus."""
    name = "base"

    def predict(self, corpus: Corpus) -> np.ndarray:  # [E, n_max]
        raise NotImplementedError


# --------------------------------------------------------------------------

class HaversinePredictor(Predictor):
    """
    log(great-circle) plus a single global offset fitted on train.

    Scores 0% on the adversarial triplet set by construction: that set is *defined* as
    the triples where straight-line and travel orderings disagree. Chance is 50%, so the
    naive heuristic is worse than guessing -- which is the point of the metric.
    """
    name = "haversine"

    def __init__(self, offset: float = 0.0):
        self.offset = offset

    def fit(self, corpus: Corpus, mask: np.ndarray) -> "HaversinePredictor":
        with np.errstate(divide="ignore", invalid="ignore"):
            resid = corpus.log_dist - np.log(corpus.gc_km)
        self.offset = float(np.nanmean(np.where(mask, resid, np.nan)))
        return self

    def predict(self, corpus: Corpus) -> np.ndarray:
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.log(corpus.gc_km) + self.offset


class SetBlindOracle(Predictor):
    """
    Mean of a pair's labels across all training subsets (§5.2).

    Provably optimal for any set-blind method under squared error: an oracle blind to
    the set sees identical input each time a pair appears, so must produce identical
    output, and the mean minimizes squared error against a spread.

    `seen` records which predictions came from a real group rather than the global-mean
    fallback. On Split B every pair is unseen, so the oracle is degenerate there and
    must not be reported as a baseline -- see splits.py.
    """
    name = "set_blind_oracle"

    def __init__(self):
        self.pair_mean: dict[tuple[int, int], float] = {}
        self.global_mean = 0.0

    def fit(self, corpus: Corpus, mask: np.ndarray) -> "SetBlindOracle":
        acc: dict[tuple[int, int], list[float]] = defaultdict(list)
        for e in range(corpus.n_examples):
            s_id = int(corpus.city_ids[e, int(corpus.source_pos[e])])
            row = mask[e]
            for t in np.nonzero(row)[0]:
                t_id = int(corpus.city_ids[e, t])
                key = (s_id, t_id) if s_id < t_id else (t_id, s_id)
                acc[key].append(float(corpus.log_dist[e, t]))
        self.pair_mean = {k: float(np.mean(v)) for k, v in acc.items()}
        all_y = [x for v in acc.values() for x in v]
        self.global_mean = float(np.mean(all_y)) if all_y else 0.0
        return self

    def predict_with_coverage(self, corpus: Corpus):
        out = np.full(corpus.city_ids.shape, self.global_mean, dtype=np.float64)
        seen = np.zeros(corpus.city_ids.shape, dtype=bool)
        for e in range(corpus.n_examples):
            s_id = int(corpus.city_ids[e, int(corpus.source_pos[e])])
            for t in range(corpus.city_ids.shape[1]):
                t_id = int(corpus.city_ids[e, t])
                if t_id < 0:
                    continue
                key = (s_id, t_id) if s_id < t_id else (t_id, s_id)
                v = self.pair_mean.get(key)
                if v is not None:
                    out[e, t] = v
                    seen[e, t] = True
        return out, seen

    def predict(self, corpus: Corpus) -> np.ndarray:
        return self.predict_with_coverage(corpus)[0]


class SetBlindTripletOracle:
    """
    The decision-optimal set-blind baseline for the *ordering* metric (§6.1).

    Why this exists. `SetBlindOracle` is Bayes-optimal for a set-blind method under
    squared error -- and that is the only loss it is optimal for. The primary metric is
    triplet ordering accuracy, a 0-1 loss, and an MSE-optimal regressor is not an
    accuracy-optimal classifier. So the mean-based oracle is *not* a ceiling on the
    headline metric, which is why it can and does land below chance there.

    The correct ceiling has the same proof structure, applied to the right loss: a
    set-blind method presented with the triple (a; b, c) sees identical input every time
    that triple appears, so it must emit identical output, and the output minimizing 0-1
    loss is the *majority* observed ordering. Hence: count how often travel(a,b) <
    travel(a,c) across all training subsets containing a, b and c, and predict the mode.

    No set-blind method can beat this on the training distribution. It is the number the
    model's adversarial triplet accuracy should be compared against.
    """
    name = "set_blind_triplet_oracle"

    def __init__(self):
        # (source, lo, hi) -> [n_lo_closer, n_total]
        self.counts: dict[tuple[int, int, int], list[int]] = {}

    def fit(self, corpus: Corpus, mask: np.ndarray, queries) -> "SetBlindTripletOracle":
        """
        `queries` is the TripletSet to be scored. Only triples that will actually be
        queried are tallied -- counting all O(n^2) destination pairs of every example
        would be ~10^7 operations for no benefit.
        """
        # group the queried triples by their source city
        by_source: dict[int, list[tuple[int, int]]] = defaultdict(list)
        for i in range(len(queries)):
            e = int(queries.example[i])
            s_id = int(corpus.city_ids[e, int(corpus.source_pos[e])])
            b_id = int(corpus.city_ids[e, int(queries.b[i])])
            c_id = int(corpus.city_ids[e, int(queries.c[i])])
            lo, hi = (b_id, c_id) if b_id < c_id else (c_id, b_id)
            by_source[s_id].append((lo, hi))
        by_source = {s: sorted(set(v)) for s, v in by_source.items()}

        for e in range(corpus.n_examples):
            s_id = int(corpus.city_ids[e, int(corpus.source_pos[e])])
            wanted = by_source.get(s_id)
            if not wanted:
                continue
            labelled = np.nonzero(mask[e])[0]
            if len(labelled) < 2:
                continue
            # destination city id -> its label in this example
            here = {int(corpus.city_ids[e, t]): float(corpus.log_dist[e, t])
                    for t in labelled}
            for lo, hi in wanted:
                a, b = here.get(lo), here.get(hi)
                if a is None or b is None:
                    continue            # not co-present in this subset
                rec = self.counts.setdefault((s_id, lo, hi), [0, 0])
                rec[0] += int(a < b)
                rec[1] += 1
        return self

    def covered_mask(self, corpus: Corpus, queries) -> np.ndarray:
        """
        Which queried triples the ceiling is actually defined on.

        The ceiling is undefined where the three cities never co-occurred in training --
        there is no majority ordering to take. Comparing a model scored on *all*
        adversarial triples against a ceiling scored only on the covered ones compares
        two different exams, so the caller needs this mask to score both on the same
        subset. (Measured on `main`: the model does slightly *better* on covered triples
        than uncovered, so mixing them understates the gap rather than inflating it --
        but that is a fact to be checked per run, not assumed.)
        """
        out = np.zeros(len(queries), dtype=bool)
        for i in range(len(queries)):
            e = int(queries.example[i])
            s_id = int(corpus.city_ids[e, int(corpus.source_pos[e])])
            b_id = int(corpus.city_ids[e, int(queries.b[i])])
            c_id = int(corpus.city_ids[e, int(queries.c[i])])
            lo, hi = (b_id, c_id) if b_id < c_id else (c_id, b_id)
            rec = self.counts.get((s_id, lo, hi))
            out[i] = rec is not None and rec[1] > 0
        return out

    def score(self, corpus: Corpus, queries, subset: np.ndarray | None = None) -> dict:
        """
        Accuracy over the queried triples.

        Ties (equally many observed orderings) are scored at 0.5: a set-blind method
        genuinely cannot do better than a coin flip on them, so crediting either answer
        would overstate or understate the ceiling. Uncovered triples -- where the pair
        never co-occurred in training -- are reported separately rather than folded in,
        because they measure corpus coverage, not the ceiling.
        """
        sel = np.ones(len(queries), dtype=bool) if subset is None else subset
        idx = np.nonzero(sel)[0]
        n_cov = n_tie = 0
        correct = 0.0
        for i in idx:
            e = int(queries.example[i])
            s_id = int(corpus.city_ids[e, int(corpus.source_pos[e])])
            b_id = int(corpus.city_ids[e, int(queries.b[i])])
            c_id = int(corpus.city_ids[e, int(queries.c[i])])
            lo, hi = (b_id, c_id) if b_id < c_id else (c_id, b_id)
            rec = self.counts.get((s_id, lo, hi))
            if rec is None or rec[1] == 0:
                continue
            n_cov += 1
            n_lo, n_tot = rec
            if 2 * n_lo == n_tot:
                n_tie += 1
                correct += 0.5
                continue
            lo_closer = n_lo * 2 > n_tot
            # translate "lo is closer" back into "b is closer" (label 0)
            pred_label = 0 if (lo_closer == (b_id == lo)) else 1
            correct += float(pred_label == queries.label[i])

        return {
            "n_queried": int(len(idx)),
            "n_covered": n_cov,
            "coverage": n_cov / max(1, len(idx)),
            "tie_rate": n_tie / max(1, n_cov),
            "acc_on_covered": correct / max(1, n_cov),
        }


def pair_mlp_param_count(n_cities: int, d_embed: int, hidden: int,
                         n_hidden: int) -> int:
    """Total parameters of `PairMLP` -- pure arithmetic, so the budget can be matched
    without instantiating anything."""
    p = n_cities * d_embed
    d_in = 2 * d_embed
    for _ in range(n_hidden):
        p += d_in * hidden + hidden
        d_in = hidden
    return p + d_in + 1


def match_hidden_width(n_cities: int, d_embed: int, n_hidden: int,
                       target_params: int) -> int:
    """Smallest hidden width whose total parameter count reaches `target_params`."""
    lo, hi = 1, 2
    while pair_mlp_param_count(n_cities, d_embed, hi, n_hidden) < target_params:
        hi *= 2
    while lo < hi:
        mid = (lo + hi) // 2
        if pair_mlp_param_count(n_cities, d_embed, mid, n_hidden) < target_params:
            lo = mid + 1
        else:
            hi = mid
    return lo


class PairMLP(Predictor):
    """
    Set-blind neural baseline (§5): its own embedding table, `MLP([e_i ; e_j])` ->
    log travel distance, parameter budget matched to the `SetTransformer`.

    It is set-blind, so the §5.2 ceilings bind it exactly as they bind the oracle: it
    cannot beat the majority observed ordering on adversarial triples, and it should
    land near the mean-based oracle on MSE (which is the *best* a set-blind regressor
    can do). Beating either would mean the split leaked, not that the baseline is
    strong. Its value is therefore not the accuracy row.

    Its value is §7. It gives a second embedding table, trained on the same labels by a
    model with no notion of a set, to push through the *identical* PCA and probe
    pipeline. If a set-blind pair MLP also recovers coordinates, then "the transformer
    induced a world model" weakens to "distance regression yields coordinates" -- and
    that answer has to be in hand *before* the transformer's probe results are
    interpreted, not after.

    Note on ordering: `[e_i ; e_j]` is not symmetric, and this implementation feeds the
    pair in (source, destination) order, which is how the corpus poses the query. The
    architecture is free to learn the symmetry; it is not handed it.

    torch is imported lazily so that the numpy-only baselines -- and Gate G3, which runs
    them -- stay importable without it.
    """
    name = "pair_mlp"

    def __init__(self, n_cities: int, d_embed: int = 16, n_hidden: int = 3,
                 hidden: int | None = None, target_params: int | None = None,
                 embed_init_std: float = 0.02, seed: int = 0):
        if hidden is None:
            if target_params is None:
                raise ValueError("give either `hidden` or `target_params`")
            hidden = match_hidden_width(n_cities, d_embed, n_hidden, target_params)
        self.n_cities = n_cities
        self.d_embed = d_embed
        self.n_hidden = n_hidden
        self.hidden = hidden
        self.embed_init_std = embed_init_std
        self.seed = seed
        self.net = None
        self.y_mean = 0.0
        self.y_std = 1.0
        self.history: list[dict] = []

    @property
    def n_params(self) -> int:
        return pair_mlp_param_count(self.n_cities, self.d_embed, self.hidden,
                                    self.n_hidden)

    def _build(self):
        import torch
        import torch.nn as nn

        d_embed, hidden, n_hidden = self.d_embed, self.hidden, self.n_hidden
        n_cities, init_std = self.n_cities, self.embed_init_std

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.embed = nn.Embedding(n_cities, d_embed)
                nn.init.normal_(self.embed.weight, std=init_std)
                layers, d_in = [], 2 * d_embed
                for _ in range(n_hidden):
                    layers += [nn.Linear(d_in, hidden), nn.GELU()]
                    d_in = hidden
                layers.append(nn.Linear(d_in, 1))
                self.mlp = nn.Sequential(*layers)

            def forward(self, i, j):
                h = torch.cat([self.embed(i), self.embed(j)], dim=-1)
                return self.mlp(h).squeeze(-1)

        torch.manual_seed(self.seed)
        return Net()

    # -- the (source, destination, label) triples the baseline actually sees ----
    @staticmethod
    def _pairs(corpus: Corpus, mask: np.ndarray):
        e, t = np.nonzero(mask)
        src = corpus.city_ids[e, corpus.source_pos[e].astype(np.int64)].astype(np.int64)
        dst = corpus.city_ids[e, t].astype(np.int64)
        return src, dst, corpus.log_dist[e, t].astype(np.float64)

    def fit(self, corpus: Corpus, mask: np.ndarray, steps: int = 20_000,
            batch_size: int = 4096, lr: float = 3e-4, weight_decay: float = 0.01,
            device: str = "cuda", y_mean: float | None = None,
            y_std: float | None = None, log_every: int = 1_000,
            verbose: bool = True) -> "PairMLP":
        import torch

        src, dst, y = self._pairs(corpus, mask)
        self.y_mean = float(y.mean()) if y_mean is None else float(y_mean)
        self.y_std = float(y.std()) if y_std is None else float(y_std)
        yn = ((y - self.y_mean) / self.y_std).astype(np.float32)

        device = device if torch.cuda.is_available() else "cpu"
        self.net = self._build().to(device)
        # the embedding table is the object of study -- exclude it from decay, exactly
        # as the transformer's is (§4.2), or the comparison is not like for like
        decay = [p for n, p in self.net.named_parameters()
                 if "embed" not in n and p.ndim > 1]
        no_decay = [p for n, p in self.net.named_parameters()
                    if "embed" in n or p.ndim == 1]
        opt = torch.optim.AdamW([{"params": decay, "weight_decay": weight_decay},
                                 {"params": no_decay, "weight_decay": 0.0}], lr=lr)

        src_t = torch.from_numpy(src).to(device)
        dst_t = torch.from_numpy(dst).to(device)
        y_t = torch.from_numpy(yn).to(device)
        g = torch.Generator(device="cpu").manual_seed(self.seed)
        warmup = min(1_000, max(1, steps // 20))

        self.net.train()
        for step in range(steps):
            for grp in opt.param_groups:
                grp["lr"] = (lr * (step + 1) / warmup if step < warmup else
                             lr * 0.5 * (1 + np.cos(np.pi * min(
                                 1.0, (step - warmup) / max(1, steps - warmup)))))
            idx = torch.randint(0, len(y_t), (batch_size,), generator=g).to(device)
            loss = ((self.net(src_t[idx], dst_t[idx]) - y_t[idx]) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
            opt.step()
            if (step + 1) % log_every == 0:
                rec = {"step": step + 1, "train_loss": float(loss.item())}
                self.history.append(rec)
                if verbose:
                    print(f"    step {step + 1:6d}  loss {rec['train_loss']:.5f}",
                          flush=True)
        self.net.eval()
        return self

    @property
    def embedding_table(self) -> np.ndarray:
        """The §7 artifact: [n_cities, d_embed], to be pushed through the same PCA and
        probe pipeline as the transformer's table."""
        if self.net is None:
            raise RuntimeError("fit the baseline first")
        return self.net.embed.weight.detach().float().cpu().numpy()

    def predict(self, corpus: Corpus, batch_size: int = 262_144) -> np.ndarray:
        import torch
        if self.net is None:
            raise RuntimeError("fit the baseline first")
        device = next(self.net.parameters()).device

        out = np.full(corpus.city_ids.shape, np.nan, dtype=np.float64)
        real = corpus.city_ids >= 0
        e, t = np.nonzero(real)
        src = corpus.city_ids[e, corpus.source_pos[e].astype(np.int64)].astype(np.int64)
        dst = corpus.city_ids[e, t].astype(np.int64)
        with torch.no_grad():
            for s in range(0, len(e), batch_size):
                sl = slice(s, s + batch_size)
                i = torch.from_numpy(src[sl]).to(device)
                j = torch.from_numpy(dst[sl]).to(device)
                p = self.net(i, j).float().cpu().numpy()
                out[e[sl], t[sl]] = p * self.y_std + self.y_mean
        return out


class RetrievalBaseline(Predictor):
    """
    Memorization control: for a query pair, copy the label of the *single* nearest
    training observation of that same pair, rather than averaging.

    Differs from the oracle only in aggregation, which is the point: if retrieval
    matches the model, the model is doing lookup rather than reasoning.
    """
    name = "retrieval"

    def __init__(self):
        self.pair_first: dict[tuple[int, int], float] = {}
        self.global_mean = 0.0

    def fit(self, corpus: Corpus, mask: np.ndarray) -> "RetrievalBaseline":
        vals = []
        for e in range(corpus.n_examples):
            s_id = int(corpus.city_ids[e, int(corpus.source_pos[e])])
            for t in np.nonzero(mask[e])[0]:
                t_id = int(corpus.city_ids[e, t])
                key = (s_id, t_id) if s_id < t_id else (t_id, s_id)
                y = float(corpus.log_dist[e, t])
                self.pair_first.setdefault(key, y)
                vals.append(y)
        self.global_mean = float(np.mean(vals)) if vals else 0.0
        return self

    def predict(self, corpus: Corpus) -> np.ndarray:
        out = np.full(corpus.city_ids.shape, self.global_mean, dtype=np.float64)
        for e in range(corpus.n_examples):
            s_id = int(corpus.city_ids[e, int(corpus.source_pos[e])])
            for t in range(corpus.city_ids.shape[1]):
                t_id = int(corpus.city_ids[e, t])
                if t_id < 0:
                    continue
                key = (s_id, t_id) if s_id < t_id else (t_id, s_id)
                if key in self.pair_first:
                    out[e, t] = self.pair_first[key]
        return out


class GraphOracle(Predictor):
    """
    Gate G3. Reproduces the label exactly, by definition -- it *is* the generator.

    Deliberately implemented by reading the stored labels back rather than by re-running
    Dijkstra: re-running would test only that Dijkstra is deterministic. Reading the
    labels back tests that the *evaluation harness* indexes examples, source positions,
    and destinations the same way the generator did, which is the failure this catches.
    """
    name = "graph_oracle"

    def predict(self, corpus: Corpus) -> np.ndarray:
        return corpus.log_dist.astype(np.float64)


# --------------------------------------------------------------------------

def scored_mse(pred: np.ndarray, corpus: Corpus, mask: np.ndarray) -> float:
    d = (pred - corpus.log_dist)[mask]
    return float(np.mean(d ** 2))


def scored_mae_km(pred: np.ndarray, corpus: Corpus, mask: np.ndarray) -> float:
    """Absolute error in km -- the interpretable secondary figure (§6.2)."""
    return float(np.mean(np.abs(np.exp(pred[mask]) - np.exp(corpus.log_dist[mask]))))


def train_pair_mlp_stream(spec, mcfg, tcfg, run_dir, eval_sets, y_mean, y_std,
                          triplets, device: str, hidden: int | None = None):
    """
    The §11 pair-MLP null, trained under the *same* fresh-per-batch regime (§28e).

    Why it has to be retrained rather than reused. §26h item 3 records that every
    existing pair-MLP run is on the old corpus, and §11's like-for-like requirement
    means the null must see the same labels, the same vocabulary and the same amount of
    data as the model it is a null for. Fresh-per-batch adds a third thing that must
    match: the null must also never see an example twice. A pair MLP trained on a saved
    corpus and compared against a streamed transformer would differ in two ways at
    once, and the interesting one would be unidentifiable.

    The batches are the transformer's batches. Each streamed example contributes its
    (source, destination) pairs and their labels; the MLP simply cannot see that they
    arrived together, which is exactly the ablation. It therefore consumes the same
    number of *examples* per step, not the same number of pairs -- pairs per step are
    ~n times higher, and that asymmetry is inherent to the comparison, not a choice
    made here.
    """
    import json
    import time

    import torch

    from .stream import FreshBatches
    from .train import count_params_pairmlp, lr_at

    run_dir.mkdir(parents=True, exist_ok=True)
    # Task 46 Arm 2. `hidden=None` keeps the historical behaviour: width is whatever
    # matches the transformer's *parameter* budget (742). Passing `hidden` instead
    # matches the transformer's *residual-stream width* (128) and deliberately breaks
    # parameter matching. The two matchings answer different questions and §11a's
    # confound is that the level comparison was only ever run under the first, so both
    # widths are trained and the config records which matching this run is.
    budget = count_params_pairmlp(mcfg)
    mlp = PairMLP(n_cities=mcfg.n_cities, d_embed=mcfg.d_embed, n_hidden=3,
                  hidden=hidden,
                  target_params=None if hidden is not None else budget,
                  seed=tcfg.seed)
    mlp.y_mean, mlp.y_std = y_mean, y_std
    net = mlp._build().to(device)
    matching = "residual_width" if hidden is not None else "parameter_budget"
    print(f"pair MLP: {mlp.n_params:,} params (hidden {mlp.hidden}), "
          f"matching={matching}, transformer budget {budget:,}", flush=True)

    (run_dir / "config.json").write_text(json.dumps(
        {"arch": "pairmlp", "n_params": int(mlp.n_params), "hidden": int(mlp.hidden),
         "matching": matching, "transformer_param_budget": int(budget),
         "d_embed": mcfg.d_embed, "train": tcfg.as_dict(), "stream": spec.as_dict(),
         "regime": "fresh_per_batch", "y_mean": y_mean, "y_std": y_std}, indent=2))

    decay = [p for n, p in net.named_parameters()
             if "embed" not in n and p.ndim > 1]
    no_decay = [p for n, p in net.named_parameters()
                if "embed" in n or p.ndim == 1]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": tcfg.weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}], lr=tcfg.lr)

    history, step, t0 = [], 0, time.time()
    with FreshBatches(spec) as stream:
        for batch in stream:
            if step >= tcfg.steps:
                break
            # The null must honour Split B too: if it trains on pairs the
            # transformer never saw, "the null memorised the pair" stops being
            # excludable and the comparison is not like-for-like (§11).
            valid = batch["valid"]
            hb = batch.get("held_b")
            if hb is not None:
                valid = valid & ~hb
            e, t = np.nonzero(valid)
            if len(e) == 0:
                continue
            srcpos = batch["source_pos"].astype(np.int64)
            src = batch["city_ids"][e, srcpos[e]].astype(np.int64)
            dst = batch["city_ids"][e, t].astype(np.int64)
            y = ((batch["log_dist"][e, t] - y_mean) / y_std).astype(np.float32)

            net.train()
            for grp in opt.param_groups:
                grp["lr"] = lr_at(step, tcfg)
            i = torch.from_numpy(src).to(device)
            j = torch.from_numpy(dst).to(device)
            yy = torch.from_numpy(y).to(device)
            loss = ((net(i, j) - yy) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), tcfg.grad_clip)
            opt.step()
            step += 1

            if step % tcfg.log_every == 0:
                rec = {"step": step, "train_loss": float(loss.item()),
                       "pairs_this_step": int(len(e)),
                       "gen_stall_fraction": stream.stall_fraction,
                       "elapsed_s": time.time() - t0}
                history.append(rec)
                print(f"  step {step:6d}  loss {rec['train_loss']:.5f}  "
                      f"pairs {len(e):,}  stall {rec['gen_stall_fraction']:.1%}  "
                      f"{step / max(1e-9, time.time() - t0):.2f} it/s", flush=True)

            if step % tcfg.eval_every == 0:
                mlp.net = net
                extra = {}
                for name, (corpus, ts) in triplets.items():
                    pred = mlp.predict(corpus)
                    from .evaluate import triplet_accuracy
                    extra[f"{name}_adv_triplet"] = triplet_accuracy(
                        pred, ts, ts.adversarial)
                    extra[f"{name}_triplet"] = triplet_accuracy(pred, ts)
                if history:
                    history[-1].update(extra)
                print(f"    eval @ {step}: " + "  ".join(
                    f"{k}={v:.4f}" for k, v in extra.items()), flush=True)

    mlp.net = net
    net.eval()
    torch.save({"model": net.state_dict(), "step": step,
                "hidden": mlp.hidden, "n_hidden": mlp.n_hidden,
                "d_embed": mlp.d_embed, "n_cities": mlp.n_cities},
               run_dir / "ckpt_final.pt")
    # `net.pt` is a *dict* of state_dict plus the shape metadata needed to rebuild the
    # module -- the format `scripts/probe_residual.py:collect_pair_mlp` expects, and the
    # same one `scripts/train_pair_mlp.py` writes. Not a pickled module: `Net` is a
    # local class inside `PairMLP._build`, so pickling it by reference is impossible
    # (`AttributeError: Can't pickle local object`), and it would not match the
    # consumer's format even if it were.
    torch.save({"net": net.state_dict(),
                "hidden": mlp.hidden, "n_hidden": mlp.n_hidden,
                "d_embed": mlp.d_embed, "n_cities": mlp.n_cities,
                "y_mean": mlp.y_mean, "y_std": mlp.y_std},
               run_dir / "net.pt")
    np.save(run_dir / "embedding_table.npy", mlp.embedding_table)
    np.savez_compressed(run_dir / "embedding.npz", embed=mlp.embedding_table)
    (run_dir / "history.json").write_text(json.dumps(history, indent=2))
    print(f"done in {time.time() - t0:.0f}s -> {run_dir}")
    return mlp
