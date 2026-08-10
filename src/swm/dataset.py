"""
Shards -> batches (§3.5).

Holds the whole corpus in memory as padded arrays. At the pilot scale (50k examples,
n_max 50) that is a few hundred MB, so there is no reason to stream and every reason not
to: the representation analysis in §7 wants random access to arbitrary examples.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .splits import SplitSpec, heldout_mask


@dataclass
class Corpus:
    city_ids: np.ndarray        # [E, n_max] int32, -1 padded
    n: np.ndarray               # [E] int16
    source_pos: np.ndarray      # [E] int16
    log_dist: np.ndarray        # [E, n_max] float32, nan where not labelled
    gc_km: np.ndarray           # [E, n_max] float32
    valid: np.ndarray           # [E, n_max] bool -- reachable, non-source, non-pad
    density_stratum: np.ndarray
    window_radius_km: np.ndarray
    median_nn_km: np.ndarray
    max_detour: np.ndarray
    meta: dict

    @property
    def n_examples(self) -> int:
        return len(self.n)

    @property
    def n_max(self) -> int:
        return self.city_ids.shape[1]

    @property
    def n_cities(self) -> int:
        return int(self.meta.get("n_cities", self.city_ids.max() + 1))

    def pad_mask(self) -> np.ndarray:
        """[E, n_max] True where the position is a real token."""
        return self.city_ids >= 0

    def source_mask(self) -> np.ndarray:
        m = np.zeros_like(self.city_ids, dtype=bool)
        m[np.arange(self.n_examples), self.source_pos.astype(np.int64)] = True
        return m

    def subset(self, idx: np.ndarray) -> "Corpus":
        idx = np.asarray(idx, dtype=np.int64)
        return Corpus(
            city_ids=self.city_ids[idx], n=self.n[idx],
            source_pos=self.source_pos[idx], log_dist=self.log_dist[idx],
            gc_km=self.gc_km[idx], valid=self.valid[idx],
            density_stratum=self.density_stratum[idx],
            window_radius_km=self.window_radius_km[idx],
            median_nn_km=self.median_nn_km[idx], max_detour=self.max_detour[idx],
            meta=self.meta)

    # -- normalization (fit on train, never refit at eval) ---------------
    def label_stats(self) -> tuple[float, float]:
        y = self.log_dist[self.valid]
        return float(y.mean()), float(y.std())


def load_corpus(tag_dir: Path) -> Corpus:
    shards = sorted(Path(tag_dir).glob("shard_*.npz"))
    if not shards:
        raise FileNotFoundError(f"no shards in {tag_dir}")

    parts = [dict(np.load(s)) for s in shards]
    n_max = max(p["city_ids"].shape[1] for p in parts)

    def cat(key, pad_value):
        out = []
        for p in parts:
            a = p[key]
            if a.ndim == 2 and a.shape[1] < n_max:
                pad = np.full((a.shape[0], n_max - a.shape[1]), pad_value, dtype=a.dtype)
                a = np.concatenate([a, pad], axis=1)
            out.append(a)
        return np.concatenate(out, axis=0)

    meta_path = shards[0].with_suffix(".meta.json")
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}

    # Provenance: every shard must agree on the city index and water mask.
    hashes = set()
    for s in shards:
        mp = s.with_suffix(".meta.json")
        if mp.exists():
            m = json.loads(mp.read_text())
            hashes.add((m.get("city_index_sha256"), m.get("water_sha256")))
    if len(hashes) > 1:
        raise ValueError(
            f"shards in {tag_dir} were generated against different inputs: {hashes}. "
            "Do not mix them -- regenerate the corpus.")

    return Corpus(
        city_ids=cat("city_ids", -1), n=np.concatenate([p["n"] for p in parts]),
        source_pos=np.concatenate([p["source_pos"] for p in parts]),
        log_dist=cat("log_dist", np.nan), gc_km=cat("gc_km", np.nan),
        valid=cat("valid", False),
        density_stratum=np.concatenate([p["density_stratum"] for p in parts]),
        window_radius_km=np.concatenate([p["window_radius_km"] for p in parts]),
        median_nn_km=np.concatenate([p["median_nn_km"] for p in parts]),
        max_detour=np.concatenate([p["max_detour"] for p in parts]),
        meta=meta)


# --------------------------------------------------------------------------

@dataclass
class Batches:
    """
    Materialized training tensors. `loss_mask` is `valid` minus the Split-B pairs:
    those positions contribute exactly zero gradient (asserted in tests).
    """
    corpus: Corpus
    spec: SplitSpec
    heldout: np.ndarray         # [E, n_max] Split-B positions
    y_mean: float
    y_std: float

    @property
    def loss_mask(self) -> np.ndarray:
        return self.corpus.valid & ~self.heldout

    def normalized_labels(self) -> np.ndarray:
        y = np.where(self.corpus.valid, self.corpus.log_dist, 0.0)
        return ((y - self.y_mean) / self.y_std).astype(np.float32)


def prepare(corpus: Corpus, spec: SplitSpec) -> Batches:
    hold = heldout_mask(corpus.city_ids, corpus.source_pos, spec)
    train_idx = np.setdiff1d(np.arange(corpus.n_examples), spec.eval_example_idx)
    train_valid = corpus.valid[train_idx] & ~hold[train_idx]
    y = corpus.log_dist[train_idx][train_valid]
    return Batches(corpus=corpus, spec=spec, heldout=hold,
                   y_mean=float(y.mean()), y_std=float(y.std()))


def iter_batches(corpus: Corpus, indices: np.ndarray, batch_size: int,
                 rng: np.random.Generator | None = None, shuffle: bool = True,
                 bucket: bool = True):
    """
    Yield arrays of example indices, optionally bucketed by set size so that padding
    waste stays low. Bucketing changes which examples share a batch, never which
    examples exist, so it does not interact with the splits.
    """
    idx = np.asarray(indices, dtype=np.int64)
    if bucket:
        order = np.argsort(corpus.n[idx], kind="stable")
        idx = idx[order]
    batches = [idx[s:s + batch_size] for s in range(0, len(idx), batch_size)]
    if shuffle:
        rng = rng or np.random.default_rng(0)
        rng.shuffle(batches)
        batches = [b[rng.permutation(len(b))] for b in batches]
    yield from batches
