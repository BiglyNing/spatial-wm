"""
Train / evaluation splits (§4.3).

Two split axes, which the proposal's phrase "held-out pairs" conflates and which have
different comparators:

  Split A -- held-out CONTEXTS. The pair (i, j) is supervised somewhere in training, but
    this particular subset is new. The set-blind oracle is well defined here (it has seen
    the pair), so this is where "model minus oracle" -- the headline quantity -- is
    measurable.

  Split B -- held-out PAIRS. (i, j) is never supervised anywhere; those readout positions
    are masked out of the training loss. A memorizer scores at chance, which is exactly
    the §10 defence. But the set-blind oracle is *degenerate* here: it has no group for
    the pair and can only fall back to a global mean. The comparators on Split B are
    haversine, retrieval, and the pair MLP.

Reporting these as one number invites a challenge that would land. Keep them apart.

Held-out *cities* are impossible under discrete per-city embeddings -- the proposal
states this as the accepted cost of prioritizing the induced-coordinate claim.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


def _pair_key(i: int, j: int) -> tuple[int, int]:
    return (i, j) if i < j else (j, i)


@dataclass
class SplitSpec:
    """
    Which pairs are withheld from supervision (Split B), and which example indices are
    reserved for evaluation (Split A).
    """
    heldout_pairs: set[tuple[int, int]]
    eval_example_idx: np.ndarray        # Split A: examples never trained on
    n_cities: int
    pair_frac: float
    eval_frac: float
    seed: int

    def is_heldout_pair(self, i: int, j: int) -> bool:
        return _pair_key(i, j) in self.heldout_pairs

    # -- persistence ----------------------------------------------------
    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "n_cities": self.n_cities,
            "pair_frac": self.pair_frac,
            "eval_frac": self.eval_frac,
            "seed": self.seed,
            "heldout_pairs": sorted(self.heldout_pairs),
            "eval_example_idx": self.eval_example_idx.tolist(),
        }
        path.write_text(json.dumps(payload))

    @classmethod
    def load(cls, path: Path) -> "SplitSpec":
        d = json.loads(path.read_text())
        return cls(heldout_pairs={tuple(p) for p in d["heldout_pairs"]},
                   eval_example_idx=np.asarray(d["eval_example_idx"], dtype=np.int64),
                   n_cities=d["n_cities"], pair_frac=d["pair_frac"],
                   eval_frac=d["eval_frac"], seed=d["seed"])

    def hash(self) -> str:
        h = hashlib.sha256()
        h.update(repr(sorted(self.heldout_pairs)).encode())
        h.update(self.eval_example_idx.tobytes())
        return h.hexdigest()


def make_splits(n_cities: int, n_examples: int, pair_frac: float = 0.05,
                eval_frac: float = 0.10, seed: int = 0) -> SplitSpec:
    """
    Draw Split B pairs and Split A example indices.

    Split B is drawn over the *city pair space*, not over observations, so that a
    withheld pair is withheld everywhere it appears -- that is what makes a memorizer
    score at chance rather than merely at reduced accuracy.
    """
    rng = np.random.default_rng(seed)

    total_pairs = n_cities * (n_cities - 1) // 2
    n_hold = int(round(pair_frac * total_pairs))
    # Sample without materializing the full pair list: draw linear indices into the
    # upper triangle and invert. n_cities is ~10^3 here, so total_pairs is ~10^5-10^6
    # and this stays cheap either way, but the inversion keeps it O(n_hold).
    chosen = rng.choice(total_pairs, size=n_hold, replace=False)
    heldout = set()
    for lin in chosen:
        # invert the row-major upper-triangle index
        i = int(n_cities - 2 - np.floor(
            np.sqrt(-8 * lin + 4 * n_cities * (n_cities - 1) - 7) / 2.0 - 0.5))
        j = int(lin + i + 1 - i * (2 * n_cities - i - 1) // 2)
        if 0 <= i < j < n_cities:
            heldout.add((i, j))

    n_eval = int(round(eval_frac * n_examples))
    eval_idx = np.sort(rng.choice(n_examples, size=n_eval, replace=False))

    return SplitSpec(heldout_pairs=heldout, eval_example_idx=eval_idx,
                     n_cities=n_cities, pair_frac=pair_frac, eval_frac=eval_frac,
                     seed=seed)


def heldout_mask(city_ids: np.ndarray, source_pos: np.ndarray,
                 spec: SplitSpec) -> np.ndarray:
    """
    [E, n_max] boolean: True where the (source, destination) pair is in Split B and the
    readout position must be masked out of the training loss.
    """
    E, n_max = city_ids.shape
    mask = np.zeros((E, n_max), dtype=bool)
    if not spec.heldout_pairs:
        return mask
    for e in range(E):
        s_id = int(city_ids[e, int(source_pos[e])])
        for t in range(n_max):
            t_id = int(city_ids[e, t])
            if t_id < 0:
                continue
            if _pair_key(s_id, t_id) in spec.heldout_pairs:
                mask[e, t] = True
    return mask


# --------------------------------------------------------------------------
# Draw-time Split B (§30)
# --------------------------------------------------------------------------

_SM64_A = np.uint64(0x9E3779B97F4A7C15)
_SM64_B = np.uint64(0xBF58476D1CE4E5B9)
_SM64_C = np.uint64(0x94D049BB133111EB)
_S30, _S27, _S31 = np.uint64(30), np.uint64(27), np.uint64(31)


def _splitmix64(x: np.ndarray) -> np.ndarray:
    """Vectorised splitmix64 finaliser: uniform 64-bit mixing of an integer key."""
    z = (x + _SM64_A).astype(np.uint64)
    z = ((z ^ (z >> _S30)) * _SM64_B).astype(np.uint64)
    z = ((z ^ (z >> _S27)) * _SM64_C).astype(np.uint64)
    return (z ^ (z >> _S31)).astype(np.uint64)


class PairHoldout:
    """
    Split B as a *rule* rather than a set, so it can be applied at draw time (§30).

    The saved-corpus `SplitSpec` materialises the withheld pairs. At the selected point
    that is 5% of C(9,521, 2) = 2.27M tuples -- a ~300 MB Python set that would have to
    be pickled into all 20 generation workers, and re-pickled for every run. Worse, it
    is *state*: two runs agree only if they load the same file.

    A hash rule has neither problem. `(i, j)` is withheld iff a mixed 64-bit hash of the
    unordered pair, salted by `seed`, falls below `frac` of the range. That is O(1),
    stateless, identical in every worker and on every host by construction, and
    reproducible from `(n_cities, frac, seed)` alone.

    The property that matters is unchanged and is what makes Split B evidence about
    *pair-level* memorisation: a withheld pair is withheld **everywhere it appears**, in
    every subset, for the whole run. A model that has memorised pairs scores at chance
    on them; a model assembling distance from context does not.
    """

    def __init__(self, n_cities: int, frac: float = 0.05, seed: int = 0):
        if not 0.0 <= frac < 1.0:
            raise ValueError(f"frac must be in [0, 1), got {frac}")
        self.n_cities = int(n_cities)
        self.frac = float(frac)
        self.seed = int(seed)
        self._thresh = np.uint64(int(self.frac * float(2 ** 64)))
        self._salt = _splitmix64(np.array([self.seed], dtype=np.uint64))[0]

    def held(self, i, j) -> np.ndarray:
        """
        Boolean array: is the unordered pair (i, j) withheld?

        Order-independent by construction -- the key is built from (min, max), so
        `held(a, b) == held(b, a)` and a pair cannot be withheld in one direction only.
        """
        i = np.asarray(i, dtype=np.int64)
        j = np.asarray(j, dtype=np.int64)
        lo = np.minimum(i, j).astype(np.uint64)
        hi = np.maximum(i, j).astype(np.uint64)
        key = (lo * np.uint64(self.n_cities) + hi) ^ self._salt
        return _splitmix64(key) < self._thresh

    def mask_for_example(self, city_ids: np.ndarray, source_pos: int) -> np.ndarray:
        """[n] boolean over destinations: True where this position is Split B."""
        src = int(city_ids[int(source_pos)])
        m = self.held(np.full(len(city_ids), src, dtype=np.int64),
                      np.asarray(city_ids, dtype=np.int64))
        m[int(source_pos)] = False          # the source is never a destination
        return m

    def as_dict(self) -> dict:
        return {"n_cities": self.n_cities, "frac": self.frac, "seed": self.seed,
                "rule": "splitmix64(min*n+max ^ salt) < frac*2**64"}

    @classmethod
    def from_dict(cls, d: dict) -> "PairHoldout":
        return cls(n_cities=d["n_cities"], frac=d["frac"], seed=d["seed"])
