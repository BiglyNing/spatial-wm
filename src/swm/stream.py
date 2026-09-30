"""
Fresh-per-batch example generation (§28d).

The pipeline until now generated a corpus once, saved it, and trained over it for many
epochs -- 43.3 of them at the selected operating point (§27d). Every example was
therefore seen dozens of times, and the Split A / Split B gap that was read as
representational was partly example-level memorisation of a specific (subset, source)
draw. Fresh-per-batch removes that mechanism *by construction* rather than by
measurement: no example is ever drawn twice, so there is nothing to memorise at the
example level and Split A becomes automatic.

What is held fixed and what is drawn fresh:

  fixed   the window centres, and the split of them into train and held-out. A centre
          is a place, and holding the set fixed is what makes "a region the model has
          never trained on" a statement one can actually make. Resampling centres
          every batch would make the train/held-out distinction meaningless.
  fresh   everything else -- which cities are drawn from the window, which is the
          source, and therefore every label. Two examples from one centre differ in
          their stepping stones, which is precisely the variation the task is about.

The pair-level question (Split B) does not answer itself this way and is not handled
here: a pair mask has to be applied at draw time rather than to a fixed corpus, and
that is a separate change with its own semantics (§27f item 4).

Throughput. Workers are separate processes, each with its own `Generator`, its own RNG
stream and its own read-only handle on the water cache. Nothing is shared and nothing
is written, so there is no lock and no NFS sqlite writer problem (§2.3).
"""

from __future__ import annotations

import multiprocessing as mp
import queue
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .cities import CityIndex
from .generate import GenConfig, Generator, WindowScales
from .geo import WaterMask, WetCache
from .graph import EdgeRules


@dataclass
class StreamSpec:
    """Everything a worker needs to reconstruct the generator identically."""
    cities_path: Path
    cache_dir: Path
    raw_dir: Path
    wet_cache_path: Path
    rules: EdgeRules
    cfg: GenConfig
    centres: np.ndarray
    window_scales_stem: str | None = None
    pair_holdout: dict | None = None      # PairHoldout.as_dict(), or None for no Split B
    aux: dict | None = None               # AuxSpec.as_dict() -- cross-region auxiliary
                                          # examples mixed into the TRAINING stream only
                                          # (Task 43 Stage 2). Never into an eval set:
                                          # the exam has to be identical across arms or
                                          # the arms are not comparable at all.
    aux_edges_path: str | None = None
    aux_dist_path: str | None = None
    aux_region_path: str | None = None
    batch_size: int = 256
    n_max: int = 250
    seed: int = 0
    n_workers: int = 20
    queue_batches: int = 8          # per-worker queue depth, in batches
    resolution: str = "50m"

    def as_dict(self) -> dict:
        return {"cities_path": str(self.cities_path),
                "wet_cache_path": str(self.wet_cache_path),
                "edge_rules": self.rules.as_dict(), "gen_config": self.cfg.as_dict(),
                "n_centres": int(len(self.centres)),
                "centres_sha": _sha_of(self.centres),
                "window_scales": self.window_scales_stem,
                "pair_holdout": self.pair_holdout, "aux": self.aux,
                "batch_size": self.batch_size, "n_max": self.n_max,
                "seed": self.seed, "n_workers": self.n_workers}


def _sha_of(a: np.ndarray) -> str:
    import hashlib
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


def pack(examples, n_max: int) -> dict:
    """Examples -> the padded arrays `Corpus` uses, for one batch."""
    B = len(examples)
    out = {
        "city_ids": np.full((B, n_max), -1, np.int32),
        "log_dist": np.full((B, n_max), np.nan, np.float32),
        "gc_km": np.full((B, n_max), np.nan, np.float32),
        "valid": np.zeros((B, n_max), bool),
        "held_b": np.zeros((B, n_max), bool),
        "n": np.zeros(B, np.int16),
        "source_pos": np.zeros(B, np.int16),
        "density_stratum": np.zeros(B, np.int8),
        "window_radius_km": np.zeros(B, np.float32),
        "median_nn_km": np.zeros(B, np.float32),
        "max_detour": np.zeros(B, np.float32),
    }
    for i, e in enumerate(examples):
        k = len(e.city_ids)
        out["city_ids"][i, :k] = e.city_ids
        out["log_dist"][i, :k] = e.log_dist
        out["gc_km"][i, :k] = e.gc_km
        out["valid"][i, :k] = e.valid
        out["held_b"][i, :k] = e.held_b
        out["n"][i] = k
        out["source_pos"][i] = e.source_pos
        out["density_stratum"][i] = e.density_stratum
        out["window_radius_km"][i] = e.window_radius_km
        out["median_nn_km"][i] = e.median_nn_km
        out["max_detour"][i] = e.max_detour
    return out


def build_generator(spec: StreamSpec, worker_id: int, centres=None) -> Generator:
    """Construct one worker's generator. Also used single-process, for eval draws."""
    index = CityIndex.load(spec.cities_path)
    water = WaterMask.load_or_build(spec.raw_dir, spec.cache_dir, spec.resolution)
    cache = WetCache.for_frame(spec.wet_cache_path, water, index, spec.cache_dir)
    # Streaming workers must not write: 20 processes appending to one sqlite file on
    # NFS is the exact configuration §2.3 warns about. Misses are still computed
    # correctly, they are just memoised in-process and dropped at exit. At the
    # selected point the hit rate is 100.0%, so this costs nothing.
    cache.readonly = True
    ws = (WindowScales.load(spec.window_scales_stem, spec.cfg.radius_km_lo,
                            spec.rules.cap_c)
          if spec.window_scales_stem else None)
    ph = None
    if getattr(spec, "pair_holdout", None):
        from .splits import PairHoldout
        ph = PairHoldout.from_dict(spec.pair_holdout)
    # Each worker gets a disjoint, reproducible RNG stream keyed on (seed, worker).
    seed = int(np.random.SeedSequence([spec.seed, worker_id]).generate_state(1)[0])
    gen = Generator(index, cache, spec.rules, spec.cfg, seed=seed,
                    window_scales=ws, pair_holdout=ph,
                    centres=spec.centres if centres is None else centres)
    if getattr(spec, "aux", None):
        from .crossregion import AuxGenerator, AuxSpec
        aspec = AuxSpec.from_dict(spec.aux)
        region = np.load(spec.aux_region_path)["region"]
        gen = MixedGenerator(
            gen,
            AuxGenerator(index, cache, spec.rules, aspec,
                         centres=spec.centres if centres is None else centres,
                         region=region, edges_path=spec.aux_edges_path,
                         dist_path=spec.aux_dist_path, seed=seed ^ 0x5EED),
            aspec.frac, seed=seed)
    return gen


class MixedGenerator:
    """
    Draws from the main generator, substituting an auxiliary example with probability
    `frac`.

    **`frac` is not the realized mix, and the difference is not small.** The substitution
    happens per *call*: with probability `frac` an auxiliary example is drawn (and
    `AuxGenerator.draw` retries internally, so it almost always yields one), otherwise a
    main attempt is made and may be rejected, in which case the call yields nothing. Main
    attempts are therefore discounted by their acceptance rate and auxiliary ones are
    not, so

        realized = frac / (frac + (1 - frac) * p_accept_main)

    which at frac=0.05 and p_accept_main=0.779 gives **6.33%**, measured. To hit a target
    realized share r, pass frac = r * p / (1 - r + r * p) with p = p_accept_main; for
    r=0.05 that is 0.0394. Callers that need an exact mix must calibrate, and every run
    records what it actually got in `mix.json` -- the realized figure is the one to
    report (§26c's rule that a number is quoted with the arm it was measured on).

    An auxiliary draw that exhausts its own attempt budget falls through to a main
    example rather than returning None, so a starved auxiliary type slows the stream
    instead of silently reducing the mix.
    """

    def __init__(self, main, aux, frac: float, seed: int = 0):
        self.main, self.aux, self.frac = main, aux, float(frac)
        self.rng = np.random.default_rng(seed ^ 0xA17)
        self.n_main = 0
        self.n_aux = 0

    @property
    def stats(self):
        return self.main.stats

    def attempt(self):
        if self.frac > 0 and self.rng.random() < self.frac:
            ex = self.aux.draw()
            if ex is not None:
                self.n_aux += 1
                return ex
        ex = self.main.attempt()
        if ex is not None:
            self.n_main += 1
        return ex


def _worker(spec: StreamSpec, worker_id: int, q: mp.Queue, stop: "mp.Event"):
    try:
        gen = build_generator(spec, worker_id)
        buf = []
        while not stop.is_set():
            ex = gen.attempt()
            if ex is None:
                continue
            buf.append(ex)
            if len(buf) >= spec.batch_size:
                batch = pack(buf, spec.n_max)
                batch["_worker"] = worker_id
                batch["_attempted"] = gen.stats.attempted
                batch["_accepted"] = gen.stats.accepted
                if isinstance(gen, MixedGenerator):
                    # The realized mix, not the requested one. §31c measured the two
                    # acceptance rates as different, so these must be observed.
                    batch["_n_aux"] = gen.n_aux
                    batch["_n_main"] = gen.n_main
                    batch["_aux_attempted"] = gen.aux.attempted
                    batch["_aux_accepted"] = gen.aux.accepted
                    batch["_aux_pairs"] = dict(gen.aux.pair_tally)
                buf = []
                while not stop.is_set():
                    try:
                        q.put(batch, timeout=1.0)
                        break
                    except queue.Full:
                        continue
    except Exception as exc:                       # surface, never hang the consumer
        import traceback
        try:
            q.put({"_error": f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"},
                  timeout=5.0)
        except Exception:
            pass


class FreshBatches:
    """
    An iterator of freshly generated batches.

    Usage is `with FreshBatches(spec) as stream: for batch in stream: ...` -- the
    context manager is not optional, because the worker processes outlive an
    un-closed iterator.
    """

    def __init__(self, spec: StreamSpec):
        self.spec = spec
        self.ctx = mp.get_context("spawn")
        self.q: mp.Queue = self.ctx.Queue(maxsize=spec.queue_batches * spec.n_workers)
        self.stop = self.ctx.Event()
        self.procs: list = []
        self.batches_out = 0
        self.wait_s = 0.0
        self._started = time.time()
        self.last_batch_t = self._started
        # §44b watchdog. `poll_s` is how often a blocked consumer wakes to check that its
        # workers still exist; `starve_limit_s` is how long zero batches is tolerated
        # before the run is declared void. 15 min is ~3,200 batches at the operating
        # point's 3.6 it/s, so it cannot fire on a merely slow host.
        self.poll_s = 30.0
        self.starve_limit_s = 900.0

    def start(self) -> "FreshBatches":
        for w in range(self.spec.n_workers):
            p = self.ctx.Process(target=_worker,
                                 args=(self.spec, w, self.q, self.stop), daemon=True)
            p.start()
            self.procs.append(p)
        return self

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.close()
        return False

    def close(self) -> None:
        self.stop.set()
        for p in self.procs:
            p.join(timeout=5.0)
            if p.is_alive():
                p.terminate()
        self.procs = []

    def __iter__(self):
        # §44b: `self.q.get()` used to block with no timeout and no liveness check. A
        # t39_d128 trainer spent SIX DAYS on one 5h37m job that way -- its workers had
        # stopped producing, the consumer blocked forever, and because nothing watches an
        # un-progressing run it looked exactly like a slow host. A stalled generator is
        # now a loud failure, not a silent one.
        while True:
            t = time.perf_counter()
            batch, starved = None, 0.0
            while batch is None:
                try:
                    batch = self.q.get(timeout=self.poll_s)
                except queue.Empty:
                    starved += self.poll_s
                    alive = sum(bool(p.is_alive()) for p in self.procs)
                    if alive == 0:
                        self.close()
                        raise RuntimeError(
                            f"all {len(self.procs)} generation workers are dead and the "
                            f"queue is empty after {starved:.0f}s. The run is void.")
                    if starved >= self.starve_limit_s:
                        self.close()
                        raise RuntimeError(
                            f"generation starved for {starved:.0f}s with {alive} of "
                            f"{len(self.procs)} workers alive and no batch produced "
                            f"(limit {self.starve_limit_s:.0f}s). A healthy run at this "
                            f"operating point consumes ~3 batches/s. The run is void.")
            self.wait_s += time.perf_counter() - t
            if "_error" in batch:
                self.close()
                raise RuntimeError("generation worker failed:\n" + batch["_error"])
            self.batches_out += 1
            self.last_batch_t = time.time()
            yield batch

    # -- diagnostics ----------------------------------------------------
    @property
    def stall_fraction(self) -> float:
        """
        Share of consumer wall-clock spent blocked on the queue.

        This is the number that decides whether fresh-per-batch is free. If it is
        near zero the generator is keeping ahead of the GPU and streaming costs
        nothing; if it climbs, the workers are the bottleneck and the step time is
        being set by generation rather than by the model.
        """
        el = time.time() - self._started
        return self.wait_s / el if el > 0 else 0.0


def split_centres(n_centres: int, holdout_frac: float, seed: int = 0):
    """
    Partition centre ids into (train, heldout).

    Held out by *centre*, not by example. Under fresh-per-batch an example-level split
    is vacuous -- every example is already unseen -- so the meaningful generalisation
    question becomes whether the model handles a window it never trained on at all.
    """
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_centres)
    k = int(round(holdout_frac * n_centres))
    return np.sort(perm[k:]), np.sort(perm[:k])


def draw_frozen_eval(spec: StreamSpec, centres: np.ndarray, n_examples: int,
                     seed: int = 12345) -> dict:
    """
    Draw an evaluation set once and freeze it.

    Eval must not be fresh: a metric measured on different examples at every
    checkpoint moves for two reasons at once and the training curve stops being
    readable. So the *training* stream is fresh and the eval set is fixed, which is
    the opposite of the saved-corpus arrangement and the right way round.
    """
    gspec = StreamSpec(**{**spec.__dict__, "seed": seed, "centres": np.asarray(centres)})
    gen = build_generator(gspec, worker_id=0, centres=np.asarray(centres))
    out = []
    while len(out) < n_examples:
        ex = gen.attempt()
        if ex is not None:
            out.append(ex)
    return pack(out, spec.n_max)


def corpus_from_packed(batch: dict, meta: dict | None = None):
    """
    Wrap a packed batch as a `Corpus`.

    Frozen eval sets are packed batches, but everything downstream -- `build_triplets`,
    `evaluate`, `predict_corpus`, the probes -- speaks `Corpus`. Rather than teach each
    of them a second input format, the eval set becomes one. That also keeps the
    streaming regime scored by *exactly* the same code as the saved-corpus regime,
    which is the precondition for comparing the two at all (§11's like-for-like rule).
    """
    from .dataset import Corpus
    return Corpus(
        city_ids=batch["city_ids"], n=batch["n"], source_pos=batch["source_pos"],
        log_dist=batch["log_dist"], gc_km=batch["gc_km"], valid=batch["valid"],
        density_stratum=batch["density_stratum"],
        window_radius_km=batch["window_radius_km"],
        median_nn_km=batch["median_nn_km"], max_detour=batch["max_detour"],
        meta=meta or {})


def save_packed(path: Path, batch: dict, meta: dict | None = None) -> None:
    """Freeze an eval set to disk so every seed and every run is scored on one exam."""
    import json
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{k: v for k, v in batch.items()
                                 if not k.startswith("_")})
    if meta is not None:
        path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2))


def load_packed(path: Path) -> dict:
    return {k: v for k, v in np.load(path).items()}
