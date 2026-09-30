# Implicit Spatial World Models from Distance Supervision — Implementation Plan

Working repo: `/bigtemp/rnx2bc/spatial-wm/`
Companion to `spatial-world-model-outline.pdf`. This document translates the proposal
into modules, data schemas, run commands, and *gates* — checkpoints that must pass
before the next phase starts.

---

## 0. Orientation

### 0.1 What is actually being built

Four artifacts, in dependency order:

1. **A label generator.** Given a set of cities, a water mask, and edge rules, produce
   shortest-travel-distance labels. This is a geometry/graph problem, not an ML problem,
   and it is where most of the engineering risk lives.
2. **A set-to-distance transformer.** Encoder-only, no positional encodings, discrete
   per-city embeddings, shared linear head over log distance.
3. **A baseline suite** whose job is to make the model's number mean something —
   above all the set-blind oracle.
4. **A representation-analysis harness** (label-free structure → probes → causal edits).

### 0.2 The single sentence the paper has to earn

> The model beats the set-blind oracle on adversarial triplets, and the embedding table
> linearly decodes to 3D position, and displacing an embedding along the decoded
> direction moves predictions the way relocating the city would.

Every phase below exists to make one clause of that sentence defensible.

### 0.3 Repo layout

```
spatial-wm/
├── IMPLEMENTATION.md          ← this file
├── configs/                   YAML run configs (one per experiment)
├── data/
│   ├── raw/                   GeoNames dump, Natural Earth shapefiles (pinned, hashed)
│   ├── cache/                 water-crossing cache (sqlite), city index (parquet)
│   └── examples/              generated example shards (.npz / .arrow)
├── src/swm/
│   ├── geo.py                 geodesy, densification, antimeridian, water crossing
│   ├── cities.py              GeoNames load, dedup, index, density strata
│   ├── graph.py               edge admissibility, Dijkstra, detour ratios, exposure
│   ├── generate.py            example sampling + acceptance filter
│   ├── splits.py              Split A (contexts) / Split B (pairs) — see §4.3
│   ├── dataset.py             shards → padded batches, split masks
│   ├── model.py               set transformer
│   ├── train.py               training loop
│   ├── baselines.py           haversine, set-blind oracle, pair MLP, retrieval, graph oracle
│   ├── evaluate.py            adversarial triplets, Spearman, MAE, stratification
│   ├── probes.py              linear / MLP probes, Procrustes, controls
│   ├── recover.py             MDS, Isomap, behavioural reconstruction, path recovery
│   └── intervene.py           embedding substitution, vector displacement, gradient edit
├── scripts/                   thin CLI entry points (one job each)
│   ├── download_data.py       fetch + hash GeoNames and Natural Earth
│   ├── build_dataset.py       city index → water mask → shards
│   ├── diagnose.py            Gate G2
│   ├── sweep_corpus.py        corpus sizing sweep (see §3.6)
│   ├── run_baselines.py       Gate G3 + the baseline table + the barrier key
│   ├── train_model.py         train and score against the baselines
│   ├── train_pair_mlp.py      the set-blind pair-MLP baseline (§5)
│   └── score_seeds.py         re-score checkpoints, aggregate seeds (§4.2)
├── tools/gpuscan.py           fleet GPU survey + host picker
├── runs/                      checkpoints, logs, metrics (one dir per run id)
└── tests/                     unit + property tests (see §11)
```

---

## 1. Environment

`base` conda has numpy/scipy/sklearn/pandas/networkx/matplotlib but **no torch, no
shapely, no geopandas, no pyproj, no rtree**. Build a dedicated env once; `/u` is shared
NFS so it is visible from every `gpusrv`.

```bash
conda create -y -n swm python=3.11
conda activate swm
# geo stack from conda-forge — pip wheels for GEOS/PROJ are a recurring source of pain
conda install -y -c conda-forge shapely=2.0 pyproj geopandas fiona rtree pyarrow
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install numpy scipy scikit-learn pandas networkx matplotlib tqdm pyyaml \
            einops wandb rich
```

**Pin and record.** Immediately after creating: `conda env export > configs/env.yml`
and `pip freeze > configs/requirements.lock`. Labels are a deterministic function of
shapely/GEOS version *and* the Natural Earth file; both must be in the artifact record.

CUDA note: `gpusrv11` carries 4× Quadro RTX 4000 (8 GB, sm_75). That is plenty for this
model, but 8 GB rules out large batch × large set experiments. Use `tools/gpuscan.py`
to find an A100/A6000 host for the wider sweeps. Install the cu121 wheel — it covers
sm_75 through sm_90.

---

## 2. Phase 1 — Data layer (§3.1)

### 2.1 Points

**Source.** GeoNames `cities15000.zip` / `cities5000.zip` / `cities1000.zip` from
`https://download.geonames.org/export/dump/`. Download once into `data/raw/`, record
the SHA256 and the download date in `data/raw/PROVENANCE.md`. GeoNames is a *rolling*
dump with no version tag — the hash is the only version identifier you will ever get.

**Which threshold.** Start with `cities15000` (~26k worldwide) for the pilot; it keeps
the global graph small enough to iterate on in minutes. The population threshold X is a
knob for the density sweep, not a fixed choice — the proposal is explicit that no
threshold makes density uniform.

**Dedup.** Greedy within ~10 km using `sklearn.neighbors.BallTree(metric='haversine')`
on radians. Sort by population descending, keep the first of any 10 km cluster. This
makes dedup deterministic given the dump — important, because a nondeterministic city
index silently invalidates every cached water computation.

**Output.** `data/cache/cities.parquet` with columns:

| column | type | note |
|---|---|---|
| `city_id` | int32 | **row index into the embedding table** — never reorder |
| `geonameid` | int64 | provenance |
| `name`, `country` | str | reporting only |
| `lat`, `lon` | float64 | degrees |
| `x`, `y`, `z` | float64 | unit-sphere position — the primary probe target |
| `population` | int64 | |
| `nn_dist_km` | float64 | distance to nearest other retained city |
| `density_stratum` | int8 | quantile bin of local density (§2.4) |

`city_id` is the vocabulary. Freeze it before generating any example; write the parquet
hash into every example shard's metadata.

### 2.2 Water mask

**Source.** Natural Earth 1:50m physical, **v5.1.2** (pin the release tag, not "latest"):
`ne_50m_ocean.zip` and `ne_50m_lakes.zip`. Rivers are excluded — bridges.

**Build.** Union ocean + lakes into one `MultiPolygon`, in EPSG:4326. Then:
- `shapely.prepare()` the geometry for fast repeated intersection tests.
- Build an `STRtree` over the individual polygons for the pre-filter.
- Persist as WKB in `data/cache/water_50m.wkb` plus a SHA256; **labels are a
  deterministic function of this file** and the hash goes in every shard's metadata.

**Gate G1 — coastline sanity.** Before anything else, assert:
- Panama isthmus survives: the great-circle segment between two cities straddling the
  isthmus at 1:50m must show a *short* wet length, not an ocean crossing. Concretely,
  Panama City (8.98 N, 79.52 W) → Colón (9.36 N, 79.90 W) must be traversable at W = 50.
- Gibraltar ≈ 14 km wet, Öresund ≈ 4, Dover ≈ 34, Bering ≈ 82. These are the proposal's
  stated calibration points; if they come out wildly different, the densification or the
  degree→km conversion is wrong.
- A pure-land pair (Kansas City → Denver) returns exactly 0 wet km.
- An obvious ocean pair (Lisbon → New York) returns thousands of wet km.

Ship these as `tests/test_water.py`. **Do not proceed past a failing G1.** Every
downstream number is conditioned on the mask being right.

### 2.3 Water crossing computation (§3.3)

The single most performance-critical routine.

```
wet_km(i, j):
  1. densify the great circle i→j into N points (pyproj.Geod.npts);
     N = max(8, ceil(gc_km / 5))          # ~5 km resolution
  2. split the resulting LineString at the antimeridian (|Δlon| > 180 between
     consecutive vertices ⇒ cut and shift)
  3. STRtree query with the segment bbox → candidate water polygons
  4. intersection = line ∩ prepared_water   (skip if bbox query is empty → 0.0)
  5. sum geodesic length of every wet sub-linestring via Geod.geometry_length
  6. return km
```

**Correctness traps, all of which have bitten this exact computation before:**
- Degrees are not kilometres. Never compute length in EPSG:4326 units. Always convert
  with `Geod(ellps='WGS84')`.
- The antimeridian split must happen *before* the intersection, or a Fiji–Samoa pair
  draws a line all the way around the planet.
- 5 km densification is a resolution floor: a strait narrower than ~5 km can be missed
  entirely. That is acceptable for W ≥ 4 km (Öresund) only if you densify adaptively —
  use 1 km spacing when the bbox intersects a coastline polygon at all.
- `prepared` geometries are not picklable; rebuild per worker process.

**Caching.** `data/cache/water.sqlite`, table `wet(i INTEGER, j INTEGER, gc_km REAL,
wet_km REAL, PRIMARY KEY(i,j))` with `i < j` enforced. Symmetric, so store once.

A note on cache sizing that matters for planning: **the global k-NN candidate set is not
sufficient.** Edge locality is computed *within each sampled subset*, so a pair that is
nobody's global k-NN can be a subset k-NN when the subset is sparse. The cache must
therefore accept arbitrary pairs. In practice, because subsets are drawn from geographic
windows, pairs recur heavily and the cache converges fast. Budget: warm the cache with
the global k=16 candidate set first (≈ 26k × 16 / 2 ≈ 200k pairs), then let generation
fill in the rest lazily. Expect the first ~10k examples to be slow and the rest to be
cheap; log cache hit rate so you can see this happening.

**Parallelism.** Embarrassingly parallel over pairs. Use `multiprocessing.Pool` with
each worker holding its own prepared geometry and writing to a per-worker sqlite, merged
at the end. 40 cores on `gpusrv11` — this is a CPU job, run it while GPUs sit idle.

### 2.4 Density strata (RQ4 / H5)

For each city, local density = number of retained cities within 500 km (BallTree radius
query). Bin into terciles or quintiles → `density_stratum`. This label rides along on
every generated example and is the stratification key for §6. Compute it once, on the
frozen city index.

---

## 3. Phase 2 — Example generation (§3.2–3.4)

### 3.1 Sampling procedure

```
sample_example(rng):
  1. centre  ← a city drawn uniformly at random from the index
  2. radius  ← log-uniform on [300, 3000] km
  3. pool    ← all cities within `radius` of `centre`
  4. reject and retry if |pool| < n_min
  5. n       ← uniform integer on [20, 60]
  6. subset  ← n cities sampled uniformly without replacement from `pool`
  7. source  ← one city of `subset`, uniformly at random
  8. build the graph over `subset` only  (§3.2)
  9. labels  ← Dijkstra from `source`, within the subset
 10. apply the acceptance filter (§3.3)
```

Uniform sampling *within* the window (rather than a fixed-count nearest-neighbour draw)
is what preserves the real density contrast: a 500 km window over the Rhine yields a
dense subset, the same window over Patagonia yields a sparse one. Record
`window_radius_km`, `pool_size`, and the subset's median NN distance on every example —
these are the RQ4 covariates.

### 3.2 Graph construction (§3.3)

Over the subset only, edge `(i, j)` exists iff **all three**:

1. **Locality** — `j ∈ kNN(i)` or `i ∈ kNN(j)` (union convention), k default 6.
2. **Relative length cap** — `gc_km(i,j) ≤ α × median_nn_km(subset)`, α default 3.0.
3. **Water budget** — `wet_km(i,j) ≤ W`, W default 50 km.

Edge weight = `gc_km(i, j)` (great-circle length of the hop, water or not — travel
distance is the sum of hop lengths, and the barrier enters through *admissibility*, not
through a cost penalty).

> Keep 2 and 3 orthogonal as the proposal insists: the cap scales with subset density,
> the budget does not. Assert this in code — a unit test that a sparse subset with a huge
> α still cannot cross the Atlantic.

Dijkstra: `scipy.sparse.csgraph.dijkstra` with `return_predecessors=True` on an
`n × n` CSR matrix. n ≤ 60, so this is microseconds; the graph build (k-NN + cache
lookups) dominates.

### 3.3 Acceptance filter

Retain the example iff:
- the source reaches at least `min_reach_frac` (default 0.5) of the subset, **and**
- at least one reachable destination has `detour_ratio = travel_km / gc_km ≥ τ`
  (default 1.3).

  **The justification for this rule was rewritten 2026-08-21 (FINDINGS §24).** It is a
  corpus-density rule, not a barrier rule: 98.8% of accepted examples still clear τ=1.3
  with water removed entirely at n=250 / r=3,000, so it does not certify that a barrier
  did anything. What it does do is cut the share of *stored* examples that carry no
  adversarial triple at all, from 41.9% to 29.1% at the corpus regime, for 1.7% of
  adversarial-triple yield per attempt. It is nearly inert at large n (0.6% of would-be
  accepts rejected at n=250) and should be described as regime-specific.

Log the acceptance rate and the reason for each rejection. A collapsing acceptance rate
under some (k, α, W) combination is information about the parameter, not a nuisance.

### 3.4 On-path exposure

Walk the Dijkstra predecessor array back from every reachable destination; increment a
counter for each *intermediate* city on the path. Accumulate into a global
`exposure[city_id]` tally at generation time (the proposal is explicit that this must be
recorded during generation, not reconstructed later). This feeds the §6 exposure
analysis and tells you which cities to target with extra generation.

### 3.5 Shard format

Write `data/examples/shard_{k:05d}.npz`, ~10k examples each:

| array | shape | dtype | meaning |
|---|---|---|---|
| `city_ids` | `[E, n_max]` | int32 | −1 padded |
| `n` | `[E]` | int16 | true set size |
| `source_pos` | `[E]` | int16 | index *within the set* of the source |
| `log_dist` | `[E, n_max]` | float32 | label; NaN where unreachable/pad/source |
| `gc_km` | `[E, n_max]` | float32 | straight-line, for detour ratios and haversine baseline |
| `valid` | `[E, n_max]` | bool | reachable, non-source, non-pad |
| `density_stratum` | `[E]` | int8 | |
| `window_radius_km` | `[E]` | float32 | |
| `median_nn_km` | `[E]` | float32 | |

Metadata (JSON sidecar): city-index hash, water-mask hash, k, α, W, τ, seed, generator
git commit. **A shard that cannot name the water file that produced it is unusable.**

Labels: `log_dist = log(travel_km)`, with travel_km clamped below at 1.0 km. Standardize
using the *training-shard* mean/std, stored in the run config — never recomputed at eval.

### 3.6 Vocabulary size is not a free parameter — it decides whether the task exists

**This was found empirically on the first smoke run, and it changes the design.**

Running the proposal as literally specified — GeoNames `cities15000`, 22,879 cities after
dedup, windows of 300–3000 km — produces a corpus in which *a labelled pair essentially
never recurs*: 3 repeats out of 6,529 pairs. Two things break as a direct consequence:

1. **The set-blind oracle degenerates to zero error.** It is defined as the mean of a
   pair's labels; with one observation per pair it simply reproduces that observation.
   Measured in-sample MSE was `0.00000`. The proposal's headline quantity — "the gap
   between the oracle and the model" — is then not merely small but *undefined*.
2. **The §10 memorization defence is never exercised.** "The same pair receives different
   labels in different examples" is the load-bearing claim, and at this vocabulary size
   the same pair is never seen twice, so the claim is vacuously true and tests nothing.

The controlling quantity is the size of the **co-occurring pair space** relative to the
number of labelled observations in the corpus. Sweeping it (`scripts/sweep_corpus.py`,
400 examples per config):

| config | distinct pairs | repeat frac | obs/pair | median within-pair σ | detour ≥1.3 | oracle/global MSE |
|---|---|---|---|---|---|---|
| V=22879, r 300–3000 (as proposed) | 12,873 | 0.1% | 1.00 | 0.0145 | 22.0% | 0.0000 |
| V=4000, r 600–4000 | 11,453 | 1.6% | 1.02 | 0.0322 | 22.9% | 0.0008 |
| V=1500, r 1000–5000 | 10,727 | 8.1% | 1.09 | 0.0273 | 24.2% | 0.0043 |
| V=800, r 1500–6000 | 8,146 | 13.6% | 1.16 | 0.0211 | 24.8% | 0.0064 |
| V=400, r 2000–8000 | 4,183 | 21.2% | 1.31 | 0.0157 | 24.4% | 0.0082 |

Two things to read off this table:

- **Detour mass is stable at ~22–25% across every configuration.** The phenomenon the
  paper is about is robust to these choices — it is only the *measurability* of the
  oracle gap that is at risk. So this is a fixable problem, not a fatal one.
- **Repeat fraction is governed by V, but `obs/pair` is governed by corpus size.** At 400
  examples every configuration is undersampled. The requirement is

  > `n_examples × labelled_per_example  ≫  |co-occurring pair space|`

  For V cities and window radius R, the pair space is roughly `V²/2 × P(two cities within
  R)`. At V=800 with 1500–6000 km windows that is order 10⁵ pairs, so ~50k examples
  (≈1.6M labelled observations) gives ~10 observations per pair — enough for the oracle
  to be a real, beatable baseline.

**Recommended pilot configuration:** `--max-cities 800`, radius 1500–6000 km, n ∈ [20,50],
≥50k examples. Window radius must scale roughly as `1/√V`, or the window holds fewer than
`n_min` cities and generation stalls on `empty_window` rejections.

**Confirmed.** That configuration at only 6,000 examples already clears G2:

```
python3 scripts/build_dataset.py --tag v800 --max-cities 800 --examples 6000 \
    --radius-lo 1500 --radius-hi 6000 --n-min 20 --n-max 50
python3 scripts/diagnose.py --tag v800
```

| quantity | V=22879 (as proposed) | V=800, 6k examples |
|---|---|---|
| labelled pairs | 6,532 | 144,150 |
| distinct pairs | 6,529 | 43,114 |
| **pairs recurring** | **0.05%** | **71.6%** |
| median within-pair σ (log) | 0.0085 (~0.9%) | **0.0699 (~7.2%)** |
| detour ≥1.3 | 21.6% | 23.7% |
| **set-blind oracle MSE** | **0.00000** | **0.02231** |
| haversine MSE | 0.05248 | 0.05645 |
| global-mean MSE | 0.93169 | 0.73583 |
| Gate G2 | **FAIL** | **PASS** |

The oracle now sits meaningfully below haversine and meaningfully above zero, which is
exactly the regime the proposal needs: a baseline that is strong, provably optimal for
set-blind methods, and still leaves a gap for set-awareness to win. Generation also runs
at ~70 examples/s once the wet cache is warm (99.6% hit rate), versus 1.2/s cold — so a
50k-example corpus is roughly 15 minutes, not hours.

This is not a departure from the proposal — §4 already lists **vocabulary size** among the
swept parameters. What the measurement adds is that V is not merely a capacity knob: below
a certain corpus-to-pair-space ratio, the central baseline stops existing. Sweep V *upward*
from a working configuration, and report the ratio alongside every V.

A secondary benefit: 800 cities makes the embedding table small enough that the §7 probes,
MDS reconstructions, and the full behavioural distance matrix (n forward passes, §7.1) are
cheap to compute exhaustively rather than on a subsample.

### 3.7 Gate G2 — pre-training diagnostics (§3.4)

**The proposal requires these two distributions before any training run. Treat this as a
hard gate.** `scripts/diagnose.py` must emit:

1. **Detour-ratio distribution** — histogram over all (example, destination) pairs, plus
   the fraction with ratio ≥ 1.3, ≥ 1.5, ≥ 2.0. *Few adversarial triples means the
   phenomenon has been removed, not simplified.* If the mass sits at 1.0, W is too large
   or the window is too small to contain a barrier — fix the generator, not the model.
2. **Per-pair label variance, the ordering flip rate, and the provable set-blind bound**
   — group all (source, dest) pairs across examples; report the distribution of
   within-pair variance of `log_dist` and the fraction of pairs seen more than once.
   *Collapsed variance means the set-blind oracle approaches perfection and the task has
   degenerated into a lookup.*

   **Corrected 2026-08-21 (FINDINGS §22): within-pair variance alone does not detect
   this and must not be used alone.** At n=250 / r=3,000 the provable set-blind bound
   reaches 96.2% — a lookup table beats the trained model — while within-pair sd is 0.118
   against the current corpus's 0.161, and at n=50 and n=100 the sd is *higher* than the
   corpus's while the bound is already 71–78%. Within-pair sd is a marginal quantity
   pooled across windows; what the defence actually rests on is conditional. Report
   alongside it, and gate on these:

   - **ordering flip rate** — over triples occurring in ≥2 subsets, the share of
     occurrences whose ordering differs from that triple's modal ordering. Current
     corpus: 23.6%. Treat a fall below ~15% as a red flag.
   - **provable set-blind bound** — majority ordering per triple, leave-one-out,
     evaluated on adversarial occurrences and tallied over *all* occurrences (see §22e
     for the trap here). Current corpus: 59.5%. **The gate is that this stays well below
     the model's own adversarial accuracy**, since the paper's headline claim is the gap
     between them.

   Remedy, measured rather than assumed: **enlarge the vocabulary** so a smaller fraction
   of each window's pool is drawn (pop≥250k → pop≥100k moves the bound 96.2% → 83.5% at
   n=250). Smaller n works too. Larger windows are nearly neutral, and subsampling
   destinations for supervision does not work at all — it degrades the fitted oracle
   without moving the bound. `scripts/report_label_memorisation.py` computes all of
   these.
3. **Acceptance rate** and rejection reason breakdown.
4. **Set-blind oracle score computed directly from the shards** (§5.2) — you can know the
   ceiling you are beating before training anything.
5. **Water-cache hit rate** and generation throughput, for planning.

Write all five to `runs/<id>/diagnostics.json` + PNG figures. This is the artifact that
justifies the whole design; it belongs in the paper.

---

## 4. Phase 3 — Model and training (§4)

### 4.1 Architecture

```
tokens      : city_ids [B, n_max]
embed       : E[city_ids]                       # [B, n_max, d_model], learned, small init
source flag : h = h + is_source[:, :, None] * s # s is one learned vector
encoder     : L × pre-LN transformer blocks, no positional encoding,
              key_padding_mask from the pad positions
head        : shared Linear(d_model → 1) at every non-source position
loss        : MSE(head(h_i), log_dist_i), masked by `valid` ∧ ¬held_out
```

Details that are not optional:
- **No positional encodings.** Permutation invariance is architectural, per §3.5. Add a
  test that shuffles a set and asserts the outputs permute identically (§11).
- **Small-magnitude embedding init**, e.g. `N(0, 0.02)`. The proposal's predicted long
  plateau is a consequence of random high-dimensional init leaving every city
  near-equidistant; a large init makes the plateau longer.
- **Minimal head.** A single shared linear layer, deliberately, so all computation is
  forced upstream into the residual stream where the probes can see it. Do not "improve"
  this to an MLP without recording it as an ablation.
- Padding must be masked in attention (`key_padding_mask`), and padded positions must be
  excluded from the loss. Both, not either.

Distinguish `d_embed` (the embedding-table width, the quantity the proposal wants small
enough to preclude a lookup but large enough for coordinates) from `d_model` (the
transformer width). If they differ, insert a fixed-shape `Linear(d_embed → d_model)`.
This lets you sweep `d_embed ∈ {3, 4, 8, 16, 32, 64}` without shrinking the network's
compute. **Probes target the `d_embed` table.**

### 4.2 Training

- Optimizer AdamW, lr 3e-4, cosine schedule, warmup 1k steps, weight decay 0.01
  (exclude embeddings from decay — they are the object of study).
- Batch by bucketing similar `n` to limit padding waste.
- **Do not early-stop on a plateau.** §4 predicts a long flat region before the geometry
  collapses out of the random init. Set a fixed generous step budget and checkpoint
  frequently; judge by the final curve, not by patience. Log embedding-table PCA spectrum
  every N steps — you will *see* the collapse happen, and that plot is a paper figure.
- ≥ 3 seeds for every headline number.
- Log per step: train loss, held-out-pair loss, adversarial triplet accuracy on a fixed
  eval set, embedding PCA effective rank, gradient norm.

### 4.3 Splits — read this before writing the splitter

The proposal names "held-out pairs (core), implemented by masking those readout
positions". There is a subtlety with real consequences for §5:

- **Split A — held-out *contexts*.** A pair (i, j) is supervised during training, but the
  evaluation subsets are new. The set-blind oracle is well-defined here (it has seen the
  pair) and this is where "model minus oracle" — the headline quantity — is measurable.
- **Split B — held-out *pairs*.** (i, j) is never supervised anywhere. A memorizer scores
  at chance, which is exactly the §10 defence. But the set-blind oracle is *degenerate*
  here: it has no group for the pair and falls back to a global mean. So on Split B the
  meaningful comparators are haversine, retrieval, and the pair MLP — not the oracle.

**Implement both, report both, and do not conflate them.** The headline
"model beats set-blind oracle" claim lives on Split A; the "not memorization" claim lives
on Split B. Written as one number, they will be challenged and the challenge will land.

Held-out *cities* are impossible under discrete embeddings — the proposal states this as
an accepted cost. Say so in the paper rather than letting a reviewer find it.

Concretely: draw ~5% of all city pairs into the Split-B held-out set before generation;
mask those readout positions everywhere. Split A is a disjoint set of *examples* whose
pairs remain supervised elsewhere.

**Split B has to be reported twice.** Building the Split-B triples from every example
gives a held-out *pair* inside a *seen* context: the queried pair was never supervised,
but the surrounding subset was trained on. Restricting the same construction to Split-A
evaluation examples gives the doubly-held-out number. Both are informative — the first
isolates pair novelty with context novelty held constant, the second holds out both —
and they differ by a lot in practice (§13), so a single figure invites a challenge that
lands. `scripts/run_baselines.py` emits three frozen triplet sets: `split_A`, `split_B`
(held-out pair / seen context), and `split_B_heldctx` (doubly held out). The last is
small by construction — a triple needs *two* held-out destinations in the same held-out
example — so it must always be quoted with its n.

---

## 5. Phase 4 — Baselines (§5)

| baseline | implementation | establishes |
|---|---|---|
| Haversine | predict `gc_km` | 0% on adversarial triplets by construction |
| Set-blind oracle | mean log-label per pair | provable ceiling for any set-blind method |
| Pair MLP | own embedding table, `MLP([e_i; e_j])`, matched param budget | the architecture is doing work |
| Retrieval | nearest training example, copy answer | memorization control |
| Graph oracle | run Dijkstra on the true subset graph | construction check — must score 100% |

### 5.1 Graph oracle is a *bug detector*

It scores 100% on triplets trivially, because it *is* the label-generating process.
Anything below 100% means the eval harness and the generator disagree — different water
mask, stale cache, an off-by-one in `source_pos`. Run it first, every time. It is the
cheapest bug detector in the project.

### 5.2 Two set-blind oracles, because there are two losses

**This is a correction to the proposal, and it changes the headline number.**

§5 names one set-blind oracle and calls it "a provable ceiling for any method ignoring
set membership". The optimality proof given — *an oracle blind to the set sees identical
input each time a pair appears, so must produce identical output, and the mean minimizes
squared error against a spread* — is correct, but it establishes optimality **under
squared error only**. The primary metric (§6.1) is triplet ordering accuracy, a 0-1 loss.
An MSE-optimal regressor is not an accuracy-optimal classifier, so the mean-based oracle
is **not** a ceiling on the metric the paper leads with.

Measured consequence on `main`: the mean-based oracle scores **46.1%** on adversarial
triplets — *below chance*. Reporting "the model beats the oracle by +28 points" therefore
means beating a below-chance baseline, which sounds far stronger than it is.

The fix is to apply the same proof to the right loss. A set-blind method presented with
the triple (a; b, c) sees identical input every time that triple appears, so it must emit
identical output, and the output minimizing 0-1 loss is the **majority observed ordering**:

> count how often `travel(a,b) < travel(a,c)` across all training subsets containing
> a, b and c, and predict the mode.

Implemented as `SetBlindTripletOracle`; ties are scored at 0.5 and uncovered triples are
reported separately, since they measure corpus coverage rather than the ceiling.

**Why the mean-based oracle scores below chance — an identity, not an artefact.** Write
G for the great-circle ordering of a triple (fixed), O for a set-blind method's ordering
(fixed, since it sees identical input every time), and T for the true travel ordering in
a given subset. Selection keeps instances with `T != G`; the method is correct when
`O = T`. Substituting: **on the adversarial subset, accuracy is identically the rate at
which the method's fixed answer disagrees with great-circle ordering.** Verified on
`main`: oracle accuracy 46.1288%, disagreement rate 46.1288%. On non-adversarial triples
the oracle agrees with G 97.3% of the time and scores 97.3% — the selection rule inverts
exactly that. Nothing is "inherited" from haversine.

**Consequence — do not call 52.7% an unconditional ceiling.** The same identity shows
that a set-blind method which *always answers ¬G* scores **100%** on the adversarial
subset (and ~9% overall). So 52.7% bounds only set-blind methods that are optimal on the
**training distribution**, evaluated on a post-hoc selected subset; it is not a bound on
adversarial accuracy in isolation.

**Therefore report the two axes jointly.** The defensible claim is that no set-blind
method occupies the corner the model reaches:

| | adversarial | overall |
|---|---|---|
| best set-blind (majority vote) | 52.7% | 93.7% |
| degenerate always-¬G strategy | 100% | ~9% |
| **model** | **74.2%** | **96.8%** |

A single-number gap on the adversarial metric is gameable by the degenerate strategy; the
joint position is not. This is the form the headline result should take in the paper.

**Measured on `main`, Split A:**

| | adversarial triplets | overall triplets |
|---|---|---|
| mean-based oracle (MSE-optimal) | 46.1% | 93.8% |
| **decision-optimal set-blind ceiling** | **52.7%** | 93.7% |
| coverage / tie rate | 75.7% / 8.3% | 77.6% |

Three things to read off this:

1. **The honest headline is model 74.2% against a distribution-optimal set-blind ceiling
   of 52.7%**, reported jointly with overall accuracy (96.8% vs 93.7%) so the degenerate
   always-¬G strategy is visibly excluded. Weaker-sounding than +28.1, and far more
   defensible.
2. **The metric design is now validated rather than assumed.** "Haversine 0%, chance 50%"
   was an argument; 52.7% is a measurement showing the adversarial set really does bound
   the entire set-blind class near chance.
3. **The two oracles agree on overall triplets (93.8% vs 93.7%) and diverge only on the
   adversarial set.** The loss mismatch bites precisely where the headline lives, which is
   why it has to be fixed rather than noted.

On **Split B** both oracles are undefined, not zero: the pairs are never supervised, so
there is no group to average and no ordering ever observed (measured coverage 0.0%). Use
50% chance as the Split B reference and say so.

**Reporting rule.** Quote the decision-optimal ceiling for ordering metrics and the
mean-based oracle for MSE. Never quote one as a ceiling on the other's metric.

### 5.3 Set-blind oracle (mean-based) computation

Group training examples by queried pair (s, t); prediction is the **mean of that pair's
log labels**. Provably optimal for any set-blind method under squared error: an oracle
blind to the set sees identical input each time the pair appears, so must emit identical
output, and the mean minimizes squared error against a spread.

Implementation: a `dict[(s,t)] → running mean` built in one pass over training shards.
Fall back to the global mean for unseen pairs (and *flag* those predictions, so Split-B
numbers are not silently reported as oracle performance).

**The gap between the oracle and the model is the headline quantity.**

### 5.4 Pair MLP — a baseline whose value is in §7, not in §5

`MLP([e_source ; e_dest]) → log distance` over its own embedding table, hidden width
chosen to match the transformer's parameter count (`scripts/train_pair_mlp.py`). It is
set-blind, so §5.2 binds it: it cannot beat the decision-optimal ordering ceiling, and
near-oracle MSE is the *best* it can do. Measured, it does exactly that — 46.4%
adversarial against the 52.7% ceiling (§13). Its accuracy row is a check, not a contest;
if it ever exceeded the ceiling the split leaked.

The reason to train it is §7.2. It yields a second embedding table, fitted to the same
labels by a model with no notion of a set, to push through the **identical** PCA and
probe pipeline. If a set-blind pair MLP also recovers coordinates, the claim "the
transformer induced a world model" weakens to "distance regression yields coordinates".
That answer must be in hand *before* any probe result on the transformer is interpreted,
which is why this baseline is a prerequisite for §7 rather than a table row.

---

## 6. Phase 5 — Evaluation (§6)

### 6.1 Primary: adversarial triplet accuracy

Build the triplet set from held-out examples:
- anchor `a`, candidates `b`, `c`, all in the same example
- keep the triple iff `sign(travel(a,b) − travel(a,c)) ≠ sign(gc(a,b) − gc(a,c))`
  — straight-line and travel orderings *disagree*
- **margin filter**: require `|travel(a,b) − travel(a,c)| / min(...) ≥ 0.10`
- accuracy = fraction where the model's ordering matches travel

Haversine scores 0% by construction, chance is 50%. Report **margin-stratified**
accuracy (deciles of true margin) — that separates coarse geometry from fine.

Freeze the triplet set to a file at generation time. A metric whose eval set is
regenerated per run is not comparable across runs.

### 6.2 Supporting

Overall triplet accuracy (not only adversarial) · Spearman ρ over destinations
per example · detour-ratio error · log-distance MAE (report in km too, via
`exp`, as the interpretable figure).

### 6.3 Ceiling — not the graph oracle

Regenerate labels at a **different coastline resolution** (Natural Earth 1:10m instead of
1:50m); the fraction of adversarial triples whose ordering *survives* the resolution
change bounds what is achievable. Triples whose answer flips at 1:10m were never
answerable — they encode the mask's arbitrariness, not geography. This needs a second
water cache; budget for it, and build it during Phase 2 while the CPU job is already
running.

### 6.4 Stratified reporting

Every metric, broken out by (split ∈ {train, Split A, Split B, Split B doubly held out})
× (density stratum). Build this into the metrics writer from the start; retrofitting
stratification into a scalar-logging harness is miserable.

**Third key: water-determined vs graph-determined** (`evaluate.water_determined_mask`).
For each triple, rebuild *that same subset's* graph with `EdgeRules(k, alpha, w_km=inf)`,
re-run Dijkstra, and ask whether the b/c ordering flips relative to the labelled W=50
ordering. A flip means water decided the answer; no flip means the sparse k-NN graph
would have produced the same ordering with no barriers anywhere.

This is not a nicer table. §9.2 established that most travel-vs-straight-line
disagreement in this corpus is graph-induced, and §7.1 reads better agreement between
embedding distance and travel distance as evidence that *barrier* structure entered the
representation. Without this key, "the model learned about coastlines" and "the model
learned that the graph is sparse" are the same measurement. The key is computed once and
stored in a **sidecar** next to each frozen triplet file — never inside it, because
cross-run comparability requires those files never to be rewritten.

### 6.5 Exposure analysis

Per-city accuracy vs. **on-path exposure count** (§3.4), not raw appearance count — a
city far from every route gets gradient that says nothing about where it is. Read the
curve:
- flat → the concern is unrealized
- elbow → you have located the supervision threshold empirically
- still rising at the right edge → global undertraining, train longer

Remedy for cities below an elbow is **targeted generation, not deletion**. Deleting them
would bias the density analysis in exactly the direction RQ4 is asking about. This curve
doubles as a result in its own right: how much relational supervision a transformer needs
to place a point.

---

## 7. Phase 6 — Representation analysis (§7)

All of this runs on a **frozen model**: no gradients, no additional supervision.

### 7.1 Stage 1 — label-free structure

Nothing here is fitted to real coordinates; geography enters only at the final comparison.

1. **Distance-matrix correlation** — pairwise embedding distances vs. true travel
   distances, and separately vs. straight-line distances. *Better agreement with travel
   distance is the evidence that barrier structure entered the representation.* Report
   both Pearson (on logs) and Spearman.
2. **Effective dimensionality** — PCA spectrum of the embedding table. Report intrinsic
   dimension (participation ratio), minimum linear subspace capturing 95%, and nominal
   width, as three separate numbers.
3. **Unsupervised reconstruction** — MDS and Isomap on the embedding geometry produce an
   arrangement with no reference to Earth; *then* Procrustes (with scaling) against real
   coordinates. This is the answer to "probing presupposes what it tests", so it must be
   run and reported even if the probes succeed.
4. **Behavioural reconstruction** — run the frozen model n times, tagging each city as
   source in turn, to assemble the full *predicted* distance matrix. Symmetrize, and
   record the asymmetry as a diagnostic (the true graph is undirected, so all asymmetry
   is model error). MDS on the predicted matrix is compared to **MDS on the ground-truth
   travel-distance matrix, not to real coordinates** — travel distances are systematically
   distorted by detours even when the model is perfect. Also report triangle-inequality
   violation rate.

   **Unreachable positions must be excluded, not read.** 29.0% of destination slots are
   unreachable from their source and 98.5% of examples contain at least one. They carry
   `log_dist = NaN`, `valid = False`, and no gradient — but the shared readout head still
   emits a value at them, measured at a mean of 2,927 km (median 2,664) against a ground
   truth of infinity, versus a labelled mean of 1,393 km. Reading the head everywhere
   would feed MDS ~29% invented entries and return a silently distorted arrangement: no
   error, no warning, a wrong map.

   **Decision (implemented in `src/swm/recover.py`).** The default is
   `strategy="component"` — restrict the reconstruction to the connected component
   containing the source, and report the excluded fraction. An unreachable pair's
   distance is not *missing*, it is *infinite*; two cities in different components have
   no distance to embed, so their relative placement is unidentifiable and any
   arrangement containing both is arbitrary in exactly that degree of freedom.
   Restricting to one component yields a complete submatrix on which MDS, Isomap,
   triangle counting and path recovery run unmodified and mean what they normally mean.
   `strategy="weighted"` is retained as the alternative: keep every city and carry the
   missing-entry mask into a weighted SMACOF (`recover.weighted_smacof`), for residual
   missingness that is not disconnection. Either way an `ExclusionReport` is returned and
   **must be quoted with any reconstruction number**. On `main` the source-component
   restriction retains 71.4% of destinations on average; `scripts/diagnose.py` reports
   this budget per corpus.
5. **Path recovery** — city `v` lies on the shortest path `s → t` iff
   `d(s,v) + d(v,t) = d(s,t)`. The same caution applies: a `v` whose distance to either
   endpoint is missing is *unjudgeable*, not "off the path", and counting it as a
   rejection would inflate precision — `recover.on_path_candidates` excludes it, and
   `recover.triangle_violation_rate` likewise counts only triples whose three entries are
   all finite, reporting how many it skipped. Test every city within tolerance ε using
   two model passes,
   order survivors by `d(s,v)`, sweep ε. Benchmark against the *same procedure on
   ground-truth distances*, which will not reach 100% because near-ties do not uniquely
   determine a path — that benchmark is the ceiling, and reporting model recovery without
   it is meaningless. Routes were never supervised, so recovering them is evidence that
   routing was computed internally.

### 7.2 Stage 2 — probes

**Sites.** (a) the embedding table itself — layer 0, context-independent: *is there a map
in the table?* (b) the residual stream at every layer and position. The
accuracy-vs-depth curve is itself a result: flat from layer 0 means storage plus
arithmetic; rising means in-context construction.

**Targets, and where each is admissible:**

| target | layer 0? | note |
|---|---|---|
| 3D unit-sphere position | ✅ **primary, pre-registered** | |
| lat/lon | ✅ secondary | seam + pole compression make a null uninformative |
| connected-component identity | ✅ | |
| source position | ❌ residual stream only | |
| source-relative displacement | ❌ residual stream only | analogue of Nanda's player-relative reframing |
| water-barrier indicator | ❌ residual stream only | |
| log travel distance | ❌ residual stream only | |
| next hop | ❌ residual stream only | analogue of Othello board state; linear decodability ⇒ latent route planning |

The bottom group is **excluded by construction** at layer 0 — a city's embedding row is
identical regardless of source. State this in the paper; never report it as a null
result. A null you knew was structurally guaranteed is not evidence.

3D position is primary precisely *because* lat/lon has a seam and pole compression, which
would make a linear-probe null uninformative. This is the RQ2 lesson from Nanda et al.
inherited directly: the negative result reflected the target parameterization, not the
model.

The **ordering** of the depth curves is itself informative: own properties may appear at
layer 0, source position after attention moves it, displacement and barriers after
combination, distance last.

**Method.**
- Linear probe **and** matched-budget MLP probe on every target. **The reported quantity
  is the gap.** Small gap ⇒ linear encoding. Large gap ⇒ the probe supplied the
  computation, and you have learned about the probe, not the model.
- **No Procrustes at eval time.** ⚠ *Corrected, Task 45 §35a.* This line previously read
  "Procrustes **with scaling** before scoring coordinate targets (success is defined up to
  isometry)". That is right in §7.1 and wrong here. §7.1 scores an **unsupervised**
  reconstruction, which is defined only up to rotation, reflection and scale, so Procrustes
  belongs there — and it is also correct for comparing two configurations directly, which
  is how Task 45 Stage 1 compares an embedding table against true coordinates. A
  **supervised** reader already emits coordinates in the target frame, so fitting a
  rotation and scale on the eval split would use eval labels to undo the reader's own
  shrinkage and inflate the score. The sanctioned variant here is
  `swm.probes.align_from_fit`: a similarity transform estimated on the **fit split only**
  and applied to the eval predictions. Ablated across the whole Task 45 ladder — 84
  comparisons over 21 tables, both designs, both readers — it changes the positive-cell
  count in **zero** of them (§35g).
- Controls, all three mandatory:
  - **disjoint fit/eval city sets** — otherwise the probe memorizes row → city →
    coordinate and *learns the map itself*. This is the control whose absence would
    invalidate the entire probing section.
  - untrained-model baseline
  - shuffled-label control task
- Y-axis: normalized R² against the untrained baseline. Report residual error in km as
  the interpretable secondary figure.

**Reporting.** Publish the full grid including nulls. Negative results here are weak —
consistent with no representation, a different form, or an inadequate probe — and should
be labelled as such.

---

## 8. Phase 7 — Causal intervention (§8)

Probes establish decodability, not use. Only intervention separates correlation from
causation (RQ3). All three forms are planned from the outset.

**A. Embedding substitution (unconditional).** Replace city *i*'s row with *j*'s; test
whether predictions follow *j*'s geography. Weaker — identifies no direction — but always
available regardless of what the probes find.

**B. Vector displacement (conditional on a small linear gap).** Displace a city's
embedding along a recovered spatial direction. Distances to *every other city* should
shift as if the city had relocated: nearer to points ahead, farther from those behind,
with routing changing where the displacement crosses a barrier. This is the strong test —
not one number that could match by chance, but dozens that must move correctly at once.
Only the smallest-gap representation is carried into B. Report predicted-vs-observed
shift across many cities and magnitudes, as a scatter with an identity line.

**C. Gradient-based editing (available regardless of linearity).** The Othello-GPT
method. Pick a counterfactual — Vienna 300 km east — compute its true coordinates, then
run gradient descent **on the activation** with the probe frozen until the probe reads out
those coordinates; continue the forward pass and see whether distances shift accordingly.
You are optimizing the probe's *input* rather than its weights, the reverse of ordinary
probe fitting.

Two caveats to implement around, both from the proposal:
- **Layer complication.** Editing one middle layer does not work cleanly: higher layers
  still receive pre-intervention information from elsewhere. Li et al. intervened
  sequentially at every layer from a chosen start through the end; do the same. This is
  substantially more involved than a single addition.
- **The real caveat.** Gradient descent is powerful enough to push activations far off
  the model's natural distribution. Optimize hard enough and the probe says anything you
  want, and the resulting behaviour change may reflect an off-distribution activation
  rather than the network consulting a spatial representation. Required controls: report
  the edit's norm relative to the natural activation norm distribution, and include a
  random-direction edit of matched norm as a null.

C is genuinely available under non-linearity, but it is weaker evidence per unit of
effort and needs controls B does not. Prioritize accordingly: A always, B if the linear
gap is small, C last.

---

## 9. Phase 8 — Ablations (§9)

| ablation | question |
|---|---|
| **Prior-injected init** (headline) | initialize embeddings at true coordinates + noise. Convergence to a similar arrangement under natural training shows the geometry is what the task *demands*; the speed difference quantifies geometry-discovery vs. routing difficulty |
| Readout format | all-destinations vs. single-pair, matched budget (§3.5 flags all-destinations as denser supervision at the cost of an easier per-query task) |
| **W sweep, 0 → ∞** | H4 control — **but see §9.1: W=∞ does *not* collapse the gap, and that is not a bug** |
| α and k sweeps | with detour-ratio distributions attached — the parameter is only interpretable alongside what it did to the task |
| Depth vs. required hop count | tests "depth logarithmic in hop count" |
| Embedding dimension sweep | `d_embed ∈ {3, 4, 8, 16, 32, 64}` |
| Duplicate-coordinate tokens | two tokens at one location — do their rows converge? A clean, cheap test of whether rows encode position rather than identity |
| Set-size generalization | train on n ∈ [20,60], test on n ∈ [10,120] |

### 9.1 The H4 control as specified is wrong — measured

§9 states that at W = ∞ the model–haversine gap must collapse, and that *failure to
collapse indicates a pipeline bug*. **Measured on the `winf` corpus, it does not
collapse, and there is no bug.**

| corpus | detour ≥1.3 | haversine MSE | reach |
|---|---|---|---|
| `main` (W=50) | 23.5% | 0.05652 | 71.4% |
| `winf` (W=∞) | **20.4%** | 0.04402 | 77.8% |
| `w0` (W=0) | 25.9% | 0.07406 | 67.5% |
| **`nullctl`** (W=∞, k=n−1, α=∞) | **0.0%** | **0.00000** | **100%** |

The reason: removing water leaves conditions 1 and 2 untouched. The graph is still a
sparse k-nearest-neighbour graph, and a shortest path through a chain of neighbours is
longer than the straight line **even with no barriers at all**. The surviving detour is
*graph-induced*, not *barrier-induced*.

The `nullctl` row proves the pipeline is sound: with a complete graph and no barriers,
the detour ratio is exactly 1.0 at every quantile and haversine MSE is exactly 0.00000.

**Consequences — both must be applied before running the sweep:**

1. **The pipeline check (Gate G4) is `nullctl`, not `winf`.** Generate with
   `--w-km inf --k 60 --alpha 1e9 --detour-tau 0 --min-reach-frac 0`. Anything other
   than detour = 1.0 and haversine MSE = 0 is a genuine bug. *This gate now passes.*
2. **H4 must be restated.** W = ∞ isolates the **barrier-attributable share** of the
   detour, and the correct expectation is *partial* collapse.

### 9.2 Water's dominant effect is disconnection, and it is currently discarded

The aggregate W-sweep statistics understate water badly, and reading them alone leads to
the wrong conclusion. Measured directly by rebuilding 400 accepted `main` examples under
both W = 50 and W = ∞:

| | share of examples |
|---|---|
| ≥1 candidate edge blocked by the water budget | **97.0%** |
| water changes at least one travel label | 72.0% |
| **water makes at least one destination unreachable** | **59.0%** |
| mean share of candidate edges blocked | 15.0% |

Yet the detour-ratio distribution barely moves between `main` and `winf` (23.5% vs 20.4%
at ≥1.3×). The two facts are reconciled by noting that **unreachable positions are masked
out of everything** — the loss, the detour distribution, the triplet candidates. Water's
largest effect is to sever connections, and severed pairs simply leave the dataset. The
corroborating sign is the reach fraction: 71.4% (`main`) vs 77.8% (`winf`).

**Consequence 1 — the clearest barrier signal in the data is being thrown away.** §4
masks unreachable positions, which is faithful to the proposal, but it means reachability
is never supervised even though it is the most direct expression of a barrier. An
auxiliary binary reachability head would convert ~29% of currently-discarded positions
into exactly the signal §7.2 wants to probe for (connected-component identity). Promote
this from an optional ablation to a planned run.

**Consequence 2 — a §7.1 inference is unsafe as written.** §7.1 treats better agreement
between embedding distances and travel distance (vs straight-line) as evidence that
*barrier* structure entered the representation. Among labelled pairs, most
travel-vs-straight-line disagreement is **graph-induced**, not water-induced. The
required control is a third comparison against travel distances regenerated at W = ∞;
only the residual beyond that is attributable to barriers. Without it the conclusion does
not follow.

Running the original test as written would produce a false bug hunt: a correct pipeline
fails it.

Run the **`nullctl` control early**, during Phase 3, not at the end. It is the cheapest
whole-pipeline correctness check available and it fails loudly.

---

## 10. Principal risk and its mitigations (§10)

**Memorization without geometry** — the model treats rows as arbitrary identifiers and
memorizes distances. Three structural mitigations, all already in the design:

1. **Subset-computed labels** — no fixed pairwise answer exists to memorize (§3.2).
2. **Constrained embedding dimension** — no room for a lookup, ample room for coordinates.
3. **Held-out pairs** — a memorizer scores at chance (Split B, §4.3).

The defence holds **only if labels genuinely vary across subsets**. That is an empirical
property, not a guarantee, and **it is not detectable after training**. It is addressed by
the §3.4 per-pair variance diagnostic (Gate G2) and detected by the set-blind oracle. If
G2 shows collapsed variance, the correct response is to regenerate with sparser subsets —
not to train anyway and hope.

---

## 11. Tests

Cheap tests that catch expensive mistakes. Write these alongside the modules.

- `test_water.py` — the G1 calibration points (Gibraltar/Öresund/Dover/Bering/Panama),
  land pair = 0, ocean pair ≫ W, antimeridian pair (Fiji→Samoa) is short not 40,000 km.
- `test_graph.py` — conditions 2 and 3 are orthogonal (huge α still cannot cross an
  ocean); W=0 gives land-only components; W=∞ makes the graph the plain k-NN graph.
- `test_permutation.py` — shuffling a set permutes the model's outputs identically
  (this is what "no positional encodings" buys, and it is easy to break with a stray
  `arange`).
- `test_masking.py` — padded positions do not affect outputs; held-out positions
  contribute exactly zero gradient.
- `test_dijkstra.py` — subset shortest paths match a networkx reference.
- `test_oracle.py` — the graph oracle scores exactly 100% on the frozen triplet set.
- `test_shard_roundtrip.py` — write/read a shard, labels and masks survive.
- `test_recover.py` — weighted SMACOF ignores masked entries rather than imputing them;
  the component strategy keeps the *source's* component and reports the excluded
  fraction; triangle counting and path recovery skip unjudgeable entries.
- `test_evaluate.py` — the barrier key flags exactly the triples whose ordering flips at
  `w_km=inf`; annotating a frozen triplet set writes a sidecar and leaves the frozen
  bytes untouched.
- `test_baselines.py` — the pair MLP's parameter budget matches; it is set-blind (the
  same pair gets the same prediction in every context); the ceiling's coverage mask
  agrees with the score it derives from.

---

## 12. Execution order and gates

| # | phase | gate to clear before moving on |
|---|---|---|
| 1 | Env + city index | env pinned; `cities.parquet` hash recorded |
| 2 | Water mask + `wet_km` | **G1** — calibration points within tolerance |
| 3 | Cache warm (global k-NN) | hit rate logged; throughput measured |
| 4 | Generator + shards | acceptance rate stable; corpus sized per §3.6 |
| 5 | **Diagnostics** | **G2 — detour mass, per-pair variance, *and* a non-degenerate oracle** |
| 6 | Baselines | **G3 — graph oracle = 100%** on the frozen triplet set |
| 7 | Model + training, pilot | loss below the set-blind oracle on Split A |
| 8 | `nullctl` control | **G4 — detour ≡ 1.0 and haversine MSE ≡ 0 (see §9.1)** |
| 9 | Full training, 3 seeds | headline number with error bars |
| 10 | Stage 1 analysis | label-free structure present |
| 11 | Probes | linear gap measured; disjoint-city control in place |
| 12 | Intervention A, then B (if gap small), then C | |
| 13 | Ablations | |

The gates are ordered so that the two failures that would invalidate the most downstream
work — a wrong coastline (G1) and a degenerate task (G2) — are caught before a single GPU
hour is spent.

---

## 13. Status as built

Phases 1–5 are implemented and validated end to end on this machine, at three seeds.
§7 (`probes.py`), §8 (`intervene.py`) and the §9 sweeps remain; `recover.py` exists as
the missing-entry core §7.1 must build on (see §7.1.4).

| gate | result on the `main` corpus |
|---|---|
| **G1** water mask | ✅ 11/11 — Öresund 4.3 km, Gibraltar 17.2, Dover 34, Bering 89.8, Panama 0.0 wet, antimeridian exact |
| **G2** task non-degenerate | ✅ detour ≥1.3 in 23.5%; 80.6% of pairs recur; within-pair σ 0.1225 |
| **G3** harness agrees with generator | ✅ graph oracle 100.0000%, haversine 0.0000% |
| **G4** `nullctl` pipeline control | ✅ detour ≡ 1.0, haversine MSE ≡ 0.00000 |

`pytest tests/` — 56 passing.

**Corpora** (V=800, radius 1500–6000 km, n ∈ [20,50]): `main` 50k · `winf` 20k (W=∞,
H4 control) · `w0` 20k (W=0) · `nullctl` (G4) · `v800` 6k (development). Generation runs
at ~70 examples/s once the wet cache is warm.

### 13.1 Baselines and model on `main`, Split A

12,283 adversarial triples of 179,364; oracle pair coverage 98.9%. Model rows are
mean ± sd over seeds 0/1/2 (`scripts/score_seeds.py`).

| | adv. triplet | overall | log MSE | km MAE |
|---|---|---|---|---|
| graph oracle (G3, not a ceiling) | 100.0% | 100.0% | 0.00000 | 0.0 |
| haversine | 0.0% | 93.2% | 0.05606 | 240.0 |
| set-blind oracle (MSE-optimal) | 46.1% | 93.8% | **0.05886** | 221.1 |
| retrieval | 47.4% | 90.2% | 0.08892 | 276.8 |
| pair MLP (set-blind, matched budget) | 46.1% ± 0.4% | 93.1% ± 0.3% | 0.0647 ± 0.0063 | 244.4 |
| **decision-optimal set-blind ceiling** | **52.7%** | 93.7% | — | — |
| **model** | **74.7% ± 0.6%** | **96.9% ± 0.1%** | **0.02424 ± 0.00042** | **149.6 ± 1.6** |

**Headline, stated correctly.** The ordering ceiling is defined only on the 75.7% of
triples whose three cities co-occurred in training, so model and ceiling are compared on
that subset: **75.7% ± 0.6% against a 52.7% ceiling, +23.0 points.** (On the uncovered
remainder the model scores 71.7% ± 0.8%, so pooling them understates the gap rather than
inflating it.) On log MSE, where the mean-based oracle *is* provably optimal, the model
is 59% below it. Reported jointly with overall accuracy (96.9% vs 93.7%) so the
degenerate always-¬G strategy is visibly excluded. **H1 supported at three seeds.**

Embedding-table participation ratio **4.79 ± 0.56**, against an intrinsic dimension of 3
for positions on a sphere — the geometry collapse §4 predicts, visible in the training
log. First evidence for H2, with the caveat in §13.4.

### 13.2 Split B, both columns

| | adv. triplet | overall | log MSE | km MAE | n adversarial |
|---|---|---|---|---|---|
| Split A (held-out context, supervised pair) | 74.7% ± 0.6% | 96.9% ± 0.1% | 0.02424 | 149.6 | 12,283 |
| Split B — held-out pair / **seen** context | 85.6% ± 0.4% | 98.3% ± 0.0% | 0.01548 | 101.8 | 2,278 |
| Split B — held-out pair / **held-out** context | 76.8% ± 0.9% | 97.4% ± 0.4% | 0.02845 | 152.1 | **190** |

The doubly-held-out column is the one that answers the §10 memorization question without
qualification, and it lands **8.8 points below** the seen-context variant — so the
earlier 86.0% was indeed carried in part by context familiarity and must never be quoted
as "held-out pair in a held-out context". It is still well above chance and roughly at
Split-A level, which is the result: novelty of the queried pair costs the model almost
nothing once the context is also new.

Both oracles are undefined on either Split-B column (0% pair coverage, as designed);
50% chance is the reference. **The doubly-held-out column has only 190 adversarial
triples** — binomial s.e. ≈ 3.6% — because a triple needs two held-out destinations
inside one held-out example. Always quote it with its n; do not compare its decimals.

### 13.3 Water-determined vs graph-determined (§6.4, §9.2)

**27.4%** of Split-A adversarial triples are water-determined (3,361 vs 8,922
graph-determined). Raw model accuracy is higher on them — **76.9% ± 1.0% vs 73.9% ± 0.4%**
— and the difficulty confound is only partly ruled out: median margins are 0.266 vs
0.254, and the advantage is concentrated at large margins rather than spread evenly.

| margin quartile (hardest → easiest) | water-determined | graph-determined |
|---|---|---|
| 0.095–0.163 | 68.0% (n=818) | 67.1% (n=2,253) |
| 0.163–0.257 | 73.0% (n=803) | 74.7% (n=2,267) |
| 0.257–0.421 | 79.4% (n=797) | 76.6% (n=2,273) |
| 0.421–1.837 | 86.0% (n=943) | 77.5% (n=2,129) |

**The raw comparison inverts once each stratum is measured against its own ceiling.**
The two strata are not equally predictable to a set-blind method — the decision-optimal
ceiling is **60.7%** on water-determined triples and **49.7%** on graph-determined ones.
Against those, the model is **+16.2** points on water-determined and **+24.3** on
graph-determined. So the model's *surplus over what set-blindness can achieve* is larger
on the graph-determined stratum, not the water one. Any §7.1 statement of the form "the
model has internalized barrier structure" has to be made against the per-stratum
ceilings, and this is exactly the misattribution the key was added to prevent. Compute
the ceiling within the stratum; never pool it.

### 13.4 Pair MLP — the §7 caution, measured

`MLP([e_source ; e_dest])`, 3 hidden layers of 764, **1,207,697 parameters against the
transformer's 1,205,121 (+0.2%)**, trained on the identical 1,025,509 labelled pairs.

It behaves exactly as a set-blind method must: **46.1% ± 0.4%** adversarial, safely below
the 52.7% ceiling, and log MSE 0.0647 ± 0.0063 — near, and slightly above, the mean-based
oracle's 0.05886, which it cannot beat and, at `d_embed`=16, cannot quite reach either.
Unlike the oracle it does not collapse on Split B (93.1% → 92.5% overall), because
embeddings generalize where a per-pair lookup table cannot.

**The number that matters for §7:** its embedding table's participation ratio is
**5.04 ± 0.62**, statistically indistinguishable from the transformer's 4.79 ± 0.56.
A low-dimensional collapse of the embedding table is therefore **not** by itself evidence
of an induced world model — set-blind distance regression produces the same collapse.
The §7.1 effective-dimensionality result needs this baseline printed beside it, and the
probe grid (§7.2) must be run on this table with the identical pipeline before any probe
result on the transformer is interpreted. The table is saved at
`runs/main_pairmlp_seed{0,1,2}/embedding_table.npy` for exactly that purpose.

### 13.5 Unreachable positions

29.0% of destination slots are unreachable from their source, and 98.5% of examples
contain at least one. They are masked out of the loss, but the shared head still emits a
value there: mean 2,927 km, median 2,664, against a ground truth of infinity and a
labelled mean of 1,393 km. Any reconstruction that reads the head everywhere is ~29%
invented. Handled per §7.1.4: `recover.reconstruct` defaults to the source's connected
component and returns an `ExclusionReport`; on `main` that retains 71.4% of destinations
on average. `scripts/diagnose.py` reports the budget per corpus.

### 13.6 Still to build

§7 probes (`probes.py`) and the §7.1 assembly on top of `recover.py`; §8 intervention
(`intervene.py`); the §9 ablation sweeps. The training loop already logs the embedding
PCA spectrum every 100 steps, which is the §7.1 effective-dimensionality measurement and
the direct observable for the predicted geometry collapse.

---

## 14. Compute notes

The model is small: `d_model` 128–256, 6–8 layers, sequence length ≤ 60. A single
Quadro RTX 4000 (8 GB) trains it comfortably; the sweeps, not the individual runs, are
what need capacity.

**The real bottleneck is CPU-side label generation**, not GPU training. Plan to run the
water-cache warm and shard generation as long-lived CPU jobs (40 cores on `gpusrv11`)
while GPU work proceeds in parallel on whatever host `gpuscan` recommends.

Use the fleet survey tool before every long run:

```bash
python3 tools/gpuscan.py                      # table + recommendation
python3 tools/gpuscan.py --min-free-gb 20 --require-idle
HOST=$(python3 tools/gpuscan.py --pick-only)  # for scripting
```

See `tools/README.md` for details on its polite-scan behaviour.
