<!-- Canonical findings record for spatial-wm.
     Mirrored as a published artifact:
     https://claude.ai/code/artifact/95219181-56df-4160-ad04-f5d581d2faca
     Every figure here was produced by a command run against the stated checkpoint;
     recalled numbers are excluded. Update both copies together. -->

# Charts Without a Map

A set-transformer trained only on subset-conditioned travel distances beats a provable set-blind ceiling by 29 points, yet its embedding table holds no global map. This document records what was measured, what was ruled out, and which of our own claims had to be retracted.

corpus main2k · V=2,092 · 787,500 examples
3 seeds + 8-run capacity × duration grid
status: residual-stream stage complete; parameterization + width controls added

## §0 — What the evidence supports  [SUMMARY]

Three claims are solid, one is refuted, and one is a design artifact we introduced ourselves. Each is developed in a numbered section below.

- **73.8%** — adversarial acc

- **44.6%** — provable ceiling

- **74.9%** — never-taught pairs

- **0.033** — embedding ρ, global

- **0.105** — behavioural disparity

- **The model does the task, and no lookup table can.** 73.8%±0.6 adversarial accuracy against a 44.6% bound that holds for every model emitting one number per pair. It survives at 74.9% on pairs never supervised anywhere, in sets never seen. §4, §5

- **The embedding table contains no global map**, and this is not a pipeline artifact — nine independent bug hypotheses were tested and excluded. §6, §7

- **That null is far weaker evidence than it looks**, because a set-blind control that provably cannot do the task has an almost equally positional embedding. Embedding positionality is a by-product of distance regression, not the world model. §9

- **The map is assembled in context, not stored.** After subtracting set-composition leakage, positional information rises from R²=0.27 at the embedding to 0.75 by layer 4; at matched layer width the set-blind control declines over its depth instead, under both linear and nonlinear readers. Behaviourally the model's own distance matrix reconstructs true travel geometry at Procrustes disparity 0.105. The charts are genuinely *unregistered*: a positional probe transfers within a continent (R² 0.76–0.90 on held-out cities) and fails across every continent pair tested (40/40 cells negative). §11, §12

- **The local-only decay is partly our doing.** Log labels impose constant *relative* precision, permitting 8 km of positional slack at 500 km but 457 km at 10,000 km. Re-weighting the loss moves the faithful range outward, confirming the mechanism. §10c

## §1 — Task and why it resists memorization  [DESIGN]

One example is a set of 20–50 real cities drawn from a geographic window, one tagged as the **source**, and the within-subset shortest-path travel distance from that source to every other city. Edges exist only between cities present in that subset.

Because the graph is built over the sampled subset alone, the same city pair receives *different* correct labels in different examples depending on which stepping stones are present. A model storing one number per pair is therefore wrong by construction, which is the property the entire experiment rests on.

### Edge rules as implemented

An edge (i,j) exists iff all three hold. Conditions 2 and 3 are deliberately orthogonal — the length cap scales with local density, the water budget does not, so a generous cap in a sparse region cannot purchase an ocean crossing.

| Condition | Parameter | Basis |
|---|---|---|
| Locality: k-nearest neighbours, union convention | k = 6 | within subset |
| Relative length cap: gc ≤ α · median NN | α = 3.0 | subset's own median NN (227 km median ⇒ ~680 km cap) |
| Water budget: **longest single crossing** ≤ W | W = 50 km | absolute, Natural Earth 50m ocean + lakes ≥500 km² |

Condition 3 was **cumulative over-water length** until 2026-08-16, which charged an edge for every inlet it grazed and so penalized long edges purely for being long. It is now the longest single crossing, matching the design intent that narrow crossings are passable and open ocean is not. Corpus `main2k` uses the cumulative rule, `main2k_max` the corrected one; §17 measures what the change is worth, which is less than expected and not what was localizing the corpus.

> **Consequence worth stating in the paper** —
Continents are **disconnected**: intercontinental travel distance is undefined, not merely unsupervised, so no amount of training can produce a globally connected metric under these rules. The *reason* is not the Bering Strait's 89.8 km against W = 50 km, as this document previously claimed. It is the vocabulary: at a 250,000-population threshold the nearest Asian and North American cities are Komsomolsk-on-Amur and Anchorage, **4,450 km** apart — 6.5× the length cap, with a longest water crossing of 1,344 km. The Americas stay disconnected at every (rule, W, cap) combination tested, including W = ∞ (§17).

## §2 — Corpus generation  [CORPUS]

Windows are drawn by picking a uniformly random city as centre and a **log-uniform radius in [1,500, 6,000] km**, then sampling n ~ U{20..50} cities without replacement from the pool. Windows are resampled every attempt, so the number of distinct windows is effectively unbounded.

| Quantity | Value |
|---|---|
| Vocabulary (GeoNames, population ≥ 250,000) | 2,092 cities |
| Accepted examples | 787,500 |
| Attempts | 4,098,082 (19.2% accepted) |
| — rejected: source reaches

### Acceptance bias — measured, and modest

Disconnection rejects 74.7% of attempts, which plausibly biases the corpus toward compact continental windows. Measured, the shift is real but not a collapse:

| Window radius | p25 | median | p75 | p95 | mean |
|---|---|---|---|---|---|
| log-uniform prior | 2,121 | 2,999 | 4,244 | 5,599 | 3,247 |
| after acceptance | 1,896 | 2,452 | 3,361 | 5,098 | 2,766 |

Accepted subsets still span long distances: max pairwise extent within a subset has median 4,037 km and p95 8,061 km.

### Does the corpus actually pose long-range comparisons?

Yes, out to 5,000 km. This matters because it removes the easiest explanation for the local-only result.

| True separation | pairs | ever co-occur | ever labelled |
|---|---|---|---|
| 0–1,000 km | 88,208 | 100.0% | 91.1% |
| 1,000–2,500 km | 213,116 | 100.0% | 75.9% |
| 2,500–5,000 km | 427,426 | 100.0% | 58.7% |
| 5,000–10,000 km | 763,011 | 81.4% | 7.8% |
| >10,000 km | 695,425 | 3.3% | 0.0% |

### Gates

**G2 PASS** — 33.2 observations per co-occurring pair (a floor of 5 is hard-enforced after an earlier corpus passed a repeat-fraction check at 1.9 obs/pair). **G3 PASS** — graph oracle 100.0000%, haversine 0.0000% on adversarial triples, confirming the eval harness and generator agree exactly.

### Detour ratio (travel ÷ straight-line)

Not degenerate: p50 1.096, p75 1.299, p90 1.632, p99 3.020. 59.8% of labels exceed 1.05; 24.9% exceed 1.3.

## §3 — How much of the task is actually context-dependent?  [CAVEAT]

This number belongs early in any writeup because it bounds how much pressure the objective ever exerts toward a world model.

| Quantity | Value |
|---|---|
| Distinct co-occurring pairs | 552,697 |
| Observations per pair | mean 33.2, median 7 |
| Total sd of log labels | 0.9162 |
| Between-pair sd of pair means | 0.8252 |
| Median within-pair sd (pairs with ≥5 obs) | 0.1409 |
| Within-pair share of total label variance | 3.6% |

### 3b · Label-stability ceiling — what score is even achievable?

Before reading any sweep, it is worth knowing how much of the task is decidable at all. If the "correct" ordering of a triple flips under a small perturbation of the corpus's own construction parameters, no model can be expected to recover it, and that fraction upper-bounds achievable accuracy.

Cheap variant, run first: perturb the **water budget**. Every `wet_km` is already cached, so changing W only moves a threshold — no geometry is recomputed. 7,481 adversarial triples across 3,000 examples.

| W (km) | comparable | flipped | flip rate | unreachable | narrow-band | wide-band |
|---|---|---|---|---|---|---|
| 46 | 7,357 | 11 | 0.0015 | 124 | 0.0024 | 0.0003 |
| 48 | 7,428 | 5 | 0.0007 | 53 | 0.0010 | 0.0003 |
| 50 — the corpus setting | 7,481 | 0 | 0.0000 | 0 | 0.0000 | 0.0000 |
| 52 | 7,481 | 87 | 0.0116 | 0 | 0.0108 | 0.0127 |
| 54 | 7,481 | 127 | 0.0170 | 0 | 0.0177 | 0.0160 |
| 60 | 7,481 | 304 | 0.0406 | 0 | 0.0400 | 0.0400 |

The W=50 row is a self-consistency check and must read 0.0000. It initially read 1.0000, catching an inverted label convention in the analysis script (`evaluate.py:33` defines 0 = b closer, 1 = c closer).

> **The ceiling is ~99%, not ~85%** —
A ±2 km wobble in the water budget flips at most **1.2%** of adversarial orderings. At 73.8% — or 80.7% at d_embed 64 — there is very large headroom, so the capacity and duration sweeps in §10 are measuring real signal, not chasing label noise.

Two secondary readings. **Instability is not concentrated at narrow margins** (0.0108 narrow vs 0.0127 wide at W=52), so the 0.687 accuracy on near-ties is genuine precision difficulty, not label arbitrariness. And the perturbation is **asymmetric**: lowering W strands pairs (124 unreachable at 46 km) without reordering them, while raising it reorders without stranding — added edges create shortcuts, removed edges merely sever.

This perturbs one scalar. The stronger test — re-deriving the coastline at 1:10m, which perturbs the geography rather than a threshold — is the §6.3 measurement the plan has always called for; the data is now downloaded and the run is pending.

A perfect pairwise lookup explains **96.4%** of label variance. The adversarial triplets are selected to sit inside the remaining 3.6%, so the *metric* is sound — but almost all gradient pressure points toward memorizing pairs. Any claim that the model "had to" build a map must contend with this.

## §4 — Model and training  [SETUP]

| Component | Setting |
|---|---|
| Architecture | 6-layer pre-LN transformer encoder, no positional encodings |
| Widths | d_embed 16 → Linear → d_model 128, 4 heads, d_ff 512, dropout 0 |
| Source tagging | added learned vector, not concatenated |
| Readout | shared linear head at every non-source position |
| Parameters | 1,225,793 total (33,472 in the embedding table) |
| Optimizer | AdamW, lr 3e-4, 1k warmup then cosine→0, wd 0.01 excluded on the embedding |
| Batch / steps | 256 examples (~5,900 labelled slots) × 30,000 steps ≈ 9.8 epochs |
| Labels | log_dist = np.log(travel_km), then z-scored (y_mean 7.037, y_std 0.915) |
| Loss | masked MSE; mask folds in padding, source, unreachable, and Split-B pairs |

### Loss curve: smooth descent, no plateau

The proposal predicted a long plateau followed by a drop as high-dimensional initialization collapses. That did not happen. The embedding collapse occurs at step ~2,000, *during* the steepest part of the descent, not after a plateau.

| step | train loss | emb PR | dim95 | Split A adv | Split A log MSE |
|---|---|---|---|---|---|
| 100 | 1.06941 | 15.87 | 16 | — | — |
| 2,000 | 0.25469 | 3.67 | 15 | 0.4938 | 0.20919 |
| 6,000 | 0.05679 | 3.14 | 14 | 0.5185 | 0.05129 |
| 14,000 | 0.03319 | 3.29 | 13 | 0.6717 | 0.02764 |
| 22,000 | 0.02537 | 3.40 | 13 | 0.7128 | 0.02126 |
| 30,000 | 0.02234 | 3.41 | 13 | 0.7400 | 0.01915 |

Held-out log MSE 0.01915 against an unnormalized train MSE of ≈0.0187 — essentially no overfitting.

## §5 — Behavioural results — the headline  [CONFIRMED]

### Splits, and why there are three

Masking operates per readout slot, not per example, so a pair can be withheld from a set the model otherwise trains on. 109,359 of 2,187,186 pairs (5%) are struck from the loss everywhere; 78,750 of 787,500 examples (10%) are never trained on.

| Split | Pair | Set | Comparator available |
|---|---|---|---|
| A | seen elsewhere | new | set-blind oracle + provable ceiling |
| B | never supervised | seen | haversine, retrieval, pair MLP (oracle degenerate) |
| B held-context | never supervised | new | same; doubly held out |

### Three seeds, corpus main2k

| Predictor | Split A adv | Split B adv | B held-ctx adv | A log MSE | A km MAE |
|---|---|---|---|---|---|
| set transformer | 0.7384 ±.0055 | 0.7374 ±.0076 | 0.7485 ±.0126 | 0.01941 | 163.2 |
| decision-optimal ceiling | 0.4460 | undefined | undefined | — | — |
| set-blind oracle (mean-based) | 0.4425 | 0.5038 † | 0.5028 † | 0.05302 | 249.6 |
| pair MLP (param-matched) | 0.4409 ±.0016 | 0.4202 ±.0052 | 0.4225 ±.0106 | 0.09566 | 328.4 |
| retrieval | 0.4556 | — | — | 0.08562 | 324.7 |
| haversine | 0.0000 | 0.0000 | 0.0000 | 0.05930 | 276.0 |
| graph oracle (G3 check) | 1.0000 | 1.0000 | 1.0000 | 0.00000 | 0.0 |

† degenerate — the oracle has no group for an unsupervised pair and falls back to a global mean. 0.50 is chance, not a bound. Overall triplet accuracy is 0.973 for the model and 0.933 for haversine, and is near-useless as a discriminator; adversarial triples (190,975 of 2,829,838, margin ≥0.10) are where the question is posed.

### Accuracy by margin — the aggregate is dominated by near-ties

Margin is the relative difference in true travel distance between the two candidates; triples below 0.10 are excluded from the adversarial set entirely.

| margin band | n | seed 0 | seed 1 | seed 2 | mean |
|---|---|---|---|---|---|
| 0.095 – 0.288 (56% of adversarial triples) | 106,896 | 0.688 | 0.680 | 0.693 | 0.687 |
| 0.288 – 0.528 | 53,949 | 0.781 | 0.773 | 0.782 | 0.779 |
| 0.528 – 0.856 | 23,270 | 0.841 | 0.835 | 0.839 | 0.838 |
| 0.856 – 1.379 | 6,391 | 0.888 | 0.879 | 0.886 | 0.884 |
| 1.379 – 6.578 | 469 | 0.938 | 0.936 | 0.913 | 0.929 |

The headline 73.8% is dragged down by the narrowest band. On clearly separated triples the model already reaches 88–93%. There is a mechanical account: typical multiplicative regression error is ×1.149, so resolving a 10–29% distance difference demands precision the model does not have. §3b shows this band is *not* label-arbitrary, so it is a learnable deficit rather than a ceiling.

> **Two results to foreground** —
**+29.2 points over a provable bound.** 44.6% is not a baseline score but an upper bound over the entire class of models emitting one number per pair, obtained by granting such a model perfect knowledge of each pair's label distribution and letting it always pick the majority ordering. The pair MLP landing at 44.1% — a real network hitting the bound from below — validates that the bound is tight.

**The memorization loophole closed with scale.** At V=800 the three splits read 74.7 / 85.6 / 76.8: Split B's 11-point excess came from having trained on the other ~22 slots of the same set. At V=2,092 they read 73.8 / 73.7 / 74.9. Subsets repeat less, so there is less per-arrangement structure to lean on, and the doubly-held-out column is now the cleanest of the three.

## §6 — The embedding table holds no global map  [NULL RESULT]

Probes are ridge (RidgeCV over 24 alphas, α=74.06 selected) and MLP (128×128, early stopping), fitted on disjoint city folds with shuffled-label controls throughout. Targets: 3-D unit sphere, lat/lon degrees, and landmass identity.

| Fold type / target | transformer lin | transformer MLP | pair MLP lin | pair MLP MLP | untrained lin |
|---|---|---|---|---|---|
| random cities · position_xyz | +0.082 | +0.381 | +0.033 | +0.323 | −0.003 |
| random cities · latlon | +0.068 | +0.426 | +0.023 | +0.320 | −0.004 |
| random cities · landmass (chance .017) | 0.032 | 0.083 | 0.026 | 0.065 | 0.017 |
| blocked regions · position_xyz | −1.019 | −1.392 | −0.929 | −1.554 | −0.773 |
| blocked regions · landmass | 0.013 | 0.012 | 0.015 | 0.012 | 0.017 |

Median positional error from the MLP probe is **2,509 km** (transformer) against 2,911 km (pair MLP). Hold out whole regions and all models score below random embeddings at ~10,000 km error: an unseen region cannot be placed at all.

### Label-free confirmation

Correlating embedding-row Euclidean distance with true great-circle distance requires no target parameterization and cannot fail for probe reasons.

| Separation | pairs | transformer ρ | pair MLP ρ | untrained ρ |
|---|---|---|---|---|
| 0–500 km | 30,617 | +0.385 | +0.431 | −0.003 |
| 500–1,000 | 57,591 | +0.312 | +0.294 | −0.008 |
| 1,000–2,000 | 141,365 | +0.130 | +0.131 | −0.005 |
| 2,000–5,000 | 499,177 | +0.056 | −0.091 | +0.005 |
| 5,000–10,000 | 763,011 | −0.039 | −0.022 | +0.003 |
| all 2,187,186 pairs | 2,187,186 | +0.033 | +0.006 | −0.002 |

### MDS reconstruction

MDS(3, precomputed) on the embedding distance matrix, Procrustes-aligned to true coordinates:

| Model | stress-1 | Procrustes disparity |
|---|---|---|
| transformer_s0 | 0.111 | 0.9734 |
| pair_mlp_s0 | 0.142 | 0.9887 |
| untrained | 0.284 | 0.9995 |

The cleanest single sentence available: **stress-1 = 0.111 means the embedding geometry embeds well in three dimensions; disparity = 0.973 means those three dimensions are not the globe.**

## §7 — Audit: nine ways the null could have been an artifact  [EXCLUDED]

A negative probe result has three explanations — no representation, wrong target, or a broken pipeline. Each row below was tested, not assumed.

| Hypothesis | Test | Verdict |
|---|---|---|
| Row indices misaligned with coordinates | city_id == row index (True); xyz→lat/lon round-trip max error 1.07e−14; SHA-256 content hash of [city_id, geonameid, lat, lon] verified against corpus metadata | excluded |
| Missing Procrustes alignment | align_from_fit applied fit-side: R² +0.0661 → +0.0655 | excluded — RidgeCV already spans rotation+scale |
| R² convention (aggregate vs per-dim) | pooled +0.0661, sklearn variance_weighted +0.0661, uniform_average +0.0692, per-dim [0.069, 0.060, 0.078] | excluded |
| Under-trained embedding rows diluting | 115 cities have 0 labels, 246 have

> **The decisive one** —
The linear probe reaches R² = 0.079 *on the cities it was fitted on*. This is not a generalization failure or a regularization artifact — no linear map from those 16 numbers to position exists even in principle. The MLP reaches 0.744 in-sample and 0.394 held out, so nonlinear structure exists and partially generalizes.

## §8 — What the 16 numbers actually encode  [REFUTED]

### 8a · The "hidden low-variance subspace" hypothesis is refuted

With PR=3.41 but dim95=13, one might suspect raw 16-D Euclidean distance is dominated by high-variance directions and masks position. Whitening tests this. It *destroys* structure rather than revealing it.

| Representation | 0–500 | 500–1k | 1–2k | 2–5k | all pairs |
|---|---|---|---|---|---|
| raw 16-D | +0.385 | +0.312 | +0.130 | +0.056 | +0.033 |
| whitened 16-D | +0.146 | +0.098 | +0.073 | +0.042 | +0.050 |
| PC 4–13 only | +0.101 | +0.046 | +0.035 | +0.001 | +0.061 |
| PC 1–3 only | +0.639 | +0.304 | +0.112 | +0.082 | +0.017 |

Position lives in the *dominant* subspace. PC1–3 alone beats the full space locally (0.639 vs 0.385) — the other thirteen dimensions add noise to the metric. The 6a/6c analyses were not diluted.

### 8b · PC1 is a remoteness scalar, not position

PC1 carries 50.4% of variance. Correlating it against nuisance covariates and against truth:

| Covariate | transformer PC1 | pair MLP PC1 |
|---|---|---|
| mean log label (mean travel distance to co-occurring cities) | 0.543 | 0.623 |
| reachability rate | 0.423 | 0.193 |
| number of labelled observations | 0.347 | 0.126 |
| distance to coast | 0.114 | 0.116 |
| latitude | 0.134 | 0.118 |
| R² of PC1 from 4 nuisance covariates jointly | 0.450 | 0.441 |
| R² of PC1 from true position | 0.052 | 0.031 |

Visual inspection agrees: a world map coloured by PC1 shows dense continental interiors dark and peripheral cities bright. PC3 separates the Americas from Eurasia. The pair MLP's PC1–2 plane shows a textbook horseshoe. Half the embedding variance is a non-positional nuisance direction — which makes "not the globe" interpretable rather than mysterious.

### 8c · Structure tracks supervision

Splitting the banded correlation by whether a pair was ever co-labelled:

| Separation | n labelled | ρ labelled | n never-labelled | ρ never-labelled |
|---|---|---|---|---|
| 0–500 km | 28,715 | +0.405 | 1,902 | +0.340 |
| 500–1,000 | 51,621 | +0.338 | 5,970 | −0.054 |
| 1,000–2,000 | 111,123 | +0.199 | 30,242 | −0.073 |
| 2,000–5,000 | 301,627 | +0.031 | 197,550 | +0.135 |
| 5,000–10,000 | 59,597 | −0.118 | 703,414 | −0.020 |

Through 2,000 km the statement is clean: **the embedding encodes what it was asked about and nothing more.** The 2,000–5,000 km inversion is [open] — untested guess is selection, since long pairs get labelled only along well-connected continental corridors.

## §9 — The control that reframes the null  [REFRAMING]

The pair MLP sees only (source, destination) — never the set — and is parameter-matched at 1,228,369 against the transformer's 1,225,793 by widening its hidden layers to 764. It *cannot* represent context-dependence, and its 44.1% confirms that.

| Measure | transformer | pair MLP | difference |
|---|---|---|---|
| Split A adversarial accuracy | 0.738 | 0.441 | +29.7 pts |
| Embedding MLP probe R² (position) | 0.381 | 0.323 | +0.058 |
| Embedding participation ratio | 3.24 ±0.16 | 4.83 ±0.09 | −1.59 |
| PCA: variance in top 3 | 0.764–0.783 | 0.688–0.700 | — |

> **The argument** —
A model that provably cannot do the task has an embedding table **85% as positional** as the model that can, while being 40% as accurate. Positionality in `embed.weight` is therefore largely a by-product of having to emit pairwise distances at all. It is not the world model, and the 29.7-point advantage must live somewhere else. *"No map in the embedding table" is not the same claim as "no map."*

The participation-ratio separation is the one embedding-level result that survives this: 3.24 vs 4.83, non-overlapping across seeds, in a setting where the true intrinsic dimension is 3. Note that at V=800 these were 4.79±0.56 and 5.04±0.62 — overlapping — so the separation only appears at scale, and should be reported as comparative, never as standalone evidence.

## §10 — Three interventions, all of which move the result  [INTERVENTIONS]

| Run | d_embed | steps | Split A adv | B held-ctx | log MSE | km MAE | emb PR |
|---|---|---|---|---|---|---|---|
| baseline | 16 | 30k | 0.7400 | 0.7388 | 0.01915 | 162.9 | 3.41 |
| d32 | 32 | 30k | 0.7858 | 0.8103 | 0.01663 | 145.6 | 4.05 |
| d64 | 64 | 30k | 0.8073 | 0.8238 | 0.01538 | 137.6 | 5.81 |
| long60k | 16 | 60k | 0.8000 | 0.8086 | 0.01564 | 143.1 | 3.95 |
| km²-weighted | 16 | 15k | 0.6284 | 0.6118 | 0.24284 | 339.7 | 3.24 |

### 10z · Full capacity × duration grid — supersedes 10a/10b

The runs below were added after the sections that follow, and they change how those
should be read. The original configuration was undersized on two independent axes and
undertrained on a third, and the headline metric had not begun to saturate.

| run | d_embed | body | params | steps | Split A adv | B held-ctx | log MSE | km MAE | train MSE | emb PR |
|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 16 | 128×6 | 1.23M | 30k | 0.7400 | 0.7388 | 0.01915 | 162.9 | 0.01871 | 3.41 |
| d32 | 32 | 128×6 | 1.26M | 30k | 0.7858 | 0.8103 | 0.01663 | 145.6 | 0.01602 | 4.05 |
| d64 | 64 | 128×6 | 1.33M | 30k | 0.8073 | 0.8238 | 0.01538 | 137.6 | 0.01407 | 5.81 |
| long60k | 16 | 128×6 | 1.23M | 60k | 0.8000 | 0.8086 | 0.01564 | 143.1 | 0.01357 | 3.95 |
| body256 — isolates body capacity | 16 | 256×8 | 6.36M | 30k | 0.7692 | 0.7925 | 0.01768 | 153.6 | 0.01650 | 3.10 |
| body256long | 16 | 256×8 | 6.36M | 120k | 0.8469 | 0.8543 | 0.01412 | 121.6 | 0.00533 | 4.50 |
| d64long | 64 | 128×6 | 1.33M | 120k | 0.8658 | 0.8769 | 0.01263 | 112.6 | 0.00705 | 7.81 |
| big | 64 | 256×8 | 6.47M | 120k | 0.8824 | 0.8930 | 0.01200 | 104.3 | 0.00452 | 8.50 |

**Body capacity binds, but is the inefficient lever.** `body256` isolates it — embedding held at 16, body grown 5.2× — and beats baseline 0.7692 vs 0.7400, so "the body is fine" is falsified. But 8.7% more parameters spent on the embedding buys +6.7 points where 419% more spent on the body buys +2.9, and at matched 120k steps d_embed=64 with the *small* body (1.33M, 0.8658) beats d_embed=16 with the *large* body (6.36M, 0.8469). Total parameter count is the wrong frame; the per-city bottleneck is roughly an order of magnitude cheaper to relieve.

**Duration is the largest single lever**, worth +5.9 to +7.8 points (30k→120k) in every configuration. The best model reaches **0.8824 / 0.8930**, widening the margin over the 0.4460 provable ceiling to **+43.6 points** with ~11 points still remaining below the ~0.99 label-stability ceiling of §3b.

> **Two consequences that qualify earlier sections** —
**The regime switched from capacity-limited to data-limited.** The baseline had no train/held-out gap at all (0.01871 vs 0.01915). The scaled 120k runs train to 0.0045–0.0071 against held-out 0.0120–0.0141 — a 44–62% gap. Held-out is still improving, so this is not yet harmful, but further scaling should add examples rather than parameters.

**The participation-ratio result does not survive scaling.** PR rises monotonically 3.41 → 8.50 across the grid. §9 leaned on the transformer sitting at 3.24 — near the intrinsic dimensionality of positions on a sphere — against a parameter-matched set-blind control at 4.83. That is configuration-dependent, not a stable signature, and is retracted as stated; it survives only as a statement about one undertrained configuration.

**Every representational result in §6–§12 was measured on the baseline — the weakest model here.** The embedding null, the depth curves, the transfer matrix and the behavioural reconstruction all require rerunning on `big` before any of them is defensible in a paper.

### 10a · Capacity — the 16-D bottleneck was real

d16→d64 adds +6.7 points of adversarial accuracy and triples linear probe R² (0.066→0.197). PR rises with the budget (3.41→4.05→5.81), so the model spends extra dimensions when given them rather than staying at 3.

### 10b · Duration — positionality is late-forming

Probe quality tracks task accuracy upward, which means the 30k numbers were premature:

| Checkpoint | linear R² | MLP R² | MLP median km | ρ 0–500 km | ρ all pairs |
|---|---|---|---|---|---|
| d16 @ 15k | +0.057 | +0.300 | 3,063 | +0.369 | +0.029 |
| d16 @ 30k | +0.066 | +0.348 | 2,554 | +0.385 | +0.033 |
| d16 @ 60k | +0.134 | +0.539 | 1,890 | +0.501 | +0.054 |
| d32 @ 30k | +0.184 | +0.469 | 2,143 | +0.344 | +0.082 |
| d64 @ 30k | +0.197 | +0.477 | 2,233 | +0.388 | +0.064 |

Note the global column barely moves in any condition. More capacity and more training make the *local* charts sharper; they do not stitch them together.

### 10c · Label space — the decay is partly our design

Log labels enforce constant relative precision. Converting the observed within-pair spread into absolute positional slack:

| Separation | pairs (≥5 obs) | median obs | median within-pair sd(log) | ⇒ km tolerance |
|---|---|---|---|---|
| 0–500 km | 26,506 | 106 | 0.0248 | 8 km |
| 500–1,000 | 50,092 | 96 | 0.1915 | 148 km |
| 1,000–2,000 | 105,829 | 61 | 0.1599 | 236 km |
| 2,000–5,000 | 134,268 | 11 | 0.1213 | 341 km |
| 5,000–10,000 | 627 | 5 | 0.0876 | 457 km |

A 57× tolerance ratio. Retraining with the loss weighted by km² (making it a first-order stand-in for absolute error) **moves the faithful range outward exactly as predicted**:

| Run (both @15k) | 0–500 | 500–1k | 1–2k | 2–5k | 5–10k |
|---|---|---|---|---|---|
| log labels (baseline) | +0.369 | +0.306 | +0.126 | +0.050 | −0.036 |
| km²-weighted | +0.133 | +0.214 | +0.236 | +0.194 | −0.080 |

Worse locally, roughly double at 1–2k, nearly 4× at 2–5k. This is a clean confirmation that **the label space determines which spatial scale the representation is faithful at** — a finding about distance supervision, not about transformers, and it must be stated as such. Beyond 5,000 km nothing appears in either condition, consistent with §1: those distances are undefined.

Caveat: the km²-weighted run reaches only 0.6284 adversarial accuracy and its log MSE is worse by construction, since it optimizes a different objective. The band profile is the interpretable output, not the headline metrics.

## §11 — Residual stream: the map is assembled, not stored  [KEY RESULT]

90,000 token sites from 8,000 examples, all seven layers, 3 city-disjoint folds. The pair MLP is probed identically at each of its hidden layers, per §9.

> **The confound this section exists to handle** —
**Terminology.** The reference below is *not* the set-blind oracle of §5. That one predicts **distance** and defines the 44.6% task ceiling. This one predicts **location** and exists only to quantify leakage. The shared word "oracle" has already caused confusion and the second should be renamed.

Each set is a geographic window, so *which cities are present* already localizes a token. Measured: a reference whose only feature is the true mean position of the other set members reaches **R² = 0.944, median error 851 km** — with no model at all. An untrained transformer reaches linear R² 0.404 at L1 by the same route. Raw `position_xyz` numbers are therefore near-meaningless and must not be quoted.

### Controlled target: position minus the set's true centroid

Set identity is constant within a set, so it cannot help here. This is the honest column.

| Model (MLP reader) | L0 | L1 | L2 | L3 | L4 | L5 | L6 |
|---|---|---|---|---|---|---|---|
| transformer | +0.265 | +0.676 | +0.689 | +0.728 | +0.752 | +0.722 | +0.715 |
| pair MLP | +0.341 | +0.354 | +0.245 | +0.101 | — | — | — |
| untrained | −0.301 | −0.377 | −0.371 | −0.377 | −0.382 | −0.347 | −0.367 |
| set-centroid oracle | +0.082 | — | — | — | — | — | — |

**Depth curve shape: rising then flat.** The transformer nearly triples its city-specific positional content from L0 to L4 (0.265→0.752). The set-blind control starts *higher* at L0 and then **declines** — it discards position as it computes, because it only ever needed one scalar.

### 11a · A width confound in the control, and its correction

The table above reports the **nonlinear reader only**. Laid out against the linear reader, the original run contradicted itself: the control's linear row *rose* (0.221→0.272→0.261) while its nonlinear row fell to 0.101 — below its own linear score, which is a signature of a probe that failed to fit rather than information that is absent.

Cause: the layers are not the same width. The transformer's are 128-dimensional; the pair MLP's hidden layers are **764**. The same probe on the same 30,000 fit tokens faced a six-times-wider input for the control — not the like-for-like comparison §9 requires. Re-probing the control's layers after PCA to 128 dimensions resolves it:

| pos_vs_setmean | L0 | L1 | L2 | L3 |
|---|---|---|---|---|
| pair MLP, native width (32 / 764) — linear | +0.082 | +0.221 | +0.272 | +0.261 |
| pair MLP, native width — MLP | +0.341 | +0.354 | +0.245 | +0.101 |
| pair MLP, PCA→128 — linear | +0.079 | +0.195 | +0.167 | +0.084 |
| pair MLP, PCA→128 — MLP | +0.389 | +0.321 | +0.305 | +0.200 |
| transformer (128 native) — linear | +0.066 | +0.243 | +0.284 | +0.279 |
| transformer (128 native) — MLP | +0.265 | +0.676 | +0.689 | +0.728 |

At matched width the control declines under **both** readers — linear 0.195→0.084, nonlinear 0.389→0.200 — while the transformer rises under both. The contrast holds; the apparent contradiction was the width mismatch. **Always report both readers at matched dimensionality.** Reporting only the nonlinear row, as the first version of this section did, concealed a genuine defect.

### 11b · Is the linear/nonlinear gap a coordinate-system artifact? No.

The displacement targets were expressed in **global Earth-centred axes**. That is suspect: the same physical offset yields different components depending on where on Earth the set sits — 500 km due east is ≈(0,+500,0) km near London but ≈(−383,+321,0) near Tokyo. To emit those numbers a probe must infer the set's location *and* rotate accordingly, a product of two read quantities that a linear map cannot compute but an MLP can approximate. If so, the gap would say nothing about representational format.

Tested by re-expressing the target in the local **East/North/Up frame at the set centroid**, which is frame-invariant and removes the rotation step:

| pos_vs_setmean | global linear | ENU linear | global MLP | ENU MLP | global gap | ENU gap |
|---|---|---|---|---|---|---|
| transformer L1 | +0.264 | +0.225 | +0.705 | +0.685 | +0.441 | +0.460 |
| transformer L3 | +0.297 | +0.258 | +0.745 | +0.724 | +0.448 | +0.466 |
| transformer L4 | +0.300 | +0.253 | +0.746 | +0.712 | +0.446 | +0.460 |
| transformer L6 | +0.275 | +0.228 | +0.700 | +0.679 | +0.424 | +0.451 |
| pair MLP L1 (128d) | +0.194 | +0.161 | +0.352 | +0.340 | +0.157 | +0.180 |
| pair MLP L3 (128d) | +0.086 | +0.089 | +0.241 | +0.242 | +0.155 | +0.153 |

**Hypothesis refuted.** The tangent frame does not close the gap — it widens it marginally, and the linear score *falls* (0.300→0.253 at L4). The gap is a real property of the representation, not of the coordinate system demanded on the way out, and §11's original reading needs no revision on this point.

> **A shared-frame reading was proposed here and is now retracted** —
Global axes beat the local frame by ≈0.04 R² at every transformer layer, which looked like evidence for a **single shared frame**. It is not. Two candidate explanations were tested and the second is the right one.

*Residual centroid leakage (partially true, insufficient).* The ECEF target retains a dependence on the centroid that ENU removes by construction: `d = xyz − centroid` has a nonzero conditional mean given the centroid — the radial curvature offset — and in global axes that offset *rotates with the centroid*, adding direction-varying variance a centroid-aware probe gets for free. Since set composition predicts absolute position at R²=0.944, this was a serious candidate. Measured with the centroid as sole feature, the leakage reference does prefer ECEF, but only by **+0.006 linear / +0.003 MLP** against the transformer's **+0.047 / +0.018** — roughly an eighth of the margin. (It scores 0.006–0.076 on both targets, confirming that centroid subtraction removed essentially all of the leakage that inflates absolute-position probes.)

*An ill-posed pooled fit (the actual answer).* Within any one region the centroid barely varies, so ECEF and ENU differ there by a near-fixed rotation and are **linearly equivalent**. The margin exists only in the fit pooled across regions — and §11c shows no single map transfers across regions, so that pooled probe is fitting a compromise with no consistent target. Which of two arbitrary parameterizations a compromise happens to favour carries no information. **Treat the ECEF/ENU margin as uninformative about frames**, on this ground rather than on the leakage ground.

Also for the writeup: the up component of a centroid-relative displacement is almost pure curvature drop — `U ≈ −h²/2R`, a deterministic function of horizontal distance. Measured: corr(U, −h²/2R) = 0.9988, and h alone explains R²=0.993 of U, with sd 155 km against 878 (E) and 754 (N). So a "3-D position probe" here is **effectively two-dimensional**, and dropping U changes the aggregate by 0.001. A reader will assume otherwise unless told.

### 11c · Cross-region transfer — the direct frame test

The frame question is answered directly by asking whether one probe works everywhere. Fit the positional probe on sets from one continent, evaluate on another. One global frame ⇒ it transfers. A patchwork of per-region charts in unregistered orientations ⇒ within-region succeeds, cross-region fails. Cities are held disjoint identically in every cell including the diagonal (the fit set is always half the fit-region's cities; evaluation always excludes them), so the diagonal is a genuine held-out-city baseline and not a memorization advantage the off-diagonals do not also pay.

| L4, MLP reader — fit ↓ / eval → | Africa | Asia | Europe | N. America | S. America |
|---|---|---|---|---|---|
| Africa | +0.805 | −1.207 | −0.341 | −0.190 | −0.898 |
| Asia | −1.408 | +0.842 | −0.729 | −0.589 | −0.729 |
| Europe | −0.919 | −0.835 | +0.898 | −0.781 | −1.396 |
| N. America | −0.448 | −1.411 | −0.798 | +0.876 | −2.107 |
| S. America | −1.047 | −0.794 | −1.695 | −1.276 | +0.756 |

> **Result — no shared frame** —
Within region, on held-out cities, the probe is strong: **0.756 – 0.898**. Across regions, **all twenty off-diagonal cells are negative** — worse than predicting the mean. The pattern replicates at L1 and under the linear reader: **40 of 40 off-diagonal cells negative across all four panels**, every diagonal ≥ 0.42. A probe fitted in Europe does not merely degrade in Asia; it actively mispredicts.

This is the strongest direct evidence in the project for the *local charts* reading. Neighbourhood geometry is real and well-formed, and the charts are **not registered to one another**. Previously this was inferred from a decaying correlation curve (§8c); it is now measured.

Depth buys a little cross-region consistency without approaching transfer — Africa→Europe is −0.341 at L4 against −0.809 at L1 under the MLP reader — so the frames are not becoming aligned so much as slightly less mutually contradictory.

Scope: this concerns displacement targets only. §6's embedding null targeted absolute position, which has no frame ambiguity, and the `log_dist` depth curve is a scalar with no orientation; both are unaffected. The `source_rel_xyz` variant of this test — displacement in the *source's* own ENU frame, where the tangent argument is strongest — is still running.

### Source-relative displacement — impossible at layer 0 by construction

The embedding is a pure function of city identity and knows nothing of which token was tagged, so any accuracy here is necessarily built in context. It scores ~0 at L0 exactly as required, which validates the pipeline.

| Model | Reader | L0 | L1 | L2 | L4 | L6 |
|---|---|---|---|---|---|---|
| transformer | linear | +0.033 | +0.377 | +0.402 | +0.397 | +0.384 |
| transformer | MLP | +0.143 | +0.872 | +0.870 | +0.898 | +0.910 |
| pair MLP | MLP | +0.778 † | +0.705 | +0.449 | — | — |
| untrained | MLP | −0.160 | −0.199 | −0.198 | −0.150 | −0.062 |
| set-centroid | MLP | +0.015 | — | — | — | — |

† the pair MLP's L0 *is* [e_source ; e_dest], so both cities' embeddings are literally present — 0.778 is expected and again declines with depth. Its `source_xyz` at L0 reaches 0.998 for the same trivial reason, which serves as a positive control that the extraction is correct.

### The label itself becomes progressively linearly available

| log_dist, linear reader | L0 | L1 | L2 | L3 | L4 | L5 | L6 |
|---|---|---|---|---|---|---|---|
| transformer | +0.085 | +0.558 | +0.800 | +0.863 | +0.898 | +0.928 | +0.956 |
| untrained | −0.002 | +0.024 | +0.021 | +0.023 | +0.025 | +0.020 | +0.026 |

Monotonic across depth, with the linear/MLP gap closing from 0.36 at L1 to 0.014 at L6 — the answer is being computed and progressively linearized toward the readout head, which is what the architecture's deliberately linear head was designed to force.

## §12 — Behavioural reconstruction: the output is geometry-consistent  [KEY RESULT]

Label-free, and immune to representational parameterization questions. For each of 40 subsets, every city is tagged as source in turn to assemble a full model-generated distance matrix; the largest connected component (median 23 cities) is reconstructed by MDS and compared against MDS of the *true travel* matrix — not against real coordinates, since detour distortion is present even with perfect predictions.

| Measure | value | reading |
|---|---|---|
| Procrustes: predicted vs true travel | 0.1052 ±0.0856 | the correct test |
| Procrustes: true travel vs real globe | 0.2194 ±0.0985 | intrinsic detour distortion |
| Procrustes: predicted vs real globe | 0.1287 ±0.0590 | — |
| Triangle violation rate, predicted | 5.07% ±1.09 | median excess only 3.6% |
| Triangle violation rate, true | 0.00% | must be zero — harness check |
| Symmetry disagreement |d(i,j)−d(j,i)| | 6.0% median, 23.3% p90 | two independent forward passes |
| Median relative error vs true travel | 5.74% | — |

> **The contrast to carry into the paper** —
**0.105 versus 0.973.** The same model whose embedding table reconstructs the globe at disparity 0.973 (i.e. not at all) produces *behaviour* that reconstructs true travel geometry at 0.105 — and it does so more faithfully than travel geometry itself matches the real globe (0.219). Its distances nearly obey the triangle inequality and are nearly symmetric, neither of which is guaranteed by low average error.

## §13 — Claims retracted during this work  [CORRECTIONS]

Recorded deliberately: each of these was asserted before being measured, and each would have entered the paper as an error.

| Claim as originally made | What measurement showed |
|---|---|
| "The run is converged; PR flat since step 2,000." | Adversarial accuracy rose 0.7364→0.7400 over the final 4k steps, and doubling to 60k steps adds +6.0 points. Materially under-trained. |
| "Windows are 300–3,000 km, so distant pairs never co-occur — that explains the local-only result." | Quoted the dataclass defaults, not the config used. Real windows are 1,500–6,000 km; 58.7% of pairs 2,500–5,000 km apart carry a label. The explanation is false below 5,000 km and the null is correspondingly stronger. |
| "Longer hops can cross water because short hops can't contain 60 km of sea." | Wrong mechanism. Measured: longer candidate edges cross wide sea more often (18.2% vs 6.5% blocked); redundancy is not a factor (severed/blocked 2.06 vs 1.98). |
| "~18 observations per pair in the corpus." | Off by ~9×; actual was 1.9. Pair space grows as V2.32, not saturating. Prompted the G2 obs/pair floor of 5. |
| "Shrink windows as 1/√V to preserve density." | Sweep showed shrinking windows destroys the barrier phenomenon entirely. |
| "The embedding collapse is evidence of a world model." (V=800) | Retracted at V=800 when the pair MLP matched it (5.04 vs 4.79). Reinstated at V=2,092 only as a comparative result (4.83 vs 3.24). |
| "Embedding participation ratio 3.24 is close to the intrinsic dimension of positions on a sphere, and cleanly separated from the set-blind control at 4.83." | Retracted as stated. PR rises monotonically to 8.50 across the capacity × duration grid, so it is a property of the configuration rather than of induced spatial structure. Holds only for d_embed=16 at 30k steps. §10z |
| Implicit throughout §6–§12: representational conclusions drawn from the baseline checkpoint. | That checkpoint is the weakest of eight in §10z — 0.7400 against 0.8824 for the scaled model. All probe and reconstruction results are provisional pending a rerun on big. §10z |
| "The transformer-rises / control-declines contrast is the cleanest single piece of evidence in the project." | Overstated, and reported from the nonlinear reader only. Against the linear reader the two models initially looked identical, and the control scored below its own linear row — a failed probe fit caused by a 764-vs-128 width mismatch. At matched width the contrast holds under both readers, but the original statement was unsupported as made. §11a |
| "The linear/nonlinear gap shows the information is not laid out plainly." | Correct, but only established after testing the alternative. Displacement targets were in global axes, which requires a location-dependent rotation a linear probe cannot compute. Re-running in a local ENU frame did not close the gap, so the reading survives — but it was asserted before the control existed. §11b |
| "Global axes beating a local tangent frame is mild evidence for a single shared frame." | Retracted. The ECEF target retains a centroid dependence ENU removes, and set composition predicts centroid position at R²=0.944, making leakage a serious candidate — though measurement showed it explains only ~1/8 of the margin, the rest being an artifact of pooling a fit across regions that share no frame. Cross-region transfer settled it directly: 40 of 40 off-diagonal cells negative against diagonals of 0.42–0.90. There is no shared frame, and the ECEF/ENU margin is uninformative about frames. §11b, §11c |
| Implicit: reporting a "3-D position probe" without qualification. | The up component of a centroid-relative displacement is almost pure curvature drop: corr(U, −h²/2R) = 0.9988 and h alone explains R²=0.993 of U. The target is effectively 2-D; dropping U moves the aggregate by 0.001. Stated plainly in §11b. §11b |
| Implicit: "residual-stream position proves in-context assembly." | Flagged before reading: set-composition leakage gives an untrained model R² 0.404 and a no-model centroid oracle 0.944. Only the centroid-subtracted target supports the claim. |
| "The Bering Strait is 89.8 km, exceeding W; continents are therefore disconnected." | The strait's width is irrelevant at this vocabulary. The nearest Asian and North American cities of ≥250,000 people are 4,450 km apart — 6.5× the length cap — so the Americas stay disconnected even at W = ∞ and a 1,000 km cap. Water was never the binding constraint on that ocean. §17 |
| "The water budget prunes long edges hardest, which is silently localizing the corpus." | Stated as the motivation for the max-crossing fix, and measured false. The cumulative rule cost 1.3% of candidate edges and 0.5 points of acceptance. Acceptance still falls 35.1%→20.2% across the radius range with water switched off entirely, so the localization is the k-NN graph, not the water rule. §17 |
| "W = 50 km does not admit the crossings it was chosen to admit — 17 of 23." | Measured on the direct city-pair *edge*, which is a question the corpus never asks. Re-asked as a path question at the same operating point: 20 of 23, with Gibraltar open at detour 2.07, Fehmarn at 1.73 and the Great Belt connected at 4.72. §19d |
| "The best W separation is ≈105 km (21/23), so W should be raised." | Withdrawn as a recommendation. The tally is flat at 19–21 of 23 across an 11× range of vocabulary size, two of the three failures at W=50 are decided in the last kilometre of the budget (Dover by 830 m, Tsugaru by 60 m), and at least one label is wrong (the Tyrrhenian "shut" is the Strait of Messina, which road journeys cross). 23 curated points cannot select a global parameter. §19g, §19j |
| "Twenty cities carry 22% of long-range traversals, a 13× enrichment — the barrier funnels routes." | The enrichment is real and the gateway-routing reading survives, but the attribution to water does not. With W = ∞ on the identical vocabulary and geometry, traversal enrichment is 13.5× against 13.0×. Removing every barrier does not reduce the concentration. It is geometric centrality. §19h |
| "The acceptance plateau at high α (4.1/19.8/34.9/51.3%) marks a working point." | It is a percolation curve. Flatness arrives only in the supercritical regime where the longest admitted hop reaches 7,129 km, which is not travel. α is not to be selected for flatness. §19j |
| "Adaptivity earns its place; *which* percentile does not — so a stable adaptive definition should be available." | Half right. A cap taken over the whole within-window vocabulary is deterministic given the window (1.00× spread) and bounds the longest hop far better (2,074 km against 3,425 at a matched 680 km cap), but it does not reach the adaptive coverage curve: 5.7% acceptance in wide windows against 10.8%, and 0.02% of pairs labelled beyond 5,000 km against 0.23%. The within-window instability and the radius-adaptivity are the same fact — the statistic is computed on a sparse draw — so removing one removes the other. §19i |
| Implicit: "the population threshold is a threshold on city population." | The pipeline reads GeoNames `population`, which is a municipality figure for most places but carries upazila and district figures elsewhere — Hāthazāri enters at 498,179, which is its *upazila*, against an unstated town population. 5.6% of the 250k vocabulary exactly matches an administrative unit within 25 km, and that is a lower bound. §19a |
| Implicit: "lowering the population threshold would repair connectivity, monotonically." | Acceptance is U-shaped in vocabulary size: 19.94% at 250k, 16.80% at 100k, 17.64% at 50k, 22.84% at the full 15k set. The dip reproduces with water switched off under paired draws and no coarse geometric summary of the subset explains it; the recovery is entirely the water rule biting less (reach cost 0.104 → 0.081), since water-free reach at 15k equals 250k exactly. Supervision per city falls 10.7× on the way. §19c |
| "Of the 11,199 places the dedup drops, 524 are merged across more than 1 km of water." | 564. Recomputed from the merge list against the same 1 km threshold on the longest single crossing (565 on the cumulative, so the reduction is not the discrepancy); §19b's figure came from an ad-hoc pass whose code was not kept. The count is threshold-sensitive: 646 at 0.5 km, 486 at 1.5 km. §20a |
| "The Bosphorus row of the audit is untestable because the dedup deleted Ümraniye." | Ümraniye is not in `cities15000` under any spelling, so that row was never testable and the dedup is not why. The node the dedup deleted is **Üsküdar** (524,452, absorbed into Istanbul across 4.4 km of water). With the row repointed and the dedup fixed, the Bosphorus is open at detour 1.00. §20a |
| "The Aegean crossing is untestable — Izmir is absent from the vocabulary." | An encoding artefact. The vocabulary carries `İzmir` with a Turkish dotted capital I; the name lookup missed it. Corrected, the row becomes a *failure* (a path exists where the intent says "shut"). This had been reported as a vocabulary result. §20a |
| "The Tyrrhenian crossing is shut." | Dropped from the tally. Its measured narrows is the Strait of Messina, which road journeys cross by ferry, so the intended verdict is wrong and scoring against it was counting a correct answer as an error. §19j flagged this and did not apply it; §20a applies it. |
| Implicit: "the sampling regime is the prime suspect — prior comparisons may not survive changing it." | Half wrong, in an informative way. The water-attributable share of disconnection falls *monotonically in n* at every radius, so all sixteen cells of the specified {60,120,250,500} × {500,1500,3000,6000} grid are worse than the corpus's own 18.2% — the grid searched upward along the axis that hurts. Searching downward does help: n fixed at 20 with a 6,000 km radius reaches 29.8%, a 1.6× improvement. But 50% is first reached at n = 8, below the pipeline's own n_min, so no legal regime meets the gate. §20c |
| Implicit: "the detour filter guarantees the barrier is doing work." | 85.6% of accepted examples still clear the τ=1.3 detour threshold with water removed entirely, and 65.5% of total detour excess is sparsity-caused. The filter selects stringy k-NN subsets, not barrier-routed ones. §20d |
| "The cap may have stopped being a design lever, with k carrying the structural burden." | Inverted. The cap rejects 47.8% of k-NN candidate edges at the operating point, while doubling k from 6 to 12 adds 9% more candidate edges and moves acceptance 0.40 pp, largest-component share 0.001, and the crossing tally not at all. The cap is the binding rule; k is the nearly-inert one. §20f, §20g |
| "Locality, cap and water are orthogonal." | They are nested, not orthogonal: `candidate_mask` applies locality then the cap, and only surviving pairs are ever tested for water. Each rule sees only what the previous one left. §20g |
| "The U-shaped acceptance dip needs a per-example explanation." | The dip is real (≈ −2.7 pp, 250k → 100k) but sits under a flip rate of 71.5% that the *draw alone* produces — measured by pointing both arms at the same vocabulary. The flipped group's signature (largest component 0.70 → 0.42, median NN 264 → 222 km) reproduces exactly in that null, so it is regression to the mean of the draw, not a vocabulary mechanism. §20e |
| "Lower thresholds add differently-shaped entities — administrative units at district centroids — which occupy different graph positions." | Refuted. Administrative entries are 5.2% of the nodes orphaned from the source against a 5.6% base rate, i.e. slightly *under*-represented, and the flipped group's admin share is lower than the same-vocabulary null's. The §19a bias in the vocabulary is real and still needs its methods paragraph; it is not what moves acceptance. §20e |

## §14 — Code changes and defects found  [INFRASTRUCTURE]

### New modules

| File | Purpose |
|---|---|
| src/swm/recover.py | Unreachable-position handling; component restriction, weighted SMACOF, classical MDS, triangle-violation rate |
| src/swm/probes.py | Stage-1 embedding probes: city/blocked folds, readers, selectivity controls, locality curve |
| scripts/probe_residual.py | Stage-2 layer-wise probes with set-composition controls; probes the pair MLP identically |
| scripts/behavioural_recon.py | §12 — model-generated distance matrices, MDS, triangle and symmetry checks |
| scripts/generate_parallel.py | Parallel generation with per-worker SQLite copies (NFS/WAL hazard) and --merge-only recovery |
| scripts/score_seeds.py, train_pair_mlp.py, run_probes.py | Multi-seed aggregation, the §5 control, stage-1 probe driver |
| src/swm/coast.py | §19 — densified coastline, distance to shore, and the opposite-shore gap rule (a different ring, or the same ring reached only by a shore walk 10× the straight line) |
| scripts/attempt_log.py, filter_forensics.py | §19 — every generation attempt logged with its window centre, pre-filter reachable fraction and rejection reason; the W=50 / W=∞ paired attribution |
| scripts/crossing_audit.py, score_crossings.py | §19d — the 23 crossings asked as a path question, with the narrows width measured off the coastline |
| scripts/coastal_augment.py, gateway_null.py, label_variability.py | §19e/h/k — the geometric coastal rule, the W=∞ centrality control, the label-variability check |
| scripts/cap_sweep2.py, report_cap_sweep2.py, analyze_attempts.py, filter_geography.py, report_forensics.py | §19 — the two window-level cap arms and the reporting for the whole pass |

### Defects found and fixed

**§19: the wet cache assumes the vocabulary is a population prefix.** `WetCache` is keyed on the row index of the full 22,879-city frame, and every vocabulary so far has been a prefix of it, so a vocabulary's own row index and the cache key coincide — every call site passes local indices and is right by accident. A coastal-augmented vocabulary is not a prefix. `scripts/attempt_log.py` was passing local indices, which returns *another city pair's* water for exactly the 1,108 augmented nodes, silently and with plausible values, in the one experiment those nodes exist for. Caught before the run; fixed by carrying a `global_id` column on any non-prefix index and passing that to the cache. Also `src/swm/geo.py` now sets `PRAGMA busy_timeout=300000` on the cache connection — writers hold a transaction open for minutes and a concurrent reader was dying on `database is locked`.

| Defect | Impact |
|---|---|
| run_probes.py looked for {tag}_pilot_seed{s} while runs were {tag}_full_seed{s} | Silent. Loaded only pair MLPs — no transformer, no untrained floor. Would have produced a clean-looking report with the subject of the paper absent. Now hard-fails. |
| Landmass cache not keyed to vocabulary | 800 labels loaded for a 2,092-city corpus; crash. Now keyed by city-index SHA plus a length check. Correct labels are 58 landmasses / 69% largest, not 33 / 29%. |
| pipeline.sh printed "PIPELINE COMPLETE" after the probe stage crashed | No error check on the final stage. All four stages now || die. |
| ssh host "… &" does not detach | Seed 2 never launched; the wait loop hung 21 hours. Replaced with a launcher script invoked over ssh. |
| Unset OMP_NUM_THREADS during parallel generation | 32 workers × 40 threads vs ulimit -u 2000; 4 workers died, driver treated it as fatal before merging. Thread pinning + --merge-only recovered 787,500 examples. |
| Pair MLP saved only its embedding table, not net.pt | Its hidden layers could not be probed at all — required a retrain to satisfy §11's like-for-like requirement. |
| G2 gate keyed on repeat fraction alone | Would have passed a 1.9-obs/pair corpus at ~40% repeats. Added a hard floor of 5 obs/pair. |

Three of the above — the run-name mismatch, the pipeline success banner, and the pair MLP's unsaved weights — were silent failures that produced no error at the time. Worth a methods-section sentence about how the analysis pipeline was validated.

## §15 — Open questions and next steps  [OPEN]

### Blocking on a decision

- **RQ4 selection effects** — recommendation is to re-key density onto the subset's own `median_nn_km`. Unanswered.

- **Reachability head** — recommendation is a separate run, keeping the §4 objective as the headline. Unanswered.

- **Global connectivity.** Testing any global-map claim requires a corpus change. The earlier recommendation — "W > 89.8 km or explicit sea links" — is superseded: raising W does not work at any value, because the vocabulary has no city within 4,450 km of the Bering Strait's far side. The options that remain are a **denser vocabulary** (lower the population threshold near the crossings), **explicit sea links** as edges of stated cost, or a **larger length cap**, and each changes what the task measures. §17

  Updated by §19. A globally lower threshold is now measured and costs more than it buys: it lowers acceptance, raises the component count and divides supervision per city by 4.5 at 50k. The **geometric coastal rule** of §19e is the targeted form of the same idea and it puts the nodes in the right places — 1,108 rather than 20,748, Gibraltar at detour 1.20 — but as stated it costs 2.6× in acceptance, because the admitted nodes connect to each other rather than to the existing vocabulary. It needs a connectivity qualifier before it is usable, and that variant is unmeasured. The Bering row is unchanged: no vocabulary tested puts a city within reach of that strait.

- **The 10 km dedup merges across water** (§19b) and collapses both shores of any strait narrower than 10 km into one node, which is why the Bosphorus cannot be tested at all. Whether to make the dedup water-aware is an open corpus-design question; it is upstream of both the threshold and the coastal rule.

### Queued measurements

- **1:10m coastline stability** — §3b perturbs one scalar and finds a ~99% ceiling. Re-deriving the coastline at 1:10m perturbs the geography itself and is the stronger test; data downloaded, run pending.

- **Scaling grid in flight** — d64 body-6.3M @120k, d64 body-1.2M @120k, and d16 body-6.3M at both 30k and 120k. The last isolates *body capacity*, the one axis never varied: d16→d64 added only 8.7% of parameters (all in the embedding table) yet +6.7 points, so "1M parameters is too few" is currently unsupported as a diagnosis. Watch train/held-out divergence — at 6.5M parameters against 18.3M labelled slots the binding constraint may switch to corpus size.

- **Bilinear probe** — fit a bilinear/kernel readout from embedding *pairs* to log travel distance, held out on unseen pairs. If it succeeds where xyz probing fails, that identifies the frame as a warping optimized for log-distance readout rather than Euclidean geometry, converting the null into a positive RQ2 answer.

- **Residual probe across seeds and interventions** — currently seed 0 only; d64 and long60k should be probed at depth given §10.

- **Next-hop target** — specified but not implemented; requires rebuilding subset graphs with predecessor tracking.

- **`detour_coupling` is broken** — ρ ≈ −0.35 for every model including untrained, where the hypothesis predicted positive for set-blind models. A geographic confound in the fold structure. Fix or drop; it currently discriminates nothing.

- **Never built** — §6.3 achievability ceiling at 1:10m coastline; §6.5 exposure analysis (data exists; 94/800 cities had zero exposure at V=800); `test_shard_roundtrip.py`; models on the `winf`/`w0`/`nullctl` controls.

## §16 — Suggested claim structure  [FOR THE PAPER]

Ordered by how well the evidence supports each, strongest first.

- **Subset-conditioned distance supervision produces a model that provably exceeds every pairwise-lookup strategy.** +29.2 points over a class-wide bound, holding on never-supervised pairs in never-seen sets, across three seeds. Supported without qualification.

- **The learned spatial structure is assembled in context, not stored in the token embedding.** Centroid-controlled positional content rises 0.265→0.752 with depth while a set-blind control declines 0.341→0.101; behaviourally the output reconstructs true travel geometry at disparity 0.105 against the embedding's 0.973. Supported for seed 0; needs replication across seeds.

- **Embedding positionality is a by-product of distance regression and is not diagnostic of a world model.** Demonstrated by a parameter-matched control that cannot do the task yet is 85% as positional. This is a methodological contribution — it invalidates a probe-the-embedding result other work may report uncritically.

- **Label space determines the spatial scale at which the representation is faithful.** Log labels impose a 57× tolerance gradient; km²-weighting moves the faithful band outward as predicted. A finding about distance supervision generally, and a caveat on our own headline.

- **Do not claim a global map.** Not supported, and not currently testable — the graph is disconnected across oceans by construction.

## §17 — The water rule was cumulative; fixing it changes almost nothing  [REFUTED MECHANISM]

The water budget as implemented summed over-water length along an edge, so a coastal route grazing four separate 15 km inlets was rejected exactly as hard as one 60 km strait. That contradicts the design intent — narrow crossings passable, open ocean not, a statement about *individual* crossings — and it prunes long edges hardest, since a longer segment accumulates more grazing incidents purely by being long. The hypothesis was that this was silently localizing the corpus and that it explained the 74.7% disconnection rejection rate.

**The rule is now `max` over the intersection pieces rather than `sum`** (`WaterMask.wet_pieces_km`, `EdgeRules.water_rule`). The hypothesis it was meant to test is refuted: the artifact is real, measurable, and small.

### The paired experiment

Every rule-independent draw — window centre, radius, subset size, membership, source — happens before water is consulted, and rejection consumes no randomness. One RNG stream therefore yields the *identical* sequence of attempts under either rule, so the two corpora differ only in which edges the budget admitted. No matching or reweighting is needed. 600,012 paired attempts, `scripts/compare_water_rule.py`, corpus parameters identical to main2k. A third condition, W = ∞, is carried throughout: without it, an acceptance rate that falls with radius under both water rules cannot be attributed to water rather than to the k-NN graph running out of stepping stones.

| | sum (cumulative) | max (crossing) | no water |
|---|---|---|---|
| acceptance | 19.45% | 19.92% | 28.51% |
| rejected, disconnected | 75.26% | 74.56% | 60.51% |
| edges kept of candidates | 83.2% | 84.5% | 100% |
| edges per subset | 57.8 | 58.8 | 69.5 |
| masked positions | 30.4% | 30.1% | 23.0% |
| detour ratio p50 / p90 | 1.096 / 1.634 | 1.095 / 1.633 | 1.088 / 1.528 |
| obs per co-occurring pair | 7.77 | 7.73 | 7.89 |
| within-pair log-distance std | 0.1133 | 0.1123 | 0.1142 |
| accepted radius median | 2,443 km | 2,454 km | 2,693 km |
| subset extent median | 4,081 km | 4,096 km | 4,456 km |
| subset median NN | 226 km | 227 km | 241 km |

The accumulation artifact costs **1.3% of candidate edges** and **0.5 points of acceptance**. Water in total costs 9.1 points, so the artifact is 5% of the water effect and 0.6% of the attempts.

The edges it recovers are the right ones, which is why the change stands regardless of its size. Sorted by cumulative wet length, the pairs the max rule admits and the sum rule rejected are the Japanese Inland Sea (Matsuyama ↔ Yokosuka: 191 km of cumulative water, nothing wider than 38 km), the South China coast (Zhanjiang ↔ Shanwei: 242 km cumulative, 44 km widest), the Brazilian coastal strip (Duque de Caxias ↔ Santos), and the Lake Victoria basin — all routes a road actually takes. The rescue rate is highest for *short* candidate edges (17.4% of blocked pairs under 300 km, 8.0% at 300–700 km, 2.9% beyond 1,500 km), which is the opposite of the "long edges accumulate more grazing" prediction: long blocked edges are blocked because they cross open ocean once, and no reduction fixes that.

### Acceptance against window radius — the key diagnostic, and it comes out negative

The prediction was that acceptance collapses at large radii under the cumulative rule and holds under max-crossing. It does not hold under either.

| window radius | sum | max | no water |
|---|---|---|---|
| 1,500–1,900 km | 29.1% | 29.8% | 35.1% |
| 1,900–2,400 km | 26.5% | 26.8% | 33.3% |
| 2,400–3,000 km | 22.7% | 23.2% | 31.6% |
| 3,000–3,800 km | 17.5% | 18.0% | 27.6% |
| 3,800–4,700 km | 12.1% | 12.6% | 23.4% |
| 4,700–6,000 km | 8.9% | 9.3% | 20.2% |

![Acceptance and reachability against window radius under the cumulative rule, the max-crossing rule, and no water](runs/water_rule_compare/acceptance_vs_radius.png)

Acceptance falls by 3.3× across the radius range **with water switched off entirely**. The decay is mostly the k-NN graph, not the ocean: a 6,000 km window scatters 20–50 cities so thinly that the source cannot reach half of them through 6 nearest neighbours capped at 3× the subset median NN, whatever the water does. Water adds a penalty that does grow with radius (−6.0 points at 1,500–1,900 km, −10.9 at 4,700–6,000), but the accumulation artifact accounts for 0.4 of those 10.9 points at the far end.

### The radius distribution has not collapsed

| | p25 | median | p75 | p95 | mean |
|---|---|---|---|---|---|
| log-uniform prior | 2,123 | 3,011 | 4,256 | 5,601 | 3,253 |
| after acceptance, sum | 1,893 | 2,443 | 3,360 | 5,125 | 2,766 |
| after acceptance, max | 1,894 | 2,454 | 3,383 | 5,145 | 2,778 |
| after acceptance, no water | 1,995 | 2,693 | 3,817 | 5,426 | 3,009 |

The median moves from 3,011 to 2,443 km — a 19% contraction, not a collapse toward the 1,500 km floor. The p95 barely moves (5,601 → 5,125). The effective corpus is somewhat more local than the config implies, and the max rule recovers 2% of the gap.

### Long-range supervision, at equal corpus size

Distinct vocabulary pairs ever co-occurring in a subset / ever carrying a label, 116,677 accepted examples per condition:

| true separation | pairs | co-occur (sum → max → none) | labelled (sum → max → none) |
|---|---|---|---|
| 0–1,000 km | 88,208 | 100% → 100% → 100% | 86.9% → 88.3% → 98.9% |
| 1,000–2,500 km | 213,116 | 100% → 100% → 100% | 67.9% → 69.4% → 91.1% |
| 2,500–5,000 km | 427,426 | 99.9% → 99.9% → 100% | 27.2% → 28.2% → 43.5% |
| 5,000–10,000 km | 763,011 | 56.4% → 57.1% → 65.5% | **1.55% → 1.67% → 5.09%** |
| >10,000 km | 695,425 | 0.7% → 0.7% → 1.2% | 0.00% → 0.00% → 0.01% |

Beyond 5,000 km the max rule buys 8% relatively more labelled pairs; removing water entirely buys 3.3×. Beyond 10,000 km nothing is labelled under any condition, because the window radius tops out at 6,000 km — that ceiling is the generator's, not the water's.

### Why no global frame is possible — it is the vocabulary, not the strait

`scripts/global_connectivity.py` builds the graph over all 2,092 cities and counts components across (water rule × W × length cap). At the corpus's own length scale (cap 680 km = 3 × the 227 km subset median NN):

| | W=0 | W=50 | W=100 | W=1000 |
|---|---|---|---|---|
| components, sum | 186 | 66 | 51 | 16 |
| components, max | 186 | **58** | **44** | 16 |
| largest component, sum | 50.6% | 53.6% | 56.5% | 70.3% |
| largest component, max | 50.6% | **56.1%** | **65.5%** | 70.3% |

Here the rule change is worth something real: at W = 50 it removes 8 components, and `max` at W = 100 matches `sum` at W = 200 — roughly a doubling of the effective budget. It just does not translate into acceptance, because the components it merges are small and coastal.

North and South America are in the largest component in **0%** of cells, at every cap up to 1,000 km and every W up to 1,000 km, under both rules. The reason is not water. The shortest link the vocabulary offers between Asia and North America is Komsomolsk-on-Amur ↔ Anchorage at 4,450 km, which fails the length cap by 6.5×; Africa ↔ N.America is 4,608 km, Europe ↔ S.America 5,602 km. At a 250,000-population threshold there is no city within reach of the Bering Strait on either side, so the strait's 89.8 km never comes up. **Reconnecting the world requires a denser vocabulary or explicit sea links, not a larger W** — which changes the earlier recommendation in §15.

### Corpus `main2k_max`, regenerated

787,520 examples, 4,001,643 attempts, 19.68% accepted (main2k: 787,500 / 4,098,082 / 19.22%), same seeds, same everything else. Gate G2 **PASS**. The two corpora are statistically indistinguishable on every diagnostic the gate reads:

| | main2k (sum) | main2k_max (max) |
|---|---|---|
| detour ≥1.3 | 24.92% | 24.91% |
| masked positions | 30.40% | 30.14% |
| reach fraction | 70.09% | 70.44% |
| obs per co-occurring pair | 33.16 | 32.36 |
| within-pair log std | 0.1208 | 0.1207 |
| set-blind oracle MSE | 0.03316 | 0.03266 |
| haversine MSE | 0.05846 | 0.05801 |

## §18 — Cap-definition sweep and the W=50 calibration  [CORPUS DESIGN]

Structural evidence only: no model was trained for this section, because accuracy is not
comparable across corpus definitions. Everything below runs on generated graphs and
label sets. Artifacts: `runs/cap_sweep_{stability,health,globality}.json`,
`runs/strait_check.json`, `runs/cap_sweep/{table.md,metrics_vs_realized_cap.png,acceptance_vs_radius.png,cap_stability.png}`.

### 18a · W = 50 km does not admit the crossings it was chosen to admit

Gate G1 measures strait widths in isolation. The corpus never asks that question — an
edge is judged on water along the **great circle between two cities**, not at a strait's
narrowest point. Tested on the vocabulary pairs that would actually have to carry each
crossing, the max rule matches design intent on **17 of 23**:

| shut, but intended open | city pair | longest crossing |
|---|---|---|
| Gibraltar | Málaga–Tangier | 117 km |
| Gibraltar | Málaga–Tétouan | 134 km |
| Tsugaru | Aomori–Hakodate | 104 km |
| Dover | London–Gent | 94 km |
| Great Belt | Copenhagen–Århus | 78 km |
| Fehmarn Belt | Copenhagen–Kiel | 65 km |

Gibraltar is 14 km wide; the Málaga–Tangier line crosses the Alboran Sea 117 km out.
All eight intended-shut crossings are correctly shut. Sweeping W, the best separation is
**W ≈ 105 km (21/23)**, and no W separates cleanly: intended-shut Irish Sea (105 km) and
North Channel (109 km) sit inside the intended-open range, which runs to 134 km. The
rule change reopened **none** of these — every one of the six is blocked by a single
wide crossing, not by accumulation. Copenhagen currently reaches Malmö and nothing else.

### 18b · Cap stability — the premise was wrong

300 window centres × 40 resamples of the same window, spread of the realized cap:

| statistic | level p50 | within-window p95/p5 | within-window IQR/median |
|---|---|---|---|
| median NN | 223 km | 2.30× | 0.35 |
| p75 NN | 372 km | 2.09× | 0.32 |
| p90 NN | 577 km | 2.12× | 0.32 |
| absolute km | fixed | 1.00× | 0.00 |

p90 is **not** less stable than the median; the median is marginally the worst of the
three. No percentile is disqualified relative to the others. What the table does show is
that *every* relative definition carries a ~2.1–2.3× composition-driven spread — for a
fixed window, the realized cap is 220 km or 490 km depending on which cities were drawn.
That is subset-composition dependence in the label for reasons unrelated to geometry,
and it is a property of the current design, not only of the alternatives. Absolute caps
in km were therefore added to the grid as the zero-spread comparator.

### 18c · The sweep — 4 definitions × realized cap, 600,012 paired attempts

Full table in `runs/cap_sweep/table.md`; 17 configurations, one RNG stream, identical
draws. Two columns need reading carefully: **masked** is over all attempts including
rejected ones (not comparable to §2's post-acceptance 30.4%), and **detour max** is over
a 400k-per-worker subsample. Coverage is at a matched 21,000 examples per configuration,
so its absolute level is far below the 787,500-example figure in §2 and only the ratios
between configurations are meaningful.

| definition | realized cap | accept | accept 3.8–6k km | hop p95 | hop max | 2k–5k labelled | >5k labelled |
|---|---|---|---|---|---|---|---|
| abs | 700 | 24.7% | 3.5% | 700 | 700 | 6.9% | 0.00% |
| **median α=3 (current)** | **673** | **19.8%** | **10.8%** | **1,488** | **3,425** | **11.4%** | **0.16%** |
| p75 α=2 | 749 | 25.8% | 15.5% | 1,538 | 3,495 | 12.7% | 0.19% |
| median α=4 | 898 | 34.9% | 25.1% | 1,939 | 4,734 | 17.5% | 0.41% |
| abs | 1,400 | 47.6% | 28.1% | 1,396 | 1,400 | 20.5% | 0.22% |
| median α=6 | 1,346 | 51.3% | 45.2% | 2,639 | 5,560 | 23.7% | 0.88% |
| p90 α=3 | 1,721 | 57.7% | 53.4% | 3,006 | 6,688 | 25.6% | 1.04% |
| p90 α=6 | 3,441 | 60.2% | 56.7% | 3,523 | 7,129 | 26.9% | 1.18% |

**The three percentile definitions lie on one curve against realized cap**, for every
metric. p90 α=2 (cap 1,147) and p75 α=3 (cap 1,124) agree to within 0.6 points of
acceptance and 0.4 points of coverage. The percentile choice is a reparameterization of
the cap level and carries no independent information.

**The absolute cap is not on that curve.** At matched median cap it accepts fewer wide
windows (28.1% vs 45.2% at ~1,350–1,400 km) and labels a quarter as many pairs beyond
5,000 km — but bounds the longest hop at the cap instead of ~2× it. Adaptivity earns its
place; *which percentile* does not.

**Adaptivity is what flattens acceptance against window radius.** p90 runs 61%→62%→57%
across the three radius bands; the absolute cap at a comparable level runs 49%→34%→28%.
In a wide window the subset is sparse, the NN statistic rises, and the cap grows to meet
it — which is the mechanism §17 found missing when water turned out not to be the cause
of the radius decay.

### 18d · Globality — the target is embeddable, and the long-range metric is gateway-routed

Computed on the global graph over the vocabulary, each configuration's median realized
cap applied as an absolute cap. This proxy is a function of cap alone, so configurations
sharing a realized cap share a row by construction; it cannot separate definitions.

| realized cap | LCC | top-3 variance share | negative mass | mean path length |
|---|---|---|---|---|
| 449 | 741 | 0.949 | 0.041 | 27.0 |
| 673 | 1,173 | 0.906 | 0.117 | 28.2 |
| 898 | 1,174 | 0.911 | 0.107 | 25.7 |
| 1,124+ | 1,179 | 0.907 | 0.108 | 25.7 |

A three-dimensional frame carries **91%** of the positive eigenvalue mass, with ~11% of
absolute mass in negative eigenvalues. **The target admits a global 3-D frame.** The
local-charts result is therefore not forced by the geometry of the labels.

Gateway concentration at the current operating point, against a random-k null (the raw
"share of paths touching a top-k set" rises with path length for free — mean interior
length is 28 hops, so it must be read against the null):

| k | share of paths touching | random-k null | share of all traversals | expected |
|---|---|---|---|---|
| 5 | 0.433 | 0.126 | 0.067 | 0.004 |
| 20 | 0.630 | 0.435 | **0.222** | 0.017 |
| 100 | 0.984 | 0.835 | **0.608** | 0.085 |

Twenty cities — 1.7% of the connected component — carry **22%** of all long-range
traversals, a 13× enrichment; the top 100 carry 61%, a 7× enrichment. The busiest are
Natore, Mandalay, Aizawl, Gazipur, Brāhmanbāria, Bhāgalpur, Lucknow — the
Bangladesh/Myanmar corridor, the only land route from the subcontinent to East Asia
inside a 673 km cap.

**This reframes the null.** Long-range travel distance in this corpus is
(city → gateway) + (gateway → gateway) + (gateway → city). A model holding local charts
plus a coarse gateway routing table is computing the correct quantity, not failing to
build a map. The decay of banded Spearman past 2,000 km is what a gateway-routed metric
predicts.

## §19 — Vocabulary, filter, cap and W: the diagnostic pass  [CORPUS DESIGN]

Structural evidence only. Nothing here trains or scores a model; every number comes from
the corpus generator, the graphs it builds, or the geographic inputs. Artifacts:
`runs/aug18/*.json`, plots in `runs/aug18/plots/`.

**Pinned inputs.** Every result below was produced against these exact files
(`runs/aug18/pins.json`):

| input | sha256 |
|---|---|
| `cities15000.zip` | `7593c047…b256b80ccd` |
| `ne_50m_ocean.zip` | `abf268ba…a17ee0fd77d` |
| `ne_50m_lakes.zip` | `f28d42c2…64e24666df3` |
| `ne_50m_land.zip` | `0b8e670c…3646d7ff162` |
| water mask content hash | `ae5325da…5e5da083a0925` |
| vocabulary pop≥250k (n=2,092) | `79380a77c42734b0…` |
| vocabulary pop≥100k (n=4,988) | `210834da76b28e9f…` |
| vocabulary pop≥50k (n=9,426) | `5d1c41bb8b8c6d81…` |
| vocabulary pop≥15k (n=22,840) | `7e031ec6f1229e2c…` |
| vocabulary 250k + coastal rule (n=3,200) | `71f5bfcb5ed05cca…` |
| coastline, densified to 2 km (330,068 points) | from `ne_50m_land`, `0b8e670c…` |

**What the pipeline currently does**, read from the code rather than inferred:

* `src/swm/cities.py:load_geonames` reads `cities15000.txt` positionally against a fixed
  19-column list and keeps `population`, column 15.
* The 10 km dedup (`dedup_within_km`) runs **before** the population cut, keeps the
  larger of any two places within 10 km, and does not sum their populations.
* The corpus in `data/examples/main2k_max` was generated at k=6, α=3.0, W=50 km,
  `water_rule="max"`, n∈[20,50], window radius log-uniform on [1500, 6000] km,
  `min_reach_frac=0.5`, `detour_tau=1.3`. Note these differ from the `GenConfig`
  dataclass defaults (n_max=60, radius 300–3000 km); the shard metadata is the record.
* The headline runs trained 30,000 steps × batch 256 = 7.68 M example presentations
  (`runs/main2k_full_seed0/config.json`).

Everything in that list was read out of the code or the recorded metadata. **Two places
where this work does not simply call the pipeline, stated so they are not mistaken for
it:**

* `scripts/attempt_log.py` and `scripts/filter_forensics.py` *reimplement* the body of
  `Generator.attempt` rather than calling it, because the quantities the diagnostics need
  — the reachable fraction before the 0.5 test, the realized cap, the rejection reason —
  are discarded inside it. The RNG is consumed in the same order and the same tests are
  applied in the same sequence. The check that this is faithful is empirical: at the
  current operating point the reimplementation returns 19.94% acceptance against the
  19.92% §17 records, and a 228 km subset median NN against 227 km.
* The narrows used in 19d are **declared, not derived** — an approximate coordinate per
  crossing, added to the same curated list the city pairs already come from. Only the
  width is measured. A fully derived version was tried first and is reported there as
  not usable.

**Seed variance.** Near a percolation threshold the corpus is sensitive to everything, so
where a result comes from sampling it is reported with its spread. The 216,000-attempt
runs use 36 independent RNG streams grouped into three blocks of 72,000; block spread on
the headline metrics is given in 19c and is well under a tenth of a point of acceptance.
The cap sweep is *paired* — one stream, every arm seeing identical draws — so sampling
noise cancels in the between-arm differences and enters only the absolute levels. The
crossing audit and the global-graph measurements draw no random numbers at all and have
no seed variance; the one exception is the random-k null in 19h, averaged over five draws
and visibly noisy at k=5, which is why the traversal enrichment is the figure quoted
there.

### 19a · The population field is the municipality figure — but it is not uniform

**The field is `population`, column 15 of `cities15000.txt`**, read at
`src/swm/cities.py:57-70`. There is no metro, agglomeration, or urban-area column in
this dump to read: the file has exactly 19 columns and exactly one population among
them (GeoNames `readme.txt`). So the premise of the check — that the pipeline might be
reading a metro field — is structurally impossible. The remaining question is what
GeoNames puts in that one column.

Ten borderline cities spanning 80k–300k, pipeline value against the municipality figure:

| city | cc | pipeline sees | municipality figure (year) | metro figure where published |
|---|---|---|---|---|
| Ceuta | ES | 83,179 | 83,299 (2024) | — (autonomous city) |
| Cádiz | ES | 116,979 | 109,950 (2025) | — |
| **Algeciras** | ES | **121,414** | **123,078 (2020)** | **263,739** |
| Salerno | IT | 125,797 | 125,958 (2025) | — |
| Coimbra | PT | 140,796 | **140,796 (2021 census)** | — |
| Santander | ES | 173,635 | 172,000 (2017) / 175,082 (2025) | ~403,000 |
| Basel | CH | 177,595 | **177,595 (2024)** | 541,000 agglom / 829,000 TEB |
| Reggio Calabria | IT | 182,455 | 172,479 (2021) | 511,935 metro city |
| Geneva | CH | 201,741 | 203,856 (Jan 2021) | 1,053,436 FUA |
| Hakodate | JP | 275,730 | 239,813 (Jan 2024) | — |

Municipality and metro figures are the national census or register figures cited in each
city's Wikipedia article, retrieved 18 August 2026; the pipeline column is read straight
out of the dump. Coimbra and Basel match their municipal census figure **exactly**; the rest sit within a
few percent of a municipal figure of some vintage (GeoNames lags, by about a decade at
Hakodate). Not one of the ten is near its metro figure. **Algeciras enters the
vocabulary at 121,414, not 264,000**, so the effective vocabulary at any threshold above
121k excludes it, and the earlier reading of the audit was right about that.

The field is nonetheless **not uniformly municipal**, and this is the part that does
change what "population ≥ X" means. Cross-checking every vocabulary city against the
163,527 A-class (administrative-unit) GeoNames records carrying a population, a city
whose population *exactly equals* that of an administrative unit within 25 km is
carrying an administrative figure rather than a settlement one:

| vocabulary | exact admin-unit match | worst countries |
|---|---|---|
| pop ≥ 250k (n=2,092) | 118 (5.6%) | PH 72%, CO 43%, DE 33%, VN 28%, KR 22% |
| pop ≥ 15k (n=22,840) | 869 (3.8%) | GT 46%, PH 39%, CO 36%, AT 32%, KR 23% |

Exact equality is a lower bound — it misses any case where GeoNames took an
administrative figure from a different vintage than the A-record. Three spot checks in
the region §18d singled out show how much it misses:

| city | pipeline sees | actual settlement | what the number is |
|---|---|---|---|
| Hāthazāri, BD | 498,179 | — | **Hathazari Upazila, 498,182 (2022 census)** — a 3-person match |
| Bāndarban, BD | 495,272 | town 54,450 (2022) | district, ~9× the town |
| Natore, BD | 369,138 | city 87,067 (2022) | upazila, 4.2× the city |

None of these three registers as an exact admin match. **In Bangladesh the threshold is
effectively being applied to upazila and district populations attached to town points**,
which admits nodes at 250k that are 50k-scale settlements. That does not invalidate the
threshold, but it means "every city of 250,000 or more" is not what the vocabulary is,
and the paper should not claim it is.

### 19b · The 10 km dedup deletes the near shore of narrow straits

Found while checking 19a, and it bears directly on Tasks 3 and 4. The dedup runs before
the population cut, keeps only the larger of two places within 10 km, and is blind to
water. Of the 11,199 places it drops, **524 (4.7%) are merged into a place across more
than 1 km of water**. Most are ordinary intra-urban merges (Kowloon into Hong Kong,
Manhattan into North Bergen), but the list also contains crossings the audit later asks
about:

| dropped | pop | absorbed by | separation | water |
|---|---|---|---|---|
| Üsküdar, TR | 524,452 | Istanbul | 5.5 km | 4.4 km |
| Birkenhead, GB | 325,264 | Liverpool | 3.1 km | 2.6 km |
| Woodlands, SG | 254,440 | Johor Bahru | 4.6 km | 3.9 km |
| Ceuta, ES | 83,179 | Fnideq, MA | 5.6 km | 3.0 km |
| Helsingør, DK | 35,048 | Helsingborg, SE | 5.2 km | 2.6 km |
| Gibraltar, GI | 26,544 | La Línea, ES | 2.6 km | 0.0 km |

For a strait narrower than 10 km the dedup collapses both shores into one node, so the
crossing ceases to exist as a graph question before the water rule is ever consulted.
This is why `Ümraniye` is absent from the vocabulary and the Bosphorus row of the audit
is untestable — it is not a population effect. Coastal augmentation (19e) cannot repair
it either, because augmentation runs on the deduplicated frame.

### 19c · Population threshold sweep — the curve is U-shaped, and supervision is not

216,000 logged attempts per vocabulary, generator reproduced exactly
(`scripts/attempt_log.py`; the 250k arm returns 19.94% acceptance against the 19.92%
recorded in §17, and a 228 km subset median NN against 227 km, so the instrumentation is
faithful). Each of the 36 workers is an independent RNG stream; workers are grouped into
three blocks and the spread across blocks is the seed variance quoted below.

| vocabulary | cities | accept | rejected disconnected | rejected no-detour | subset median NN | realized cap | labelled per example | **labelled appearances per city** |
|---|---|---|---|---|---|---|---|---|
| **pop ≥ 250k** (current) | 2,092 | **19.94%** | 73.84% | 5.45% | 228 km | 684 km | 23.41 | **85,954** |
| pop ≥ 100k | 4,988 | 16.80% | 78.05% | 4.89% | 237 km | 710 km | 23.16 | 35,661 |
| pop ≥ 50k | 9,426 | 17.64% | 77.29% | 4.95% | 236 km | 708 km | 23.33 | 19,005 |
| pop ≥ 15k (all) | 22,840 | **22.84%** | 69.98% | 7.10% | 227 km | 682 km | 23.98 | **8,063** |

Seed variance is negligible against these gaps: across three independent blocks of
72,000 attempts, acceptance spans 19.84–20.01% at 250k, 16.67–16.89% at 100k,
17.61–17.67% at 50k and 22.66–22.98% at 15k. No two vocabularies overlap.

"Labelled appearances per city" is presentations under the fixed budget: 30,000 steps ×
256 = 7.68 M example presentations, times the mean labelled positions per accepted
example, divided by N. The corpus-level figure — distinct labelled slots in the
787,520-example corpus — falls the same way: 8,814 → 3,657 → 1,949 → **827** per city.

![Rejection and acceptance against window radius at four population thresholds](runs/aug18/plots/threshold_rejection_by_radius.png)
![Labelled appearances per city against vocabulary size](runs/aug18/plots/threshold_supervision_per_city.png)

**Acceptance is not monotone in vocabulary size.** It dips at 100k and 50k and recovers
past the 250k level only at the full 15k vocabulary. Two separate measurements decompose
this, and they say the dip and the recovery have different causes.

*The dip is geometric and I could not explain it.* Removing water entirely and pairing
the draws — identical window centre, radius and subset size, subsets drawn from each
vocabulary in turn, 12,000 windows — reproduces the dip and nothing else:

| vocabulary | median pool | subset median NN | subset p90/median NN | reach, no water | components |
|---|---|---|---|---|---|
| 250k | 341 | 225 km | 2.51 | **0.405** | 7.06 |
| 100k | 762 | 223 km | 2.54 | **0.388** | 7.28 |
| 50k | 1,431 | 224 km | 2.51 | **0.398** | 7.15 |
| 15k | 3,208 | 226 km | 2.52 | **0.405** | 7.03 |

The drawn subsets are geometrically indistinguishable on every summary I measured —
median NN, the p90/median NN ratio, subset extent (4,613 / 4,626 / 4,598 km in a matched
radius band) and the MST bottleneck, the longest edge a minimum spanning tree needs,
which is the scale a length cap has to clear:

| vocabulary | MST bottleneck p50 | p75 | p90 | share above the 675 km cap |
|---|---|---|---|---|
| 250k | 1,316 km | 1,879 | 2,443 | 92.9% |
| 100k | 1,321 km | 1,858 | 2,436 | 93.6% |
| 50k | 1,327 km | 1,891 | 2,460 | 92.9% |

Two candidate explanations were tested and both fail: the added cities are not
systematically worse-connected nodes (among accepted subsets they carry a label on 58.4%
of appearances at 100k against 61.5% for pre-existing ones, and the sign reverses at 50k,
60.9% against 59.5%), and matched sampling-fraction quintiles at matched radius still
show the gap. The dip is small, robust and **reported as measured, not as understood**.

*The recovery at 15k is water.* Comparing the reachable fraction with the budget on
against the paired water-free draws isolates what the water rule costs:

| vocabulary | mean reach, W=50 | mean reach, W=∞ | **cost of the water rule** |
|---|---|---|---|
| 250k | 0.301 | 0.405 | 0.104 |
| 100k | 0.274 | 0.388 | 0.114 |
| 50k | 0.281 | 0.398 | 0.117 |
| 15k | 0.324 | 0.405 | **0.081** |

Water-free reach at 15k is identical to 250k (0.405). The entire advantage of the full
vocabulary is that **the water rule bites 22% less** — only at that density are there
nodes close enough to the narrows for a 50 km budget to be satisfiable, which is exactly
what §19d finds one crossing at a time. That is the effect the coastal rule of §19e is
built to buy without the rest of the bill: going to 15k multiplies the vocabulary by 10.9
and divides supervision per city by 10.7.

### 19d · The 23-crossing audit, asked as a path question

`scripts/strait_check.py` tests whether the direct city-pair edge A–B is admissible.
The corpus never asks that. Long connections are meant to arise by composition through
short hops, so a crossing can be perfectly well served by a route the direct edge fails.
`scripts/crossing_audit.py` asks instead whether A and B are connected in the
full-vocabulary graph, by what route, and — where they are not — which of the three edge
conditions is the one that stopped it.

**How the narrows is fixed.** The strait's *identity* is declared (an approximate lat/lon
per crossing, added to the same curated list the city pairs already come from); its
*width* is measured off the pinned coastline as the minimum opposite-shore gap whose
connecting segment passes within 12 km of that seed. Deriving the strait as well was
tried and does not work: the minimum gap near the London–Gent line is a 4 km river mouth
and near Dublin–Liverpool it is the 0.3 km Menai Strait. Measured against the 1:50m
coastline the pipeline itself uses, the widths calibrate well — Öresund 4.6 km (4),
Great Belt 17.2 (18), Fehmarn 19.6 (19), Dover 36.8 (34), Gibraltar 17.5 (14), Tsugaru
26.9 (23), North Channel 22 (21), Taiwan 134 (130), Bering 87 (82), Otranto 76 (72). The
one clear miss is Izmit Bay, measured at 52 km against a real 3 km neck that 1:50m does
not resolve; that is a limit of the coastline the water rule also runs on, not of the
measurement.

At the current vocabulary and the corpus's own length scale (2,092 cities, k=6,
cap 673 km, W=50, `max` rule; 7,062 edges, 620 water-blocked, 58 components):

| crossing | want | path? | detour | via narrows | narrows | min wet hop across it | admissible by k-NN + cap? | nearest node, shore A / B |
|---|---|---|---|---|---|---|---|---|
| Öresund | open | yes | 1.00 | **yes** | 4.6 km | 21.7 km | yes | 41 / 55 km |
| **Great Belt** | open | yes | **4.72** | no | 17.2 km | 32.2 km | **no candidate edge** | 106 / 103 km |
| Fehmarn Belt | open | yes | 1.73 | **yes** | 19.6 km | 29.6 km | yes | 74 / 136 km |
| Izmit bay | open | yes | 1.00 | **yes** | 52.0 km | 4.0 km | yes | 1 / 12 km |
| **Gibraltar** | open | yes | **2.07** | **yes** | 17.5 km | 18.4 km | yes | 123 / 37 km |
| **Gibraltar (short)** | open | yes | **2.38** | **yes** | 17.5 km | 18.4 km | yes | 123 / 37 km |
| **Dover** | open | **NO** | — | — | 36.8 km | **50.83 km** | **no candidate edge** | 141 / 62 km |
| Seto Inland Sea | open | yes | 1.00 | **yes** | 17.6 km | 2.7 km | yes | 9 / 14 km |
| Kanmon | open | yes | 1.01 | **yes** | 9.0 km | 7.7 km | yes | 6 / 3 km |
| **Tsugaru** | open | **NO** | — | — | 26.9 km | **50.06 km** | **no candidate edge** | 54 / 53 km |
| Sunda | open | yes | 1.00 | **yes** | 30.3 km | 31.2 km | yes | 13 / 69 km |
| Bali | open | yes | 1.00 | **yes** | 6.2 km | 14.3 km | yes | 64 / 101 km |
| Johor | open | yes | 1.00 | **yes** | 3.1 km | 3.2 km | yes | 5 / 10 km |
| Penang | open | yes | 1.00 | n/a (land route) | 5.8 km | **224.34 km** | — | 257 / 18 km |
| Hong Kong–Zhuhai | open | yes | 1.00 | **yes** | 9.6 km | 1.5 km | yes | 34 / 5 km |
| Irish Sea | shut | **NO** | — | — | 101.9 km | **105.08 km** | no | 106 / 24 km |
| North Channel | shut | **NO** | — | — | 22.0 km | **67.63 km** | no | 79 / 87 km |
| Taiwan Strait | shut | **NO** | — | — | 134.5 km | **134.84 km** | no | 80 / 41 km |
| Korea Strait | shut | **NO** | — | — | 60.4 km | **79.65 km** | no | 150 / 5 km |
| Florida Strait | shut | **NO** | — | — | 162.6 km | **215.19 km** | no | 65 / 190 km |
| Adriatic | shut | yes | 7.17 | no | 75.9 km | **163.06 km** | no | 167 / 111 km |
| Tyrrhenian | shut | **NO** | — | — | 5.9 km | **135.66 km** | no | 98 / 493 km |
| Bering | shut | **NO** | — | — | 86.9 km | — | no | 3,412 / 1,025 km |

Scoring an intended-open crossing as correct when a path exists *and* crosses the
narrows (or, for Penang, is correctly a land route), and an intended-shut one as correct
when no path crosses the narrows: **20 of 23**, against 17 of 23 for the edge test. The
three that fail are Dover, Tsugaru, and the Great Belt. Bosphorus, Bahrain and the
Aegean remain untestable because a named city is absent — and for the Bosphorus that
absence is the dedup of 19b, not the population threshold.

**The three failures have three different causes, and only one of them is W.**

* **Dover** — the narrowest hop any city pair offers across the strait is 50.83 km,
  against W=50. It fails by 830 metres. It is 50.8 rather than 36.8 because the nearest
  eligible node on the French shore is Gent, 141 km away, so the straight line that has
  to carry the crossing leaves from far inland and meets the water where it is wider.
* **Tsugaru** — best available hop 50.06 km, against W=50. It fails by 60 metres. Aomori
  and Hakodate are 54 and 53 km from the neck, and their own great circle crosses 104 km
  of water because it passes the wide mouth of the strait, not the neck.
* **Great Belt** — a 32.2 km hop across it exists and is well inside W. **No candidate
  edge spans the strait at all**: the pair that would carry it is not in either city's
  six nearest neighbours. This one is locality, not water, and no W fixes it.

That last row is the distinction the two new columns were added to make, and it does not
line up with the "W too strict" / "no node at the narrows" dichotomy. The dominant
failure mode is a third thing: **the nodes exist and the water is narrow, but the great
circle between the two nodes does not pass through the narrows.** Two of the three
failures are decided in the last kilometre of a 50 km budget, which is a warning against
reading any single crossing as evidence about W.

### 19e · Coastal node augmentation as a geometric rule

The rule, applied to the deduplicated GeoNames frame and to nothing else, with no
curated list of straits, ports, or cities anywhere:

> admit any place with population ≥ 15,000 that lies within 25 km of a coastline whose
> opposite shore is within 50 km.

"Opposite shore" needs a definition and the obvious one fails. The nearest coastline
point whose connecting segment misses land is, on any concave coast, one densification
step away — the naive rule reports a 1.9 km "strait" in the mid-Atlantic. The definition
used (`src/swm/coast.py`) is topological: a point qualifies as an opposite shore when it
lies on a **different coastline ring**, or on the same ring but reachable only by a shore
walk at least **ten times** the straight line. The second clause is what admits the
Bosphorus, whose two banks belong to one Afro-Eurasian ring joined around the far side of
the Black Sea, and what admits a fjord mouth — correctly, since a short water hop
replacing a long land detour is exactly the structure a narrows node has to serve.

Calibration against straits of known width, measuring the gap facing a point on the
shore: Öresund 4.6 km (true 4), Bosphorus 5.1 (1–3), Great Belt 17.2 (18), Fehmarn 19.6
(19), Gibraltar 17.5 (14), North Channel 22 (21), Tsugaru 26.9 (23), Dover 36.8 (34),
Bering 87 (82). Mid-Atlantic: no opposite shore within 200 km, as it should be.

**What it adds.** 5,122 of the 22,879 deduplicated places lie within 25 km of a coast;
1,288 of those face an opposite shore within 50 km. Against a 250k base this admits
**1,108 new nodes, taking the vocabulary from 2,092 to 3,200** (index sha256
`71f5bfcb5ed05cca…`). Where they land, top of the list: US 177, JP 124, PH 97, BR 72,
ID 46, CA 35, MY 33, GB 29, DK 28, GR 26, TR 24, IT 21, BD 21, NL 20, CN 20.

At Gibraltar the rule does exactly what it was meant to: **Algeciras** (121,414; 0.4 km
from the coast, facing a 23.3 km gap), **Tarifa** (18,169, at the neck), La Línea
(64,595), Barbate (22,551) and Gueznaia (25,771) all enter. At Dover it admits Calais,
Folkestone, Dover and Boulogne-sur-Mer; at the Öresund, Helsingborg; at the Great Belt,
Nyborg and Kalundborg. Dunkerque is correctly *not* admitted — it faces the North Sea,
whose opposite shore is beyond 50 km.

**Locality was never the obstacle at Gibraltar.** Checking the k-NN condition directly:

| vocabulary | pair | gc | wet_max | in A's 6-NN | in B's 6-NN | union admits | W≤50 | cap≤673 |
|---|---|---|---|---|---|---|---|---|
| 250k | Málaga–Tangier | 163 km | 117.4 km | yes | yes | **yes** | **no** | yes |
| coastaug | Algeciras–Tangier | 51 km | 32.4 km | yes | yes | **yes** | **yes** | yes |
| coastaug | Tarifa–Tangier | 32 km | 26.4 km | yes | yes | **yes** | **yes** | yes |
| coastaug | Málaga–Tangier | 163 km | 117.4 km | no | no | no | no | yes |

The union convention is not even called on: Algeciras and Tangier are in each other's six
nearest neighbours in both directions. Málaga–Tangier was likewise admitted by locality
in the base vocabulary and rejected only by water. So the pre-augmentation Gibraltar
failure was never a locality failure, and the union convention had nothing to rescue.

**Characterising the 1,108 added nodes.** Median population 42,058 (p10 18,704, p90
132,797), median distance to coast 4.1 km, median facing gap 22.3 km; 500 of them face a
gap of 20 km or less and 273 face 10 km or less. **116 of the 1,108 land within 60 km of
one of the 26 audited narrows**, covering 20 of the 26 — including all three the audit
currently cannot test (Bosphorus, Bahrain causeway, Aegean):

| narrows | added nodes | narrows | added nodes |
|---|---|---|---|
| Seto Inland Sea | 17 | Izmit bay | 5 |
| Penang | 13 | Bali | 5 |
| Kanmon | 12 | **Bosphorus** | **4 — both banks (Arnavutköy, Çubuklu, Yalova, Zekeriya)** |
| Öresund | 9 (Helsingborg, Landskrona, Lund, …) | **Bahrain causeway** | **4 (Al Muharraq, Sitrah, Thuqbah, …)** |
| Great Belt | 7 (Nyborg, Kalundborg, Svendborg, …) | Hong Kong–Zhuhai | 4 |
| Dover | 6 (Calais, Boulogne-sur-Mer, Folkestone, Dover, Deal, Ashford) | Tyrrhenian | 3 |
| Johor | 6 | North Channel | 2 |
| Aegean | 6 | Korea Strait | 2 |
| **Gibraltar** | **5 (Algeciras, Tarifa, La Línea, Barbate, Gueznaia)** | Fehmarn Belt | 1 |

The remaining 89.5% land at narrows the audit does not name, which is what a geometric
rule is for. The 116 include the Bosphorus and the Bahrain causeway, two of the
three crossings the audit currently cannot test.

**And it costs more than it buys, at least in this form.** Regenerating with the
augmented vocabulary, 216,000 logged attempts:

| | 250k | 250k + coastal rule |
|---|---|---|
| cities | 2,092 | 3,200 |
| acceptance | **19.94%** | **7.70%** |
| rejected disconnected | 73.84% | 90.03% |
| labelled per example | 23.41 | 21.63 |
| **labelled appearances per city** | **85,954** | **51,908** |
| components in the global graph | 58 | 112 |

Acceptance falls by a factor of 2.6 and the disconnection rate reaches 90%. This is not
a window-centre composition effect: restricted to the 141,410 attempts whose centre is a
base 250k city, acceptance is still **9.27%**. The added nodes are being *drawn into
subsets* and orphaning there. Per city, an added node carries a label on **44.5%** of its
appearances in accepted subsets against 61.9% for a base city, and they are 34.6% of the
vocabulary — so about a third of every subset is nodes that usually cannot be reached.

The global graph says why it is not simply that they are isolated points. Added nodes
have a healthy **mean degree of 6.52** (base cities: 6.89) and only 39 of 1,108 have
degree zero. What they lack is a route to the rest: **290 of 1,108 reach the largest
component**, against 1,131 of 2,092 base cities. They connect to *each other* — chains of
coastal towns 10–30 km apart — and those partners are almost never drawn into the same
20–50 city subset, at which point the node's nearest drawn neighbours are across water
and the 50 km budget cuts them.

The paired W=∞ forensics confirms the diagnosis rather than assuming it. On the augmented
vocabulary the water-explained share of disconnection *falls* — 18.9% → **16.4%** — while
orphans with no admissible edge of any kind rise from 3.26 to **4.53** per rejected
attempt. The added nodes are not being cut by the water budget. They are being drawn into
subsets where nothing is close enough to reach them at all.

**So the geometric rule is correct about where nodes are missing and wrong about which
ones to admit.** It needs a connectivity qualifier — admit a coastal node only if it can
attach to the pre-existing vocabulary, not merely to other new nodes — or the subset draw
needs to stop treating a 15,000-person island town as interchangeable with a provincial
capital. Both are corpus-design changes beyond the scope of this pass, and neither is a
reason to keep the population threshold where it is: the Gibraltar result stands, and so
does the reason for it.

### 19f · The reachability filter is a radius filter, not a coastal one

Every attempt is logged with its window centre, the reachable fraction *before* the 0.5
test, and the outcome. Distance-to-coast is measured per city off the pinned
`ne_50m_land` boundary densified to 2 km (`src/swm/coast.py`); 22.4% of the 22,879-place
frame lies within 25 km of a coastline, median distance to coast 162 km.

![Acceptance as a coast-distance by window-radius grid](runs/aug18/plots/filter_acceptance_grid_pop250000.png)

Acceptance, 216,000 attempts at the current vocabulary:

| centre dist. to coast | 1.5–2.1k km | 2.1–3.0k | 3.0–4.2k | 4.2–6.0k | all |
|---|---|---|---|---|---|
| 0–25 km | 20.5% | 20.0% | 16.6% | 10.8% | 16.9% |
| 25–100 km | 23.1% | 22.0% | 17.2% | 10.4% | 18.1% |
| 100–300 km | 32.5% | 26.7% | 17.4% | 9.6% | 21.4% |
| 300–1,000 km | 35.9% | 28.2% | 16.8% | 9.6% | 22.5% |
| >1,000 km | 37.7% | 28.7% | 15.1% | 9.3% | 22.6% |
| all | 28.8% | 24.5% | 16.8% | 10.1% | 19.9% |

Splitting the grid was the right call. There **is** a coastal penalty, but it lives
entirely in narrow windows — 17 points at 1,500–2,100 km — and it is gone by 3,000 km,
where the columns are flat to within a point and the widest column actually favours the
coast (10.8% vs 9.3%). Read as a single gradient the effect would have been reported as
a uniform coastal bias, which it is not.

**And the coastal penalty that does exist is not water either.** Solving the same
subsets at W = ∞ leaves it almost untouched:

| centre dist. to coast | 1.5–2.1k, W=50 | 1.5–2.1k, W=∞ | water cost | 4.2–6.0k, W=50 | 4.2–6.0k, W=∞ | water cost |
|---|---|---|---|---|---|---|
| 0–25 km | 0.320 | **0.415** | 0.095 | 0.224 | 0.357 | 0.133 |
| 25–100 km | 0.330 | 0.423 | 0.093 | 0.224 | 0.354 | 0.130 |
| 100–300 km | 0.410 | **0.524** | 0.114 | 0.221 | 0.358 | 0.137 |
| 300–1,000 km | 0.423 | 0.502 | 0.078 | 0.223 | 0.350 | 0.127 |
| >1,000 km | 0.461 | 0.486 | 0.025 | 0.218 | 0.338 | 0.120 |

At narrow radius the coastal gap is 0.09 with the water budget on and **0.10 with it
switched off**; the water cost is actually *lower* on the coast (0.095) than 100–300 km
inland (0.114). What distinguishes a coastal window is its point set: at 1,500–2,100 km
its median pool holds 142 cities against 200 for a window 300–1,000 km inland, because
half the disc is sea, and those cities are strung along a line rather than filling the
disc. A one-dimensional arrangement fragments under a k-NN graph with a length cap in a
way a two-dimensional one does not — note that the coastal subsets are *denser* by the
usual measure, median NN 131 km against 158, and still reach less. At wide radius the
distinction disappears entirely: reach is 0.218–0.224 across every coast band.

Regressing the reachable fraction on both, over the 214,326 attempts that produced a
graph:

    reach ~ 1 + log10(coast_km) + log10(radius_km)
      log10 coast    +0.0223 per decade
      log10 radius   −0.3455 per decade
      R² 0.0547      (radius alone 0.0489, coast alone 0.0059)

Radius carries eight times the explanatory weight, and the coast coefficient is *positive*
and negligible. The coast slope barely moves when radius enters (+0.0226 → +0.0223), so
the two are not strongly confounded in the linear form; the confounding is in the
interaction, which is what the grid shows.

![Reachable fraction before the filter, coastal and inland](runs/aug18/plots/filter_reach_hist_pop250000.png)

**The histogram is not bimodal, for either group.** Both are single-moded at zero and
decay monotonically:

| reachable fraction | 0–.1 | .1–.2 | .2–.3 | .3–.4 | .4–.5 | .5–.6 | .6–.7 | .7–.8 | .8–.9 | .9–1 |
|---|---|---|---|---|---|---|---|---|---|---|
| coastal | .354 | .142 | .105 | .091 | .083 | .079 | .065 | .039 | .026 | .012 |
| inland | .318 | .130 | .110 | .093 | .078 | .077 | .071 | .051 | .042 | .022 |

So neither branch of the stated decision rule fires cleanly. There is no bimodality that
would say "real fragmentation, threshold innocent", and there is no pile-up below 0.5
that would say "the threshold is cutting recoverable examples" — the density is
essentially flat across the boundary (.083 just below vs .079 just above, coastal; .078
vs .077 inland). What the shape does say is that **35% of coastal and 32% of inland
attempts reach under a tenth of their subset.** The graph is catastrophically fragmented
in a third of all attempts, and 0.5 sits in a smooth tail rather than at a natural break,
so moving the threshold buys examples in proportion to how far it moves and no more.
(The visible spike exactly at 0.5 is arithmetic: reach is k/(n−1) with n ∈ [20,50], so
exact halves are over-represented.)

**Where the surviving coastal windows are.** Per-centre acceptance rate over the 630
coastal cities drawn at least 20 times:

![Acceptance rate at coastal window centres](runs/aug18/plots/filter_coastal_survivors_pop250000.png)

| region | coastal attempts | coastal accept | inland attempts | inland accept |
|---|---|---|---|---|
| Europe | 9,379 | 23.3% | 16,813 | 25.5% |
| S.Asia | 3,298 | 27.0% | 24,452 | 25.4% |
| E.Asia | 17,634 | 20.1% | 36,474 | 22.5% |
| Africa | 9,299 | 18.0% | 28,697 | 18.7% |
| N.America | 5,765 | 16.8% | 12,633 | 20.2% |
| S.America | 6,235 | 14.0% | 14,425 | 15.8% |
| SE.Asia | 13,952 | **11.1%** | 8,519 | 13.8% |
| Oceania | 595 | **1.2%** | 37 | — |

The clustering is unmistakable and it is archipelagic, not coastal: median coastal centre
runs at 17.9% acceptance, 11.1% of coastal centres run under 5%, and the pale band on the
map is the Caribbean, Central America, island Southeast Asia, Oceania and parts of the
West African coast. Continental coastlines — the North Sea, the Mediterranean, the Gulf,
the Chinese and Japanese seaboards, southern Brazil — accept at rates indistinguishable
from inland. So the coastal effect that does exist is an *island* effect, and it is
concentrated in a handful of regions rather than distributed along coastlines.

**Forty rejections, examined individually.** 72,000 attempts were re-solved twice on
the identical subset, once at W=50 and once at W=∞ (`scripts/filter_forensics.py`), which
attributes each rejection without inference:

| of the 53,237 disconnected rejections | share |
|---|---|
| the water rule cut it (passes at W=∞) | **18.9%** |
| the point set cut it (fails at W=∞ too) | **81.1%** |
| water-explained, coastal centres | 19.6% |
| water-explained, inland centres | 18.7% |

**Coastal and inland windows fail for the same reason and in the same proportion.** The
water-explained share creeps up with radius (15.7% at 1,500–2,100 km to 20.6% at
4,200–6,000) and barely moves with the coast. Per disconnected attempt, a mean of 3.26
orphans have **no admissible edge of any kind** against 1.80 whose candidate edges water
cut.

Twenty rejected coastal windows and twenty inland ones, described: across the 605 coastal
orphans, **501 (83%) sit on the source's own landmass** — 92 had no admissible edge at all
and 16 had candidates that water cut. Across the 529 inland orphans, 391 (74%) are
same-landmass. Over all 288 dumped cases, only 22.6% of coastal and 16.9% of inland
rejections have a majority of their orphans on another landmass. The median subset breaks
into **11 components with the source in one holding 17% of it**.

So in the stated dichotomy the answer is "sparse interior, no path", and it implicates
the vocabulary — for coastal windows just as much as inland ones. The genuine island
cases exist and are visible (Banda Aceh at reach 0.00 rising to 0.34 without water, with
3 of 41 orphans on its own landmass; Port-de-Paix 0.18 → 0.76), but they are a fifth of
the coastal failures, not the story. The largest water gains in the sample are inland
windows so wide they span an ocean: Vinnytsya 0.26 → 1.00, Ḩayy Khildā 0.15 → 0.91,
Louisville 0.33 → 0.87.

### 19g · The audit across vocabularies — the verdict does not discriminate, the detour does

Same cap (673 km), same W (50), same k; only the vocabulary changes.
`runs/aug18/crossing_scores.json`, `runs/aug18/crossing_detours.txt`.

| crossing | want | 250k | 100k | 50k | 15k | 250k + coastal |
|---|---|---|---|---|---|---|
| Öresund | open | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| Great Belt | open | 4.72 | 1.45 | 1.45 | 1.71 | **1.08** |
| Fehmarn Belt | open | 1.73 | — (hop 24) | 1.39 | 1.27 | 1.24 |
| Izmit bay | open | 1.00 | 1.00 | 1.00 | 1.06 | 1.00 |
| **Gibraltar** | open | 2.07 | 1.64 | 1.02 | 1.03 | **1.20** |
| Gibraltar (short) | open | 2.38 | 2.01 | 1.13 | 1.13 | 1.51 |
| **Dover** | open | — (hop 51) | — (hop 37) | 1.05 | 1.05 | **2.32** |
| Seto Inland Sea | open | 1.00 | 1.00 | 1.00 | 1.02 | 1.02 |
| Kanmon | open | 1.01 | 1.01 | 1.01 | 1.06 | 1.05 |
| **Tsugaru** | open | — (hop 50) | 2.15 | 1.65 | 1.61 | **— (hop 50)** |
| Sunda | open | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| Bali | open | 1.00 | 1.02 | 1.04 | 1.04 | 1.03 |
| Johor | open | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| Penang | open | 1.00 | 1.01 | 1.05 | 1.02 | 1.02 |
| Hong Kong–Zhuhai | open | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| Irish Sea | shut | — (105) | — (99) | — (93) | — (64) | — (105) |
| North Channel | shut | — (68) | — (68) | — (40) | — (28) | — (43) |
| Taiwan Strait | shut | — (135) | — (131) | — (130) | — (130) | — (130) |
| Korea Strait | shut | — (80) | — (69) | — (69) | — (69) | — (69) |
| Florida Strait | shut | — (215) | — (187) | — (164) | — (153) | — (166) |
| Adriatic | shut | 7.17 | 6.65 | 6.49 | 6.61 | 12.06 |
| Tyrrhenian | shut | — (136) | — (10) | **2.24** | **2.47** | — (10) |
| Bering | shut | — | — | — | — | — |
| **verdict** | | **20/23** | **21/23** | **20/23** | **19/23** | **20/23** |
| cities | | 2,092 | 4,988 | 9,426 | 22,840 | 3,200 |
| components | | 58 | 84 | 94 | 132 | 112 |

**The pass/fail verdict is flat at 19–21 of 23 across an 11× range of vocabulary size.**
It cannot rank any of these options. That is independent support for not tuning anything
against it — the tally simply has no resolution. The detour factor does rank them, and it
moves a great deal.

**Coastal augmentation delivers the predicted result at Gibraltar.** The route becomes
Málaga → Barbate → Tangier at **detour 1.20**, against the prediction of "near 1.2";
Barbate is an augmentation node. At 50k the route is Málaga → Estepona → Algeciras →
Tangier at 1.02, so augmentation gets most of the way there for 1,108 added nodes rather
than 20,748.

Five things the table shows that the verdict column hides:

* **Dover is worse under augmentation than at a 50k threshold** (2.32 vs 1.05). The
  Channel *is* crossed — London → Ashford → Folkestone → Boulogne-sur-Mer, 47.1 km of
  water — but Boulogne has few onward neighbours in the augmented vocabulary, so the
  route continues via Paris. Putting a node at a strait does not give it a hinterland.
* **The Great Belt "failures" at 100k and beyond are a scoring artifact.** The route
  Copenhagen → Roskilde → Kalundborg → Århus at detour 1.08 crosses 35.5 km of water on
  the Kalundborg–Århus line — a real ferry — but north of the narrows point the audit
  declares, so `via narrows` reads false. Three parallel Danish straits substitute for one
  another and a single declared narrows cannot represent that.
* **The Tyrrhenian "failure" at 50k and 15k is a wrong label.** The route Palermo →
  Catania → Messina → Lamezia Terme → … → Naples crosses the 38 km Strait of Messina,
  which is exactly what a road journey does. It is listed as "shut, ferry only". That is
  one of the contested labels, and at two vocabularies it decides a verdict.
* **The Izmit bay "failure" at 15k is a coastline-resolution artifact.** Its narrows
  measures 52 km because 1:50m does not resolve the 3 km neck the Osman Gazi bridge
  crosses, so a route over the real neck is scored as not using the narrows. The 15k
  tally of 19/23 is understated by this row.
* **Component count rises monotonically with vocabulary size** — 58 → 84 → 94 → 132 —
  even as acceptance recovers. Adding nodes adds islands faster than it adds bridges.

Taken together these are five independent reasons the 23-crossing tally cannot select a
parameter, on top of the two given in 19j.

### 19h · Gateway concentration is geometric centrality, not barrier funnelling

The 13× in §18d was measured against a random-k null. That null controls for path
length — long paths touch many vertices and so touch *any* set of 100 — but not for
geometry: centrally located cities carry more shortest paths in every geometric graph,
water or no water. The control that separates the two is the same vocabulary, the same
k-NN graph, the same 673 km cap, with **W = ∞**. Geometry held fixed, barriers removed.

Read the traversal column, not the touch column: traversal share is the length-free
measure (share of all interior traversals carried by the top k, against k over the component size), while
the touch share depends on mean path length, which itself changes when barriers are
removed (28.2 hops → 31.0).

| arm | LCC size | k | touch share | random-k | ratio | traversal share | expected | **enrichment** |
|---|---|---|---|---|---|---|---|---|
| W=50 | 1,173 | 5 | 0.433 | 0.126 | 3.4× | 0.067 | 0.0043 | **15.7×** |
| W=50 | 1,173 | 20 | 0.630 | 0.435 | 1.4× | 0.222 | 0.0171 | **13.0×** |
| W=50 | 1,173 | 100 | 0.984 | 0.835 | 1.2× | 0.608 | 0.0853 | **7.1×** |
| W=∞ | 1,470 | 5 | 0.396 | 0.111 | 3.6× | 0.055 | 0.0034 | **16.3×** |
| W=∞ | 1,470 | 20 | 0.688 | 0.325 | 2.1× | 0.184 | 0.0136 | **13.5×** |
| W=∞ | 1,470 | 100 | 0.965 | 0.841 | 1.2× | 0.542 | 0.0680 | **8.0×** |

**Removing every barrier does not reduce the concentration — it slightly raises it**
(13.0× → 13.5× at k=20, 7.1× → 8.0× at k=100). The barrier's contribution to gateway
concentration is zero within the resolution of this measurement. The funnelling §18d
reported is real, but it is what a geometric graph on an uneven point set does, not
something the water rule creates. §18d's reading — that long-range travel is
gateway-routed and a model holding local charts plus a routing table is computing the
right quantity — survives intact; only the attribution to the water barrier is withdrawn.

**The corridor is not a vocabulary artifact.** Lowering the threshold inside a stated box
(lat 18–28, lon 85–100) alone, everything outside unchanged, takes the box from 54 to
151 to 282 cities — a five-fold densification — and the funnelling does not dilute:

| in-box threshold | n cities | in box | traversal enrichment, k=20, W=50 | busiest |
|---|---|---|---|---|
| 250k (baseline) | 2,092 | 54 | 13.0× | Natore, Mandalay, Aizawl, Gazipur, … |
| 100k in box | 2,189 | 151 | 12.3× | Kalemyo, Monywa, Lashio, Mandalay, Lucknow |
| 50k in box | 2,320 | 282 | 13.6× | Lucknow, Gorakhpur, Kushinagar, Wokha, Hpākān, Myitkyina |

The *identity* of the gateways changes completely — the funnel moves onto Myanmar hill
towns that did not exist in the vocabulary before — while the concentration stays at
12–14×. That is the signature of a genuine geometric bottleneck: whichever nodes are
placed there, they carry the traffic. The corridor is thin because the land is thin,
not because the point set is.

One caveat on the table: the random-k null is averaged over five draws and is noisy at
k=5 (one cell reads 17× on a 0.030 null). The traversal enrichment does not use the null
and is the number to quote.

### 19i · Two new cap arms: a window-level reference statistic

Added to the existing grid, on the same paired RNG stream and plotted on the same axis
(realized cap in km):

* **winmed** — α × median nearest-neighbour distance over **every eligible city inside
  the window radius**, not over the drawn subset. Deterministic given (centre, radius).
* **fixmed** — the same statistic over a **fixed 1,000 km band** around the centre,
  ignoring the window radius. The control on winmed: if the two agree, the window-level
  reference adds nothing beyond local density, and the radius-adaptivity is what does the
  work.

The reference statistic is computed on the whole within-window vocabulary, which is much
denser than a 20–50 city subset — median NN 61 km against the subset's 223 — so it takes
its own α grid (6, 11, 17, 23, 34) to reach the same realized caps in km. It is memoized
per (centre, radius rounded to 25 km); the statistic is smooth in radius, so the rounding
is far below the level at which it moves the cap.

**Stability, 300 window centres × 40 resamples of the same window:**

| statistic | level p50 | within-window p95/p5 | within-window IQR/median |
|---|---|---|---|
| median NN (subset) | 223 km | 2.30× | 0.35 |
| p75 NN (subset) | 372 km | 2.09× | 0.32 |
| p90 NN (subset) | 577 km | 2.12× | 0.32 |
| **winmed** | **61 km** | **1.00×** | **0.00** |
| **fixmed** | **57 km** | **1.00×** | **0.00** |
| absolute km | (fixed) | 1.00× | 0.00 |

Both new arms show the predicted 1.00× within-window spread — zero, by construction —
while their level still varies with the window (winmed p5–p95 across windows 43–105 km,
fixmed 23–164 km), which is what keeps them on the adaptive side of the comparison.

**The sweep — 600,000 paired attempts, 27 configurations, one RNG stream.** The current
definition reproduces §18c exactly (median α=3: 19.8% acceptance, 10.8% in wide windows,
hop p95 1,488 km, hop max 3,425 km), so the two runs are directly comparable. Coverage is
at 30,000 examples per configuration against §18c's 21,000, so its levels are higher and
only the ratios between configurations are meaningful.

![Every metric against realized cap, six cap definitions](runs/aug18/plots/cap2_metrics_vs_realized_cap.png)

At matched realized cap, the arms that matter:

| definition | realized cap | accept | accept 3.8–6k km | hop p95 | **hop max** | 2–5k labelled | >5k labelled |
|---|---|---|---|---|---|---|---|
| abs | 700 | 24.7% | 3.5% | 700 | **700** | 8.5% | 0.00% |
| **winmed α=11** | **689** | **27.7%** | **5.7%** | **1,229** | **2,074** | 11.9% | 0.02% |
| median α=3 (current) | 673 | 19.8% | **10.8%** | 1,488 | 3,425 | 14.6% | 0.23% |
| fixmed α=11 | 628 | 25.8% | 7.8% | 1,801 | 5,080 | **17.2%** | **0.29%** |
| abs | 1,400 | 47.6% | 28.1% | 1,396 | **1,400** | 25.5% | 0.30% |
| **winmed α=23** | **1,441** | 49.6% | 32.8% | **2,064** | **3,055** | 26.4% | 0.59% |
| fixmed α=23 | 1,312 | 45.6% | 27.4% | 2,559 | 6,501 | 27.1% | 0.84% |
| median α=6 | 1,346 | 51.3% | **45.2%** | 2,639 | 5,560 | **29.8%** | **1.23%** |

**The hypothesis does not hold: the two properties cannot be had at once.** winmed has the
predicted 1.00× within-window spread, and it is genuinely better than the current
definition on two axes — 8 points more acceptance at a matched 680 km cap, and a longest
hop bounded at 2,074 km where the subset median lets one reach 3,425. But it does **not**
sit on the adaptive coverage curve. In wide windows it accepts 5.7% against the subset
median's 10.8%, and it labels a tenth as many pairs beyond 5,000 km (0.02% against 0.23%).
The same gap holds at the upper cap: 32.8% against 45.2%, 0.59% against 1.23%.

![Wide-window acceptance and the flattening ratio, against realized cap](runs/aug18/plots/cap2_flattening.png)

The plot makes the split unambiguous: the three subset percentiles lie on one curve and
the three window-level and absolute definitions lie on a lower one, in both wide-window
acceptance and in the ratio of wide-window to narrow-window acceptance — the flattening
statistic itself.

The reason is structural, and it is the same fact from both ends. §18c found that
adaptivity earns its place by *flattening acceptance against window radius* — the cap
rises in a wide window because the subset drawn from it is sparse. A statistic computed
over the whole within-window vocabulary does not do that: the vocabulary is dense in a
6,000 km window just as it is in a 1,500 km one, so the cap barely moves with radius.
**The within-window spread and the radius-adaptivity have one source — that the statistic
is computed on a sparse draw — and removing the first removes the second.** A cap can be
deterministic given the window, or it can widen where the corpus needs it to, and this
construction cannot do both.

**The fifth arm answers its own question.** fixmed — the same statistic over a fixed
1,000 km band, ignoring the window radius — does add something the absolute cap does not:
at a matched ~1,350 km cap it labels 0.84% of pairs beyond 5,000 km against the absolute
cap's 0.30%, and 27.1% at 2–5,000 km against 25.5%. So *local density* is worth
conditioning on. But it costs control of the tail — its longest hop reaches 6,501 km,
worse than any subset definition, because a small fixed-band statistic in a wide window
produces a cap that is generous relative to that window. Between the two, winmed is the
better-behaved construction; neither replaces subset adaptivity for wide windows.

Across windows (as opposed to within one) the realized caps spread as: absolute 1.00×,
winmed 2.41×, p90 4.17×, p75 4.22×, median 5.14×, fixmed 6.83×. winmed is the only definition that
is simultaneously deterministic within a window and materially varying across them.

**Subset-specific labels are unaffected, and this was measured rather than assumed.**
200 windows × 30 resamples of the same window, spread of log travel distance for pairs
recurring across resamples, at matched realized cap (`scripts/label_variability.py`):

| cap definition | realized cap | within-window cap spread | mean within-pair log sd | recurring pairs |
|---|---|---|---|---|
| median α=3 (current) | 681 km | 2.29× | 0.0499 | 140,195 |
| winmed α=11 | 676 km | 1.00× | **0.0488** | **246,445** |
| absolute 700 km | 700 km | 1.00× | 0.0445 | 224,365 |

Removing *all* cap variability costs 2.2% of the label's subset-specificity (0.0499 →
0.0488). The property comes from which stepping stones are drawn, exactly as expected,
and the §10 memorization defence does not depend on the cap moving with the draw. The
same table shows winmed carrying 76% more recurring labelled pairs than the current
definition at a matched cap, which is a coverage gain, not a variance cost.

### 19j · Retractions applied

**The plateau criterion is withdrawn.** §18c reported acceptance of 4.1 / 19.8 / 34.9 /
51.3% across the cap grid and read the flattening at the top as a working point. That is
a percolation curve, and it only flattens in the supercritical regime, where the longest
admitted hop reaches 7,129 km (p90 α=6). A 7,100 km hop is not travel, and a corpus whose
distances are dominated by such hops is not measuring the quantity the task is about.
**α is not to be selected for flatness.** The §18c table stands as a measurement; the
inference drawn from its flat end does not.

**W is not to be tuned against the 23-crossing set.** §18a's "best separation at W ≈ 105
km (21/23)" is withdrawn as a recommendation. Twenty-three curated crossings cannot
select a global parameter, and this set is especially unsuited to it. The tally is flat
at 19–21 across an 11× range of vocabulary size (19g), so it has no resolution to spend.
Two of the three failures at the current operating point are decided by the last
kilometre of the budget — Dover by 830 m, Tsugaru by 60 m — so it is a step function of W
with steps in arbitrary places. And at least one label is demonstrably wrong: the
Tyrrhenian is marked "shut, ferry only" but the route the graph finds crosses the 38 km
Strait of Messina, which is what a road journey does. The audit's role is
diagnosis, regression testing, and the paper's validity table. Nothing else.

**§18d's attribution of gateway concentration to the water barrier is withdrawn** (19h).
The concentration is real and the gateway-routing reading of the null survives; the
barrier is not what produces it.

**§18a's verdict on Gibraltar, the Great Belt and the Fehmarn Belt is superseded** by
19d. Those three were reported shut on an edge test the corpus never applies. At path
level, at the same operating point, Gibraltar is open at detour 2.07, Fehmarn at 1.73,
and the Great Belt is connected at 4.72 by routing around through Germany. The edge-level
count of 17/23 is replaced by a path-level 20/23.

### 19k · Code written for this pass, and one defect found

New: `src/swm/coast.py` (densified coastline, distance to shore, the opposite-shore gap
rule) and, under `scripts/`, `attempt_log.py`, `filter_forensics.py`,
`crossing_audit.py`, `coastal_augment.py`, `gateway_null.py`, `label_variability.py`,
`cap_sweep2.py`, `analyze_attempts.py`, `filter_geography.py`, `report_forensics.py`,
`report_cap_sweep2.py`, `score_crossings.py`.

Changed in the pipeline itself: **two lines**, both on `WetCache`'s connection in
`src/swm/geo.py` — the connect timeout raised from 60 s to 300 s and a
`PRAGMA busy_timeout=300000` added. Writers hold their transaction open until `commit`,
which for an analysis run is minutes, and a second process computing pairs against the
shared cache died on `database is locked` and lost its geometry. No result depends on
this and it changes no output; the existing suite passes unchanged (64 tests).

**A defect found, in code written during this pass rather than in the pipeline, but worth
recording because the pipeline invites it.** `WetCache` is keyed on the row index of the
full 22,879-city frame. Every vocabulary so far has been a *population prefix* of that
frame, so a vocabulary's own row index and the cache key coincide, and every call site
passes local indices. An augmented vocabulary is not a prefix. `attempt_log.py` was
passing local indices to the cache, which would have returned **another city pair's
water** for exactly the 1,108 augmented nodes — silently, with plausible numbers, for the
one experiment the nodes were added for. Caught before the augmented run started; the
fix is a `global_id` column carried on any non-prefix index, verified against the full
frame (1,108 of 3,200 rows diverge, first at row 2,092). The general lesson is the one
`cities.py` already states about `city_id` stability, one level further out: any code
that reads the wet cache must ask the index what its global ids are rather than assume
they are its own.

### 19l · What the diagnostics support, in the stated order

Nothing here is a final selection; the three decisions are sequenced deliberately and
the evidence for each is now on the table.

**Vocabulary.** The case for lowering the threshold was that it would repair
connectivity. It does, but only at the far end and only through water: acceptance dips to
16.80% at 100k and 17.64% at 50k before recovering to 22.84% at the full 15k vocabulary,
against 19.94% at 250k. The recovery is entirely the water rule biting less (cost to
reach 0.104 → 0.081); water-free reach at 15k is identical to 250k. The price is
supervision per city, which falls 85,954 → 8,063 under the fixed step budget — a factor
of 10.7 on the quantity §3.7 already identifies as binding. The audit gains a little
along the way (20/23 → 21/23 at 100k) and the detour factors improve a lot.

**Coastal augmentation aims at the right thing and, as stated, misses.** It buys the
crossings for 1,108 nodes rather than 20,748 — Gibraltar at detour 1.20, the Great Belt
at 1.08, Dover opened, nodes at 20 of the 26 audited narrows including all three the
audit cannot otherwise test (Bosphorus, Bahrain, Aegean). But acceptance falls to 7.70%
and supervision per city to 51,908, because the added nodes connect to each other
rather than to the existing vocabulary and
orphan whenever a subset draws one without its neighbours. The rule identifies the right
geometry; the admission criterion needs a connectivity condition before it is usable.

**So no option on the table is currently better than 250k**, and that is the finding, not
a recommendation to keep it. The three candidates fail differently: a lower global
threshold pays 10.7× in supervision, the coastal rule pays 2.6× in acceptance, and
staying at 250k leaves Dover, Tsugaru and the Great Belt where they are. A fourth
option — the coastal rule with a connectivity qualifier — has not been measured and is
the one the evidence points at.

**Filter.** The 0.5 threshold is not a coastal selector (19f). It is a radius selector,
the reachable-fraction distribution gives it no natural break to sit at, and moving it
buys examples in proportion to how far it moves — nothing more. The substantive finding
is upstream of it: **81% of disconnection rejections survive setting W to infinity**, the
median rejected subset breaks into 11 components with the source in one holding 17% of
it, and a third of all attempts reach under a tenth of their subset. That is a statement
about the point set under the length cap, and it is the same statement for coastal and
inland windows. Whatever the filter threshold is set to, it is filtering a graph that is
already in pieces.

**Cap.** The 28.1% vs 45.2% comparison reproduces exactly (19i), and the new arms do not
dissolve it — they sharpen what it means. A window-level reference statistic buys
determinism within a window and a much tighter bound on the longest hop (2,074 km against
3,425 at a matched 680 km cap) but it cannot buy the wide-window coverage, because the
adaptivity and the instability are the same fact. So the choice is not "adaptive or
stable" but an explicit trade between **the longest hop the corpus is willing to call a
journey** and **how much supervision it carries past 2,000 km**, and that is a question
about what the task is supposed to measure rather than one the sweep can settle. Both
should be re-measured against whatever vocabulary is chosen; the sweep here runs on the
250k point set, which every other section of §19 puts in question.

**W.** Nothing in this pass supports moving it. The 23-crossing set cannot select it
(19g, 19j), 81% of disconnection survives removing it entirely (19f), it contributes
nothing to gateway concentration (19h), and its cost to reach varies more with the
vocabulary (0.081–0.117) than any plausible change to the budget would move it. The one
place it is genuinely binding is the two knife-edge crossings, and 830 m and 60 m are not
a basis for a global parameter.

Canonical source: `FINDINGS.md` in the repository root. Artifacts: `runs/probes_main2k/{probes,residual_seed0,behavioural_seed0}.json`, `runs/main2k_full_summary.json`, `runs/aug18/*.json` with plots in `runs/aug18/plots/`.

Every number in this document was produced by a command run against the stated checkpoint; recalled figures are not included.

---

## §20 — Water-aware dedup, and the (n × radius) gate  [CORPUS DESIGN]

This pass fixes one upstream defect (§20a), then runs the sampling-regime sweep that was
supposed to decide whether the barrier framing survives (§20b–c). **It does not.** No
sampling regime the pipeline can legally produce puts water above half of the
disconnection it rejects examples for, and three of the four supporting tasks came back
against their stated hypotheses.

Nothing is selected here — not the cap, not W, not k, not the population threshold.

**Pinned inputs** (`runs/aug19/pins.json`). The four source archives and the water mask
are unchanged from §19; the vocabularies are new because the dedup changed.

| input | sha256 |
|---|---|
| `cities15000.zip` | `7593c047…b256b80ccd` |
| `ne_50m_ocean.zip` | `abf268ba…a17ee0fd77d` |
| `ne_50m_lakes.zip` | `f28d42c2…64e24666df3` |
| `ne_50m_land.zip` | `0b8e670c…3646d7ff162` |
| water mask content hash | `ae5325da…5e5da083a0925` |
| coastline, densified to 2 km | 330,068 points, from `ne_50m_land` |
| **water-aware** full frame (n=23,187) | `7dd6de5e1c734067…` |
| **water-aware** pop≥250k (n=2,117) | `92bfa29dc83109cd…` |
| **water-aware** pop≥100k (n=5,034) | `946d7eccfbe9c2ca…` |
| **water-aware** pop≥50k (n=9,521) | `a1e314da0b5475b0…` |
| **water-aware** pop≥15k (n=23,147) | `c3d64806d18202ff…` |
| old dry-dedup pop≥250k (n=2,092), for the paired arm | `79380a77c42734b0…` |

**What the pipeline currently does** — read from code, not inferred:

* `cities.dedup_within_km` (`src/swm/cities.py:73-96`) sorts by (population desc,
  geonameid asc), walks the frame greedily, and for each kept row marks **every**
  row within 10 km as suppressed. It consults no water geometry. It runs **before**
  the population cut, at `cities.build:214-222`.
* `graph.build_adjacency` applies locality (k-NN union), then the relative length cap
  (`gc <= alpha * median_nn`), then the water budget. `candidate_mask` computes the
  first two together, so **the cap only ever sees pairs locality already admitted, and
  the water rule only ever sees pairs the cap already admitted.** The three rules are
  strictly nested, not orthogonal, whatever the module docstring says.
* The corpus regime is n∈[20,50] and window radius log-uniform on [1500, 6000] km, from
  the shard metadata — *not* the `GenConfig` defaults (n_max=60, radius 300–3000 km).
  The task framing for this round said n was "fixed at 20–60"; the corpus says 20–50.

**Where this work does not call the pipeline**, stated so it is not mistaken for it:

* `scripts/sweep_nr.py`, `scripts/cap_local.py` and `scripts/flip_analysis.py`
  reimplement the body of `Generator.attempt` against a dense precomputed water matrix
  (`scripts/wetmat.py`) instead of the sqlite `WetCache`. That is a performance change,
  not a semantic one, and it is validated empirically below.
* `src/swm/wetmatrix.py` fills the tail the dense matrix does not cover (pairs beyond
  3,000 km — 0.0015% of candidate edges) from the water mask on demand. Nothing is
  treated as dry because it was not precomputed.
* The narrows in the crossing audit are still **declared, not derived** (§19d).

**Instrumentation validation.** Rerunning the corpus regime on the *old* frame through
the new harness reproduces §19c on every axis: acceptance over non-empty windows
19.91% (§19c: 19.94%), disconnection 74.0% (73.84%), no-detour 5.49% (5.45%), empty
window 0.74% (0.77%), median subset NN 224 km (228 km), labelled positions per accepted
example 23.42 (23.41), and the water-attributable share of disconnection **18.79%**
(18.9%). 72,010 attempts, 38 independent streams, three blocks.

**Seed variance** is reported on every headline number as the spread across three blocks
of ~24,000 attempts. It is given as `±` in every table below and is small — under 0.4 pp
on acceptance and under 1.0 pp on the water share — except where noted.

### 20-M · Methods — what the vocabulary actually is

Required wording, because "cities above 250,000" is not what the point set contains and
every number in §19 and §20 is computed over it.

> The point set is derived from the GeoNames `cities15000` dump (34,078 records,
> sha256 `7593c047…`), deduplicated at 10 km and cut at a population threshold. The
> `population` field is a municipality figure for most records but carries administrative
> figures — upazila, district, city-district — for others, attached to a settlement
> point. **5.6% of the 250,000-threshold vocabulary (119 of 2,117) has a population
> exactly equal to that of an A-class administrative unit within 25 km**, and exact
> equality is a lower bound: spot checks find district figures up to 9× the town
> (Bāndarban, BD: 495,272 against a town of 54,450) that do not register as exact
> matches. The bias is strongly concentrated by country — **PH 72%, CO 43%, DE 33%,
> VN 28%, KR 22%** at the 250k threshold — and for those entries the coordinate is a
> district centroid rather than a settlement location. The threshold is therefore a
> threshold on a heterogeneous population field, not on city population, and the
> vocabulary should be described as "GeoNames records whose stated population is at
> least X", never as "cities above X". This interacts with the 11.1% Southeast Asian
> archipelagic failure rate of §18d: the countries whose entries are most often
> administrative are the same ones whose geography the corpus handles worst.

Recomputed this pass on the water-aware frames (`scripts/admin_flag.py`), reproducing
§19a exactly: 250k → 119/2,117 (5.6%), PH 72% / CO 43% / DE 33% / VN 28% / KR 22%;
100k → 259/5,034 (5.1%), PH 65% / GT 53% / CO 43% / DE 26% / KR 20%.

### 20a · Task 9 — the dedup is now water-aware, and it is free at 250k

**Rule added** (`src/swm/dedup.py`): a place is absorbed into a larger neighbour within
10 km only if the great circle between them crosses at most 1 km of water. Order,
radius and tie-breaking are unchanged, so the new frame differs from the old only by the
places the old pass wrongly deleted — plus a second-order effect described below.

Water was computed for all 72,492 within-10 km pairs of the 34,078-row raw frame. 52,545
of them are provably dry without any geometry: if either endpoint is further from the
coastline than the pair is long, no point of the segment can lie across a coastline. The
remaining 19,947 took 0.1 min over 36 workers.

| quantity | value |
|---|---|
| merges the dry pass performs | 11,199 |
| of those, across more than 1 km of water | **564** |
| places restored | 345 |
| places the *new* pass drops that the old kept | 37 |
| net frame size | 22,879 → **23,187** |

**The 524 in §19b is superseded by 564.** §19b's number came from an ad-hoc pass whose
code was not kept; recomputing from the merge list gives 564 at a 1 km threshold on the
longest single crossing and 565 on the cumulative — the two agree to one pair, so the
discrepancy is not the reduction. The count is threshold-sensitive: 646 at 0.5 km, 486
at 1.5 km, 424 at 2.0 km.

**The 37 newly-dropped places are a real consequence of the fix, not a bug.** A place
that survives because water separates it from its absorber becomes a keeper in its own
turn and suppresses its own dry neighbours. None of the 37 clears 250k (largest:
Palhoça, BR at 222,598); five clear 100k. At the 250k vocabulary the change is therefore
purely additive: 2,092 → 2,117.

**Restored places clearing each cut** — 25 at 250k, 51 at 100k, 108 at 50k, 344 at 15k.
The largest, with the place that had absorbed them and the water in between:

| restored | pop | absorbed by | separation | water |
|---|---|---|---|---|
| Brooklyn, US | 2,736,074 | New York City | 8.6 km | 2.3 km |
| Kowloon, HK | 2,232,339 | Hong Kong | 4.4 km | 2.3 km |
| Manhattan, US | 1,487,536 | New York City | 8.4 km | 4.8 km |
| Ra's Bayrūt, LB | 1,251,739 | Beirut | 1.8 km | 1.8 km |
| Macau, MO | 649,335 | Zhuhai | 8.8 km | 7.6 km |
| Kochi, IN | 633,553 | Kanayannur | 3.1 km | 3.0 km |
| **Üsküdar, TR** | **524,452** | **Istanbul** | **5.5 km** | **4.4 km** |
| Niterói, BR | 515,317 | Rio de Janeiro | 8.5 km | 8.5 km |
| Birkenhead, GB | 325,264 | Liverpool | 3.1 km | 2.6 km |
| Woodlands, SG | 254,440 | Johor Bahru | 4.6 km | 3.9 km |

Üsküdar re-enters at 524,452, close to the ~530k the task predicted, and at zero
supervision cost as predicted.

**Corpus statistics at 250k barely move** (72,000 paired attempts each, corpus regime):

| | old frame | water-aware frame |
|---|---|---|
| acceptance (non-empty windows) | 19.91% ± 0.13 | **19.65% ± 0.25** |
| water-attributable share of disconnection | 18.8% ± 0.6 | **18.2% ± 0.2** |
| components per subset | 9.3 | 9.5 |
| largest-component share | 0.472 | 0.468 |
| labelled positions per accepted example | 23.42 | 23.31 |
| labelled appearances per city (7.68 M presentations) | 85,963 | 84,567 |

Every difference is within about one block SD. The fix is free at 250k, exactly as the
task predicted — the vocabulary grows 1.2% and supervision per city falls 1.6%.

**Crossing audit, rerun.** Three list defects were fixed first, and they matter more than
the dedup does:

* **Ümraniye does not exist in `cities15000` under any spelling.** The Bosphorus row was
  never testable, and not because of dedup. The row now uses **Üsküdar**, the Asian-shore
  node the dedup actually deleted.
* **"Izmir" was absent only as a spelling** — the vocabulary carries `İzmir` with a
  dotted capital I. The old audit's `city_absent` verdict on the Aegean row was an
  encoding artefact, and fixing it turns that row into a *failure* (a path exists where
  the intent says "shut").
* **The Tyrrhenian row is dropped from the tally**, not from the table. Its measured
  narrows is the Strait of Messina, which road journeys cross by ferry, so "shut" is the
  wrong intended verdict and scoring against it was counting a correct answer as an
  error. This is the correction §19j flagged and did not apply.
* **Manama is absent for population** (147,074 < 250,000), not dedup.
* A **Mersey** row was added, since Birkenhead's restoration makes it testable at all.

Verdicts are now reported as margins in km — `W` minus the narrowest over-water hop the
vocabulary offers at the narrows — with a flag where the margin is inside the ~1 km
resolution of the 1:50m coastline.

| crossing | old frame | water-aware frame | margin vs W=50 |
|---|---|---|---|
| **Bosphorus** (Istanbul–Üsküdar) | city absent | **open, detour 1.00** | +47.1 km |
| **Mersey** (Liverpool–Birkenhead) | city absent | **open, detour 1.00** | +47.5 km |
| **Johor** (Singapore–Johor Bahru) | open | open | +46.8 km |
| **Øresund** (Copenhagen–Malmö) | open | open | +28.3 km |
| Izmit bay | open (minhop 4.0 km) | open (minhop 2.9 km) | +47.1 km |
| Dover | shut | shut | **−0.8 km \*** |
| Tsugaru | shut | shut | **−0.1 km \*** |

\* inside the coastline's own resolution. Dover and Tsugaru are decided in the last
kilometre of a budget measured against geometry that resolves at roughly a kilometre.
They are not geographic findings and must not be quoted as such.

Tally 19/26 → **21/26** scored rows matching intent; global components unchanged at 58.
All four crossings the task named as newly testable are now testable, and all four are
open.

**Everything below runs on this frame.** §19e's coastal augmentation was evaluated on a
frame that had already deleted several of the nodes it was trying to add, and is void
until rerun; it was not rerun this round.

### 20b · Task 10a — co-draw probability, and it is nearly flat in distance

Reported first because several later results should be read against it.

For two cities *d* km apart, both eligible and both inside the sampled window, the
probability they land in the same subset — measured directly, on an independent uniform
subsample of each window's pool, not derived from n and pool size:

**At the corpus regime** (n∈[20,50], radius log-uniform 1500–6000 km, 72,000 attempts):

| separation | 0–25 | 25–50 | 50–100 | 100–200 | 200–400 | 400–800 | 800–1600 | 1600–3200 | 3200+ |
|---|---|---|---|---|---|---|---|---|---|
| P(co-draw) | **3.33%** | 2.73% | 2.27% | 2.01% | 1.94% | 1.76% | 1.53% | 1.32% | 0.69% |

Across the sweep grid the level is set almost entirely by n / pool, and the shape is
almost flat:

| cell | 0–25 km | 200–400 km | 3200+ km | ratio, near : far |
|---|---|---|---|---|
| n=60, r=1500 | 21.8% | 11.9% | — | 1.8× |
| n=60, r=3000 | 7.2% | 4.1% | 3.1% | 2.3× |
| n=60, r=6000 | 2.7% | 1.5% | 1.1% | 2.5× |
| n=250, r=3000 | 56.3% | 43.1% | 40.0% | 1.4× |
| n=500, r=6000 | 64.8% | 46.6% | 41.3% | 1.6× |
| corpus regime | 3.3% | 1.9% | 0.7% | 4.8× |

**This is the most reusable number in the batch, and it says the draw is essentially
blind to separation.** Two coastal cities 15 km apart, both eligible, both in the
window, are drawn together 3.3% of the time — and two cities 3,000 km apart are drawn
together 0.7% of the time. The factor between them is under 5×, and the residual slope
is compositional (pairs at large separation only occur in windows with larger pools),
not a property of the draw, which is uniform over the pool by construction.

The consequence is that **any structure requiring a specific short pair to co-occur is
unavailable to this corpus at any water budget**: a coastal chain, a two-scale skeleton,
a narrows node and its counterpart across the strait. It is not that the water rule cuts
those links. It is that the two ends are in the same subset 3% of the time, and the
example is thrown away long before the water rule is consulted. This is the mechanism
behind §19f's 81.1%, and it is a sampling fact, not a geographic one.

### 20c · Task 10 — the gate. **No legal cell exceeds 50%.**

Selection metric: `1 − (disconnection rejections at W=∞ ÷ disconnection rejections at
W=50)`, on paired draws — same window, same subset, same source, solved twice. 72,000
attempts per cell, 38 streams, three blocks, water-aware 250k frame, W=50, k=6, current
cap definition (α=3 × subset median NN).

| n \ radius | 500 km | 1500 km | 3000 km | 6000 km |
|---|---|---|---|---|
| **60** | 1.4% ± 0.1 | 10.3% ± 0.3 | **13.3% ± 0.0** | 10.4% ± 0.1 |
| **120** | 1.2% ± 0.2 | 7.8% ± 0.1 | 10.4% ± 0.1 | 4.1% ± 0.1 |
| **250** | 1.2% ± 0.2 | 6.0% ± 0.1 | 10.2% ± 0.2 | 1.8% ± 0.1 |
| **500** | 1.2% ± 0.2 | 5.7% ± 0.1 | 12.6% ± 0.2 | 1.0% ± 0.0 |

**Maximum in the specified grid: 13.3%, at n=60, r=3000 — against 18.9% at the corpus's
own operating point.** Every cell of the grid is *worse* than what the corpus already
does. The water share falls monotonically in n at every radius.

Three cells of the grid are not the experiments they are labelled as, and this has to be
said before the table is read. `n = min(n_target, |pool|)`, so at radius 500 km the pool
in a 2,117-city vocabulary is 31 places on average and the realized subset is **26** in
the n=120, n=250 and n=500 rows alike — those three cells are literally the same
experiment, which is why their numbers are identical to two decimals. Realized n by
cell:

| n \ radius | 500 | 1500 | 3000 | 6000 |
|---|---|---|---|---|
| 60 | 25 | 56 | 59 | 60 |
| 120 | 26 | 93 | 118 | 120 |
| 250 | 26 | 136 | 214 | 248 |
| 500 | 26 | **153** (= pool) | 333 | 453 |

Because the water share rises as n falls, the specified grid was searching in the wrong
direction. Extending it downward (an addition, not part of the stated grid):

| n \ radius | 1500 km | 3000 km | 6000 km |
|---|---|---|---|
| **40** | 12.4% ± 0.3 | 17.4% ± 0.3 | 17.0% ± 0.2 |
| **30** | 14.6% ± 0.4 | 21.1% ± 0.1 | 22.0% ± 0.1 |
| **20** | 19.0% ± 0.4 | 28.1% ± 0.3 | **29.8% ± 0.1** |
| **16** | — | 32.1% ± 0.2 | 34.3% ± 0.2 |
| **12** | — | 37.8% ± 0.3 | 41.4% ± 0.1 |
| **8** | — | 47.8% ± 1.0 | **52.0% ± 0.2** |

**50% is first crossed at n = 8, radius 6,000 km.** The pipeline's own `n_min` is 20.
At n=8 the realized length cap is 3,019 km and the subset is eight cities scattered over
a hemisphere — it is not a spatial neighbourhood, and an example built from it is not the
task the corpus is meant to pose. The best legal cell is n=20, r=6000 at 29.8%.

![Water-attributable share and acceptance against subset size, by window radius](runs/aug19/plots/gate_water_share.png)

**Gate verdict: negative.** No (n, radius) cell the pipeline can legally sample reaches a
water-attributable share above 50%. The regime in which "route around the barrier" is the
task actually being studied does not exist inside this design. Reaching it requires
subsets so small that the length cap ceases to constrain anything, which is a different
corpus, not a different sampling regime for this one.

**But the sweep is not uniformly negative, and this should not be flattened.** The best
legal cell — n fixed at 20, radius 6,000 km — returns **29.8%**, which is 1.6× the
corpus's own 18.2% and 2.2× the best cell of the specified grid. Fixing n at the pipeline
minimum rather than drawing it uniformly on [20, 50] is a real and available improvement
in how much of the rejected disconnection is attributable to water. It costs acceptance
(12.6% against 19.7%) and it is still nowhere near 50%, so it does not rescue the barrier
framing — but "no cell reaches 50%" and "nothing in the sweep beats the status quo" are
different statements, and only the first is true.

Supporting metrics, all cells (`runs/aug19/t10_cells.json`, `t10x_cells.json`,
`t10b_cells.json`). Largest-component share is source-independent and reported alongside
reachable fraction, since a source landing in a small component is a different failure
from a shattered subset:

| cell | accept (non-empty) | empty win. | lcc W=50 | lcc W=∞ | reach | comps | cap p50 | p95 hop | s/accept |
|---|---|---|---|---|---|---|---|---|---|
| n=60 r=500 | 46.36% | 40.5% | 0.731 | 0.734 | 0.622 | 3.5 | 137 km | 140 km | 0.010 |
| n=60 r=1500 | 31.69% | 1.8% | 0.529 | 0.573 | 0.368 | 10.7 | 297 | 273 | 0.020 |
| n=60 r=3000 | 16.58% | 0.9% | 0.422 | 0.489 | 0.245 | 14.4 | 482 | 455 | 0.049 |
| n=60 r=6000 | 3.06% | 0.0% | 0.316 | 0.402 | 0.159 | 17.5 | 797 | 760 | 0.290 |
| n=120 r=3000 | 12.24% | 1.0% | 0.381 | 0.435 | 0.207 | 24.3 | 328 | 310 | 0.079 |
| n=250 r=3000 | 11.35% | 0.9% | 0.375 | 0.428 | 0.200 | 36.1 | 244 | 230 | 0.126 |
| n=250 r=6000 | 0.09% | 0.0% | 0.243 | 0.287 | 0.102 | 54.5 | 345 | 328 | 18.3 |
| n=500 r=3000 | 10.61% | 0.9% | 0.373 | 0.430 | 0.201 | 46.9 | 182 | 197 | 0.233 |
| n=500 r=6000 | **0.00%** | 0.0% | 0.234 | 0.272 | 0.095 | 84.1 | 246 | 242 | 1237 |
| corpus regime | 19.65% | 0.8% | 0.468 | 0.558 | 0.296 | 9.5 | 667 | 682 | 0.039 |

**Raising n makes connectivity worse, not better, and the mechanism is the cap.** The cap
is α × the subset's median NN distance. Adding cities to a fixed window lowers the median
NN, so the cap tightens by almost exactly as much as the extra nodes could have helped.
Components per subset go 3.5 → 84.1 across the grid while the largest-component share
falls 0.73 → 0.23. At n=500, radius 6,000 km, acceptance is **zero** in 72,000 attempts
and one accepted example would cost 20 CPU-minutes.

Labelled-pair coverage by distance band is stable across the grid and falls off with
separation, not with n — 100% inside 200 km everywhere, ~92% at 400–800 km, ~77% at
800–1600 km, ~33% beyond 3,200 km at the corpus regime.

**Contradicted prediction.** The task's framing was "the prime suspect is now the
sampling regime … every prior comparison was measured inside that regime and may not
survive a change of it." Every cell of the specified grid is worse than the regime it was
meant to improve on, because the grid searched upward in n and the water share falls
monotonically in n. The regime does have an effect — it is simply in the other direction,
and it tops out at 29.8% at the smallest legal n, not above 50%.

### 20d · Task 13 — the detour filter selects for sparsity, not for barriers

Identical draws at W=50 and W=∞. Detour *excess* (r − 1) is summed over every
destination both solutions label, and split into the part that vanishes when water is
removed and the part that persists. Since W=∞ only adds edges, r∞ ≤ r_W always and the
split is exact.

| cell | water-caused | sparsity-caused | accepted examples still clearing τ=1.3 at W=∞ |
|---|---|---|---|
| corpus regime | 34.5% | **65.5%** | **85.6%** |
| n=60 r=1500 | 16.0% | 84.0% | 96.2% |
| n=60 r=3000 | 24.1% | 75.9% | 96.0% |
| n=60 r=6000 | 41.2% | 58.8% | 93.0% |
| n=250 r=3000 | 12.3% | 87.7% | 99.9% |
| n=500 r=3000 | 5.2% | 94.8% | 99.9% |
| n=500 r=6000 | 8.8% | 91.2% | 100.0% |

**Sparsity dominates in every cell, and the filter's stated justification does not hold.**
The acceptance filter keeps an example only if some pair detours by at least 1.3×,
justified as guaranteeing the barrier is doing work. At the corpus operating point
**85.6% of accepted examples would still clear that threshold with water removed
entirely**, and in the large-n cells it is essentially 100%. The filter is selecting
subsets whose k-NN graph is stringy, and the barrier is a minority contributor to the
quantity it thresholds on. The justification in §3.4 needs rewriting; the filter itself
may still be worth keeping, but not for that reason.

### 20e · Task 12 — the U-shaped dip is 95% resampling noise, and the admin hypothesis is wrong

Paired per-example flip analysis, 250k vs 100k on the water-aware frames: same window
centre (a city present in both vocabularies), same radius, same subset size, same source
position, same point in one RNG stream. 59,545 paired attempts with a graph in both arms.

What cannot be paired is the subset itself — the pools differ, which is the entire
intervention. So a flip carries resampling noise as well as vocabulary effect, and the
run was repeated with **both arms pointed at the same 250k vocabulary** and only the
draw perturbed. That null is the missing control, and it changes the reading completely:

| | 250k → 100k | **same-vocabulary null** |
|---|---|---|
| acceptance, arm A | 19.70% | 19.70% |
| acceptance, arm B | 16.76% | 19.46% |
| Δ acceptance | **−2.95 pp** | **−0.24 pp** |
| accept→reject flips | 8,840 (**75.4%** of A's accepts) | 8,386 (**71.5%**) |
| reject→accept flips | 7,086 | 8,242 |

**Three quarters of accepted examples flip when nothing changes but the draw.** The
vocabulary contributes 3.9 pp of flip rate above a 71.5 pp floor, and the net acceptance
effect is about −2.7 pp after subtracting the null's −0.24 pp residual — consistent with
§19c's −3.14 pp, but arrived at through two nearly-cancelling flows of ~8,000 examples
each rather than a systematic shift.

The characterisation of the flipped group is the same in the null as in the real
comparison, which means it is not a vocabulary signature at all:

| group | lcc A | lcc B | median NN A | median NN B | window radius |
|---|---|---|---|---|---|
| flip accept→reject, real | 0.703 | 0.424 | 264 km | 222 km | 2,886 km |
| flip accept→reject, **null** | 0.701 | 0.448 | 269 km | 223 km | 2,929 km |
| stay accepted, real | 0.739 | 0.732 | 239 km | 241 km | 2,513 km |

The "mechanism" the real comparison appears to show — a denser vocabulary lowers median
NN, which tightens the cap, which cuts long links — reproduces in the null, where the
vocabulary did not change. It is regression to the mean of the draw. Flips concentrate in
large windows (2,886 km vs 2,513 km for stay-accepted) in both arms.

**The administrative-unit hypothesis is refuted.** The stated hypothesis was that lower
thresholds add differently-shaped entities — 5.6% of the 250k vocabulary carries an
administrative population at a district centroid rather than a settlement coordinate,
concentrated by country — and that those occupy different graph positions than genuine
towns. Recomputing the §19a flag on the new frames reproduces it exactly (250k: 119/2,117
= 5.6%, PH 72%, CO 43%, DE 33%; 100k: 259/5,034 = 5.1%, PH 65%, GT 53%, CO 43%). Then:

| group | admin share of subset | admin share **of the orphans** |
|---|---|---|
| flip accept→reject | 4.84% | 5.18% |
| stay accepted | 3.96% | 5.59% |
| all paired attempts | 5.12% | 5.62% |
| flip accept→reject, **null** | 5.14% | — |

**Administrative entries are not enriched among the nodes that break paths** — they are
5.2% of orphans against 5.6% base rate, i.e. very slightly *under*-represented — and the
flipped group's admin share (4.84%) is *lower* than the null's (5.14%). Whatever the
100k vocabulary does to acceptance, it is not done through administrative units. The
geographic signature is a mild shift of flips toward China (20.5% of flip centres vs
18.3% of stay-accepted) and away from India (10.4% vs 18.5%), which is a density story,
not an entity-type story.

**Which node broke the path — measured, and the answer is "no kind of node".** The
orphans of each flipped example were characterised against the subset they were drawn
from, on the axis that matters for the hypothesis: whether the orphan is a place the
100k vocabulary *added* or one both vocabularies already had.

| group | orphans new at 100k | subset new at 100k | orphan median pop | subset median pop | orphan coast km | subset coast km |
|---|---|---|---|---|---|---|
| flip accept→reject | **56.9%** | **56.1%** | 212,341 | 214,079 | 130 | 143 |
| stay accepted | 60.2% | 56.4% | 204,361 | 212,852 | 84 | 205 |
| all paired attempts | 57.8% | 56.8% | 210,338 | 211,242 | 108 | 135 |
| flip accept→reject, **null** | 0.0% (none exist) | 0.0% | 505,438 | 513,461 | 139 | 151 |

**Orphans are a uniform draw of the subset.** Newly-added places are 56.9% of orphans
against a 56.1% base rate — no enrichment at all — and their median population (212k)
matches the subset's (214k) to within 1%. The only group showing *any* enrichment of new
places among its orphans is the one that stayed accepted (60.2% vs 56.4%), which is the
wrong direction for the hypothesis. Orphans are mildly more coastal than the subset
(130 km vs 143 km), but the same-vocabulary null shows the same gap (139 vs 151), so
that is a property of being disconnected, not of the vocabulary change.

**Listed examples**, the ten flips with the largest drop in largest-component share
(`*` marks an administrative population; the full 456 dumps are in
`runs/aug19/flip/t12b_w*_cases.json`):

| window centre | radius | n | lcc 250k | lcc 100k | admin among orphans | first orphans at 100k |
|---|---|---|---|---|---|---|
| Dhule (IN) | 1,597 km | 30 | 1.00 | 0.20 | 4% | Chennai (IN, 4,681k), Rawalpindi (PK, 3,357k), Gwalior (IN, 1,054k) |
| Zhumadian (CN) | 1,527 km | 35 | 0.91 | 0.17 | 0% | Taipei (TW, 7,871k), Fuzhou (CN, 3,740k), Huai'an (CN, 2,494k) |
| Gonder (ET) | 2,034 km | 26 | 1.00 | 0.27 | 5% | Addis Ababa (ET, 3,860k), Khartoum (SD, 1,974k), Mombasa (KE, 1,208k\*) |
| Rabat (MA) | 1,656 km | 42 | 0.98 | 0.26 | 7% | Casablanca (MA, 3,665k), Algiers (DZ, 2,364k), Barcelona (ES, 1,686k) |
| Isfahan (IR) | 1,590 km | 38 | 0.89 | 0.18 | 10% | Yerevan (AM, 1,144k), Homs (SY, 775k), Ha'il (SA, 605k) |
| Gwalior (IN) | 2,579 km | 36 | 0.92 | 0.22 | 0% | Visakhapatnam (IN, 1,063k), Raipur (IN, 1,027k), Sukkur (PK, 563k) |
| Antananarivo (MG) | 4,932 km | 26 | 0.88 | 0.19 | 0% | Johannesburg (ZA, 9,418k), Luanda (AO, 2,776k), Douala (CM, 1,338k) |
| Sāngli (IN) | 1,959 km | 35 | 0.97 | 0.29 | 4% | Patna (IN, 1,684k), Gwalior (IN, 1,054k), Rahim Yar Khan (PK, 517k) |
| Toluca (MX) | 2,951 km | 22 | 0.86 | 0.18 | 10% | Los Angeles (US, 3,820k), Louisville (US, 624k), Milwaukee (US, 563k) |
| Dublin (IE) | 4,389 km | 31 | 0.84 | 0.16 | 11% | Istanbul (TR, 15,701k), Saint Petersburg (RU, 5,351k\*), Port Said (EG, 780k) |

**The nodes that break these paths are megacities.** Chennai, Taipei, Istanbul,
Johannesburg, Addis Ababa, Los Angeles — every one of them is in the 250k vocabulary
too, and every one of them was reachable in the 250k arm of the same window. They are
orphaned at 100k not because they are a different kind of entity but because the denser
draw lowered the subset's median NN distance, which tightened the cap, which cut the one
long link that had been holding them to the giant component.

There is no node *type* that breaks these paths — not administrative units, not small
cities, not coastal ones. Disconnection is positional: it is about where in the sampled
subset a node lands relative to the cap, and §20b explains why that is close to a
lottery.

The task was right that the MST bottleneck cannot adjudicate this. It was wrong about
what would.

### 20f · Task 16 — the cap is not inert. It is the binding rule, and k is nearly inert instead

**Lead number, as instructed: the fraction of k-NN candidate edges the cap rejects.**

At the corpus operating point (α=3 × subset median NN, realized cap 732 km), the cap
rejects **47.84% of k-NN-union candidate edges**. Across the arms it spans 0.00% to
92.09%. At n=250, radius 3,000 km, the current arm rejects 34.99%.

**The cap has not stopped being a design lever — it is doing most of the structural
work.** The gate condition the task set ("if rejection rates are near zero … say so and
stop") is not met, and the conclusion it was guarding against is inverted: the cap is so
aggressive that acceptance under it (19.64%) sits at a third of the locality-only
ceiling (60.0% with the cap removed, largest-component share 0.784 against 0.466).

That inversion is confirmed directly by Task 15 (§20g): raising k from 6 to 12 adds only
6.1 candidate edges per attempt out of 69.2, because everything k>6 offers is longer
than the cap and the cap deletes it.

**Within-window spread** (p95/p5 of the realized cap over 40 resamples at a fixed centre,
300 centres) favours every per-edge arm over the current one: median×α=3 gives **2.46**,
while the local arms give 1.80–2.13, falling monotonically in c. The per-edge statistic
is *more* stable across resamples of a window than the subset median, not less.

**f is not irrelevant.** Fraction of k-NN candidate edges whose endpoints' s values
differ by more than 3×:

| c | 1 | 2 | 3 | 4 | 6 | 8 |
|---|---|---|---|---|---|---|
| edges with s ratio > 3× | **33.0%** | 20.4% | 14.0% | 10.0% | 5.6% | 3.4% |

A third of edges at c=1 straddle a density boundary, so the four f's are genuinely
different rules there, and the arm does not collapse to a single statistic.

**The sweep, at matched realized cap.** Everything is compared at the α whose realized cap
in km is closest to the current arm's, since (c, f, α) are confounded and only the
realized cap is comparable. Two subset sizes, as instructed — the current regime and
n=250 at radius 3,000 km, the largest Task 10 grid cell that is affordable across 166
arms:

*Current regime (n∈[20,50], r∈[1500,6000]), target cap 732 km:*

| c | f | α | cap km | rej% | accept% | lcc | spread |
|---|---|---|---|---|---|---|---|
| — | **median (current)** | 3 | 732 | 47.84 | **19.64** | **0.466** | **2.46** |
| 1 | max | 2 | 831 | 40.17 | **45.54** | 0.622 | 1.93 |
| 1 | arith | 2.5 | 751 | 46.99 | 40.10 | 0.578 | 1.92 |
| 1 | geo | 3 | 779 | 47.21 | 39.72 | 0.578 | 1.98 |
| 2 | arith | 2 | 780 | 46.90 | 41.43 | 0.594 | 1.85 |
| 3 | min | 2 | 693 | 55.16 | 25.61 | 0.480 | 1.95 |
| 4 | arith | 1.5 | 811 | 48.41 | 38.89 | 0.577 | 1.81 |
| 4 | min | 2 | 834 | 43.43 | 38.73 | 0.577 | 1.92 |
| 8 | max | 1 | 922 | 39.46 | 44.01 | 0.616 | 1.80 |

*n=250, radius 3,000 km, target cap 251 km:*

| c | f | α | cap km | rej% | accept% | lcc | spread |
|---|---|---|---|---|---|---|---|
| — | **median (current)** | 3 | 251 | 34.99 | **15.78** | **0.415** | 2.46 |
| 1 | max | 2 | 267 | 33.43 | 66.02 | 0.698 | 1.93 |
| 3 | max | 1.5 | 271 | 29.95 | 72.95 | 0.748 | 1.82 |
| **4** | **max** | **1.5** | **300** | **18.65** | **78.90** | **0.796** | 1.81 |
| 4 | arith | 1.5 | 248 | 43.27 | 58.37 | 0.635 | 1.81 |
| 6 | arith | 1.5 | 299 | 23.00 | 74.40 | 0.759 | 1.81 |
| 8 | geo | 1 | 225 | 54.12 | 8.29 | 0.353 | 1.83 |

![Cap arms against realized cap in km, at two subset sizes](runs/aug19/plots/cap_local_arms.png)

Three things fall out, none of them selections:

1. **At matched mean cap, every reasonable per-edge arm roughly doubles acceptance and
   raises the largest-component share**, because the same average cap is spent
   non-uniformly — generous where both endpoints are sparse, tight where both are dense.
   That is precisely the "subset spanning two density regimes gets a cap serving neither"
   failure the task described, and it is large.
2. **f = max dominates and f = min is worst**, consistently. Letting the sparser endpoint
   decide is what keeps a sparse region's nodes attached; letting the denser endpoint veto
   strands them.
3. **The best c differs between the two subset sizes.** At the current regime c=1 (f=max)
   is best and c=3–4 are middling; at n=250 the best arm in the whole table is c=4 with
   f=max. **The cap must therefore be selected jointly with the sampling regime, not
   before it** — which is what the task anticipated, and it is confirmed.

Under the stated constraint c < 6, c=4 is the arm to carry forward at both sizes (f=max
at n=250; f=arith or f=min at the current regime). c=6 and c=8 were measured and are not
selectable.

**One instruction cannot be answered as posed.** "Report how often the c nearest are a
subset of the k nearest at the smallest k" is vacuous: the c nearest are, by construction,
the first c entries of the same sorted distance list the k nearest come from, so for
c ≤ k the answer is 100.00% and for c > k it is 0.00%. Measured, and it is exactly that
(c=1,2,3,4,6 → 100.00%; c=8 → 0.00%). The independence concern the instruction was
reaching for is real but different: the cap statistic reads c of the same k neighbours
the locality rule reads, so at c=4, k=6 the two rules share two-thirds of their input.
That is the quantity to constrain, and it is c/k, not a set-containment test.

### 20g · Task 15 — k is nearly inert, which inverts the task's framing

Corpus regime on the water-aware frame, 72,000 attempts per k, three blocks:

| k | accept (non-empty) | water share | lcc W=50 | comps | candidate edges/attempt | admitted at W=50 |
|---|---|---|---|---|---|---|
| 6 | 19.65% ± 0.25 | 18.2% ± 0.2 | 0.468 | 9.5 | 69.2 | 58.4 |
| 8 | 19.34% ± 0.36 | 18.1% ± 0.2 | 0.469 | 9.4 | 73.4 | 61.8 |
| 10 | 19.26% ± 0.37 | 18.0% ± 0.2 | 0.469 | 9.4 | 74.9 | 63.0 |
| 12 | 19.25% ± 0.37 | 18.0% ± 0.2 | 0.469 | 9.4 | 75.3 | 63.4 |

**Doubling k changes nothing measurable.** Acceptance moves 0.40 pp (within ~1 block SD),
largest-component share moves 0.001, the water share moves 0.2 pp. Candidate edges rise
9% — from 69.2 to 75.3 per attempt — because the additional neighbours k>6 offers are
almost all longer than the cap, which then deletes them. **The exchange rate the task
asked for is therefore near zero in both columns: k buys no crossings and dilutes
nothing.**

Detour mass against k — the other half of the exchange rate the task asked for:

| k | detour p50 | p90 | max | detour excess: water-caused | sparsity-caused | accepted still ≥1.3 at W=∞ |
|---|---|---|---|---|---|---|
| 6 | 1.774 | 3.200 | 22.4 | 34.5% | 65.5% | 85.6% |
| 8 | 1.779 | 3.223 | 22.3 | 36.3% | 63.7% | 83.4% |
| 10 | 1.783 | 3.230 | 22.3 | 36.6% | 63.4% | 83.0% |
| 12 | 1.783 | 3.230 | 22.3 | 36.6% | 63.4% | 83.0% |

Detour mass barely moves: the median detour rises 0.009 across the whole range and the
p90 rises 0.03. The water-attributable share of detour excess rises very slightly
(34.5% → 36.6%) and the share of accepted examples that would survive W=∞ falls slightly
(85.6% → 83.0%) — both in the direction the task hoped for, both too small to matter.

**So the exchange rate is near zero in both columns: k opens no crossings and dilutes no
barrier effect.** Crossing audit at each k (cap 667 km, W=50, water-aware frame): the
tally is **21/26 at every k**, and no row changes verdict. Global components fall
58 → 55 → 53 → 52.

**The Great Belt example in the task framing does not survive inspection, and the way it
fails is instructive.** The claim was that "a 32.2 km hop exists well inside W but
neither city is among the other's 6 nearest". Reading the audit record: the 32.2 km
figure is the longest over-water piece of a **422 km great-circle edge, Hannover–Århus**.
It is not a short hop between the two shores of the Great Belt. At k=6 that edge is
indeed not a candidate, and at k=12 it becomes one — so the locality half of the claim is
correct. But opening it changes nothing: the Copenhagen–Århus path is
Copenhagen→Hamburg→Bremen→Århus at detour 4.72 at every k from 6 to 12, and it does not
route through Hannover because that route is longer. The actual reason the Great Belt has
no short crossing is that **there is no vocabulary node at the narrows on either side** —
the nearest is Kiel at 106 km on one shore and Århus at 103 km on the other. That is the
§19d "no node at the narrows" diagnosis, not a locality one, and no k fixes it.

**The claim that locality, cap and water are orthogonal is false, but not for the stated
reason.** They are not orthogonal because they are *nested*: `candidate_mask` applies
locality then the cap, and only surviving pairs are ever tested for water. The binding
rule is the cap (47.8% rejection), not locality (which the cap makes almost free to
loosen) and not water (which sees only what the other two leave).

### 20h · What this batch establishes

1. The 10 km dedup was deleting the near shore of narrow straits; it now refuses merges
   across more than 1 km of water. 564 such merges existed, 345 places are restored, 25
   of them clear 250k, and at 250k the change costs nothing measurable in acceptance,
   components or supervision. Bosphorus, Mersey, Johor and Øresund are all testable and
   all open. **Free, and done.**
2. **The gate is negative.** No legal (n, radius) cell puts the water-attributable share
   of disconnection above 50%; the maximum in the specified grid is 13.3%, the maximum at
   any n ≥ 20 is 29.8% (n=20, r=6000), and 50% first appears at n = 8, below the
   pipeline's own minimum. The corpus's 18.2% is beaten by a factor of 1.6 at the
   smallest legal n — so the regime is not inert — but nothing legal comes close to the
   threshold the gate was set at.
3. Co-draw probability is 3.3% at 0–25 km separation and nearly flat in distance. Any
   design requiring a specific short pair to co-occur is unavailable at any water budget.
4. The detour filter selects for sparsity: 85.6% of accepted examples still clear its
   threshold with water removed entirely.
5. The U-shaped dip is real but small (≈ −2.7 pp) and sits under a 71.5 pp flip rate that
   the draw alone produces. The administrative-unit hypothesis for it is refuted.
6. The cap, not k and not W, is the binding structural rule — 47.8% rejection against a
   9% candidate-edge gain from doubling k. A per-edge cap roughly doubles acceptance at
   matched mean cap, is more stable across resamples, and its best c depends on the
   subset size.

**Predictions in the task framing that came out wrong**, named as instructed:

* *"The prime suspect is now the sampling regime."* Half wrong. Within the specified
  grid, changing the sampling regime makes water matter *less*, monotonically in n, at
  every radius — every one of the sixteen cells is worse than the corpus's operating
  point. The direction that helps is *below* the grid: n fixed at 20 with a 6,000 km
  radius reaches 29.8%, against 18.2% for the corpus. So the regime does matter, but the
  grid was searching the wrong way along n, and even the best legal setting falls far
  short of 50% (§20c).
* *"If the cap rejects almost no k-NN candidate edges, k carries the whole structural
  burden."* The cap rejects 47.8% and k is the nearly-inert rule (§20f, §20g).
* *"The Great Belt failure was locality, not water."* The edge in question is a 422 km
  edge, k=12 admits it, and the path does not change; the narrows has no node within
  100 km of either shore (§20g).
* *"Lower thresholds add differently-shaped entities … those occupy different graph
  positions."* Administrative entries are not enriched among path-breaking nodes (§20e).
* *"524 water-crossing merges."* 564 (§20a).
* *"Üsküdar should re-enter at ~530k."* 524,452 — correct in substance (§20a).

### 20i · Per-cell tables

The summary tables in §20b–f compress these. Regenerate with
`python3 scripts/report_addendum.py`; the raw values are in `runs/aug19/t10_cells.json`,
`t10x_cells.json`, `t10b_cells.json` and `caplocal/`.

### Co-draw probability, full curve, every cell

P(both drawn | both eligible and both in the window), by separation band.

| cell | 0–25 | 25–50 | 50–100 | 100–200 | 200–400 | 400–800 | 800–1600 | 1600–3200 | 3200+ |
|---|---|---|---|---|---|---|---|---|---|
| corpus regime | 3.33% | 2.73% | 2.27% | 2.01% | 1.94% | 1.76% | 1.53% | 1.32% | 0.69% |
| n60_r500 | 93.47% | 88.80% | 86.98% | 84.63% | 83.12% | 80.21% | 78.34% | – | – |
| n60_r1500 | 21.77% | 16.54% | 13.59% | 12.32% | 11.85% | 10.65% | 9.72% | 10.02% | – |
| n60_r3000 | 7.16% | 5.96% | 4.81% | 4.15% | 4.08% | 3.70% | 3.27% | 3.65% | 3.12% |
| n60_r6000 | 2.67% | 2.19% | 1.87% | 1.56% | 1.50% | 1.38% | 1.16% | 1.27% | 1.06% |
| n120_r500 | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | – | – |
| n120_r1500 | 49.89% | 42.08% | 37.77% | 35.64% | 34.41% | 31.76% | 30.13% | 30.80% | – |
| n120_r3000 | 26.79% | 22.30% | 18.33% | 15.91% | 15.63% | 14.19% | 12.64% | 14.12% | 12.27% |
| n120_r6000 | 10.34% | 8.44% | 7.01% | 6.00% | 5.83% | 5.37% | 4.55% | 5.02% | 4.21% |
| n250_r500 | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | – | – |
| n250_r1500 | 86.15% | 82.40% | 79.08% | 78.70% | 77.37% | 75.32% | 74.63% | 75.51% | – |
| n250_r3000 | 56.26% | 50.10% | 45.83% | 43.74% | 43.05% | 41.04% | 39.22% | 41.93% | 39.95% |
| n250_r6000 | 41.47% | 34.05% | 27.98% | 24.55% | 24.21% | 22.26% | 18.98% | 21.07% | 18.03% |
| n500_r500 | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | – | – |
| n500_r1500 | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | – |
| n500_r3000 | 91.79% | 90.04% | 88.98% | 89.31% | 88.98% | 88.26% | 87.71% | 88.82% | 87.52% |
| n500_r6000 | 64.82% | 56.79% | 50.75% | 47.24% | 46.56% | 44.26% | 40.55% | 43.18% | 41.27% |
| n40_r1500 | 10.98% | 8.19% | 6.49% | 5.86% | 5.62% | 5.02% | 4.55% | 4.66% | – |
| n40_r3000 | 3.13% | 2.60% | 2.12% | 1.82% | 1.79% | 1.61% | 1.43% | 1.60% | 1.37% |
| n40_r6000 | 1.19% | 0.97% | 0.82% | 0.68% | 0.65% | 0.60% | 0.51% | 0.56% | 0.46% |
| n30_r1500 | 6.35% | 4.70% | 3.68% | 3.34% | 3.20% | 2.86% | 2.59% | 2.64% | – |
| n30_r3000 | 1.75% | 1.45% | 1.18% | 1.02% | 1.00% | 0.90% | 0.80% | 0.89% | 0.76% |
| n30_r6000 | 0.67% | 0.53% | 0.46% | 0.38% | 0.36% | 0.33% | 0.28% | 0.31% | 0.26% |
| n20_r1500 | 2.86% | 2.09% | 1.64% | 1.49% | 1.42% | 1.27% | 1.15% | 1.16% | – |
| n20_r3000 | 0.75% | 0.64% | 0.51% | 0.44% | 0.43% | 0.39% | 0.35% | 0.39% | 0.33% |
| n20_r6000 | 0.30% | 0.23% | 0.21% | 0.17% | 0.16% | 0.15% | 0.12% | 0.14% | 0.11% |
| n16_r3000 | 0.54% | 0.40% | 0.36% | 0.29% | 0.28% | 0.26% | 0.22% | 0.25% | 0.21% |
| n16_r6000 | 0.20% | 0.15% | 0.14% | 0.11% | 0.10% | 0.09% | 0.08% | 0.09% | 0.07% |
| n12_r3000 | 0.30% | 0.22% | 0.20% | 0.16% | 0.15% | 0.14% | 0.12% | 0.14% | 0.12% |
| n12_r6000 | 0.11% | 0.08% | 0.07% | 0.06% | 0.06% | 0.05% | 0.04% | 0.05% | 0.04% |
| n8_r3000 | 0.13% | 0.09% | 0.08% | 0.07% | 0.07% | 0.06% | 0.05% | 0.06% | 0.05% |
| n8_r6000 | 0.04% | 0.04% | 0.03% | 0.03% | 0.02% | 0.02% | 0.02% | 0.02% | 0.02% |

### Labelled-pair coverage by distance band, every cell

Reachable / drawn source–target pairs, over accepted examples.

| cell | 0–25 | 25–50 | 50–100 | 100–200 | 200–400 | 400–800 | 800–1600 | 1600–3200 | 3200+ |
|---|---|---|---|---|---|---|---|---|---|
| corpus regime | 100.0% | 100.0% | 99.9% | 99.9% | 98.4% | 92.1% | 76.9% | 51.5% | 33.2% |
| n60_r500 | 100.0% | 100.0% | 99.8% | 98.0% | 91.3% | 83.1% | 74.4% | – | – |
| n60_r1500 | 100.0% | 100.0% | 100.0% | 99.8% | 97.0% | 87.0% | 68.0% | 42.6% | – |
| n60_r3000 | 100.0% | 100.0% | 99.9% | 99.9% | 98.4% | 92.4% | 77.6% | 44.6% | 17.7% |
| n60_r6000 | 100.0% | 100.0% | 100.0% | 100.0% | 98.0% | 95.8% | 87.3% | 67.8% | 36.4% |
| n120_r500 | 100.0% | 100.0% | 99.9% | 98.2% | 92.3% | 85.9% | 79.0% | – | – |
| n120_r1500 | 100.0% | 100.0% | 100.0% | 99.8% | 95.7% | 86.1% | 67.2% | 42.5% | – |
| n120_r3000 | 100.0% | 100.0% | 99.9% | 99.9% | 97.8% | 89.7% | 74.6% | 41.3% | 11.3% |
| n120_r6000 | 100.0% | 100.0% | 99.2% | 100.0% | 98.0% | 93.9% | 85.0% | 64.9% | 30.6% |
| n250_r500 | 100.0% | 100.0% | 99.9% | 98.2% | 92.3% | 85.9% | 79.0% | – | – |
| n250_r1500 | 100.0% | 100.0% | 100.0% | 99.6% | 95.4% | 86.5% | 68.3% | 39.7% | – |
| n250_r3000 | 100.0% | 100.0% | 100.0% | 99.8% | 96.3% | 87.3% | 73.4% | 43.2% | 13.4% |
| n250_r6000 | 100.0% | 100.0% | 100.0% | 100.0% | 98.8% | 92.1% | 82.0% | 62.3% | 20.9% |
| n500_r500 | 100.0% | 100.0% | 99.9% | 98.2% | 92.3% | 85.9% | 79.0% | – | – |
| n500_r1500 | 100.0% | 100.0% | 100.0% | 99.4% | 95.9% | 89.5% | 77.7% | 52.6% | – |
| n500_r3000 | 100.0% | 100.0% | 100.0% | 99.3% | 95.1% | 86.3% | 70.4% | 31.1% | 1.7% |
| n500_r6000 | 100.0% | 100.0% | 100.0% | 100.0% | 80.8% | 84.6% | 62.5% | 71.5% | 0.0% |
| n40_r1500 | 100.0% | 100.0% | 99.9% | 99.8% | 97.6% | 88.8% | 70.3% | 44.0% | – |
| n40_r3000 | 100.0% | 100.0% | 99.8% | 99.8% | 98.4% | 93.9% | 80.3% | 49.1% | 22.6% |
| n40_r6000 | 100.0% | 100.0% | 100.0% | 99.7% | 98.5% | 96.3% | 89.1% | 71.0% | 40.1% |
| n30_r1500 | 100.0% | 100.0% | 99.9% | 99.8% | 97.8% | 90.1% | 72.6% | 48.4% | – |
| n30_r3000 | 100.0% | 100.0% | 100.0% | 99.8% | 98.8% | 94.8% | 82.4% | 53.1% | 28.3% |
| n30_r6000 | 100.0% | 100.0% | 100.0% | 100.0% | 98.6% | 96.1% | 90.1% | 73.7% | 43.2% |
| n20_r1500 | 100.0% | 100.0% | 99.7% | 99.8% | 98.0% | 92.0% | 77.0% | 56.2% | – |
| n20_r3000 | 100.0% | 100.0% | 99.9% | 99.8% | 98.4% | 95.1% | 85.6% | 61.9% | 38.7% |
| n20_r6000 | 100.0% | 100.0% | 100.0% | 99.8% | 98.8% | 95.7% | 90.2% | 77.2% | 48.7% |
| n16_r3000 | 100.0% | 100.0% | 99.7% | 99.8% | 98.5% | 95.5% | 87.0% | 66.3% | 45.3% |
| n16_r6000 | 100.0% | 100.0% | 100.0% | 99.7% | 98.3% | 95.8% | 90.7% | 79.4% | 51.1% |
| n12_r3000 | 100.0% | 100.0% | 100.0% | 99.9% | 98.1% | 95.3% | 88.6% | 71.5% | 52.6% |
| n12_r6000 | 100.0% | 100.0% | 100.0% | 100.0% | 99.0% | 96.0% | 90.1% | 81.0% | 54.0% |
| n8_r3000 | 100.0% | 100.0% | 99.7% | 99.8% | 98.6% | 95.5% | 89.9% | 77.8% | 62.7% |
| n8_r6000 | 100.0% | 100.0% | 99.1% | 100.0% | 99.1% | 96.7% | 91.0% | 83.5% | 59.6% |

### Detour distribution, W = 50 and W = ∞ on identical draws

Share of labelled destinations in each detour-ratio bin. `W50` is the corpus rule; `W∞` is the same subsets with water removed.

| cell | rule | 1.0–1.05 | 1.05–1.1 | 1.1–1.2 | 1.2–1.3 | 1.3–1.5 | 1.5–2 | 2–3 | 3–5 | 5+ |
|---|---|---|---|---|---|---|---|---|---|---|
| corpus regime | W50 | 54.8% | 9.7% | 12.1% | 7.1% | 7.3% | 6.0% | 2.4% | 0.6% | 0.1% |
| corpus regime | W∞ | 60.8% | 10.5% | 12.0% | 6.2% | 5.6% | 3.6% | 1.1% | 0.2% | 0.0% |
| n60_r500 | W50 | 47.2% | 14.8% | 16.4% | 7.9% | 6.9% | 4.9% | 1.6% | 0.3% | 0.0% |
| n60_r500 | W∞ | 48.6% | 14.9% | 16.1% | 7.6% | 6.5% | 4.5% | 1.4% | 0.3% | 0.0% |
| n60_r1500 | W50 | 42.0% | 12.7% | 16.3% | 9.5% | 9.3% | 6.8% | 2.6% | 0.7% | 0.1% |
| n60_r1500 | W∞ | 44.9% | 13.5% | 16.6% | 9.0% | 8.2% | 5.5% | 1.9% | 0.4% | 0.0% |
| n60_r3000 | W50 | 46.2% | 11.0% | 14.5% | 8.6% | 8.9% | 7.2% | 2.8% | 0.6% | 0.1% |
| n60_r3000 | W∞ | 50.3% | 12.1% | 15.0% | 8.0% | 7.4% | 5.1% | 1.7% | 0.3% | 0.0% |
| n60_r6000 | W50 | 55.4% | 9.5% | 12.0% | 6.9% | 7.3% | 5.9% | 2.3% | 0.6% | 0.1% |
| n60_r6000 | W∞ | 62.2% | 10.6% | 12.0% | 6.0% | 5.1% | 3.1% | 0.8% | 0.1% | 0.0% |
| n120_r500 | W50 | 45.3% | 16.3% | 17.8% | 8.0% | 6.8% | 4.3% | 1.3% | 0.2% | 0.0% |
| n120_r500 | W∞ | 46.6% | 16.3% | 17.9% | 7.8% | 6.1% | 3.9% | 1.1% | 0.2% | 0.0% |
| n120_r1500 | W50 | 32.4% | 14.4% | 19.3% | 10.7% | 10.6% | 8.3% | 3.2% | 0.9% | 0.1% |
| n120_r1500 | W∞ | 34.6% | 15.1% | 19.5% | 10.4% | 9.7% | 7.3% | 2.7% | 0.7% | 0.1% |
| n120_r3000 | W50 | 35.7% | 12.8% | 17.7% | 10.5% | 10.7% | 8.5% | 3.2% | 0.8% | 0.1% |
| n120_r3000 | W∞ | 38.1% | 13.9% | 18.3% | 10.0% | 9.5% | 7.0% | 2.5% | 0.6% | 0.1% |
| n120_r6000 | W50 | 44.9% | 11.5% | 15.1% | 8.8% | 9.1% | 7.2% | 2.8% | 0.6% | 0.1% |
| n120_r6000 | W∞ | 48.9% | 12.5% | 15.4% | 8.3% | 7.6% | 5.1% | 1.7% | 0.3% | 0.0% |
| n250_r500 | W50 | 45.3% | 16.3% | 17.8% | 8.0% | 6.8% | 4.3% | 1.3% | 0.2% | 0.0% |
| n250_r500 | W∞ | 46.6% | 16.3% | 17.9% | 7.8% | 6.1% | 3.9% | 1.1% | 0.2% | 0.0% |
| n250_r1500 | W50 | 25.1% | 15.0% | 21.9% | 11.6% | 11.4% | 9.5% | 4.1% | 1.2% | 0.2% |
| n250_r1500 | W∞ | 26.8% | 15.9% | 22.2% | 11.2% | 10.7% | 8.6% | 3.5% | 0.9% | 0.2% |
| n250_r3000 | W50 | 25.7% | 14.5% | 21.2% | 12.0% | 12.0% | 9.6% | 3.9% | 1.0% | 0.2% |
| n250_r3000 | W∞ | 27.3% | 15.5% | 22.2% | 11.7% | 11.0% | 8.2% | 3.1% | 0.8% | 0.1% |
| n250_r6000 | W50 | 34.6% | 13.0% | 18.1% | 10.6% | 10.8% | 8.5% | 3.4% | 0.9% | 0.1% |
| n250_r6000 | W∞ | 36.8% | 13.8% | 18.7% | 10.3% | 9.7% | 7.2% | 2.7% | 0.7% | 0.1% |
| n500_r500 | W50 | 45.3% | 16.3% | 17.8% | 8.0% | 6.8% | 4.3% | 1.3% | 0.2% | 0.0% |
| n500_r500 | W∞ | 46.6% | 16.3% | 17.9% | 7.8% | 6.1% | 3.9% | 1.1% | 0.2% | 0.0% |
| n500_r1500 | W50 | 20.9% | 15.4% | 22.1% | 11.4% | 12.7% | 10.7% | 5.3% | 1.3% | 0.2% |
| n500_r1500 | W∞ | 22.2% | 16.0% | 22.7% | 11.2% | 11.7% | 10.0% | 4.9% | 1.2% | 0.1% |
| n500_r3000 | W50 | 20.3% | 15.3% | 24.1% | 12.5% | 12.6% | 9.9% | 4.1% | 1.0% | 0.1% |
| n500_r3000 | W∞ | 21.7% | 15.8% | 24.8% | 12.0% | 11.7% | 9.2% | 3.9% | 0.9% | 0.1% |
| n500_r6000 | W50 | 25.5% | 14.7% | 21.7% | 12.2% | 11.8% | 9.3% | 3.7% | 1.0% | 0.2% |
| n500_r6000 | W∞ | 27.0% | 15.4% | 22.2% | 11.9% | 11.1% | 8.4% | 3.1% | 0.8% | 0.1% |
| n40_r1500 | W50 | 49.2% | 11.4% | 14.1% | 8.1% | 7.9% | 6.2% | 2.4% | 0.6% | 0.1% |
| n40_r1500 | W∞ | 52.8% | 12.0% | 14.2% | 7.6% | 6.7% | 4.8% | 1.6% | 0.3% | 0.0% |
| n40_r3000 | W50 | 52.4% | 10.2% | 12.8% | 7.5% | 7.7% | 6.3% | 2.4% | 0.6% | 0.1% |
| n40_r3000 | W∞ | 58.1% | 11.3% | 13.0% | 6.6% | 5.9% | 3.8% | 1.1% | 0.2% | 0.0% |
| n40_r6000 | W50 | 60.3% | 8.1% | 10.2% | 6.1% | 6.6% | 5.5% | 2.3% | 0.7% | 0.2% |
| n40_r6000 | W∞ | 68.7% | 9.1% | 10.0% | 4.9% | 4.2% | 2.4% | 0.6% | 0.1% | 0.0% |
| n30_r1500 | W50 | 54.7% | 10.5% | 12.4% | 7.1% | 7.0% | 5.5% | 2.1% | 0.5% | 0.1% |
| n30_r1500 | W∞ | 58.8% | 11.0% | 12.4% | 6.5% | 5.8% | 3.9% | 1.3% | 0.2% | 0.0% |
| n30_r3000 | W50 | 57.4% | 9.2% | 11.2% | 6.6% | 6.9% | 5.8% | 2.2% | 0.6% | 0.1% |
| n30_r3000 | W∞ | 64.4% | 10.2% | 11.0% | 5.5% | 4.9% | 3.1% | 0.8% | 0.1% | 0.0% |
| n30_r6000 | W50 | 62.7% | 7.4% | 9.2% | 5.6% | 6.1% | 5.5% | 2.5% | 0.8% | 0.2% |
| n30_r6000 | W∞ | 72.7% | 8.2% | 8.7% | 4.3% | 3.7% | 2.0% | 0.4% | 0.0% | 0.0% |
| n20_r1500 | W50 | 62.6% | 8.8% | 10.1% | 5.7% | 5.8% | 4.7% | 1.8% | 0.5% | 0.1% |
| n20_r1500 | W∞ | 68.1% | 9.2% | 9.7% | 4.9% | 4.3% | 2.8% | 0.8% | 0.1% | 0.0% |
| n20_r3000 | W50 | 64.0% | 7.7% | 9.0% | 5.3% | 5.8% | 5.1% | 2.2% | 0.7% | 0.2% |
| n20_r3000 | W∞ | 72.8% | 8.4% | 8.5% | 4.2% | 3.5% | 2.1% | 0.5% | 0.0% | 0.0% |
| n20_r6000 | W50 | 66.1% | 6.2% | 7.9% | 4.9% | 5.6% | 5.3% | 2.7% | 1.0% | 0.3% |
| n20_r6000 | W∞ | 77.9% | 6.7% | 7.1% | 3.4% | 2.9% | 1.6% | 0.3% | 0.0% | 0.0% |
| n16_r3000 | W50 | 67.5% | 6.6% | 7.9% | 4.7% | 5.2% | 4.8% | 2.3% | 0.8% | 0.2% |
| n16_r3000 | W∞ | 77.6% | 7.0% | 7.1% | 3.4% | 2.9% | 1.6% | 0.4% | 0.0% | 0.0% |
| n16_r6000 | W50 | 68.4% | 5.6% | 7.3% | 4.5% | 5.1% | 5.1% | 2.6% | 1.0% | 0.4% |
| n16_r6000 | W∞ | 81.1% | 5.9% | 6.2% | 2.9% | 2.4% | 1.2% | 0.2% | 0.0% | 0.0% |
| n12_r3000 | W50 | 71.8% | 5.5% | 6.5% | 3.9% | 4.4% | 4.4% | 2.4% | 0.9% | 0.3% |
| n12_r3000 | W∞ | 83.1% | 5.6% | 5.4% | 2.5% | 2.1% | 1.1% | 0.2% | 0.0% | 0.0% |
| n12_r6000 | W50 | 71.8% | 4.9% | 6.2% | 3.9% | 4.4% | 4.6% | 2.6% | 1.2% | 0.4% |
| n12_r6000 | W∞ | 85.4% | 4.7% | 4.8% | 2.3% | 1.8% | 0.9% | 0.1% | 0.0% | 0.0% |
| n8_r3000 | W50 | 77.4% | 3.9% | 4.6% | 2.8% | 3.5% | 3.8% | 2.4% | 1.1% | 0.4% |
| n8_r3000 | W∞ | 89.7% | 3.5% | 3.4% | 1.5% | 1.3% | 0.6% | 0.1% | 0.0% | 0.0% |
| n8_r6000 | W50 | 77.3% | 3.4% | 4.5% | 2.8% | 3.4% | 3.9% | 2.7% | 1.3% | 0.6% |
| n8_r6000 | W∞ | 91.3% | 2.9% | 3.0% | 1.4% | 1.0% | 0.4% | 0.0% | 0.0% | 0.0% |

### Task 16 — coverage by band and longest hop, per cap arm


**n∈[20,50], r∈[1500,6000]** — arms within 15% of the current arm's realized cap, plus the current arm.

| arm | cap km | longest hop | p95 hop | 0–25 | 25–50 | 50–100 | 100–200 | 200–400 | 400–800 | 800–1600 | 1600–3200 | 3200+ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| winmed_a11 | 745 | 2030 | 663 | 100.0% | 100.0% | 99.7% | 99.9% | 98.5% | 94.5% | 84.5% | 65.7% | 37.9% |
| abs_700 | 700 | 700 | 640 | 100.0% | 100.0% | 99.7% | 99.9% | 98.5% | 95.1% | 84.5% | 56.9% | 11.7% |
| c1_max_a2 | 831 | 5674 | 1330 | 100.0% | 99.2% | 99.9% | 99.7% | 96.6% | 92.6% | 84.0% | 69.8% | 54.5% |
| c2_arith_a2 | 780 | 4466 | 1156 | 100.0% | 98.1% | 99.5% | 98.9% | 95.6% | 91.4% | 82.7% | 66.9% | 52.3% |
| c2_max_a1.5 | 764 | 5674 | 1262 | 100.0% | 98.3% | 99.3% | 99.2% | 96.3% | 90.9% | 82.0% | 66.9% | 51.2% |
| c1_arith_a2.5 | 751 | 4944 | 1222 | 100.0% | 99.0% | 99.2% | 98.7% | 95.1% | 89.9% | 81.5% | 66.0% | 50.7% |
| c4_arith_a1.5 | 811 | 4466 | 1054 | 100.0% | 97.6% | 99.7% | 99.2% | 95.5% | 91.3% | 81.7% | 65.1% | 49.7% |
| c4_min_a2 | 834 | 4944 | 1083 | 100.0% | 100.0% | 99.4% | 98.9% | 94.3% | 90.4% | 80.8% | 64.8% | 50.7% |
| c1_geo_a3 | 779 | 4944 | 1192 | 100.0% | 98.7% | 97.6% | 97.6% | 93.2% | 88.3% | 79.7% | 65.7% | 52.3% |
| c2_min_a3 | 811 | 4944 | 1132 | 100.0% | 98.4% | 98.7% | 98.5% | 93.0% | 88.4% | 79.9% | 64.5% | 50.9% |
| c4_geo_a1.5 | 772 | 4466 | 1008 | 100.0% | 98.3% | 98.8% | 98.9% | 94.8% | 90.2% | 79.4% | 61.3% | 46.1% |
| c6_min_a1.5 | 817 | 4466 | 1020 | 100.0% | 100.0% | 99.8% | 99.6% | 96.0% | 90.3% | 79.6% | 61.4% | 45.8% |
| c2_geo_a2 | 713 | 4466 | 1044 | 100.0% | 96.8% | 99.3% | 98.7% | 93.3% | 88.3% | 78.2% | 61.1% | 47.5% |
| c6_max_a1 | 799 | 4297 | 1049 | 100.0% | 97.3% | 99.8% | 98.9% | 95.1% | 88.5% | 75.8% | 58.6% | 42.9% |

**n=250, r=3000** — arms within 15% of the current arm's realized cap, plus the current arm.

| arm | cap km | longest hop | p95 hop | 0–25 | 25–50 | 50–100 | 100–200 | 200–400 | 400–800 | 800–1600 | 1600–3200 | 3200+ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| c3_max_a1.5 | 271 | 2254 | 458 | 100.0% | 100.0% | 99.9% | 98.8% | 97.3% | 92.8% | 86.1% | 71.4% | 61.0% |
| c3_geo_a2 | 277 | 1947 | 412 | 100.0% | 100.0% | 99.7% | 99.2% | 95.8% | 91.6% | 84.0% | 68.0% | 57.6% |
| c1_max_a2 | 267 | 2254 | 456 | 100.0% | 100.0% | 99.7% | 98.1% | 96.3% | 91.5% | 83.4% | 66.6% | 53.8% |
| c2_arith_a2 | 250 | 1947 | 403 | 100.0% | 100.0% | 100.0% | 98.3% | 95.8% | 90.8% | 82.6% | 64.7% | 51.4% |
| c1_geo_a3 | 271 | 2114 | 422 | 100.0% | 100.0% | 99.0% | 97.3% | 94.1% | 89.6% | 80.7% | 63.5% | 51.6% |
| c1_arith_a2.5 | 252 | 2114 | 422 | 100.0% | 100.0% | 99.6% | 97.6% | 95.0% | 90.2% | 80.9% | 63.3% | 50.2% |
| c8_max_a1 | 266 | 1932 | 393 | 100.0% | 100.0% | 99.9% | 98.9% | 96.3% | 91.0% | 82.0% | 62.3% | 47.5% |
| c3_min_a2.5 | 280 | 1947 | 406 | 100.0% | 100.0% | 99.6% | 99.2% | 95.0% | 90.1% | 80.7% | 61.9% | 49.1% |
| c2_max_a1.5 | 238 | 2140 | 433 | 100.0% | 100.0% | 100.0% | 97.7% | 94.6% | 89.8% | 80.2% | 61.7% | 48.8% |
| c2_min_a3 | 275 | 1988 | 407 | 100.0% | 100.0% | 97.8% | 97.8% | 93.6% | 88.5% | 79.3% | 60.7% | 49.6% |
| c4_arith_a1.5 | 248 | 1947 | 373 | 100.0% | 100.0% | 99.6% | 97.5% | 94.5% | 89.8% | 79.9% | 59.9% | 43.3% |
| c2_geo_a2 | 233 | 1947 | 378 | 100.0% | 99.6% | 99.3% | 97.8% | 93.5% | 87.8% | 77.6% | 57.0% | 43.7% |
| c4_min_a2 | 261 | 1947 | 389 | 100.0% | 99.5% | 99.0% | 99.1% | 94.2% | 89.1% | 78.1% | 56.6% | 41.7% |
| c1_min_a4 | 272 | 2156 | 414 | 97.4% | 99.1% | 98.0% | 95.3% | 91.0% | 85.2% | 75.4% | 57.0% | 46.0% |

### 20j · Code written for this pass

| file | what it does |
|---|---|
| `src/swm/dedup.py` | water-aware greedy dedup; `merge_candidates` reconstructs what the dry pass did |
| `src/swm/wetmatrix.py` | dense water matrix with an on-demand tail for pairs beyond the precompute limit |
| `scripts/dedup_water_build.py` | water for all 72,492 within-10 km pairs, with an exact coast-distance prefilter |
| `scripts/dedup_water_frames.py` | runs the new greedy, writes the four vocabularies, emits the restoration report |
| `scripts/extend_geo_caches.py` | extends coast-distance and landmass arrays to the restored ids |
| `scripts/wetmat.py` | per-vocabulary dense `wet_max` matrix, reusing and refilling the sqlite cache |
| `scripts/sweep_nr.py` | Tasks 10, 10a, 13, 15 — paired W=50/W=∞ cells with co-draw and detour decomposition |
| `scripts/cap_local.py` | Task 16 — inertness check, 166 cap arms, within-window spread |
| `scripts/flip_analysis.py` | Task 12 — paired vocabulary flips, with the same-vocabulary null |
| `scripts/admin_flag.py` | recomputes the §19a administrative-population flag for any vocabulary |
| `scripts/report_sweep_nr.py`, `report_cap_local.py`, `report_flip.py` | reporting |
| `scripts/report_capmode.py` | §21 — collects every cap arm and compares at matched realized cap |
| `scripts/report_addendum.py` | the per-cell tables of §20i — co-draw curves, coverage by band, detour distributions |
| `scripts/plot_aug19.py` | the two figures: the gate surface, and cap arms against realized cap |
| `scripts/crossing_audit.py` | patched: extended-frame ids, margins in km, Üsküdar/İzmir/Mersey/Messina fixes |

**Defect found and fixed this pass:** `dedup_within_km` was blind to water (§20a). **Two
defects found in the audit list itself:** the Bosphorus row named a place that is not in
the dump under any spelling, and the Aegean row's "city absent" was a Turkish
dotted-I encoding artefact. Both had been reported as geographic results.

---

## §21 — Task 10 under a per-edge cap: the gate verdict is overturned, but not by the per-edge cap  [CORPUS DESIGN]

§20c returned a negative gate on the sampling regime alone. That verdict was provisional,
and it does not survive. **The water-attributable share of disconnection can be driven
from 18.2% to 88.1% at legal n**, with acceptance rising 19.7% → 72.5%, longest hop
*falling* 3,192 → 2,107 km, and the detour distribution getting richer rather than
flatter.

But the lever is not the one this round set out to test. **It is the length cap's
generosity, not its definition and not the sampling regime.** The per-edge cap on the
drawn subset does not cut the cap–n coupling at all; the window-referenced per-edge cap
does cut it completely, but at matched hop length it beats a simply-loosened
subset-median cap in only 4 of 15 comparisons.

Water rule throughout: **`wet_max`**, the longest single over-water crossing, never the
cumulative sum. Verified at the matrix level (Copenhagen–Malmö = 21.67 km) and by
`EdgeRules.water_rule="max"` in every arm.

**New input, pinned:** the water matrix for the 250k water-aware vocabulary is now
*complete* — all 2,239,786 pairs carry an exact `wet_max`, not just those within 3,000 km
(`runs/aug19/wetmat_pop250k_wd_full.npz`; 1,853,151 pairs computed this pass in 60.8 min
over 38 workers and merged back into `wet_50m.sqlite`). This matters: at n=20 with a
10,000 km window the realized cap reaches 2,615 km and candidate edges run past 8,000 km,
so the previous 3,000 km precompute would have leaned on the lazy fallback for a large
fraction of the grid.

### 21a · What was added

`scripts/sweep_nr.py` gains `--cap-mode`:

| mode | cap on edge (i,j) | s from |
|---|---|---|
| `median` | `α × median NN(subset)` — one scalar per subset (current) | — |
| `local` | `α × f(s_i, s_j)` | the c nearest **drawn** neighbours |
| `winlocal` | `α × f(s_i, s_j)` | the c nearest neighbours **in the window pool** |

`winlocal` is the synthesis §19i's window-level reference and §20f's per-edge statistic
never had: deterministic given (centre, radius), so it cannot move with n.

**α calibrated to a common realized cap** of 731 km — the current arm's value at the
corpus regime, measured over 6,000 windows. Since α enters linearly, one pass fixes it:
`local` c=4 f=max → **α = 1.100**; `winlocal` c=4 f=max → **α = 3.801**.

Realized cap is now reported as the mean over the k-NN locality edges the cap
adjudicates, together with its **within-subset spread** (p95/p5) — which turns out to be
the reason the whole comparison had to be redone.

### 21b · Experiment A — the per-edge cap on the drawn subset does *not* cut the coupling

The premise was that the n-collapse came from the subset-median cap tightening as n rose,
and that a per-edge cap removes that mechanism. **It does not.** s is still computed on
the drawn subset, so it still tracks n almost exactly:

| radius | arm | cap at n=8 | at n=20 | at n=60 | at n=250 | at n=500 | swing |
|---|---|---|---|---|---|---|---|
| 3000 km | median α=3 | 1,734 km | 942 | 482 | 244 | 182 | **9.5×** |
| 3000 km | **local** c4 max | 1,803 km | 969 | 487 | 232 | 192 | **9.4×** |
| 3000 km | **winlocal** c4 max | 747 km | 728 | 718 | 679 | 665 | **1.12×** |

`local` tracks `median` to within a few percent at every one of 30 cells. The treadmill
is intact.

It does, however, raise the water share at matched *mean* cap — 72,000 attempts/cell:

| cell | median α=3 | local c4 max | cap (med / loc) |
|---|---|---|---|
| n=8 r=3000 | 47.8% | **73.0%** | 1,734 / 1,803 km |
| n=20 r=3000 | 28.1% | **46.7%** | 942 / 969 |
| n=20 r=6000 | 29.8% | **47.6%** | 1,627 / 1,697 |
| n=60 r=3000 | 13.3% | **23.8%** | 482 / 487 |
| n=500 r=3000 | 12.6% | **18.7%** | 182 / 192 |

At n=20, the legal minimum, `local` reaches **47.6%** against 29.8% — a large move, still
short of the gate. §21f shows this apparent advantage does not survive matching on hop
length.

### 21c · Experiment B — the frontier saturates in radius at ~4,000 km

n ∈ {20,25,30,40} × radius ∈ {4,000, 6,000, 8,000, 10,000} km, both cap definitions:

| n | 4,000 | 6,000 | 8,000 | 10,000 | acceptance at 4,000 → 10,000 |
|---|---|---|---|---|---|
| 20, local | **47.9%** | 47.6% | 44.9% | 45.7% | 21.7% → 4.6% |
| 20, median | 29.1% | 29.8% | 28.3% | 29.2% | 17.1% → 8.3% |
| 40, local | 31.4% | 30.6% | 26.5% | 25.2% | 15.5% → 2.4% |

**Radius buys nothing past 4,000 km and costs 4–5× in acceptance.** The frontier is in n,
not radius. Labelled-pair coverage by band is nearly invariant to radius (100% inside
200 km, ~95% at 400–800, ~85% at 800–1,600, ~46% beyond 3,200) — what changes is how many
examples survive at all.

Absolute long-range supervision makes the point sharply. Labelled pairs beyond 3,200 km
per 1,000 CPU-seconds, n=20 under the per-edge cap: **57,884 at r=4,000 falling to 26,945
at r=10,000.** Acceptance collapses faster than the long-pair fraction grows, so a wider
window returns *less* long-range supervision per unit compute, not more.

### 21d · Experiment C — `winlocal` cuts the coupling, and n reverses exactly as hypothesised

With the cap referenced to the window pool it is flat in n (1.12× over a 60× range of n),
and every quantity the original hypothesis predicted now behaves as predicted:

| cell | n=8 | n=20 | n=60 | n=120 | n=250 | n=500 |
|---|---|---|---|---|---|---|
| water share, r=1500 | 23.8% | 40.0% | 75.0% | **77.8%** | 74.3% | 75.9% |
| water share, r=3000 | 8.2% | 16.3% | 43.9% | 66.2% | **73.9%** | 72.0% |
| acceptance, r=3000 | 7.1% | 17.8% | 51.7% | 74.4% | 81.5% | **83.1%** |
| largest component, r=3000 | 0.388 | 0.437 | 0.652 | 0.783 | 0.833 | **0.847** |

**The direction of n is reversed relative to every earlier arm.** More cities now means
better connectivity, higher acceptance, and water as the dominant residual barrier. That
is the behaviour §20c could not find and the reason it could not find it.

The flip side: `winlocal` fails at small n in wide windows (n=8, r=6,000: 2.5% water,
1.05% acceptance), because a cap fixed by window density cannot span a subset far sparser
than the window.

### 21e · Experiment D — the cap-size control, and the metric's degeneracy

**This is the control that reframes everything.** A looser cap admits more edges, removes
sparsity-driven disconnection, and therefore raises the water-attributable share
*mechanically*. Sweeping α on the **existing** subset-median arm traces that curve:

| cell | α=3 | α=4.5 | α=6 | α=9 | α=12 | α=18 |
|---|---|---|---|---|---|---|
| n=20 r=3000, water share | 28.1% | 53.8% | 71.9% | 89.5% | 94.8% | **97.2%** |
| n=20 r=3000, realized cap | 942 km | 1,414 | 1,885 | 2,827 | 3,770 | **5,655 km** |
| n=250 r=3000, water share | 10.2% | 19.8% | 28.0% | 44.2% | 56.9% | **73.6%** |
| n=60 r=3000, water share | 13.3% | 32.7% | 50.7% | 76.3% | 85.0% | 89.4% |

**The gate metric is monotone in cap looseness and has no fixed point.** At α=18, n=20,
r=3,000 it reads 97.2% — because with a 5,655 km cap the length rule is inert and water
is the only rule left doing anything. That configuration passes the gate and is worthless:
it is §19j's percolation regime, and "water-attributable" is true there by construction.

`1 − (rejections at W=∞ ÷ rejections at W=50)` is therefore **not a yardstick that can be
maximised on its own.** It has to be read jointly with hop length and with Gate G2.

![Water share against realized cap by cap definition, and what the larger caps cost in hop length](runs/aug19/plots/capmode_water_share.png)

### 21f · The honest comparison — matched on p95 hop, not on mean cap

Mean realized cap is not comparable across these definitions. The subset-median cap has
within-subset spread **1.00 by construction**; `local` has 5–15 and `winlocal` 4–15. The
same mean admits a very different edge set. The comparable quantity is the hop
distribution the corpus actually contains.

Matching each per-edge cell to the subset-median α giving the nearest p95 hop, over 15
(n, radius) cells:

| arm | wins | ties | loses |
|---|---|---|---|
| `local` c4 max | 0 | 1 | **14** |
| `winlocal` c4 max | **4** | 2 | 8 |

`local` is strictly dominated: at matched hop length, raising α on the current cap is
better everywhere, and `local` additionally produces far longer extreme hops (maxhop
7,121 km at n=20/r=6,000 against 5,835 for the matched median arm).

`winlocal`'s four wins are all at **large n and small radius**:

| cell | winlocal | matched median | Δ |
|---|---|---|---|
| n=120 r=1500 | 77.8% @ p95 505 km | 69.7% @ 490 km (α=18) | **+8.1 pp** |
| n=250 r=1500 | 74.3% @ 459 km | 60.4% @ 441 km (α=18) | **+13.9 pp** |
| n=500 r=1500 | 75.9% @ 453 km | 61.8% @ 434 km (α=18) | **+14.1 pp** |
| n=500 r=3000 | 72.0% @ 489 km | 67.7% @ 471 km (α=18) | **+4.3 pp** |

Everywhere else — every cell at r=6,000, every cell at n ≤ 60 — the loosened
subset-median cap matches or beats it.

### 21g · The cap is redundant with locality at small radius

α=18 is already effectively no cap. Running a true uncapped arm (α = 10⁶) confirms it:

| config | water share | acceptance | p95 hop | longest hop | largest comp. |
|---|---|---|---|---|---|
| **current corpus** (n 20–50, r 1500–6000, α=3) | 18.2% | 19.65% | 682 km | 3,192 km | 0.468 |
| no cap, n=60, r=1500 | **88.1%** | 72.54% | 633 km | **2,107 km** | 0.867 |
| no cap, n=120, r=1500 | 80.1% | 78.41% | **509 km** | 1,980 km | 0.880 |
| no cap, n=250, r=3000 | 77.6% | **81.77%** | 574 km | 2,630 km | 0.835 |
| α=18, n=60, r=1500 | 84.6% | 72.61% | 616 km | 1,999 km | 0.864 |

**Removing the length cap entirely does not produce absurd hops, provided the window is
not huge** — because k=6 locality already bounds hop length. In a 1,500 km window with 56
drawn cities the sixth-nearest neighbour is simply not far away. The cap was doing real
work only in wide windows, and there it was fragmenting the graph rather than protecting
it.

`no cap, n=250, r=3000` dominates the current operating point on **every axis measured**:

| | current | no cap n=250 r=3000 | ratio |
|---|---|---|---|
| water-attributable share | 18.2% | 77.6% | 4.3× |
| acceptance | 19.65% | 81.77% | 4.2× |
| labelled pairs / accepted example | 23.3 | 183.5 | 7.9× |
| p95 hop | 682 km | 574 km | shorter |
| longest hop | 3,192 km | 2,630 km | shorter |
| labelled pairs 1.6–3.2k km, per 1k CPU-s | 135,573 | 3,290,473 | **24×** |
| labelled pairs > 3.2k km, per 1k CPU-s | 25,891 | 1,223,476 | **47×** |

Rejection bases are healthy (9,700–17,300 disconnection rejections per cell) and the three
independent blocks agree to within 0.5 pp on every headline.

### 21h · Gate G2 holds, and a dissociation appears

The obvious worry about a loose cap is that the graph approaches completeness and detours
collapse to 1.0, removing the phenomenon rather than simplifying it. **They do not — they
get richer:**

| config | detour p50 | p90 | mass in 1.0–1.05 |
|---|---|---|---|
| current corpus | 1.77 | 3.20 | 54.8% |
| no cap, n=120, r=1500 | 1.85 | 3.87 | 32.0% |
| no cap, n=250, r=3000 | **2.30** | **4.90** | **18.7%** |

But §20d's finding survives the change of regime, and sharpens into a dissociation:

| config | detour excess: water-caused | sparsity-caused | accepted still ≥ 1.3 at W=∞ |
|---|---|---|---|
| current corpus | 34.5% | 65.5% | 85.6% |
| no cap, n=250, r=3000 | 27.2% | **72.8%** | **98.8%** |

**Disconnection becomes water-dominated while routing stays sparsity-dominated.** Those
are different claims about different quantities and both are true simultaneously: with a
loose cap the graph is well connected except where water blocks it, so what disconnection
remains *is* water — but the routes are still long mostly because the point set is sparse.
The detour filter remains uninformative about barriers, and §20d's recommendation to
rewrite its justification stands unchanged.

### 21i · Revised verdict

1. **The §20c gate verdict is overturned.** Configurations with a water-attributable share
   far above 50% exist at legal n, with better acceptance, shorter hops and richer detours
   than the current corpus.
2. **The per-edge cap is not what does it.** `local` is dominated everywhere by loosening
   α on the existing cap. `winlocal` genuinely cuts the cap–n coupling (1.12× against
   9.4×) and wins at large n with a small radius, but by 4–14 pp, not by the bulk of the
   effect.
3. **The lever is cap generosity together with a narrower window.** At r ≤ 3,000 km the
   cap is largely redundant with k=6 locality, and removing it costs nothing in hop
   length.
4. **The gate metric cannot be maximised alone.** It rises monotonically with cap
   looseness to 97.2% in a regime with a 5,655 km cap that no one would ship. Any future
   use of it must be paired with a hop-length constraint and Gate G2.
5. **Still selected: nothing.** This is a table, not a decision.

**Predictions in the task framing, scored:**

| prediction | outcome |
|---|---|
| "With a per-edge cap the n-collapse mechanism is gone." | **Wrong for `local`** — the cap still swings 9.4× across n, indistinguishable from the current arm. |
| "Even under a per-edge cap the statistic still moves with n; a window-referenced s decouples it." | **Right, and quantitatively so** — 9.4× → 1.12×. |
| "n may now behave the way the original hypothesis assumed." | **Right under `winlocal`** — water share, acceptance and largest-component share all rise with n, reversing every earlier arm. |
| "The frontier is at small n and large radius." | **Half wrong.** Small n is right for the subset-median and `local` arms; radius saturates at ~4,000 km and beyond that returns less long-range supervision per CPU-second. Under `winlocal` the frontier is at *large* n, the opposite corner again. |
| "The gate verdict is provisional until this runs." | **Correct.** It was, and it is now overturned. |
