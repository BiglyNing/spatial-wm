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

- **The map is assembled in context, not stored — as a statement about slopes.** Centroid-subtracted positional information **rises** with depth (0.27 at the embedding to 0.95 by layer 1, three seeds) while the set-blind control's **declines** (0.94 → 0.66). ⚠ *Restated, §38b.* The **levels** in the original phrasing (control "0.341→0.101") do not reproduce at the current operating point, and the level comparison is inadmissible at L1+ anyway: the null's hidden layers are 742-wide against the transformer's 128 — §11a's confound. At the one width-matched site, L0, the null is **far above** the transformer (+0.942 against +0.268). Behaviourally the model's own distance matrix reconstructs true travel geometry at Procrustes disparity 0.105. §11, §12, §38

- **The charts are unregistered, and they are also much smaller than "regional".** ⚠ *Restated, §35f and §38c.* Cross-region transfer fails at the embedding table **and at every layer of the residual stream** (−0.49 to −0.40, never positive), so "no global frame" is a claim about the model and not merely about storage. But the within-region success that made them "charts" is largely **interpolation**: the median held-out city sits **31 km** from a fitted one under random folds, and under a spatially blocked split the same probes score **−0.15 to −0.54** where a synthetic global frame holds +1.000. §35, §38

- **The objective is indifferent to a global frame — it will not build one and will not keep one.** Handed an embedding table carrying a near-perfect global map (registration +0.963), the model lets it decay through zero at ~11.5% of training and settles at −1.61, while a *shuffled* map with identical spectrum ends at −9.21, exactly where random init ends. At 60,000 steps two models exist with the same exam accuracy, the same local-chart quality, and registration indices 7.6 apart. The training signal cannot tell them apart. §37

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

> **Provenance (retro-stamped, Task 45 §35a).** (site=`resid_L4_pos_dest`;
> fold_design=`one_fit_one`; reader=`mlp`; target=source-relative displacement;
> alignment=`none`; split_rng=0; region_file=**continent labels, not a region file**;
> checkpoint=`main2k_full_seed0` on the **superseded V=2,092 corpus**; seed=0).
> The generating script and its artifact are **no longer in the tree**, so this tuple is
> reconstructed from the section's own prose and cannot be verified against a stored
> result. That is itself an argument for the convention, and for Stage 2's replication.
>
> ⚠ **The MLP panel is no longer admissible as evidence about frames.** §35c shows this
> reader scores a median −5.017 with 19 of 20 cells negative on a table carrying a
> *perfect* global frame, under this exact fold design. The linear panel (also 20/20
> negative, per this section) is what carries the claim. See also §35l on why the
> "40 of 40" count statistic is weaker than it reads.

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
| Symmetry disagreement \|d(i,j)−d(j,i)\| | 6.0% median, 23.3% p90 | two independent forward passes |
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
| "The pair matrix is complete at 2,239,786 pairs" — carried forward as though it covered the selected frame. | True of the pop≥250k water-aware frame only: 2,239,786 is `C(2117,2)` exactly. The **selected** pop≥50k frame (V=9,521, 45,319,960 pairs) is **19.81% filled** — 36,342,302 pairs sit at the −1 sentinel beyond the 3,000 km precompute. §21 stated it correctly and scoped; the error was in reading it as frame-independent. Generation is nonetheless *not* blocked: the lazy path is exact, fires 8 times in 20,000 attempts, and admitted none of them. §27a, §27b |
| Implicit in §26h's budget: "~24 GPU-min/seed, so a 2× step budget is ~73 extra minutes." | Measured at n≈35 on 2,092 cities. The selected point is n=250 on 9,521, and a real forward+backward is **8.68× slower on CPU** at the same body. The three-seed protocol is plausibly 7–10 GPU-hours, not ~73 minutes. Not yet measured on a GPU — CUDA does not initialise on the analysis box. §27e |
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
| "`no cap, n=250, r=3000` dominates the current operating point on every axis measured." (§21g) | True as written and misleading as read. It dominates on every axis that was measured *there*, and fails on the axis that was not: the provable set-blind bound rises 59.5% → 96.2% and a pair-mean lookup table reaches 79.7%, above the model's 73.8%. Corpus-design comparisons must carry the memorisation bound as a standing column. §22 |
| "Within-pair label variance is the instrument for the memorisation defence." | Insensitive in the regime it was chosen to police. Within-pair sd is 0.1695 and 0.1735 at n=50 and n=100 against the current corpus's 0.1614 — *higher* — while the bound rises to 71.4% and 77.8%. It is a marginal quantity pooled across windows; the ordering flip rate and the provable bound are conditional ones and are what respond. §22a |
| "Lower thresholds add differently-shaped entities — administrative units at district centroids — which occupy different graph positions." | Refuted. Administrative entries are 5.2% of the nodes orphaned from the source against a 5.6% base rate, i.e. slightly *under*-represented, and the flipped group's admin share is lower than the same-vocabulary null's. The §19a bias in the vocabulary is real and still needs its methods paragraph; it is not what moves acceptance. §20e |
| "The corpus-regime arms show no sensitivity to the recurrence threshold (62.0 vs 62.3)" | **Wrong arm.** Those two figures are the *radius-fixed 3,000 km* arm, not the current corpus. The current corpus moves 59.49% → 61.02% between T=10 and T=2. §26c. |
| §27e: "the true GPU ratio for n=35→n=250 is 6–9×; could not be measured." | **4.86×**, measured on gpusrv07 (33.56 → 163.08 ms/step). Below the estimated range: at n=35 the GPU is partly launch-latency-bound, so the small config is slower than its token count implies and the ratio compresses. §28c |
| §27e: "the three-seed protocol is plausibly 7–10 GPU-hours at 30k steps." | **4.08 GPU-hours** sequential, 1.36 h wall on three GPUs. The projection was high because it extrapolated from CPU and assumed the Turing Quadro RTX 4000; gpusrv07 holds RTX 4000 Ada. §28c |
| §27e: "fresh-per-batch keeps up with 2.8× headroom." | **1.07× on gpusrv07**, 1.38× on gpusrv11. Both halves of the ratio moved: the GPU demand is 1,570 examples/s, not the projected 614, and 20 workers supply 1,672/s where the estimate used 38. Streaming is affordable for one training run at a time and *cannot* feed three concurrent seeds. §28d |
| §26h: "realized cap 1,596 km at α=18.9533." | The cap is a property of the code path as well as the frame. Through the production generator the same operating point realizes **1,603 km at α=19.0247**; 18.9533 was calibrated inside `vocab_grid.py`, which reads great-circle distances from a dense matrix rather than recomputing them. The two α differ by 0.38%, or 1.7 standard errors. §28b |
| Implicit since §19: the `global_id` cache-keying fix was applied where it was found. | It was applied to `scripts/attempt_log.py` only. `swm.generate.Generator` still passed **local row indices** to `WetCache`, so on the selected point's non-prefix frame 99.7% of cache hits would have returned another city pair's water. Never reached a corpus — the first production run at the operating point is the one being built now. §28a |
| §28d (this pass): "20 workers supply 1,672 examples/s, headroom 1.07x." | Measured with the generator alone on the box. **Under load it is ~800/s**, headroom ~0.5x: the workers and the trainer contend for the same 20 cores, and the near-zero stall of the first few hundred steps is the startup buffer draining, not the steady state. Corrected within the same pass. §28d-i |
| §28e (this pass, first draft): "architecture deliberately unchanged at d_embed 16, 128×6, so the depth curve stays comparable to §10z's." | **Wrong, and backwards.** §10z states that the depth curves "require rerunning on `big`" and §13 already lists them as provisional pending that rerun — §10z's depth curve is the thing being redone, not the benchmark to match. The run was launched at 1,344,657 params, caught before step 2,000, and relaunched at `big` (6,945,089). §28e |
| §28d-i (this pass): "under load generation halves to ~800 ex/s through worker/trainer contention." | **Retracted, then reinstated within the same pass.** The measurement was taken with 20 orphaned workers present and at the wrong model config, so the attribution was unsupported; the clean isolated rate is 1,628 ex/s (vs 1,672 with orphans — within noise, so the orphans were not the cause). But the `big` pair-MLP null, run with no orphans, settles at ~301 ms/step against 165.3 ms of GPU time — **~850 ex/s, reproducing the halving.** The number was right and the reasoning behind it was not. §28d-ii |
| §28d (this pass): "cross-host streaming is the single highest-value piece of unbuilt infrastructure, worth ~2× wall-clock." | **Wrong problem.** The seeds are independent processes sharing only a read-only eval set on `/bigtemp`; they need to run on different hosts, not to stream between them. No infrastructure required. The cluster is ~360 cores and 47 working GPUs at load 0.1–0.7, and the binding resource is cores, not GPUs — gpusrv07 can drive 1 of its 4 GPUs. §28d-iii |
| Implicit in §28f: `train_pair_mlp_stream` produces a probeable `net.pt`. | It wrote a pickled *module*, which (a) cannot be pickled at all — `Net` is a local class inside `PairMLP._build` — and (b) is not the format `probe_residual.collect_pair_mlp` reads, which is a dict of state_dict plus shape metadata. The null crashed after 60,000 steps of training. Recovered from `ckpt_final.pt` without retraining. §28h |
| §28d/§28d-ii/§28d-iii: generation supplies 1,628–1,717 examples/s in isolation; headroom 1.04× at the baseline config and 3.24× at `big`. | **All withdrawn.** `bench_stream` timed fewer batches than `FreshBatches` buffers during startup (150 against 160), so it measured the queue draining, not the generator — returning 99,457 ex/s in the limit case and plausible four-figure rates otherwise. Properly measured: **409 ex/s** on an idle host. The benchmark now refuses runs below 2× the buffer. §28i |
| Implicit throughout §28: generation workers are single-threaded numpy processes. | Each holds **~98 threads** (OpenBLAS, one per core). Twenty workers exhaust `ulimit -u 2000`, so a second concurrent job on a host cannot fork — four task-39 arms died on it and one host was left unable to spawn a login shell. Threads must be pinned. §28i |
| §29e (this pass): the blocked-region probe failure "is what §11's *the map is assembled in context* predicts — local charts plus coarse routing is the correct representation rather than a failure." | **Not available as an explanation.** The corpus's own eigenspectrum at the selected point puts **93.6% of positive mass in the top 3 dimensions** with a **4.8% negative mass share** — the target geometry is very nearly a 3-D Euclidean map. A global frame exists and no model here found one. What explains the failure is that no gradient ever spans two regions (every example is one 3,000 km window), not that the geometry forbids it. §30a |
| §29e (this pass): "the transformer's [probe] gap closes monotonically with width — 0.607 → 0.580 → 0.562 → 0.466 — while the null's stays high." | **Inside seed noise.** Measured on seed 0 only. The three d16 seeds give gaps of 0.6068 / 0.3556 / 0.5927, sd **0.1411**; the whole cross-width sequence spans 0.113, i.e. 0.80× that spread. The apparent monotonicity came from seed 0 at d16 being the highest of its three. What survives is directional and within-width: the null's table is more MLP-decodable at 4 of 4 widths (5 of 5 including `big`). §30c |
| Implicit in every launcher: a log line reading `EXIT=0` means the job succeeded. | **It means nothing.** `echo "[$(date ...)] EXIT=$?"` expands the command substitution first, which resets `$?` to date's exit code — so the line always reports 0. Four nulls and four depth-curve runs logged `EXIT=0` while crashing. Success is now decided from artifacts by `scripts/check_runs.py`. §29d |
| §30d (this pass, first draft): "the pair-MLP half of the pre-registered depth-curve prediction does not reproduce — the null is flat and high, not declining." | **Wrong target.** That read `position_xyz`; §10z's curve is the set-composition-subtracted `pos_vs_setmean`, the only target whose untrained control sits at zero. On the correct target the null declines 0.954 → 0.635 and both halves reproduce in direction. Two caveats stand: the null starts far higher than §10z's 0.341, and the transformer-vs-null level comparison is confounded by a 764-vs-128 site-width mismatch — §11a's exact hazard. §30d |
| §43's framing: "k=6 is a rank test, and it will break the chain at the junction... The union convention does not rescue it, since the next skeleton node is symmetrically placed." | **Refuted, and the premise is the part that fails.** Rank capture — all k nearest drawn neighbours inside one cluster — occurs for **4.1%** of skeleton nodes, and the union convention rescues **76.1%** of those; junction connectivity is 94.1%. The reasoning is sound but the second skeleton node is *not* symmetrically placed: the cluster is further from it than its own chain neighbour is, so it keeps the adjacent node in its own k-NN list. Capture needs gap < spacing, which is a condition rather than the generic case. `tests/test_task43.py` pins both the rescue and the symmetric control that does break. §31a |
| §30a: "every example is a 250-city subset drawn from a single 3,000 km window, so no gradient ever relates a city in one region to a city in another." | **False as stated.** A 3,000 km *radius* window admits pairs up to 6,000 km apart and the blocked-region folds are continent-scale, so **5.35% of main-corpus labelled pairs already cross a fold at over 3,000 km** — 11.3 per example, in 29.3% of accepted examples, out to 5,936 km. What survives, and is sharper: that supervision joins only **4 of the 10 cross-fold pairs**, 68.0% of it on one pair. The objective asks for a shared frame along the boundaries a window can straddle and never asks for one between the other six pairs — the same shape as §12's within-continent/across-continent transfer split. §31d |
| §43's framing: "a subset-referenced scalar cap sets the median near the dense clusters, so the connecting structure fails the cap and every skeleton node is an orphan by construction." | **Withdrawn as unmeasured.** The window-referenced cap was used throughout, as specified, and under it the cap cuts **0.0** bridging edges per graph at k=6 — water cuts 18.9. The median-cap counterfactual was never run and is not worth the compute to run; it is removed rather than carried as an open question. §31b |
| §43's framing: "(b) dense corridor — more points, but they rank." | **They rank and it makes things worse.** Sampling a band around the geodesic drops cross-cluster coverage to **7.2%**, below the thin line's 22.9%, while mean n grows 198 → 314. The thin skeleton snaps each waypoint to the nearest city *anywhere*, which lets it walk around water; a band removes that freedom, and a band that is empty over an ocean crossing gains nothing from denser sampling. Re-sited on the admissible route the same design is the strongest geometric arm (72.3%). §31c |
| §30a's table row: "largest connected component \| 6,542 of 9,521 (68.7%), 90 components, 34,546 edges." | The edge count is the **whole graph's**, not the component's. `runs/aug27/globality_selected.json` records `n_edges` = **23,883** for the LCC; 34,546 is the admitted-edge total over all 90 components, printed to stdout. The eigenspectrum is unaffected — it was computed on the LCC's own distance matrix — but the row conflates two quantities. §31 |
| §29c: "**+3.3 points** for 5.3× the body" (`big` 256×8 against the sweep's d64 128×6). | **+2.13 pp at 2.1σ.** `big` had two seeds spanning 3.4 points — wider than the effect. A third seed puts the difference at +2.13 pp (se 1.02), marginal rather than clean, and the quoted +3.3 came from comparing seed 0 to seed 0. The efficiency ordering survives as **+6.7 for +34% parameters against +2.1 for +429%**. §34b |
| §29e reading 1 / §28j: "the null's table stays the more MLP-decodable one **at every width**." | **Established at d16 only.** With three seeds on both sides the d16 gap difference is +0.2265 at **2.74σ** and stands; d32/d64/d128 are one seed against one and reach 0.45–0.86σ. What holds across the sweep is the *direction* (4/4, sign test p=0.0625), not the claim at any individual width. §34b |
| §29a: "the null is flat in d_embed — 0.4993–0.5084, a range of 0.9 points." | **Unrefuted, not established.** One seed per width gives a standard error of 4.06 pp on a width-to-width comparison, against a claimed range of 0.9 pp. The test has no power to detect the effect it is being cited as ruling out. §34c |
| §33 (this pass, first draft): the baseline transfer matrix "replicates §11c's 40/40 negative". | **Signs replicate; magnitudes are not comparable and were presented as if they were.** §32/§33 fit the probe on *one* region and predict another (§11c's design); §29e's `blocked_folds` is 5-fold CV that fits on four regions and predicts the fifth. Hence −7 to −33 here against −1.08 to −1.76 there. §32/§33 also Procrustes-align on the fit split and the other two do not — though ablation shows that step moves the off-diagonal by <0.11 and leaves 0/20 positive cells under every condition. §33d |
| Stage 2 prediction: "if covering the starved fold pairs produces positive blocked-region transfer, the local-chart result is a property of supervision coverage." | **Neither branch was reachable** (§32a), and on the four pairs where the test *was* possible the answer is negative: **0 of 180 off-diagonal cells positive**, and Asia↔Africa — supervision raised from 1.7% to 18.5% — moved from −10.44 to −11.64 (2.8σ) and −11.78 (5.3σ). Coverage is not the lever. §33b |
| Implicit in the Stage 2 task framing: "six fold pairs receive zero cross-region gradient, and those six are the experiment." | **They cannot be the experiment.** Six of the ten blocked-region fold pairs — every Old World ↔ New World pair, plus Africa↔S.America and Africa↔N.America — have **0.00%** of their city pairs at a finite travel distance. They are not under-supervised; the supervised quantity does not exist between them, because the Americas are a separate graph component at every (rule, W, cap) tested (§17). No auxiliary example can label them: a route-sited skeleton has no route, and direct full-graph supervision returns `inf`. §32a |
| §31d: the six uncovered fold pairs "receive zero cross-region gradient", implying that supplying it was a design choice. | Too weak, and misleading as read. Supplying it is not available under these rules at all. §31d's arithmetic stands; its framing is replaced by §32a. |
| Implicit in `MixedGenerator`'s docstring: "the substitution is per *accepted* example, so `frac` means what it says in the mix." | **It substitutes per call**, so a requested fraction is inflated to `frac/(frac+(1-frac)·p_accept_main)` — 6.33% at a requested 5%. Caught from `mix.json`, not from a log. The `direct` arm was recalibrated to 0.0394 for a realized 5.0%; the realized figure is what gets reported. §32d |
| §33d: the §29e↔§33 magnitude gap is a **fold-design** difference — "§29e's `blocked_folds` is 5-fold CV; §32/§33 fit on one region". | **One of three differences, and not the largest.** §29e is `blocked_folds(xyz, k=**3**, seed=0)` — three regions, not five — and its R² is **pooled over all 9,521 cities** (`n_eval: 9521` in every cell of `runs/aug27/t39_report_seeds.json`), so the denominator is the *global* variance. Each held-out region's own variance is 0.85–9.4% of global. Decomposed on one checkpoint: pooling ≈ **10×**, fit breadth ≈ **1.6×**. Reproduced exactly: −1.1342 / −1.3192. §35·5 |
| §33b: "**zero of 180** off-diagonal fold-pair cells positive", "zero of 270 continent cells". | **108 of the 180 are out of scope, not evidence.** They pair regions sharing no graph component, where the finite-travel-distance share is **0.0000%** (§32a) — so no training signal of any kind could have registered them. Headline is **0 of 72**; likewise **0 of 72** for continents, with 198 out of scope (Oceania is its own component too). The result is unchanged in substance and the count was overstated by 2.5×. §35·7 |
| §33a/§33b: the `skeleton_route` arm's three seeds. | **Seed 0 was scored on a superseded checkpoint.** `t43_transfer.json` is stamped 2026-08-28 08:44; that run's `ckpt_final.pt` is stamped 11:20. The baseline reproduces to 8 decimals between the two scoring passes and `t43sk` seed 0 does not (off-diagonal −14.910 → −15.048 linear, −17.718 → −18.281 MLP). Its accuracy is **0.7960**, not the quoted 0.7947, and its stall is **0.5%**, outside §33a's quoted "19.9–24.7%". §35·6 |
| §11c and §33: off-diagonal negatives under the **MLP reader** read as evidence of unregistered charts. | **Not evidence, under `one_fit_one`.** On T1 — a table carrying a *perfect* global frame — the MLP reader scores a median **−5.02 with 18 of 20 cells negative, down to −47.6**, while the linear reader scores **+1.0000** in all 20. A ReLU reader has no defined behaviour outside its fit region's input range, and 100% of eval rows are outside it. The MLP is a valid instrument under `four_fit_one` (+0.86 on T1, 5/5 positive) and not under `one_fit_one`. The linear panels carry the claim; the MLP panels must be withdrawn as support. §35·1 |
| Implicit in §32/§33: `ecef_centroid_sub` and `latlon` are usable transfer targets. | **Neither is.** On T1, region-centroid-subtracted ECEF scores **−14.09** (`one_fit_one`) and **−2.73** (`four_fit_one`), 0/20 and 0/5 positive; lat/lon scores **−2.78** and **−3.67**. Both are fine on the diagonal (+0.994 to +1.000). Centroid subtraction changes the target per region, which the probe cannot know; longitude wraps. Absolute ECEF is the only admissible transfer target of the four. §35a |
| The Task 43 Stage 2 prediction, reported as tested. | **The branch was not tested; an analogue was substituted.** The recorded prediction was over the six starved pairs. §32a made those unreachable, so what was measured is **dose on already-supervised pairs** — a different question, and one worth reporting on its own terms rather than as the recorded branch. |
| §33's dose–response claim, as stated. | **Does not hold as stated.** Skeleton ran a **24.3%** mix and direct **5.0%** — nearly 5× — and Asia↔Africa moved **−1.20** and **−1.34**, the same magnitude. The arms also disagree about which pair moved most (skeleton's largest is Asia↔Europe, direct's is Asia↔Africa). Restated: *an auxiliary cross-region stream degrades cross-region probe extrapolation on the pairs it touches, and improves it nowhere.* |
| §33: seed-to-seed sd, reported per arm without comment. | Worth stating explicitly: sd rises from **0.0033** at baseline to **0.0218** (skeleton) and **0.0137** (direct) — a **4–7×** increase. That is evidence the auxiliary objective conflicts with the main one, and it is the reason the arms' per-pair σ values are as small as they are relative to the movements. |
| Outline §7.2: "Procrustes with scaling before scoring coordinate targets." | **Wrong for supervised probe targets; belongs in §7.1.** A supervised reader already emits coordinates in the target frame, so fitting rotation and scale on the eval split uses eval labels to undo the reader's own shrinkage. The sanctioned variant is `align_from_fit`, estimated on the fit split only. Procrustes *is* correct in §7.1 (unsupervised reconstruction) and for comparing two configurations directly, which is how Stage 1 uses it. |
| §11/§12 and §16: "positional content rises 0.265→0.752 with depth while a set-blind control declines **0.341→0.101**", quoted as levels. | **Slopes replicate; levels do not, and are inadmissible anyway.** Three seeds at V=9,521: transformer +0.268→+0.949, null +0.942→+0.659. The null never approaches 0.101. And the null's hidden sites are **742**-wide against the transformer's **128**, so only L0 is width-matched — where the null scores **+0.942 against +0.268**, i.e. far above. Quote slopes, state widths. §38b |
| Implicit in §11: the centroid-subtracted target controls set-composition leakage, therefore it controls leakage. | **It controls leakage through set *membership*, not through *source identity*.** The untrained transformer confirms the first (negative at every layer). But at n=250 with 3,000 km windows the source's identity nearly determines the window and hence the set centroid, so any model handed the source recovers it — which is why the pair-MLP null reads +0.942 at L0. A defect in the target, invisible at V=2,092. §38b |
| §33b: "The intervention's specific effect on its targets is negative." | **Not supported under the admissible reader.** Re-scored on current checkpoints, the `skeleton_route` arm moves **2 of 4** treated pairs negative and 2 positive under the linear reader (+1.91 and +1.49), and `direct` likewise. Across all four (design × reader) combinations the direction is negative in 3 of 4 by majority, but it is inconsistent and no movement is large against its uncertainty. The negative *result* — nothing registers — stands; the mechanism claimed for it does not. §39b |
| §33b's significance figures — "4.9σ", "2.8σ", "5.3σ". | **Not supportable at that precision.** They use a standard error estimated over **three seeds**; the six-cell convention gives 2.5σ where 4.9σ was quoted. A standard error from n=3 carries ~40% relative error itself. Report direction and magnitude; do not quote these σ. §39b |
| §0/§11c: local charts "transfer within a continent (R² 0.76–0.90 on held-out cities)". | **Largely interpolation.** The median held-out city is **31 km** from its nearest fitted city under random folds. Under a spatially blocked split (810 km) the same probes on the same tables score **−0.15 to −0.54**, while a synthetic table with a perfect global frame holds **+1.000** under both. The charts are neighbourhood-sized, not region-sized. §35f |
| Open since §11: whether the residual stream registers regions globally even though the table does not. | **Answered: it does not.** The blocked-region split at every layer is negative throughout (−0.49 at L0 to −0.40 at L6), beside an untrained model at −0.49 to −0.54. "No global frame" is a claim about the model, not about storage — so §33 and the abstract need no rescoping on this account. §38c |
| §8: "PC1 is a remoteness scalar — r = 0.543 with the mean log label." | **Does not hold at the selected operating point.** On the pop≥50k corpus PC1 correlates **−0.033 / −0.086 / −0.082** with remoteness across three baseline seeds, and is not a coordinate either (best true axis r ≈ +0.10). The characterisation was established at V=2,092 and must not be carried forward. §40b |
| §35f went as far as "the charts are neighbourhood-sized". The chart *model* itself is now refuted. | **T3 — an independent random rigid rotation of true coordinates per region, i.e. literal local charts — reads +1.000 under the blocked split**, indistinguishable from T1. The trained tables read −0.15 to −0.23 on the same split, far closer to a random table (−0.50) than to any chart model. "Local charts" is therefore retired as a *description of the embedding table*, not merely qualified in scope. Replacement statement: the trained table supports a position read out to a **coherence length of 604 ± 88 km** (baseline, 3 seeds) and not beyond, against **1007 ± 57 km** for `prior_injected` and no crossing at all for T1/T3 out to 1546 km. §41a, §41b |
| "40 of 40 off-diagonal cells negative" (§11c); "0 of 180" (§33b). | Cell-counting retired as an inference. T2_mid has a genuine global frame — +0.501 under `four_fit_one`, +0.909 pooled — and still scores **0 of 20 positive** under `one_fit_one`. The count is nearly uninformative; magnitude against the calibration ladder carries the information. §35 |
| Implicit: that a trained table transfers better than an untrained one. | It transfers **worse**. Under `four_fit_one`, linear, per held-out region: trained −9.84 against a random table's −7.81 and an untrained table's −7.80. Training makes cross-region extrapolation actively worse, which is what a warped local structure predicts and had not been stated directly. §35 |
| §39's entry restated §33's dose–response claim rather than dropping it, and "degrades what it touches, improves nowhere" survived into the write-up. | **Both are now fully retracted, not softened.** Under the admissible reader (linear, `one_fit_one`) the skeleton arm moves **2 of 4** treated pairs *positive* — **+1.91** and **+1.49** — and `direct` likewise. Across all four design × reader combinations the direction is negative in 3 of 4 by majority but inconsistent, and the MLP-reader cells that carried the original claim are themselves inadmissible under `one_fit_one` (§35). Compounding it, the `t43sk` seed-0 cells the claim rested on came from a checkpoint that no longer exists (§41e). There is no dose–response reading left to restate. §39, §41e |
| Implicit: that §37's Stage 1 trajectory statements hold across readers and designs. | **Now checked, and they do — with one word withdrawn.** The 40-job cross landed 2026-08-30 03:38. All three `prior_injected` seeds decay in **all eight** design × reader × alignment combinations; alignment changes nothing beyond the third decimal in all 80 comparisons; design sets the level but not the shape (the same step-0 table reads **+0.96** under `four_fit_one` and **+0.07** under `one_fit_one`). What does *not* hold is **strict monotonicity**: only 8 of 32 arm × cell trajectories are non-increasing throughout. Say "net decay", not "monotone decay". §41g |
| "§33's `t43sk` seed-0 transfer cells." | Withdrawn as unreproducible. `runs/aug28/t43_transfer.json` was written **2 h 35 m 55 s before** the checkpoint it describes; that run was relaunched and the checkpoint it actually scored no longer exists. Baseline and `t43dr` re-score **bit-identically** (0 of 1,584 and 0 of 1,659 leaves differ); `t43sk` differs in **280 of 1,659 leaves by up to 1,235**. Replaced by `runs/aug29/t45_t43_transfer_rescored.json`. §41e |
| "`water_barrier` rises +0.625 → +0.841 with depth under `city_random`." | Withdrawn as evidence of a learned barrier representation. A one-hot lookup on source identity alone, with no model activation anywhere, reaches balanced accuracy **0.7695** under `city_random` and **exactly 0.5000** under `four_fit_one` — reproducing both halves of the published pattern. The `four_fit_one` chance result is the honest one and stands. §41c |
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
| pipeline.sh printed "PIPELINE COMPLETE" after the probe stage crashed | No error check on the final stage. All four stages now `\|\| die`. |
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

- **The learned spatial structure is assembled in context, not stored in the token embedding.** ⚠ *Rewritten after §38.* Replicated across three seeds at the frozen operating point **as a statement about slopes**: centroid-controlled positional content rises 0.268→0.949 with depth while the set-blind control declines 0.942→0.659. The **levels** are not reproducible (the control does not reach 0.101 here) and are not comparable at L1+ regardless, because the control's hidden sites are 742-wide against 128. Quote the slopes, not the heights, and state the width. Behaviourally the output reconstructs true travel geometry at disparity 0.105 against the embedding's 0.973.

- **A correct global frame is not merely unreached by this objective — it is unrewarded.** The strongest single result in the project. Inject one, and it decays to −1.61 while a spectrum-matched shuffled control ends at −9.21 and exam accuracy is identical across all three (0.26σ). The prior also shortens the early descent by 25% and the shuffled control does not, which separates "coordinate-shaped init eases optimisation" from "correct geography does". §37

- **Embedding positionality is a by-product of distance regression and is not diagnostic of a world model.** Demonstrated by a parameter-matched control that cannot do the task yet is 85% as positional. This is a methodological contribution — it invalidates a probe-the-embedding result other work may report uncritically.

- **Label space determines the spatial scale at which the representation is faithful.** Log labels impose a 57× tolerance gradient; km²-weighting moves the faithful band outward as predicted. A finding about distance supervision generally, and a caveat on our own headline.

- **Do not claim a global map.** Not supported. ⚠ *Sharpened, §35 and §38.* It is now testable and tested: within the four fold pairs that *do* share a graph component, transfer fails at the embedding table and at every residual-stream layer, and the calibration ladder places the trained tables at an inter-region rotation indistinguishable from independent random per-region rotations. The six cross-component pairs remain out of scope by construction and should be reported as such, not counted as evidence (§35j).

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

## §22 — Task 17: the memorisation defence fails, and the instrument named to detect it does not fire  [GATE · KEY RESULT]

**The number that decides it.** At **n=250, radius 3,000 km** — the configuration §21g
found dominant on every axis it measured — the provable set-blind bound on adversarial
triplet accuracy rises from **59.5% to 96.2%**, and a realisable pair-mean lookup table
from **43.9% to 79.7%**. The trained set transformer scores 73.8% (§5). **A lookup table
beats the model.** The configuration cannot be shipped.

This is not a claim that the task becomes easier. It is a claim that the paper's central
evidence structure — "+29.2 points over a provable bound" (§5) — stops existing, because
the bound moves above the model's demonstrated accuracy. Nothing else in §21g is
retracted: the acceptance, hop-length and detour advantages of that configuration are
real. They are simply bought with a property the design cannot afford.

### 22a · The prediction in the task framing was right about the mechanism and wrong about the instrument

> *"If within-pair label variance collapses, a lookup table solves the task and the design
> premise fails."*

The lookup table does solve the task. **The within-pair variance does not collapse.**

| arm | within-pair sd(log), pairs ≥10 subsets | block sd |
|---|---|---|
| current corpus | 0.1614 | ±0.0004 |
| n=50, r3000, uncapped | **0.1695** | ±0.0007 |
| n=100, r3000, uncapped | **0.1735** | ±0.0005 |
| n=150, r3000, uncapped | 0.1564 | ±0.0012 |
| n=250, r3000, uncapped | 0.1176 | ±0.0007 |

At n=50 and n=100 the spread is *larger* than the current corpus, and at n=150 it is
within 3% of it — while the bound at n=150 has already reached 95.9%. Read on its own,
within-pair sd would have licensed n=150 and very nearly n=250. It is the wrong
instrument, and this is the second selection criterion in two rounds to fail by being
insensitive in exactly the regime it was chosen to police (§21e was the first).

**What does fire is the ordering flip rate** — how often the same triple, observed in a
different subset, produces a different answer. That is the anti-memorisation claim of
§3.2 stated without a classifier wrapped around it, and it is what "the labels are
subset-specific" has to mean if it is to mean anything. It is not a complete instrument
either: it tracks the n effect sharply and is nearly blind to the cap effect (§22c). The
quantity that responds to everything, and the one the paper's claim is actually made
against, is the provable bound.

Why the two come apart. Within-pair sd is a **marginal** quantity, pooled over every
window a pair appears in; a wide radius range inflates it by mixing route conditions no
single triple ever sees. The ordering of a triple is a **conditional** quantity — both
pairs observed in the same subset, so the window is held fixed and the two labels move
together. Only the conditional one bears on whether a per-pair table can answer the
question. Recommend that within-pair sd is retired as a design criterion and the flip
rate reported in its place.

### 22b · The sweep

Nine arms, ~30 million labelled observations each so repeat count is held roughly level
while n moves; water-aware dedup frame, k=6, W=50 km, `wet_max` throughout. All
statistics restricted to pairs observed in ≥10 subsets. Co-draw measured in the §20b
convention on an independent uniform subsample of each window's pool.

| arm | co-draw 0–25 / 200–400 km | pairs ≥10 | sd(log) | flip rate | ceiling | set-blind oracle | provable bound |
|---|---|---|---|---|---|---|---|
| **current corpus** n∈[20,50] r∈[1.5k,6k] α=3 | 3.4% / 2.0% | 298,478 | 0.1614 | **23.6%** | **44.18** ±0.18 | **43.86** ±0.23 | **59.49** ±0.26 |
| n=50 r3000 uncapped | 5.1% / 2.8% | 448,116 | 0.1695 | 23.0% | 55.27 ±0.10 | 55.33 ±0.49 | 71.43 ±0.44 |
| n=100 r3000 uncapped | 19.4% / 11.2% | 446,963 | 0.1735 | 21.8% | 54.25 ±0.16 | 54.80 ±0.15 | 77.83 ±0.28 |
| n=150 r3000 uncapped | 34.8% / 21.3% | 455,902 | 0.1564 | **8.8%** | 68.24 ±0.46 | 68.54 ±1.07 | **95.92** ±0.04 |
| n=250 r3000 uncapped | 57.2% / 43.8% | 463,218 | 0.1176 | **7.6%** | **79.16** ±0.21 | **79.68** ±0.21 | **96.24** ±0.09 |
| n=50 r3000 winlocal α=3.801 | 5.1% / 2.8% | 326,238 | 0.2267 | 24.6% | 39.70 ±0.14 | 39.38 ±0.17 | 58.19 ±0.57 |
| n=100 r3000 winlocal | 19.4% / 11.2% | 410,909 | 0.2000 | 22.4% | 47.79 ±0.04 | 48.15 ±0.49 | 76.66 ±0.18 |
| n=150 r3000 winlocal | 34.8% / 21.3% | 440,105 | 0.1650 | 8.9% | 66.64 ±0.29 | 66.73 ±0.75 | 95.51 ±0.07 |
| n=250 r3000 winlocal | 57.2% / 43.8% | 461,056 | 0.1180 | 7.7% | 79.23 ±0.11 | 79.43 ±0.11 | 96.27 ±0.13 |

Accuracies are percentages of adversarial triples; ± is block sd over three independent
blocks each built from a third of the data, so the bar is conservative by roughly √3.

**There is a step, and it sits between n=100 and n=150.** The flip rate falls 21.8% → 8.8%
and the bound goes 77.8% → 95.9% across that single step; everything below it moves
gently and everything above it is saturated. The two cap definitions are
indistinguishable at n ≥ 150 — the window-referenced cap rejects 5.90% of k-NN-union
candidate edges at n=150 and **1.48%** at n=250 — and diverge only at small n where the
cap still binds (34.6% rejection at n=50), where it makes the labels *more* variable and
the ceiling *lower* by fragmenting the graph.

**Nothing in the sweep is safe.** Even n=50 at r=3,000 — the smallest cell tested, with
co-draw 1.7 points above the current corpus — reads a ceiling of 55.3% against 44.2%. The
requested output was "the largest n at which within-pair variance remains comparable to
the current regime". Variance is comparable at every n tested and is not the binding
quantity; by the quantity that binds, the answer is **none of them**.

### 22c · Where the damage comes from — and dropping the cap is a third of it

Two controls at the corpus's own n∈[20,50], stepping one change at a time from the
current corpus to the §21g operating point:

| step | arm | ceiling | Δ | provable bound | Δ | flip rate |
|---|---|---|---|---|---|---|
| — | current corpus, n∈[20,50] r∈[1.5k,6k] α=3 | 44.18 ±0.18 | — | 59.49 ±0.26 | — | 23.6% |
| fix the radius | n∈[20,50] **r=3,000** α=3 | 46.27 ±0.38 | **+2.1** | 61.66 ±0.74 | **+2.2** | 24.8% |
| drop the cap | n∈[20,50] r=3,000 **uncapped** | 57.93 ±0.24 | **+11.7** | 70.05 ±0.19 | **+8.4** | 23.1% |
| raise n | **n=250** r=3,000 uncapped | 79.16 ±0.21 | **+21.2** | 96.24 ±0.09 | **+26.2** | 7.6% |

**Fixing the radius at 3,000 km is nearly free** — 2 points on both instruments, which is
the one piece of good news for Task 23's proposal.

**Dropping the length cap costs 11.7 points of ceiling and 8.4 of bound at the corpus's
own n, before n moves at all.** That is a third of the total damage, and it was not
anticipated anywhere: §21g's case for removing the cap was "one fewer rule, and hop
length does not get worse", and hop length indeed does not get worse. The cap was
*also* doing anti-memorisation work, by making routes depend on which stepping stones
were drawn. Remove it and k=6 locality alone gives a graph whose routes barely move with
the draw. **Task 19 should be read against this**: the cap being near-inert as an
edge filter (1.48% of candidates rejected at n=250) does not make it inert as a design
rule, and "drop it and defend it as one fewer rule" now has a measured cost attached.

**Raising n is still the largest single term** and the only one that moves the flip rate.

Two structural facts about the instruments, both visible in this table and in §22b:

- **The provable bound is monotone in n; the mean-based ceiling is not.** The ceiling
  runs 57.93 (n̄=35) → 55.27 (n=50) → 54.25 (n=100) → 68.24 (n=150) → 79.16 (n=250) — it
  dips before it climbs, and the dips exceed block sd. A pair's mean is taken over every
  window it appears in, so it is degraded by heterogeneity *between* windows, which peaks
  at mixed and moderate n. The majority bound is taken per triple within a subset and has
  no such term. **Prefer the bound.**
- **The task framing predicted the oracle would rise "mechanically… because it is a
  per-pair mean that improves with repeat observations". That is wrong.** The fitted
  oracle tracks the exact-knowledge ceiling to within 1 point in every one of the twelve
  arms, and its coverage is 99.2–99.8% throughout; repeat count among recurring pairs was
  held at 63–98 observations by construction. The oracle rises because **the labels became
  more predictable**, not because it saw each pair more often — which is why subsampling
  supervision (§22d) does not undo it.

### 22d · The two fallbacks named in the task, one measured and one settled

**Widening the pool works, and is not enough on its own.** Rerunning n=250 / r=3,000 /
uncapped on the water-aware **pop≥100k frame** (5,034 cities, `wetmat_pop100k_wd.npz`;
259 lazy water lookups in 200,000 attempts, so the 3,000 km precompute covered 99.98% of
what was needed) drops the fraction of the window drawn from 71% to 42%:

| | pop≥250k (2,117) | pop≥100k (5,034) | current corpus |
|---|---|---|---|
| co-draw, 0–25 km | 57.2% | 36.4% | 3.4% |
| within-pair sd | 0.1176 | 0.1444 | 0.1614 |
| label-stability ceiling | 79.16% | **58.16%** | 44.18% |
| set-blind oracle | 79.68% | **58.63%** | 43.86% |
| provable bound | 96.24% | **83.45%** | 59.49% |
| pairs ≥10 subsets | 463,218 | 1,252,419 | 298,478 |

Two and a half times the vocabulary recovers about **two thirds** of the ceiling gap
(79.2 → 58.2 against a 44.2 target) and about **half** of the bound gap. The direction is
right and the size is large, but 58.2% is still 14 points above the current corpus and a
bound of 83.5% is still above the model's 73.8%. Closing the rest needs a larger
vocabulary again — pop≥50k is 9,521 cities — which is a separate decision carrying its
own §19c cost curve, not a free parameter.

**Subsampling destinations for supervision does not work.** The quantity that moved is
the *label-generating process*: at n=250 the same triple returns the same ordering 92.4%
of the time. Supervising m of the 250 destinations changes how many observations of a
pair a corpus contains; it cannot change the flip rate, and the flip rate sets the bound.
Confirmed directly by re-running the n=250 arm with a random fraction of labelled
observations retained:

| supervision retained | observations | provable bound |
|---|---|---|
| 100% | 29.7 M | 96.24% |
| 20% | 5.9 M | 94.00% |
| 5% | 1.5 M | 96.77% |

The bound does not move. **Do not read the sd or oracle columns of the subsampled runs** —
holding the "≥10 subsets" filter fixed while shrinking the corpus selects an ever more
heavily observed, short-separation, dense-region subpopulation (12,874 surviving pairs at
5% against 463,218 at full), and their apparent sd of 0.049 is that selection, not
restored variance. The bound is the column that is comparable, because it is estimated
per triple over whatever occurrences exist.

Subsampling therefore buys the *appearance* of the defence at the price of supervision:
it degrades the fitted oracle by making pair means harder to estimate, while leaving the
ceiling and the bound where they are. An adversary with a larger corpus recovers the same
table.

### 22f · Verdict

1. **The §21g operating point is not usable.** n=250 / r=3,000 / uncapped puts the
   provable set-blind bound at 96.2% and a realisable lookup table at 79.7%, above the
   model's own 73.8%. The §5 headline cannot be stated at that configuration.
2. **The gate did not fail the way it was expected to fail.** Within-pair label variance
   is intact at every n tested — larger than the current corpus at n=50 and n=100. Naming
   variance as the instrument would have passed n=150, where the bound is already 95.9%.
3. **The step is between n=100 and n=150**, on the flip rate (21.8% → 8.8%) and on the
   bound (77.8% → 95.9%). Both n=150 and n=250 are out.
4. **Dropping the length cap is itself a memorisation cost**, worth 11.7 points of ceiling
   and 8.4 of bound at the corpus's own n, independent of n. Task 19's "one fewer rule"
   framing has a price attached that its own instrument (edge-rejection fraction) cannot
   see.
5. **Fixing the radius at 3,000 km is close to free** (+2.1 / +2.2). Task 23's radius
   decision survives Task 17 unharmed.
6. **The pool-widening fallback is the only one that works**, and it is partial: the
   pop≥100k frame recovers two thirds of the ceiling gap and half the bound gap. Going
   further means a larger vocabulary again, with its own §19c cost.
7. **Still selected: nothing.** As in §21i, this is a table.

**What this implies for the queue.** Tasks 19–23 were scoped to n=250 / r=3,000, which
this result rules out. Re-pointing them needs a configuration that is *jointly* admissible
— and the only cells here that keep the bound near the current corpus's 59.5% are the
capped ones at n ≤ 50, which is roughly where the corpus already is. That is a strong hint
that the gains §21 found were being paid for in memorisability the whole time and that
the two cannot be had together in the (n, radius, cap) space alone. The vocabulary axis is
the one that moved both, and it was never in the sweep.

**Predictions in the task framing, scored:**

| prediction | outcome |
|---|---|
| "At 44% co-draw the stepping stones are nearly always present and the label may sit close to the full-graph shortest path every time." | **Right in mechanism.** Flip rate 23.6% → 7.6%; the same triple returns the same ordering 92.4% of the time at n=250. |
| "If within-pair label variance collapses, a lookup table solves the task." | **Antecedent false, consequent true.** The lookup table wins (bound 96.2%) while within-pair sd stays at 0.118 against the corpus's 0.161 — and *rises* above it at n=50 and n=100. Variance is the wrong instrument. |
| "The set-blind oracle rises mechanically at the same time, since it is a per-pair mean that improves with repeat observations." | **Wrong mechanism.** The fitted oracle tracks the exact-knowledge ceiling within 1 point in all twelve arms at 99.2–99.8% coverage, with repeat count held at 63–98 by design. It rises because the labels became predictable, not because it saw more of them — which is why §22d's subsampling does not undo it. |
| "The output is the largest n at which within-pair variance remains comparable to the current regime." | **The question has no answer as posed.** Variance is comparable at every n tested. By the bound, no n at r=3,000 is comparable, including n=50. |
| "Fallback: sample a subset of destinations for supervision while keeping n high." | **Does not work.** The bound reads 96.2 / 94.0 / 96.8 at 100 / 20 / 5% supervision retained. |
| "Fallback: widen the pool so a smaller fraction of the window's vocabulary is drawn." | **Works, partially.** pop≥100k: ceiling 79.2 → 58.2, bound 96.2 → 83.5. Neither reaches the current corpus. |

### 22e · What the numbers are, precisely, and how they relate to §5

Four quantities the word "oracle" would otherwise merge (§11's terminology note applies —
the *set-blind oracle* here predicts distance and is not the *set-centroid reference* of
§11, which predicts location):

- **within-pair log sd** — sd of the log travel label for one (source, target) pair across
  the subsets that label it.
- **ordering flip rate** — over triples occurring in ≥2 subsets, the share of occurrences
  whose ordering differs from that triple's modal ordering.
- **label-stability ceiling** — adversarial triplet accuracy of a predictor granted each
  pair's exact mean log label. Reported leave-one-out, the observation being predicted
  removed from its own mean; the in-sample version runs 0.4–0.8 pp higher.
- **set-blind oracle** — the realisable version: pair means fitted on 80% of subsets,
  scored on adversarial triples from the held-out 20%. Coverage is 99.2–99.8% in every
  arm, so the fallback-to-global-mean path does no work.
- **provable bound** — majority ordering per *triple*, leave-one-out. §5's construction.
  No set-blind method beats it on the training distribution.

**Validation against §5.** On the current-corpus arm this pass returns a label-stability
ceiling of **44.18% ±0.18** against §5's independently computed mean-based set-blind
oracle of **44.25%**, and a fitted oracle of 43.86% — agreement well inside a block sd,
from a fresh sample and a separate implementation.

The provable bound reads 59.49% here against §5's 44.60%. That is a difference in
population, not a discrepancy: this pass restricts every statistic to pairs seen in ≥10
subsets, which is what makes the arms comparable to each other, and that restriction
selects well-observed dense-region triples, which are the easy ones. **The comparison
that matters is arm-to-arm within this table**, anchored on the current-corpus row.

One trap, recorded because it was hit. The first implementation tallied the majority
ordering over *adversarial* occurrences only and returned exactly 1.000 for every arm
including the current corpus — which is the tell. "Adversarial" is defined against the
straight-line ordering, which is fixed for a given triple, so conditioning on it fixes the
label and the tally becomes vacuous. The bound must be tallied over every subset
containing the triple and evaluated on the adversarial ones. Occurrences are reconstructed
from the pair observations rather than stored: the ordering of (a; b, c) in subset e is
the sign of log d(a,b) − log d(a,c), and both are already keyed by (subset, pair).

### 22g · Provenance

**Reimplementation, not a pipeline invocation.** `scripts/label_memorisation.py`
re-implements the generator accept path (`swm.generate.Generator.attempt` +
`swm.graph.build_subset_graph`) for the same reason `scripts/sweep_nr.py` does — it needs
the dense water matrix and per-attempt bookkeeping the `Generator` does not expose. It was
scored against six independently published pipeline numbers before any result above was
read:

| quantity | published | this pass | arm |
|---|---|---|---|
| acceptance | 81.77% (§21g) | 81.02% | n=250 r3000 uncapped |
| labelled pairs / accepted example | 183.5 (§21g) | 183.57 | same |
| acceptance | 19.65% (§21g) | 19.35% | current corpus |
| labelled pairs / accepted example | 23.3 (§21g) | 23.20 | same |
| longest hop | 3,192 km (§21g) | 3,220 km | same |
| candidate edges cut by the cap | 47.8% (§20f) | 47.99% | same |
| co-draw, 0–25 km | 3.33% / 56.3% (§20b) | 3.4% / 57.2% | corpus / n=250 r3000 |

The window statistic for the `winlocal` cap is precomputed per window centre as the task
note required: with radius fixed at 3,000 km there are exactly 2,117 distinct windows, so
`s_i` is a table over 2,117 pools (median 377 cities, p95 669, max 764) built once in 12
seconds, rather than a k-NN query per edge per example.

**Frame and coastline, pinned.** Vocabulary `cities_cities15000_wdedup_pop250000.parquet`,
content hash `92bfa29dc83109cd95cb8ce1e70c479f9ca6bb13e3a0332baa095f092e5ab988`, n=2,117 —
matching `runs/aug19/pins.json`. Water mask content hash
`ae5325da8683b683717ee725383d7e05024969765783753a6295e5da083a0925`. Water matrix
`runs/aug19/wetmat_pop250k_wd_full.npz`, complete (no negative entries), so zero lazy
fallbacks on every pop≥250k arm. Widening arm:
`cities_cities15000_wdedup_pop100000.parquet` (n=5,034) with
`runs/aug19/wetmat_pop100k_wd.npz`.

`pins.json` records **content** hashes from `CityIndex.hash()`, not file-byte hashes —
parquet writes are not byte-reproducible, and the docstring says so. The file-byte sha256
of the 250k vocabulary differs from the pinned string; that is expected and is not drift.
Verified by recomputing `CityIndex.hash()`, which matches exactly.

Environment: the pop≥100k arm ran under the `swm` conda environment because its water
matrix is precomputed only to 3,000 km and the lazy fallback needs `shapely`, which the
default interpreter lacks. The two environments were cross-checked on the n=250 uncapped
cell (acceptance 0.813 vs 0.818, labels per example 184.1 vs 183.6 — within seed noise).

### 22h · Code written for this pass

| file | what it does |
|---|---|
| `scripts/label_memorisation.py` | generates arms; records, per accepted subset, every labelled (source, target) observation and a sample of triples. `--precompute` builds the per-window-centre `s_i` table. `--cap-mode none` is the effectively-uncapped arm. |
| `scripts/report_label_memorisation.py` | within-pair sd, ordering flip rate, label-stability ceiling (in-sample and LOO), fitted set-blind oracle, and the §5 provable bound; block sd over three worker blocks. `--sub-obs` simulates supervising a subset of destinations; `--vocab` sets the pair-key radix for other frames. |
| `scripts/task17_table.py` | assembles the arms into the reporting table. |
| `scripts/report_gate_curve.py` | Task 18 — the gate metric as a curve against p95 hop, plus the ranking under the stated hop constraints. Re-reads existing cells; generates nothing. |
| `scripts/rule_ladder.py` | Task 19 — the nested locality/cap/water rejection ladder, per arm. |

**One defect found, in new code, before it reached a result:** the provable bound tallied
the majority ordering over adversarial occurrences only and returned 1.000 for every arm.
See §22e.

## §23 — Task 18: the gate metric, reported as a curve  [METHOD]

**The rule this replaces.** §21e showed the water-attributable share of disconnection is
monotone in cap looseness with no fixed point — 97.2% at n=20/r=3,000 with a 5,655 km
realized cap, where the length rule is inert and "water-attributable" is true by
construction. A scalar that improves as a constraint relaxes is maximised by removing the
constraint. **It is not reported as a scalar anywhere from here on.**

![The gate metric as a curve against p95 hop, and the ranking under an explicit hop constraint](runs/aug21/plots/gate_curve.png)

### 23a · The thresholds, fixed before the comparison

Where a single criterion is needed, the criterion is **share subject to explicit hop
constraints**, and the constraints are the current corpus's own values (§21g):

> **p95 hop ≤ 682 km** and **longest hop ≤ 3,192 km.**

Chosen because they make the resulting claim exactly the one the unconstrained number was
always being read as supporting — *more water-attributable than what we ship, and no
longer-hopped* — and because they are fixed by an existing artifact rather than by the
sweep being scored. **78 of 202 cells are admissible.**

α is deliberately not an axis. It is not comparable across cap definitions: the window
statistic is several times smaller than the subset statistic, so the same α means a
different cap (§21a). Realized cap in km and p95 hop are comparable; α is not.

### 23b · The curve

Every (n, radius) family traces its own monotone rise, and the families are offset from
one another by roughly a factor of three in hop length. That offset is the whole content
the scalar destroyed: **at a fixed hop budget, which configuration wins is set by n and
radius, not by cap generosity** — generosity only moves a configuration along its own
curve.

Subset-median cap, n=20, r=3,000 — the full generosity sweep, to show the shape:

| α | realized cap | p95 hop | longest hop | water share | block sd | admissible? |
|---|---|---|---|---|---|---|
| 3.0 | 942 km | 889 | 2,679 | 28.1% | ±0.26 | no |
| 4.5 | 1,414 | 1,255 | 3,369 | 53.8% | ±0.26 | no |
| 6.0 | 1,885 | 1,518 | 3,737 | 71.9% | ±0.22 | no |
| 9.0 | 2,827 | 1,801 | 4,508 | 89.5% | ±0.29 | no |
| 12.0 | 3,770 | 1,904 | 4,626 | 94.8% | ±0.19 | no |
| 18.0 | 5,655 | 1,956 | 4,867 | **97.2%** | ±0.23 | **no** |

**Not one cell of the sweep's highest-scoring family is admissible.** The scalar's winner
fails the p95 constraint by 2.9× and the longest-hop constraint by 1.5×.

### 23c · The constrained ranking

Best water-attributable share reachable inside the hop budget, per configuration:

| configuration | cap | share | block sd | p95 hop | longest hop |
|---|---|---|---|---|---|
| n=60, r=1,500 | **none** | **88.1%** | ±0.45 | 633 km | 2,107 km |
| n=60, r=1,500 | median α=18 | 84.6% | ±0.58 | 616 | 1,999 |
| n=120, r=1,500 | **none** | 80.1% | ±0.26 | 509 | 1,980 |
| n=120, r=1,500 | winlocal | 77.8% | ±0.71 | 505 | 1,980 |
| n=250, r=3,000 | **none** | 77.6% | ±0.39 | 574 | 2,630 |
| n=500, r=1,500 | winlocal | 75.9% | ±0.51 | 453 | 1,980 |
| n=500, r=6,000 | median α=18 | 75.5% | ±0.59 | 630 | 2,147 |
| n=250, r=3,000 | median α=18 | 73.6% | ±0.35 | 553 | 2,170 |
| n=20, r=1,500 | median α=3 *(current corpus family)* | 19.0% | ±0.36 | 489 | 1,401 |

The top four are separated by 10.3 points against block sds of 0.3–0.7, so the ordering is
real. Read jointly with §22, none of these is selectable: every one of them sits at n and
cap settings whose memorisation bound was not measured until §22, and the three that were
— n=250 uncapped, n=250 winlocal, n=120 — are ruled out or untested there.

### 23d · The standing rule

**Monotonicity in a free parameter is a disqualifying property for a selection metric.**
Three criteria have now failed, and it is worth recording that they failed in two
distinct ways:

| criterion | failure mode |
|---|---|
| detour-plateau criterion (§19) | monotone in a free parameter |
| water-attributable share, as a scalar (§21e) | monotone in a free parameter — 97.2% at a cap no one would ship |
| within-pair label sd (§22a) | *insensitive* in the regime it was chosen to police — flat or rising while the bound went 59.5% → 95.9% |

The first two are fixed by constraining the parameter and reporting the curve, which is
what this section does. The third is not fixable that way and is replaced outright, by the
ordering flip rate and the provable set-blind bound.

**Every headline metric from here is reported at a stated (n, radius, cap), never averaged
over a range** — a mean over a grid spanning 12.6% and 81.8% acceptance describes no
configuration that exists.

`scripts/report_gate_curve.py`; cells re-read from the existing `runs/aug19/*_cells.json`,
no new generation. Note that the figure's ranking panel shows the top 14 of the 28
admissible (n, radius, cap) combinations; the full set is in
`runs/aug21/task18_gate_curve.json`.

## §24 — Task 24: the detour filter's justification, rewritten; and the dissociation as a result  [METHOD · KEY RESULT]

### 24a · The old justification is dead, and the filter survives on a different one

The acceptance filter keeps an example only if some destination detours by ≥ τ = 1.3,
and the stated reason was that this guarantees the barrier is doing work. §20d showed
85.6% of accepted examples clear τ with water removed entirely; at n=250 / r=3,000 that
is **98.8%** (§21h). The rule certifies nothing about barriers, and at the loose-cap
operating point it certifies almost nothing at all.

**It earns its place on a different ground, and this pass measured it.** Paired arms,
identical draws, τ = 1.3 against τ = 1.0 (filter off):

| | corpus regime, τ=1.3 | corpus regime, τ=1.0 | n=250 r3000, τ=1.3 | n=250 r3000, τ=1.0 |
|---|---|---|---|---|
| acceptance | 19.38% | 24.77% | 81.01% | 81.51% |
| adversarial triples / **attempt** | 0.449 | 0.457 | 1.800 | 1.808 |
| adversarial triples / accepted example | **2.317** | 1.847 | 2.221 | 2.218 |
| accepted examples with **no** adversarial triple | **29.1%** | 41.9% | 28.3% | 28.7% |

600,020 attempts per corpus-regime arm, 120,004 per n=250 arm.

**The filter is a corpus-density rule.** At the corpus regime it costs **1.7% of
adversarial-triple yield per attempt** — the examples it discards were carrying
proportionally fewer of them — and buys a **30% relative reduction in stored examples
that are useless to the primary metric** (41.9% → 29.1%), plus 25% more adversarial
triples per stored example. That is a favourable trade in storage and in training-time
sampling efficiency. It is not a favourable trade in generation cost, because there
isn't one to make: generation cost is flat.

**And it is regime-specific.** At n=250 it rejects 0.6% of would-be accepted examples and
moves nothing measurable (0.4% of yield, 0.3 pp of useless-example share). Any
description of it should say so rather than presenting it as a general safeguard.

**Replacement text for §3.4:**

> Each accepted example must contain at least one destination whose travel distance
> exceeds its straight-line distance by a factor of τ = 1.3. This is a **density rule on
> the corpus, not a certificate about barriers**: with the water budget removed entirely,
> 85.6% of accepted examples at the corpus operating point still clear the same threshold,
> because a path through a chain of k-nearest neighbours is longer than the straight line
> whether or not anything is in the way. The rule is retained because an example with no
> detour anywhere contributes nothing to the adversarial triplet set that the primary
> metric is computed on: dropping it cuts the share of stored examples carrying no
> adversarial triple from 41.9% to 29.1% and raises adversarial triples per stored example
> by 25%, at a cost of 1.7% of adversarial triples per generation attempt. In denser
> sampling regimes it becomes inert — at n=250 with a 3,000 km window it rejects 0.6% of
> otherwise-accepted examples — so it should be understood as protecting the sparse regime
> specifically.

### 24b · Barriers decide whether you can get there; sparsity decides how far you travel

This has been carried as a caveat on the detour filter for two rounds. It is a result,
and it is stronger than either half alone.

At **n=250, r=3,000, uncapped** — p95 hop 574 km, longest hop 2,630 km, both inside the
§23a constraints — two decompositions of the same corpus, on identical paired draws at
W=50 and W=∞:

| quantity | water-caused | sparsity-caused |
|---|---|---|
| **disconnection** (source cannot reach the destination at all) | **77.6%** | 22.4% |
| **detour excess** (route length beyond the straight line, on pairs both solutions label) | 27.2% | **72.8%** |

Both hold simultaneously, and the reason they can is that they are statements about
different objects:

- **Reachability is a question about cuts in the graph.** With a loose cap the k-NN graph
  is well connected almost everywhere, so the components that remain separate are the ones
  a barrier separates. What disconnection is left *is* water.
- **Route length is a question about the density of the point set.** Every admitted hop
  is a great-circle segment between two cities; a route is long because the cities are far
  apart and few, not because the sea is in the way. Removing every barrier leaves 98.8% of
  accepted examples still detouring past τ=1.3.

The dissociation is measurable, separable, and the two halves move in **opposite
directions** under the same change of regime: going from the current corpus to n=250 /
r=3,000 / uncapped takes the water share of disconnection from 18.2% to 77.6% while
taking the water share of detour excess from 34.5% *down* to 27.2%. (That change moves n
and the cap together, so it is not an attribution to either one; the point is that a
single regime shift pushes the two quantities apart, which is only possible if they are
measuring different things.) A single "is the barrier doing work?" number cannot express
that, which is why every previous attempt to write one down produced a metric that could
be gamed.

**For the paper this replaces a caveat with a claim:** the corpus contains two independent
geometric phenomena, and the model's behaviour can be scored against each separately —
barrier structure through what it gets wrong about reachability-driven orderings, and
sparsity structure through what it gets wrong about route length. §12's water-determined /
graph-determined triple split (`water_determined_mask`) is already the instrument for the
first; nothing yet isolates the second.

`scripts/label_memorisation.py --detour-tau`, tags `t24_*`; decomposition figures re-read
from §20d and §21h, both of which were paired-draw experiments and are not recomputed here.

## §25 — Task 19 and Task 23, answered; Tasks 20–22 gated out  [CORPUS DESIGN]

### 25a · Task 19 — the rule ladder, and the answer depends on *which* cap

The three rules are nested, not orthogonal (§20g): locality first, then the cap on what
locality left, then water on what the cap left. Each fraction below is conditional on the
previous rule having passed. 3,000 windows per arm, k=6, W=50 km, `wet_max`.

| arm | pairs examined | rejected by k | rejected by the cap | rejected by water | admitted |
|---|---|---|---|---|---|
| current corpus, n∈[20,50] r∈[1.5k,6k], median α=3 | 1,901,453 | 79.0% | **48.08%** | 15.88% | 9.17% |
| n∈[20,50] r=3,000, median α=3 | 1,912,032 | 79.0% | 48.13% | 15.66% | 9.19% |
| n=50 r=3,000, winlocal | 3,672,281 | 84.5% | 35.10% | 16.41% | 8.43% |
| n=100 r=3,000, winlocal | 14,769,724 | 92.3% | 13.72% | 13.63% | 5.71% |
| n=150 r=3,000, winlocal | 31,486,332 | 94.8% | 5.92% | 11.97% | 4.33% |
| **n=250 r=3,000, winlocal** | 73,860,393 | 96.7% | **1.50%** | 10.20% | 2.95% |
| **n=250 r=3,000, median α=3** | 73,860,393 | 96.7% | **37.66%** | 4.38% | 1.99% |
| n=250 r=3,000, uncapped | 73,860,393 | 96.7% | 0.00% | 10.63% | 2.98% |

**The answer to "is the cap still doing anything" is: it depends entirely on which cap,
and the task framing assumed the wrong one.** The *window-referenced* cap decays to
1.50% of k-NN-union candidates at n=250 — near-inert, as predicted. The *subset-median*
cap still rejects **37.66%** at the same operating point, because the subset median NN
distance shrinks as n rises and the cap shrinks with it; that is §21b's treadmill,
unchanged. "The cap is inert at the new operating point" is true of `winlocal` and false
of `median`.

The 48.08% at the corpus regime reproduces §20f's 47.8% and confirms that measurement.

**On the locality/cap ordering, stated explicitly as the task asked.** k=6 rejects 79.0%
of within-subset pairs at the corpus regime and 96.7% at n=250 — but that rise is
mechanical, not evidence of binding: k-NN-union edges grow as ≈3n while pairs grow as
n²/2, so the fraction rises with n whatever k does. It does **not** contradict §20g's
"k is nearly inert", which was a statement about *marginal* sensitivity — doubling k from
6 to 12 moved acceptance 0.40 pp and the crossing tally not at all. Both are true: k
removes most pairs, and the ones it removes do not change the outcome. The conditional cap
rejection is the quantity that carries information about binding, and it is the one that
moves from 48% to 1.5%.

**Recommendation, and it is not the one the task anticipated.** The framing was that if
the cap is near-inert it "can be dropped entirely and defended as one fewer rule". Two
findings block that:

1. §22c measures the cost. Dropping the cap at the corpus's own n costs **11.7 points of
   label-stability ceiling and 8.4 points of provable bound** — a third of the total
   memorisation damage — while changing hop length not at all. The edge-rejection
   fraction cannot see this, because the cap's contribution is to make routes depend on
   which stepping stones were drawn, not to shorten hops.
2. The near-inertness is a property of `winlocal` at large n, and large n is ruled out by
   §22.

**The cap stays.** It is cheap, it is the rule that keeps routes draw-dependent, and its
edge-rejection fraction is the wrong instrument for deciding its fate.

### 25b · Task 23 — the sampling distributions

**Radius: fix at 3,000 km.** §21c showed radius saturates at ~4,000 km and returns less
long-range supervision per CPU-second beyond it (57,884 labelled pairs beyond 3,200 km per
1,000 CPU-s at r=4,000, falling to 26,945 at r=10,000), and coverage by band is nearly
invariant to radius. §22c now adds that the change is nearly free on the memorisation
axis: moving from log-uniform [1,500, 6,000] to a fixed 3,000 km costs **+2.1 points of
ceiling and +2.2 of bound**, against block sds of 0.2–0.7. Fixing it removes a
distributional confound from every future report at a price that is small and now
measured. **Adopt.**

**n: fix it, keep it at the current scale, and do not use it as a variance-injection
mechanism.** Task 23 offered three options conditional on Task 17. Scoring them:

| option | verdict |
|---|---|
| fix n, if variance at fixed n is comparable | Variance is comparable at every n tested — but variance is the wrong instrument (§22a). By the bound, no n at r=3,000 is comparable to the current corpus, including n=50. |
| drop to the largest n preserving variance | There is no such n, because variance never fails. The largest n preserving the *bound* is below the range tested. |
| vary n as an explicit variance-injection mechanism | **Not supported.** Mixing n over [20,50] against fixing it at 50, both at r=3,000 uncapped, moves the ceiling 55.27 → 57.93 (worse) and the bound 71.43 → 70.05 (better). Both shifts are 1–3 points against a 26-point n effect, and they disagree in sign. Varying n does not inject usable variance; it only makes every headline metric describe a mixture rather than a configuration. |

**Adopt: n fixed, at or below the current range, pending a vocabulary decision.** The
honest statement is that the (n, radius, cap) space does not contain a configuration that
is both better on §23's constrained gate metric and no worse on §22's bound — the two
requirements point in opposite directions along n. The axis that moved both favourably is
**vocabulary size**, which was never in the sweep and which §22d shows moving the bound
96.2% → 83.5% at fixed n=250. That is the next experiment, not another (n, radius) cell.

Recording for the methods section, as the task asked: the current corpus's n∈[20,50] and
radius∈[1,500, 6,000] are **not** the `GenConfig` defaults (n∈[20,60], radius∈[300,
3,000]) and were never deliberately chosen. Whatever is adopted should be written down as
a decision with this section as its evidence.

### 25c · Tasks 20, 21 and 22 are gated out, and what re-pointing them needs

All three were scoped to n=250 / r=3,000, which §22 rules out. Running them there would
measure a configuration that cannot ship, which is precisely what the task's own
sequencing instruction anticipated.

| task | why it is blocked | what it needs to run |
|---|---|---|
| **20** — crossing audit at the new operating point | The audit's verdicts are a function of the admitted edge set, which is a function of (n, radius, cap). At n=250 that edge set is not shippable. | A selected operating point. The audit is cheap once one exists and should be rerun the same day it is chosen. |
| **21** — does the loose cap open the ocean | Same. Additionally, §25a's recommendation is that the cap stays, so "the effectively-uncapped arm" is no longer a candidate to price. | Rerun as a *check on the selected configuration*, not as a comparison against an uncapped arm that is now off the table. |
| **22** — coastal augmentation at 44% co-draw | Its premise is the 44% co-draw at n=250, and that co-draw is the thing §22 rules out. At a co-draw the design can afford, the orphan problem §19e hit returns. | The vocabulary experiment. Widening the frame raises co-draw at fixed n *and* lowers the bound, which is the only direction in which §19e's connectivity qualifier and the memorisation defence can both be satisfied. Run Task 22 against the widened frame, not against n=250. |

**The single next experiment** is the vocabulary sweep at fixed n and radius: pop≥250k /
pop≥100k / pop≥50k at a fixed small n and r=3,000, scored jointly on §23a's
hop-constrained share and §22's provable bound. §22d has the first two points of that
curve already, at n=250.

## §26 — Tasks 25 and 26: the (n × vocabulary) grid  [CORPUS DESIGN · IN PROGRESS]

### 26-M · Methods, and three decisions that had to be made before any cell ran

**The cap cannot be held at a fixed α across vocabularies.** `winlocal`'s reference
statistic s_i is the mean distance from a city to its 4 nearest neighbours *in the window
pool*, so it shrinks as roughly 1/√V. Holding α at the 3.801 calibrated on pop≥250k
(§21a) would hand pop≥15k a cap 3.3× tighter and then charge the resulting shattering to
"vocabulary". §23a already fixed the way out — *"realized cap in km and p95 hop are
comparable; α is not"* — so α is swept, in realized-cap space, and the reported
structural row for each cell is **the most generous admissible α**, which is §23c's
"best share reachable inside the hop budget". The ladder is geometric in √2 over
300–1,697 km of realized cap; 300 km is below every cell's p95 budget by construction, so
an admissible α always exists and no cell can fail the constraint merely by being
un-bracketed.

**Every α is paired inside the draw.** One window, one subset, one source, solved at
every α and at W=50 and W=∞. The within-cell curve therefore carries no draw noise, which
matters because the whole point of the curve is to read a cell's share at a hop budget it
did not choose.

**Two matrices per frame are memmapped.** pop≥15k is 23,147 cities, so the great-circle
and water matrices are 2.1 GB each and forty workers materialising their own copies is
170 GB. Both are `.npy` read through mmap, the water one copy-on-write because
`WetMatrix` memoises its lazy tail into the array. `scripts/build_gc.py` writes the
great-circle matrix chunked — the unchunked broadcast needs four V² float64 temporaries,
17 GB for a 2.1 GB answer — and reproduces `swm.geo.pairwise_haversine_km` exactly (max
abs difference 0 km on a random 400×400 block, both frames).

### 26-P · Provenance and self-checks, run before any result was read

**Reimplementation, not a pipeline invocation** — `scripts/vocab_grid.py` merges the
structural half of `sweep_nr.py` with a multi-α inner loop, for the same reason
`sweep_nr.py` and `label_memorisation.py` are reimplementations (§22g): it needs the dense
water matrix and per-attempt bookkeeping `swm.generate.Generator` does not expose.

Four checks:

| check | result |
|---|---|
| window s-table precompute vs the §22 table (`windows_r3000_c4.npz`, pop≥250k) | `pool` and `offset` arrays **bit-identical**, s max abs difference **0.0** |
| `label_memorisation.py` after the memmap patch, arm `t17_n250_winlocal` worker 0 | **bit-identical** on every stored array |
| `report_label_memorisation.py` after the `--n-query` patch, arm `t17_ref` | **identical** on every reported field |
| `vocab_grid.py` against the published corpus cell (`val_wd` / `t15_k6`, 72,010 attempts) | see below |

The corpus-cell comparison, 72,000 attempts against the published 72,010:

| quantity | published (§20/§21g) | this pass | |
|---|---|---|---|
| acceptance | 19.50% | 19.37% | ✓ |
| co-draw 0–25 km | 3.33% | 3.33% | ✓ exact |
| co-draw 200–400 km | 1.94% | 1.94% | ✓ exact |
| realized cap | 733.3 km | 736.9 | ✓ |
| p95 hop | 682.2 km | 685.5 | ✓ |
| largest component (W=50) | 0.4677 | 0.4684 | ✓ |
| largest component (W=∞) | 0.5577 | 0.5596 | ✓ |
| candidate edges / attempt | 68.64 | 68.84 | ✓ |
| labelled pairs / accepted example | 23.3 | 23.34 | ✓ |
| detour p50, accepted | 1.774 | 1.775 | ✓ |
| accepted still detouring at W=∞ | 85.57% | 85.52% | ✓ |
| disconnection rejections, W=50 | 53,651 | 53,611 | ✓ |
| disconnection rejections, W=∞ | 43,871 | 43,384 | −1.1% |
| **water-attributable share** | **18.23%** | **19.08%** | **+0.85 pp** (see below) |
| longest hop | 3,192 km | 3,371 km | +5.6% |

Two entries need comment rather than a tick.

**The water share is 0.85 pp high, and the two implementations are provably the same
function.** Rather than argue the point from summary statistics, `vocab_grid.py` gained a
`--rng-compat` switch that consumes the RNG in `sweep_nr.py`'s order (co-draw subsample
from the main stream, source drawn after the graph build). Run at the same seed and
worker count, the two scripts agree **attempt by attempt on all thirteen recorded arrays
over 72,000 attempts** — pool size, subset size, median NN, realized cap, both statuses,
both largest components, p95 and max hop, both edge counts, reach — `n_diff = 0` on every
one. There is no implementation difference to find.

**The water-attributable share simply has a much larger sampling error than its block
bar reports.** Five independent 72,000-attempt runs of the identical configuration:

| run | 38 workers, seed 190826 (published `val_wd`) | 20 w, same seed | seed 220826 | seed 990001 | seed 771013 |
|---|---|---|---|---|---|
| water share | 18.23% | 18.51% | 19.08% | 18.62% | 18.87% |

Mean **18.66%, run-to-run sd 0.33 pp** — against a three-block bar of 0.12 pp on the same
data, so **the block sd understates this statistic's error by about 3×**. The mechanism is
§21e's: the share is a ratio whose denominator is set by water and whose numerator is set
by cap generosity, and the W=∞ numerator is far more elastic to a half-percent wobble in
the drawn subsets' density than the W=50 denominator is — across these five runs the W=50
rejection count moves by 0.13% while the W=∞ count moves by 1.1%. **Water shares in this
section are reported with a run-to-run bar where one is available, and differences under
about 0.7 pp are not read as real.** The corpus's own reference value is therefore
18.7% ± 0.3, not the 18.2% a single run happened to return.

**The wetmat precompute radius is irrelevant to the answer, only to the speed.** The same
configuration run against the 3,000 km precompute (lazy fallback for the tail) and against
the 10,000 km full matrix returns **bit-identical** results on every array. The lazy path
is exact, which is what licenses running pop≥15k against a 1,500 km precompute.

**The longest-hop threshold is not a stable statistic.** §23a fixed "longest hop ≤ 3,192
km" from a single 72,010-attempt cell, but the longest hop is a maximum over attempts, and
this pass's five worker-blocks of the *same configuration* return 3,122 / 2,986 / 3,370 /
3,069 / 2,985 km. The corpus's own configuration therefore fails the corpus's own
max-hop constraint on some seeds and passes on others. **The p95-hop constraint carries
the weight; the max-hop constraint is reported but should not be used to discriminate
between cells** — a rule of the same family as §23d's, and the fourth selection criterion
in this project to fail on a property of the statistic rather than of the corpus.


### 26a · Why the ordering freezes — three mechanisms tested, two refuted

The flip rate is the standing memorisation diagnostic (§22a), but *why* it collapses was
never measured, only asserted. The task framing's account is that at high co-draw "the
stepping stones are nearly always present and the label may sit close to the full-graph
shortest path every time" — that is, the route repeats. Three candidate mechanisms, each
measured directly on the existing pop≥250k arms:

| arm | flip rate | provable bound | within-pair sd (marginal) | **route repeats exactly** | **paired-deviation ratio** | label corr | margin (median) | sd ÷ margin |
|---|---|---|---|---|---|---|---|---|
| current corpus | 23.6% | 59.5% | 0.1614 | 15.5% | 0.906 | 0.180 | 0.2613 | 0.618 |
| n=50 winlocal | 24.6% | 58.2% | 0.2267 | 14.3% | — | — | 0.2652 | 0.855 |
| n=100 winlocal | 22.4% | 76.7% | 0.2000 | 11.1% | 0.860 | 0.260 | 0.2616 | 0.764 |
| n=150 winlocal | 8.9% | 95.5% | 0.1650 | 14.9% | — | — | 0.2727 | 0.605 |
| n=250 winlocal | 7.6% | 96.3% | 0.1180 | 20.2% | 0.870 | 0.244 | 0.2641 | 0.447 |
| n=250, pop≥100k | 17.9% | 83.4% | 0.1444 | 8.1 occ | — | — | 0.2412 | 0.599 |

**Refuted: the route does not repeat.** `label_repeat_rate` is the share of a recurring
pair's observations carrying its single most common label value — identical to floating
point, therefore the identical route. It runs **11–20% in every arm** and does not track
the flip rate at all: it is *lowest* at n=100, where the bound has already climbed to
76.7%, and the current corpus repeats routes *more* often (15.5%) than n=100 does. The
stepping-stone story is wrong as stated. Exact route repetition is rare everywhere, and
the orderings freeze anyway.

**Refuted: the two labels do not co-move more.** The obvious repair is that within one
subset the two routes share stepping stones, so a change of draw moves both labels
together and cancels out of their difference. Measured as the scatter of the difference
against the scatter of two independent labels — 1.0 means independent, below 1 means
co-moving — this is **flat at 0.86–0.91** across arms whose flip rate spans 23.6% to 7.6%,
with a within-subset label correlation flat at 0.18–0.26. Co-movement is real but constant;
it explains none of the variation.

**Refuted as stated: the margin does not grow.** The median margin of an adversarial
triple is **0.24–0.27 in every arm**, essentially a constant of the task. And the obvious
composite — marginal sd ÷ margin — does not discriminate either: the current corpus reads
0.618 with a 23.6% flip rate while n=150 reads 0.605 with an 8.9% one.

**What is left is §22a's own distinction, taken literally.** The sd in that ratio is the
*marginal* one, pooled over every window a pair appears in. The quantity the ordering
depends on is the *conditional* one — a pair's scatter across only the subsets it shares
with the other pair of its triple, window held fixed. A Gaussian check says this is the
right order of magnitude: taking the measured sd, the measured correlation and the
measured margin, the sign-change probability runs 9.5% for the corpus against 3.5% at
n=250, a ratio of 2.7 against an observed 23.6 ÷ 7.6 = 3.1. The conditional sd is now
measured directly (`paired_sd_conditional`) and reported for every arm in this section.

**Recorded as a caution.** Two plausible, mechanistically appealing explanations were
measured and both are false. Neither would have been caught by any statistic already in
the pipeline, and the second was the repair the first suggested. The instrument to trust
remains the flip rate and the bound themselves; explanations of *why* they move should be
measured before they are written down.

**The conditional scatter does discriminate, and it closes the mechanism question.**
Measured on the population the ordering is actually decided on — a pair's scatter across
only the subsets it shares with the other pair of its triple — against a Gaussian
sign-change model, z = margin ÷ sd(difference):

| arm | flip rate | marginal sd | **conditional sd** | ratio | margin | z | Φ(−z) | observed flip |
|---|---|---|---|---|---|---|---|---|
| current corpus | 23.6% | 0.1614 | **0.2432** | 1.51 | 0.2613 | 0.84 | 20.0% | 23.6% |
| n=150 winlocal | 8.9% | 0.1650 | **0.1928** | 1.17 | 0.2727 | 1.14 | 12.7% | 8.9% |
| n=250 winlocal | 7.6% | 0.1180 | **0.1568** | 1.33 | 0.2641 | 1.37 | 8.5% | 7.6% |

The marginal sd reads 0.1614 for the corpus and 0.1650 at n=150 — indistinguishable —
while their flip rates differ by 2.6×. The conditional sd separates them (0.243 vs 0.193)
and a one-parameter Gaussian model built from it lands within a few points of every
observed flip rate. **This is why §22a's retirement of within-pair sd was right and why
its stated reason was not quite the mechanism**: the marginal statistic does not fail
because it is inflated, it fails because it is *not* the conditional one and the gap
between them is not constant — the ratio runs 1.17 to 1.51 across these three arms.

One honest limitation: the conditional statistic is a pooled RMS over shared-subset
occurrences and is therefore also weighted by how often a pair appears in triples, while
the marginal one is a mean over pairs. This pass does **not** separate the conditioning
from the reweighting, and the 1.17–1.51 ratio contains both.

### 26b · Task 26 — the corrected cap is not free, and at low n it is ruinous

The task asked what fraction of the n=250 structural win came from fixing the radius and
correcting the cap rather than from n. The ladder, all at the corpus's own n ∈ [20,50],
each step reported at the most generous cap inside the §23a hop budget:

| step | acceptance | water share | largest component | p95 hop | realized cap |
|---|---|---|---|---|---|
| current corpus — r ∈ [1.5k, 6k], subset-median α=3 | 19.36% ±0.22 | 18.9% ±0.12 | 0.467 | 684 km | 735 km |
| **fix the radius at 3,000 km** — subset-median α=3 | 20.86% ±0.41 | 19.8% ±0.26 | 0.478 | 653 km | 701 km |
| **swap in the corrected (window-referenced) cap** | **6.05%** ±0.10 | **3.2%** ±0.10 | **0.238** | 648 km | 397 km |

**Fixing the radius is nearly free and slightly positive** — +1.5 pp of acceptance, +0.9 pp
of water share, and it shortens the longest hop from 3,370 km to 2,498 km. That confirms
§25b's radius decision on the structural axis as §22c confirmed it on the memorisation
axis.

**The corrected cap costs 14.8 pp of acceptance and 16.6 pp of water share at the corpus's
own n, and cuts the largest component nearly in half.** The reason is visible in the
cap-spread column: the subset-median cap has a within-subset p95/p5 spread of 1.00 by
construction, the window-referenced cap 6.6. A cap that adapts to *window* density is far
tighter than a sparse subset needs, so under a fixed hop budget it has to be run at 397 km
against the median cap's 701 km — and at that setting it shatters the graph. Run it loose
enough to match the median cap's acceptance (60.95% at a 1,589 km cap) and its p95 hop is
1,381 km, double the budget.

**Therefore none of the n=250 structural improvement is attributable to the cap
correction.** The cap correction is worth −14.8 pp at low n; the radius fix is worth
+1.5 pp; the remainder — acceptance 20.9% → 81.1%, water share 19.8% → 78.2%, largest
component 0.478 → 0.836 — is **n**, and, as §26c shows, vocabulary can substitute for
most of it. This inverts §21i's conclusion that `winlocal` is the better cap: it is better
*at large n*, and it is the worse cap everywhere the corpus currently lives.

### 26c · Task 28 — the two corpus bounds are two different arms, and one of my labels was wrong

**They were never two filterings of one measurement.** Every bound in this project is a
function of *(configuration, triple population, recurrence threshold T)*, and the two
figures differed in the first of those, not the last:

| figure | bound | T | configuration |
|---|---|---|---|
| §22b's published corpus bound | **59.49%** | 10 | n ∈ [20,50], radius **log-uniform [1,500, 6,000]**, subset-median cap α=3 |
| same arm, T lowered | **61.02%** | 2 | n ∈ [20,50], radius **log-uniform [1,500, 6,000]**, subset-median cap α=3 |
| `m_ref_r3000` | **62.02%** | 10 | n ∈ [20,50], radius **fixed 3,000**, subset-median cap α=3 |
| `m_ref_r3000`, T lowered | **62.32%** | 2 | n ∈ [20,50], radius **fixed 3,000**, subset-median cap α=3 |

**Retraction.** The claim that "the corpus-regime arms show no sensitivity to T (62.0 vs
62.3)" was wrong twice over: those two numbers are the *radius-fixed* arm, not the current
corpus, and the current corpus is **not** insensitive — it moves 59.49% → 61.02%, +1.53
points, between T=10 and T=2. The insensitivity belonged to a configuration that is not
the reference. Corrected in §13's table.

**The rule, adopted now.** No bound, ceiling or lookup-table figure is quoted anywhere
without the pair *(triple population, T)*. `report_label_memorisation.py` now writes
`recurrence_threshold_T` and `triple_population` into every result dict so the label
travels with the number rather than with the prose. The triple population throughout this
section is: *adversarial triples whose two pairs are each observed in ≥ T subsets, and
which themselves occur in ≥ 2 subsets*, scored leave-one-out over adversarial occurrences.

The three-point spread between 59.49% and 62.32% also sets the scale for reading any
bound comparison: **differences under about 3 points across arms are not interpretable
without matching T and configuration first.**

### 26d · Task 29 — the supervision reversal is real, but only at fixed compute

**The number that decides it: 170,528 labelled appearances per city at pop≥50k / n=250
against the corpus's 84,646, at the same 30,000-step budget — 2.01×, despite a 4.5× larger
vocabulary.** Recomputed independently from the memorisation shards rather than inherited
from the structural cell:

| | current corpus | pop≥50k, n=250 |
|---|---|---|
| vocabulary V | 2,117 | 9,521 |
| attempts (structural cell) | 72,000 | 72,000 |
| acceptance, structural cell | 19.36% | 77.86% |
| acceptance, memorisation run | 19.41% | 77.39% |
| attempts, memorisation run | 6,700,000 | 200,000 |
| accepted examples | 1,300,426 | 154,790 |
| labelled positions per example | 23.33 | **211.41** |
| total labelled observations | 30,342,445 | 32,723,569 |
| **appearances/city at 30,000 steps** | **84,646** | **170,528** |
| steps needed to match the corpus's total supply S₀ | 30,000 | **3,311** |
| appearances/city at fixed total supply S₀ | 84,646 | **18,821** |

The two independent estimates of labelled positions per example agree to 0.1% (structural
cell 211.44, memorisation run 211.41), and the corpus arm reproduces §19c's 85,954 to
within 1.5% — the residual is the frame, V=2,117 here against §19c's 2,092.

**Correction to a figure I quoted earlier in this batch.** The appearances-per-city figure
for pop≥50k / n=250 was first reported as ~147,600. That used 183 labelled positions per
example — the value measured at pop≥**250**k / n=250 — inherited rather than measured at
the cell in question. The measured value is **211.41**, and the correct figure is
**170,528**. Inheriting a structural constant across frames is exactly the error §26-M
warned about for the cap; it recurred here for labels-per-example.

**§19c's 1/N conclusion is not overturned; it is scope-limited.** At fixed *total
supervision* the per-city supply still falls almost exactly as 1/V — 84,646 → 18,821 for a
4.50× vocabulary, and 18,821 sits within 1% of §19c's own pop≥50k figure of 19,005. What
changed is the other axis: an accepted example at n=250 carries **9.06×** the labelled
positions of one at n ∈ [20,50] (211.41 against 23.33), so at a fixed *step* budget the
larger vocabulary is delivered 2.01× more supervision per city, not less. Both statements
are true and they answer different questions. **The decision should be read at fixed
compute**, because the step budget is what is actually paid for: at 30,000 steps and
~24 GPU-minutes per seed, pop≥50k / n=250 is the better-supervised corpus. Holding total
supervision fixed instead would mean training for 3,311 steps and discarding 89% of the
compute already budgeted.

**Supervision diversity moves the same way, and more sharply.** Distinct recurring pairs
per city, at matched total observations (30.3 M against 32.7 M):

| T | corpus, pairs | per city | pop≥50k n=250, pairs | per city |
|---|---|---|---|---|
| 2 | 532,203 | 251.4 | 5,994,238 | **629.6** |
| 5 | 395,493 | 186.8 | 2,521,525 | **264.8** |
| 10 | 298,478 | 141.0 | 639,940 | 67.2 |
| 20 | 239,260 | 113.0 | 49,190 | 5.2 |

At T=2 the selected point carries **2.5× more distinct recurring pairs per city** than the
corpus; by T=20 it carries 22× fewer. That crossover *is* the anti-memorisation property
stated in supervision terms: the same budget is spread over far more distinct pairs, each
seen far less often. It also warns that any statistic conditioned on T ≥ 10 is computed on
a subpopulation that shrinks by two orders of magnitude between the arms — which is what
Task 27 measures directly.

### 26e · Task 27 — the recurrence threshold is a reporting convention for the corpus and a selection effect at pop≥50k

**The number that decides it: the corpus's bound moves 1.60 pp across T ∈ [2, 50]; the
selected point's moves 42.29 pp and is non-monotone.** Ten thresholds, both arms, matched
total observations (30.3 M against 32.7 M). "surv%" is the share of observed pairs
surviving T; "sep" and "dens" describe the *surviving* pairs — median endpoint separation
in km, and median count of vocabulary cities within 500 km of an endpoint.

| T | corpus bound | lookup | surv% | sep km | dens | pop≥50k bound | lookup | surv% | sep km | dens |
|---|---|---|---|---|---|---|---|---|---|---|
| 2 | **61.02%** | 44.52% | 84.7% | 2,657 | 34 | **63.87%** | 48.55% | 73.0% | 1,931 | 126 |
| 3 | 60.49% | 44.45% | 75.7% | 2,402 | 34 | 63.70% | 46.21% | 55.0% | 1,700 | 124 |
| 4 | 60.78% | 44.37% | 68.7% | 2,199 | 34 | 63.26% | 43.73% | 41.4% | 1,548 | 120 |
| 5 | 59.67% | 44.30% | 63.0% | 2,041 | 34 | 61.97% | 41.02% | 30.7% | 1,453 | 113 |
| 7 | 59.48% | 44.14% | 54.7% | 1,819 | 33 | 59.79% | 37.90% | 16.7% | 1,386 | 91 |
| 10 | 59.42% | 43.86% | 47.5% | 1,626 | 32 | **57.71%** | 36.89% | **7.8%** | 1,393 | 72 |
| 15 | 60.81% | 43.00% | 41.6% | 1,471 | 33 | 58.87% | 44.08% | 2.6% | 1,126 | 70 |
| 20 | 60.18% | 41.89% | 38.1% | 1,394 | 33 | 63.98% | 58.82% | 0.6% | 835 | 71 |
| 30 | 59.79% | 40.70% | 33.6% | 1,307 | 34 | degenerate | — | 0.0% | 546 | 61 |
| 50 | 59.54% | 39.29% | 28.5% | 1,189 | 36 | degenerate | — | 0.0% | — | — |

*(all pairs, no threshold: corpus median separation 3,055 km at density 33; pop≥50k
2,312 km at density 126)*

**The curves are not parallel, so T=2 is the headline.** The corpus's bound is flat to
within 1.6 pp over a 25-fold range of T — for that arm the threshold genuinely is a
reporting convention. The selected point's is not: it falls to a minimum of 57.71% at
T=10, then rises to 63.98% at T=20 on 0.6% of pairs, then degenerates. **The T=10 figure
is the most favourable point on a curve that has one, which is exactly the hypothesis the
task stated.** Quoting it would have been quoting a minimum.

**The selection is real and the hypothesis was half right about its direction.** Raising T
at pop≥50k does select *nearer* pairs — median separation 1,931 → 835 km, while the corpus
moves 2,657 → 1,394 km over the same range — but it selects **less** dense ones, not more:
median 500 km-density falls 126 → 71, against a corpus that is flat at 32–36. The
mechanism is the one §26c's co-draw arithmetic implies: a pair recurs often when its
window pool is *small* relative to n, and at a fixed 3,000 km radius small pools are sparse
regions. So the T ≥ 10 population at a large vocabulary is a sparse-region slice — the part
of pop≥50k that most resembles the small-vocabulary corpus. That is why its bound drifts
toward the corpus's, and why it is not representative.

**Verdict at the headline threshold.** At T=2, corpus **61.02%** and pop≥50k / n=250
**63.87%**, both far below the 75% criterion. The 2.85 pp gap between them sits inside the
3-point resolution floor §26c established and is not read as a difference.

### 26f · Task 30 — the structural numbers confirmed at pop≥50k, not inherited

Re-measured at the selected point rather than carried over from pop≥250k. 72,000 attempts
each, block SD over three worker blocks, single α at the value the hop budget selected
(realized cap 1,596 km).

| | current corpus | **pop≥50k, n=250** |
|---|---|---|
| acceptance | 19.36% ±0.22 | **77.86% ±0.39** |
| water-attributable share (constrained) | 18.93% ±0.21 | **78.28% ±0.45** |
| largest-component share | 0.467 ±0.002 | **0.803 ±0.001** |
| p95 hop | 684 km ±0.5 | **494 km ±0.4** |
| longest hop | 3,370 km | **2,827 km** |
| labelled pairs / accepted example | 23.40 | **211.44** |
| lazy water lookups (72k attempts) | 0 | 124 |

**The selected point passes §23a's max-hop rule and the corpus fails it** — 2,827 km
against 3,192 km, while the corpus's own run returns 3,370 km. Both p95 hops are inside
budget. This is the one place the strict reading of §23a favours the new configuration
rather than penalising it.

**Coverage by separation band is where the gain is largest**, and it is a long-range gain:

| band (km) | 0–25 | 25–50 | 50–100 | 100–200 | 200–400 | 400–800 | 800–1600 | 1600–3200 | 3200+ |
|---|---|---|---|---|---|---|---|---|---|
| corpus | 100.0% | 100.0% | 99.9% | 99.9% | 98.2% | 92.1% | 77.5% | 51.5% | 33.0% |
| **pop≥50k n=250** | 100.0% | 100.0% | 100.0% | 99.8% | 98.3% | 95.5% | **89.5%** | **81.8%** | **73.5%** |

Beyond 1,600 km the selected point labels 82% of drawn pairs against the corpus's 52%, and
beyond 3,200 km 74% against 33%. The long-range supervision the task has wanted since §21c
is present at the selected point without a wider window.

### 26g · Task 31 — the audit, the water check, and the end of the coastal rule

**31a · The crossing audit, in kilometres.** Full-vocabulary graph, k=6, W=50 km, at each
arm's own realized cap. `margin` is W minus the narrowest over-water hop the vocabulary
offers at the narrows — positive means a legal hop exists, negative means none does.
`shore` is the larger of the two distances from the narrows to the nearest eligible city.

| crossing | corpus: conn / min wet / margin / shore | selected: conn / min wet / margin / shore |
|---|---|---|
| Øresund | Y / 21.7 / **+28.3** / 54.9 | Y / 5.1 / **+44.9** / 41.5 |
| Great Belt | Y / 32.2 / +17.8 / 105.9 | Y / 14.1 / +35.9 / 42.8 |
| Fehmarn Belt | Y / 29.6 / +20.4 / 136.2 | Y / 23.7 / +26.3 / 73.9 |
| Bosphorus | Y / 2.9 / +47.1 / 14.9 | Y / 2.6 / +47.4 / 14.9 |
| İzmit bay | Y / 2.9 / +47.1 / 11.9 | Y / 0.6 / +49.4 / 11.9 |
| **Gibraltar** | Y / 18.4 / +31.6 / **123.0** | Y / 17.0 / +33.0 / **10.7** |
| **Dover** | **n** / 50.8 / **−0.8** / 141.4 | **Y** / 37.0 / **+13.0** / 16.1 |
| Seto Inland Sea | Y / 2.7 / +47.3 / 14.1 | Y / 1.3 / +48.7 / 9.5 |
| Kanmon | Y / 7.7 / +42.3 / 6.2 | Y / 7.7 / +42.3 / 6.2 |
| **Tsugaru** | **n** / 50.1 / **−0.1** / 54.4 | **Y** / 34.8 / **+15.2** / 52.6 |
| Sunda | Y / 31.2 / +18.8 / 69.1 | Y / 30.9 / +19.1 / 69.1 |
| Bali | Y / 14.3 / +35.7 / 100.7 | Y / 6.4 / +43.6 / 30.7 |
| Johor | Y / 3.2 / +46.8 / 7.6 | Y / 2.3 / +47.7 / 7.6 |
| **Penang** | Y / 224.3 / **−174.3** / 257.1 | Y / 1.9 / **+48.1** / 5.2 |
| Mersey | Y / 2.5 / +47.5 / 4.3 | Y / 0.0 / +50.0 / 4.3 |
| Bahrain causeway | ? / — / — / — | Y / 26.0 / +24.0 / 10.0 |
| Hong Kong–Zhuhai | Y / 1.5 / +48.5 / 34.2 | Y / 1.5 / +48.5 / 4.6 |
| Irish Sea | n / 105.1 / −55.1 / 102.9 | n / 92.6 / −42.6 / 99.4 |
| **North Channel** | n / 67.6 / **−17.6** / 86.6 | n / 40.0 / **+10.0** / 77.0 |
| Taiwan Strait | n / 134.8 / −84.8 / 79.9 | n / 130.1 / −80.1 / 53.4 |
| Korea Strait | n / 79.7 / −29.7 / 150.1 | n / 68.8 / −18.8 / 142.2 |
| Florida Strait | n / 215.2 / −165.2 / 190.1 | n / 163.6 / −113.6 / 146.2 |
| **Adriatic** | Y / 163.1 / −113.1 / 167.3 | Y / 86.4 / **−36.4** / 28.6 |
| **Tyrrhenian** | **n** / 135.7 / **−85.7** / 493.2 | **Y** / 10.5 / **+39.5** / 13.8 |
| **Aegean** | Y / 114.0 / **−64.0** / 177.0 | Y / 0.9 / **+49.1** / 29.7 |
| Bering | n / — / — / 3,412 | n / — / — / 2,089 |

**17/27 connected at the corpus, 21/27 at the selected point.** Newly connected: **Dover,
Tsugaru, Tyrrhenian.** Crossings with no legal hop at the narrows fall from **11 to 5**.
Every margin improves or holds; none regresses.

**31c · The coastal augmentation rule is closed out, not rerun.** The ports it was designed
to insert enter pop≥50k on population alone — **Algeciras (121k), Calais (74k), Helsingborg
(104k), Tangier (1,035k), Messina (219k), Reggio Calabria (182k), Larnaca (72k)** — and the
shore gaps that motivated it collapse: Gibraltar 123.0 → 10.7 km, Dover 141.4 → 16.1 km,
Penang 257.1 → 5.2 km, Tyrrhenian 493.2 → 13.8 km, Aegean 177.0 → 29.7 km. §19e's orphan
problem does not arise because no node is being inserted.

The five crossings still without a legal hop — Irish Sea (−42.6), Taiwan Strait (−80.1),
Korea Strait (−18.8), Florida Strait (−113.6), Adriatic (−36.4) — are **wide-water
crossings of 87–164 km**, not missing-node problems. No coastal rule reaches them; only a
larger W would, and that is a separate decision with its own cost. **Recommendation: drop
the coastal augmentation rule from the design.**

**31b · The wet_max distribution over admitted edges — the loosened cap does not open the
ocean.** All admitted edges, 72,000 attempts per arm:

| longest single water crossing | corpus | pop≥50k, n=250 |
|---|---|---|
| 0–1 km | 3,525,683 | 54,062,513 |
| 1–2 | 30,387 | 416,034 |
| 2–5 | 70,148 | 939,367 |
| 5–10 | 111,409 | 1,090,586 |
| 10–20 | 154,367 | 1,548,647 |
| 20–30 | 111,377 | 1,180,439 |
| 30–40 | 93,014 | 870,795 |
| 40–50 | 78,602 | 737,286 |
| **exactly 50.00 (boundary)** | 32 | 3 |
| **> 50 km** | **0** | **0** |

**No admitted edge exceeds W in either arm.** The boundary bin contains a single city pair
— Zhoushan ⟷ Pengże (CN), great-circle 545 km — whose stored `wet_max` is exactly 50.000000
in float32 and is therefore admitted by `wet ≤ 50`. Checked for clipping: the matrix's
maximum is 17,063 km and values run continuously through 48–52, so 50.0 is a genuine value
at the boundary, not a clamp. The widest admitted crossing is the same pair in both arms.

### 26h · Task 32 — the selected operating point, and what the first valid training run needs

**Selected: pop ≥ 50,000 vocabulary (V = 9,521, water-aware dedup frame), n = 250,
radius = 3,000 km fixed, k = 6, W = 50 km, window-referenced cap at α = 18.95 (realized
cap 1,596 km), detour τ = 1.3, min-reach 0.5.**

Against the selection rule as written, plus the revised absolute bound criterion:

| criterion | threshold | corpus | **selected** | |
|---|---|---|---|---|
| provable set-blind bound (T=2) | ≤ 75% | 61.02% | **63.87%** | pass |
| ordering flip rate (T=10) | ≥ corpus 23.6% | 23.6% | **27.5%** | pass |
| acceptance | ≥ 19.7% | 19.36% ±0.22 | **77.86% ±0.39** | pass |
| constrained water share | ≥ 18.2% | 18.93% ±0.21 | **78.28% ±0.45** | pass |
| p95 hop | ≤ 682 km | 684 km | **494 km** | pass |
| longest hop | ≤ 3,192 km | 3,370 km *(fails)* | **2,827 km** | pass |
| appearances/city @ 30k steps | — | 84,646 | **170,528** | 2.01× |

**Every criterion passes, and two of them the current corpus does not.**

**The accuracy-labelling rule, adopted.** §5's 73.8% is *(trained on `main2k`, evaluated on
`main2k` split_A)*, three seeds, sd 0.0055. It cannot be compared against a bound computed
on any other corpus, and the comparison "model 73.8% vs bound 63.87%" is **not** available:
those are different corpora. The headroom claim can only be made after a model is trained
at the selected point and scored against the selected point's own bound. Every accuracy in
this document from here carries the pair *(trained-on corpus, evaluated-on corpus)*.

**What the first valid training run needs, in order:**

1. **Generate the corpus at the selected point.** Same generator, `GenConfig` written down
   as a decision rather than inherited (§25b's standing complaint): `n=250` fixed,
   `radius_km_lo = radius_km_hi = 3000`, cap mode `winlocal` with `c=4`, `f=max`,
   `α=18.9533` — and note that α is **frame-specific**, calibrated to a 1,596 km realized
   cap on this vocabulary; it must be recalibrated, not copied, if V changes.
2. **Model dimensions must be re-derived, not inherited.** `n_cities` goes 2,092 → 9,521,
   which is a 4.5× larger embedding table; §10z's capacity × duration grid was run at
   d_embed = 16 on 2,092 cities and its conclusions about the 16-D bottleneck do not
   transfer at face value.
3. **The pair-MLP null baseline is still missing from the scaling grid** and is required —
   §11's like-for-like requirement. Existing pair-MLP runs (`main2k_pairmlp_seed{0,1,2}`,
   `main_pairmlp_seed{0,1,2}`) are all on the old corpus and are not substitutes.
4. **Budget.** 30,000 steps × batch 256 costs ~24 GPU-minutes per seed on a Quadro RTX 4000
   (measured: 1,336 / 1,293 / 1,736 s across three seeds). A 2× step budget therefore costs
   **~24 extra GPU-minutes per seed, ~73 minutes for the standard three-seed protocol** —
   negligible against any corpus change, and it doubles appearances per city. At the
   selected point it is not needed to reach trainability, but it remains the cheapest
   available lever.

**Prediction recorded before the run, as the task asked.** §10z's depth curve — transformer
rising 0.265 → 0.752 by layer 4 while the pair MLP declines 0.341 → 0.101 — was the central
behavioural evidence for in-context assembly, and it was measured *(trained on main2k,
evaluated on main2k)*. At the selected point the set-blind bound is genuinely low and
barriers genuinely dominate disconnection (78.3% of it), so the same curve would mean
considerably more. **If it survives, it is evidence on a corpus where a lookup table cannot
produce it. If it fails, that is the more informative outcome**, because it would localise
the §11/§12 representational results to a regime where the labels were partly memorisable.
Both outcomes are worth the run; neither is currently known.

### 26i · Code written for this pass

| file | what it does |
|---|---|
| `scripts/vocab_grid.py` | the (n × vocabulary) structural grid; multi-α paired inside the draw, memmapped frames, co-draw, paired W=∞ decomposition, coverage by band, wet_max histogram. `--rng-compat` reproduces `sweep_nr.py`'s draw order for validation. |
| `scripts/build_gc.py` | chunked dense great-circle matrix as a memmappable `.npy`. |
| `scripts/task25_run.py` | three-phase driver: α calibration in realized-cap space, the grid, then the memorisation arms at the selected α. |
| `scripts/report_vocab_grid.py` | structural reporting; both admissibility readings; exact shard matching. |
| `scripts/task25_report.py` | assembles validity / structure / trainability and runs the collapse test against both candidate x-axes. |
| `scripts/task25_mem_report.sh` | the memorisation reports, one process per (frame, T). |
| `scripts/build_artifact.py` | renders `FINDINGS.md` to the published HTML mirror, figures inlined as data URIs. |

**Defects found and fixed this pass:**

| defect | consequence |
|---|---|
| `{tag}_w*.npz` shard glob over-matched `{tag}_win_w*.npz` | `g_ref_r3000` silently merged with `g_ref_r3000_win` — two different cap definitions in one cell. Caught by a shape mismatch; now matched by exact regex with an assertion that all shards share the α ladder. |
| α ladder floor set from the *mean* cap | the per-edge cap's p95/p5 spread is ~8, so a 400 km mean cap still admits edges long enough to fail the p95 budget. Three cells had no admissible rung until the ladder was extended to 141 km. |
| labels-per-example inherited across frames | reported 147,600 appearances/city instead of the measured 170,528 (§26d). |
| two unlabelled corpus bounds | 59.49% and 62.02% are different *arms*, not different thresholds (§26c). |
| two malformed markdown tables in `FINDINGS.md` | unescaped `|` in §12 and §14 broke those tables in every renderer; fixed at source. |

---

## §27 — Three prerequisites measured before generation: the pair matrix, the generation cost, and what the pipeline actually does  [CORPUS DESIGN · METHOD]

All three had been treated as settled without evidence at the *selected* frame. Two of the
three turn out fine on measurement; one carried a figure that belongs to a different
vocabulary and had been read as though it applied here.

### 27a · The pair matrix — the "complete" figure is the 250k frame, and the selected frame's matrix is 19.8% filled

**The 2,239,786 figure is `C(2117, 2)` exactly.** §21's pin — "the water matrix for the
250k water-aware vocabulary is now *complete* — all 2,239,786 pairs carry an exact
`wet_max`" — is correctly scoped **as written**, to `wetmat_pop250k_wd_full.npz`
(V = 2,117, `max_km = 25,000`, verified 0.0% sentinel). It says nothing about the selected
frame and must not be read as if it did.

The selected frame's matrix exists and is **not** complete:

| matrix | V | `max_km` | pairs `C(V,2)` | computed | at −1 |
|---|---|---|---|---|---|
| `wetmat_pop250k_wd_full.npz` | 2,117 | 25,000 km | 2,239,786 | **2,239,786 (100%)** | 0 |
| `wetmat_pop100k_wd.npz` | 5,034 | 3,000 km | 12,667,761 | 2,024,791 (16.0%) | 10,642,970 |
| **`wetmat_pop50k_wd.npy` — selected** | **9,521** | **3,000 km** | **45,319,960** | **8,977,658 (19.81%)** | **36,342,302 (80.19%)** |
| `wetmat_pop15k_wd.npy` | 23,147 | 1,500 km | 267,880,231 | 23,125,936 (8.6%) | 244,754,295 |

The cut is exact: **zero** missing pairs are shorter than 3,000 km, and every missing pair
lies in 3,000–20,014 km. So the selected frame carries an exact `wet_max` for every pair
the 3,000 km precompute covered, and a sentinel for everything beyond.

**The exact coast-distance prefilter removes none of them.** The prefilter is
`min(d_coast(i), d_coast(j)) > gc(i,j)` — sufficient because a segment of length `gc`
never leaves the disc of radius `gc` about either endpoint. On the within-10 km dedup
pairs it removed the great majority (`scripts/dedup_water_build.py`); on this job it
removes **0 of 36,342,302 (0.0000%)**, and provably so: the largest distance-to-coast in
the whole 9,521-city vocabulary is **2,421.9 km**, while every missing pair is longer than
3,000 km. The prefilter's power is a function of pair length, and these are the longest
pairs on Earth. It cannot help here at any V.

**Cost to complete it.** `wet_profile` densifies at 1 km on the fine pass, so per-pair cost
rises with length, and the missing pairs are exactly the expensive ones. Measured on this
box, 60 sampled pairs per band:

| band | s/pair | pairs/s | missing pairs | share |
|---|---|---|---|---|
| 3,000–4,000 km | 0.0148 | 67.6 | 3,027,852 | 8.3% |
| 4,000–6,000 | 0.0195 | 51.3 | 6,304,208 | 17.4% |
| 6,000–8,000 | 0.0259 | 38.6 | 6,633,540 | 18.3% |
| 8,000–10,000 | 0.0340 | 29.4 | 6,756,505 | 18.6% |
| 10,000–12,000 | 0.0438 | 22.8 | 4,954,725 | 13.6% |
| 12,000–15,000 | 0.0533 | 18.8 | 5,146,477 | 14.2% |
| 15,000–20,100 | 0.0697 | 14.4 | 3,518,995 | 9.7% |

**Validated against the one backfill actually run.** The same band rates predict the
pop≥250k full backfill at 29.3 min over 38 workers; it took **60.8 min** — so real
multi-process throughput on this 40-core box is **2.08× worse** than a warm single-process
benchmark (per-process mask load, memory contention, the sqlite merge). The pair count
cross-checks too: 1,854,941 pairs above 3,000 km in that frame against the 1,853,151
reported computed, a 0.1% difference explained by pairs already cached.

Applying that 2.08× factor:

| | core-hours | 38 workers | 64 | 128 |
|---|---|---|---|---|
| raw benchmark rate | 363 | 9.5 h | 5.7 h | 2.8 h |
| **scaled to the observed backfill** | **754** | **19.8 h** | 11.8 h | 5.9 h |

**~20 hours on 38 workers** is the honest figure for this machine (`nproc` = 40).

**Storage.** The dense `.npy` **does not grow** — it is already a full `[9521, 9521]`
float32 array at 362.6 MB and the sentinels occupy the same bytes; completing it replaces
36.3M `−1`s with measurements. What grows is the compressed mirror (65.6 MB → ~305 MB, the
constant `−1` run being what compresses today) and the shared cache: at the measured 49.8
bytes/row, merging 36.3M rows takes `wet_50m.sqlite` from **1.15 GB to ~2.96 GB**.

### 27b · Generation is *not* blocked on it — the lazy tail fires 8 times in 20,000 attempts, and never admits an edge

Measured at the selected point, 20,000 attempts, instrumented at the point of decision:

| | |
|---|---|
| candidate edges adjudicated | 18,720,112 |
| edges reaching the lazy path | **8** (0.00004%) |
| **sentinel (−1) values leaking into `adj`** | **0** |
| lazily-filled `wet_max` | min 1,269 · median 1,505 · max 2,991 km |
| of those, admitted by W = 50 | **0** |

The eight pairs the precompute missed are all ocean crossings of 1,269–2,991 km, and all
eight are rejected. This is not luck: the `winlocal` cap tightens as n rises (s is the mean
distance to the 4 nearest cities in the window pool), so at n = 250 the realized cap is
~1,600 km and the candidate set barely reaches past the precompute radius at all. The grid
shards agree — `g_pop50k_n250` logged **124 lazy lookups over 72,000 attempts across all
five α rungs**, against 1,635 at n = 50 and 254,571 for pop≥15k at n = 50.

Amortized cost: 81 lazy fills per 76,000 attempts × ~30 ms ≈ **0.03 ms/attempt, 0.4% of
the generation budget.**

> **Verdict: the matrix is incomplete, and generation is not blocked on it.** §26-P already
> established the stronger form of this — the 3,000 km precompute and the 10,000 km full
> matrix return **bit-identical** results on every array, because `WetMatrix.submatrix`
> fills every candidate pair it finds at −1 before the adjacency is decided. The lazy path
> is exact, not approximate; the 20,000-attempt check above confirms nothing leaks. **The
> ~20 worker-hours should be spent only if a future arm loosens the cap or the radius**,
> where the lazy rate rises steeply (pop≥15k at n=50: 3.5 fills *per attempt*).
>
> One caveat that is a property of the code, not the data: `vocab_grid.py` opens the matrix
> `mmap_mode="c"`, so lazy fills memoise into **private** pages and are never persisted.
> Every process repays them. At this rate that is ~1 s of wall across a full corpus run and
> not worth changing.

### 27c · Generation cost at the selected point — 7.3 ms/attempt, 9.1 ms/accepted, and n=250 wins by only 1.6×

1,000 attempts, single process, warm page cache, stages timed at the boundaries of
`Generator.attempt` (`scripts/gencost.py`; the `winlocal` cap substituted for the
subset-median cap, which `EdgeRules` does not yet implement, and the dense memmapped
matrices substituted for the sqlite `WetCache`).

**Self-check first.** Pooled over 76,000 attempts the harness returns acceptance
**77.83% ± 0.15%** against §26h's **77.86% ± 0.39%**, p95 hop **494.8 km** against 494 km,
longest hop 2,786 km against 2,827, realized cap 1,614 km against 1,596. It reproduces the
selected point.

| stage | ms/attempt | share |
|---|---|---|
| window + subset draw | 0.07 | 0.9% |
| k-NN construction (GC slice, union k-NN, median NN, `winlocal` base) | **2.32** | **31.9%** |
| cap + water filtering (candidate mask, `WetMatrix.submatrix`, W) | **2.20** | **30.2%** |
| Dijkstra | 0.82 | 11.3% |
| acceptance filter (reach + detour) | 0.03 | 0.4% |
| on-path exposure + label packing | 0.99 | 13.6% |
| *(harness instrumentation, not generation)* | *0.84* | *11.6%* |
| **total** | **7.28** | |

**Per attempt 7.28 ms; per accepted example 9.05 ms** (6.44 / 8.01 ms net of
instrumentation).

**Which effect dominates — answered.** Both were measured on the same harness, 3,000
attempts each:

| cell | ms/attempt | ms/accepted | acceptance | labels/ex | **ms/label** |
|---|---|---|---|---|---|
| corpus (pop≥250k, n=20–50, median cap α=3) | 1.11 | 5.95 | 18.7% | 23.1 | **0.258** |
| pop≥50k n=50 | 1.81 | 2.90 | 62.5% | 40.4 | 0.072 |
| pop≥50k n=100 | 2.46 | 3.52 | 69.8% | 82.8 | 0.043 |
| pop≥50k n=150 | 3.79 | 5.08 | 74.7% | 125.8 | 0.040 |
| **pop≥50k n=250 — selected** | **7.56** | **9.67** | **78.2%** | **212.3** | **0.046** |

n = 250 costs **6.8× more per attempt**, but 78.2% acceptance against 18.7% claws back
4.2× of it, so the selected point is only **1.63× more expensive per accepted example**.
Per *label* it is **5.7× cheaper**. Neither effect dominates outright; the n cost wins by a
factor of 1.6 and loses decisively once labels are counted.

The n-scaling is where the cost sits: k-NN construction goes 0.34 → 3.10 ms across
n = 50 → 250 (9.1×, the `argpartition` over an n² matrix), while Dijkstra goes 0.35 → 0.91
ms (2.6×) and stays under 12% of the budget throughout. **Dijkstra was never the
expensive part.** The task framing had this backwards.

**Throughput and worker count**, measured by running independent processes on this 40-core
box:

| workers | attempts/s | accepted/s | per-worker efficiency |
|---|---|---|---|
| 1 | 122 | 95 | 100% |
| 20 | 1,833 | 1,427 | 75% |
| 38 | 2,206 | 1,717 | 48% |

**20 workers is the efficient point; 38 buys 20% more absolute throughput for 90% more
processes.** Use 38 for a one-off, 20 if anything else needs the box.

Cold cache matters and is worth stating: the first process off disk paid **14.0 ms/attempt**
against 7.3 warm, entirely in page faults on the 362 MB `gc` and `wet` memmaps and the
57 MB window tables. Workers should be started against a warmed cache. The dense
great-circle matrix is worth about 10% (7.28 ms vs 8.04 ms recomputing haversine per
subset) — a real but small dependency.

### 27d · The pipeline pre-generates and saves. It does not draw fresh per batch.

**Read from source, unambiguous:**

- `scripts/build_dataset.py:113` is the **only** site that constructs a `Generator`. It
  writes padded `shard_*.npz` files with JSON provenance sidecars (`generate.write_shard`).
- `scripts/train_model.py:67` calls `load_corpus(EXAMPLES / args.tag)`, which globs
  `shard_*.npz` and concatenates them **into memory** as fixed arrays.
- `train.fit` runs `while step < steps: for batch in iter_batches(corpus, train_idx, …)`,
  and `iter_batches` yields **arrays of indices into that fixed corpus**. There is no
  generation call anywhere in the training path.

So: **examples are pre-generated and saved; window centres are not re-drawn, and each saved
example is presented many times.** `main2k` is 787,500 examples (`generation_summary.json`,
acceptance 19.216%, 4,098,082 attempts); `eval_frac = 0.10` leaves 708,750 in training:

| steps | presentations | **epochs over the saved corpus** |
|---|---|---|
| 30,000 | 7,680,000 | **10.8** |
| 60,000 | 15,360,000 | **21.7** |
| 120,000 | 30,720,000 | **43.3** |

**This settles the reading of the 44–62% gap.** The gap in §10z is measured on the 120k
runs — **43 presentations of every training example**. Per-example memorisation is fully
available, and "data-limited" is the correct diagnosis. But the gap is **example-level**,
not pair-level, and the distinction matters: Split A held-out is *other examples from the
same generator*, so what is being memorised is a specific (subset, source) draw — a much
larger object than a pair. The pair-level claim is tested by Split B, and Split B does not
show the damage: **0.7388 against A's 0.7400 at baseline, and 0.8930 against 0.8824 at
`big`** — B is *higher* at the scaled end. The saved corpus makes example-level
overfitting possible and the numbers show it; it does not resurrect the lookup-table
defence, which §22 killed on other grounds.

### 27e · Fresh-per-batch at the selected point costs less than the training it feeds

At 1,717 accepted/s on 38 workers, against a training cost re-derived for the selected
point (see the caveat below):

| steps | examples | generation, 38w | generation, 20w | training (6×) | training (8.68×) |
|---|---|---|---|---|---|
| 30,000 | 7,680,000 | **1.24 h** | 1.49 h | 2.40 h | 3.47 h |
| 60,000 | 15,360,000 | **2.48 h** | 2.99 h | 4.80 h | 6.94 h |
| 120,000 | 30,720,000 | **4.97 h** | 5.98 h | 9.60 h | 13.89 h |

As a streaming producer the generator **keeps up with 2.8× headroom**: the GPU needs 614
examples/s at the selected point and 38 workers supply 1,717. Double-buffered against
training, fresh-per-batch is close to free in wall-clock, and it costs CPU that is
otherwise idle during a GPU run.

For comparison, the **current** behaviour — generate once, reuse — is a one-off **7.6 min**
on 38 workers for a 787,500-example corpus (19.4 min for 2M). `main2k_max` actually took
5.4 min on 32 workers with a 99.99%-warm sqlite cache, so the harness estimate is the right
order.

> **The ~24 GPU-min/seed in §26h does not transfer, and this is the larger cost item.**
> That figure was measured at n ≈ 35 on 2,092 cities. The selected point is n = 250 on
> 9,521, and sequence length enters the transformer directly. Measured on CPU with the real
> `SetTransformer` (d_embed 16, d_model 128, 6 layers, batch 256): **0.336 s/step at n=35
> against 2.920 s/step at n=250 — 8.68×**, which matches the analytic per-token count
> (FFN-dominated, so ≈ 1.27 × 250/35 = 9.1×). On GPU the n=35 config is partly
> launch-latency-bound, so the true ratio is **lower** — I estimate 6–9× but **could not
> measure it**: CUDA does not initialise on this box (`nvidia-smi` sees three Quadro
> RTX 4000s, torch returns `invalid device ordinal`; `pipeline.sh` runs training on
> `gpusrv07`). At 6–8.68×, 30k steps costs **2.4–3.5 GPU-hours per seed**, and the standard
> three-seed protocol **7–10 GPU-hours** — not the ~73 minutes §26h's budget paragraph
> implies. **This should be measured on the GPU host before the budget is committed.**

### 27f · What this changes

1. **Do not build the complete matrix now.** It costs ~20 worker-hours and ~1.8 GB of
   sqlite, and it changes no result at the selected point. Revisit only if the cap or
   radius loosens.
2. **Generation is not the bottleneck in either regime** — 7.6 min one-off, or 1.24 h
   streaming against ≥2.4 h of training at 30k steps.
3. **Training cost is the open item**, and the number of record is measured on the wrong
   configuration.
4. **The corpus is saved and reused**, so the 44–62% gap is example-level memorisation over
   43 epochs. Fresh-per-batch would remove that mechanism by construction and is affordable
   — but it changes what the splits mean: Split A becomes automatic, and Split B's pair mask
   would have to be applied at draw time rather than to a fixed corpus.
5. **`EdgeRules` still has no `winlocal` cap mode.** The selected operating point cannot be
   generated by `scripts/build_dataset.py` as it stands — the cap lives only in
   `scripts/vocab_grid.py` and `scripts/sweep_nr.py`. This is the actual blocker on
   generation, and it is a code gap, not a data gap.

### 27g · Code written for this pass

| file | what it does |
|---|---|
| `scripts/gencost.py` | stage-timed reimplementation of the generator accept path at the selected point; `--frame`, `--cap-mode`, `--gc-mode` for the corpus-regime and dense-vs-haversine comparisons; reports lazy-fill counts and the realized cap. Reproduces §26h's acceptance, p95 hop and cap. |

## §28 — `winlocal` in the production generator, the recalibrated α, and the two measurements the budget was waiting on  [CORPUS DESIGN · METHOD · INFRASTRUCTURE]

§27f closed on five items. This section discharges four of them: the `winlocal` cap is
now in `EdgeRules` and `scripts/build_dataset.py` reproduces the selected operating
point end to end; α is recalibrated for the frame *and the code path* rather than
inherited; generation is fresh-per-batch; and the training cost is measured on the GPU
host instead of extrapolated. The fifth — build the complete pair matrix — was not done
and should not be, for the reasons §27f gives.

### 28a · The port exposed two defects that the sweep harnesses did not have

`winlocal` now lives in `swm.graph`: `EdgeRules` gains `cap_mode`, `cap_c`, `cap_f`, and
the scalar `alpha * median_nn_km` becomes `cap_matrix(...)`, an [n, n] array in both
modes. The window statistic `s_i` is not derivable from the subset — that is the whole
point of the mode — so it is supplied by the caller as `s_win`, computed once per window
by `swm.generate.Generator` and read from the precomputed table where one exists.

**Equivalence, checked rather than assumed.** Against `scripts/sweep_nr.py`'s
`s_window`/`f_matrix` on the real pop≥50k geometry, over 395 draws at n=250:

| check | result |
|---|---|
| `window_scale` vs `sweep_nr.s_window` | max abs difference **0.0 km** — bit-identical |
| precomputed table vs fresh recompute | max abs difference **5.7 × 10⁻⁵ km** (float32 storage) |
| `cap_matrix` and `candidate_mask` vs the reference formula | **bit-identical on every draw** |
| all four reductions (`max`/`min`/`arith`/`geo`) | match |

Two defects surfaced that exist only on the production path, because the harnesses
never used it. **Both would have produced a plausible corpus with wrong numbers in it.**

**1. The window floor is not the subset size.** `GenConfig` had one knob, `n_min`, doing
two jobs: the smallest subset to draw, and the smallest window worth drawing from. The
harnesses keep them separate (`--n` target, `--n-min` floor, default 20) and the subset
is `min(n, len(pool))`, so a window holding fewer cities than the target yields a
*smaller subset* rather than no example. Setting `n_min = n_max = 250` in the production
generator instead rejects every window under 250 cities. At the operating point that
silently drops **79 of 9,521 centres (0.8%)** — and they are the sparsest windows,
median pool 59, carrying by far the largest caps. Measured effect: the realized cap at
α = 1 comes out **83.22 km instead of 84.10, 1.4% low**, and acceptance moves with it.
`GenConfig` now has an explicit `pool_min`, and `min_pool` is recorded in the corpus
metadata rather than inferred.

**2. The water cache was being addressed in the wrong id space.** §19 recorded that
`WetCache` is keyed on the row index of the *full* frame, that every population-threshold
vocabulary used to be a prefix of it so the two coincided by accident, and that a
non-prefix frame must carry `global_id` and pass *that* to the cache. The fix was applied
to `scripts/attempt_log.py` and never to the library. The selected operating point is on
a water-aware dedup frame, which is exactly the non-prefix case. Measured on 4,000 random
pop≥50k pairs, comparing each key's stored `gc_km` against the true haversine:

| keying | matches | **mismatches** | absent |
|---|---|---|---|
| `global_id` (correct) | 783 | **0** | 3,217 |
| row index (what `Generator` passed) | 2 | **764** | 3,234 |

Of the lookups that found a row, **99.7% would have returned another city pair's water**
— plausible values, wrong pair, no error raised — and the ~80% that missed would have
written wrong-keyed rows into the shared 1.15 GB cache, corrupting it for every other
frame. `WetCache.for_frame` now selects the key space and the matching coordinate table
(`wetkey_coords.npz`), asserting that every city in the frame sits where the key table
says; `Generator` maps subset rows through `cache_ids`.

> Neither defect is visible in `vocab_grid.py`, `sweep_nr.py` or `gencost.py`: they read
> a dense per-frame `wet_max` matrix indexed by local row, and they set the floor
> separately. **The harness being right is not evidence that the pipeline is**, which is
> the argument for the reproduction test below rather than for trusting the port.

### 28b · α recalibrated for the frame and the code path — 19.0247, realized cap 1,603 km

α is a multiplier on a reference statistic that changes with the frame, so it is never
comparable across vocabularies (§23a) and the *realized cap in km* is what is held
fixed. §26h's ladder top is 1,600 km and `α = 1600 / base`, where `base` is the mean cap
over locality edges at α = 1.

It is not transferable across **code paths** either, which is the part §26h's note did
not anticipate: `vocab_grid.py` reads great-circle distances from a dense precomputed
matrix and `swm.generate` recomputes them per subset with `pairwise_haversine_km`, which
moves the locality edge set slightly and so moves the mean.

Measured through the production generator, 20,000 attempts / 19,997 graphs at α = 1
(`scripts/calibrate_alpha.py`):

| | base cap at α=1 | α for a 1,600 km cap |
|---|---|---|
| `vocab_grid.py` (§26h, inherited) | 84.4182 km | 18.9533 |
| **`swm.generate` (production, this pass)** | **84.1013 ± 0.1846 km** | **19.0247 ± 0.0418** |

The two differ by 0.38%, which is **1.7 standard errors** — so the recalibration largely
*confirms* the inherited value rather than overturning it. That is the useful outcome:
the number is now the generator's own, measured, with an error bar, instead of carried
across a code boundary on the assumption that nothing changed.

**Reproduction of the selected point, end to end through `scripts/build_dataset.py`**
(12,000 examples, 15,399 attempts, α = 19.0247):

| quantity | §26h (sweep harness) | §27c (`gencost.py`) | **`build_dataset.py`** |
|---|---|---|---|
| acceptance | 77.86% ± 0.39% | 77.83% ± 0.15% | **77.93% ± 0.33%** |
| p95 hop | 494 km | 494.8 km | **494.0 km** |
| realized cap | 1,596 km | 1,614 km | **1,603 km** |
| longest hop | 2,827 km | 2,786 km | **2,786 km** |

**The realized cap is 1,603 km** — the number the operating point should be quoted by
from here, replacing 1,596. `tests/test_winlocal.py` asserts acceptance and p95 hop
against §26h's figures with tolerances set from the published uncertainty (±2 pp, ±20 km),
plus 15 unit tests covering the cap algebra, the n-invariance property the mode exists
for, and the two defects above. Generation runs at **81.9 accepted examples/s** in a
single process with a warm cache.

### 28c · Training cost, measured on gpusrv07: 163 ms/step, and three seeds at 30k steps cost 4.1 GPU-hours

§26h budgeted ~24 GPU-min/seed from a measurement at n≈35 on 2,092 cities; §27e showed
that figure does not transfer, put the n=35→n=250 penalty at 8.68× on CPU, estimated
6–9× on GPU and **could not measure it**. Measured now on gpusrv07 with the real
`SetTransformer` forward + `masked_mse` + backward + grad-clip + `opt.step()`, batch 256,
50 timed steps after 15 warmup (`scripts/bench_step.py`):

| configuration | ms/step | examples/s | params |
|---|---|---|---|
| n=35, V=2,092 (§26h's measurement point) | **33.56** | 7,628 | 1,225,793 |
| **n=250, V=9,521 (selected point)** | **163.08** | **1,570** | 1,344,657 |

**The GPU ratio is 4.86×, below §27e's estimated range of 6–9× and well below its CPU
figure of 8.68×.** The reason is the one §27e suspected but could not confirm: at n=35
the GPU is partly launch-latency-bound, so the small configuration is slower than its
token count implies and the ratio compresses.

| step budget | per seed | **three seeds, sequential** | three seeds, 3 GPUs in parallel |
|---|---|---|---|
| 30,000 | 1.36 h | **4.08 h** | 1.36 h |
| 60,000 | 2.72 h | **8.15 h** | 2.72 h |
| 120,000 | 5.44 h | **16.31 h** | 5.44 h |

This is **cheaper than §27e's projection of 7–10 GPU-hours for three seeds at 30k**, and
the reason is hardware, not method: gpusrv07 holds four **RTX 4000 Ada** (sm_89, 20 GB),
not the Quadro RTX 4000 (Turing, 8 GB) that §26h measured on and that gpusrv11 has. The
seeds are independent, and with four GPUs the standard three-seed protocol costs **one
seed's wall-clock**.

### 28c-i · The local CUDA failure is a dead GPU, and it needs root

Diagnosed rather than worked around. On gpusrv11 `nvidia-smi` reports three healthy
Quadro RTX 4000s and torch reports `device_count() == 3`, but `cuInit(0)` returns **101,
invalid device ordinal**, so every CUDA call fails and `CUDA_VISIBLE_DEVICES` does not
help — masking happens *after* `cuInit`, which has already failed.

| evidence | reading |
|---|---|
| `lspci` shows **four** Quadro RTX 4000 (3d, 60, b1, da) | the box has four |
| `/proc/driver/nvidia/gpus/` lists **all four**, including `0000:b1:00.0` | the kernel driver has all four registered |
| `nvidia-smi -L` lists **three** — b1 absent | b1 does not enumerate |
| opening `/dev/nvidia2` returns **EIO**; 0, 1, 3 open fine | one device node is dead |
| kernel module and `libcuda.so` both 580.159.04 | not a driver/userspace mismatch |

The GPU at **`0000:b1:00.0`** is registered but unhealthy, `cuInit` enumerates it, and it
fails the whole process. **This is not fixable from user space** — the remedies are
`nvidia-smi -r -i <idx>`, a PCI unbind/rebind of `0000:b1:00.0`, or a reboot, and all
need root, which this account does not have (`sudo` requires a password). Filed here
rather than left as "CUDA is down": the fix is a one-line request to whoever administers
gpusrv11, and until then `pipeline.sh`'s existing default of `gpusrv07` is correct and
should stay.

### 28d · Fresh-per-batch generation — implemented, and the 2.8× headroom does not survive measurement

**What changed.** `swm.stream` generates training batches on demand from a pool of
worker processes; `swm.train.train_stream` consumes them. Window centres are fixed once
and split into train / held-out; subsets, sources and labels are drawn fresh every
batch. No example is ever seen twice, so the example-level memorisation §27d measured at
**43.3 epochs** is removed by construction rather than bounded by argument.

Holding the *centres* fixed rather than resampling them is what makes the held-out set
mean something. Two frozen eval sets are drawn once and shared by every seed and every
architecture:

| eval set | drawn from | the question it asks |
|---|---|---|
| `seenwin` | training centres | windows trained on, subsets and labels never seen — what Split A was reaching for, without the 43 epochs that made it ambiguous |
| `heldwin` | held-out centres (10%) | regions never trained on at all — strictly harder, and only available once centres are the fixed object |

Split B is **not** carried over. Under fresh generation a pair mask has to be applied at
draw time rather than to a fixed corpus; calling the result "Split B" would be exactly
the §26c error of quoting one label for two different arms.

**Throughput, measured on both hosts.** §27e projected 2.8× headroom from 1,717
examples/s on 38 workers against a GPU demand of 614/s. **Both halves of that ratio have
now been measured and both moved:**

| | examples/s | per worker | GPU demand | **headroom** |
|---|---|---|---|---|
| §27e, projected (38 workers) | 1,717 | 45 | 614 | 2.8× |
| gpusrv11, 20 workers, 40 cores idle | 2,165 | 108 | 1,570 | **1.38×** |
| **gpusrv07, 20 workers, 20 cores** | **1,672** | **84** | **1,570** | **1.07×** |

The demand rose because the GPU is 2.6× faster than §27e assumed (163 ms/step, §28c),
not because generation got slower — per worker it is nearly twice §27e's figure. **The
consequence is a scheduling constraint, not a blocker:**

1. **One training run at a time is fed, with almost nothing to spare.** At 1.07× on
   gpusrv07 the generator and the GPU are matched to within 7%, so any CPU the trainer
   itself takes comes straight out of the margin.
2. **Three concurrent seeds are not possible under fresh-per-batch.** Three GPUs would
   demand 4,710 examples/s against a supply of 1,672. The three-seed protocol must run
   **sequentially** — 4.08 h at 30k steps rather than the 1.36 h that three parallel
   GPUs would give on a saved corpus. That is the real price of fresh-per-batch, and it
   is a wall-clock price, not a compute one.
3. **gpusrv11's 40 idle cores are the obvious slack** — its GPUs are dead (§28c-i) so
   its CPUs are otherwise doing nothing — but using them needs cross-host streaming,
   which is new machinery and was not built.

**The water cache must be on local disk.** The first gpusrv07 run sat at 25% iowait with
every worker in uninterruptible sleep: 20 processes reading a 1.15 GB sqlite over NFS.
Copying it to `/tmp` (7.7 s) moved the workers from D-state to 100% CPU and is the
difference between the 1,672/s above and effectively zero. Workers open the cache
**read-only** (`WetCache.readonly`) — misses are still computed correctly and memoised
in-process, but nothing is written, so the 20-concurrent-writers-on-NFS hazard of §2.3
cannot arise. At the operating point the hit rate is 100.0%, so this costs nothing.

### 28e · Step count: 60,000, chosen from the measured cost and the duration curve

The two inputs, and what each one rules out.

**Duration is the largest single lever and has not saturated.** §10z: 30k → 120k is worth
+5.9 to +7.8 points of adversarial accuracy in *every* configuration on the grid, and
§13 already records the retraction of "the run is converged" — 30k is **materially
under-trained**, with `long60k` (d_embed 16, 60k steps) reaching 0.8000 against the 30k
baseline's 0.7400. So 30k is ruled out on evidence, not on taste: it is the setting
whose inadequacy is the best-documented fact in the grid.

**What 60k buys against 120k.** Of the +5.9 to +7.8 available between 30k and 120k, the
60k checkpoint captures **+6.0** — roughly 75–85% of it — for half the compute. The
marginal points between 60k and 120k are the expensive ones.

**Cost, from §28c and §28d.** Sequential, because fresh-per-batch cannot feed concurrent
seeds:

| steps | per seed | 3 seeds | + pair-MLP null | total wall |
|---|---|---|---|---|
| 30,000 | 4.24 h | 12.7 h | ~2.7 h | ~15 h |
| **60,000 — chosen** | **8.48 h** | **25.4 h** | **~5.3 h** | **~31 h** |
| 120,000 | 16.96 h | 50.9 h | ~10.6 h | ~62 h |

(At `big`. The null is generation-bound rather than GPU-bound, so its wall-clock is
above its 2.76 h of GPU time; see §28d-ii.)

Measured step time for the *baseline* config in the streaming regime was ~210 ms against 163 ms GPU-only — the difference is batch collation, queueing and the periodic eval, not
generation stall, which held at 0.6% over the smoke run.

**One argument that does *not* transfer, and it is the interesting one.** §10z's reason
for caution about long runs was that the 120k models had entered a data-limited regime —
train MSE 0.0045–0.0071 against held-out 0.0120–0.0141, a 44–62% gap — and its
recommendation was "further scaling should add examples rather than parameters". §27d
identified that gap as example-level memorisation over 43.3 epochs. **Fresh-per-batch
removes exactly that constraint**: 60,000 steps × 256 is 15.36M examples, every one of
them distinct, so the corpus can no longer be memorised and the gap that argued for
stopping cannot form. If anything this argues for going *longer* than the old grid did,
and 60k should be read as the cost-limited choice rather than the evidence-limited one.

**Architecture: `big` — d_embed 64, d_model 256, 8 layers, 8 heads, d_ff 1024.**
This is not a free choice and an earlier draft of this section got it wrong. §10z
records that every representational result in §6–§12 was measured on the *baseline*
config, that the baseline is the weakest of the eight runs on its grid, and that **"the
embedding null, the depth curves, the transfer matrix and the behavioural reconstruction
all require rerunning on `big` before any of them is defensible in a paper"**. §13
carries the same statement as a standing correction: all probe and reconstruction
results are provisional pending that rerun.

The draft argued for keeping d_embed 16 "so the depth curve stays comparable to §10z's".
That reasoning is inverted: **§10z's depth curve is itself the thing that needs
redoing on `big`**, so reproducing it on the baseline would have carried a provisional
number onto a new corpus and settled nothing. The run was launched at the baseline
config, caught before it reached 2,000 steps, and relaunched.

| config | params @ V=2,092 | params @ V=9,521 | ms/step (gpusrv07, batch 256, n=250) |
|---|---|---|---|
| baseline (d16, 128×6) — **wrong** | 1.23M | 1,344,657 | 163.1 |
| **`big` (d64, 256×8)** | 6,469,633 (§10z's "6.47M") | **6,945,089** | **508.7** |

The embedding table carries the difference at the new vocabulary: 133,888 → 609,344,
while the body is 6,335,745 either way. Budget-matched pair-MLP null: hidden **1748**,
6,951,089 params (0.09% of the transformer's), **165.3 ms/step** over ~54,000 pairs.

**§26h item 2 — re-deriving model dimensions for a 4.5× larger embedding table — is
still open.** `big` is §10z's configuration carried over, not a fresh derivation at
V=9,521; §10z's own finding that d_embed is roughly an order of magnitude cheaper than
body capacity suggests the right configuration at this vocabulary may be different again.

### 28f · Code written for this pass

| file | what it does |
|---|---|
| `src/swm/graph.py` | `EdgeRules` gains `cap_mode`/`cap_c`/`cap_f`; new `cap_matrix`, `reduce_pair`, `window_scale`; `candidate_mask`, `build_adjacency` and `build_subset_graph` take `s_win`; `SubsetGraph` carries `realized_cap_km`. `from_meta` defaults old shards to `median`. |
| `src/swm/generate.py` | `WindowScales` (precomputed per-centre pool and `s_i`, with a `verify` that recomputes from scratch); `GenConfig.pool_min` separated from `n_min`; `Generator` takes fixed `centres`, maps subset rows through `cache_ids`, and tallies the realized cap and hop distribution. |
| `src/swm/geo.py` | `WetCache.for_frame` selects the key space and coordinate table for prefix vs non-prefix vocabularies; `WetCache.readonly` for streaming workers. |
| `src/swm/stream.py` | fresh-per-batch generation: `StreamSpec`, `FreshBatches` (spawned workers, bounded queue, `stall_fraction`), `split_centres`, `draw_frozen_eval`, `corpus_from_packed` so frozen eval sets are scored by the existing `Corpus` machinery. |
| `src/swm/train.py` | `train_stream`, `evaluate_frozen`, `fit_label_stats`, `_tensors_stream`. |
| `src/swm/baselines.py` | `train_pair_mlp_stream` — the §11 null under the identical fresh-per-batch regime. |
| `scripts/calibrate_alpha.py` | solves α for a target realized cap through the production generator; reports the base cap with a standard error. |
| `scripts/bench_step.py` | s/step for the real training step at a stated (n_cities, n, batch), with the three-seed budget table. Synthetic inputs — shapes are what step time depends on. |
| `scripts/bench_stream.py` | streaming throughput and the headroom against a measured GPU step time. |
| `scripts/train_fresh.py` | training entry point at the operating point; draws and freezes the two eval sets and the triplet exams, exports them in corpus-shard layout. |
| `scripts/build_dataset.py` | `--cap-mode/--cap-c/--cap-f`, `--window-scales`, `--pool-min`, `--cities-path`; reports realized cap and p95 hop. |
| `scripts/probe_residual.py` | `--run-dir`/`--pairmlp-dir`, so the depth curve can be run on a streamed model whose eval tag and run name differ. |
| `tests/test_winlocal.py` | 15 unit tests plus the end-to-end gate that `build_dataset.py` reproduces §26h's acceptance and p95 hop. |

### 28g · Open items

1. **§26h item 2 — model dimensions — is still open.** Deliberately not folded into this
   pass (§28e).
2. **Split B has no fresh-per-batch analogue yet.** It needs a pair mask applied at draw
   time; the old Split B does not carry over and must not be quoted as if it did.
3. **gpusrv11's CUDA needs a root-level GPU reset** (§28c-i). Until then it is a 40-core
   CPU box, which is what it was used as here.
4. **`FreshBatches` leaks its workers when the parent is hard-killed** (§28d-ii),
   silently degrading whatever runs next on that host. Needs a `SIGTERM` handler;
   `.scratch/reap_orphans.sh` is the interim measure.
5. **Cross-host streaming is the obvious next efficiency win** — gpusrv11's idle cores
   would lift the 1.07× headroom enough to run seeds concurrently — and does not exist.
6. **Do not build the complete pair matrix.** Unchanged from §27f, and this pass gives no
   new reason to revisit it.

### 28d-i · Under load the headroom is worse than the isolated benchmark: generation halves

The 1,672 examples/s of §28d was measured with the generator as the *only* thing on the
box. It is not what a training run sees. Measured during the pair-MLP null (20 workers
plus the trainer on 20 cores), the consumer's stall fraction climbs as the queue buffer
drains and then settles:

| step | stall fraction | instantaneous rate |
|---|---|---|
| 100 | 0.1% | (buffer still full from startup) |
| 300 | 24.9% | — |
| 400 | 38.1% | — |
| 500 | **46.9%** | ~320 ms/step ≈ **800 examples/s** |

**Generation delivers ~800 examples/s under load, roughly half the isolated figure**,
because the 20 workers and the training process are contending for 20 cores. Against the
transformer's 1,570/s demand that is a **headroom of ~0.5×** — generation is the
bottleneck, not the GPU, and the step time is set by the CPU.

Two consequences, and the first one corrects §28d:

1. **The startup transient is misleading and must not be read as the steady state.** The
   bounded queue (8 batches × 20 workers) fills during the ~2 min of worker startup, so
   the first few hundred steps run GPU-bound at a stall near zero. §28d's smoke figure of
   0.6% over 400 steps was measured entirely inside that transient. The number to quote
   is the settled one.
2. **Wall-clock for the run protocol roughly doubles**, from the ~14 h of §28e to
   **~21 h** for the pair-MLP null plus three transformer seeds at 60k steps. The compute
   figures in §28c are unaffected — the GPU still costs 8.15 GPU-hours for three seeds —
   but the GPU now spends about half its time idle, which is a scheduling loss, not a
   compute one.

This makes open item 4 — moving generation to gpusrv11's 40 otherwise-idle cores — the
single highest-value piece of unbuilt infrastructure in the pipeline, worth roughly a 2×
wall-clock reduction on every training run from here.

### 28d-ii · At `big` the bottleneck moves back to the GPU, and two earlier numbers were measured wrong

§28d and §28d-i were both measured against the *baseline* config, and the config was
wrong (§28e). Redone at `big`, the picture inverts:

| | GPU demand | generation supply (20 workers) | headroom |
|---|---|---|---|
| baseline (163.1 ms/step) | 1,570 ex/s | 1,628 ex/s | 1.04× — generation binds |
| **`big` (508.7 ms/step)** | **503 ex/s** | **1,628 ex/s** | **3.24× — the GPU binds** |
| pair-MLP null (165.3 ms/step) | 1,549 ex/s | 1,628 ex/s | 1.05× — generation binds |

**Fresh-per-batch is free at `big`.** §28d's conclusion — "generation is the bottleneck,
three seeds cannot run concurrently" — was an artifact of the wrong model being fast. The
transformer stages now have 3.2× slack. Only the pair-MLP null remains
generation-bound, because its step is a third of the transformer's while it consumes the
same 256 examples.

**A measurement error, and a process bug behind it.** §28d-i attributed a halving of
throughput under load to worker/trainer CPU contention. That was measured while **20
orphaned generation workers** from a killed benchmark were still alive — daemon children
reparented to init, because SIGTERM on the parent skips the `atexit` handler that would
have terminated them. Re-measured on a clean box, isolated throughput is **1,628 ex/s**
against the 1,672 measured with the orphans present: **within noise, so the orphans did
not materially skew it and §28d's supply figure stands.** The under-load figure was taken
with both the orphans and the trainer running, so it could not be attributed at the
time.

**It has since been reproduced cleanly, and the effect is real — the orphans were not
the cause.** The `big`-config pair-MLP null, running with no orphans present, settles at
**~301 ms/step against its 165.3 ms of GPU time**, i.e. an effective supply of **~850
examples/s** against 1,628 measured in isolation. So worker/trainer contention on 20
cores does roughly halve generation throughput, exactly as §28d-i claimed; what was wrong
was the attribution, not the number. §28d-i's figure is **reinstated**.

Consequences at `big`, using the under-load supply rather than the isolated one:

| stage | GPU demand | under-load supply | binds on | step time |
|---|---|---|---|---|
| transformer | 503 ex/s | ~850 ex/s | **GPU** (1.7× headroom) | ~509 ms |
| pair-MLP null | 1,549 ex/s | ~850 ex/s | **generation** | ~301 ms |

The transformer stages keep their 8.48 h/seed; the null costs ~5.0 h rather than its
2.76 h of GPU time. Both match the schedule in §28e.

> `FreshBatches.close()` sets the stop event and joins, which is correct on a clean exit
> but never runs when the parent is killed. Any hard kill of a streaming run leaks 20
> processes that then compete with everything after it. Worth a `SIGTERM` handler; not
> fixed in this pass, and until it is, **check for orphaned `multiprocessing-fork`
> processes with PPID 1 after killing any streaming job.**
>
> **Upgraded from annoyance to defect (2026-08-27).** A routine health sweep during the
> §30 batch found **31 orphans on gpusrv01**, left by a benchmark killed hours earlier,
> competing for 20 cores with a live Split B arm on the same host — i.e. the leak was
> silently slowing a run whose timings would then have been reported as if clean. The
> other nine hosts were clean, so it is per-host and invisible unless looked for.
> `.scratch/reap_orphans.sh` filters on `PPID == 1`, which cannot touch a live run
> (a live worker's parent is its `train_fresh` process). **Sweep every host before
> trusting any throughput number.** Not fixed in `stream.py` during the batch because
> twelve arms had it imported and changing it mid-flight would mean the Split B arms and
> the §29 arms ran under different generator code.

**Seeds are not run concurrently on one host**: two runs would put 40 workers and 2
trainers on 20 cores, and the measured under-load supply (~850 ex/s) is below the
1,006 ex/s two transformer stages would demand. They are run on *separate hosts*
instead — see §28d-iii.

### 28d-iii · The cluster, and why cross-host streaming is not the missing piece

§28d listed cross-host streaming — moving generation to another host's idle cores — as
the highest-value unbuilt infrastructure. **That was the wrong conclusion.** The three
seeds are independent processes that share nothing but a read-only frozen eval set on
`/bigtemp`. They do not need to stream anything between hosts; they need to *be* on
different hosts. No new machinery at all.

A scan of the cluster (2026-08-25) found it near-idle:

| host | cores | GPUs | notes |
|---|---|---|---|
| gpusrv01 | 20 | 4× Quadro RTX 4000 | free |
| gpusrv02–08 | 20 | 4× RTX 4000 Ada | free (07 is ours) |
| gpusrv09 | 40 | 4× RTX 4000 Ada | 1 GPU in use by another user |
| gpusrv10 | 80 | 4× Quadro RTX 4000 | free |
| gpusrv11 | 40 | 3× Quadro, **CUDA down** (§28c-i) | CPU only |
| gpusrv12 | 40 | 4× Quadro RTX 4000 | free |

**~360 cores and 47 working GPUs, load average 0.1–0.7 on every host but ours.** All
mount `/bigtemp`, all carry the `swm` environment, all initialise CUDA. The per-host
setup is one 7.7 s copy of the water cache to local disk — mandatory, not optional
(§28d).

The binding resource for this workload is **cores, not GPUs**: gpusrv07 has four Ada
GPUs and we can drive exactly one of them, because 20 cores cannot feed a second
trainer. gpusrv09 (40 cores, 4 Ada) is the strictly better host for future runs and
gpusrv10 (80 cores) better still for generation-bound work.

**Schedule actually used**, chosen to keep the footprint on a shared cluster modest:

| host | work | wall |
|---|---|---|
| gpusrv07 | pair-MLP null (already 61% done), then transformer seed 2, then the depth curve | 2.1 h + 8.5 h |
| gpusrv02 | transformer seed 0 | 8.5 h |
| gpusrv06 | transformer seed 1 | 8.5 h |

**~10.5 h instead of ~27.5 h**, without restarting the null.

### 28h · First valid training runs at the selected point — the transformer clears the matched null by 31–35 points

Two transformer seeds and the parameter-matched pair-MLP null, all at `big`
(d_embed 64, body 256×8, 6,945,089 params), 60,000 steps, fresh-per-batch, scored on
the two frozen eval sets. **Adversarial triples only** — the overall column is reported
alongside because it is what a straight-line predictor already gets, and quoting it
alone would flatter every arm.

| model | seenwin adv | heldwin adv | seenwin overall | heldwin overall |
|---|---|---|---|---|
| transformer seed 0 | **0.8607** | **0.8444** | 0.9871 | 0.9861 |
| transformer seed 1 | 0.8267 | 0.8201 | 0.9846 | 0.9843 |
| **pair-MLP null** (6,951,089 params, hidden 1748) | **0.5126** | **0.5440** | 0.9617 | 0.9644 |

Triple populations: seenwin 6,239 adversarial of 105,633; heldwin 5,882 of 105,937.

Three things this settles, and one it does not.

1. **The margin over a parameter-matched set-blind model is +31.4 to +34.8 points** on
   adversarial triples. The null sits at 0.51–0.54 — chance — which is what a set-blind
   model *must* do on triples where straight-line and travel ordering disagree, and
   confirms the null is behaving as theory says rather than being badly trained: its
   overall accuracy is 0.96, so it learned the corpus perfectly well wherever
   set-blindness is not disqualifying.
2. **This is on a corpus where the labels cannot have been memorised**, because no
   example was drawn twice (§28d). The §5 result — 73.8% *(trained on main2k, evaluated
   on main2k split_A)* — carried the standing caveat that the corpus was reused 43.3
   times; this one does not.
3. **Held-out *windows* cost only 1.6–1.9 points** (0.8607 → 0.8444, 0.8267 → 0.8201).
   Regions never trained on at all are nearly as well handled as regions that were,
   which is a stronger generalisation statement than any example-level split could make.

**Seed spread is 3.4 points** (0.8607 vs 0.8267), wide enough that no single-seed
comparison at this operating point should be trusted to better than ~3 points. Two seeds
is not three; seed 2 was not run (see below).

**Not settled: the set-blind *ceiling*.** The pair-MLP is a trained set-blind model, not
the decision-optimal one. The `SetBlindTripletOracle` ceiling has not yet been computed
on this corpus, and under fresh-per-batch it needs a methodological decision first — the
oracle is defined as the majority ordering "on the training distribution", and there is
no longer a finite training corpus to take a majority over. It must be fit on a stated
finite sample of the generator, and reported with `(sample size, T)` per §26c. Until
then, "+34.8 points over the null" is a statement about a matched *baseline*, not about
a ceiling, and must not be written as the latter.

**What did not run.** Transformer seed 2 and the depth curve were never reached: the
pair-MLP crashed at save time (below), and the follow-on chain that gated seed 2 on the
null's `summary.json` aborted correctly rather than proceeding.

> **Defect: every launcher reported `EXIT=0` for crashed jobs.** The status line is
> `echo "[$(date ...)] ... EXIT=$?"`. Command substitution runs in a subshell, and
> expanding `$(date ...)` **resets `$?` to date's exit code** before `$?` is expanded —
> so the line reports success unconditionally. All four §29d nulls logged `EXIT=0` after
> dying in final scoring; the depth-curve runs logged `EXIT=0` after crashing on
> `ValueError` in under a minute. Both were caught by noticing missing artifacts, not by
> the exit line. **Unattended, an exit line written this way is worth nothing.**
> `scripts/check_runs.py` now decides success from artifacts instead —
> `summary.json` + `ckpt_final.pt` + reaching the step target — with three states
> (`OK` / `RUNNING` / `FAIL`) so an in-flight arm is not reported as a failure, and with
> a traceback treated as "crashed then recovered" when the artifacts are complete. The
> launchers themselves were **not** patched while twelve arms had them open: rewriting a
> running bash script moves its read offset and can corrupt execution mid-run.
>
> **Defect: `train_pair_mlp_stream` wrote `net.pt` in the wrong format, and crashed doing
> it.** It called `torch.save(module)`, but `Net` is a local class inside
> `PairMLP._build`, so pickling it by reference raises `AttributeError: Can't pickle
> local object` — after 60,000 steps of training. Worse, the format was wrong anyway:
> `probe_residual.collect_pair_mlp` and `scripts/train_pair_mlp.py` both use a *dict* of
> `state_dict` plus shape metadata, which it rebuilds the module from. Fixed to write
> that dict. **No retraining was needed** — `ckpt_final.pt` held the weights, and
> `scripts/recover_pairmlp.py` reconstructed `net.pt`, the embedding table and
> `summary.json` from it. The lesson is the ordering: save the cheap artifact
> (`state_dict`) before the expensive-to-reproduce one, and the run survives a bug in
> either.

### 28i · Two infrastructure defects found launching task 39, and every isolated throughput number in §28 is withdrawn

**1. Generation workers hold ~98 threads each, and that caps concurrency at one job per
host.** numpy/OpenBLAS spawns one thread per core by default, so each of the 20
generation workers — which do nothing but small per-subset numpy work on n=250 matrices,
where multithreaded BLAS is pure overhead — came up with **98 threads on an 80-core
box**. Twenty workers is ~1,960 threads against `ulimit -u 2000`, so a *second*
concurrent job on the same host cannot fork at all. OpenBLAS says so directly:

```
OpenBLAS blas_thread_init: RLIMIT_NPROC 2000 current, 2000 max
```

Four of nine task-39 arms died this way within four minutes of launch, and gpusrv12 was
left wedged badly enough that `sshd` could not fork a login shell for hours. Fixed by
exporting `OMP_NUM_THREADS=1` and friends in the launcher. **Anyone running these
workers must pin threads**; it is not an optimisation, it is what makes more than one
job per host possible.

**2. `scripts/bench_stream.py` was measuring its own queue draining.** `FreshBatches`
buffers `queue_batches × n_workers` = **160 batches** during worker startup, while
nothing is consuming. Every throughput measurement in §28 was taken with
`--batches 150` — *below the buffer* — so the timed section never waited on a worker at
all. The flaw is not subtle in its worst form (a later run returned **99,457
examples/s**, obvious nonsense) but it is invisible in its usual one, returning
plausible four-figure rates that are really a mix of drain and generation.

> **Withdrawn: 1,717 / 1,672 / 1,628 examples/s, and every headroom ratio derived from
> them** — §28d's 1.04–1.38×, §28d-ii's "3.24× at `big`, the GPU binds", and §28d-iii's
> capacity arithmetic. Re-measured after draining a full buffer, the same 20 workers on
> an idle host return **409 examples/s**. Thread pinning did not improve it in a
> follow-up run, and that run is itself confounded by a cold page cache on a
> freshly-copied 1.15 GB sqlite, so no pinned figure is quoted here either.

**What survives, and why.** The only trustworthy throughput figures are the ones taken
*from real training runs*, over hours and tens of thousands of steps, where a
160-batch buffer is rounding error: the `big` pair-MLP null settled at **~301 ms/step
over 60,000 steps — ~790 examples/s** with the trainer competing for the same cores.
The schedules in §28c and §28e were derived from that number, not from the benchmark, so
they stand. **Throughput will be re-derived from the task-39 runs themselves rather than
from `bench_stream`**, which should not be trusted below `2 × queue_batches × n_workers`
batches — it now refuses to run there.

The general lesson is the one §28d-i already half-learned and this pass confirms: on this
pipeline a microbenchmark of the generator has been wrong three times (orphan
contamination, wrong model config, buffer drain) and the long-run training measurement
has been right every time. **Prefer the run to the benchmark.**

### 28j · Preliminary, `big` runs only — the *set-blind null's* embedding table is the more positionally decodable one

Probing the embedding table for the token's own position (`position_xyz`, 3-fold random
city split, linear and MLP readers with shuffled-label controls), on the two completed
`big` runs:

| model | linear R² | (selectivity) | MLP R² | (selectivity) | **gap** | median km err |
|---|---|---|---|---|---|---|
| transformer (0.8607 adversarial) | +0.1157 | +0.1152 | +0.6308 | +0.6743 | **+0.5150** | 4,667 |
| pair-MLP null (0.5126 adversarial) | +0.2155 | +0.2187 | +0.8584 | +0.9025 | **+0.6429** | 4,090 |

**The null's table is more decodable than the transformer's on every reader** — nearly
2× the linear R², and higher under the MLP too — while performing 34 points worse on the
task. Two readings, and the second is the one §11 already argued for:

1. Taken alone, this is another instance of the hazard `HANDOFF-next.md` records as
   finding 1 — *"the embedding-table collapse is not evidence of a world model"* — and of
   §13's V=800 retraction, where the pair MLP matched the transformer on the embedding
   metric. **"The transformer induced a map in its embedding table" is not supported at
   the selected point; the reverse is closer to true.**
2. But it is what §11's *"the map is assembled in context, not stored"* predicts. A
   set-blind pair MLP has nowhere to put position *except* the table — the table is its
   entire model. The transformer has a residual stream and 250 tokens of context, and
   can defer the geometry to inference time. A less decodable table is therefore
   consistent with the transformer doing *more* in context, not less.
   **⚠ Superseded in part by §30a**: the "local charts are the correct answer" version
   of this reading is refuted — the corpus admits a global 3-D frame (93.6% of positive
   mass in three dimensions). Reading (2) survives only as a claim about *where* the
   transformer puts position, not as a defence of the blocked-region failure.

**These two readings are distinguished by the depth curve, not by this table**, which is
precisely why §26h pre-registered the residual-stream measurement rather than an
embedding one. Nothing here should be written up as a conclusion until that runs.

Caveats, stated because this is the sort of number that gets quoted early: **one seed per
arm, one fold split, the `big` architecture only** (d_embed 64, body 256×8 — not a
task-39 point), and the readers see a 64-wide input in both cases so the comparison is
width-matched here but will *not* be across the task-39 sweep, where d_embed varies 16 →
128 by construction. Selectivity against shuffled labels is reported for exactly that
reason (§11a's 764-vs-128 width mismatch, which produced a failed probe fit and an
overstated claim).

### 28i-i · Throughput re-derived from the runs, not the benchmark

Replacing the figures withdrawn in §28i. Taken from task-39 arms after the startup
transient, where a 160-batch buffer is negligible against tens of thousands of steps.
Workers are thread-pinned throughout.

| arrangement | it/s | stall | binds on | **generation supply** |
|---|---|---|---|---|
| 1 transformer alone, 40-core host | 3.46 | **0.5%** | GPU | **≥886 ex/s** |
| 1 pair-MLP null alone, 20-core host | 2.85 | **80%** | generation | **~730 ex/s** |
| 2 transformers, 80-core host (20 cores each) | 2.32 | 25% | mixed | ~594 ex/s each |

**Twenty pinned workers on a dedicated 20-core host supply ~730 examples/s**; given more
cores to spread into they exceed 886. This is the same 400–880 band as the corrected
benchmark (409 ex/s), the oracle-sample draw (519 ex/s on a cold cache) and the `big`
null's five-hour run (~790 ex/s) — four independent measurements now agree, and none of
them is near the withdrawn 1,628.

**Consequence for scheduling: one training job per 20 cores.** Four jobs on the 80-core
host dropped each to 2.10 it/s at 27% stall; moving two of them to idle 20-core hosts
lifted the survivors to 2.32 and gave the moved pair a host each. The GPU is only the
binding resource when a job has cores to itself — which is why §28d-iii's conclusion
(the cluster's binding resource is cores, not GPUs) survives its arithmetic being
withdrawn.

## §29 — Task 39: the d_embed sweep at body 128×6 on the selected operating point  [CAPACITY · METHOD]

**16 dimensions for 9,521 cities is a severe bottleneck, and it closes at 64.** All arms:
body fixed at 128×6 (d_model 128, 6 layers, 4 heads, d_ff 512), 60,000 steps,
fresh-per-batch, α = 19.0247, scored on the two frozen eval sets shared with §28h so
every number in both sections is on one exam.

| d_embed | params | embedding | body | seen adv | held adv | null seen | null held | **Δ over null (seen)** |
|---|---|---|---|---|---|---|---|---|
| 16 (3 seeds) | 1,344,657 | 152,336 | 1,192,321 | 0.7577 ±0.0287 | 0.7593 ±0.0199 | 0.5084 | 0.5459 | +0.2492 |
| 32 | 1,499,041 | 304,672 | 1,194,369 | 0.7814 | 0.7752 | 0.4993 | 0.5352 | +0.2821 |
| **64** | 1,807,809 | 609,344 | 1,198,465 | **0.8277** | 0.8167 | 0.5084 | 0.5398 | **+0.3193** |
| **128** | 2,408,833 | 1,218,688 | 1,190,145 | **0.8319** | 0.8181 | 0.5015 | 0.5389 | **+0.3303** |

**16 → 64 is +7.0 points for 34% more parameters. 64 → 128 is +0.4 points for another
33%** — saturated. The bottleneck is real and it closes at 64.

**Why this had to be run before the earlier numbers could be read.** At d_embed 16 the
model scores 0.7577; at 64 it scores 0.8277. A result reported only at 16 cannot
distinguish "the model has no world model" from "the model had nowhere to put one",
which is the ambiguity the null exists to eliminate — and the null cannot eliminate it if
the transformer is itself capacity-starved.

### 29a · The null is flat in d_embed, and that is the point

**0.4993–0.5084 across all four widths on `seenwin`, a range of 0.9 points** — the
set-blind baseline gains *nothing* from a wider embedding table, while the transformer
gains 7.4. Extra per-city capacity cannot buy what a set-blind model structurally cannot
see, so the entire margin is attributable to using the set, not to parameters.

This also vindicates re-matching the null at every width, as the task specified. The
matched hidden width *falls* 764 → 710 as d_embed rises 16 → 128, because the embedding
table takes a growing share of a fixed budget (11.3% → 50.6%). A null frozen at d16's
width would have been over-budget by 1.5% at d128 and the comparison would have drifted
in the transformer's favour at exactly the width where the headline claim is made.

### 29b · Seed spread is 5.5 points at d_embed 16, which decides what is readable

Three seeds at d16: **0.7256, 0.7663, 0.7811** — sd 0.0287, range 5.5 points, against
3.4 points at `big` (§28h). Consequences, applied rather than noted:

* **+7.0 (16→64) is real** — far outside the spread.
* **+0.4 (64→128) is not readable at one seed each.** Rather than take three seeds at a
  nominal winner, two further seeds were launched at **both** d64 and d128: "is 128 worth
  double the embedding table" is the open question and a single seed each cannot answer
  it.
* Any single-seed difference under ~3 points anywhere in this document should be treated
  as unresolved.

### 29c · The large body, repriced on the new corpus

`big` (§28h) is d_embed 64 with body 256×8; the sweep's d64 arm is d_embed 64 with body
128×6. Same embedding table, same vocabulary, same exam, same 60,000 steps — the only
difference is body size.

| | body | body params | seen adv | held adv |
|---|---|---|---|---|
| sweep d64 | 128×6 | 1,198,465 | 0.8277 | 0.8167 |
| `big` | 256×8 | 6,335,745 | **0.8607** | **0.8444** |

**+3.3 points for 5.3× the body**, against ~1.7 points on the old corpus — so the large
body helps roughly twice as much here, and §10z's finding survives being retested rather
than assumed. But the efficiency ordering is unchanged and if anything sharper:
**+7.0 points for +34% parameters (d16→d64) against +3.3 points for +429% parameters.**
Both are single-seed comparisons at the top end and sit near the seed spread; the d64
seeds now running will tighten the first, not the second.

> **§26h item 2 — "model dimensions must be re-derived, not inherited" — is now
> discharged for `d_embed`.** The answer at V=9,521 is **64**, not the inherited 16, and
> not the 128 that a naive "bigger is better" reading would take. Body width remains
> inherited from §10z and is not swept here.

### 29d · Defect: the null trained fine and died at scoring

All four nulls completed 60,000 steps and saved their weights, then raised
`AttributeError: 'PairMLP' object has no attribute 'eval'` in the final scoring block:
`swm.train.predict_corpus` expects an `nn.Module` and `PairMLP` is a wrapper carrying its
own `predict()`. Recovered from `ckpt_final.pt` with no retraining
(`scripts/recover_pairmlp.py`); `scripts/train_fresh.py` now dispatches on architecture.

**Second save-time crash in two passes on the same code path** (§28h was the first).
Both were caught only because the artifacts were written before the crash. The general
fix is the one §28h already stated — write the cheap artifact first — and it held: no
training was lost either time.

### 29e · Probes on the embedding table — position becomes *linearly* available to the transformer as d_embed grows, and to the null it does not

`position_xyz` off the embedding table, linear and MLP readers, shuffled-label controls,
3 folds. Transformer seed 0 at each width against its re-matched null.

> **Provenance (retro-stamped, Task 45 §35a).** (site=`embed_table`;
> fold_design=**`blocked_folds(xyz, k=3, seed=0)`, scored POOLED over all 9,521 cities**;
> reader=`linear` and `mlp`; target=`ecef_abs`; alignment=`none`; split_rng=0;
> region_file=**none — the k=3 partition is computed inline and never saved**;
> checkpoint=`t39_d{16,32,64,128}_transformer_seed*`; seed as labelled). Source artifact
> `runs/aug27/t39_report_seeds.json`, written by `scripts/task39_report.py --folds 3`.
> Reproduced exactly in this pass: −1.1342 / −1.3192 for d64 seed 0.
>
> ⚠ **`n_eval` is 9,521 in every blocked-region cell — this is one pooled R² whose
> denominator is the GLOBAL variance**, not five per-region cells. Each held-out region's
> own variance is 0.85–9.4% of global, so this number is roughly 10× less negative than
> the same predictions scored per region. It is **not comparable** to §32/§33's scale, and
> §33d's account of why is incomplete. See §35h.

**Random-city split** (held-out cities, same regions):

| d_embed | | linear R² | MLP R² | **gap (MLP−linear)** | median km err |
|---|---|---|---|---|---|
| 16 | transformer | 0.0812 | 0.6880 | 0.6068 | 4,970 |
| 16 | null | 0.0878 | **0.8568** | 0.7690 | 4,948 |
| 32 | transformer | 0.0958 | 0.6756 | 0.5798 | 4,648 |
| 32 | null | 0.1081 | **0.8201** | 0.7120 | 4,911 |
| 64 | transformer | 0.1980 | 0.7602 | 0.5622 | 4,050 |
| 64 | null | 0.2023 | **0.8542** | 0.6519 | 4,252 |
| **128** | transformer | **0.3421** | 0.8084 | **0.4663** | 3,418 |
| **128** | null | 0.2564 | **0.8945** | 0.6381 | 3,763 |

Selectivity against shuffled labels tracks the raw scores to within 0.03–0.08 everywhere,
so these are model signal, not reader capacity.

Three readings:

1. **The null's table stays the more MLP-decodable one at every width** (0.85 vs 0.69 at
   d16; 0.89 vs 0.81 at d128), confirming §28j's `big`-only observation across the whole
   sweep. A set-blind model has nowhere to put position *except* the table; the
   transformer can defer to context. "The transformer induced a map in its embedding
   table" remains unsupported — the reverse is closer to true.
2. **The transformer's gap closes monotonically with width — 0.607 → 0.580 → 0.562 →
   0.466 — while the null's stays high (0.769 → 0.638), and at d128 the transformer
   *overtakes* the null on the linear reader (0.3421 vs 0.2564).**
   **⚠ This sequence is cross-width and must never be quoted without the caveat that
   linear probe R² rises mechanically with d_embed, because the reader is handed a wider
   input by construction.** Part of the closing gap is that arithmetic, not the model.
   What is *not* mechanical is the within-width contrast, because both models hand the
   reader the same width: at every d_embed the null's gap exceeds the transformer's, and
   at d128 the transformer leads on the linear reader. Read the sequence as suggestive
   and the within-width comparison as sound.
3. **Median positional error falls with width for both** (≈4,950 → 3,400 km), but 3,400 km
   is not a map. See below.

**Blocked-region split** (probe trained on some regions, tested on cities in *held-out*
regions): **every cell is strongly negative — R² between −1.08 and −1.76 for both models
at every width**, i.e. far worse than predicting the mean. This reproduces §0/§12's
"the embedding table contains no global map" and §11's 40/40 negative continent-transfer
cells, now at V=9,521 with fresh-per-batch generation and up to 128 dimensions per city.
**Relieving the d_embed bottleneck buys +7.4 points of task accuracy and does not buy
global registration at all.** The charts stay local.

> **Caveat on cross-width comparison.** The readers see a d-wide input by construction, so
> raw R² is not strictly comparable across the sweep — part of the linear rise is simply
> more input dimensions. Selectivity controls for what a reader extracts from noise of
> the same shape, and it tracks the raw values closely, but the *within-width*
> transformer-vs-null contrast is the sound comparison and the cross-width trend should
> be read as suggestive. Transformer seed 0 only; the d16 seed spread is 5.5 points on
> the task metric and has not been checked on the probes.

## §30 — Queued batch: eigenspectrum, draw-time Split B, probe seeds, depth curve  [GEOMETRY · METHOD]

### 30a · The metric *does* admit a global 3-D frame — so the blocked-region failure is the model's, not the task's

Classical-MDS eigenspectrum of the travel-distance matrix at the selected point
(pop≥50k, V=9,521, k=6, W=50 km, realized cap 1,603 km applied as an absolute cap on one
global graph — the proxy stated in `scripts/globality_selected.py`), largest connected
component, no model involved:

| quantity | value |
|---|---|
| largest connected component | 6,542 of 9,521 (**68.7%**), 90 components, 34,546 edges |
| **variance in top 3 dimensions** | **0.9358 of positive mass** (0.8913 of absolute) |
| top 1 / top 2 / top 10 | 0.8600 / 0.9164 / 0.9789 |
| negative eigenvalues, count | 3,330 of 6,542 (50.9%) |
| **negative mass share** | **0.0476** |
| \|λ_min\| / λ_max | 0.0136 |

**A single global 3-D frame carries 93.6% of this metric, and the departure from
Euclidean is 4.8% of the mass.** Half the eigenvalues are negative by *count*, but they
are individually negligible — the largest is 1.4% of the leading positive one — which is
the expected signature of a graph metric with detours, not of a fundamentally
non-embeddable one.

> **This retracts the charitable reading offered in §29e.** That section suggested the
> blocked-region result might mean "local charts plus coarse routing is the correct
> representation rather than a failure". **It is not available as an explanation.** The
> target geometry is very nearly a 3-D Euclidean map; a global frame exists and neither
> the transformer nor the set-blind null found it, at any d_embed up to 128. The
> blocked-region failure (R² −1.08 to −1.76 in every cell, §29e) is a fact about the
> models, not about the task.

**What *does* explain it, and is not an excuse.** The model is never supervised on a
global distance. Every example is a 250-city subset drawn from a single 3,000 km window,
so no gradient ever relates a city in one region to a city in another. A global frame is
*available* in the data and is never *asked for* by the objective. That is a sharper
statement than either alternative and it is testable: supervision spanning regions —
wider windows, or explicit cross-region pairs — should register the charts if this
account is right, and should not if the limitation is representational.

**Caveat on the proxy.** The LCC is 68.7% of the vocabulary at this cap; 31% of cities
have undefined travel distance to it and are excluded from the spectrum. The per-subset
largest-component share at the operating point is 0.803 (§26f), a different and more
favourable figure, because a 3,000 km window is denser than the global graph at the same
absolute cap. The spectrum should be read as "the geometry the model is fitting is
essentially 3-D Euclidean", not as a statement about coverage.

### 30b · Split B rebuilt as a draw-time rule, and validated

The saved-corpus Split B has no fresh-per-batch analogue (§27f), and its numbers
(0.8930 against Split A's 0.8824) **must not be quoted as carrying over** — they are
*(trained on main2k, evaluated on main2k)* under 43.3 epochs of example reuse. Rebuilt
here for the streaming regime.

**A rule, not a set.** `SplitSpec` materialises the withheld pairs; at V=9,521 that is
5% of C(9,521,2) = **2.27M tuples**, a ~300 MB Python object that would have to be
pickled into all 20 generation workers on every run, and which makes reproducibility
depend on shipping a file. `PairHoldout` instead withholds `(i,j)` iff a salted
splitmix64 hash of the unordered pair falls below `frac` of the 64-bit range: O(1),
stateless, identical in every worker and on every host by construction, reproducible
from `(n_cities, frac, seed)` alone.

**Validated** (`tests/test_splitb_drawtime.py`, 11 tests):

| property | why it matters | result |
|---|---|---|
| realised fraction matches target | a drifting mask makes arms incomparable | 0.0496 / 0.0501 measured against 0.0500 |
| `held(a,b) == held(b,a)` | else a pair is withheld one direction only | exact |
| identical across instances / `from_dict` | 20 workers must agree without shared state | exact |
| different seeds → different holdouts | else the "seed" is decorative | 9.5% of pairs differ |
| **withheld everywhere it appears** | this is what makes Split B evidence about *pairs* rather than examples | held in 200/200 synthetic subsets |
| source position never masked | the source is not a destination | exact |
| **withheld positions get exactly zero loss gradient** | §4.3's guarantee, restated for the streaming path | exact zero |
| withheld cities still receive embedding gradient | see below | asserted |

> **One test was wrong and failed correctly, which is worth recording.** The first
> version asserted that a city appearing *only* at withheld positions receives zero
> embedding gradient. It does not, and should not: this is a **set** transformer, so a
> city present in the set shapes the predictions at every other position through
> attention — that is the stepping-stone mechanism the whole task is built on (§3.2).
> §4.3's guarantee is about **positions**, not cities. Split B withholds *supervision of
> a pair's distance*, never the city's presence; a version that removed the city would
> be changing the task rather than the split. Both directions are now asserted, so the
> two cannot be conflated again.

**Applied in two places, deliberately.** The mask is computed at draw time in the worker
and carried on the example, *and* re-applied when the batch is packed into tensors — so
a batch that somehow arrives without it cannot silently train on withheld pairs. **The
pair-MLP null honours the same mask**: a null trained on pairs the transformer never saw
would make "the null memorised the pair" inexcludable and the comparison would stop
being like-for-like (§11).

**Exams.** Built once under a lock (`scripts/prebuild_splitb_exams.py`) rather than by
whichever arm starts first — eight arms racing to create one exam file is precisely the
unattended corruption the lock discipline is for:

| exam | triples | adversarial |
|---|---|---|
| `seenwin` (unrestricted) | 105,633 | 6,239 |
| `seenwin_splitB` (withheld pairs only) | 88,394 | **5,003** |
| `heldwin` (unrestricted) | 105,937 | 5,882 |
| `heldwin_splitB` | 88,396 | **4,938** |

Keeping the unrestricted exams unchanged is deliberate: it means the Split B arms are
scored on the *same* exam as the §29 arms, so "trained with the mask" and "trained
without" are directly comparable, while `*_splitB` isolates the never-supervised pairs.

**Runs launched**: transformer and re-matched null at each of d_embed ∈ {16, 32, 64, 128},
seed 0, 60,000 steps, `t39b_*`. The §29 arms were trained without the mask and cannot be
scored on Split B — the "withheld" pairs were supervised there — so this needed its own
runs rather than a re-scoring.

### 30c · Probe seeds: the gap-closing trend is inside seed noise and is retracted

§29e reported the transformer's linear/MLP probe gap closing monotonically with width —
0.607 → 0.580 → 0.562 → 0.466 — from **seed 0 only**. Running the probe pass on all three
d_embed=16 seeds:

| d_embed=16 | seed 0 | seed 1 | seed 2 | mean | **sd** |
|---|---|---|---|---|---|
| probe gap (MLP − linear) | 0.6068 | **0.3556** | 0.5927 | 0.5183 | **0.1411** |
| MLP R² | 0.6880 | 0.4691 | 0.6809 | 0.6127 | 0.1244 |
| linear R² | 0.0812 | 0.1135 | 0.0882 | 0.0943 | 0.0170 |

**The whole cross-width sequence spans 0.113. One seed's spread at a single width is
0.141.** The trend is 0.80× the seed noise — a **non-difference**, and the apparent
monotonicity came from seed 0 at d16 happening to be the highest of its three (0.6068
against a 0.3556 sibling).

> **Retracted: "the transformer's gap closes monotonically with width" (§29e reading 2),
> and with it "at d128 the transformer overtakes the null on the linear reader" as a
> *trend* claim** — the latter is one seed with no variance estimate at that width. The
> §29e caveat correctly said the cross-width comparison was unsound because the reader is
> handed a wider input; it did not anticipate that the sequence would not survive its own
> seed noise either. Both failure modes now apply.

**What survives, and why it is the stronger claim.** The within-width contrast — the one
that is width-matched by construction, since both models hand the reader the same input
size:

| d_embed | null MLP R² | transformer MLP R² | difference | in seed sd |
|---|---|---|---|---|
| 16 | 0.8568 | 0.6127 (n=3) | +0.2442 | **2.0 sd** |
| 32 | 0.8201 | 0.6756 (n=1) | +0.1446 | 1.0 sd |
| 64 | 0.8542 | 0.7602 (n=1) | +0.0939 | 0.7 sd |
| 128 | 0.8945 | 0.8084 (n=1) | +0.0861 | 0.6 sd |

No single width resolves it — only d16 reaches 2 sd. **But the null's table is the more
decodable one at 4 of 4 widths, and that consistency is the evidence, not any one
cell.** Under a sign test alone that is p = 0.0625; combined with the same direction on
the `big` architecture (§28j) it is 5 of 5. The claim that survives is directional:
*the set-blind null stores more recoverable position in its embedding table than the
transformer does*, magnitude unresolved.

**The blocked-region result is unaffected and is the most robust thing here.** All ten
model×width cells are strongly negative (−1.04 to −1.76), across three independent seeds
at d16 (−1.0811, −1.0430, −1.2113 linear). No global registration, at any width, for
either model, on any seed — and §30a establishes that the frame exists to be found.

> **Reporting rule adopted.** The d16 seed spread is the only multi-seed estimate
> available at three of the four widths, so it is used as the reference spread for all of
> them until Wave 2's d64/d128 seeds land. Any width-to-width difference below it is
> reported as a non-difference, not as a trend.

### 30d · Depth curve — the transformer half survives and is sharper; the null half does not reproduce

The last pre-registered item (§26h). Smoke settings (300 examples, 6,000 tokens, 2 folds,
d_embed 64 body 128×6, seed 0) — **shape only, production runs pending.**

**First, the number that must not be reported.** The raw `position_xyz` curve rises
0.207 → 0.898 linear (0.728 → 0.981 MLP) from embedding to layer 1. It is **worthless as
evidence**:

| layer | trained linear | **untrained linear** | difference |
|---|---|---|---|
| L0 | 0.207 | −0.005 | +0.212 |
| **L1** | 0.898 | **0.905** | **−0.007** |
| L2 | 0.890 | 0.902 | −0.012 |
| L3 | 0.821 | 0.898 | −0.077 |

**A randomly initialised transformer matches or beats the trained one from layer 1
onward.** Attention mixes set membership; the set is a geographic window; so a token's
position is nearly determined by which cities are present, learned or not. `source_xyz`
is starker still — untrained L1 linear = **+1.000**, because every token attends to the
source and its identity is broadcast everywhere. §11 built these controls for exactly
this reason.

**The controlled curve is the evidence.** `pos_vs_setmean` is position minus the set's
*true* centroid: set identity is constant within a set and cannot help, so only
city-specific in-context information can.

| layer | trained linear | **untrained linear** | trained MLP | untrained MLP |
|---|---|---|---|---|
| L0 (embedding) | 0.154 | −0.003 | 0.141 | −0.825 |
| **L1** | **0.675** | **0.000** | 0.909 | −0.848 |
| L2 | 0.704 | −0.000 | 0.930 | −0.815 |
| L3 | 0.672 | — | 0.893 | — |
| L6 | 0.621 | — | 0.920 | — |

**0.154 at the embedding to 0.675 one layer in, against an untrained control at exactly
0.000.** That is the in-context assembly claim in its defensible form, and it is sharper
than §10z's (0.265 → 0.752 by layer 4) — here it saturates by **layer 1**. Median
positional error falls 1,204 km → 252 km over the same step.

**Correction — I compared the wrong target first.** An earlier version of this section
reported the pair MLP as "flat and high, not declining" and called the prediction
half-confirmed. That used `position_xyz`. **§10z's curve is on the set-composition-
subtracted target** (§0: *"After subtracting set-composition leakage, positional
information rises from R²=0.27…"*; §10z's table rows are `pos_vs_setmean`), which is the
only target on which the comparison means anything — and it is the one whose untrained
control sits at zero. On the correct target the null *does* decline. Production run,
d_embed 16 seed 1, 3,000 examples, 3 folds, MLP reader:

| layer | L0 | L1 | L2 | L3 | L4 | L5 | L6 |
|---|---|---|---|---|---|---|---|
| **transformer** | 0.225 | **0.973** | 0.974 | 0.972 | 0.967 | 0.961 | 0.958 |
| **pair-MLP null** | 0.954 | 0.917 | **0.635** | 0.801 | — | — | — |
| untrained | −0.309 | −0.267 | −0.299 | −0.220 | −0.212 | −0.137 | −0.169 |
| §10z transformer | 0.265 | 0.676 | 0.689 | 0.728 | 0.752 | 0.722 | 0.715 |
| §10z pair MLP | 0.341 | 0.354 | 0.245 | 0.101 | — | — | — |

**Both halves reproduce in direction.** The transformer rises from near-nothing and does
so harder than §10z (0.225 → 0.973 against 0.265 → 0.752), saturating at **layer 1**
rather than layer 4. The null declines (0.954 → 0.635). The untrained control is flat and
negative at every layer, and the `set_centroid` reference scores +0.030 — so neither
curve is set-composition leakage.

> **Two caveats that keep this from being quoted as a clean replication.**
> 1. **The null starts far higher than §10z's** (0.954 against 0.341) and its decline is
>    not monotonic (0.954 → 0.917 → 0.635 → 0.801). That is consistent with §30c: the
>    null's embedding table is the more decodable one here, so it begins with position
>    already in hand.
> 2. **The transformer-vs-null depth comparison is width-confounded.** The null's hidden
>    sites are **764**-wide and the transformer's residual stream is **128**-wide. §11a
>    records that this exact 764-vs-128 mismatch previously produced a failed probe fit
>    and an overstated claim, and that the contrast held only *at matched width*. The
>    within-model shape of each curve is sound; the level comparison between them is not,
>    and matching the widths is outstanding work.

**Caveats.** Smoke settings, one seed, one width. §30c showed the d16 probe gap has a
seed sd of 0.1411, so a single-seed depth curve carries no error bar at all. Production
runs — d16 at all three seeds plus d64 — are what these numbers must be replaced by.

### 30e · Seed variance collapses when the bottleneck is relieved

Three seeds at each of two widths, body 128×6, 60,000 steps, same exam:

| d_embed | seeds (seenwin adversarial) | mean | **sd** |
|---|---|---|---|
| 16 | 0.7663, 0.7811, **0.7256** | 0.7577 | **0.0287** |
| 64 | 0.8277, 0.8211, 0.8242 | 0.8243 | **0.0033** |

**The spread at d_embed 16 is 8.7× the spread at 64** — 5.5 points of range against 0.66.
Relieving the per-city bottleneck does not merely raise accuracy by 6.7 points; it makes
the result *reproducible*. At 16 dimensions for 9,521 cities, which seed you drew is
worth almost as much as a width step.

Two consequences:

1. **§29b's "no single-seed comparison at this operating point should be trusted to
   better than ~3 points" was over-general.** It is true at d_embed 16 and false at 64,
   where 3 seeds span 0.66 points. The rule should be stated per configuration, and the
   §30c reporting convention — use d16's spread as the reference where a width has one
   seed — is *conservative* at the wider settings rather than merely convenient.
2. **d16 → d64 = +6.7 points is resolved**: against a pooled sd of ~0.020 that is 3.3σ.
   Unlike the probe-gap trend (§30c), this one survives its own noise comfortably.

The mechanism is worth a hypothesis rather than a claim: at 16 dimensions the embedding
table is small enough that which cities happen to land near each other at initialisation
constrains what can be learned, so run-to-run variation in initialisation propagates into
the final metric. At 64 there is room for every city to find a position regardless. This
is untested — it predicts the spread should fall further at d128, which the remaining
Wave 2 seeds will show.

## §31 — Task 43 Stage 1: cross-region examples are buildable, the predicted obstacle is not the real one, and §30a's premise needs qualifying  [CORPUS DESIGN · METHOD]

Feasibility only. Nothing was trained. Everything below is measured on the §26h/§28b
operating point (pop≥50k, V=9,521, k=6, W=50 km, `winlocal` α=19.0247, cap_c=4, cap_f=max,
water rule `max`), 500 attempts per arm, `scripts/task43_crossregion.py` →
`runs/aug28/t43_feasibility.json`, and 4,000 main-corpus attempts in
`scripts/task43_memacct.py` → `runs/aug28/t43_memacct.json`.

**"Region" is not left informal.** The two cluster centres are required to sit in
*different `swm.probes.blocked_folds` cells* — k-means, k=5, on true xyz, the same
partition the §29e probe holds out — and more than 3,000 km apart. So the auxiliary
examples exert their gradient across exactly the boundary the probe tests. Fold sizes are
[3892, 2459, 831, 1083, 1256].

### 31a · The three numbers, and the junction is not where the design fails

For the design as specified — two 500 km-radius clusters, a thin skeleton of nearest
cities to evenly spaced waypoints on the A→B geodesic, k=6, window-referenced cap:

| quantity | value | main corpus for comparison |
|---|---|---|
| **junction connectivity** | **94.1%** of skeleton nodes have an admissible edge outside their own cluster | — |
| **cross-cluster label coverage** | **22.9%** of A×B pairs (component), 23.0% labelled | — |
| **acceptance** | **42.6%** | 77.92% (§28b: 77.93%) |
| **largest-component share** | **0.659** | 0.803 (§26f) |

**The Great Belt argument does not transfer, and the reason is worth stating.** §43
predicted that a skeleton node adjacent to a dense cluster has all six nearest drawn
neighbours inside that cluster, so the next skeleton node never enters the candidate set,
and that "the union convention does not rescue it, since the next skeleton node is
symmetrically placed". Read three ways:

| reading | base | (b) geodesic band | route-sited skeleton |
|---|---|---|---|
| as specified, all skeleton nodes | 94.1% | 99.6% | 99.6% |
| the cluster-*adjacent* node only | 87.4% | 91.6% | 96.7% |
| **rank-capture rate** — all k nearest drawn neighbours inside one cluster | **4.1%** | 0.2% | 1.7% |
| **union rescues a captured node** | **76.1%** | 46.0% | 83.1% |

The mechanism is real but rare, and mostly undone. **The symmetry premise is false for a
chain leaving a cluster.** The adjacent node is captured; the *second* node is not
symmetrically placed, because the cluster is further from it than its own chain neighbour
is. It therefore keeps the adjacent node in its own k-NN list, and the union admits the
edge the adjacent node's ranking refused. `tests/test_task43.py` asserts this on synthetic
geometry independently of the generator, including the control that does break: two nodes
placed equidistant from the cluster and far from each other genuinely cannot see one
another. Capture requires gap < spacing, which is a condition, not the generic case.

### 31b · What is actually binding: water, and the geodesic is the wrong place to put a connector

Bridging edges — candidate pairs whose endpoints end in *different components* — cut by
each condition, per graph:

| arm | cut by water | cut by cap | cross coverage |
|---|---|---|---|
| base, k=6 | **18.9** | **0.0** | 22.9% |
| base, water off (W=∞) | 0.0 | 0.0 | **72.5%** |
| base, skeleton on the **admissible route** | 11.0 | 0.0 | 58.1% |

The cap adjudicates nothing at the junction at k=6 — zero bridging edges cut. The
window-referenced cap was used throughout, as specified, and under it the cap is
simply not the binding rule. Water is: switching it off triples coverage and lifts
largest-component share 0.659 → 0.888. (§43's separate concern about a *subset*-
referenced scalar cap is withdrawn unmeasured rather than carried forward — §13.)

**And the geodesic is the wrong locus.** Between two blocked-region folds more than
3,000 km apart the geodesic frequently runs over open ocean, where the corridor band holds
no cities at all. Siting the same thin skeleton on the *global proxy graph's own shortest
path* (§30a's construction: realized cap 1,603 km as an absolute cap, k=6, W=50) raises
coverage 22.9% → 58.1% and largest-component share 0.659 → 0.815, at no memorisation cost.
Conditional on both centres lying in the global LCC — 68.2% of draws — the geodesic base
reaches only 33.0%.

### 31c · The three variants

| variant | junction | cross coverage (component) | acceptance | LCS | verdict |
|---|---|---|---|---|---|
| **base** | 94.1% | 22.9% | 42.6% | 0.659 | works, weakly |
| **(a) k=12 / 18 / 24** | 94.6 / 94.7 / 94.7% | 28.4 / 29.3 / **31.0%** | 22.6 / 19.4 / **18.4%** | 0.692–0.706 | **reject** |
| **(b) dense corridor, geodesic band** | 99.6% | **7.2%** | 41.8% | 0.616 | **reject** |
| **(c) direct cross-cluster supervision** | n/a | **67.1%** (97.9% given a land route) | 34.8% | 0.592 | **works** |

**(a) buys 8 points of coverage for 24 points of acceptance**, and does it by adding
candidate edges that are then cut by water — bridging edges cut by water rise 18.9 → 124.0
from k=6 to k=24. This is §20f's finding again from a new direction: the cap is the binding
rule and k is the nearly-inert one. It also densifies the clusters, which is the cost §43
anticipated.

**(b) as specified is worse than doing nothing to the connector** — coverage falls to 7.2%,
below base's 22.9%, while mean n grows 198 → 314. The reason is instructive: base's
skeleton snaps each waypoint to the *nearest city anywhere*, which lets the thin line leave
the geodesic and walk around water. Sampling a band around the geodesic removes exactly
that freedom, and a band that is empty over the crossing gains nothing from being sampled
densely. Re-sited on the admissible route, (b) is the strongest geometric arm (72.3%
coverage, 51.6% acceptance, LCS 0.912) — but at mean n=537 with 341 corridor nodes, which
is the "variable-density wide window rather than a two-cluster design" cost §43 named, and
it is the worst arm per unit of compute (0.063 cross labels per drawn city against base's
0.175 and the route-sited thin skeleton's 0.288).

### 31d · §30a's premise is overstated: the main corpus already spans regions — but only four region pairs of ten

Measured over 3,117 accepted main-corpus examples at the operating point:

| quantity | value |
|---|---|
| finite labels per accepted example | 211.5 |
| labels meeting the cross criterion (different fold **and** > 3,000 km) | **5.35%**, 11.3 per example |
| accepted examples carrying at least one | **29.3%** |
| median / max separation of those labels | 3,945 km / 5,936 km |
| labels over 3,000 km regardless of fold | 17.65% |
| labels crossing a fold regardless of distance | 8.65% |

§30a's account — "every example is one 3,000 km window, so no gradient ever relates a city
in one region to a city in another" — is **false as stated**. A 3,000 km *radius* window
admits pairs up to 6,000 km apart, and the blocked-region folds are continent-scale, so a
window sited near a fold boundary straddles it. The corpus already delivers ~11 cross-fold
labels per example.

**What rescues the account is which region pairs those labels join.** Ten unordered
cross-fold pairs exist. The main corpus's cross-fold supervision touches **four**, and
68.0% of it is a single pair:

| fold pair | share of main-corpus cross labels | share under variant (c)'s centre rule |
|---|---|---|
| 0–1 | **0.6799** | 0.2849 |
| 1–3 | 0.2030 | 0.0782 |
| 2–4 | 0.1003 | 0.0310 |
| 0–3 | 0.0169 | 0.1294 |
| 0–2, 0–4, 1–2, 1–4, 2–3, 3–4 | **0.0000** each | 0.0993 / 0.1501 / 0.0628 / 0.0949 / 0.0276 / 0.0418 |

So the corrected statement is sharper than either the original or its naive refutation:
**the objective already asks for a shared frame between adjacent regions along the four
boundaries a 3,000 km window can straddle, and never asks for one between the other six
pairs.** That is consistent with §12's finding that a positional probe transfers within a
continent and fails across every continent pair tested — the supervision pattern and the
transfer pattern have the same shape.

### 31e · Variant (c)'s memorisation budget, and what it is really worth

(c)'s cross labels are full-graph distances, independent of the drawn subset, so a
set-blind model gets them exactly right — §22's standing requirement that corpus-design
changes carry the memorisation bound applies. Per accepted (c) example: 47.0 memorisable
cross labels against 157.7 finite labels, contributing 1,860 of 13,586 triples orderable
from memorised labels alone (7,299 counting triples with one memorised label).

Corpus-wide bound under a mix fraction f, B(p) = (1−p)·B₀ + p, conservative accounting:

| f (share of examples) | p memorisable | bound vs §5 **44.60%** (whole corpus, T=1) | bound vs §22e **59.49%** (T≥10) |
|---|---|---|---|
| 1.0% | 0.0032 | 0.4478 (+0.18 pp) | 0.5962 (+0.13 pp) |
| 2.0% | 0.0065 | 0.4496 (+0.36 pp) | 0.5975 (+0.26 pp) |
| 5.0% | 0.0163 | 0.4551 (+0.91 pp) | 0.6015 (+0.66 pp) |
| 10.0% | 0.0334 | 0.4645 (+1.85 pp) | 0.6084 (+1.35 pp) |
| 20.0% | 0.0697 | 0.4846 (+3.86 pp) | 0.6231 (+2.82 pp) |

**Largest safe fraction: 1.40% at ≤0.25 pp erosion, 2.79% at ≤0.5 pp, 5.51% at ≤1.0 pp.**
Both bounds are carried because they are different triple populations, not competing
estimates of one quantity (§26c). The adversarial restriction (margin ≥ 0.10, ordering
contrary to great circle) is assumed to select the same share of triples in both example
types; p is computed on the unrestricted population.

**The honest reading of that budget.** At 2.79% of the mix, (c) raises the corpus's
cross-criterion label count from 11.3 to 12.3 per example — **+8.8%**, which is nearly a
null intervention on the quantity (c) exists to move. It is *not* a null intervention on
the quantity that matters, which is §31d's fold-pair coverage: those labels reach six
region pairs that currently receive **zero** cross-region gradient. The case for (c) is
qualitative, not volumetric, and it should be argued that way rather than on label counts.

### 31f · Recommendation — (c), at ≤5% of the mix, with the exam re-scoped

**Take (c).** It is the only variant that clears all three numbers: 67.1% cross-cluster
coverage unconditionally and 97.9% conditional on a land route existing, 34.8% acceptance,
and the highest cross-label yield per drawn city (0.252) of any non-diagnostic arm. (a)
and (b) both fail on their own numbers, not on judgement — (a) costs 24 points of
acceptance for 8 of coverage, (b) as specified is *worse than base*.

Three conditions on taking it:

1. **Mix at ≤5%, not at the 2.79% half-point-erosion figure.** 5.51% costs 1.0 pp of the
   §5 bound (44.60% → 45.51%) against a model at 73.8% — the +29.2-point headline becomes
   +28.3. That is a real cost and it should be reported as a standing column, not absorbed.
2. **Exclude (c)'s pairs from the exam, and say so.** The exam is drawn from the main
   example type; §31d shows the overlap is small but non-zero (5.35% of main-corpus labels
   meet the criterion, concentrated on fold pair 0–1). Excluding them makes the accuracy
   claim clean rather than merely defensible.
3. **The memorisation objection does not bind the probe read-out, and this should be
   stated rather than left implicit.** The blocked-region R² is not an accuracy claim and
   is not protected by the set-blind bound. Storing a global distance table over
   cross-region pairs in a d_embed-sized embedding is close to constructing a metric
   embedding of them, so for the probe question memorisability is not a confound. It is a
   confound only for the accuracy headline, which condition 2 handles.

**And name the follow-up now, because a negative (c) is the outcome §43 says is most
valuable and is also the one hardest to interpret.** (c) supervises cross-region distance
*without requiring a path through the drawn subset*, so a model can satisfy it with a
mechanism disjoint from the one the main corpus trains — a pair-keyed correction rather
than an integrated frame. If (c) returns negative transfer, that is not yet "the model will
not build a global frame when explicitly asked"; it may be "the model routed around the
objective". The disambiguating arm is the **route-sited thin skeleton** (58.1% coverage,
38.2% acceptance, LCS 0.815, mean n=212, **no memorisation cost and therefore no mix
cap**), which forces the cross-region distance to be *composed* from admissible hops —
the same mechanism as the main corpus. It should not be the primary arm, because it
answers a weaker question; it is the control that makes a negative (c) interpretable.

Two smaller design notes measured along the way. Forcing the tagged source into a cluster
rather than drawing it uniformly costs nothing and raises cross-label yield (base 34.7 →
36.2; route-sited skeleton 61.2 → 64.1; route corridor 33.6 → 78.2), because under a dense
connector a uniform source usually lands in the corridor and the example delivers no A↔B
gradient at all. And the unconditional coverage figures are held down by the 31.3% of the
vocabulary outside the global LCC, exactly as §30a's caveat says; the conditional column is
the one to design against.

### 31g · Prediction, recorded before Stage 2

Restated from §43 and left standing: if cross-region examples produce positive
blocked-region transfer, the local-chart result is a property of the objective rather than
the architecture. If transfer stays negative even under direct cross-region supervision,
the claim strengthens considerably. §31d sharpens what "cross-region" has to mean for
either reading to hold — the six fold pairs currently receiving zero gradient are where the
test has power, and transfer should be reported per fold pair rather than pooled, because
the four already-supervised pairs cannot discriminate the hypotheses.

### 31h · Code written for this pass

| File | Purpose |
|---|---|
| `scripts/task43_crossregion.py` | The auxiliary example type and all 16 arms; junction connectivity in three readings, cross-cluster coverage, acceptance, largest-component share, and the per-condition bridging-edge decomposition. Caches the §30a global proxy graph and its all-pairs distances to `data/cache/t43_globalgraph.npz`. |
| `scripts/task43_memacct.py` | Main-corpus reference at the operating point; the fold-pair coverage comparison; variant (c)'s mixing table and safe-fraction solve. |
| `scripts/task43_report.py` | Renders both artifacts as the tables above. Computes nothing itself. |
| `tests/test_task43.py` | Nine tests pinning the union-convention rescue on synthetic geometry, including the symmetric-placement control that does break. |

Success was decided from the artifacts (`runs/aug28/t43_feasibility.json`, 16 arms × 500
attempts; `runs/aug28/t43_memacct.json`, 3,117 accepted of 4,000), not from launcher exit
status — §29d. The launcher for this pass prints `### T43 STAGE1 DONE` unconditionally and
did so on a run that had been killed mid-arm.

## §32 — Task 43 Stage 2: the six starved fold pairs have no travel distance at all  [CORPUS DESIGN · KEY RESULT]

This was found before any training was launched, and it contradicts the premise the Stage 2
task was built on. Recorded first because it changes what the run can mean.

### 32a · Six of the ten fold pairs are not under-supervised — they are undefined

§31d established that the main corpus's cross-fold supervision joins only four of the ten
blocked-region fold pairs, with 68.0% of it on one pair, and framed the other six as
*starved*: receiving no cross-region gradient, and therefore the place where an auxiliary
example type would have power. Measured directly on the §30a global proxy graph (realized
cap 1,603 km, k=6, W=50 km), the share of cross-fold city pairs with a **finite** travel
distance is:

| fold pair | regions | city pairs | finite travel distance | median |
|---|---|---|---|---|
| 0–1 | Asia ↔ Europe/MENA | 9,570,428 | **77.83%** | 8,341 km |
| 0–3 | Asia ↔ Africa | 4,215,036 | **76.75%** | 16,295 km |
| 1–3 | Europe/MENA ↔ Africa | 2,663,097 | **91.38%** | 8,851 km |
| 2–4 | S. America ↔ N. America | 1,043,736 | **13.44%** | 4,748 km |
| 0–2 | Asia ↔ S. America | 3,234,252 | **0.00%** | — |
| 0–4 | Asia ↔ N. America | 4,888,352 | **0.00%** | — |
| 1–2 | Europe/MENA ↔ S. America | 2,043,429 | **0.00%** | — |
| 1–4 | Europe/MENA ↔ N. America | 3,088,504 | **0.00%** | — |
| 2–3 | S. America ↔ Africa | 899,973 | **0.00%** | — |
| 3–4 | Africa ↔ N. America | 1,360,248 | **0.00%** | — |

The k-means folds are recognisable: 0 is East and South Asia (CN, IN, JP, ID), 1 is
Europe/Middle East/North Africa/Russia, 2 is South America, 3 is Sub-Saharan Africa, 4 is
North America. **The four pairs with a finite distance are exactly the four that lie
inside Afro-Eurasia** (plus the Americas' internal pair). **The six with none are exactly
the transoceanic ones.**

> **The six pairs the Stage 2 task designates as "the experiment" are the six for which
> the supervised quantity does not exist.** They are not under-supervised windows. Travel
> distance between them is undefined, so no auxiliary example of any kind can label them:
> not a route-sited skeleton, which has no admissible route to site itself on, and not
> direct full-graph supervision, whose label is `inf`. This is §17's continental
> disconnection — the nearest Asian and North American cities of this vocabulary are
> 4,450 km apart, 6.5× the length cap, and the Americas remain a separate component at
> every (rule, W, cap) tested including W = ∞ — now stated at the granularity the probe
> actually uses.

**This contradicts the framing of the Stage 2 prompt**, which held that "the question is
whether fold-pair coverage produces global registration" and that "those six are the
experiment". Coverage cannot be the lever for them. §31d's own wording is also too weak
and is corrected in §13: it said six pairs "receive zero gradient", which is true, and
implied that supplying gradient was a design choice, which it is not.

### 32b · What that leaves, and why it is still a real experiment

Three things survive, and together they are a better test than the binary the prompt
described.

**1. A dose-response test on the four connected pairs.** Those four differ in supervision
density by a factor of 40: pair 0–1 carries 68.0% of the corpus's cross-fold labels, 1–3
carries 20.3%, 2–4 carries 10.0%, and 0–3 carries **1.7%**. If registration follows
coverage, transfer should track that ordering, and multiplying the supply to the
under-supervised pairs should move them specifically. Both Stage 2 arms therefore sample
the fold *pair* uniformly rather than sampling centres uniformly — without that, an
auxiliary type reproduces the corpus's own imbalance and pours its gradient into the pair
that is already best supervised. Realized over a 300-step check with eight workers, the
skeleton arm delivered 0–1: 6,513, 0–3: 3,455, 1–3: 4,768, 2–4: 3,897 auxiliary examples,
i.e. **0–3 rises from 1.7% of cross-fold supervision to 18.5%**.

**2. The six disconnected pairs become a within-run control rather than the treatment.**
No arm can change their supervision. Anything that moves there moved for a reason other
than cross-region gradient — a shift in the embedding's global scale, a probe artefact, a
seed. A result on the four that is not accompanied by a matching drift on the six is
therefore attributable; one that is accompanied by it is not. That is a stronger design
than the prompt's, and it costs nothing.

**3. The structural claim itself is the sharpest form of the local-charts result.** §30a
established that a global 3-D frame exists for the metric *on its largest connected
component*. §32a says the component is Afro-Eurasia, and that no metric relation of any
kind is defined between it and the Americas under these rules. So for six of ten region
pairs the model is not failing to register charts it was asked to register — the task
never contained a fact that would register them. The honest statement of the whole
line of work is now: **the objective asks for a shared frame across four region pairs and
supplies no information whatever about the other six**, and §29e's pooled blocked-region
failure is measured over a mixture of the two.

### 32c · What this would take to test properly, if it is wanted

Registering the Americas to Afro-Eurasia requires supervising a quantity that is defined
between them. Travel distance is not. The options, none of which was taken here because
each changes the task rather than the corpus:

* **Great-circle distance as an auxiliary label across disconnected pairs.** Defined
  everywhere, and it is the quantity a "global frame" would predict. It is a different
  objective, and mixing it in means the corpus no longer supervises one metric.
* **Sea links.** Admitting a small number of long over-water edges (a shipping-lane rule
  rather than W = 50 km) makes travel distance defined and keeps one metric. It changes
  the corpus that every previous section measured.
* **Accept the limit and report it.** The blocked-region probe should be reported *split*
  into within-component and cross-component region pairs, because pooling them averages a
  question the model could answer with one it was never given the information to answer.

The third is free and is applied from here on: `scripts/task43_transfer.py` reports the
four connected pairs and the six disconnected ones separately, never pooled.

### 32d · Four infrastructure defects found launching Stage 2, three of them silent

Recorded because every one of them produced a job that looked healthy. The pass was
specified with "success is read from artifacts, never exit status" and "a lockfile on
every output path" as prerequisites; both earned their place within the first two hours.

**1. A host that reports GPUs and initialises none.** `gpusrv11` advertises three
Quadro RTX 4000s, `nvidia-smi` lists them, and `torch.cuda.is_available()` returns False
with `Error 101: invalid device ordinal` — the §28c-i dead-GPU failure, now on a second
machine. `train_fresh.py` prints `warning: CUDA unavailable, training on CPU` and
continues. Two arms ran for an hour logging steps at plausible rates and low stall while
producing something that could never finish 60,000 steps. **Launchers now assert a usable
CUDA device and abort before training rather than degrading into a warning.** A fleet
probe found `gpusrv11` is the only affected host of seven; the other six initialise all
their devices.

**2. `big` OOMs on an 8 GB card and the artifact check is what caught it.** The 256×8
configuration needs more than a Quadro RTX 4000 has; it requires an RTX 4000 Ada (20 GB).
The run died with `torch.OutOfMemoryError` after writing `config.json` and nothing else.
The log's shell status was uninformative, exactly as §29d predicts; the verdict block
reported `FAIL last_step=None` correctly. **Host selection for `big` is a memory
constraint, not just a free-GPU count.**

**3. Two processes wrote one log path.** A killed launcher runs its verdict block after
the replacement run has already truncated and reopened the same file, and the two
interleave over NFS. Artifacts were unaffected — which is the entire point of deciding
success from them — but the log became unreadable, and a stale NFS view of it produced
one false failure alarm. **Log paths now carry host and pid**, with a symlink at the
stable name for convenience.

**4. Editing a launcher while instances of it are running corrupts them.** This is the
one worth remembering. `bash` reads a script incrementally by byte offset, so an edit that
shifts offsets makes an already-running instance resume mid-file. Recalibrating the
`direct` arm's mix fraction did exactly that: two killed runs resumed past their dead
`python` call, re-entered the training block with the *pre-edit* `FRAC` still set in their
shell environment, and relaunched themselves under the superseded configuration. They then
raced the intended relaunches, which died on `LockHeld` against `summary.json`.

> **The lock is what made this recoverable.** Two processes genuinely tried to write one
> run directory, and the guard refused the second rather than letting them interleave a
> checkpoint. The defect was caught by noticing the *realized* mix was still 6.33% when
> the recalibration should have produced 5.0% — i.e. by reading an artifact, not a log.
> Launches now go through `.scratch/launch_frozen.sh`, which copies the launcher to a
> private timestamped path and executes that, so the source can be edited freely while
> runs are in flight.

**A fifth item, not a defect but a calibration error of mine.** `MixedGenerator`
substitutes an auxiliary example per *call*, not per accepted example, so a requested
fraction is inflated by the two types' different acceptance rates:

    realized = frac / (frac + (1 - frac) * p_accept_main)

At `frac=0.05` and `p_accept_main=0.779` that is **6.33%**, measured, against the ≤5% the
memorisation budget allows (§31e). The docstring claimed the opposite and has been
corrected. The `direct` arm was relaunched at `frac=0.0394`, which targets a realized
5.0%; the `skeleton_route` arm's 20% request realizes **24.3%** and is left alone, because
its labels are subset-specific and carry no cap. **Every run records what it actually got
in `mix.json`, and the realized figure is the one reported.**

## §33 — Task 43 Stage 2: cross-region supervision does not register the charts, and asking harder makes both the task and the frame worse  [KEY RESULT · NULL RESULT]

Two arms against the existing three-seed baseline, all d_embed=64, body 128×6, 60,000
steps, three seeds each, scored on the **identical frozen `t28` exam** (105,633 seenwin
triplets, 6,239 adversarial — the same file the baseline was scored on, so the arms are
comparable by construction rather than by argument).

### 33a · What was actually trained

| arm | requested mix | **realized mix** | seenwin adversarial *(trained on: own mix; evaluated on: shared t28 exam)* | heldwin | gen stall |
|---|---|---|---|---|---|
| baseline, no auxiliary examples | — | — | **0.8243 ± 0.0033** | 0.8146 | 0.5% |
| `skeleton_route` | 20% | **24.3%** | **0.7750 ± 0.0218** | 0.7728 | 19.9–24.7% |
| `direct` | 5% | **5.01%** | **0.8177 ± 0.0137** | 0.8112 | 17.6–46.1% |

Per seed — `skeleton_route` 0.7947 / 0.7516 / 0.7787; `direct` 0.8154 / 0.8323 / 0.8053;
baseline 0.8277 / 0.8211 / 0.8242.

**Stall exceeds 10% on both auxiliary arms, so no efficiency or throughput claim is made
from them** — the task's own rule. Correctness is unaffected: stall delays batches, it
does not change them.

**Seed sd rose 4–7× on the auxiliary arms** — 0.0033 at baseline against 0.0218
(`skeleton_route`) and 0.0137 (`direct`). That is not a nuisance to note and pass over: a
configuration whose seed-to-seed spread multiplies by four when an auxiliary objective is
added is showing that the two objectives conflict. It is also why the per-pair σ values in
§33b are as large as they are relative to the movements.

⚠ **The stall range quoted for `skeleton_route` is wrong.** Seed 0's realized stall is
**0.5%**, not in the 19.9–24.7% band — that band is seeds 1 and 2 (24.8% and 19.9%). Seed
0 is the run that was relaunched (§35i).

`direct` loses **0.7 points** against the baseline, which is **0.8σ** — a non-difference.
`skeleton_route` loses **4.9 points**, which is far outside seed noise. Auxiliary examples
at a quarter of the mix cost real task accuracy.

### 33b · The result: nothing transfers, and the treated pairs get worse

> **Provenance (retro-stamped, Task 45 §35a).** (site=`embed_table`;
> fold_design=`one_fit_one`; reader=`linear` and `mlp`; target=`ecef_abs`;
> alignment=`align_from_fit`; split_rng=0;
> region_file=`data/cache/t43_region.npz`@`da1ccf45741825eb`;
> checkpoint=`{t39_d64,t43sk,t43dr}_transformer_seed{0,1,2}/ckpt_final.pt`; seeds 0–2).
> Source artifact `runs/aug28/t43_transfer.json`.
>
> ⚠ Three corrections apply to everything below and are recorded in §13:
> **(i)** 108 of the 180 cells are cross-component and out of scope — the headline count is
> **0 of 72** (§35j); **(ii)** the `skeleton_route` seed 0 row was scored on a **superseded
> checkpoint** (§35i); **(iii)** the MLP-reader cells are not admissible evidence under
> this fold design (§35c). The substantive conclusion is unchanged and is *strengthened*
> by §35d–§35f, which place these tables on a calibrated scale for the first time.

**Zero of 180 off-diagonal fold-pair cells are positive**, across three arms × three seeds
× ten pairs × two directions. Zero of 270 continent cells. Zero of 180 under the linear
reader. Not one cross-region cell in any arm is better than predicting the mean.

Change against baseline, both directions pooled, three seeds, with the seed-to-seed
standard error of the difference:

| fold pair | main-corpus share | baseline | `skeleton_route` | `direct` |
|---|---|---|---|---|
| **connected — treated** | | | | |
| Asia ↔ Europe/MENA | 68.0% | −10.45 | −12.62 (**−2.18**, 4.9σ) | −11.17 (−0.72, 1.6σ) |
| **Asia ↔ Africa** | **1.7%** | −10.44 | −11.64 (**−1.20**, 2.8σ) | −11.78 (**−1.34**, 5.3σ) |
| Europe/MENA ↔ Africa | 20.3% | −7.59 | −8.51 (**−0.91**, 3.1σ) | −7.42 (+0.17, 0.5σ) |
| S.America ↔ N.America | 10.0% | −13.37 | −13.67 (−0.30, 0.7σ) | −13.05 (+0.32, 0.8σ) |
| **disconnected — control, untreatable** | | | | |
| mean over the six | 0 (undefined) | — | −0.386 | −0.104 |

> ⚠ **Restated, Task 45.** The dose–response *claim* does not hold as stated, though the
> conclusion it supports does. `skeleton_route` ran a **24.3%** mix and `direct` **5.0%** —
> nearly 5× — and Asia↔Africa moved **−1.20** and **−1.34**, the same magnitude. The two
> arms also disagree about which pair moved most: `skeleton_route`'s largest movement is
> Asia↔Europe, `direct`'s is Asia↔Africa. There is no dose–response curve here. What the
> data support is the weaker and still sufficient statement: **an auxiliary cross-region
> stream degrades cross-region probe extrapolation on the pairs it touches, and improves
> it nowhere.**

**The dose-response test is answered, and the answer is negative.** Asia ↔ Africa is the
pair the design was built to move: it carries **1.7%** of the corpus's cross-fold labels,
and pair-balanced auxiliary sampling raised it to **18.5%** of the auxiliary stream — a
tenfold change in supply, 57,000 auxiliary examples on that pair alone in each
`skeleton_route` seed. Its transfer went from **−10.44 to −11.64** under the skeleton arm
(2.8σ) and **−11.78** under direct supervision (5.3σ). It got *worse*, significantly,
under both.

**The control behaves as a control should.** The six disconnected pairs cannot be treated —
no auxiliary example can label them — and they drift by −0.386 (skeleton) and −0.104
(direct). The four treated pairs move −1.148 and −0.393. So roughly a third of the
skeleton arm's degradation is a global drift affecting everything, and the rest is
specific to the pairs that received the gradient. **The intervention's specific effect on
its targets is negative.**

**The probe still works within regions**, so this is not a broken measurement: diagonals
are +0.52 to +0.96 in every arm (Europe/MENA actually *improves*, 0.868 → 0.959 under the
skeleton arm). Local charts remain excellent; they remain unregistered.

### 33c · Against the prediction recorded before the run

The Stage 2 prompt recorded: *"If covering the starved fold pairs produces positive
blocked-region transfer on those pairs specifically, the local-chart result is a property
of supervision coverage rather than of the architecture. If transfer stays negative on the
six even under direct supervision, the claim strengthens considerably."*

**Neither branch is reachable as written, because §32a showed the six starved pairs have no
travel distance to supervise.** ⚠ **Say this plainly: the recorded branch was not
tested, and an analogue was substituted.** The prediction was made about the six starved
pairs; §32a made them unreachable; what was then measured is **dose on pairs that were
already supervised**, which is a different question with a different meaning. Reporting the
substitution as though it were the recorded branch would be the §26c error in another
form. The analogue is worth reporting — it is just not the thing that was predicted. What was testable is the four connected pairs, where
supervision density spans 40× and could be multiplied. On those:

> **Transfer stayed negative, and moved in the wrong direction, at every treated pair
> under both arms.** Multiplying Asia ↔ Africa's cross-region supervision tenfold — with
> subset-composed labels that carry no memorisation shortcut, at a quarter of the training
> mix — did not register the two charts. Supplying the full-graph distance directly, which
> is the strongest form of the request available, did not either.

This is the outcome the prompt called the one that "strengthens the claim considerably",
obtained on the pairs where the question was answerable. **The model does not build a
global frame when explicitly asked, and the objective is not what was withholding it.**
§30a said a global frame exists in the metric and no model found it; §31d said the
objective barely asks; §33 now says that making the objective ask, hard, changes nothing —
so the limitation is not the supervision coverage. That leaves the architecture or the
representation, and §11's *the map is assembled in context* is the reading still standing.

### 33d · Procrustes: applied here, not applied in §29e or §11c, and inert either way

Asked directly, so recorded directly. Every cell in §32 and §33 — fold pairs **and**
continents, both readers — is Procrustes-aligned by `align_from_fit`: a similarity
transform (rotation, reflection, uniform scale, translation) estimated on the **fit
region only** and applied to the eval predictions. No eval label enters the transform.
This is the variant `swm.probes` sanctions; its module docstring rules out the other one
("*a supervised reader already emits coordinates in the target frame, so fitting a
rotation and scale on the eval split would use eval labels to undo the reader's own
shrinkage and inflate the score*").

**The two earlier results this was compared against do not align at all.** §29e's
blocked-region R² and §11c's continent matrix both go through `run_probe` /
`probe_residual.py`, neither of which calls `align_from_fit` — it has exactly one caller
in the tree, `scripts/task43_transfer.py`.

Ablated on two checkpoints, both readers, alignment on against off:

| checkpoint | reader | diagonal (median) | off-diagonal (median) | positive off-diagonal |
|---|---|---|---|---|
| baseline seed 0 | linear | +0.732 / +0.731 | −15.90 / −15.83 | **0/20 / 0/20** |
| baseline seed 0 | MLP | +0.677 / +0.660 | −16.75 / −16.86 | **0/20 / 0/20** |
| `skeleton_route` seed 0 | linear | +0.722 / +0.720 | −15.05 / −14.95 | **0/20 / 0/20** |
| `skeleton_route` seed 0 | MLP | +0.692 / +0.625 | −18.28 / −18.31 | **0/20 / 0/20** |

**Alignment is near-inert and does not flatter the result.** It lifts the diagonal by at
most 0.067 (the MLP reader, where ridge-style shrinkage is largest) and moves the
off-diagonal median by under 0.11 — in two of the four cells *more* negative, not less.
The positive-cell count is 0/20 under every condition. §33b's conclusion does not depend
on the alignment step in either direction.

**What this does cost is comparability of magnitudes**, and §33's first draft overstated
it. The baseline's numbers were described as "replicating §11c's 40/40" — the *sign
pattern* replicates and the *magnitudes do not*, for reasons that have little to do with
Procrustes. §29e's `blocked_folds` is 5-fold cross-validation: fit on four regions,
predict the fifth, so the probe has seen most of the world. §32/§33 fit on **one** region
(half its cities) and predict another, which is §11c's much harder design. That is why
these cells sit at −7 to −33 where §29e's sit at −1.08 to −1.76. **The three sets of
numbers answer different questions and only their signs should be compared.**

> ⚠ **Incomplete, corrected in §35h.** Fold design is one of *three* differences and not
> the largest. §29e is `blocked_folds(xyz, k=**3**)`, and its R² is **pooled over all
> 9,521 cities**, so its denominator is the global variance rather than a held-out
> region's. Pooling accounts for roughly **10×** and fit breadth for roughly **1.6×**.
> §33's baseline is **not** a replication of §11c — different fold design, different
> scale, agreement in sign only — and that caveat belongs everywhere the comparison
> appears.
>
> The four-cell ablation above is superseded by the full one in **§35g**: 84 comparisons
> across 21 tables, both designs, both readers, both alignment settings. The positive-cell
> count changes in **zero** of them. Both columns are reported from here on, as §33 asked,
> because it costs nothing.

### 33e · Two honest caveats

1. **The skeleton arm's 4.9-point task-accuracy loss is a confound worth naming.** Its
   transfer got worse and its task performance got worse, and a model that is simply worse
   overall is not clean evidence about frames. The `direct` arm is the control for this: it
   costs 0.7 points (0.8σ, a non-difference) and still degrades Asia ↔ Africa transfer at
   5.3σ. So the transfer result does not depend on the accuracy loss.
2. **One quarter of the mix is a large intervention and a small one at once.** It is large
   as a share of training and small as a share of *cross-region* supervision, because the
   auxiliary examples' cross-region labels are still a minority of all labels in an
   example. A design that made cross-region pairs the majority of the loss was not tried
   and is the obvious next arm — though §33b's direction suggests it would trade more task
   accuracy for more of the same.

## §34 — Task 44: the single-seed audit  [METHOD · CORRECTIONS]

Seed variance in this project exceeds several effects reported in it, and one trend has
already been retracted on those grounds (§30c). This enumerates what else was exposed,
ranks it by how load-bearing it is, and re-runs what compute allowed. Rule applied: **a
difference under 2σ against the seed-to-seed standard error is restated as a
non-difference, not left standing with a caveat.**

### 34a · Inventory — what has how many seeds

| configuration | seeds | mean seenwin | sd | range |
|---|---|---|---|---|
| d16 transformer 128×6 | 3 | 0.7577 | 0.0287 | 5.55 pp |
| d32 transformer 128×6 | **1** | 0.7814 | — | — |
| d64 transformer 128×6 | 3 | 0.8243 | 0.0033 | 0.66 pp |
| d128 transformer 128×6 | 3 | 0.8270 | 0.0071 | 1.30 pp |
| `big` transformer 256×8 | **3** (was 2) | 0.8456 | 0.0173 | 3.40 pp |
| d16 null (pair MLP) | **3** (was 1) | 0.5018 | 0.0065 | 1.30 pp |
| d32 / d64 / d128 null | **1** each | 0.4993 / 0.5084 / 0.5015 | — | — |

Five runs were added: `big` seed 2, null d16 seeds 1–2, and depth curves at d64 seeds 1–2.

### 34b · Ranked verdicts

| rank | claim | measured | verdict |
|---|---|---|---|
| **1** | §29c: "`big` beats the sweep's d64 by **+3.3 points** — +3.3 for 5.3× the body" | **+2.13 pp**, se 1.02, **2.1σ** | **MARGINAL — the number is wrong, the sign survives.** At two seeds this was +1.94 pp / 1.0σ, a non-difference; the third seed rescues the direction but not the magnitude. **Quote +2.1 points, not +3.3.** |
| **2** | §29e reading 1 / §28j: "the null's table stays the more MLP-decodable one at **every width**" | d16 **+0.2265, 2.74σ** (3 v 3); d32 0.66σ, d64 0.45σ, d128 0.86σ (1 v 1) | **Established at d16 only.** With three seeds each the d16 comparison rises from 1.54σ to **2.74σ** and stands. The other three widths are single-seed on both sides and resolve nothing individually; what carries them is the direction, 4/4, sign test p=0.0625. **"At every width" must become "at d16, with the direction consistent across four."** |
| **3** | §29a: "the null is flat in d_embed — a range of 0.9 points" | +0.22 pp, se **4.06 pp**, 0.1σ | **NON-DIFFERENCE, and the test has no power.** One seed per width against a 4.06 pp standard error cannot resolve a 0.9 pp range. Flatness is **unrefuted, not established** — a distinction the section did not make. |
| **4** | §29b: "+0.4 (64→128) is not readable at one seed each" | **+0.27 pp**, se 0.45, 0.6σ | **NON-DIFFERENCE, now resolved.** Three seeds at both widths. **d_embed 128 is not worth double the embedding table**, which was left open in §29b and is now closed. |
| **5** | §29b: "+7.0 (16→64) is real — far outside the spread" | +6.67 pp, se 1.67, **4.0σ** | **SURVIVES.** Kept as a positive control: an audit that cannot confirm a real effect is not measuring anything. |
| 6 | §30d: the depth curve at d64, one seed | seeds 1–2 added | The single-seed curve now has company; §30d's own caveat is discharged. |
| 7 | §11 / §12: residual probes, behavioural reconstruction, the transfer matrix — seed 0, and on the superseded baseline checkpoint | not re-run | Already flagged provisional in §13; out of this pass's budget. **Still the largest untouched exposure in the document.** |

### 34c · The null's flatness, stated properly

§29a reads the four null values (0.4993–0.5084) as evidence that per-city capacity buys a
set-blind model nothing, and uses that to attribute the transformer's entire margin to set
use. The three d16 null seeds now give the null's own sd: **0.0065**, tight. That does
*not* rescue the cross-width claim, because three of the four widths still have one seed
and the standard error of a one-versus-one width comparison is 4.06 pp against a 0.9 pp
range. The attribution in §29a is probably right and is **not established by the numbers
offered for it**. Resolving it needs two more seeds at one other width, which was not
affordable alongside Stage 2.

### 34d · What changed in the document

- §29c's "+3.3 points" → **+2.1 points, 2.1σ**, and the efficiency ordering it feeds
  ("+7.0 for +34% parameters against +3.3 for +429%") becomes **+6.7 against +2.1**. The
  ordering is unchanged and sharper.
- §29b's open question on d128 → **closed as a non-difference**.
- §29e reading 1's "at every width" → **d16 only, direction consistent across four**.
- §29a's "the null is flat" → **unrefuted, not established**.

## §35 — Task 45 Stage 0: the transfer metric, calibrated  [METHOD · CORRECTIONS · KEY RESULT]

Every cross-region probe number this project has produced is negative. Nobody had ever
pushed a table with a **known** geometry through the same code to see what a positive
reads, or what a given failure mode scores, and §33d had just established that two code
paths were asking different questions at different scales. So: build synthetic embedding
tables whose geometry we choose, push them through the **production** scoring path
unchanged, and read off the answer.

**Nothing here is scored by new code.** Cells come from `task43_transfer.transfer_matrix`
(`one_fit_one`) and the new `transfer_blocked` (`four_fit_one`), both of which call the
same `_fit_predict` / `align_from_fit` / `_r2` triple they always did; within-region
diagonals come from `swm.probes.run_probe`, untouched. The refactor that made this
possible was verified **bit-identical**: re-running `transfer_matrix` on
`t39_d64_transformer_seed0` reproduces the SHA-256 of every cell in
`runs/aug28/t43_transfer.json` under both readers.

### 35a · The provenance convention

Every probe or transfer number from this point carries a stamped tuple, written into the
result JSON and printed in the caption of every table:

    (site, fold_design, reader, target, alignment, split_rng, region_file, checkpoint, seed)

`fold_design` is one of `one_fit_one` (fit on half of one region, predict another —
§11c's and §32/§33's design), `four_fit_one` (fit on four regions, predict the fifth —
§29e's folds), `city_random` (random held-out cities within a region) and `city_blocked`
(a spatially contiguous held-out sub-block within a region). **`four_fit_one` becomes the
primary transfer design**; `one_fit_one` is retained as the harder secondary variant.
Both are reported everywhere, and no number is compared across designs without saying so.

The synthetic tables all live in one 64×3 orthonormal subspace **R** drawn from
`np.random.default_rng(12345)`, which Stage 1's initialiser reuses, so the calibration
ladder and the injected map are in the same subspace by construction.
### 35b · The ladder

*Provenance for every cell: (site=`embed_table`; target=`ecef_abs`; alignment=`align_from_fit`; split_rng=0; region_file=`t43_region.npz`@`da1ccf45741825eb`; R_seed=12345; synthetic_seed=7; V=9,521). Checkpoint per row; synthetic rows have no checkpoint. `n+` counts positive cells (of 20 for `one_fit_one`, of 5 for `four_fit_one`).*

| table | 1f1 linear | n+ | 1f1 MLP | n+ | 4f1 linear | n+ | 4f1 MLP | n+ | diagonal (1f1, linear) |
|---|---|---|---|---|---|---|---|---|---|
| **T1** one global frame | +1.000 | 20/20 | -5.017 | 1/20 | +1.000 | 5/5 | +0.864 | 5/5 | +1.000 |
| **T2** frame + noise → 0.9 | -2.059 | 4/20 | -17.857 | 0/20 | +0.900 | 5/5 | +0.682 | 5/5 | +0.929 |
| **T2** frame + noise → 0.5 | -5.192 | 0/20 | -17.968 | 0/20 | +0.501 | 5/5 | -0.040 | 2/5 | +0.784 |
| **T2** frame + noise → 0.1 | -6.048 | 0/20 | -16.353 | 0/20 | +0.108 | 3/5 | -0.621 | 0/5 | +0.690 |
| **T3** per-region rotation | -11.529 | 0/20 | -35.440 | 0/20 | -19.434 | 0/5 | -17.824 | 0/5 | +1.000 |
| **T4** rotation + offset 548 km | -12.726 | 0/20 | -37.232 | 0/20 | -29.449 | 0/5 | -13.755 | 0/5 | +1.000 |
| **T4** rotation + offset 1,369 km | -13.565 | 0/20 | -38.301 | 0/20 | -31.163 | 0/5 | -12.798 | 0/5 | +1.000 |
| **T4** rotation + offset 2,738 km | -15.351 | 0/20 | -46.962 | 0/20 | -25.406 | 0/5 | -15.607 | 0/5 | +1.000 |
| **T4** rotation + offset 5,475 km | -20.265 | 0/20 | -57.718 | 0/20 | -17.454 | 0/5 | -37.605 | 0/5 | +1.000 |
| **T4** rotation + offset 10,950 km | -56.547 | 0/20 | -505.790 | 0/20 | -17.182 | 0/5 | -11.598 | 0/5 | +1.000 |
| **T5** rotation + scale ±0.1 | -11.901 | 0/20 | -42.106 | 0/20 | -12.300 | 0/5 | -13.066 | 0/5 | +1.000 |
| **T5** rotation + scale ±0.25 | -12.186 | 0/20 | -55.382 | 0/20 | -13.485 | 0/5 | -13.667 | 0/5 | +1.000 |
| **T5** rotation + scale ±0.5 | -14.135 | 0/20 | -40.878 | 0/20 | -21.468 | 0/5 | -20.767 | 0/5 | +1.000 |
| **T5** rotation + scale ±1.0 | -18.158 | 0/20 | -46.345 | 0/20 | -27.194 | 0/5 | -25.155 | 0/5 | +1.000 |
| **T6** random table | -14.988 | 0/20 | -15.143 | 0/20 | -7.805 | 0/5 | -7.828 | 0/5 | -0.082 |
| baseline seed 0 | -15.896 | 0/20 | -16.755 | 0/20 | -9.837 | 0/5 | -13.701 | 0/5 | +0.732 |
| baseline seed 1 | -16.296 | 0/20 | -16.335 | 0/20 | -9.568 | 0/5 | -16.205 | 0/5 | +0.736 |
| baseline seed 2 | -16.326 | 0/20 | -16.499 | 0/20 | -10.541 | 0/5 | -11.240 | 0/5 | +0.785 |
| `skeleton_route` seed 0 | -15.047 | 0/20 | -18.281 | 0/20 | -10.280 | 0/5 | -17.487 | 0/5 | +0.722 |
| `direct` seed 0 | -15.960 | 0/20 | -15.586 | 0/20 | -10.157 | 0/5 | -14.112 | 0/5 | +0.705 |
| untrained transformer | -14.976 | 0/20 | -15.237 | 0/20 | -7.802 | 0/5 | -7.993 | 0/5 | -0.097 |

T2's three σ are **0.0665 / 0.1337 / 0.1724**, chosen by bisection to hit a `four_fit_one` linear R² of 0.9 / 0.5 / 0.1 and achieving **+0.9000 / +0.5000 / +0.1000**.

T3, T4 and T5 share one set of per-region rotations by construction (the rotation, scale and offset draws come from independent generators), so the three families are directly comparable and each sweep is internally clean.
### 35c · The five recorded predictions

| # | Prediction | Verdict |
|---|---|---|
| **P1** | T1's off-diagonal is strongly positive under both designs; otherwise the protocol is broken and every negative in this document is uninterpretable. | **HOLDS for the linear reader; FAILS for the MLP under `one_fit_one`.** Linear: **+1.0000** in all 20 `one_fit_one` cells and all 5 `four_fit_one` cells, aligned and raw. MLP: **+0.864** under `four_fit_one` (5/5) but **−5.017 median, 19 of 20 cells negative, down to −47.6** under `one_fit_one` — on a table with a *perfect* global frame. **The protocol is sound and the MLP reader is not a valid instrument for `one_fit_one` transfer.** |
| **P2** | T3's off-diagonal lands near −1.0 under `four_fit_one` (a random rotation of centred truth gives SSE = 2·Var, R² = −1). | **Fails as stated; the mechanism is right and it displays elsewhere.** T3 raw under `four_fit_one` is **−19.43**. The analytic argument assumes rotation about the *eval region's own* centroid; T3 rotates about the world origin, which displaces each chart bodily as well. Granting the offset **under `one_fit_one`, where the probe predicts at full magnitude (spread 1.00), returns −0.905** — the predicted −1. Under `four_fit_one` the probe shrinks (spread 0.72) and (b) reads −0.317, pulled toward zero by shrinkage rather than by agreement. |
| **P3** | T3/T4 under `one_fit_one` land in the large negatives, driven by the fit/eval centroid offset rather than anything exotic — and this should be demonstrated, not asserted. | **HOLDS, demonstrated.** Across the offset sweep the raw value moves **−11.53 → −12.73 → −13.57 → −15.35 → −20.27 → −56.55** at offsets of 0 / 548 / 1,369 / 2,738 / 5,475 / 10,950 km, while the offset-granted value is **constant at −0.905 to three decimals** and the spread ratio is **1.00** throughout. The magnitude *is* the offset; the geometry underneath it does not move at all. |
| **P4** | T6 (random table) is near 0 or below on diagonal and off-diagonal. | **HOLDS.** Diagonal **−0.082**, off-diagonal **−14.99** (`one_fit_one`, 0/20) and **−7.81** (`four_fit_one`, 0/5). The real untrained transformer matches it to three decimals (−0.097 / −14.98 / −7.80), which is a useful check that the ladder and the models are being measured by one instrument. |
| **P5** | Model checkpoints, scored under matched design, land between T3 and T5. | **Holds under `one_fit_one`, fails under `four_fit_one` — and the failure is the interesting half.** `one_fit_one`: checkpoints at −15.90 / −16.30 / −16.33 sit between T3 (−11.53) and T5 ±1.0 (−18.16). ✓ `four_fit_one`: checkpoints at **−9.57 to −10.54** are *less negative than every chart model* (T3 −19.43, T5 −12.30 to −27.19) and sit just below the **random table (−7.81)**. Under the primary design the trained tables are nearer to a random table than to any explicit chart model. |
### 35d · The decomposition, and a correction to diagnostic (c)

**(a)** raw R². **(b)** re-scored after granting the probe the eval region's mean error —
it uses eval labels, so it is a decomposition diagnostic and never a headline.
**`spread`** is predicted spread over true spread inside the eval region, added during
this pass because (b) is unreadable without it: a probe that has collapsed to a constant
scores ≈0 there for the uninteresting reason that it predicted nothing. **(c)** uses no
eval labels.

**(c) had to be re-specified.** The task defined it as the principal angles between the
column spaces of the two regions' probe weight matrices. That statistic cannot answer the
question: a column space is invariant to right-multiplication by a rotation, which is
precisely the chart re-orientation being tested. The ladder proves it — T3, which is an
*independent random rotation per region*, reads **45.3°** against T1's **48.0°** for a
single global frame. So `swm.probes.relative_rotation_deg` was added: it solves for the
3×3 frame change between the two solutions (in raw, un-standardised input coordinates —
the per-region scalers otherwise contribute a spurious rotation) and reports the geodesic
angle of its orthogonal factor. It reads **T1 12.8°, T3 118.3°, T6 150.9°**. Both are
reported below; the rotation angle is the one that means what (c) was meant to mean.

| table | design | (a) raw | (b) offset granted | spread | **(c) rotation°** | (c′) principal° |
|---|---|---|---|---|---|---|
| T1 — one global frame | `four_fit_one` | **+1.000** | +1.000 | 1.00 | **12.8** | 48.0 |
| T2 — global frame, R²→0.5 | `four_fit_one` | +0.501 | +0.682 | 1.09 | 10.0 | 33.8 |
| T3 — per-region rotation | `one_fit_one` | −11.529 | **−0.905** | 1.00 | **118.3** | 45.3 |
| T6 — random table | `four_fit_one` | −7.805 | −0.049 | **0.21** | **150.9** | 81.2 |
| untrained transformer | `four_fit_one` | −7.802 | −0.048 | **0.22** | 123.1 | 79.7 |
| baseline seed 0 | `four_fit_one` | −9.837 | **−1.263** | 1.15 | **107.3** | 73.6 |
| baseline seed 1 | `four_fit_one` | −9.568 | **−1.827** | 1.23 | **126.7** | 72.2 |
| baseline seed 2 | `four_fit_one` | −10.541 | **−1.461** | 1.19 | **138.6** | 73.1 |
| `skeleton_route` seed 0 | `four_fit_one` | −10.280 | −1.331 | 1.06 | 138.4 | 74.1 |
| `direct` seed 0 | `four_fit_one` | −10.157 | −1.304 | 1.11 | 140.4 | 72.9 |

Read against the task's own rule — *"if (b) stays near −1 and (c) shows large angles,
local charts are confirmed in the strong form"* — **this is the strong form**, and both
halves now have calibrated scales:

> The three baseline seeds' inter-region rotation is **124.2° ± 15.8° (sd over seeds)**.
> An **independent random rotation per region** scores **118.3°**, which is **inside that
> range**. A single global frame scores 12.8°.
>
> **On the orientation measure, the trained embedding table is statistically
> indistinguishable from a table whose every region was given its own random rotation.**

(b) agrees: −1.26 to −1.83 with spread 1.15–1.23, i.e. the probe is predicting at full
magnitude and the residual really is orientation disagreement, at close to the analytic −1.

**The spread guard earns its place immediately.** The random table's (b) is −0.049, which
read naively says "the axes agree" — but its spread ratio is 0.21, meaning the probe
predicted essentially a constant. Without that column a random table would have looked
like the most registered object on the ladder. Seed sd on the rotation is 15.8°, so the
auxiliary arms (138.4°, 140.4°) are **within 1σ of the baseline mean and are
non-differences**, per §34's rule.
### 35e · Training builds the charts and adds nothing to their registration

Placing the untrained transformer beside the trained ones is the sharpest reading in the
pass, because it is the same architecture and the same table shape:

| | within-region diagonal (random folds, linear) | cross-region, `one_fit_one` | cross-region, `four_fit_one` |
|---|---|---|---|
| untrained | **−0.001** | **−14.98** | **−7.80** |
| synthetic random table | −0.000 | −14.99 | −7.81 |
| baseline seed 0 | **+0.725** | **−15.90** | **−9.84** |

Training moves the diagonal from −0.001 to +0.725 and moves the cross-region number
**the wrong way**. Under `one_fit_one` the trained table is indistinguishable from an
untrained one (−15.90 against −14.98); under `four_fit_one` it is *worse* (−9.84 against
−7.80), and the mechanism is visible in the spread ratio: an untrained probe shrinks to a
constant (0.22) and is merely useless, while a trained probe confidently extrapolates real
local structure into the wrong place at full magnitude (1.15). §11c's "a probe fitted in
Europe does not merely degrade in Asia; it actively mispredicts" is exactly right, and this
is the calibrated version of it.

The synthetic random table and the real untrained table agree to three decimals on every
statistic in the pass, which is a useful internal check that the ladder and the models are
being measured by the same instrument.

### 35f · The diagonals are interpolation, and this is the finding that costs the most

`swm/probes.py` has warned since V=800 that random city folds get easier as the vocabulary
grows — "~100 km to the nearest fitted neighbour at V=800, and ~38 km at V=5000". Measured
at V=9,521 for the first time, per cell:

| fold design | median distance from a held-out city to its nearest **fitted** city |
|---|---|
| `city_random` | **31 km** |
| `city_blocked` | **810 km** |

And the diagonal that §33b offered as proof the measurement works does not survive the
harder split:

| table | diagonal, random folds (linear / MLP) | diagonal, blocked folds (linear / MLP) |
|---|---|---|
| **T1 — one global frame** | **+1.000 / +0.999** | **+1.000 / +0.827** |
| baseline seed 0 | +0.725 / +0.781 | **−0.200 / −0.801** |
| baseline seed 1 | +0.734 / +0.818 | **−0.151 / −1.595** |
| baseline seed 2 | +0.785 / +0.834 | **−0.233 / −0.556** |
| `skeleton_route` seed 0 | +0.726 / +0.772 | −0.508 / −0.999 |
| `direct` seed 0 | +0.709 / +0.840 | −0.536 / −1.386 |
| untrained | −0.001 / −0.672 | −0.502 / −1.179 |

T1 scores **+1.000 under both**, so a blocked diagonal is a test a genuine frame passes
easily; the trained models fail it. §33b's *"the probe still works within regions, so this
is not a broken measurement: diagonals are +0.52 to +0.96 in every arm"* is therefore
**true only of a split whose held-out cities average 31 km from a fitted one**. Hold out a
contiguous ~810 km block of the same region and the same probe on the same table scores
**−0.15 to −0.54** — worse than predicting the mean.

The trained models are still well above the untrained model on the blocked diagonal
(−0.20 against −0.50), so there is real sub-regional structure. But **"local charts,
excellent within region" overstates what is there.** The charts are local in a much
stronger sense than "region-sized": they are neighbourhood-sized, and most of the
within-region diagonal is nearest-neighbour interpolation.
### 35g · Alignment ablation — `align_from_fit` against raw, everywhere

**Verdict, over all 84 comparisons (21 tables × 2 designs × 2 readers): the alignment step
changes the positive-cell count in ZERO of them.** Its largest effect on an off-diagonal
median is **0.352** among the six real checkpoints (`skeleton_route` seed 0,
`four_fit_one`, MLP) and **1.328** among the synthetic tables (T2_lo, `one_fit_one`, MLP);
on a diagonal median it is at most **0.092** (real) and **0.361** (synthetic). §33d's
"under 0.11" was measured on four cells and is a little tighter than the full ablation
supports; the conclusion it was offered for — that no result here depends on the alignment
step in either direction — holds across the whole ladder. §33's request to report both
columns from now on is satisfied by every table in this section.


| table | design | reader | raw | aligned | Δ | raw n+ | aligned n+ |
|---|---|---|---|---|---|---|---|
| **T1** one global frame | `one_fit_one` | linear | +1.000 | +1.000 | +0.000 | 20/20 | 20/20 |
| **T1** one global frame | `one_fit_one` | mlp | -4.988 | -5.017 | -0.029 | 1/20 | 1/20 |
| **T1** one global frame | `four_fit_one` | linear | +1.000 | +1.000 | +0.000 | 5/5 | 5/5 |
| **T1** one global frame | `four_fit_one` | mlp | +0.852 | +0.864 | +0.012 | 5/5 | 5/5 |
| **T3** per-region rotation | `one_fit_one` | linear | -11.529 | -11.529 | -0.000 | 0/20 | 0/20 |
| **T3** per-region rotation | `one_fit_one` | mlp | -35.531 | -35.440 | +0.091 | 0/20 | 0/20 |
| **T3** per-region rotation | `four_fit_one` | linear | -19.407 | -19.434 | -0.027 | 0/5 | 0/5 |
| **T3** per-region rotation | `four_fit_one` | mlp | -18.019 | -17.824 | +0.195 | 0/5 | 0/5 |
| **T6** random table | `one_fit_one` | linear | -14.944 | -14.988 | -0.044 | 0/20 | 0/20 |
| **T6** random table | `one_fit_one` | mlp | -14.676 | -15.143 | -0.467 | 0/20 | 0/20 |
| **T6** random table | `four_fit_one` | linear | -7.771 | -7.805 | -0.035 | 0/5 | 0/5 |
| **T6** random table | `four_fit_one` | mlp | -7.479 | -7.828 | -0.349 | 0/5 | 0/5 |
| baseline seed 0 | `one_fit_one` | linear | -15.826 | -15.896 | -0.070 | 0/20 | 0/20 |
| baseline seed 0 | `one_fit_one` | mlp | -16.861 | -16.755 | +0.107 | 0/20 | 0/20 |
| baseline seed 0 | `four_fit_one` | linear | -9.726 | -9.837 | -0.111 | 0/5 | 0/5 |
| baseline seed 0 | `four_fit_one` | mlp | -13.577 | -13.701 | -0.123 | 0/5 | 0/5 |
| baseline seed 1 | `one_fit_one` | linear | -16.254 | -16.296 | -0.042 | 0/20 | 0/20 |
| baseline seed 1 | `one_fit_one` | mlp | -16.443 | -16.335 | +0.108 | 0/20 | 0/20 |
| baseline seed 1 | `four_fit_one` | linear | -9.499 | -9.568 | -0.069 | 0/5 | 0/5 |
| baseline seed 1 | `four_fit_one` | mlp | -16.349 | -16.205 | +0.143 | 0/5 | 0/5 |
| baseline seed 2 | `one_fit_one` | linear | -16.304 | -16.326 | -0.022 | 0/20 | 0/20 |
| baseline seed 2 | `one_fit_one` | mlp | -16.563 | -16.499 | +0.063 | 0/20 | 0/20 |
| baseline seed 2 | `four_fit_one` | linear | -10.442 | -10.541 | -0.100 | 0/5 | 0/5 |
| baseline seed 2 | `four_fit_one` | mlp | -11.239 | -11.240 | -0.001 | 0/5 | 0/5 |
| `skeleton_route` seed 0 | `one_fit_one` | linear | -14.955 | -15.047 | -0.093 | 0/20 | 0/20 |
| `skeleton_route` seed 0 | `one_fit_one` | mlp | -18.312 | -18.281 | +0.030 | 0/20 | 0/20 |
| `skeleton_route` seed 0 | `four_fit_one` | linear | -10.200 | -10.280 | -0.079 | 0/5 | 0/5 |
| `skeleton_route` seed 0 | `four_fit_one` | mlp | -17.135 | -17.487 | -0.352 | 0/5 | 0/5 |
| `direct` seed 0 | `one_fit_one` | linear | -15.837 | -15.960 | -0.124 | 0/20 | 0/20 |
| `direct` seed 0 | `one_fit_one` | mlp | -15.735 | -15.586 | +0.149 | 0/20 | 0/20 |
| `direct` seed 0 | `four_fit_one` | linear | -9.910 | -10.157 | -0.247 | 0/5 | 0/5 |
| `direct` seed 0 | `four_fit_one` | mlp | -14.023 | -14.112 | -0.089 | 0/5 | 0/5 |
| untrained transformer | `one_fit_one` | linear | -14.943 | -14.976 | -0.034 | 0/20 | 0/20 |
| untrained transformer | `one_fit_one` | mlp | -15.269 | -15.237 | +0.032 | 0/20 | 0/20 |
| untrained transformer | `four_fit_one` | linear | -7.769 | -7.802 | -0.033 | 0/5 | 0/5 |
| untrained transformer | `four_fit_one` | mlp | -8.132 | -7.993 | +0.140 | 0/5 | 0/5 |
### 35h · Three scales, not two — §33d's account of the §29e gap is incomplete

§33d explained the gap between §29e's −1.08…−1.76 and §33's −7…−33 as a **fold-design**
difference: §29e fits on four regions, §32/§33 fit on one. That is one of *three*
differences, and it is not the largest.

`runs/aug27/t39_report_seeds.json` — the artifact §29e was written from — records
`n_eval: 9521` in **every** blocked-region cell. It is not five cells; it is **one pooled
R² over all 9,521 cities, with the global variance as the denominator**. And it is built
from `blocked_folds(xyz, k=**3**, seed=0)`, not the five regions of `t43_region.npz`.

Reproduced exactly, on `t39_d64_transformer_seed0`:

| what is being computed | linear | MLP |
|---|---|---|
| §29e as published — `blocked_folds(k=3)`, pooled over 9,521 cities | **−1.1342** | **−1.3192** |
| this pass, same code, reproduced | **−1.1342** | **−1.3192** |
| `four_fit_one` (k=5), pooled over 9,521 cities | −0.967 | −1.193 |
| `four_fit_one` (k=5), scored per held-out region | **−9.73** | **−13.58** |
| `one_fit_one` (k=5), scored per eval region | **−15.90** | **−16.75** |

Each held-out region's own variance is between **0.85% and 9.4%** of the global variance,
so the same predictions from the same fits differ by about an order of magnitude
depending only on which denominator is used. Decomposing the §29e→§33 gap: **pooling
accounts for roughly 10×, fit breadth for roughly 1.6×.** §33d named the 1.6× and missed
the 10×.

**Consequence for the write-up.** `four_fit_one` is defined here as the *per-held-out-
region* score, because that is the version with an interpretable scale (§35c, P2/P3) and
the one Stage 1's registration index is built on. §29e's pooled number is a different
statistic and is reported under its own name, `four_fit_one_pooled`. The three must never
be put in one column.
### 35i · §33's `skeleton_route` seed 0 was scored on a superseded checkpoint

Found while hand-verifying the runs `check_runs.py` had misjudged.

`runs/aug28/t43_transfer.json`, the source of every §33b number, was written at
**2026-08-28 08:44:23**. The `ckpt_final.pt` and `summary.json` of
`t43sk_transformer_seed0` were written at **11:20:18** and **11:20:22** — *two hours and
thirty-six minutes later*. That arm was relaunched (its `config.json` is stamped 06:47,
while the other two skeleton seeds finished at 06:27 and 06:45) and the transfer matrix
describes the checkpoint it replaced.

The evidence is not circumstantial. Re-scoring the *baseline* with the later
`t43_align_ablation.json` run reproduces `t43_transfer.json` to **eight decimal places**
(−15.8959 / −16.7546, both readers). Re-scoring `t43sk` seed 0 the same way does **not**:

| | diagonal | off-diagonal |
|---|---|---|
| `t43sk` seed 0, linear, as in `t43_transfer.json` | +0.7426 | −14.9100 |
| `t43sk` seed 0, linear, from the current checkpoint | +0.7215 | −15.0475 |
| `t43sk` seed 0, MLP, as in `t43_transfer.json` | +0.6619 | −17.7181 |
| `t43sk` seed 0, MLP, from the current checkpoint | +0.6925 | −18.2814 |

Its task accuracy moved too: `summary.json` says **0.7960**, `t43_transfer.json` says
**0.7947**, and §33a quotes 0.7947. Its generation stall is **0.5%**, not the
"19.9–24.7%" §33a gives for the skeleton arm — that range is the other two seeds.

**One of the three `skeleton_route` seeds in §33 is therefore a different model from the
one now on disk.** §33b's per-pair deltas and their σ values are recomputed from current
artifacts in §35j.
### 35j · What §33 should have counted: 0 of 72, not 0 of 180

§33b's headline is "zero of 180 off-diagonal fold-pair cells positive" and "zero of 270
continent cells". Of the 180 (3 arms × 3 seeds × 20 cells, one reader), **108 are
cross-component pairs**. Measured directly from the §30a global proxy graph — 90
components at this operating point — the share of city pairs carrying a finite travel
distance is:

| fold pair | finite-label share |
|---|---|
| Asia ↔ Europe/MENA | 77.83% |
| Asia ↔ Africa | 76.75% |
| Europe/MENA ↔ Africa | 91.38% |
| S.America ↔ N.America | 13.44% |
| **each of the other six** | **0.0000%** |

A cell between two regions that share no graph component is *computable* — every city has
coordinates — but it tests a registration that **no training signal of any kind could have
produced**, because the supervised quantity does not exist between them (§32a). A
negative there is not evidence about what the objective does with the supervision it has.

**The headline count is 0 of 72**, with the other 108 reported as out of scope. For
continents the split is **0 of 72** answerable against 198 out of scope: Oceania is its
own component as well, so only Africa/Asia/Europe and N./S. America pairs are in scope.
### 35k · Two of the four targets are inadmissible for transfer

Scored on T1, which by construction has a perfect global frame:

| target | `one_fit_one` | `four_fit_one` | diagonal |
|---|---|---|---|
| `ecef_abs` | **+1.000** (20/20) | **+1.000** (5/5) | +1.000 |
| `ecef_centroid_sub` (region centroid) | −14.09 (0/20) | −2.73 (0/5) | +1.000 |
| `latlon` | −2.78 (4/20) | −3.67 (2/5) | +0.994 |

Region-centroid subtraction changes what the target *is* from region to region, which the
probe has no way to know; longitude wraps at ±180°. Both are fine on the diagonal and
neither can be used across regions. **`ecef_abs` is the only admissible transfer target of
the four**, and `component_id` is degenerate under every region-transfer design because a
region lies almost entirely in one graph component.

⚠ **Naming.** This `ecef_centroid_sub` subtracts the *region* centroid on the embedding
table. It is **not** §11's set-centroid-subtracted target, which subtracts the centroid of
the cities present in an example and is a leakage control at the residual stream. The two
are unrelated; keep them apart, as with the two "oracles" (§26).

### 35l · "0 of N cells negative" is a much weaker statement than it reads

The count statistic that carries §11c ("40 of 40 off-diagonal cells negative") and §33b
("0 of 180") is nearly uninformative under `one_fit_one`. T2_mid is a table with a
**genuine global frame** — it scores **+0.501** under `four_fit_one` and **+0.909** pooled
— and under `one_fit_one` it scores a median of **−5.19 with 0 of 20 cells positive**.
Even T2_hi, whose frame recovers at R² = 0.900, manages only 4 of 20.

So "every off-diagonal cell is negative" is consistent with a real, moderately good global
frame. **What carries information is the magnitude and the decomposition, not the sign
count.** The claim survives on this evidence — the trained models are at −15.9 where a
0.5-quality global frame is at −5.2 and a perfect one at +1.0 — but it has to be argued
from where they sit on the ladder, not from a tally of minus signs.
### 35m · Health diagnostics

Cities per region and per fit/eval split (`split_rng=0`, the §33 permutation):

| region | cities | fit | eval |
|---|---|---|---|
| Asia | 3,892 | 1,946 | 1,946 |
| Europe/MENA | 2,459 | 1,229 | 1,230 |
| S.America | 831 | 415 | 416 |
| Africa | 1,083 | 541 | 542 |
| N.America | 1,256 | 628 | 628 |

| table | cond(design) | eval rows outside fit input range (off-diag / diag) | predictions outside fit extent (off-diag) | centred row-norm mean | participation ratio |
|---|---|---|---|---|---|
| **T1** one global frame | 6.99e+16 | 1.000 / 0.020 | 1.000 | 0.9580 | 2.33 |
| **T2** frame + noise → 0.5 | 3.49e+00 | 0.953 / 0.202 | 0.121 | 1.4450 | 9.47 |
| **T3** per-region rotation | 6.96e+16 | 1.000 / 0.024 | 0.998 | 0.8303 | 2.21 |
| **T6** random table | 1.91e+00 | 0.163 / 0.180 | 0.000 | 0.4000 | 63.51 |
| baseline seed 0 | 1.41e+01 | 0.242 / 0.153 | 0.000 | 0.3991 | 8.00 |
| baseline seed 1 | 1.57e+01 | 0.250 / 0.129 | 0.000 | 0.4066 | 7.12 |
| baseline seed 2 | 1.68e+01 | 0.275 / 0.111 | 0.000 | 0.4124 | 6.38 |
| `skeleton_route` seed 0 | 1.34e+01 | 0.298 / 0.153 | 0.000 | 0.4027 | 8.01 |
| `direct` seed 0 | 1.42e+01 | 0.281 / 0.150 | 0.000 | 0.4068 | 7.87 |
| untrained transformer | 1.90e+00 | 0.188 / 0.177 | 0.000 | 0.1594 | 63.57 |

Three things this catches.

**T1's condition number is 6.99e+16** — it is a rank-3 table in a 64-dimensional space, so its standardised design is numerically singular. RidgeCV handles it and T1 still returns exactly +1.000, but T1's conditioning is not comparable to the others'. The real checkpoints sit at **1.4e+01**, well conditioned.

**The input-range column explains T1's MLP failure and does not explain the models'.** On T1, **100%** of off-diagonal eval rows fall outside the fit region's per-dimension input range against 2% on the diagonal — a ReLU reader has nothing to stand on. On the real checkpoints the figure is only **0.242** off-diagonal against 0.153 on the diagonal, so the MLP's `one_fit_one` failure there is not purely range extrapolation.

**Per-region row norms do not support the inflation hypothesis for §33.** The live alternative explanation for §33's −10.45 → −12.62 movement was that the treated regions' rows simply inflated. Per-region centred row-norm means, baseline seed 0 against `skeleton_route` seed 0:

| region | baseline | `skeleton_route` | ratio |
|---|---|---|---|
| Asia | 0.3879 | 0.3941 | 1.016 |
| Europe/MENA | 0.4098 | 0.4056 | 0.990 |
| S.America | 0.4004 | 0.4291 | 1.072 |
| Africa | 0.4053 | 0.4135 | 1.020 |
| N.America | 0.4067 | 0.3966 | 0.975 |
| **global** | 0.3991 | 0.4027 | 1.009 |

The treated regions (Asia, Europe/MENA, Africa) are **not** inflated relative to the untreated ones; the whole table scales together. **Row-norm inflation is excluded as the explanation for §33's movement.**

sha256: region file `da1ccf45741825eb`; checkpoints are stamped per row in `runs/aug29/t45_stage0_calibration.json`.

## §36 — Task 45 Stage 1a: the gain pilot, and what the trajectory already shows  [KEY RESULT]

Four 2,000-step arms, `f` ∈ {0, 0.25, 0.6, 0.9}, all four inheriting `t39_d64_transformer_seed0`'s config and changing only the embedding initialiser (plus `steps` and `n_workers`, both named in the machine-generated diff).

**The f = 0 arm is an addition to the task's three.** The §33 baseline saved no embedding table before step 5,000, so its early trajectory cannot be recovered, and without it "the injected signal survived" has nothing to be read against at 250–2,000 steps. Its loss is cross-checked against the real baseline's `history.json` at the same steps.

### 36a · Registration index against step

*Provenance: (site=`embed_table`; fold_design=`four_fit_one`; reader=`linear`; target=`ecef_abs`; alignment=`align_from_fit`; split_rng=0; region_file=`t43_region.npz`@`da1ccf45741825eb`; checkpoint=`<run>/emb/emb_XXXXXX.npy`; seed=0).*

| f | step 0 | 250 | 500 | 1,000 | 2,000 | loss @2,000 | stall |
|---|---|---|---|---|---|---|---|
| 0 (random init) | **-7.789** | -8.259 | -8.362 | -8.325 | **-8.441** | **0.08075** | 27.8% |
| 0.25 | **-0.529** | -0.962 | -0.919 | -1.180 | **-1.512** | **0.06971** | 28.7% |
| 0.60 | **+0.719** | +0.648 | +0.638 | +0.402 | **+0.268** | **0.06141** | 26.9% |
| 0.90 | **+0.962** | +0.950 | +0.935 | +0.839 | **+0.757** | **0.05755** | 24.7% |
| *§33 baseline, same steps* | — | — | — | — | — | *0.08752* | *0.5%* |

### 36b · Procrustes disparity, global against per-region

| f | global @0 | global @2,000 | ×  | per-region @0 | per-region @2,000 | × |
|---|---|---|---|---|---|---|
| 0 (random init) | 0.9997 | 0.9781 | 1.0× | 0.9990 | 0.5673 | 0.6× |
| 0.25 | 0.1228 | 0.7606 | 6.2× | 0.5420 | 0.4858 | 0.9× |
| 0.60 | 0.0301 | 0.1844 | 6.1× | 0.2085 | 0.3801 | 1.8× |
| 0.90 | 0.0051 | 0.0839 | 16.3× | 0.0348 | 0.3175 | 9.1× |

### 36c · Loss at the pilot's checkpoints

| step | f=0 | f=0.25 | f=0.6 | f=0.9 | §33 baseline |
|---|---|---|---|---|---|
| 500 | 0.89277 | 0.93510 | 0.91713 | 0.82541 | 0.88364 |
| 1,000 | 0.29232 | 0.24117 | 0.16385 | 0.14535 | 0.27631 |
| 2,000 | 0.08075 | 0.06971 | 0.06141 | 0.05755 | 0.08752 |

### 36d · The decision, and the branch that did not occur

The rule was: *choose f as the largest value for which the injected signal is not
destroyed within 2,000 steps AND the loss is not worse than baseline at 2,000 steps.*

**f = 0.9 satisfies both most strongly and is what Stage 1b runs.** Its registration index
is still **+0.757** at step 2,000, down from +0.962 — decayed but nowhere near destroyed —
and its loss is **0.05755** against the §33 baseline's **0.08752** at the same step.

The prompt's alternative branch — *"if ALL three f values lose the signal by step 2,000,
that is itself a publishable result"* — **did not occur.** The signal survives at f = 0.6
and f = 0.9, and at f = 0.25 it was already below zero at initialisation (−0.529),
because a quarter of the row variance in the coordinate subspace is not enough to make the
table transfer across regions in the first place.

### 36e · The prior speeds up optimisation, monotonically in f

Loss at 2,000 steps falls **0.08075 → 0.06971 → 0.06141 → 0.05755** across f = 0 / 0.25 /
0.6 / 0.9, and every injected arm beats both the f = 0 control and the real §33 baseline
(0.08752). The separation opens between steps 500 and 1,000: at step 500 the four arms are
within 0.11 of each other, and by step 1,000 f = 0.9 is at 0.145 against f = 0's 0.292 —
half the loss.

This is exactly what §4's account predicts if the long early descent is the model
collapsing random high-dimensional scatter onto a low-dimensional arrangement. The
baseline's embedding participation ratio falls **63.5 → 19.9 between steps 100 and 1,500**,
which is the same window; an f = 0.9 table starts at **PR 2.86** and has nothing to
collapse.

> **But this is not yet evidence that *geography* helped, and it cannot be.** A
> coordinate-shaped initialiser and a *shuffled* coordinate-shaped initialiser have
> identical spectra — PR 2.858 against 2.860 — so if the mechanism is dimensionality, the
> shuffled control will show the same speed-up. **Q1 and Q4 are therefore the same test**,
> and `shuffled_coords` is the arm that decides it. Nothing about the pilot's speed-up
> should be attributed to correct geography until that arm reports.

### 36f · The central diagnostic is already visible, from the random-init side

The f = 0 arm is the one that is not supposed to be interesting, and it is:

| | step 0 | step 2,000 | change |
|---|---|---|---|
| Procrustes disparity, **global** | 0.9997 | **0.9781** | 1.0× — essentially unmoved |
| Procrustes disparity, **per region** | 0.9990 | **0.5673** | **0.6× — a large improvement** |

In 2,000 steps from a random table, the model builds substantial *within-region* agreement
with the true map and **almost no global agreement at all**. That is the local-charts
mechanism caught in the act rather than inferred from an endpoint, and it is the same
statement §35e makes about the endpoint, now with a trajectory attached.

From the injected side the picture is consistent but not yet decisive: at f = 0.9 global
disparity degrades **16.3×** and per-region **9.1×**, so the global frame is being lost
faster than the local structure — the tearing signature — but both degrade and 2,000 steps
is 3.3% of training. The 60,000-step runs decide it.

⚠ **Global and per-region disparity are not comparable in absolute value.** Procrustes
normalises each configuration to unit Frobenius norm, so a compact region's disparity is
measured against that region's own spread, and the injected noise is a much larger share
of a region's variance than of the world's. Only the *trajectories* are comparable, which
is how they are read above.

### 36g · Caveats

**Stall is 24.7–28.7% on all four arms**, because four arms ran concurrently on one
80-core host at 16 workers each. Per the standing rule, **no efficiency or throughput
claim is made from the pilot**; stall delays batches, it does not change them, so the
loss-against-step comparison is unaffected. Stage 1b runs sequentially at the inherited 20
workers, where the baseline measured 0.5%.

**The f = 0 arm is a near-replicate of the §33 baseline, not an exact one.** It matches the
baseline's embedding participation ratio at step 100 to four decimals (63.54 against
63.5455), confirming the initialisation path is untouched, but 16 generation workers
against 20 changes the order in which fresh batches arrive, so its loss at 2,000 (0.08075)
differs from the baseline's (0.08752) by more than nothing and less than the effect being
measured.

## §37 — Task 45 Stage 1b: the objective is handed a correct global map and lets it go  [KEY RESULT]

Four 60,000-step arms, queued sequentially so a partial completion would still have
yielded an arm plus its control. All four reached 60,000 steps, wrote ten embedding
snapshots, and were certified from `runs/<arm>/manifest.json` and nothing else:

| arm | verdict | last step | snapshots | gen stall | initialiser sha256 |
|---|---|---|---|---|---|
| `prior_injected` seed 0 | **OK** | 60,000 | 10 | 0.493% | `ec1e39006f770d6c` |
| `shuffled_coords` seed 0 | **OK** | 60,000 | 10 | 0.508% | `ab03386f3e67a0f6` |
| `prior_injected` seed 1 | **OK** | 60,000 | 10 | 0.494% | `46e117ada212e058` |
| `prior_injected` seed 2 | **OK** | 60,000 | 10 | 0.505% | `ce338ed50ab27596` |

**Stall is 0.49–0.51% on every arm**, against the §33 baseline's 0.5%, so unlike §33's
auxiliary arms these are comparable on throughput as well as on correctness.

### 37a · The config diff contained exactly one entry

Each arm inherited the config of **its own seed's** baseline
(`runs/t39_d64_transformer_seed{s}/config.json`) rather than a retyped one, and the
launcher refused to train on a diff of more than one entry. The seed-0 arm's printed diff,
verbatim:

```
  CHANGED  model.embed_init: '<absent>' -> '.../runs/aug29/t45_init/prior_f0.90_seed0.npz'
  schema   stream.aux: '<absent>' -> None
  schema   stream.pair_holdout: '<absent>' -> None
--- 1 real entry, 2 schema no-op(s) ---
```

The two schema entries are keys that did not exist when the baseline was written and are
`null` here — the feature off, which is what the baseline did. The mechanism proved itself
during setup: a smoke run with three real entries was **refused**, and wrote a `FAIL`
manifest rather than training. The centre split was also re-derived and asserted against
the inherited `centres_sha` (`b11faccc43e2d0dd`) before any GPU work began.

The initialiser is `E_init = √f·a·(X Rᵀ) + √(1−f)·b·N(0,1)` with **f = 0.9** (§36),
**a = 0.15986**, **b = 0.019983**, achieved row-norm RMS **0.15985** against the baseline
random init's measured **0.15986**, and achieved signal fraction **0.9046** (nominal 0.9;
a plain Gaussian puts 3/64 of its own variance inside span(R), and that is reported rather
than hidden). Nothing was frozen: by step 60,000, **98% of embedding rows have moved more
than 50% from their initial norm** and the mean row norm has grown 0.177 → 0.399.

### 37b · The registration index against step — the money figure

*Provenance: (site=`embed_table`; fold_design=`four_fit_one`; reader=`linear`; target=`ecef_abs`; alignment=`align_from_fit`; split_rng=0; region_file=`t43_region.npz`@`da1ccf45741825eb`; checkpoint=`<arm>/emb/emb_XXXXXX.npy`; seeds 0–2). `prior_injected` is mean ± sd over three seeds; `shuffled_coords` is one seed.*

| step | `prior_injected` (3 seeds) | `shuffled_coords` (1 seed) |
|---|---|---|
| 0 | **+0.963** ± 0.001 | -7.797 |
| 250 | **+0.951** ± 0.004 | -8.849 |
| 500 | **+0.934** ± 0.008 | -8.911 |
| 1,000 | **+0.836** ± 0.022 | -8.700 |
| 2,000 | **+0.579** ± 0.070 | -9.059 |
| 5,000 | **+0.133** ± 0.209 | -9.285 |
| 10,000 | **-0.343** ± 0.356 | -9.155 |
| 20,000 | **-1.089** ± 0.300 | -9.109 |
| 40,000 | **-1.600** ± 0.202 | -9.185 |
| 60,000 | **-1.609** ± 0.189 | -9.209 |
| *§33 baseline, 60,000 (§35b)* | *-9.982 ± 0.502* | |

### 37c · The central diagnostic: global disparity against per-region

| step | prior: global | prior: per-region | shuffled: global | shuffled: per-region |
|---|---|---|---|---|
| 0 | 0.0052 | 0.0346 | 0.9999 | 0.9994 |
| 250 | 0.0063 | 0.0503 | 0.9999 | 0.9994 |
| 500 | 0.0165 | 0.2013 | 0.9999 | 0.9989 |
| 1,000 | 0.0623 | 0.3169 | 0.9997 | 0.9790 |
| 2,000 | 0.1233 | 0.3336 | 0.9974 | 0.8766 |
| 5,000 | 0.2237 | 0.3780 | 0.9905 | 0.6903 |
| 10,000 | 0.3870 | 0.4464 | 0.9883 | 0.6317 |
| 20,000 | 0.6085 | 0.5286 | 0.9806 | 0.5601 |
| 40,000 | 0.6877 | 0.5790 | 0.9808 | 0.5500 |
| 60,000 | 0.6881 | 0.5818 | 0.9806 | 0.5472 |

### 37d · The four recorded predictions

| # | Prediction | Verdict |
|---|---|---|
| **Q1** | §4 attributes the long early descent to collapsing random high-dimensional scatter onto a low-dimensional arrangement. If so, `prior_injected` shortens it and `shuffled_coords` does not. | **CONFIRMED, and it is the control that makes it worth anything.** Steps to reach training loss < 0.10: `prior_injected` **1,300 / 1,400 / 1,600** (mean 1,433); `shuffled_coords` **1,800**; baseline **1,900 / 2,000 / 1,800** (mean 1,900). The prior arm is ~25% faster; the shuffled arm is indistinguishable from baseline. Because the two initialisers have **identical spectra** (participation ratio 2.858 against 2.860, both at 2.87 by step 100), the speed-up cannot be dimensionality. **It is the geography.** That sharpens §4 rather than merely confirming it: collapsing onto *a* low-dimensional arrangement buys nothing; collapsing onto the *correct* one buys 25%. |
| **Q2** | If the arrangement survives and registration stays positive at 60k, a global frame is compatible with this objective and the model simply never finds one — an optimisation result. | **REJECTED as stated.** Registration is **−1.609 ± 0.189** at 60,000, not positive. But see §37e: the *weaker* form of Q2 survives and is arguably the most interesting thing here. |
| **Q3** | If it decays toward local charts, the objective actively destroys a correct global map it was handed. | **CONFIRMED, with a qualification that matters.** Registration falls from **+0.963** to **−1.609**, crossing zero at step **5,277 / 4,928 / 10,527** (mean ≈ 6,900, or **11.5% of training**). The objective does not maintain a correct global frame. But the decay **stops well short of the random-init endpoint**: −1.61 against the baseline's −9.98 and the shuffled control's −9.21. The map is torn, not shredded. |
| **Q4** | If `prior_injected` and `shuffled_coords` behave identically, the init was washed out and the ablation measured nothing. | **REJECTED decisively.** −1.609 against −9.209 at 60,000 — a permanent 7.6-point separation, 40× the prior arm's seed sd. The ablation measured something real, and the shuffled arm lands **exactly where random init lands** (−9.21 against the baseline's −9.98 ± 0.50, well within one baseline sd). A coordinate-shaped but geographically wrong initialiser leaves no trace at all. |

### 37e · What the two arms converge to, and what they do not

This is the finding to build the section on. Read §37c's last row across:

| at step 60,000 | `prior_injected` | `shuffled_coords` | §33 baseline |
|---|---|---|---|
| Procrustes disparity, **per region** | **0.582** | **0.547** | — |
| Procrustes disparity, **global** | **0.688** | **0.981** | — |
| registration index | **−1.609** | **−9.209** | **−9.982** |
| seenwin adversarial accuracy | **0.8227 ± 0.0104** | **0.8258** | **0.8243 ± 0.0033** |
| embedding participation ratio | **10.31** | 9.01 | **7.17** |

The two arms reach the same **task accuracy** — prior − baseline is **−0.0017, 0.26σ**, a
non-difference by §34's rule, and shuffled − baseline is +0.0014 — and they do **not**
converge globally: Procrustes 0.688 against 0.981.

⚠ **Corrected by §37f.** An earlier draft of this subsection said the two arms "converge to
the same local-chart quality", on the strength of per-region Procrustes disparity alone
(0.582 against 0.547). **That is true on that one measure and false on two others.** The
endpoint cross shows the prior arm is *better locally as well*: its blocked-split diagonal
is **+0.352 / +0.144 / +0.393** against the shuffled arm's **−0.243** and the baseline's
−0.200 / −0.151 / −0.233, and its random-fold diagonal is +0.889 against +0.770. Procrustes
per-region compares whole configurations up to similarity; the blocked diagonal asks
whether a probe fitted on part of a region *extrapolates* across it, and the injected table
— being closer to a linear image of coordinates — does that far better. The honest
statement is that the arms converge on **the task**, not on the geometry.

> **The objective pins the local charts to a particular quality and leaves the global
> frame free.** At 60,000 steps there exist two models with the same task accuracy, the
> same local chart quality, and registration indices 7.6 apart. The training signal cannot
> tell them apart. That is a **flat direction in the loss**, and it is a stronger statement
> than "no global frame is found": a global frame is not merely unreached, it is
> *unrewarded*.

**Tearing the map is not punished, and it is not rewarded either.** Across the zero
crossing the prior arm's exam accuracy rises 0.634 → 0.696 → 0.785 → 0.811 (steps 10k →
20k → 40k → 60k) — but the shuffled control rises identically, 0.656 → 0.714 → 0.788 →
0.826, with registration flat at −9.2 throughout. So the accuracy gain is not *caused* by
the tearing; it is what training does regardless. The correct statement is that **tearing
costs nothing**, which is exactly why nothing stops it.

One difference that is *not* a non-difference: the prior arm's final embedding table is
**more** dimensional than the baseline's (participation ratio 10.31 against 7.17). The
injected arms end up in a genuinely different region of parameter space — better
registered, higher effective dimensionality, indistinguishable task performance.

### 37f · The endpoint cross, and what actually got torn

The full design × reader × alignment cross on the step-60,000 tables, with the (a)/(b)/(c)
decomposition. *Provenance: (site=`embed_table`; fold_design as column; reader=`linear`;
target=`ecef_abs`; alignment=`align_from_fit`; split_rng=0;
region_file=`t43_region.npz`@`da1ccf45741825eb`; checkpoint=`<arm>/emb/emb_060000.npy`;
seeds as labelled). Both alignment settings agree to within 0.04 everywhere and only the
aligned column is shown; the raw column is in the artifact.*

| arm | 4f1 (a) | **4f1 (b)** | spread | 1f1 (a) | 1f1 (b) | 1f1 diagonal | blocked diagonal | **rotation°** |
|---|---|---|---|---|---|---|---|---|
| `prior_injected` s0 | −1.813 | **+0.216** | 1.25 | −11.708 | +0.149 | +0.889 | **+0.352** | **50.8** |
| `prior_injected` s1 | −1.573 | **+0.022** | 1.28 | −10.901 | +0.108 | +0.872 | **+0.144** | **62.6** |
| `prior_injected` s2 | −1.440 | **+0.215** | 1.21 | −11.533 | +0.079 | +0.895 | **+0.393** | **71.4** |
| `shuffled_coords` s0 | −9.209 | **−1.399** | 1.24 | −15.476 | −0.317 | +0.766 | −0.243 | **140.7** |
| §33 baseline (3 seeds) | −9.98 ± 0.50 | −1.26 / −1.83 / −1.46 | ~1.19 | −16.17 ± 0.24 | −0.39 / −0.65 / −0.43 | +0.75 ± 0.03 | −0.20 / −0.15 / −0.23 | **124.2 ± 15.8** |
| *the injected table at step 0* | *+0.963* | *—* | *—* | *—* | *—* | *—* | *—* | ***2.9*** |
| *calibration: T1 one frame / T3 per-region rotation / T6 random* | | | | | | | | *12.8 / 118.3 / 150.9* |

**The tear is in the origins, not the axes.** §35a flagged this branch in advance: *"If (b)
goes positive: consistent axes, inconsistent origins. That is a materially different and
more interesting finding than what is written."* **For the prior-injected arm (b) does go
positive** — +0.216 / +0.022 / +0.215 under `four_fit_one` at a prediction spread of
1.21–1.28, so the probe is predicting at full magnitude and the number is readable. Grant
it the offset and its cross-region prediction is *better than predicting the mean*. The
baseline and the shuffled control both sit at −1.26 to −1.83 on the same statistic.

The label-free measure agrees. Relative rotation between per-region probe solutions goes
**2.9° at injection → 50.8 / 62.6 / 71.4° at 60,000**, against **140.7°** for the shuffled
arm and **124.2° ± 15.8°** for the baseline. On the T1→T6 scale that is **35% of the way
from one global frame to unrelated directions, where the baseline is 81% and the shuffled
control 93%**.

> **So Q3's answer is sharper than "the objective destroys a correct global map."** It
> destroys the *registration of origins* — which is what the registration index measures,
> and why it falls from +0.963 to −1.61 — while **substantially preserving the shared
> orientation** it was handed. The regions keep pointing the same way and stop agreeing
> about where they are. "Torn" is the right word, and the tear runs along the translation
> component.

**And the prior arm is better on every geometric measure at equal task accuracy**:
registration (−1.61 against −9.98), offset-granted transfer (+0.15 against −1.52), rotation
(61.6° against 124.2°), blocked diagonal (+0.30 against −0.19), random diagonal (+0.89
against +0.75). Exam accuracy differs by 0.26σ. That is the flat-direction result of §37e
stated across the whole instrument rather than on one number: **the objective is indifferent
between a substantially registered map and an unregistered one.**

⚠ One reading this does *not* support: that the injected arm has "kept the map". Its
registration index is negative, its global Procrustes disparity is 0.688, and its rotation
is 61.6° against a 12.8° floor. It is much better registered than anything reached from
random init and still a long way from a global frame.

### 37g · The full per-checkpoint cross, and how the tear develops

*Provenance: (site=`embed_table`; fold_design and reader as column; target=`ecef_abs`; alignment=`align_from_fit`; split_rng=0; region_file=`t43_region.npz`@`da1ccf45741825eb`; checkpoint=`<arm>/emb/emb_XXXXXX.npy`; seeds 0–2). `prior_injected` mean ± sd over three seeds; `shuffled_coords` one seed. Raw and aligned agree to within 0.04 at every cell and only aligned is shown.*

| step | 4f1 linear | 4f1 MLP | 1f1 linear | 1f1 MLP | shuffled 4f1 lin | shuffled 1f1 MLP |
|---|---|---|---|---|---|---|
| 0 | **+0.96** | +0.79 | -0.01 | -11.99 | **-7.80** | -15.06 |
| 250 | **+0.95** | +0.76 | -0.66 | -18.72 | **-8.85** | -15.24 |
| 500 | **+0.93** | +0.61 | -1.40 | -18.55 | **-8.91** | -15.66 |
| 1,000 | **+0.84** | -0.01 | -4.36 | -21.66 | **-8.70** | -16.31 |
| 2,000 | **+0.58** | -0.50 | -5.69 | -18.93 | **-9.06** | -16.41 |
| 5,000 | **+0.13** | -1.23 | -7.74 | -18.20 | **-9.28** | -16.56 |
| 10,000 | **-0.34** | -2.70 | -8.92 | -16.63 | **-9.15** | -16.76 |
| 20,000 | **-1.09** | -3.98 | -10.12 | -16.49 | **-9.11** | -16.49 |
| 40,000 | **-1.60** | -4.50 | -11.36 | -16.47 | **-9.18** | -16.55 |
| 60,000 | **-1.61** | -4.33 | -11.38 | -16.39 | **-9.21** | -16.66 |

### The tear is 69% origin and 31% orientation

| step | (a) raw | **(b) orientation only** | (a)−(b) = cost of origin | spread |
|---|---|---|---|---|
| 0 | +0.963 | **+0.965** ± 0.000 | -0.002 | 1.01 |
| 250 | +0.951 | **+0.964** ± 0.001 | -0.012 | 1.02 |
| 500 | +0.934 | **+0.954** ± 0.006 | -0.020 | 1.02 |
| 1,000 | +0.836 | **+0.876** ± 0.013 | -0.041 | 1.07 |
| 2,000 | +0.579 | **+0.787** ± 0.021 | -0.208 | 1.07 |
| 5,000 | +0.133 | **+0.676** ± 0.023 | -0.544 | 1.11 |
| 10,000 | -0.343 | **+0.518** ± 0.031 | -0.861 | 1.17 |
| 20,000 | -1.089 | **+0.285** ± 0.052 | -1.374 | 1.22 |
| 40,000 | -1.600 | **+0.154** ± 0.116 | -1.754 | 1.25 |
| 60,000 | -1.609 | **+0.151** ± 0.112 | -1.760 | 1.25 |

**(b) never crosses zero.** Orientation agreement decays from **+0.965 to +0.151** over
60,000 steps and stays positive throughout, at a prediction spread rising 1.01 → 1.25, so
the number is readable at every checkpoint. Meanwhile the cost of origin disagreement grows
from **−0.002 to −1.760**. Of the total decay in (a) — 0.963 → −1.609, a fall of 2.572 —
**1.760 (69%) is origin drift and 0.814 (31%) is orientation drift**.

That is the mechanism behind §37f, now resolved in time rather than only at the endpoint:
**the regions drift apart in *where they are* roughly twice as fast as they drift apart in
*which way they face*, and the orientation component never fully goes.** The shuffled
control's (b) runs the other way, −0.022 → **−1.399**, and its spread rises 0.14 → 1.24 —
i.e. at initialisation its probe is predicting almost nothing (spread 0.14, the guard
firing exactly as §35d intended) and by the end it is predicting confidently and wrongly.

**A calibration result confirmed in the field.** §35c established that the MLP reader is
not a valid instrument for `one_fit_one` transfer. Here is that failure with a known
ground truth: under `one_fit_one` + MLP the prior arm ends at **−16.39** and the shuffled
control at **−16.66** — indistinguishable. Under `four_fit_one` + linear the same two
tables are **−1.61** and **−9.21**, separated by 7.6. **The one instrument Stage 0 flagged
as invalid is the one that cannot tell apart two models that differ enormously on the valid
one.** Had this pass been run only in §11c's configuration, it would have concluded that
injecting a correct global map changes nothing.

Note also that under `one_fit_one` the injected table starts at **−0.01**, not +1.00. T1 —
a *noiseless* global frame — scores +1.000 there, but the injected table carries 10% noise
by construction (f = 0.9), and fitting on half of one region (as few as 415 cities)
amplifies it. The design's harshness is real and is why `four_fit_one` is now primary.

Figure: `runs/aug29/plots/origin_vs_orientation.png`.

### 37h · Health

Every arm's diagnostics are unremarkable, which is the point of logging them: embedding
gradient norm falls 0.37 → 0.09 and body gradient norm 2.7 → 0.12 over training, with the
body's norm an order of magnitude above the table's early and comparable to it late; the
canary's twenty fixed city pairs spread from a ~3,000 km huddle at step 1,000 to a
1,900–9,200 km range at 60,000, as a model learning distances should. Stall never exceeds
0.51%.

⚠ **Seed 0's exam accuracy (0.8107) is an outlier** against seeds 1 and 2 (0.8275,
0.8298), and it is what raises `prior_injected`'s seed sd to 0.0104 — three times the
baseline's 0.0033. Its registration (−1.813) is also the most negative of the three. With
three seeds this cannot be diagnosed further; it is reported rather than smoothed over,
and it is the reason the prior-vs-baseline accuracy comparison is quoted at 0.26σ rather
than as a point estimate.

## §38 — Task 45 Stage 2: depth does not register the regions either  [KEY RESULT · CORRECTIONS]

§11/§12's depth curves are the project's strongest positive result and were seed-0-only on
the superseded V=2,092 corpus. Three seeds at the frozen operating point, on the current
d64 checkpoints, 40,000 token sites each.

### 38a · The leakage control carries over, and is stronger here

The gate the whole depth-curve result rests on, re-measured from scratch rather than
assumed:

| | §11 (V=2,092) | here (V=9,521, n=250) |
|---|---|---|
| set composition → **absolute** position | R² **0.944** | R² **0.909 / 0.910** (linear / MLP) |
| set composition → **centroid-subtracted** position | R² **0.082** | R² **0.010 / 0.030** |

Centroid subtraction collapses set-composition leakage **more** completely at this
operating point than at the old one. The untrained transformer agrees: it reaches
R² **+0.847** on absolute position by L6 through random attention alone, and is **negative
at every layer** (−0.396 → −0.190) on the centroid-subtracted target. **The depth-curve
result is safe from set-composition leakage.** It is not safe from something else — §38b.

### 38b · The depth curve replicates — and the null that carries it does not

*Provenance: (site=`resid_L{n}_pos_dest`; fold_design=`city_random`; reader=MLP; target=`pos_vs_setmean`; alignment=`none`; split_rng=0; region_file=`t43_region.npz`@`da1ccf45741825eb`; checkpoint=`t39_d64_transformer_seed{0,1,2}`; seeds 0–2). Mean ± seed sd. 40,000 tokens, 10,000 fitting / 6,000 eval.*

| model | L0 | L1 | L2 | L3 | L4 | L5 | L6 |
|---|---|---|---|---|---|---|---|
| transformer | +0.268 ±0.026 | +0.949 ±0.014 | +0.958 ±0.010 | +0.941 ±0.006 | +0.931 ±0.012 | +0.919 ±0.010 | +0.918 ±0.017 |
| **pair-MLP null** | +0.942 | +0.902 | +0.659 | +0.710 | — | — | — |
| untrained | -0.396 | -0.359 | -0.305 | -0.274 | -0.221 | -0.232 | -0.190 |
| *§11/§12 as published (V=2,092)* | *+0.265* | | | | *+0.752* | | |
| *§11/§12 null as published* | *+0.341* | | | | *+0.101* | | |


> ⚠ **Width, and the §11a confound.** The transformer's sites are **128**-wide at every
> layer. The pair-MLP null's L0 is **128**-wide (it is `[e_source ; e_dest]`, 2 × 64) but
> its hidden layers are **742**-wide. So **only L0 is a width-matched comparison**; at
> L1–L3 the null is handed nearly six times the input dimensions and only the *shape* of
> its curve may be read, never its level against the transformer's. This is the same
> 764-vs-128 mismatch that forced a retraction in §11a, and it applies to every
> transformer-vs-null level comparison in this section.

**What survives, and what does not.**

*Survives — the shape contrast.* The transformer's centroid-subtracted positional content
**rises** with depth (+0.268 → +0.949 by L1, saturating near +0.92); the null's
**declines** (+0.942 → +0.902 → +0.659). Opposite signs of slope, which is the qualitative
claim §11/§12 makes.

*Does not survive — the levels.* §11 reported the null declining **0.341 → 0.101**. Here it
declines **0.942 → 0.710** and never approaches the transformer's floor, let alone zero.
§16's phrasing — "positional content rises 0.265→0.752 with depth while a set-blind control
declines 0.341→0.101" — is **not reproducible at the current operating point** and must be
restated as a statement about slopes.

*And at the one site where a level comparison is legitimate, it goes the other way.* At the
width-matched L0 the **null scores +0.942 against the transformer's +0.268**. A set-blind
pairwise model that provably cannot do the task carries **more** centroid-subtracted
positional information in its 128-dimensional input than the transformer does in its
embedding. That is §9's reframing, sharpened: not "almost equally positional", but
decisively more so.

**Why the null is so high, and what it costs the target.** The pair MLP sees
`(source, destination)` and nothing else. At n = 250 with 3,000 km windows, the *source's
identity nearly determines the window*, and therefore the set centroid. So
`pos_vs_setmean` is largely computable from the source alone. **Centroid subtraction
controls leakage through set *membership* — as the untrained transformer confirms — but not
leakage through *source identity*.** Any model given the source token gets the window back.
That is a defect in the target, not in the null, and it was invisible at V=2,092.

### 38c · The blocked-region split at every layer — the test never run before

| model | L0 | L1 | L2 | L3 | L4 | L5 | L6 |
|---|---|---|---|---|---|---|---|
| transformer | -0.491 ±0.116 | -0.661 ±0.166 | -0.518 ±0.051 | -0.432 ±0.116 | -0.422 ±0.043 | -0.416 ±0.038 | -0.401 ±0.049 |
| pair-MLP null | -0.791 | -0.798 | -0.759 | -0.762 | — | — | — |
| untrained | -0.485 | -0.443 | -0.517 | -0.477 | -0.535 | -0.571 | -0.544 |

*Same sites, same readers, same target — only the fold design changes.*


**Depth does not register the regions.** Under the blocked-region split the transformer is
**negative at every layer**, −0.491 at L0 and −0.401 at L6, with no trend worth the name;
the untrained model sits at −0.485 → −0.544 beside it. Under random city folds the same
sites, same reader, same target give +0.268 → +0.918.

> The task set this as a conditional: *"If depth registers regions globally while the table
> does not, the headline 'no global frame' is a claim about STORAGE ONLY and needs
> rescoping in §33 and in the abstract."*
>
> **The conditional does not fire.** The residual stream has no global frame at any depth.
> **"No global frame" is a claim about the model, not about storage**, and §33 and the
> abstract need no rescoping on this account — they are better supported than before.

The whole of the transformer's advantage over the untrained model on this target is
within-region: +0.93 against −0.22 under random folds, −0.42 against −0.54 under blocked
folds. Read with §35f — where the same contrast appears on the embedding table, and where
the median held-out city sits 31 km from a fitted one under random folds and 810 km under
blocked ones — the picture is consistent at both sites. **What depth builds is a better
local chart, not a wider one.**

### 38d · Shuffled-label control at every layer

| model | layer | MLP real | MLP shuffled | MLP selectivity | linear selectivity |
|---|---|---|---|---|---|
| transformer | L0 | +0.268 ±0.026 | -0.096 ±0.009 | +0.364 ±0.017 | +0.097 ±0.016 |
| transformer | L1 | +0.949 ±0.014 | -0.128 ±0.013 | +1.077 ±0.026 | +0.432 ±0.035 |
| transformer | L2 | +0.958 ±0.010 | -0.129 ±0.015 | +1.087 ±0.023 | +0.444 ±0.019 |
| transformer | L3 | +0.941 ±0.006 | -0.139 ±0.012 | +1.080 ±0.017 | +0.413 ±0.016 |
| transformer | L4 | +0.931 ±0.012 | -0.181 ±0.010 | +1.112 ±0.017 | +0.393 ±0.008 |
| transformer | L5 | +0.919 ±0.010 | -0.182 ±0.004 | +1.102 ±0.013 | +0.375 ±0.005 |
| transformer | L6 | +0.918 ±0.017 | -0.184 ±0.006 | +1.102 ±0.020 | +0.365 ±0.005 |
| pair-MLP null | L0 | +0.942 | -0.195 | +1.137 | +0.159 |
| pair-MLP null | L1 | +0.902 | -0.132 | +1.034 | +0.543 |
| pair-MLP null | L2 | +0.659 | -0.152 | +0.811 | +0.547 |
| pair-MLP null | L3 | +0.710 | -0.326 | +1.036 | +0.447 |


Selectivity is large and stable at every layer — +0.36 at L0, +1.08 to +1.11 at L1–L6 —
so the depth curve is model signal and not reader capacity. This control had never been run
on the residual stream, and it passes.

It also confirms the null's L0 score is genuine rather than an artifact of a 128-dimensional
reader: the null's L0 selectivity, **+1.137**, is the highest in the table.

### 38e · The two new targets

| target | design | transformer L0→L6 (MLP) | untrained L0→L6 |
|---|---|---|---|
| `water_barrier` (balanced acc) | `city_random` | +0.625 ±0.006 → +0.841 ±0.009 → +0.837 ±0.021 → +0.841 ±0.021 | +0.500 → +0.636 → +0.723 → +0.738 |
| `water_barrier` (balanced acc) | `four_fit_one` | +0.501 ±0.001 → +0.503 ±0.007 → +0.505 ±0.005 → +0.500 ±0.003 | +0.500 → +0.504 → +0.497 → +0.499 |
| `next_hop_xyz` (R²) | `city_random` | +0.732 ±0.022 → +0.994 ±0.002 → +0.985 ±0.009 → +0.970 ±0.006 | -0.655 → +0.999 → +0.998 → +0.998 |
| `next_hop_xyz` (R²) | `four_fit_one` | -14.226 ±1.426 → -10.968 ±1.326 → -12.661 ±0.409 → -12.343 ±0.600 | -15.504 → -7.031 → -6.760 → -7.233 |

*(L0 → L1 → L4 → L6.)*

Both new targets are reported, and neither is very useful, which is worth saying plainly.

**`water_barrier`** — is the destination on a different landmass from the source? — rises
with depth under random city folds (+0.625 → +0.841 balanced accuracy) and is **exactly
chance under the blocked split at every layer** (+0.500 to +0.506, and the untrained model
is at +0.497 to +0.508). Consistent with everything else here: barrier structure is
available within a region and not across regions. Only 2.6% of (source, destination) pairs
in these windows cross a landmass boundary, so the target is severely imbalanced and the
balanced-accuracy figure rests on ~150 positives per eval fold.

⚠ **Layer 0 is inadmissible for this target** (outline §7.2): it is a function of the
*source*, which a pure-identity embedding cannot know. The transformer's L0 reads +0.625
rather than chance because the *destination's own* landmass is knowable from its embedding
and correlates with the label — a rare-landmass destination is more likely to differ from
its source. It is reported as a pipeline check and never as a null.

**`next_hop_xyz`** — the position of the first city on the global-proxy shortest path out of
the source, defined for 98.5% of token pairs — **does not work as a probe target at all**.
Under random city folds the **untrained** model scores **+0.999**, so the target is
saturated by leakage before any model is asked anything. Under the blocked split everything
is at −7 or worse. It discriminates nothing in either direction and should be dropped
rather than reported as a null.

### 38f · `one_fit_one` at every layer — the third design, and it agrees

*Provenance: (site=`resid_L{n}_pos_dest`; fold_design=`one_fit_one`; reader as row;
target=`pos_vs_setmean`; alignment=`none`; split_rng=0;
region_file=`t43_region.npz`@`da1ccf45741825eb`;
checkpoint=`t39_d64_transformer_seed{0,1,2}`; seeds 0–2). Mean over 3 seeds.*

| model | L0 | L1 | L2 | L3 | L4 | L5 | L6 |
|---|---|---|---|---|---|---|---|
| transformer (MLP) | −0.52 | −0.64 | −0.37 | −0.28 | −0.25 | −0.20 | **−0.21** |
| untrained (MLP) | −0.71 | −1.36 | −1.20 | −1.12 | −1.06 | −1.09 | −1.08 |
| pair-MLP null (MLP) | −0.91 | −1.23 | −2.13 | −6.32 | — | — | — |
| transformer (linear) | −0.35 | −1.56 | −1.10 | −0.84 | −0.67 | −0.61 | −0.59 |

All three designs, MLP reader, `pos_vs_setmean`:

| model | layer | `city_random` | `four_fit_one` | `one_fit_one` |
|---|---|---|---|---|
| transformer | L0 | +0.268 | −0.491 | −0.521 |
| transformer | L1 | **+0.949** | −0.661 | −0.642 |
| transformer | L6 | **+0.918** | −0.401 | −0.206 |
| untrained | L6 | −0.190 | −0.544 | −1.075 |
| pair-MLP null | L3 | +0.710 | −0.762 | −6.315 |

**The conclusion does not depend on the fold design.** The transformer is negative at every
layer under `one_fit_one` as it is under `four_fit_one`, and the two designs agree closely
(−0.21 against −0.40 at L6). Whatever else is true, **there is no depth at which a probe
fitted in one region predicts another.**

**Depth does buy cross-region consistency without ever reaching transfer**, which is §11c's
qualitative claim, now quantified against a control: the transformer's margin over the
untrained model widens from **+0.19 at L0** (−0.52 against −0.71) to **+0.87 at L6** (−0.21
against −1.08). So the residual stream genuinely improves cross-region prediction with
depth — from far below zero to still below zero. §11c's "the frames are not becoming
aligned so much as slightly less mutually contradictory" is exactly right.

`position_xyz` under `one_fit_one` is uninformative and is reported only for completeness:
every model and every layer sits at −17 to −19, untrained included, because the absolute-
position target under this design is dominated by the fit/eval centroid offset (§35c, P3).

### 38g · The source token — a site nobody has probed

Every residual-stream result in this project, here and in §11/§12, reads the **destination**
token. The source is a different site: it carries the role vector, and it is what every
other position attends to.

⚠ **Scope.** There is exactly **one source token per example** and the frozen eval set has
3,000 examples, so this site has **3,000 tokens against the destination site's 40,000**.
Under `one_fit_one` the ≥500-token fitting floor skips cells whose fit region is small, so
those rows average over a subset of the 25 region pairs and are **not coverage-comparable**
to the destination site's. Treat the source-site numbers as indicative.

Source against destination, `city_random`, MLP reader, transformer, 3 seeds:

| layer | `position_xyz` source | dest | `pos_vs_setmean` source | dest |
|---|---|---|---|---|
| L0 | +0.755 | +0.893 | **+0.044** | **+0.268** |
| L1 | +0.960 | +0.996 | **+0.719** | +0.949 |
| L2 | +0.945 | +0.997 | **+0.732** | +0.958 |
| L4 | +0.896 | +0.984 | +0.547 | +0.931 |
| L6 | +0.872 | +0.977 | **+0.442** | +0.918 |

**Two things this site shows that the destination site cannot.**

**1. A clean layer-0 admissibility check.** At the source token, absolute position reads
+0.755 and centroid-subtracted position reads **+0.044** — the token knows its own city and
essentially nothing else before any attention has run. ⚠ Do *not* read the destination
site's +0.268 as extra leakage by comparison: the source **is the window centre by
construction**, so `xyz[source] − set_mean` is a small near-noise residual, while a
destination scattered through the window has a real one. The gap is a property of the
target, not of the site.

**2. The source token's positional content peaks early and then declines.** It rises
+0.044 → **+0.732 by L2** and falls back to **+0.442 by L6**, while the destination token's
saturates and stays at +0.92–0.96 throughout. The source position is progressively
*specialised for its role and away from its identity* as depth increases. This is a new
observation and worth following up; it is single-site, 3,000 tokens, and should not be
leaned on yet.

**Cross-region, the source site agrees with everything else**: `four_fit_one` −0.65 → −0.60,
`one_fit_one` −0.77 → −1.24, never positive at any layer, with the untrained model
alongside at −0.79 → −0.75. **No site, no depth, no fold design produces cross-region
transfer.**

## §39 — Task 45: §33 re-scored on the checkpoints now on disk  [CORRECTIONS]

§35i established that `runs/aug28/t43_transfer.json` — the source of every §33b number —
was written 2h36m **before** the `t43sk` seed-0 checkpoint it describes. The whole matrix
was therefore recomputed from current artifacts, under both fold designs, both readers and
both alignment settings. The baseline cells reproduce §33's to two decimals (−10.45,
−10.44, −7.59, −13.37 under the MLP reader), as they must — those checkpoints did not
change.

### 39a · The four treated pairs, re-scored on current checkpoints

*Provenance: (site=`embed_table`; fold_design=`one_fit_one`; reader as column; target=`ecef_abs`; alignment=`align_from_fit`; split_rng=0; region_file=`t43_region.npz`@`da1ccf45741825eb`; checkpoint=`{t39_d64,t43sk,t43dr}_transformer_seed{0,1,2}/ckpt_final.pt` as now on disk; seeds 0–2). Δ is the paired difference against the same seed's baseline, pooled over both directions; se is over the six (seed × direction) values.*

**linear reader**

| fold pair | share of cross-fold labels | baseline | `skeleton_route` Δ (se) | `direct` Δ (se) |
|---|---|---|---|---|
| Asia ↔ Europe/MENA | 68.0% | -9.45 | -1.69 (1.04) | -0.55 (0.71) |
| Asia ↔ Africa | 1.7% | -9.71 | **-1.26** (0.57) | **-1.40** (0.38) |
| Europe/MENA ↔ Africa | 20.3% | -7.55 | +1.91 (1.15) | +0.29 (0.62) |
| S.America ↔ N.America | 10.0% | -13.17 | +1.49 (0.78) | +0.48 (0.67) |

**mlp reader**

| fold pair | share of cross-fold labels | baseline | `skeleton_route` Δ (se) | `direct` Δ (se) |
|---|---|---|---|---|
| Asia ↔ Europe/MENA | 68.0% | -10.45 | **-2.29** (0.93) | -0.72 (0.62) |
| Asia ↔ Africa | 1.7% | -10.44 | **-1.25** (0.49) | **-1.34** (0.30) |
| Europe/MENA ↔ Africa | 20.3% | -7.59 | **-1.26** (0.44) | +0.17 (0.29) |
| S.America ↔ N.America | 10.0% | -13.37 | -0.40 (0.42) | +0.32 (0.36) |

### 39b · Two things change, and the headline is not one of them

**Unchanged: every cell is still negative.** Across three arms, three seeds, both readers
and both fold designs, **no off-diagonal cell in any arm is positive**. Nothing registers
the charts. That is §33's headline and it is untouched.

**Changed 1 — the σ values are not supportable at the precision quoted.** §33b reports
"4.9σ", "2.8σ", "5.3σ". Those come from a standard error estimated over **three seeds**
after pooling the two directions. Recomputed both ways on the *same old artifact*:

| pair | Δ (skeleton) | se over 6 (seed × direction) cells | se over 3 seeds |
|---|---|---|---|
| Asia ↔ Europe/MENA | −2.18 | 0.88 → **2.5σ** | 0.36 → **6.1σ** |
| Asia ↔ Africa | −1.20 | 0.50 → 2.4σ | 0.42 → 2.9σ |
| Europe/MENA ↔ Africa | −0.91 | 0.50 → 1.8σ | 0.39 → 2.3σ |

The two conventions disagree by a factor of 2.4 on the largest effect. The three-seed
convention is the more defensible one in principle — the two directions of a pair are not
independent observations — but a standard error estimated from **n = 3** carries roughly
40% relative error itself, so "6.1σ" is not a number to quote to one decimal. **Report the
direction and the magnitude; do not quote these σ.**

**Changed 2 — "degrades what it touches and improves it nowhere" is not supported under
the admissible reader.** §35c established that the MLP reader is not a valid instrument for
`one_fit_one` transfer: it scores −5.017 with 19 of 20 cells negative on a table carrying a
*perfect* global frame. Under the **linear** reader, which is the admissible one, the
skeleton arm moves **two of the four treated pairs negative and two positive** (+1.91 on
Europe/MENA ↔ Africa, +1.49 on S.America ↔ N.America), and so does `direct`. Counting
across all four (design × reader) combinations:

| design | reader | `skeleton_route` | `direct` |
|---|---|---|---|
| `one_fit_one` | **linear** | 2/4 negative | 2/4 negative |
| `one_fit_one` | MLP | 4/4 negative | 2/4 negative |
| `four_fit_one` | **linear** | 4/5 negative | 3/5 negative |
| `four_fit_one` | MLP | 4/5 negative | 5/5 negative |

The direction is negative on balance — 3 of 4 combinations by majority — but it is not
consistent, it is reader- and design-dependent, and no single movement is large against its
uncertainty.

> **Restated.** *An auxiliary cross-region stream, at up to a quarter of the training mix,
> moves cross-region probe extrapolation slightly and inconsistently and does not register
> the charts. §33's stronger phrasing — that it specifically degrades the pairs it touches
> and improves nothing — is not supported at the resolution available, and the dose–response
> reading was already withdrawn (§13).* The negative result stands; the mechanism claimed
> for it does not.

This is a weakening of §33b's interpretation and **not** of §33's conclusion. What actually
carries that conclusion is now §35's calibration — the trained tables sit at an inter-region
rotation of 124.2° ± 15.8° where an independent random rotation per region scores 118.3° —
and §37's ablation, which shows the objective cannot even *hold on to* a correct frame it is
handed, let alone build one from auxiliary supervision.

## §40 — Task 45 Stage 3: the same result without fitting a probe at all  [CONFIRMATION · CORRECTIONS]

§7.1's three items, all stale from the V=2,092 corpus, re-run on the frozen tables. The
value of this stage is that **none of it fits a supervised reader**. The probe route and
the unsupervised route have entirely different failure modes, so where they agree the
result is not an artifact of either.

### 40a · Distance-matrix correlation: travel against haversine

*Provenance: (site=`embed_table`; whole table, no folds and no reader — Spearman over sampled city pairs; target = true distance; region_file=`t43_region.npz`@`da1ccf45741825eb`; checkpoint per row). Travel distance is the §30a global proxy; pairs in different graph components have none and are dropped, so both correlations are computed on the identical finite subset.*

| arm | emb ~ **travel** | emb ~ haversine | travel − haversine | n pairs |
|---|---|---|---|---|
| baseline seed 0 | **+0.101** | +0.064 | **+0.037** | 197,670 |
| baseline seed 1 | **+0.104** | +0.080 | **+0.024** | 197,670 |
| baseline seed 2 | **+0.164** | +0.110 | **+0.055** | 197,670 |
| `skeleton_route` seed 0 | **+0.088** | +0.054 | **+0.034** | 197,670 |
| `direct` seed 0 | **+0.138** | +0.081 | **+0.057** | 197,670 |
| untrained | **+0.001** | +0.002 | **-0.001** | 197,670 |


**Barrier structure did enter the representation, weakly.** Embedding distance agrees
better with true *travel* distance than with haversine in **every trained arm** — by
+0.024 to +0.057 Spearman — and the untrained control shows no gap at all (−0.001). The
sign is consistent across five trained tables and the magnitude is small but larger than
the seed spread of either column.

⚠ **Do not over-read this.** The absolute correlations are +0.09 to +0.16. Embedding
distance is very nearly unrelated to true distance *globally*, which is the same fact
§35 and §38 report by other means; what §40a adds is that the little structure there is
tracks travel rather than straight-line distance.

### 40b · PC1 is no longer the remoteness scalar

| arm | PC1 ~ remoteness | PC1 ~ best true axis | participation ratio | var frac top 3 |
|---|---|---|---|---|
| baseline seed 0 | **-0.033** | +0.107 | 8.00 | 0.566 |
| baseline seed 1 | **-0.086** | +0.094 | 7.12 | 0.566 |
| baseline seed 2 | **-0.082** | +0.095 | 6.38 | 0.629 |
| `skeleton_route` seed 0 | **+0.109** | +0.087 | 8.01 | 0.579 |
| `direct` seed 0 | **-0.094** | +0.035 | 7.87 | 0.579 |
| untrained | **-0.012** | +0.024 | 63.57 | 0.054 |

*§8 recorded PC1 ~ remoteness at **r = 0.543** on the V=2,092 corpus.*


**Retract §8's PC1 characterisation at this operating point.** PC1 correlated **r = 0.543**
with the mean log label at V=2,092 and was read as a "remoteness scalar". Here it is
**−0.033 / −0.086 / −0.082** across the three baseline seeds — no relationship — and it is
not a coordinate either (best true axis r ≈ +0.10). Whatever PC1 was at V=2,092, it is not
that here, and the characterisation should not be carried forward.

The untrained control's participation ratio of **63.57** against the trained arms' 6.4–8.0
is the expected picture: training collapses a 64-dimensional random scatter onto roughly
seven effective dimensions, and §37e shows a prior-injected arm settling higher, at 10.3.

### 40c · Unsupervised reconstruction, global against per region

*Procrustes is **correct** here and wrong in §7.2: it compares two configurations directly, with no reader fitted and no label supplied to anything (§35a). 2,500-city subsample; disparity 0 = perfect up to similarity, 1 = unrelated.*

| arm | MDS global | MDS per-region | Isomap global | Isomap per-region |
|---|---|---|---|---|
| baseline seed 0 | **0.9856** | 0.5765 | **0.9867** | 0.5537 |
| baseline seed 1 | **0.9927** | 0.6966 | **0.9923** | 0.6039 |
| baseline seed 2 | **0.9866** | 0.5746 | **0.9865** | 0.5437 |
| `skeleton_route` seed 0 | **0.9800** | 0.6764 | **0.9814** | 0.6693 |
| `direct` seed 0 | **0.9911** | 0.5677 | **0.9867** | 0.5311 |
| untrained | **0.9992** | 0.9980 | **0.9990** | 0.9953 |

**This is §37's central diagnostic reproduced with no probe in the loop.** Every trained
arm reconstructs at a global disparity of **0.98–0.99** — indistinguishable from unrelated
— while reconstructing *within* a region at **0.53–0.70**. The untrained control sits at
**0.999 global and 0.998 per region**, i.e. nothing either way, which confirms the
per-region number is real signal and not an artifact of subsampling or of the embedding
algorithm.

> Three independent routes now give the same answer on the same tables: a supervised probe
> across regions (§35), a supervised probe at every residual-stream layer (§38), and an
> unsupervised reconstruction with no reader at all (§40c). **Local structure is real and
> global structure is absent**, and the agreement across methods is what makes it safe to
> say so.

### 40d · Scope

The distance correlations are over 197,670 sampled city pairs with a finite travel
distance; cross-component pairs have no travel distance by construction (§32a) and are
dropped from **both** columns, so the travel-versus-haversine comparison is within-subset
and fair. The reconstructions use a 2,500-city subsample for tractability, so per-region
disparities rest on 130–800 cities per region and the small regions are the noisy ones.
Both MDS and Isomap are reported because they fail differently; they agree to within 0.03
on global disparity in every arm.

---

## §41 — Task 46 Stage A: the coherence length, and the instrument controls that gate Stage 2  [KEY RESULT · METHOD · CORRECTIONS]

Stage A is CPU-only analysis run alongside the Stage B GPU queue. Every number here is
scored by unmodified production code (`frames.diagonal`, `probes._fit_predict`,
`probes._r2`, `task43_transfer`), and three independent reproduction checks are embedded
in the runs rather than asserted: `city_random` k=5 must return 31 km, `city_blocked` k=5
must return 810 km, and `baseline_seed0`'s blocked diagonal must return Stage 0's −0.200.
All three pass (30.7 km, 810.4 km, −0.200).

Artifacts: `runs/aug30/t46_a1_ladder.json`, `t46_a2_coherence.json`,
`t46_a3_identity_srconly.json`, `t46_a5_flat.json`.

### 41a · A1 — the calibration ladder under `city_blocked`, and the retirement of "local charts"

Stage 0 already scored `city_blocked` for every table in its `FULL` set; those rows are
re-read here rather than recomputed, and the gaps (T2_hi, T2_lo, and the two Task 45
arms, which Stage 0 never saw) are filled by `task46_a1_ladder.py`.

| table | `city_random` linear | **`city_blocked` linear** | `city_blocked` MLP |
|---|---|---|---|
| T1 perfect global frame | +1.0000 | **+1.0000** | +0.8273 |
| T2 frame + noise → 0.9 | +0.9288 | **+0.8811** | — |
| T2 frame + noise → 0.5 | +0.7839 | **+0.6187** | −0.0012 |
| T2 frame + noise → 0.1 | +0.6916 | **+0.4591** | — |
| **T3 per-region rotation** | +1.0000 | **+1.0000** | +0.8733 |
| T6 random table | −0.0000 | **−0.5023** | −1.3924 |
| untrained | −0.0012 | **−0.5021** | −1.1794 |
| baseline s0 / s1 / s2 | +0.7250 / +0.7342 / +0.7850 | **−0.1997 / −0.1509 / −0.2334** | −0.8014 / −1.5948 / −0.5558 |
| skeleton `t43sk` s0 | +0.7255 | **−0.5076** | −0.9991 |
| direct `t43dr` s0 | +0.7094 | **−0.5362** | −1.3863 |
| **prior_injected s0 / s1 / s2** | +0.8891 / +0.8750 / +0.9079 | **+0.3520 / +0.1438 / +0.3928** | — |
| **shuffled_coords s0** | +0.7699 | **−0.2427** | — |

The two Task 45 arms separate here exactly as they do on the coherence length in §41b,
by an independent route. `prior_injected` is the only trained table with a **positive**
blocked diagonal (+0.296 mean over three seeds); `shuffled_coords` lands at
**−0.2427**, indistinguishable from baseline's −0.195 mean. Same initialiser spectrum,
same row norms, coordinates attached to the right cities in one arm and not the other —
and only the right-geography arm keeps structure that survives a spatially contiguous
holdout.

**THE RECORDED PREDICTION HELD.** T3 — an independent random rigid rotation of true
coordinates per region — reads **+1.0000** under the blocked split, indistinguishable
from T1's +1.0000. Within a region T3 *is* exactly linear, and the blocked diagonal sees
that.

The consequence is the one the prediction was written to force:

> **The trained embedding table is NOT described by the per-region-rotation model.** A
> table made of rigidly rotated local charts scores +1.000 blocked. The trained tables
> score −0.15 to −0.23. **"Local charts" is retired as a description of the embedding
> table.** It was always the flattering reading of a diagonal that turns out to have been
> interpolation.

Where the trained tables actually sit is worth stating plainly, because it is *not*
"between chart and random" in any comfortable sense. Blocked, the ladder is
T1/T3 **+1.000**, T2_mid **+0.619**, trained **−0.15…−0.23**, random/untrained
**−0.50**. The trained tables are far closer to a random table than to any chart model,
and they clear random by about 0.30 — real, but small.

The orientation measure is separately confirmed as non-discriminating, as §35 suspected:
`relative_rotation_deg` gives T3 118.3° against T6's 150.9° and baseline's 124.2° ± 15.8°,
so baseline is 1.69σ from RANDOM and simultaneously inside T3's range. **The measure
cannot separate "rotated charts" from "no structure" and must not be used to.** The
blocked diagonal separates them completely — +1.000 against ≈−0.50 — and is the
discriminating measure from here on.

### 41b · A2 — COHERENCE LENGTH

The new headline quantity. Hold out a spatially contiguous block inside each region,
sweep the block scale, and read the nearest-fitted distance at which the linear probe's
R² crosses zero. Linear reader, `ecef_abs`, **no alignment**, scored on the held-out
block; the x-axis is the measured median distance from a held-out city to its nearest
*fitted* city, not the block count, which is only the handle.

R² against nearest-fitted distance (km):

| table | 31 | 58 | 72 | 112 | 145 | 212 | 402 | 810 | 1546 |
|---|---|---|---|---|---|---|---|---|---|
| T1 global | +1.000 | +1.000 | +1.000 | +1.000 | +1.000 | +1.000 | +1.000 | +1.000 | +1.000 |
| T3 charts | +1.000 | +1.000 | +1.000 | +1.000 | +1.000 | +1.000 | +1.000 | +1.000 | +1.000 |
| T2_mid | +0.784 | +0.789 | +0.762 | +0.716 | +0.790 | +0.723 | +0.771 | +0.619 | +0.145 |
| prior_injected s0 | +0.889 | +0.865 | +0.852 | +0.655 | +0.847 | +0.725 | +0.598 | +0.352 | −0.784 |
| baseline s0 | +0.725 | +0.509 | +0.495 | +0.406 | +0.573 | +0.368 | +0.104 | −0.200 | −1.290 |
| shuffled_coords | +0.770 | +0.641 | +0.498 | +0.547 | +0.754 | +0.600 | +0.444 | −0.243 | −0.999 |
| untrained | −0.001 | −0.233 | −0.436 | −0.163 | −0.107 | −0.237 | −0.273 | −0.502 | −1.632 |
| T6 random | −0.000 | −0.238 | −0.437 | −0.149 | −0.112 | −0.244 | −0.271 | −0.502 | −1.632 |

Crossings, with a bootstrap CI over **cities** (300 resamples, resampling each region's
pooled eval rows and re-taking the median across regions):

| table | coherence length | CI95 |
|---|---|---|
| baseline s0 | **511 km** | [397, 567] |
| baseline s1 | **687 km** | [632, 707] |
| baseline s2 | **615 km** | [575, 650] |
| *baseline mean* | *604 km, seed sd 88* | |
| prior_injected s0 | **990 km** | [972, 1009] |
| prior_injected s1 | **960 km** | [920, 996] |
| prior_injected s2 | **1070 km** | [1047, 1092] |
| *prior_injected mean* | *1007 km, seed sd 57* | |
| shuffled_coords s0 | **633 km** | [610, 651] |
| T1 / T2_mid / T3 | never crosses — positive at every radius | |
| untrained / T6 | never positive — below the measurement floor | |

**All five recorded predictions held.** T1 and T3 flat at +1.000 at every radius; T6 flat
near zero; baseline crosses between 31 and 810 km (604 ± 88); and **prior_injected
crosses at a longer length than baseline — 1007 km against 604 km, with
non-overlapping CIs on every seed pair.** The retained frame is real, not a probe
artifact.

The control is what makes that last line load-bearing. **`shuffled_coords` lands at
633 km, inside the baseline range**, while `prior_injected` lands 400 km beyond it. Both
arms were initialised with a coordinate-*shaped* table of identical spectrum and row
norms; only one had the coordinates attached to the right cities. So the extension of
coherence is **geography, not initialiser shape** — the same separation Q1's 25% speed-up
turned on, now measured on the geometry rather than on optimisation.

#### Two things the sweep cannot do, measured rather than assumed

1. **The 10 km and 25 km points do not exist at V=9,521.** Nearest-fitted distance has a
   floor set by how far apart these cities actually are. Random holdout saturates at
   27.4–40.2 km across holdout fractions from 2% to 50%, and contiguous blocks bottom out
   at 57.9 km with 2.4 cities per block. There is no holdout to construct below ~50 km,
   so those two requested sweep points are reported unreachable with the floor measured,
   not silently dropped.
2. **The convex-hull fraction is degenerate on this data**, and `frames.outside_hull_frac`
   says so in its own docstring: every city is on the unit sphere, so every fit point is a
   hull vertex and the fraction reads 1.000 even for T1. The spherical-cap analogue
   `outside_fit_extent_frac` is reported instead, and it is **0.000 for every sweep point
   out to 212 km**, rising only to 0.087 / 0.082 / 0.350 at 402 / 810 / 1546 km. So the
   collapse between 112 km and 810 km happens while essentially **no** eval city is
   outside the fitted coordinate range: it is not extrapolation failure, it is the
   structure running out.

Sweep geometry, identical for every table: cities per block
380.8 / 2.4 / 4.3 / 10.9 / 19.0 / 36.6 / 126.9 / 380.8 / 952.1, and median block extent
8148 / 56 / 109 / 244 / 368 / 636 / 1519 / 3661 / 6352 km. (The 31 km column is
`city_random` k=5 — the Stage 0 reference point — and is the one column not from a
contiguous block; it is labelled as such in the provenance of every row.)

**Replacement text for the retired claim.** "Local charts stay excellent" becomes: *the
trained table supports a position read out to a coherence length of 604 ± 88 km and not
beyond; a table of rigidly rotated local charts would have no coherence length at all,
reading +1.000 at every radius out to 1546 km.*

### 41c · A3 — source-identity leakage control: `pos_vs_setmean` is clean, `position_xyz` and `water_barrier` are not

Every Stage 2 target refitted from **identities alone** — a one-hot regression on
`(source_city_id, destination_city_id)`, no model activation anywhere in the pipeline,
same 40,000-site sample, same city folds, same readers, same fit/eval budgets.

The site sample is the *frozen* eval set, so `cid`/`sid` are identical across seeds and
this control is seed-independent by construction; the three seeds return identical
numbers, as they must.

| target | design | linear | MLP | observed at depth |
|---|---|---|---|---|
| **`pos_vs_setmean`** | `city_random` | **+0.0276** | **+0.0241** | +0.268 → +0.949 (transformer), +0.942 → +0.659 (null) |
| `pos_vs_setmean` | `four_fit_one` | −0.8578 | −1.1416 | −0.491 → −0.401 |
| **`position_xyz`** | `city_random` | **+0.9087** | **+0.9052** | — |
| `position_xyz` | `four_fit_one` | −12.4471 | −9.9460 | — |
| **`water_barrier`** | `city_random` | **+0.7695** | **+0.7695** | +0.625 → +0.841 |
| `water_barrier` | `four_fit_one` | **+0.5000** | **+0.5000** | 0.500–0.506 (chance) |

**The gate PASSES for `pos_vs_setmean`.** Identity alone reaches +0.028 against an
observed +0.9. The task's conditional — *"if this reaches anything near +0.9, the entire
depth curve measures leakage"* — **does not fire**, and no `pos_vs_setmean` level claim in
§11, §12 or Stage 2 is held on this account. The reason is structural and worth keeping:
the folds hold out destination *cities*, so a held-out city's one-hot column is all-zero
in the fit set and contributes nothing; the only generalising signal is the source side,
and the source predicts `E[xyz[cid] − set_mean | sid]`, which is ≈0 for a window centred
near its source.

**Two other targets fail the same control.**

- **`position_xyz` is ~91% decodable from source identity alone** under `city_random`
  (+0.9087). That lands on top of §11's independent set-centroid leakage figure of
  0.909/0.910 — two unrelated routes agreeing that absolute position at this operating
  point is recoverable with no model at all.
- **`water_barrier` under `city_random` is largely identity leakage.** Identity alone
  gives balanced accuracy **0.7695** against an observed rise of +0.625 → +0.841, and
  under `four_fit_one` identity gives **exactly 0.5000** against an observed 0.500–0.506.
  Both halves of the published pattern are reproduced by a lookup table holding no
  representation whatsoever. **The `city_random` `water_barrier` curve is withdrawn as
  evidence of a learned barrier representation; the `four_fit_one` chance result is the
  honest one and stands.**

Only 188 distinct source cities occur in the 40,000-token sample (against 8,217
destinations), so the source block is a coarse 188-column lookup — which makes it the
more striking that it reaches +0.91 on absolute position.

Scope: the reported grid is the `source_only` variant, which carries all of the
generalising signal for the reason given above. The full `[source | destination]` design
is 8,405 columns and its RidgeCV is O(p³); it is running separately and will be added.

### 41d · A5 — the flat direction, plotted

Exam accuracy against the primary registration cell
(`four_fit_one | linear | ecef_abs | align_from_fit`), all arms, all checkpoints that
carry an accuracy (the eval cadence records four: 10k, 20k, 40k, 60k).

**Mid-training checkpoints must be fitted separately from converged ones.** Within an arm,
registration falls while accuracy rises, but that is training time moving both, not
registration buying accuracy. Pooling the two conflates them.

| set | n | registration span | accuracy span | slope / registration point | CI95 | residual sd | r |
|---|---|---|---|---|---|---|---|
| all checkpoints | 19 | 10.59 | 0.1991 | −0.005517 | [−0.012389, +0.002704] | 0.0701 | −0.320 |
| all, excl. prior s0 | 15 | 10.59 | 0.1991 | −0.004464 | [−0.011778, +0.004237] | 0.0702 | −0.280 |
| **converged (60k)** | **7** | **9.10** | **0.0191** | **−0.000211** | **[−0.001809, +0.000723]** | **0.0070** | −0.144 |
| converged, excl. prior s0 | 6 | 9.10 | 0.0087 | +0.000477 | [−0.000827, +0.000946] | 0.0025 | +0.670 |

The converged row is the claim. **Registration moves 9.10 points and accuracy moves
0.0191** — and 0.0087 once the known outlier is removed, which is 2.6 seed sd. The slope's
CI includes zero under both treatments **and its sign flips** when prior seed 0 is
dropped. Excluding that arm the residual sd is 0.0025, *below* the 0.0033 seed sd: the
scatter is entirely inside seed noise.

`prior_injected` seed 0 is marked in the artifact (`is_prior_seed0`) and is the accuracy
outlier at 0.8107 against 0.8275/0.8298. It is carrying the whole of the negative slope,
which is why the fit is reported both ways.

Converged points, (registration, seenwin adversarial triplet): baseline
(−9.8369, 0.8277) (−9.5682, 0.8211) (−10.5414, 0.8242); prior_injected
(−1.8131, 0.8107) (−1.5731, 0.8275) (−1.4403, 0.8298); shuffled_coords
(−9.2091, 0.8258).

### 41e · A7 — the §33 stale-checkpoint discrepancy, resolved

A data-integrity item, now closed with the arm identified and the damage counted.

`runs/aug28/t43_transfer.json` was written **2026-08-28 08:44:23**. The checkpoint
`runs/t43sk_transformer_seed0/ckpt_final.pt` was written **2026-08-28 11:20:18** — the
artifact predates the checkpoint it describes by **2 h 35 m 55 s**. The other two arms'
checkpoints (`t43dr` seed 0 at 07:56:07, `t39_d64` seed 0 on 08-26) both predate the
artifact and are consistent.

Leaf-by-leaf comparison of the published artifact against the re-score on the checkpoints
now on disk (`runs/aug29/t45_t43_transfer_rescored.json`), over the 5,428 numeric leaves
they share:

| arm | numeric leaves | differ by >1e-8 | max abs difference |
|---|---|---|---|
| baseline `t39_d64` | 1,584 | **0** | 0.000e+00 |
| `t43dr` | 1,659 | **0** | 0.000e+00 |
| other | 526 | **0** | 0.000e+00 |
| **`t43sk`** | 1,659 | **280** | **1.235e+03** |

Baseline and `t43dr` reproduce **bit-identically** — not merely to 8 dp. `t43sk` seed 0
does not, in 280 cells, by up to 1,235 in R².

**Verdict: the published §33 `t43sk` seed-0 cells came from a checkpoint that no longer
exists** (that run was relaunched, destroying it). They cannot be reproduced and are
**withdrawn**; the re-scored values in `runs/aug29/t45_t43_transfer_rescored.json`
replace them. This is also the arm underneath correction #6 — the retraction of the
Task 43 dose-response reading rests on the re-scored numbers, not the published ones.

### 41f · A6 — blocked MDS: the per-region reconstruction is interpolative too

§40's per-region MDS/Isomap disparity of 0.53–0.70 and §41a's blocked probe diagonal of
−0.200 were in tension. They are not, once measured the same way. §40 fits the Procrustes
alignment on the **whole** region and scores it on the same cities. Fit it on part of a
region and apply it to a held-out contiguous block *inside that region* and the structure
is gone.

Disparity is a badness measure (0 perfect, ~1 none); values above 1 mean the mapped
reconstruction is worse than predicting the held-out block's own mean, which is the same
convention that makes the probe's blocked diagonal negative.

| table | method | scipy, whole region | in-sample | **BLOCKED** |
|---|---|---|---|---|
| **T1 global** | MDS | 0.0000 | 0.0000 | **0.0000** |
| **T3 charts** | MDS | 0.0000 | 0.0587 | **2.5060** |
| baseline s0 | MDS | 0.5765 | 0.6511 | **13.2494** |
| prior_injected s0 | MDS | 0.7086 | 0.6098 | **14.0435** |
| shuffled_coords s0 | MDS | 0.5567 | 0.6250 | **12.9092** |
| untrained | MDS | 0.9980 | 0.9974 | **11.6472** |
| T1 global | Isomap | 0.1193 | 0.1281 | 3.4695 |
| T3 charts | Isomap | 0.1590 | 0.1392 | 4.2241 |
| baseline s0 | Isomap | 0.5537 | 0.6270 | 12.6663 |
| prior_injected s0 | Isomap | 0.4591 | 0.5220 | 9.1052 |
| shuffled_coords s0 | Isomap | 0.5333 | 0.5540 | 9.2379 |
| untrained | Isomap | 0.9953 | 0.9946 | 11.6026 |

The implementation is validated two ways before the result is read. The whole-region
scipy column **reproduces §40 exactly** (baseline s0 MDS 0.5765 against §40's 0.5765,
Isomap 0.5537 against 0.5537), and **T1 under MDS scores 0.0000 blocked** — so the
measure does not punish a table merely for being scored on a small, spatially compact
block. That control matters because a contiguous block has far less positional variance
than a whole region, which inflates every ratio; T1 shows the inflation is not what drives
the trained numbers.

**The answer: yes, Stage 3's number needs the same caveat.** Under a blocked holdout the
trained arms land at **12.9–14.0** (MDS) against **untrained's 11.65** — that is, at or
slightly *worse than* the no-structure reference, on blocks where a real global frame
scores 0.0000. The local structure §40 measured is interpolation between fitted
neighbours, exactly as the probe diagonal said.

Two honest qualifications:

- **T3 is handicapped by this pipeline** and reads 2.5060 rather than 0. One MDS is run
  globally over all 2,500 cities, so a table whose regions carry independent rotations
  gets a compromise global embedding whose within-region geometry is already distorted
  before any blocking. T3 is therefore a *lower* bracket than it should be — and the
  trained arms are still 5× worse than it.
- **MDS and Isomap disagree on `prior_injected`** (14.04 against 9.11), the only arm where
  they do. Isomap ranks it best of the trained tables, MDS ranks it worst. Isomap is also
  the method that fails T1 (3.4695 blocked, against MDS's 0.0000), so its reconstruction
  error is not negligible here and MDS is the anchored measure. The disagreement is
  reported rather than resolved.

§40's headline sentence — "MDS/Isomap disparity 0.98–0.99 global vs 0.53–0.70 per region"
— stands as written but must now carry: *the per-region figure is in-sample; fitted on
part of a region and applied to a held-out block inside it, every trained arm falls to the
untrained level.*

### 41g · Stage 1b's full per-checkpoint cross has landed — the trajectory is not an artifact of one cell

The 40-job cross finished 2026-08-30 03:38 (36 `t45_full_*.json` at the nine intermediate
checkpoints plus 4 `t45_final_*.json` at 60,000). Every arm now has all eight
combinations — two fold designs × two readers × two alignment settings — at all ten
checkpoints, so §37's trajectory statements no longer rest on a single cell.

Start → end (step 0 → step 60,000), off-diagonal median R²:

| cell | prior s0 | prior s1 | prior s2 | shuffled s0 |
|---|---|---|---|---|
| `four_fit_one │ linear │ align_from_fit` | +0.96 → −1.81 | +0.96 → −1.57 | +0.96 → −1.44 | −7.80 → −9.21 |
| `four_fit_one │ linear │ none` | +0.96 → −1.82 | +0.96 → −1.58 | +0.96 → −1.44 | −7.77 → −9.17 |
| `four_fit_one │ mlp │ align_from_fit` | +0.83 → −4.80 | +0.73 → −4.34 | +0.82 → −3.86 | −7.96 → −12.79 |
| `four_fit_one │ mlp │ none` | +0.83 → −4.82 | +0.74 → −4.32 | +0.82 → −3.86 | −8.35 → −12.88 |
| `one_fit_one │ linear │ align_from_fit` | +0.07 → −11.71 | −0.01 → −10.90 | −0.08 → −11.53 | −14.95 → −15.48 |
| `one_fit_one │ linear │ none` | +0.04 → −11.73 | −0.05 → −10.94 | −0.12 → −11.57 | −14.95 → −15.48 |
| *`one_fit_one │ mlp │ align_from_fit`* | *−15.16 → −17.23* | *−7.66 → −15.57* | *−13.16 → −16.36* | *−15.06 → −16.66* |
| *`one_fit_one │ mlp │ none`* | *−15.45 → −17.24* | *−8.88 → −15.60* | *−13.32 → −16.30* | *−14.98 → −16.66* |

*(italic rows are the inadmissible combination — §35's T1 reads −5.017 there.)*

**Three things the cross settles.**

1. **The decay is in every combination.** All three `prior_injected` seeds lose ground in
   all eight cells; the two admissible designs agree on direction and on the ordering of
   the arms. §37's reading is not an artifact of the cell it was measured in.
2. **Alignment is irrelevant, quantitatively.** `align_from_fit` and `none` differ in the
   second or third decimal in every one of the 80 arm × checkpoint × design × reader
   comparisons. Stage 0's ablation found the positive-cell count changed in zero of 84
   comparisons; the trajectory shows the same thing on the magnitudes.
3. **Design sets the level, not the shape.** At step 0 the *same* table — 90% correct
   global frame by construction — reads **+0.96** under `four_fit_one` and **+0.07** under
   `one_fit_one`. Any statement that compares a number from one design to a number from
   the other is meaningless without saying so, which is exactly what §35h warned.

**One claim that does NOT survive: strict monotonicity.** The decay has small upward
excursions in most cells — 1 to 6 of the 9 step-to-step differences are positive,
depending on arm and cell, and only 8 of the 32 arm × cell trajectories are strictly
non-increasing. The correct statement is *net decay with small non-monotonic
excursions*, not *monotone decay*. Nothing in §37 turned on monotonicity, but the word
should not be used.

### 41h · A4 — dimension-matched depth: the width confound is not what drives the level comparison, and "opposing signs" does not survive

§11a's confound is that the pair-MLP null's hidden sites are **742**-wide against the
transformer's **128**. This PCA-reduces both to k components — fitted on each fold's FIT
rows only, applied to eval — and compares at matched k. Target `pos_vs_setmean`, design
`city_random`, MLP reader, seed 0.

R² at matched k:

| site | width | k=8 | k=16 | k=32 | k=64 | k=128 |
|---|---|---|---|---|---|---|
| `pair_mlp_0` | 128 | +0.7581 | +0.9110 | +0.9186 | +0.9276 | +0.9384 |
| `pair_mlp_1` | 742 | +0.6123 | +0.8354 | +0.8786 | +0.8994 | +0.9217 |
| `pair_mlp_2` | 742 | +0.3986 | +0.6052 | +0.6189 | +0.6292 | +0.7468 |
| `pair_mlp_3` | 742 | +0.2618 | +0.3654 | +0.4111 | +0.4559 | +0.5929 |
| `transformer_0` | 128 | +0.2727 | +0.2024 | +0.1014 | −0.1111 | −0.1054 |
| `transformer_1` | 128 | +0.6264 | +0.8501 | +0.9311 | +0.9569 | +0.9530 |
| `transformer_2` | 128 | +0.5290 | +0.8046 | +0.9187 | +0.9579 | +0.9677 |
| `transformer_3` | 128 | +0.4999 | +0.6977 | +0.8583 | +0.9404 | +0.9569 |
| `transformer_4` | 128 | +0.5229 | +0.6577 | +0.8147 | +0.9157 | +0.9405 |
| `transformer_5` | 128 | +0.5574 | +0.6808 | +0.8015 | +0.8976 | +0.9379 |
| `transformer_6` | 128 | +0.5413 | +0.6608 | +0.7977 | +0.8897 | +0.9363 |

Variance explained at each k — the reason "matched k" is not the same as matched
information, and why it is reported rather than assumed:

| site | width | k=8 | k=16 | k=32 | k=64 | k=128 |
|---|---|---|---|---|---|---|
| `pair_mlp_1` | 742 | 0.923 | 0.975 | 0.987 | 0.994 | 0.999 |
| `pair_mlp_3` | 742 | 0.728 | 0.842 | 0.921 | 0.967 | 0.991 |
| `transformer_1` | 128 | 0.859 | 0.939 | 0.979 | 0.996 | 1.000 |
| `transformer_4` | 128 | 0.729 | 0.847 | 0.929 | 0.979 | 1.000 |

At k=8 the 742-wide null site retains **92.3%** of its variance against the 128-wide
transformer site's **85.9%**: the wide site's variance is more concentrated, so equal k
hands the null more of its own signal. Matching dimension does not fully match
information, and no k in this sweep makes it do so.

**Slopes and heights, reported separately as the task requires.** The transformer's L0 is
a pre-attention embedding site with no analogue among the null's hidden layers, so the
transformer slope is fitted over **L1–L6** and the null's over **L0–L3**:

| k | null slope (L0–L3) | transformer slope (L1–L6) | null height | transformer height |
|---|---|---|---|---|
| 8 | −0.1703 [−0.2137, −0.1368] | −0.0091 [−0.0386, +0.0176] | +0.508 | +0.546 |
| 16 | −0.1867 [−0.2398, −0.0756] | −0.0388 [−0.0710, −0.0069] | +0.679 | +0.725 |
| 32 | −0.1782 [−0.2597, −0.0400] | −0.0303 [−0.0428, −0.0173] | +0.707 | +0.854 |
| 64 | −0.1685 [−0.2702, −0.0282] | −0.0155 [−0.0209, −0.0124] | +0.728 | +0.926 |
| 128 | −0.1211 [−0.1749, −0.0167] | −0.0054 [−0.0111, −0.0021] | +0.800 | +0.949 |

**Two conclusions, one of them negative.**

1. **The width confound does not explain the level comparison.** Reduced to the
   transformer's own width and below, the null's hidden sites still read +0.92 at L1 and
   +0.75 at L2, and the transformer still holds +0.94–0.97 from L1 to L6. Whatever
   separates the two models at depth, it is not that one site was 742-wide.
2. **"Opposing-sign curves" does not replicate, at any k.** Compared like-for-like — the
   null's hidden layers against the transformer's hidden layers — **both slopes are
   negative at every k**. What is robust is the *rate*: the null declines **3× to 19×
   faster**, with non-overlapping CIs at every k except k=8. The apparent opposing sign in
   §11/§12 comes from including the transformer's L0, a pre-attention site the null has no
   counterpart for; between L0 and L1 the transformer rises +0.268 → +0.949 and that rise
   is what the sign was reading. **Quote the decline rates, not the signs.**

#### The k=128 column is not the unreduced probe

PCA with `n_components` equal to the site's own width is a centre-and-rotate, but the
standardiser downstream then scales **principal components** to unit variance instead of
raw dimensions — i.e. it whitens. Mostly this changes little: at k=128 the transformer
reads +0.953/+0.968/+0.957 at L1/L2/L3 against unreduced +0.949/+0.958/+0.941. Where it
matters is exactly where the signal is weakest — **`transformer_0` reads −0.105 whitened
against +0.268 unreduced**, because whitening amplifies the low-variance directions that
carry mostly noise at that site. The grid is internally consistent, so matched-k
comparisons *within* it are sound; the k=128 column must not be read as reproducing
Stage 2's unreduced numbers.

Unreduced Stage 2 curves, for reference (3 transformer seeds, **1 null seed** — the sd of
0.000 on the null rows is that single checkpoint read three times, not agreement):

| model | L0 | L1 | L2 | L3 | L4 | L5 | L6 |
|---|---|---|---|---|---|---|---|
| transformer | +0.268 ±0.021 | +0.949 ±0.011 | +0.958 ±0.008 | +0.941 ±0.005 | +0.931 ±0.009 | +0.919 ±0.008 | +0.918 ±0.014 |
| pair-MLP null | +0.942 | +0.902 | +0.659 | +0.710 | — | — | — |

Scope: seed 0, `city_random`. The `four_fit_one` half of the grid is running; under that
design every unreduced cell is negative for both models (transformer −0.40…−0.66, null
−0.76…−0.80), so no depth claim rests on it.

---

## §42 — Task 46 Stage B: the frame is handed over free, is used heavily, and is still diluted  [KEY RESULT]

Arm 1 (`subspace_pinned`) writes the table as `E = pinned + F` with `pinned = √0.9·a·S`
held frozen inside span(R) after every optimizer step and `F` free in the orthogonal
complement. Two seeds complete, a third training. Arm 2 (`null_width128`) has two seeds
complete and a third training.

**Construction and assertions.** Config diff against the seed-matched baseline is exactly
**2 real entries** — `model.embed_init` and `model.embed_pin` — plus 2 schema no-ops.
Achieved row-norm RMS **0.15986292** against the baseline's measured 0.15986292 (16 dp),
achieved signal fraction exactly **0.900**, 61 free dimensions, initial frame residual
3.1e-16. The frame-intact assertion ran 60 times per run and passed every time:
**max residual 2.12e-07 and 2.10e-07**, against the 1e-4 abort threshold. Registration on
E is **+1.0000 at all ten checkpoints** — but that is an identity, not a measurement, and
is reported as one: the constraint holds `E R ≡ P R`, so a linear probe recovers X at
every radius for as long as the run lasts, whatever the model does.

### 42a · The model cannot delete the frame, so it dilutes it

| step | table row-RMS | **energy in span(R)** | frame row-RMS | complement row-RMS |
|---|---|---|---|---|
| 0 | 0.1599 | **0.900** | 0.1517 | 0.0506 |
| 1,000 | 0.1812 | 0.700 | 0.1517 | 0.0992 |
| 5,000 | 0.2074 | 0.535 | 0.1517 | 0.1415 |
| 20,000 | 0.2547 | 0.355 | 0.1517 | 0.2046 |
| 60,000 | 0.2760 | **0.302** | 0.1517 | 0.2306 |

The frame's row-RMS is 0.1517 at every step, exactly as designed. The complement grows
**4.6×**, and the frame's share of row energy falls **0.900 → 0.302**. The constraint
forbids deletion; it does not forbid drowning, and the model drowns it — though only to
about a third, not to nothing.

### 42b · The usage ablation — the decisive measurement

Zero the pinned component of E at 60k and re-score the frozen exam; as a control, zero a
random 3-dimensional subspace **of the complement** (5 draws). The same two numbers for
`prior_injected` and `baseline`, projecting onto the same R, so the comparison is
like-for-like.

| arm | base | pinned-ablated | drop | control drop | **ratio** | energy in R |
|---|---|---|---|---|---|---|
| **subspace_pinned s0** | 0.7924 | 0.6063 | **+0.1861** | +0.0074 ±0.0055 | **25.1×** | 0.302 |
| **subspace_pinned s1** | 0.8195 | 0.5882 | **+0.2313** | +0.0099 ±0.0042 | **23.4×** | 0.326 |
| prior_injected s0 | 0.8107 | 0.5979 | +0.2129 | +0.0288 ±0.0188 | 7.4× | 0.344 |
| prior_injected s1 | 0.8275 | 0.5815 | +0.2460 | +0.0148 ±0.0089 | 16.6× | 0.391 |
| prior_injected s2 | 0.8298 | 0.6195 | +0.2103 | +0.0150 ±0.0030 | 14.1× | 0.347 |
| baseline s0 | 0.8277 | 0.7881 | +0.0396 | +0.0398 ±0.0168 | **0.99×** | 0.045 |
| baseline s1 | 0.8211 | 0.8037 | +0.0175 | +0.0331 ±0.0128 | **0.53×** | 0.040 |
| baseline s2 | 0.8242 | 0.8046 | +0.0196 | +0.0395 ±0.0159 | **0.50×** | 0.037 |

**The frame is used, heavily.** Removing 3 of 64 dimensions costs the pinned arm
**18.6 and 23.1 accuracy points**, dropping it to 0.59–0.61 — near the 0.5 floor — while
removing a random 3 dimensions of its complement costs **0.7–1.0 points**. The ratio is
**23–25×**. The first-layer input projection agrees: **43.4% and 41.1%** of its squared
weight mass lands on the pinned 3 dimensions, against the **4.69%** null expectation.

**The control row is what licenses that reading.** On `baseline`, R's subspace is nothing
special — the ablation costs *the same or less* than a random 3-dim subspace (ratios
0.50–0.99), and energy in R sits at 0.037–0.045, i.e. at the 3/64 = 4.7% null. So the
large ratios are not an artifact of the projection or of the exam.

**A second, unplanned result: `prior_injected`'s retained frame is functional too**, at
ratios 7.4–16.6×. §37 could only say the frame's decay stopped 8.4 points short of
random-init; this says the part that survived is *load-bearing*, which is independent
confirmation of §41b's longer coherence length for that arm.

**A mechanistic detail worth keeping.** The pinned arm's *control* drop (0.007–0.010) is
four to five times *smaller* than baseline's (0.033–0.040). Handed an indestructible
frame, the model concentrated its positional read into those 3 dimensions and left the
61-dimensional complement redundant — no random 3 of them matters much any more.

### 42c · The complement still builds a warped local map of its own

Sweeping the coherence length of E for this arm is an identity (§42 above), so the
measurement is on the **complement**, `E − (E R)Rᵀ`:

| | step 0 | step 20,000 | step 60,000 |
|---|---|---|---|
| subspace_pinned s0 complement | below floor | 367 km [298, 459] | **418 km [304, 485]** |
| subspace_pinned s1 complement | below floor | 366 km [323, 399] | **371 km [336, 404]** |

At initialisation the complement is structureless, as it must be. By 60k it has grown its
own local chart structure with a coherence length of **395 ± 24 km** — shorter than
baseline's 604 ± 88 km (§41b), but unmistakably present. **Handed a free, perfect,
indestructible global frame that it demonstrably uses, the model still builds a warped
local representation alongside it.** The two are not alternatives.

Procrustes tells the same story: global disparity climbs 0.000 → 0.678 / 0.731 and
per-region 0.004 → 0.833 / 0.844 over training — the full table's geometry degrades even
though the frame inside it is bit-frozen, because the growing complement dominates the
row norms.

### 42d · Accuracy, and which prediction fired — **B1**

| arm | seenwin adversarial | n |
|---|---|---|
| baseline | 0.8243 ± 0.0033 | 3 |
| prior_injected | 0.8227 ± 0.0085 | 3 |
| shuffled_coords | 0.8258 | 1 |
| **subspace_pinned** | **0.8131 ± 0.0183** (0.7924, 0.8195, 0.8274) | **3** |
| null_width128 (Arm 2) | 0.5060 ± 0.0029 | 3 |
| *742-wide null* | *0.5084* | *1* |

The third seed settles it. The deficit against baseline is **+0.0112**, against
the pinned arm's own seed sd of **0.0183** — a difference smaller than the seed
spread is a non-difference by this project's own standing rule, and a Welch t on 3 vs 3
gives **t = 1.04**. Accuracy matches baseline.

**B1 fires.** Accuracy matches baseline *and* the pinned-subspace ablation is enormous:

| seed | drop | control drop | ratio |
|---|---|---|---|
| 0 | +0.1861 | +0.0074 | 25.1× |
| 1 | +0.2313 | +0.0099 | 23.4× |
| 2 | +0.2153 | +0.0073 | 29.5× |
| **mean** | **+0.2109** | **+0.0082** | **25.7×** |

**The frame is sufficient AND used. Its destruction under free training is therefore
gratuitous — the model gives up nothing by keeping it, and gains nothing by tearing it.
The flat direction is confirmed decisively, and this is the paper's core claim.**

B2 is rejected: the model did not decline to use the frame — it put 42.1% of its
first-layer input weight mass on those 3 of 64 dimensions, against a 4.69% null. B3 is
rejected: the frame is not costly.

⚠ Two qualifications carried with this. **(a)** The pinned arm's seed sd is 0.0183,
**5.5× baseline's** 0.0033 — seed 0 sits at 0.7924 against 0.8274. The arms agree in
mean but this one is noticeably less stable, and that is not explained. **(b)** The pinned
arm has **61** free dimensions against baseline's 64, so "accuracy matches" is a match
achieved with 4.7% less trainable capacity — which strengthens rather than weakens the
reading, but should be stated.


**Efficiency.** Steps to loss < 0.10 (prior 1,433 / shuffled 1,800 / baseline 1,900):
subspace_pinned crosses at **1,200 / 1,300 / 1,400** — mean **1,300**, the
fastest arm measured, ahead of `prior_injected`'s 1,433. Since the two arms share an
initial geometry and differ only in whether the coordinate subspace is frozen, the
extra speed is attributable to the freezing itself.

Stall was 14.8% on seed 0 (co-tenanted host) and 0.72% / 0.58% on seeds 1 and 2,
so seeds 1 and 2 carry reportable timings and seed 0 does not. Arm 2's stalls are
93% / 94% / 88%: the pair-MLP is generation-bound, as the 742-wide null already was
at 94.3%, so **no efficiency claim is reportable for either null** and their wall-clock
measures the data pipeline rather than the model.
