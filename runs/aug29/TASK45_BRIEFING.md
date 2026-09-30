# Task 45 — technical briefing (state as of 2026-08-30 16:50 — COMPUTE COMPLETE)

Read `FINDINGS.md` §35–§40 for the full record. This is the operative summary, including
an explicit list of what has **not** produced results.

---

## 0. Setup you need to hold

Model: set transformer, `d_embed=64`, body `128×6`, 60k steps, fresh-per-batch generation.
Corpus frozen: `cities_cities15000_wdedup_pop50000.parquet`, **V=9,521**, n=250, r=3,000 km,
k=6, W=50, winlocal cap, α=19.0247. Task: given ~250 cities and a tagged source, regress
log travel distance to each. No coordinate is ever supervised.

Regions: `data/cache/t43_region.npz` @ sha `da1ccf45741825eb`, 5 k-means clusters on true
xyz, sizes [3892, 2459, 831, 1083, 1256]. `CONN = [(0,1),(0,3),(1,3),(2,4)]` are the four
fold pairs with a finite travel distance; the other six are **0.0000%** finite (the
Americas are a separate graph component — 90 components total).

### Provenance convention (mandatory on every number)

`(site, fold_design, reader, target, alignment, split_rng, region_file, checkpoint, seed)`

`fold_design` ∈:
- `one_fit_one` — fit on half of region *u*, predict region *v*. §11c/§32/§33's design.
- `four_fit_one` — fit on four regions, predict the fifth, **scored against that region's
  own variance**. Now the PRIMARY design.
- `city_random` — random held-out cities within a region.
- `city_blocked` — spatially contiguous held-out sub-block within a region.

**Three distinct scales are in play and must never share a column** (§35h). On baseline
seed 0, identical fits and predictions:

| what | linear | MLP |
|---|---|---|
| §29e as published: `blocked_folds(k=3)`, **pooled over all 9,521 cities** | −1.1342 | −1.3192 |
| `four_fit_one` (k=5), pooled | −0.967 | −1.193 |
| `four_fit_one` (k=5), **per held-out region** | −9.84 | −13.70 |
| `one_fit_one` (k=5), per eval region | −15.90 | −16.76 |

Each region's variance is 0.85–9.4% of global, so **pooling accounts for ~10× and fit
breadth for ~1.6×**. §33d attributed the whole gap to fold design; that was incomplete.

---

## 1. Stage 0 — metric calibration. COMPLETE.

Artifact `runs/aug29/t45_stage0_calibration.json`, manifest `complete: true`, 21/21 tables.

Synthetic embedding tables with known geometry pushed through **unmodified production
scoring** (`task43_transfer.transfer_matrix` / `transfer_blocked`, `swm.probes.run_probe`).
Verified bit-identical: re-running `transfer_matrix` reproduces the SHA-256 of every cell
in `runs/aug28/t43_transfer.json` under both readers; `run_probe` reproduces §29e's d64
numbers to 4 dp. Shared subspace **R** = 64×3 orthonormal, `rng(12345)`, reused by Stage 1.

Ladder (off-diagonal medians, `ecef_abs`, aligned):

| table | 1f1 linear (n+) | 1f1 MLP (n+) | 4f1 linear | 4f1 MLP | diagonal |
|---|---|---|---|---|---|
| T1 perfect global frame | **+1.000** (20/20) | **−5.017** (1/20) | +1.000 | +0.864 | +1.000 |
| T2 frame + noise → 0.9 | −2.059 (4/20) | −17.857 (0/20) | +0.900 | +0.682 | +0.929 |
| T2 frame + noise → 0.5 | −5.192 (0/20) | −17.968 (0/20) | +0.501 | −0.040 | +0.784 |
| T3 per-region rotation | −11.529 (0/20) | −35.440 (0/20) | −19.434 | −17.824 | +1.000 |
| T6 random table | −14.988 (0/20) | −15.143 (0/20) | −7.805 | −7.828 | −0.082 |
| baseline s0/s1/s2 | −15.90/−16.30/−16.33 | −16.76/−16.34/−16.50 | −9.84/−9.57/−10.54 | −13.70/−16.21/−11.24 | +0.73/+0.74/+0.79 |
| untrained | −14.976 | −15.237 | −7.802 | −7.993 | −0.097 |

T2 σ = 0.0665 / 0.1337 / 0.1724, bisected to hit 4f1-linear R² 0.9/0.5/0.1 (achieved
exactly). T3/T4/T5 share one rotation draw (independent generators for rotation, scale,
offset — the first version coupled them and the family was re-run).

### Four instrument findings that change how earlier results read

1. **The MLP reader is invalid for `one_fit_one` transfer.** −5.017 with 19/20 cells
   negative on a table with a *perfect* global frame; 100% of eval rows fall outside the
   fit region's per-dimension input range. It is valid under `four_fit_one` (+0.864, 5/5).
   **Every MLP-reader cross-region cell in §11c and §33 must be withdrawn as evidence.**
2. **Counting negative cells proves almost nothing.** T2_mid has a genuine global frame
   (+0.501 under 4f1, +0.909 pooled) and still scores **0 of 20 positive** under 1f1.
   §11c's "40 of 40" and §33b's "0 of 180" are nearly uninformative; magnitude and
   decomposition carry the information.
3. **The diagonals are largely interpolation.** Median distance from a held-out city to
   its nearest *fitted* city: **31 km** (`city_random`) vs **810 km** (`city_blocked`).
   Baseline diagonals go +0.725/+0.734/+0.785 → **−0.200/−0.151/−0.233** under the blocked
   split, while T1 holds **+1.000 under both**. "Excellent local charts" overstates it —
   they are neighbourhood-sized.
4. **`ecef_centroid_sub` and `latlon` are inadmissible transfer targets** (T1: −14.09/−2.73
   and −2.78/−3.67). `ecef_abs` is the only valid one. `component_id` is degenerate.

### Decomposition and the corrected diagnostic (c)

(a) raw; (b) offset-granted (**uses eval labels — diagnostic only**); `pred_spread_ratio`
guard added because (b)≈0 is unreadable when the probe collapsed to a constant (random
table: (b)=−0.049 at spread **0.21**; trained: (b)=−1.26…−1.83 at spread **1.15–1.23**).

⚠ **(c) as specified in the task could not work.** Principal angles between probe column
spaces are invariant to right-multiplication by a rotation — exactly the chart
re-orientation being tested. Ladder proof: T3 (independent random rotation per region)
reads **45.3°** against T1's **48.0°**. Replaced by `swm.probes.relative_rotation_deg`,
which solves the 3×3 frame change in raw input coordinates and takes the geodesic angle of
its orthogonal factor:

- T1 (one global frame) **12.8°** · T3 (per-region rotation) **118.3°** · T6 (random) **150.9°**
- baseline seeds **124.2° ± 15.8°** — and T3's 118.3° is **inside that range**.

**On the orientation measure the trained table is statistically indistinguishable from one
whose every region was given its own random rotation.**

### Predictions
P1 holds for linear, **fails for MLP under 1f1**. P2 fails as stated (T3 4f1 = −19.43, not
−1) because T3 rotates about the world origin, displacing charts bodily; granting the
offset under 1f1 at spread 1.00 returns **−0.905**, the analytic −1. P3 holds and is
demonstrated: over offsets 0/548/1,369/2,738/5,475/10,950 km, raw moves −11.53 → −56.55
while offset-granted stays **constant at −0.905**. P4 holds. P5 holds under 1f1, fails
under 4f1 (checkpoints −9.6…−10.5 are *less* negative than every chart model, just below
random −7.81).

Alignment ablation over 84 comparisons: positive-cell count changes in **zero**. Row-norm
inflation excluded as the §33 explanation (treated-region ratios 1.016/0.990/1.020 vs
untreated 1.072/0.975).

---

## 2. Stage 1 — prior-injected initialisation. COMPLETE. (See §7 for the endpoint decomposition.)

`E_init = √f·a·(X Rᵀ) + √(1−f)·b·N(0,1)`, **f = 0.9**, a=0.15986, b=0.019983, achieved
row-norm RMS 0.15985 vs baseline measured 0.15986, achieved signal fraction 0.9046.
`shuffled_coords` permutes city→coordinate before injection: PR 2.860 vs 2.858.

Config inherited from **each seed's own** baseline via `--from-config`; centre split
re-derived and asserted against `centres_sha=b11faccc43e2d0dd`; diff gate refuses >1 real
entry (it refused a 3-entry smoke run and wrote a FAIL manifest). Seed-0 arm diff:
**1 real entry** (`model.embed_init`) + 2 schema no-ops.

All four arms **OK** from `runs/<arm>/manifest.json`: 60,000 steps, 10 snapshots, stall
0.493–0.508% (baseline 0.5%), distinct init shas.

### The result

| step | `prior_injected` (3 seeds) | `shuffled_coords` (1 seed) |
|---|---|---|
| 0 | **+0.963** ± 0.001 | −7.797 |
| 1,000 | +0.836 ± 0.022 | −8.700 |
| 5,000 | +0.133 ± 0.209 | −9.285 |
| 20,000 | −1.089 ± 0.300 | −9.109 |
| 60,000 | **−1.609** ± 0.189 | **−9.209** |
| *§33 baseline at 60k* | *−9.982 ± 0.502* | |

Zero crossings: **5,277 / 4,928 / 10,527** (≈11.5% of training).

**Q1 CONFIRMED with its control.** Steps to loss < 0.10: prior **1,433** (1,300/1,400/1,600),
shuffled **1,800**, baseline **1,900**. The two initialisers have identical spectra, so the
25% speed-up is **geography, not dimensionality** — which sharpens §4 rather than merely
confirming it.

**Q2 rejected as stated** (registration not positive at 60k). **Q3 confirmed with a
qualification**: the frame is not maintained, but decay stops 8.4 points short of
random-init. **Q4 rejected decisively**: prior −1.609 vs shuffled −9.209, and the shuffled
arm lands exactly where random init lands.

### The finding to build on (§37e)

| at 60,000 | prior | shuffled | baseline |
|---|---|---|---|
| Procrustes per region | **0.582** | **0.547** | — |
| Procrustes global | **0.688** | **0.981** | — |
| registration index | **−1.609** | **−9.209** | **−9.982** |
| seenwin adversarial | 0.8227 ± 0.0104 | 0.8258 | 0.8243 ± 0.0033 |
| embedding PR | 10.31 | 9.01 | 7.17 |

The arms **converge on local-chart quality** (0.582 vs 0.547, from opposite ends) and on
task accuracy (**0.26σ**, a non-difference), and **do not converge globally** (0.688 vs
0.981). Two models exist at 60k with the same accuracy, the same local quality, and
registration 7.6 apart. **A global frame is not merely unreached — it is unrewarded. That
is a flat direction in the loss.** Tearing costs nothing, which is why nothing stops it.

Diagnostics healthy: 98% of rows moved >50% from init, grad_embed 0.37→0.09, grad_body
2.7→0.12, canary spread 3,000 km → 1,900–9,200 km.
⚠ prior seed 0 is an accuracy outlier (0.8107 vs 0.8275/0.8298) and drives the 3× sd.

Figures: `runs/aug29/plots/registration_index.png`, `runs/aug29/plots/tearing.png`.

---

## 3. Stage 2 — residual stream. COMPLETE. (See §6 for the two designs added late.)

3 seeds, 40,000 destination-token sites, 10,000 fit / 6,000 eval. Sensitivity measured: at
20,000 the primary cell reproduces published values exactly (+0.3901/+0.9612 vs
+0.391/+0.961); at 10,000 linear is unchanged and MLP shifts −0.018 uniformly.

**Leakage gate PASSES**: set-centroid → absolute position **0.909/0.910** (§11: 0.944);
centroid-subtracted **0.010/0.030** (§11: 0.082). Untrained transformer reaches +0.847 on
absolute position by L6 through random attention and is negative at every layer on the
centroid-subtracted target.

`pos_vs_setmean`, MLP reader:

| design | transformer | pair-MLP null | untrained |
|---|---|---|---|
| `city_random` | +0.268 → +0.949 → +0.918 | **+0.942 → +0.902 → +0.659** | −0.396 → −0.190 |
| `four_fit_one` | **−0.491 → −0.401, never positive** | −0.79 | −0.485 → −0.544 |

**Depth does not register regions.** The task's conditional ("if depth registers regions
globally, 'no global frame' is a storage-only claim needing rescoping") **does not fire**.
The claim is about the model. §33 and the abstract need no rescoping on this account.

⚠ **§11/§12's null does not replicate, and the level comparison is confounded.** §11 has
the null declining 0.341→0.101; here it declines 0.942→0.659. And the null's hidden sites
are **742-wide** against the transformer's **128** — §11a's confound, which already forced
one retraction. **Only L0 is width-matched, and there the null is +0.942 against the
transformer's +0.268.** Mechanism: at n=250 with 3,000 km windows the source's identity
nearly determines the window, so centroid subtraction controls leakage through set
*membership* (untrained confirms) but **not through source identity**. Defect in the
target, invisible at V=2,092. **Quote slopes, not heights, and state the width.**

Shuffled-label control (never previously run at depth) PASSES: selectivity +0.364 at L0,
+1.077…+1.112 at L1–L6.

New targets: `water_barrier` rises +0.625→+0.841 under `city_random` and is **exactly
chance (0.500–0.506) at every layer under `four_fit_one`**; 2.6% positive rate; L0 is
inadmissible (a function of the source) and reported as a pipeline check only.
`next_hop_xyz` is **unusable** — the untrained model scores +0.999 under `city_random`.

---

## 4. Stage 3 — unsupervised. COMPLETE.

`runs/aug29/t45_stage3.json`. No supervised reader anywhere in this stage.

- **Embedding distance tracks travel better than haversine in every trained arm**:
  +0.101/+0.064, +0.104/+0.080, +0.164/+0.110 (Spearman, travel/haversine), gap +0.024 to
  +0.057; untrained control **−0.001**. But absolute correlations are +0.09…+0.16, i.e.
  nearly nothing globally.
- **RETRACT §8's PC1 claim.** PC1 ~ remoteness was r=0.543 at V=2,092; here
  **−0.033/−0.086/−0.082**, and PC1 is not a coordinate either (best true axis r≈+0.10).
- **Central diagnostic reproduced with no probe**: MDS/Isomap reconstruction disparity
  **0.98–0.99 global** vs **0.53–0.70 per region**; untrained control **0.999/0.998** both.

Three independent routes now agree on the same tables: supervised cross-region probe (§35),
supervised probe at every layer (§38), unsupervised reconstruction (§40).

---

## 5. §33 re-score. COMPLETE. Two corrections.

`runs/aug28/t43_transfer.json` was written **2h36m before** the `t43sk` seed-0 checkpoint
it describes (that run was relaunched). Proof: re-scoring the untouched baseline reproduces
to **8 dp**; re-scoring that arm does not. Everything recomputed from current artifacts.

- **Unchanged**: no off-diagonal cell in any arm is positive, under any design or reader.
- **§33b's σ are not supportable.** "4.9σ" uses a standard error from **n=3 seeds**; the
  six-cell convention gives **2.5σ**. An se from n=3 carries ~40% relative error. Report
  direction and magnitude; do not quote these σ.
- **"Degrades what it touches, improves nowhere" is not supported under the admissible
  reader.** Linear reader, `one_fit_one`: skeleton moves **2 of 4** treated pairs negative
  and 2 positive (+1.91, +1.49); `direct` likewise. Across all four (design × reader)
  combinations the direction is negative in 3 of 4 by majority, but inconsistent.

---

## 6. Status: all compute finished. Gaps closed since the 01:17 draft.

**No jobs are running. Every stage has written its artifacts.**

Closed since that draft:
- **Stage 1b full per-checkpoint cross** — 40/40 complete. See §7 below for what it changed.
- **Stage 2 `one_fit_one` at depth** — 3 seeds, all layers (§38f). Transformer negative at
  every layer (−0.52 at L0 → −0.21 at L6), agreeing with `four_fit_one`. Its margin over
  the untrained model widens +0.19 → +0.87 with depth: depth buys cross-region consistency
  without ever reaching transfer.
- **Stage 2 source-token sites** — 3 seeds (§38g). Cross-region never positive here either.
  Two site-specific findings: a clean L0 admissibility check (absolute position +0.755,
  centroid-subtracted **+0.044** — knows its own city, nothing about its set), and the
  source token's positional content **peaks at L2 (+0.732) and declines to L6 (+0.442)**
  while the destination token's saturates at +0.92–0.96.

### Remaining limits (not pending work — these are scope statements)

- **Source site has 3,000 tokens** against the destination site's 40,000 (one source per
  example; the frozen eval set has 3,000 examples). Under `one_fit_one` the ≥500-token
  fitting floor skips small-region cells, so those rows average over a subset of the 25
  region pairs and are **not coverage-comparable**. Indicative only.
- **The two Stage 2 defects are reported, not remedied.** The source-identity leak into
  `pos_vs_setmean` and the 742-vs-128 width mismatch need a width-matched null and a
  leakage-free target — new work.
- **The pair-MLP null has one seed.** Every "3 seeds" claim is 3 transformer seeds vs 1 null.
- **Shuffled-label control covers transformer and pair-MLP sites only.**
- The `one_fit_one` + MLP combination is **invalid** (§35c) and is reported only to show
  that it is: it cannot distinguish the prior arm (−16.39) from the shuffled control
  (−16.66) that `four_fit_one` + linear separates by 7.6.

## 7. What the completed cross changed (supersedes the 01:17 draft)

**⚠ Correction to that draft.** It said the prior and shuffled arms "converge to the same
local-chart quality". True on per-region Procrustes (0.582 vs 0.547), **false on two other
measures**: blocked-split diagonal **+0.352/+0.144/+0.393** vs **−0.243**, random-fold
diagonal +0.889 vs +0.770. They converge on **the task**, not the geometry.

**The tear is 69% origin, 31% orientation** (§37f, §37g). Splitting (a) raw from (b)
offset-granted at `four_fit_one`/linear:

| step | (a) raw | (b) orientation only | cost of origin | spread |
|---|---|---|---|---|
| 0 | +0.963 | **+0.965** | −0.002 | 1.01 |
| 5,000 | +0.133 | **+0.676** | −0.544 | 1.11 |
| 20,000 | −1.089 | **+0.285** | −1.374 | 1.22 |
| 60,000 | −1.609 | **+0.151** | −1.760 | 1.25 |

**(b) never crosses zero.** Of the 2.572 total fall in (a), **1.760 (69%) is origin drift
and 0.814 (31%) is orientation drift**. Confirmed label-free by relative rotation between
per-region probe solutions: **2.9° at injection → 50.8/62.6/71.4° at 60k**, against
**140.7°** shuffled and **124.2° ± 15.8°** baseline (calibration: T1 12.8°, T3 118.3°,
T6 150.9°). The prior arm ends **35% of the way** from a global frame to random; the
baseline is 81% and the shuffled control 93%.

**So Q3's answer is sharper than "the objective destroys a correct global map."** It
destroys the **registration of origins** while **substantially preserving the shared
orientation**. The regions keep pointing the same way and stop agreeing about where they
are.

**And the prior arm is better on every geometric measure at 0.26σ on task accuracy**:
registration (−1.61 vs −9.98), offset-granted transfer (+0.15 vs −1.52), rotation (61.6° vs
124.2°), blocked diagonal (+0.30 vs −0.19), random diagonal (+0.89 vs +0.75). That is the
flat-direction result stated across the whole instrument.

⚠ This does **not** mean the arm "kept the map": registration is negative, global Procrustes
disparity is 0.688, rotation is 61.6° against a 12.8° floor.

Figures: `runs/aug29/plots/{registration_index,tearing,origin_vs_orientation}.png`.

## 8. Standing rules to apply to anything you add

- Success is read from **artifacts only** — one manifest per run, never exit status, never
  log contents.
- Report **stall fraction** alongside every timing; >~10% makes an efficiency claim
  unreportable.
- Report **seed sd** alongside every estimate; a difference under it is a non-difference.
- Label accuracy with **(trained-on, evaluated-on)** and bounds with **(triple population,
  recurrence threshold)**.
- Every figure caption carries the provenance tuple.
- Procrustes is **correct** for §7.1 / configuration comparison, **wrong** for supervised
  probe targets. The sanctioned probe variant is `align_from_fit`, fit split only.
- Never compare across fold designs, readers, or pooling conventions without saying so.
