# Task 62 — Pre-registered controls, mechanism tests, and reconciliation

**Status: ALL FIVE BLOCKS COMPLETE.** Generated 2026-09-25 from artifacts only —
`runs/sep15/t62_{blockB,exposure,retrieval,a2_backfill,blockD_model_seed0,1,2}.json`,
`runs/sep03/{t50_stage1,t50_report}.json`, `runs/t62_dup_transformer_seed0/`.
`check_runs.py` not consulted.

**Operating point (frozen).** `cities_cities15000_wdedup_pop50000.parquet`, V=9,521,
n=250, r=3,000 km, k=6, W=50, `winlocal`, α=19.0247, `--shared-run t28`, d_embed=64,
body 128×6, regions `t43_region.npz` @ `da1ccf45741825eb`. Baseline `t39_d64` seeds 0/1/2.

**All three training arms finished 60,000/60,000 with exit 0.** A1 and A4 were re-run after a
session teardown killed them at step 58,000 (§58·19); both completed on gpusrv10 in 4.5 h at
stall max 0.6%.

---

## 0. The pre-flight survey changed the plan

The brief requires searching the artifact tree before launching, and skipping what exists.
**Three of the seven named items were already on disk at this exact operating point:**

| item | status | action |
|---|---|---|
| graph oracle | `runs/sep03/t50_stage1.json` — **1.000000** on all four cells | quoted, not re-run |
| §3.4 diagnostics | `runs/sep03/t50_report.json` — converged over 6.77 G observations | quoted, not re-run |
| **A2 prior-injected** | **already trained**, 3 seeds × 60k, at the frozen point (`t45pi`) | **training skipped**; 3 missing columns backfilled |
| W-sweep / W=∞ | only V=800, α=3.0 corpus exists (2026-08-07) | RUN |
| density-stratified accuracy | §47d has similarity R², not the behavioural panel | RUN |
| retrieval baseline | only V=800 / V=2,092 `baselines.json` | RUN |
| duplicate tokens | absent entirely | RUN |
| table transplant | absent entirely | RUN |

Skipping A2's training freed a GPU and turned it into a scoring job.

---

## 1. Block A2 — the injected frame does not survive, and accuracy climbs as it decays

*(trained-on: fresh draws from the 8,569 training centres; evaluated-on: the frozen t28
exam). Arm `t45pi_transformer_seed{0,1,2}` — true xyz at signal fraction 0.905, baseline-
matched row norms, **free** (`embed_pin` null in all three configs, asserted in the scorer).*

| step | global linear R² vs true xyz | cosine to init | Procrustes to init | PC1 | seenwin adv | heldwin adv |
|---|---|---|---|---|---|---|
| 0 | **+0.9000** | +1.0000 | 0.0000 | 0.5215 | — | — |
| 5,000 | +0.4870 ± 0.0150 | +0.6913 | 0.4994 | 0.2781 | 0.5609 ± 0.0212 | 0.5870 ± 0.0250 |
| 10,000 | +0.3739 ± 0.0166 | +0.5997 | 0.6229 | 0.2210 | 0.6467 ± 0.0247 | 0.6549 ± 0.0274 |
| 15,000 | *(not snapshotted)* | — | — | — | 0.6904 ± 0.0292 | 0.6976 ± 0.0372 |
| 20,000 | +0.2694 ± 0.0144 | +0.5043 | 0.7338 | 0.1773 | 0.7176 ± 0.0225 | 0.7309 ± 0.0275 |
| 30,000 | *(not snapshotted)* | — | — | — | 0.7614 ± 0.0164 | 0.7643 ± 0.0163 |
| 40,000 | +0.2272 ± 0.0112 | +0.4590 | 0.7792 | 0.1657 | 0.7973 ± 0.0137 | 0.7955 ± 0.0164 |
| **60,000** | **+0.2270 ± 0.0114** | **+0.4582** | **0.7799** | **0.1660** | **0.8227 ± 0.0104** | **0.8176 ± 0.0120** |

**VERDICT: the injected frame does not survive, and it is unrewarded rather than merely
unreached.** R² falls by 0.673 — 75% of its initial value — while seenwin accuracy rises by
0.262. The two move in opposite directions across the entire run and cross nowhere. Final
accuracy **0.8227 ± 0.0104 is statistically identical to baseline's 0.8243 ± 0.0033**: the
arm handed a correct global frame ends exactly as good as the arm started from noise, having
thrown most of the frame away to get there. **This is the brief's second pre-registered
branch** — gradient descent moves *away* from a global frame toward what the task prefers.

**What is new against §37.** §37 established the decay with the *registration index*, which
§13/§54 has since narrowed to a **fixed-subspace** instrument — so a curved frame could in
principle have survived a registration collapse. Global linear R² needs no fold design, no
reader choice and no alignment convention, and it falls 0.900 → 0.227. Cosine-to-init
(+0.458) and Procrustes-to-init (0.780) say the same from the other side.

**PC1 overshoots rather than relaxes:** 0.5215 → **0.1660**, *below* the baseline's
0.287 ± 0.026, confirming §37e's participation-ratio result (10.31 vs 7.17) on the spectrum.

**Convergence speed** (the outline's stated purpose): steps to loss < 0.10 are
**1,433** (prior) vs **1,900** (baseline) vs **1,800** (`shuffled_coords`, identical
spectrum, wrong geography). **Geometry discovery is worth ~25% of the descent; the other
75% is routing difficulty** — separable only because the shuffled control exists.

---

## 2. Block B — H5 / RQ4, and the two halves come apart

### 2a. Density stratification

**Definition** (the project's own, frozen in the vocabulary by `swm.cities.annotate`, not
invented here): `local_density` = count of other cities within **500 km**; `density_stratum`
= equal-size tertiles by rank. A radius-count, **not** a k-th NN distance.

| stratum | n cities | local density | median 1-NN |
|---|---|---|---|
| 0 sparse | 3,174 | 0–73 (median 42) | 40.9 km |
| 1 middle | 3,173 | 73–139 (median 100) | 25.0 km |
| 2 dense | 3,174 | 139–358 (median 204) | 22.2 km |

Triples assigned by the stratum of the **source** city. 3 seeds:

| split | stratum | adversarial acc | overall | log MAE | Spearman ρ | detour err | n adv |
|---|---|---|---|---|---|---|---|
| seenwin | 0 | 0.8194 ± 0.0056 | 0.9818 | 0.0662 | 0.9720 | 0.0983 | 2,128 |
| seenwin | 1 | 0.8175 ± 0.0043 | 0.9812 | 0.0719 | 0.9721 | 0.1185 | 2,489 |
| seenwin | 2 | **0.8413 ± 0.0025** | 0.9896 | 0.0594 | 0.9863 | 0.0885 | 1,622 |
| heldwin | 0 | **0.7809 ± 0.0050** | 0.9804 | 0.0672 | 0.9683 | 0.0987 | 1,800 |
| heldwin | 1 | 0.8119 ± 0.0022 | 0.9818 | 0.0695 | 0.9747 | 0.1132 | 2,312 |
| heldwin | 2 | **0.8525 ± 0.0079** | 0.9892 | 0.0609 | 0.9860 | 0.0923 | 1,770 |

**VERDICT: flat on trained windows, monotone on held-out ones.** seenwin strata 0 and 1 are
indistinguishable (0.2 points apart, inside one seed sd); heldwin climbs
**0.7809 → 0.8119 → 0.8525**, a **7.2-point spread at 3.6× the largest seed sd**, with
Spearman ρ and detour error tracking it, and every seed ordering the strata identically.

Against the brief's branches: **flat below the dense stratum on seenwin; a monotone gradient
with no elbow on heldwin** — there is no threshold to locate, accuracy is still rising at the
dense end. The third branch (global undertraining) is excluded on existing evidence: §13
records both 240k arms flattening at their full horizon. **Density buys generalisation to
unseen windows, not raw fit** — invisible in the seenwin column the project has always quoted.

### 2b. The §6.5 exposure analysis — built for the first time

FINDINGS §15 listed this on the **never built** list. On-path exposure accumulated over
40,000 accepted training examples via `swm.graph.on_path_exposure` (walk the Dijkstra
predecessor array; count each *intermediate* city).

| | p1 | p5 | p25 | p50 | p75 | p95 | p99 |
|---|---|---|---|---|---|---|---|
| on-path exposure | 0 | 0 | 1,136 | 5,753 | 12,388 | 21,026 | 29,346 |
| raw appearance count | 200 | 582 | 895 | 1,078 | 1,225 | 1,477 | 1,584 |

**720 of 9,521 cities (7.6%) have ZERO on-path exposure** while only **17** are never drawn —
the gap that justifies §3.4's measure over appearance count.

| bin (exposure) | cities | mean exposure | seenwin adv | heldwin adv |
|---|---|---|---|---|
| 0–1,200 | 230 | 451 | **0.8834** | **0.8586** |
| 1,200–3,400 | 230 | 2,269 | **0.8851** | **0.8683** |
| 3,400–5,700 | 230 | 4,408 | 0.8438 | 0.8456 |
| 5,700–8,400 | 230 | 6,848 | 0.8063 | 0.8114 |
| 8,400–11,200 | 230 | 9,616 | 0.8338 | 0.8209 |
| 11,200–14,100 | 230 | 12,437 | 0.8378 | 0.8430 |
| 14,100–17,800 | 230 | 15,854 | 0.8463 | 0.8307 |
| 17,800–52,000 | 230 | 22,811 | 0.8325 | **0.8051** |
| **Spearman ρ (acc ~ exposure)** | | | **−0.0446** | **−0.0607** |
| Spearman ρ (acc ~ appearance) | | | −0.0640 | −0.0924 |

**VERDICT: the exposure curve is FLAT — the brief's first branch — and its only detectable
trend is slightly NEGATIVE.** Across a **50× range** accuracy moves within a 7.9-point band
with no monotone trend. No elbow: the lowest-exposure octile, which contains all 720
zero-exposure cities, is the **best-performing bin on both splits**.

**The two halves of RQ4 disagree, and that is the finding.** Density predicts placement
strongly; route-supervision does not predict it at all. *What places a city is the company it
keeps in a window, not whether paths run through it* — consistent with the co-occurrence
account, not with a routing-gradient account.

---

## 3. Block C — the missing baselines

### 3a. Retrieval (the memorization control)

*(trained-on: 4,000,256 fresh draws from the 8,569 training centres, seed 7101;
evaluated-on: the frozen t28 exam). First-seen training observation of the same pair,
copied; uncovered pairs fall back to the global mean.*

| | seenwin | heldwin |
|---|---|---|
| **adversarial triplet accuracy** | **0.4996** | **0.5260** |
| overall | 0.9237 | 0.9245 |
| triple coverage (both pairs) | 99.62% | 99.58% |
| adversarial accuracy, **covered only** | **0.5006** | **0.5266** |

Pair coverage **99.75%** of 1,198,089 queried pairs, mean **79 observations** per pair.

**VERDICT: retrieval is at chance. Memorization does not explain the model.** The control is
not defeated by coverage — the usual failure mode — since 99.5% of adversarial triples have
both pairs seen and restricting to covered triples moves the number by **+0.001**. The
estimator had the data and could not use it.

**The baseline table at this operating point, one frozen exam:**

| estimator | seenwin adv | heldwin adv |
|---|---|---|
| graph oracle (construction check) | **1.0000** | **1.0000** |
| **model** (`t39_d64`, 3 seeds, 60k) | **0.8243 ± 0.0033** | **0.8146 ± 0.0029** |
| realisable pair-mean lookup (32 M) | 0.5107 | 0.5442 |
| **retrieval (first-seen, 4 M)** | **0.4996** | **0.5260** |
| majority ordering, T ≥ 20 | 0.4765 | 0.5062 |
| pair-MLP null (parameter-matched) | 0.5084 | 0.5398 |
| chance | 0.5000 | 0.5000 |
| haversine | 0.0000 | 0.0000 |

Retrieval sits *below* the pair-mean lookup — the expected ordering, and it sharpens the
defence: averaging a pair's observations is already at chance and copying one is no better,
because the variation is genuine subset-conditioning, not noise around a per-pair constant.
**Model margin over the best memorising strategy: +31.4 points (seen), +27.0 (held).**

### 3b. Graph oracle — already on disk, exactly 100%

| | seenwin | heldwin | required |
|---|---|---|---|
| graph oracle, adversarial | **1.000000** | **1.000000** | 1 exactly |
| graph oracle, overall | **1.000000** | **1.000000** | 1 exactly |
| haversine, adversarial | 0.000000 | 0.000000 | ~0 by construction |

**No bug; no diagnosis needed.** The eval harness and the generator agree exactly.

### 3c. §3.4 pre-training diagnostics — already on disk

Converged across four sample sizes to **6.77 billion** labelled observations:

| quantity | value |
|---|---|
| detour ratio mean | **1.2994** |
| median / p75 / p95 / p99 | 1.165 / 1.325 / 1.995 / 3.315 |
| share above 1.3× great-circle | **27.3%** |
| within-pair sd(log), ≥10 obs | **0.1609** |
| between-pair sd of means | **0.8552** |

**Per-pair label variance is NOT low and the degeneracy branch does not fire.** Within-pair
0.1609 against between-pair 0.8552 — the same pair in a different window still gets a
materially different travel distance. Measured set-blind oracle **0.5107**, at chance.

---

## 3b. Block A3 — the duplicate residual

*(trained-on: fresh draws from the 8,704 DUP training centres, V=9,671; evaluated-on: the
embedding table itself). 60,000/60,000 steps, EXIT=0, gpusrv09. 150 cities duplicated, 50 per
density tertile, twin separation **0.000000000 km**, twins inherit the parent's `global_id`.*

| pair type | cosine | Euclidean | ÷ row norm |
|---|---|---|---|
| **DUPLICATES (0 km)** | **+0.8103** | **0.2461** | **0.5789** |
| control ~10 km | +0.7940 | 0.2494 | 0.6059 |
| control ~50 km | +0.7742 | 0.2501 | 0.6403 |
| control ~200 km | +0.7300 | 0.2985 | 0.7164 |
| control ~600 km | +0.5109 | 0.4037 | 0.9852 |
| **NOISE FLOOR** (matched appearance, no shared windows) | **+0.0828** | **0.5710** | **1.3321** |

| step | dup cosine | dup Euclid | floor Euclid | dup ÷ floor | row norm |
|---|---|---|---|---|---|
| 0 | −0.0156 | 0.2266 | 0.2248 | 1.0078 | 0.1593 |
| 15,000 | +0.7386 | 0.2327 | 0.4628 | 0.5027 | 0.3374 |
| 30,000 | +0.7990 | 0.2444 | 0.5513 | 0.4432 | 0.4051 |
| **60,000** | **+0.8103** | **0.2461** | **0.5710** | **0.4310** | **0.4200** |

**duplicate − floor = −0.3249 · duplicate ÷ floor = 0.4310**

**VERDICT: the residual discriminates, and supports the CO-OCCURRENCE account.** Two tokens
denoting the identical point plateau at **43% of the noise floor** — they do not reach it —
and their separation is indistinguishable from a real pair of cities **10 km apart** (0.2461
vs 0.2494).

* **The coordinate rule is refuted.** Convergence would put the ratio near 0; it is 0.431, a
  gap of −0.325, larger than the entire 10–600 km control spread (0.154).
* **The co-occurrence structure is supported.** The twins co-occur in only **10.8%** of windows
  where either appears. Appearance counts are matched (parents 503, twins 503, vocabulary mean
  517) and co-occurrence counts match the controls (108.2 vs 110.3 / 95.0 / 102.9 / 106.5), so
  the residual is not an artifact of one twin being seen less. It is set by *which* windows each
  token landed in.

At step 0 the duplicates sit exactly at the floor. Over training the floor rises **2.5×** with
the row norms while the duplicate distance rises only **8.6%**.

*Caveat: one seed, 150 cities, 20,000-example co-occurrence tally. A3's it/s and wall-clock are
not quotable — 15.3% generation stall, flagged `voids_efficiency_claims` (§58·16).*

---

## 3c. Block A4 — the table transplant

*(trained-on: fresh draws from the 8,569 training centres; evaluated-on: the frozen t28 exam).
60,000/60,000, EXIT=0, gpusrv10, 4.5 h, stall max 0.55%. The pair-MLP null's trained table,
frozen whole (64/64 dims), transformer body trained on top.*

| subject | table | seenwin adv | heldwin adv |
|---|---|---|---|
| baseline `t39_d64` (3 seeds) | learned, free | **0.8243 ± 0.0033** | 0.8146 ± 0.0029 |
| **A4 transplant** | **pair-MLP null's, frozen** | **0.7926** | **0.7866** |
| T6-perm | shuffled T1 frame, 3/64 pinned | 0.8137 | — |
| T6-frozen | random table, 64/64 frozen | **0.6632** | — |
| the null itself | its own table and body | 0.5084 | 0.5398 |

**VERDICT: the transplant lands at 0.7926 — within 3.2 points of baseline, 12.9 above the
random-table floor.** The null's table is very nearly sufficient; the architectural gap is
largely informational. The null has a real map it cannot exploit, recovering **96.2%** of
baseline accuracy once a transformer body is put on top of it.

This refutes the strong form of the "null-reads-further" reading: the null's table is not
merely readable, it is nearly as *useful* as the model's own.

**The freeze assertion, corrected.** Not bitwise identical — max difference **8.94e−08**,
~2.5 float32 eps. Diagnosed as exactly one float32 application of the pin arithmetic
(reproduced to the digit), **already present at step 0** before any training, and bounded and
non-accumulating (0.9–1.0e−07 at all twelve snapshots). `rows_moved>50%` is 0.000 at all 580
diagnostics; row norm pinned at 0.4156 = the source table's own value. **The honest claim is
"frozen to float32 precision", not bitwise identity.**

---

## 3d. Block A1 — W = ∞

*(trained-on: fresh draws from the 8,569 training centres **with no water penalty**;
evaluated-on: the frozen t28 exam, whose labels are W=50 travel distances). 60,000/60,000,
EXIT=0, gpusrv10, 4.5 h, stall max 0.60%. No model had ever been trained on the W=∞ corpus.*

| measure | seenwin | heldwin |
|---|---|---|
| **A1, trained at W = ∞** | **0.5509** | **0.5306** |
| baseline, trained at W = 50 (3 seeds) | 0.8243 ± 0.0033 | 0.8146 ± 0.0029 |
| chance | 0.5000 | 0.5000 |
| **log MAE against haversine** | **0.1809** | **0.1739** |
| a W=50-trained arm, same measure | 0.2300 | 0.2242 |
| *haversine's own MAE against the W=50 truth* | *0.2286* | *0.2212* |

**The first row is not a failed run** — final training loss 0.01588, *lower* than the
transplant's 0.02036. It scores near chance because the exam asks about a world its corpus does
not contain.

**The haversine row is the measurement.** A W=∞-trained model sits 0.1809 from haversine where
a W=50-trained model sits 0.2300 — **21% closer to the great circle**. A real, partial collapse.
It does not reach zero; the residual is the k-NN graph's own detour, untouched by removing water.

**VERDICT on H4 pipeline integrity: the gap moves toward haversine by ~21% and does not
collapse — exactly what the restated H4 predicts, and NOT a pipeline bug.**

### A1 addendum — adversarial pool size, measured on a rebuilt W=∞ exam

The pool size cannot be read off `t62_armscore.json`: both arms are scored on the frozen t28
exam, whose adversarial subset is a property of the *exam*, not the model (`n_adversarial` is
6,239 / 5,882 for every subject by construction). Answering it needs a regenerated exam. Built
with a W=50 control, everything else frozen; only `w_km` changes.

The W=50 control reproduces the frozen exam — 6,119 adversarial vs 6,239, detour mean 1.2960
vs §46a's 1.2994 over 6.77 G observations.

| | seenwin W50 | seenwin W∞ | heldwin W50 | heldwin W∞ |
|---|---|---|---|---|
| **adversarial** | **6,119** | **5,815** | **6,135** | **5,330** |
| adversarial fraction | 5.772% | 5.495% | 5.769% | 5.021% |
| **reachable fraction** | **84.51%** | **96.41%** | **85.07%** | **96.82%** |
| labelled slots | 630,920 | 717,500 | 633,908 | 721,355 |
| detour mean | 1.2960 | 1.2887 | 1.3009 | 1.2792 |
| share detour > 1.3× | 27.51% | 24.99% | 27.09% | 24.33% |

**The pool shrinks as predicted — −304 (×0.950) seen, −805 (×0.869) held.** But the effect is
small and the large effect is elsewhere: detour mean moves only 0.6% while **reachability jumps
84.5% → 96.4%** and labelled slots rise **+13.7%**. Water's dominant effect on this corpus is
**disconnection, not detour**. That is `IMPLEMENTATION.md` §9.2, measured at V=800, now
reproduced at the selected operating point on the exam.

---

## 4. Block D (gated) — a gradient-weighted reader does NOT recover a consumed direction

*Gate satisfied: Blocks A–C complete and reporting. 3 seeds, site L1, target
`pos_vs_setmean`, 134,544 observations per arm per seed. `grad_norm_mean` = 0.1395 / 0.1123 /
0.1423, asserted non-zero.*

### 4a. What `realdir_L1` correlates with

| quantity | 3 seeds | per seed |
|---|---|---|
| projection onto the **probe's** readout subspace | **0.0034 ± 0.0025** | 0.0006 / 0.0047 / 0.0050 |
| projection onto a **random** 3-d subspace | **0.0388 ± 0.0260** | 0.0590 / 0.0095 / 0.0478 |
| gradient share ÷ random reference | **10.79 ± 3.43×** | 6.87 / 12.26 / 13.25 |
| variance share of the L1 distribution | **10.53 ± 1.28×** | 11.40 / 11.12 / 9.06 |
| probe subspace's share of source-slot gradient | **0.0067 ± 0.0032** | — |
| measured random 3-d subspace's share | **0.0302 ± 0.0090** | — |

The consumed direction is **~11× less present in the probe's readout than chance**. The
probe is not reading a weak version of the used direction; it reads a nearly orthogonal
complement.

**The motivating hypothesis is REFUTED.** The idea was that position hides in *low-variance*
directions. It does not: `realdir_L1` carries **10.5× the average variance share** and
**10.8× the average gradient share**.

### 4b. The gradient-weighted reader, and injection

| reader | test R² (3 seeds) |
|---|---|
| Task 60's L1 linear probe (variance-weighted) | **+0.4338 ± 0.0280** |
| gradient subspace, k=3 (rank-matched) | +0.0392 ± 0.0048 |
| gradient subspace, k=16 (best) | **+0.1333 ± 0.0360** |

| arm | slope (3 seeds) | whitened ‖dh‖ |
|---|---|---|
| `gradw_L1` (k=16) | **+0.0073 ± 0.0108** | 10.28 |
| `randg_L1` — matched random, equal norm | **−0.0009 ± 0.0061** | 12.92 |
| `gradw_L1_x10` | −0.0175 ± 0.1290 | 102.77 *(out of distribution)* |

A real centred L1 activation has whitened norm **10.93** — the ×1 arms are in distribution
by construction.

**VERDICT: no. Slope +0.0073 ± 0.0108, indistinguishable from zero and from its own matched
random control.** The brief's constructive branch does not open: gradient-weighting is worse
on both axes. What the block *does* establish is that **the consumed direction is not hidden
by low variance** — so least-squares misses it not through a weighting problem but because
the *target* is wrong: `pos_vs_setmean` is not what that direction carries.

*Note: a first pass on seed 0 alone gave a projection of 0.00059 (100× below chance). Seed 0
is the extreme of the three; the 3-seed figure above is the one to quote.*

---

## 5. Block E — hypothesis reconciliation

All numbers at the **selected** operating point. The §0 summary's 73.8% / 44.6% are V=2,092
figures and must not be quoted here.

| # | Statement | Status | Headline | Verdict |
|---|---|---|---|---|
| **H1** | Beats every set-blind / lookup strategy | **CONFIRMED** | **0.8243 ± 0.0033** vs lookup **0.5107** | +31.4 points over a saturated 32 M-example lookup that sits *at chance*. Supported without qualification. |
| **H2** | Training collapses the embedding onto the task's intrinsic dimension | **REJECTED as stated** | PR rises to **8.50** | A property of the configuration, not of induced spatial structure. Holds only at d16/30k. |
| **H3** | The recovered direction is causally used | **DISSOCIATED** | substitution **+1.059**; probe direction **+0.000** | *The row is causally used; the direction probes recover from it is not.* |
| **H4** | W=∞ collapses the gap; failure = pipeline bug | **REJECTED as specified; restated and passing** | `nullctl` detour ≡ **1.0**, MSE ≡ **0.00000**; graph oracle **1.000000** | Detour is **graph-induced, not barrier-induced**. Gate is `nullctl`, and it passes. A1 pending. |
| **H5** | Sparse regions are under-supervised and placed worse | **CONFIRMED (heldwin); NOT (seenwin)** | **0.7809 / 0.8119 / 0.8525** | Density buys generalisation, not fit. |
| **RQ1** | Does it solve the task beyond memorisation? | **CONFIRMED** | model **0.8243**, retrieval **0.4996** | Yes. Within-pair sd 0.1609 vs between-pair 0.8552. |
| **RQ2** | Is 3-D position linearly decodable? | **UNANSWERABLE with present instruments** | curved frame reads **+0.167 ± 0.527** (p = 0.64) | Five instruments calibrated; none separates the model from a known foil. |
| **RQ3** | Is the representation causally used? | **PARTIALLY — dissociation** | A **+1.059**; B **+0.000** | Substitution succeeds; direction displacement fails at matched norm, ×30 sweep, destination slot, LayerNorm, source-relative variant. |
| **RQ4** | Does density / coverage predict placement? | **CONFIRMED (density); REFUTED (exposure)** | **+7.2 points** density; **ρ = −0.05** exposure | The two halves disagree — see §2b. |

### 5a. Why RQ2 is unanswerable, and what would settle it

| instrument | calibration that disqualifies it | what would settle it |
|---|---|---|
| **registration** (`four_fit_one`) | Reads a provably complete **curved** frame at **+0.167 ± 0.527**, indistinguishable from isotropic noise, while reading a *linear* one at +5.71 | a reader with no fixed-subspace assumption, validated positive on NLPIN-b first |
| **coherence sweep** | Cannot separate the model (601 ± 65 km) from a known patchwork of 547 km-RMS-radius charts (T3-50 frozen 591 km; T3-20 582 vs 597 ± 84) | a ladder with chart scale as a controlled continuous parameter |
| **depth curve at L4** | Cannot separate the model from **random rows**: T6-frozen at **−0.45 σ**, and by L5 reads **+4.3 σ above** the model | choose the site where the ladder separates (L1); restrict the claim to what it bounds |
| **L1 linear probe** | Gradient share **0.0073** vs random **0.0265**; displacement slope **+0.000** over 1,019,967 observations | a gradient-sensitive reader — **Block D tested this; it fails** |
| **gradient walk** | Passes its gate but places **T1, a perfect global frame, inside 1σ** of the model at L1/L4/L5 | a foil ladder varying the *kind* of structure at constant total structure |

### 5b. H3 in full — the dissociation, stated for the first time

| intervention | outline name | slope | control |
|---|---|---|---|
| substitute city *i*'s row with *j*'s | **A — unconditional** | **+1.059 ± 0.002** (R² 0.871) | — |
| displace L1 along the probe's direction | **B — conditional** | **+0.000 ± 0.000** | random matched norm: **+0.000** |
| displace L1 along the *empirical* relocation direction | (not in outline) | **+0.183 ± 0.035** | — |

**The embedding row is causally used: replacing it relocates predictions almost exactly as
moving the city would. The direction a linear probe recovers from that same row is not used.**
Both halves come from the same table, windows and observable, so the contrast is not a power
artifact.

Three controls make the null interpretable: (1) the observable *can* see a relocation
(+1.059); (2) the site and slot *do* carry relocation (+0.183 — ~a fifth lives in that one
slot); (3) the displacement is neither too small nor out of distribution (real activation
whitened norm **10.93**, probe displacement **2.12**; ×30 → +0.006 ± 0.058 at norm 63.58;
**98.18%** survives LayerNorm's mean subtraction).

**Mechanism:** the probe's readout subspace carries **0.0073** of the source-slot gradient
against a random subspace's **0.0265** — **3.6× less than chance** — and is **orthogonal**
(cos +0.006) to the empirical relocation direction, with norms differing **26×**.

### 5c. Bearing — a framing correction, no run required

§53/§57 declared bearing unmeasurable *representationally*: model **+0.095 ± 0.034** against
a provably complete curved frame's **+0.136 ± 0.085**, Welch t = 0.773, **p = 0.50**; the
reader retains only 21% of its sensitivity on a curved manifold, and the earlier −0.041 was
a power artifact.

Separately: the model's own distance matrix reconstructs the true travel configuration at
Procrustes **0.0466 ± 0.0021** (baseline, 3 seeds, 64 windows) and **0.0300** for both 240k
arms, against a true-travel-vs-globe reference of **0.1710**, an untrained model's **0.9915**,
and the at-chance pair-MLP null's **0.1214**. *That cannot be achieved without consistent
relative bearings in the computation.*

**The honest statement: the computation carries directional structure that no validated
reader can extract from the representation — not that bearing is absent.**

### 5d. Retraction register

Tasks 43–61, grouped by what the correction did, in FINDINGS §58·8: **Group 1** representational
claims now instrument-scoped (10 entries, including "no global frame" narrowed twice, "local
charts" retired, "coherence length" withdrawn); **Group 2** nulls that survived but whose
stated reason did not (5); **Group 3** quantities right in one regime and quoted in another
(6); **Group 4** infrastructure defects that invalidated numbers (8, including `EXIT=0`
meaning nothing and a partial re-run deleting five panels); **Group 5** corrections that
*strengthened* a result (5).

**Standing rules these produced:** (1) a probe null/positive licenses nothing about form
until calibrated against a foil ladder containing a known-positive of the relevant kind;
(2) quote slopes not levels across sites of differing width, and state the widths; (3) PR and
displacement-dependent statistics compare only at a single stated displacement; (4) a linear
positive control does not license a null from a linear instrument; (5) success is read from
artifacts, never logs or exit codes.

---

## 6. Standing requirements

**grad_norm asserted non-zero at step 1,000, every arm:**

| arm | grad_norm_embed | grad_norm_body | rows moved >50% | host(s) confirming |
|---|---|---|---|---|
| A1 `winf` | 0.4494 / 0.4979 | 4.4565 / 1.3816 | 0.003 | gpusrv12, gpusrv10 |
| A3 `dup` | 1.0086 / 0.5522 / 0.5344 | 11.2306 / 2.6090 / 2.9721 | 0.007 | gpusrv12, gpusrv10, gpusrv13 |
| A4 `transplant` | 0.1085 | 1.2872 | **0.000** | gpusrv13 |

Body gradients non-zero at **every one of 580 diagnostics** in both A1 and A4's 58k-step runs.

**A4's freeze, asserted three ways:** construction (`R` orthonormal to 9.99e−16, pin
collapses to `E ← P` at max error **4.88e−15**); at launch (`64 of 64 dimensions frozen`);
in flight (`rows_moved>50% = 0.000` at all 580 diagnostics, row norm pinned at **0.4156** =
the pair-MLP table's own 0.41562).

**A2 is not pinned:** `embed_pin` null in all three configs, asserted in the scorer; 98% of
rows move >50% from their initial norm by 60k.

**Config-diff guard, per arm:** A1 **1** entry (`w_km: 50.0 → inf`); A4 **2**
(`embed_init`, `embed_pin`); A3 **7**, all downstream consequences of the single intended
vocabulary change, enumerated in FINDINGS §58·7. A3 therefore owns its own exam and its
accuracy is **not** directly comparable to baseline's.

**stage_check.py:** **no HOLLOW stage.** One pre-existing STALE flag (`t57 B pinned_seed0`,
artifact 3m50s older than `readers.py`, contents intact and complete) — diagnosed, scoped,
and irrelevant to anything Task 62 quotes.

**Gated stages, and what decided them:** t60 blockD **did not fire** (L4 does not
discriminate: T6-frozen −0.45 σ); t61 blockB **fired** (walk passed its gate, 5 of 7 sites);
**t62 blockD fired** (Blocks A–C complete and reporting).

---

## 7. One-line verdicts

| question | verdict |
|---|---|
| **H4 pipeline integrity** | **Restated and passing, now confirmed behaviourally.** The trained W=∞ arm sits **21% closer to haversine** than a W=50-trained arm (0.1809 vs 0.2300) and does not collapse to it — exactly what the restated H4 predicts. The real gates, `nullctl` (detour ≡ 1.0, MSE ≡ 0.00000) and the graph oracle (1.000000), pass exactly. |
| **Does an injected frame survive training?** | **No — and it is unrewarded, not merely unreached.** Linear R² 0.900 → 0.227 while accuracy 0.561 → 0.823, ending statistically identical to baseline. |
| **Does the duplicate residual discriminate?** | **Yes — and it supports the co-occurrence account.** Duplicates plateau at **43% of the noise floor** rather than reaching it, as far apart as two real cities 10 km apart. A coordinate rule predicts the floor; it is not reached. |
| **Where does the transplanted table land?** | **At 0.7926 — within 3.2 points of baseline, 12.9 above the random-table floor.** The null's table is nearly sufficient; the architectural gap is largely informational. |
| **H5 / RQ4** | **Density: confirmed on held-out windows (+7.2 points, monotone), flat on trained ones. Exposure: refuted — the curve is flat and slightly negative across a 50× range.** The two halves of RQ4 disagree. |
| **Does a gradient-weighted reader recover a consumed direction?** | **No.** Slope +0.0073 ± 0.0108 against a matched random control's −0.0009 ± 0.0061. But the consumed direction is *high*-variance (10.5×) and *high*-gradient (10.8×), so the low-variance hypothesis is refuted: the target is wrong, not the weighting. |
