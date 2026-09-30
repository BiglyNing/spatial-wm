# Task 59 — Coherence sweep: fit-set controls and fragmentation calibration

**Complete results.** Generated 2026-09-12 from artifacts only
(`runs/sep12/t59_A0.json`, `t59_regions.json`, `t59_gradcheck.json`,
`t59_blockAB/*_curves.jsonl`, `t59_report.json`). `check_runs.py` not consulted.

## Headline, in one line each

- **§41b's 604.5 ± 88.8 km STANDS.** Under the matched fit-set count it reads
  597.1 ± 84.2 km (`linear`), a shift of −7.4 km against a seed sd of 84.2. The other two
  readers shift −41.9 and −29.8 km, also inside one seed sd.
- **The sweep cannot distinguish a fragmented frame from no frame** below ~4,000 km chart
  scale: T3-20 frozen crosses at 582 km under `linear` vs the model's 597 ± 84, T3-50
  frozen at 591 km under `krr_rbf` vs 601 ± 65, T3-50 trained at 474–503 km under all three.
- **T3-5 was a vacuous test**: its chart partition IS the sweep's fold partition
  (1.0 charts per fold), so the published "+1.000, fragmentation refuted" measures
  blindness to fragmentation aligned with the instrument's own boundaries.
- **Training makes a fragmented frame read as MORE coherent** — the opposite sign to
  NLPIN-b, where training cost a curved frame nearly everything.
- **Scope**: this bounds the INSTRUMENT on the T3 family. It establishes nothing about
  what the trained model does.

## §55 — Task 59: fit-set controls and fragmentation calibration  [KEY RESULT · METHOD · CORRECTIONS · PRE-REGISTERED]

**Status at the time this heading was written: Block B's three training arms are running
and NO Block A or Block B number exists.** §5 of the brief requires the interpretation to
be fixed before the numbers are seen, so the branch table below is written first and is
not edited afterwards. Block A0's geometry audit was in flight and its partial output
(the first four sweep points) had been seen; nothing about a crossing point had.

### 55a · PRE-REGISTERED INTERPRETATION

| If | Then |
|---|---|
| T3 arms hold near-ceiling out to 1,546 km while the model crosses ~600 km | Fragmentation **at those scales** is ruled out as an explanation for the decay. The sweep is confirmed insensitive to that family and §41b stands. |
| Any T3 arm crosses near 600 km | The sweep **cannot distinguish a fragmented frame from no frame**. Every claim resting on the crossing point is rescoped, and this enters §13 as a new row, not as a footnote. |
| The crossing point moves materially under the matched control | §41b's **604.5 ± 88.8 km** is **withdrawn** and replaced by the controlled figure. |
| T3-5 and T3-50 disagree | Report **fragment-scale dependence as a calibration curve**, not a single verdict, and state the scale at which the instrument stops discriminating. |

**What a negative result here would and would not license.** T3 is ONE specific and
unusually clean fragmentation: coherent regions, hard boundaries, exactly one rigid
rotation each, and within a region the map is *exactly* linear (measured: per-region
linear reader R² = 1.000000 at every k, including k=50's smallest 22-city chart). A T3
arm that fails to cross therefore bounds **that family only**. It does not establish what
the trained model does, and it must not be written as if it does. The model's own
fragments, if it has any, need not be coherent, need not have hard boundaries, and need
not be rigid motions of the truth.

### 55b · A0 — WHAT VARIES ACROSS THE SPACING SWEEP  [MEASURED]

`scripts/t59_blockA0.py`, reproducing `task46_a2_coherence.sweep_point`'s fold
construction exactly (same `folds_at` clamp, same rng 4242, same `MAX_FOLDS=6` pick, same
≥40-city region filter, same `len(fit)≥20 / len(ev)≥2` fold filter). Subjects
`t39_d64_transformer_seed{0,1,2}`, region file `t43_region.npz`@`da1ccf45741825eb`,
V=9,521. Artifact `runs/sep12/t59_A0.json`. 85.1 s.

The sweep's own ladder reproduces: **30.7 / 211.8 / 401.8 / 810.4 / 1,545.6 km** against
the requested 31 / ~200 / ~402 / ~810 / ~1,546.

| design | k | nearest-fit km | N_fit | N_eval | hull km² | 500 km occ | train R² | test R² |
|---|---|---|---|---|---|---|---|---|
| city_random | 5 | 30.7 | 1,523.4 | 380.8 | 4.684e7 | 0.967 | 0.7711 | +0.7480 |
| city_blocked | 1100 | 57.9 | 2,063.4 | 3.7 | 5.443e7 | 1.000 | 0.7702 | +0.5638 |
| city_blocked | 450 | 71.6 | 2,033.3 | 5.5 | 5.010e7 | 0.999 | 0.7698 | +0.6012 |
| city_blocked | 175 | 111.8 | 1,996.9 | 10.9 | 5.065e7 | 0.998 | 0.7697 | +0.3781 |
| city_blocked | 100 | 145.0 | 1,919.7 | 21.5 | 4.959e7 | 0.995 | 0.7694 | +0.5931 |
| city_blocked | 52 | 211.8 | 1,873.6 | 30.6 | 4.867e7 | 0.992 | 0.7695 | +0.4514 |
| city_blocked | 15 | 401.8 | 1,779.9 | 124.3 | 4.602e7 | 0.951 | 0.7715 | +0.3189 |
| city_blocked | 5 | 810.4 | 1,523.4 | 380.8 | 4.058e7 | 0.821 | 0.8001 | −0.1946 |
| city_blocked | 2 | 1,545.6 | 952.1 | 952.1 | 2.178e7 | 0.525 | 0.8677 | −1.2549 |

**Plainly, which quantities vary and by how much.** Across the swept range:

| quantity | min → max | factor |
|---|---|---|
| nearest-fit distance (the intended axis) | 30.7 → 1,545.6 km | ×50.4 |
| **N_fit** | 952 → 2,063 | **×2.17** |
| N_eval | 3.7 → 952.1 | ×256.3 |
| fit-set convex hull area | 2.178e7 → 5.443e7 km² | ×2.50 |
| 500 km grid occupancy over populated land | 0.525 → 1.000 | ×1.90 |
| train R² | 0.7694 → 0.8677 | ×1.13 (rises) |

**N_fit is NOT constant, so the premise of the coverage-only reading fails.** Per region
the shrinkage is the same factor, not a pooling artefact — r0 3,886→1,946, r1 2,455→1,230,
r2 828→416, r3 1,081→542, r4 1,253→628, i.e. almost exactly ×2 in every region, because
the largest-block point (k=2) holds out half of each region by construction.

**Train R² rises rather than falls** (0.7694 → 0.8677) as spacing grows. Every cell is
well inside range, so no cell in this sweep is void under §13's rule; and the test decay
is therefore not a failure of the fit. It also means the shrinking fit set is *easier* to
fit, which is the opposite of the naive "less data hurts" story and is why the count
control has to be run rather than argued about.

### 55c · THE CONTROL CHOSEN, AND WHY ONLY ONE  [DECISION]

**Chosen: match COUNT.** Every fit set is subsampled to the smallest configuration's
N_fit, computed PER REGION (r0 1,946 / r1 1,230 / r2 416 / r3 542 / r4 628), 5 draws per
spacing. Rationale, in the order that decided it:

1. **Count is what the decision rule points at.** The brief's rule was: if N_fit is
   already constant, match coverage instead. It is not constant — it moves ×2.17, and by
   a near-identical factor inside every region. The "less data" confound is live and is
   the one the control must kill.
2. **Coverage is not independently controllable against this axis — it is the axis.**
   Median nearest-fitted distance and 500 km grid occupancy are two measurements of the
   same hole. If occupancy over populated land were ~1.0, every eval city would sit in a
   500 km cell containing a fitted city and the nearest-fit distance could not exceed
   ~500 km. The observed pair (occ 0.525, nf 1,546 km) is forced. So "hold coverage fixed
   while sweeping spacing to 1,546 km" has no admissible construction, and running it as
   a second arm would produce a fit set that is not at the spacing it claims.
3. Count is separable in exactly the way coverage is not: 952 cities can be scattered
   (small nearest-fit) or a contiguous half-region (large nearest-fit). Holding it fixed
   therefore isolates the spacing axis rather than collapsing it.

Coverage is **reported as an uncontrolled residual** at every spacing rather than
matched, and any conclusion that turns on it is stated as such. This is the "name the
choice and the reason" the brief asks for; both controls were NOT run.

### 55d · BLOCK B ARMS — inventory, construction, and the gradient assertion  [METHOD]

**Inventory first, as the brief asks: NO trained T3 arm existed.** T3 has only ever been
scored as a frozen table (§45 Stage 0, §48 `t48_score`, §53 Block D, §58). The trained
pinned arms on disk are `t46sp` (linear), `t56_NLPINa` and `t57_NLPINb` (×3 seeds each).
So all three T3-k arms are new and none could be reused.

**Regions.** `task43_crossregion.Frame.region_labels` is already parameterised by k —
`KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(xyz)` — so **T3-20 and
T3-50 required no change to any builder**, only a different region array.
`scripts/t59_mkregions.py` makes that call and asserts that k=5 reproduces
`t43_region.npz`@`da1ccf45741825eb` **bit-for-bit**, which is what licenses "identical
code path". Artifact `runs/sep12/t59_regions.json`.

| k | min | median | max | regions < 40 cities | region file sha |
|---|---|---|---|---|---|
| 5 | 831 | 1,256.0 | 3,892 | 0 | `da1ccf45741825eb` (the frozen file) |
| 20 | 62 | 405.0 | 1,275 | 0 | `4d79239b2cc51ae9` |
| 50 | 22 | 190.5 | 429 | 1 | `83a81bbfe3a7eb53` |

**k=50 was kept, and the "too small to fit a rotation stably" test is answered
empirically rather than by a rule of thumb.** The per-region rotation in
`frames.table_charts` is **drawn, not fitted** (`_random_rotation(rot)`), so cluster size
cannot destabilise the construction itself. What could fail is reading it back, and that
is measured: the **per-region linear reader recovers every chart at R² = 1.000000 at every
k, including k=50's smallest 22-city chart**. One of fifty regions falls below the
40-city floor that `transfer_blocked`/`frames.diagonal` use, covering 22 of 9,521 cities
(0.23%). No substitution was needed.

**Construction.** `scripts/t59_t3pin.py`, exactly ONE change from `task46_pin.build`
(§42's `subspace_pinned`), the same one-change discipline `t56_nlpin.build` follows:
`S = normalise(X @ R.T)` becomes `S = normalise(table_charts(X, R, region))`, with
`table_charts` **unmodified** and called at `SYN_SEED=7`, the same call
`t58_common.get_table("T3_charts")` makes. T3's per-region rotation acts in the 3-D
coordinate space *before* the lift through R, so the frame still lies in **span(R), a
fixed 3-D subspace** — the pin is the global (64,3) basis, ndim 2, §42's exactly. T3 is a
**fragmented** frame, not a curved one, which is what makes it the right foil for NLPIN-b.

| arm | row-norm RMS | signal frac | frame resid | span(R) resid | global linear R² | per-region linear R² (min) |
|---|---|---|---|---|---|---|
| T3-5 | 0.15986 | 0.9000 | 3.16e−16 | 2.80e−16 | +0.4622 | 1.000000 |
| T3-20 | 0.15986 | 0.9000 | 3.14e−16 | 2.91e−16 | +0.0691 | 1.000000 |
| T3-50 | 0.15986 | 0.9000 | 3.16e−16 | 2.87e−16 | +0.1124 | 1.000000 |

**The builder diff, as required.** No diff to `frames.table_charts` and none to
`Frame.region_labels`. The only new code is the arm builder (`t59_t3pin.py`, derived from
`task46_pin.py`) and the region maker. `scripts/t59_t3pin_run.sh` differs from
`t57_nlpinb_run.sh` in comments, the `k`-vs-`tag` argument name and the log directory
only — **the `train_fresh.py` invocation is byte-identical**.

**One guard fired and is recorded because it worked.** The first launch set
`WORKERS=12` to fit three arms on a 40-core host. `train_fresh.py` refused: that makes
**three** real config-diff entries against the baseline where at most 2 are allowed, and
worker count is not a free knob — the example stream is generated per worker. The arms
were moved to the 80-core host at the baseline's `WORKERS=20` instead, giving the required
2-entry diff (`model.embed_init`, `model.embed_pin`). This is the §13 "not the ablation it
claims to be" check doing its job.

**THE §13 GRADIENT ASSERTION — PASSED, read from `history.json`, not from a log.**
`scripts/t59_gradcheck.py`, artifact `runs/sep12/t59_gradcheck.json`:

| arm | grad_norm @ step 100 | grad_norm min | grad_norm_embed min | train loss |
|---|---|---|---|---|
| T3-5 | **6.3230** | 0.5857 | **0.39751** | 1.3533 → 0.0588 |
| T3-20 | **0.6952** | 0.4431 | **0.15581** | 1.3541 → 0.0555 |
| T3-50 | **0.7468** | 0.4326 | **0.11528** | 1.3619 → 0.0570 |

Non-zero at step 100 on every arm, and the **embedding** gradient is non-zero at every
diagnostic step, so the pinned table is receiving gradient in its free complement rather
than being silently frozen whole. `ALL_PASS = True`.

### 55e · T3-5 IS DEGENERATE AS A FRAGMENTATION TEST — the charts ARE the folds  [CORRECTIONS · KEY RESULT]

Measured before any T3-5 number is interpreted, because it changes what every previous
T3 result meant.

| k | charts per scoring fold (median) | chart diameter km (median) | chart RMS radius km |
|---|---|---|---|
| 5 | **1.0** | 8,616 | 2,133 |
| 20 | 4.0 | 4,022 | 1,004 |
| 50 | 10.0 | 2,218 | 547 |

**T3-5's chart partition is `t43_region.npz` — the SAME partition the coherence sweep
holds its folds out of.** The median number of charts falling inside one scoring region
is exactly **1.0**. So inside every fold T3-5 is a *single rigid rotation of the truth*,
which a linear reader inverts exactly, and the sweep reads **R² = 1.0000 at all nine
spacings with train R² = 1.0000** (T3-5 and the pure `T3_charts` table alike).

**This retracts the standing reading of T3, not its arithmetic.** §13 carries "T3 — an
independent random rigid rotation of true coordinates per region, i.e. literal local
charts — reads +1.000 under the blocked split, indistinguishable from T1", and §41b's
ladder uses T3 as the calibration point for "a fragmented frame is still read as
coherent". The +1.000 is correct and reproduces here. What it measures is **not** that
this instrument is blind to fragmentation; it is that the instrument is blind to
fragmentation **whose boundaries coincide with its own fold boundaries** — a condition
that holds for T3-5 by construction and for nothing the model is likely to do. Five
regions was not merely an arbitrary choice; it was *the same five* as the scoring
partition, which is the one choice that makes the test vacuous.

### 55f · Block A — THE INSTRUMENT REPRODUCES BEFORE IT IS TRUSTED  [METHOD · CONFIRMATION]

`scripts/t59_blockAB.py --draws 1 --no-match` is the §41b/§53-Block-D protocol with the
control switched off. Run on the three baseline seeds, it must return the published
numbers or nothing downstream means anything:

| reader | seed0 | seed1 | seed2 | mean ± seed sd | published |
|---|---|---|---|---|---|
| `linear` | 510.8 | 687.3 | 615.4 | **604.5 ± 88.8** | 604.5 ± 88.8 (§41b) |
| `krr_rbf` | 593.0 | 611.3 | 723.1 | **642.4 ± 70.4** | 642.4 ± 70.4 (§54d) |
| `mlp_reg` | 675.5 | 657.2 | 760.9 | **697.8 ± 55.4** | 697.8 ± 55.4 (§54d) |

Exact on all three readers and all nine per-seed values. So "the crossing moved under the
control" is a within-path comparison here, not a comparison against a different script.

**One artifact-hygiene note, recorded because it nearly produced a wrong answer.**
`runs/sep09/t57_blockD/cells_model_seed*_curves.jsonl` holds `linear` crossings of
488.6 / 688.7 / 599.3 (mean 592.2), which do NOT match §41b. Those are the SUPERSEDED
pre-fix cells (`alpha=100.0`); the authoritative ones are the `linfix_*` shards
(`alpha=74.057`), which give 510.8 / 687.3 / 615.4 exactly. Both live in the same
directory under near-identical names and `stage_check.py` registers them as two separate
stages. Anyone re-deriving §41b from that directory must read `linfix_`, not `cells_`.

### 55g · Block A — THE CROSSING POINT UNDER THE MATCHED COUNT CONTROL  [KEY RESULT]

`scripts/t59_blockAB.py`, count matched per region to the smallest fit block that region
attains anywhere in the sweep (targets r0 1,491 / r1 1,113 / r2 289 / r3 407 / r4 411),
5 independent subsamples per spacing, city bootstrap 300×. Artifacts
`runs/sep12/t59_blockAB/*_curves.jsonl`, assembled in `runs/sep12/t59_report.json`.

**The control does what it claims.** Pooled N_fit across the nine spacings goes from
952 → 2,063 (**×2.17**) uncontrolled to 742 → 807 (**×1.087**) controlled. The residual
8.7% is regional *composition*, not imperfect matching: per fold the count is exactly the
region's target (`N_fit_min` = 289 at every point, region 2's target), but the tiny
regions drop folds at the finest spacings when `len(ev) < 2`, which reweights the pooled
mean. Draw-to-draw spread in R² is 0.003–0.06 at every point except the 1,546 km extreme
(0.20), so the subsample is not a material source of noise.

| reader | unmatched (3-seed mean) | **matched** | shift | one seed sd | published |
|---|---|---|---|---|---|
| `linear` | 604.5 ± 88.8 | **597.1 ± 84.2** | −7.4 km | 84.2 | 604.5 ± 88.8 |
| `krr_rbf` | 642.4 ± 70.4 | **600.6 ± 64.5** | −41.9 km | 64.5 | 642.4 ± 70.4 |
| `mlp_reg` | 697.8 ± 55.4 | **668.1 ± 77.9** | −29.8 km | 77.9 | 697.8 ± 55.4 |

**§41b's 604.5 ± 88.8 km STANDS.** Every shift is well inside one seed sd under its own
reader, and all three move in the same direction and by a similar small amount. The
fit-set-size confound A0 found is **real but not load-bearing**: removing it costs the
crossing point 7–42 km against a seed sd of 65–84. Reader invariance also survives the
control — 597 / 601 / 668 against the published 605 / 642 / 698.

### 55h · Block B — THE FRAGMENTATION CALIBRATION CURVE  [KEY RESULT]

All numbers matched-count. `init` = the arm's own frozen `E_init`; `trained` = the same
arm after 60k steps with the frame pinned throughout (§55d's gradient assertion passed).

| subject | charts/fold | `linear` | `krr_rbf` | `mlp_reg` | train R² median |
|---|---|---|---|---|---|
| **T1** — one global frame | — | none | none | none | 1.000 / 1.000 / 0.997 |
| T3-5 frozen | 1.0 | none | none | none | 1.000 / 1.000 / 0.999 |
| T3-5 trained | 1.0 | none | none | none | 1.000 / 1.000 / 0.994 |
| T3-20 frozen | 4.0 | **582 [570–597]** | 940 [936–944] | 896 [891–901] | 0.785 / 0.999 / 0.973 |
| T3-20 trained | 4.0 | 828 [819–837] | 966 [957–972] | 930 [922–936] | 0.963 / 1.000 / 0.986 |
| T3-50 frozen | 10.0 | *66 — VOID* | **591 [585–598]** | 464 [459–467] | 0.759 / 0.998 / 0.933 |
| T3-50 trained | 10.0 | **502 [487–510]** | **474 [464–480]** | **503 [493–512]** | 0.951 / 1.000 / 0.982 |
| **T6** — random rows | — | *none — VOID* | *none — VOID* | *none — VOID* | 0.014 / 0.158 / 0.126 |
| NLPIN-b trained | — | 952 [942–963] | 1014 [1005–1022] | 911 [902–921] | 0.961 / 1.000 / 0.988 |
| pair-MLP null | — | 862 [857–868] | 583 [574–593] | 839 [829–847] | 0.908 / 0.989 / 0.972 |
| **model, 3 seeds** | — | **597 ± 84** | **601 ± 65** | **668 ± 78** | 0.87 / 0.99 / 0.97 |

**The instrument does NOT separate a fragmented frame from the model.** Three cells land
on the model's crossing with a valid train fit: T3-20 frozen at **582 km** under `linear`
against the model's **597 ± 84**; T3-50 frozen at **591 km** under `krr_rbf` against
**601 ± 65**; T3-50 trained at **474–503 km** under all three against **597 / 601 / 668**.
None of those differences is resolvable against the seed sd.

**Where the instrument stops discriminating, stated as the brief asks.** The discriminating
window is narrow and sits between 1 and 4 charts per scoring fold, i.e. between chart
diameters of ~8,600 km and ~4,000 km. At 1 chart/fold the test is vacuous (§55e). At
4 charts/fold the frozen frame is already indistinguishable from the model under the
linear reader. At 10 charts/fold (~2,200 km charts) the trained arm is indistinguishable
under **all three** readers. Beyond that the linear reader cannot fit its own training
data (T3-50 frozen, train R² median 0.288, min 0.078 — VOID), so the instrument returns
nothing rather than something wrong.

**Void cells, and which are real.** `T6_random` under all three readers (train R²
0.014–0.158) — that IS the floor's definition, not a defect, and its "none
(below_floor)" carries no coherence information. `T3k50_init|linear` (train R² median
0.288) — a genuine systematic failure, so its 66 km is **withdrawn, not reported as a
short coherence length**. `T3_charts|mlp_reg` is flagged on a **single** non-converged
fold (min −0.170) against a median train R² of 0.990–0.997; the flag is honest but the
cell is not systematically broken, and it is the only one of T3-5's nine cells that
crosses at all.

### 55i · The frozen/trained delta, and it runs OPPOSITE to NLPIN-b's  [KEY RESULT]

| arm | reader | frozen → trained crossing | ΔR² at 402 km |
|---|---|---|---|
| T3-5 | `linear` / `krr_rbf` / `mlp_reg` | none → none | −0.000 / −0.037 / −0.051 |
| T3-20 | `linear` | 582 → **828** (+246 km) | **+0.245** |
| T3-20 | `krr_rbf` / `mlp_reg` | 940 → 966 / 896 → 930 | −0.129 / −0.148 |
| T3-50 | `linear` | 66 (void) → **502** | **+0.500** |
| T3-50 | `krr_rbf` | 591 → 474 (−117 km) | −0.380 |
| T3-50 | `mlp_reg` | 464 → 503 (+39 km) | +0.005 |

**Training makes a fragmented frame read as MORE coherent, not less — under the linear
reader, dramatically so.** T3-50's linear crossing goes from an unfittable 66 km to a
valid 502 km, and T3-20's from 582 to 828 km. The mechanism is available from the
construction: the pin freezes only 3 of 64 dimensions, and the trained free complement
carries the model's own globally-organised content, which a linear reader can lean on
where the fragmented frame alone defeats it.

**This is the opposite sign to §53/§54c**, where training cost a *curved* frame its
entire readable structure (NLPIN-b's trained arm fell to ~72–76% of the pinned arm's R²
and acquired a finite crossing where the frozen table had none). So the frozen/trained
delta is **not a single effect with one sign**: training masks fragmentation and exposes
curvature. Any argument that treats "frozen vs trained" as one correction is wrong.

**One number of §54d's moves materially under the control, and it strengthens §54d.**
NLPIN-b trained, `krr_rbf`: **731 km uncontrolled → 1,014 km controlled** (+283 km),
while its `linear` and `mlp_reg` barely move (942→952, 935→911). §54d reads "under
`krr_rbf` a provably complete curved frame crosses at 731 km against the model's
642 ± 70 — inside one seed sd" and concludes the discrimination is weak. Under the count
control that comparison becomes **1,014 against 601 ± 65**, which is NOT inside one seed
sd. §54d's conclusion that the sweep discriminates weakly **at that cell** is therefore
an artifact of the uncontrolled fit set and is withdrawn; the rest of §54d stands.

### 55j · WHICH PRE-REGISTERED BRANCH FIRED  [PRE-REGISTERED · VERDICT]

Against §55a, written before any Block A/B number existed.

**Branch 1 — "T3 arms hold near-ceiling to 1,546 km while the model crosses ~600" —
DID NOT FIRE.** Only T3-5 holds, and §55e shows T3-5 cannot test the hypothesis because
its charts *are* the scoring folds. Every non-degenerate T3 arm crosses.

**Branch 2 — "any T3 arm crosses near 600 km" — FIRED.** T3-20 frozen crosses at
**582 km** under `linear` against the model's **597 ± 84**, with a valid train fit
(median 0.785). T3-50 frozen crosses at **591 km** under `krr_rbf` against **601 ± 65**
(train R² 0.998). T3-50 trained crosses at **474–503 km** under all three readers.
**The coherence sweep cannot distinguish a fragmented frame from no frame** at chart
scales of ~4,000 km and below. This is a §13 row, not a footnote, and is entered there.

**Branch 3 — "the crossing point moves materially under the matched control" — DID NOT
FIRE.** Shifts of −7.4 / −41.9 / −29.8 km against seed sds of 84.2 / 64.5 / 77.9.
**§41b's 604.5 ± 88.8 km is NOT withdrawn.**

**Branch 4 — "T3-5 and T3-50 disagree" — FIRED.** They disagree maximally: T3-5 never
crosses under any reader, T3-50 trained crosses at 474–503 km under all three. Reported
above as a calibration curve over chart scale (§55h), with the non-discriminating window
named, rather than as a single verdict.

**THE SCOPE LIMIT, restated as the brief requires.** T3 is one specific and unusually
clean fragmentation — coherent regions, hard boundaries, exactly one rigid rotation each,
and *exactly* linear within a region (per-region reader R² = 1.000000 at every k). What
Task 59 establishes is a bound on **this instrument**: the sweep's crossing point does not
separate that family from the model once the fragments are smaller than the scoring folds.
It establishes **nothing about what the trained model actually does**, and must not be
written as if it does. The model's fragments, if it has any, need not be coherent, need
not have hard boundaries, and need not be rigid motions of the truth. A negative result
about T3 bounds T3.

**What survives, and what it is now worth.** §41b's number stands as a *measurement*, and
it is reproducible to the decimal across three readers and two code paths. What it cannot
be used for is the inference it has been carrying: "the model has no global frame beyond
~600 km" does not follow, because a frame that is globally complete but fragmented at
4,000 km reads the same. That inference was already narrowed by §50, §54e and §13's
fixed-subspace row; this closes the remaining gap by exhibiting the confound rather than
arguing about it.

### 55k · Infrastructure, provenance and the standing requirements  [INFRASTRUCTURE]

**(trained-on, evaluated-on) on every cell.** Carried in each curve's `provenance` block:
`trained_on` = the t28 shared corpus for the model, pair-MLP, NLPIN-b and T3-k trained
arms, `none` for T1 / T6 / T3-k frozen / T3_charts; `evaluated_on` = held-out blocks of
the `t43_region.npz` k=5 partition. Every cell also carries `region_sha`, `split_rng`,
`d_embed`, `km_per_unit`, `V`, the reader, the protocol and the `count_targets` used.

**Training.** 3 arms × 60k steps on gpusrv10 (80 cores, 4 GPUs), one GPU each, 20 workers
each at the baseline's value. Launched 02:30:18; `ckpt_final.pt` mtimes **07:05:53 /
07:03:49 / 07:07:28**, i.e. 4.53–4.59 h of wall clock after launch and freshly written,
not reused (§45 A7). `exit_code` 0 and `complete: True` on all three manifests. Generator
stall 0.59% / 0.78% / 0.60% — the 80-core host was the right call; the rejected 40-core
plan would have put 63 processes on 40 cores.

**Scoring.** 17 jobs × (9 spacings × 3 readers × 5 draws) across gpusrv01/02/05/06/07/12/09
at `OMP_NUM_THREADS=6`, two per host. The three trained arms were dispatched by
`scripts/t59_watch_trained.sh`, a `setsid`-detached poll loop written **because** of §13's
"a gated analysis stage runs once its gate passes — it does not, and nothing noticed".
It fired at 07:07, scored all three arms, and regenerated the gradcheck, the report and
`stage_check` at 07:36 — hours after the session that launched it had gone quiet. §48's
failure mode did not recur.

**Completeness, asserted not assumed.** `t59_report.json` carries `complete: true` and
`missing_cells: []` over **42 of 42** (subject, reader) curves. This check lives in the
report rather than in `stage_check.py` on purpose: `stage()` verifies that a shard EXISTS
and is current, and each job appends its first reader's curve long before the other two
land, so the stage reads OK on a third-finished file. Existence is not completeness.

**Gated stages all fired.** `stage_check.py` reads **OK** on all seven Task 59 stages
(`t59 regions`, `t59 pin tables`, `t59 A0 audit`, `t59 AB frozen`, `t59 AB trained`,
`t59 gradcheck`, `t59 report`). No HOLLOW. The one non-OK stage in the whole checker is
`t57 B pinned_seed0` (STALE), which predates this task and is untouched by it.

**Workers and memory.** Start: gpusrv11 40 cores / 503 GB (4 GB used), gpusrv10 idle.
Peak: gpusrv10 68 processes at load 63/80 and 36 GB/250 GB; the five scoring hosts at
load ~3/20 and 1–4 GB each. End: **zero** Task 59 processes on all nine hosts (verified
with `ps -u ... | grep`, not `pgrep -f`, which self-matches the probing command and
reported a spurious 2 everywhere), all four gpusrv10 GPUs at 0 MiB, load ≤0.16
everywhere. No orphans to kill.

**Results read from artifacts only** — `runs/sep12/t59_A0.json`,
`runs/sep12/t59_regions.json`, `runs/sep12/t59_gradcheck.json`,
`runs/sep12/t59_blockAB/*_curves.jsonl`, `runs/sep12/t59_report.json`. `check_runs.py`
was not consulted; per-arm progress during the run was read from `history.json`, and the
final numbers exclusively from the curve shards.

**Schemas.** `t59.ab.cell.v1`, `t59.ab.curve.v1`, `t59.grad.v1`, `t59.report.v1`, plus
the A0 and regions artifacts, all registered in `scripts/stage_check.py` with
`require_keys`.

**New code.** `scripts/t59_mkregions.py`, `t59_t3pin.py`, `t59_t3pin_run.sh`,
`t59_launch_all.sh`, `t59_blockA0.py`, `t59_blockAB.py`, `t59_launch_AB.sh`,
`t59_watch_trained.sh`, `t59_gradcheck.py`, `t59_report.py`; `stage_check.py` extended.
No change to `swm/frames.py`, `swm/readers.py`, `swm/probes.py`,
`task46_a2_coherence.py` or `task43_crossregion.py` — the sweep protocol and the T3
construction are imported, not re-specified.


---

## Full grid — test R² per spacing (matched count control, mean of 5 draws)

Spacings are median nearest-fitted distance in km. `x` marks a VOID cell (train fit failed).

| subject | reader | 31 | 58 | 72 | 112 | 145 | 212 | 402 | 810 | 1546 | train R² med | crossing km [CI95] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| T1 (ceiling) | `linear` | +1.000 | +1.000 | +1.000 | +1.000 | +1.000 | +1.000 | +1.000 | +1.000 | +1.000 | 1.000 | none (above range) |
| T1 (ceiling) | `krr_rbf` | +1.000 | +1.000 | +1.000 | +1.000 | +1.000 | +1.000 | +0.998 | +0.980 | +0.257 | 1.000 | none (above range) |
| T1 (ceiling) | `mlp_reg` | +0.996 | +0.995 | +0.993 | +0.993 | +0.993 | +0.985 | +0.965 | +0.900 | +0.680 | 0.997 | none (above range) |
| T3_charts (pure k=5) | `linear` | +1.000 | +1.000 | +1.000 | +1.000 | +1.000 | +1.000 | +1.000 | +1.000 | +1.000 | 1.000 | none (above range) |
| T3_charts (pure k=5) | `krr_rbf` | +1.000 | +1.000 | +1.000 | +1.000 | +1.000 | +1.000 | +0.998 | +0.978 | +0.303 | 1.000 | none (above range) |
| T3_charts (pure k=5) | `mlp_reg` | +0.995 | +0.987 | +0.993 | +0.991 | +0.992 | +0.980 | +0.968 | +0.894 | -0.692 | 0.996 | x 1166.1 [1150–1192] |
| T3-5 frozen | `linear` | +1.000 | +1.000 | +1.000 | +1.000 | +1.000 | +1.000 | +1.000 | +1.000 | +1.000 | 1.000 | none (above range) |
| T3-5 frozen | `krr_rbf` | +0.998 | +0.997 | +0.997 | +0.997 | +0.997 | +0.997 | +0.996 | +0.986 | +0.891 | 1.000 | none (above range) |
| T3-5 frozen | `mlp_reg` | +0.997 | +0.996 | +0.994 | +0.994 | +0.997 | +0.995 | +0.981 | +0.949 | +0.647 | 0.999 | none (above range) |
| T3-5 trained | `linear` | +1.000 | +1.000 | +1.000 | +1.000 | +1.000 | +1.000 | +1.000 | +1.000 | +1.000 | 1.000 | none (above range) |
| T3-5 trained | `krr_rbf` | +0.993 | +0.994 | +0.997 | +0.984 | +0.993 | +0.983 | +0.959 | +0.909 | +0.685 | 1.000 | none (above range) |
| T3-5 trained | `mlp_reg` | +0.985 | +0.959 | +0.976 | +0.966 | +0.974 | +0.944 | +0.930 | +0.804 | +0.014 | 0.994 | none (above range) |
| T3-20 frozen | `linear` | +0.650 | +0.681 | +0.557 | +0.684 | +0.566 | +0.550 | +0.373 | -0.333 | -2.637 | 0.690 | 582.0 [570–597] |
| T3-20 frozen | `krr_rbf` | +0.958 | +0.964 | +0.953 | +0.957 | +0.973 | +0.952 | +0.931 | +0.519 | -1.739 | 0.999 | 940.1 [936–944] |
| T3-20 frozen | `mlp_reg` | +0.953 | +0.948 | +0.914 | +0.939 | +0.951 | +0.890 | +0.871 | +0.271 | -1.468 | 0.967 | 896.2 [891–901] |
| T3-20 trained | `linear` | +0.886 | +0.852 | +0.839 | +0.870 | +0.830 | +0.772 | +0.617 | +0.070 | -1.999 | 0.937 | 828.2 [819–837] |
| T3-20 trained | `krr_rbf` | +0.983 | +0.987 | +0.983 | +0.933 | +0.980 | +0.938 | +0.801 | +0.401 | -1.072 | 1.000 | 966.2 [957–972] |
| T3-20 trained | `mlp_reg` | +0.969 | +0.970 | +0.962 | +0.914 | +0.961 | +0.901 | +0.723 | +0.234 | -0.860 | 0.986 | 930.3 [922–936] |
| T3-50 frozen | `linear` | +0.271 | +0.248 | -0.133 | -0.010 | +0.107 | -0.076 | -0.227 | -1.683 | -2.168 | 0.299 | x 66.5 [62–74] |
| T3-50 frozen | `krr_rbf` | +0.937 | +0.935 | +0.935 | +0.919 | +0.893 | +0.883 | +0.644 | -0.529 | -1.517 | 0.997 | 590.6 [585–598] |
| T3-50 frozen | `mlp_reg` | +0.859 | +0.812 | +0.862 | +0.851 | +0.752 | +0.788 | +0.335 | -1.310 | -1.944 | 0.926 | 463.5 [459–467] |
| T3-50 trained | `linear` | +0.852 | +0.744 | +0.714 | +0.625 | +0.785 | +0.636 | +0.272 | -0.585 | -1.557 | 0.879 | 502.2 [487–510] |
| T3-50 trained | `krr_rbf` | +0.963 | +0.967 | +0.970 | +0.862 | +0.881 | +0.847 | +0.264 | -0.864 | -1.646 | 1.000 | 473.5 [464–480] |
| T3-50 trained | `mlp_reg` | +0.938 | +0.937 | +0.934 | +0.832 | +0.869 | +0.840 | +0.340 | -0.722 | -1.510 | 0.973 | 503.0 [493–512] |
| T6 (floor) | `linear` | -0.003 | -0.202 | -0.434 | -0.155 | -0.115 | -0.242 | -0.275 | -0.499 | -1.630 | 0.012 | x none (below floor) |
| T6 (floor) | `krr_rbf` | -0.048 | -0.237 | -0.510 | -0.156 | -0.170 | -0.326 | -0.288 | -0.536 | -1.618 | 0.154 | x none (below floor) |
| T6 (floor) | `mlp_reg` | -0.035 | -0.295 | -0.581 | -0.174 | -0.179 | -0.286 | -0.275 | -0.552 | -1.603 | 0.100 | x none (below floor) |
| NLPIN-b trained | `linear` | +0.928 | +0.843 | +0.914 | +0.726 | +0.846 | +0.813 | +0.693 | +0.253 | -0.761 | 0.942 | 952.3 [942–963] |
| NLPIN-b trained | `krr_rbf` | +0.968 | +0.983 | +0.986 | +0.944 | +0.961 | +0.916 | +0.746 | +0.430 | -0.807 | 1.000 | 1014.3 [1005–1022] |
| NLPIN-b trained | `mlp_reg` | +0.956 | +0.957 | +0.974 | +0.918 | +0.938 | +0.857 | +0.730 | +0.194 | -0.877 | 0.986 | 910.9 [902–921] |
| pair-MLP null | `linear` | +0.871 | +0.806 | +0.756 | +0.430 | +0.763 | +0.715 | +0.597 | +0.145 | -1.384 | 0.885 | 861.6 [857–868] |
| pair-MLP null | `krr_rbf` | +0.933 | +0.884 | +0.926 | +0.800 | +0.901 | +0.842 | +0.627 | -0.557 | -1.943 | 0.988 | 582.6 [574–593] |
| pair-MLP null | `mlp_reg` | +0.949 | +0.885 | +0.927 | +0.801 | +0.899 | +0.829 | +0.672 | +0.075 | -1.312 | 0.969 | 839.1 [829–847] |
| model seed0 | `linear` | +0.702 | +0.520 | +0.463 | +0.378 | +0.537 | +0.287 | +0.099 | -0.196 | -1.306 | 0.760 | 508.0 [466–534] |
| model seed0 | `krr_rbf` | +0.896 | +0.867 | +0.897 | +0.659 | +0.792 | +0.615 | +0.325 | -0.377 | -1.701 | 0.987 | 556.1 [542–570] |
| model seed0 | `mlp_reg` | +0.880 | +0.843 | +0.887 | +0.629 | +0.763 | +0.609 | +0.538 | -0.292 | -1.362 | 0.953 | 633.2 [625–642] |
| model seed1 | `linear` | +0.727 | +0.617 | +0.537 | +0.328 | +0.433 | +0.569 | +0.508 | -0.178 | -1.100 | 0.761 | 675.3 [657–687] |
| model seed1 | `krr_rbf` | +0.878 | +0.931 | +0.918 | +0.613 | +0.817 | +0.755 | +0.485 | -0.483 | -1.915 | 0.999 | 571.2 [557–582] |
| model seed1 | `mlp_reg` | +0.895 | +0.867 | +0.903 | +0.586 | +0.794 | +0.733 | +0.508 | -0.334 | -1.433 | 0.950 | 613.7 [600–621] |
| model seed2 | `linear` | +0.768 | +0.579 | +0.718 | +0.393 | +0.725 | +0.366 | +0.357 | -0.247 | -1.380 | 0.819 | 608.0 [589–624] |
| model seed2 | `krr_rbf` | +0.907 | +0.859 | +0.914 | +0.711 | +0.789 | +0.755 | +0.507 | -0.180 | -1.862 | 0.991 | 674.5 [659–686] |
| model seed2 | `mlp_reg` | +0.909 | +0.857 | +0.902 | +0.694 | +0.823 | +0.705 | +0.630 | -0.067 | -1.411 | 0.958 | 757.3 [741–771] |

## Same grid, train R² per spacing

| subject | reader | 31 | 58 | 72 | 112 | 145 | 212 | 402 | 810 | 1546 | train R² min |
|---|---|---|---|---|---|---|---|---|---|---|---|
| T1 (ceiling) | `linear` | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| T1 (ceiling) | `krr_rbf` | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| T1 (ceiling) | `mlp_reg` | 0.997 | 0.997 | 0.997 | 0.997 | 0.997 | 0.996 | 0.997 | 0.997 | 0.996 | 0.861 |
| T3_charts (pure k=5) | `linear` | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| T3_charts (pure k=5) | `krr_rbf` | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| T3_charts (pure k=5) | `mlp_reg` | 0.995 | 0.996 | 0.996 | 0.997 | 0.996 | 0.996 | 0.996 | 0.995 | 0.990 | -0.170 |
| T3-5 frozen | `linear` | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| T3-5 frozen | `krr_rbf` | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| T3-5 frozen | `mlp_reg` | 0.999 | 0.999 | 0.999 | 0.999 | 0.999 | 0.999 | 0.999 | 0.999 | 0.998 | 0.985 |
| T3-5 trained | `linear` | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| T3-5 trained | `krr_rbf` | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| T3-5 trained | `mlp_reg` | 0.994 | 0.994 | 0.994 | 0.994 | 0.994 | 0.994 | 0.994 | 0.993 | 0.985 | 0.900 |
| T3-20 frozen | `linear` | 0.681 | 0.681 | 0.647 | 0.694 | 0.686 | 0.690 | 0.706 | 0.781 | 0.785 | 0.398 |
| T3-20 frozen | `krr_rbf` | 0.999 | 0.999 | 0.999 | 0.999 | 0.999 | 0.999 | 0.999 | 0.999 | 0.999 | 0.994 |
| T3-20 frozen | `mlp_reg` | 0.967 | 0.964 | 0.967 | 0.967 | 0.967 | 0.967 | 0.967 | 0.972 | 0.973 | 0.899 |
| T3-20 trained | `linear` | 0.934 | 0.935 | 0.918 | 0.932 | 0.938 | 0.937 | 0.950 | 0.959 | 0.963 | 0.724 |
| T3-20 trained | `krr_rbf` | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.999 |
| T3-20 trained | `mlp_reg` | 0.986 | 0.984 | 0.983 | 0.985 | 0.986 | 0.986 | 0.986 | 0.986 | 0.984 | 0.924 |
| T3-50 frozen | `linear` | 0.302 | 0.294 | 0.288 | 0.293 | 0.299 | 0.300 | 0.298 | 0.352 | 0.759 | 0.078 |
| T3-50 frozen | `krr_rbf` | 0.997 | 0.997 | 0.997 | 0.997 | 0.997 | 0.997 | 0.997 | 0.998 | 0.998 | 0.993 |
| T3-50 frozen | `mlp_reg` | 0.927 | 0.932 | 0.921 | 0.933 | 0.923 | 0.926 | 0.924 | 0.931 | 0.919 | 0.798 |
| T3-50 trained | `linear` | 0.875 | 0.869 | 0.879 | 0.878 | 0.880 | 0.879 | 0.881 | 0.899 | 0.951 | 0.651 |
| T3-50 trained | `krr_rbf` | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| T3-50 trained | `mlp_reg` | 0.972 | 0.970 | 0.971 | 0.973 | 0.973 | 0.974 | 0.974 | 0.978 | 0.982 | 0.906 |
| T6 (floor) | `linear` | 0.012 | 0.012 | 0.012 | 0.012 | 0.012 | 0.012 | 0.013 | 0.014 | 0.012 | 0.008 |
| T6 (floor) | `krr_rbf` | 0.154 | 0.157 | 0.143 | 0.152 | 0.153 | 0.154 | 0.158 | 0.154 | 0.141 | 0.060 |
| T6 (floor) | `mlp_reg` | 0.099 | 0.100 | 0.087 | 0.104 | 0.126 | 0.102 | 0.105 | 0.096 | 0.056 | 0.006 |
| NLPIN-b trained | `linear` | 0.941 | 0.940 | 0.940 | 0.943 | 0.941 | 0.942 | 0.943 | 0.952 | 0.961 | 0.741 |
| NLPIN-b trained | `krr_rbf` | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.999 |
| NLPIN-b trained | `mlp_reg` | 0.985 | 0.984 | 0.984 | 0.986 | 0.985 | 0.986 | 0.986 | 0.987 | 0.988 | 0.933 |
| pair-MLP null | `linear` | 0.880 | 0.878 | 0.883 | 0.885 | 0.886 | 0.882 | 0.886 | 0.896 | 0.908 | 0.555 |
| pair-MLP null | `krr_rbf` | 0.987 | 0.986 | 0.988 | 0.989 | 0.988 | 0.988 | 0.988 | 0.989 | 0.988 | 0.874 |
| pair-MLP null | `mlp_reg` | 0.968 | 0.967 | 0.969 | 0.970 | 0.969 | 0.968 | 0.970 | 0.972 | 0.972 | 0.776 |
| model seed0 | `linear` | 0.756 | 0.754 | 0.760 | 0.759 | 0.757 | 0.762 | 0.765 | 0.800 | 0.839 | 0.498 |
| model seed0 | `krr_rbf` | 0.986 | 0.986 | 0.987 | 0.987 | 0.987 | 0.987 | 0.987 | 0.988 | 0.989 | 0.940 |
| model seed0 | `mlp_reg` | 0.951 | 0.951 | 0.951 | 0.952 | 0.954 | 0.953 | 0.954 | 0.959 | 0.964 | 0.802 |
| model seed1 | `linear` | 0.758 | 0.749 | 0.760 | 0.762 | 0.761 | 0.760 | 0.764 | 0.786 | 0.871 | 0.448 |
| model seed1 | `krr_rbf` | 0.999 | 0.999 | 0.999 | 0.999 | 0.999 | 0.999 | 0.999 | 1.000 | 1.000 | 0.995 |
| model seed1 | `mlp_reg` | 0.950 | 0.948 | 0.951 | 0.950 | 0.950 | 0.950 | 0.951 | 0.955 | 0.963 | 0.792 |
| model seed2 | `linear` | 0.821 | 0.817 | 0.804 | 0.816 | 0.819 | 0.814 | 0.822 | 0.835 | 0.895 | 0.578 |
| model seed2 | `krr_rbf` | 0.991 | 0.990 | 0.991 | 0.991 | 0.991 | 0.991 | 0.991 | 0.991 | 0.990 | 0.940 |
| model seed2 | `mlp_reg` | 0.957 | 0.954 | 0.956 | 0.959 | 0.958 | 0.958 | 0.959 | 0.964 | 0.971 | 0.812 |

## Draw-to-draw SD of test R² (the control's own noise)

| subject | reader | 31 | 58 | 72 | 112 | 145 | 212 | 402 | 810 | 1546 |
|---|---|---|---|---|---|---|---|---|---|---|
| T1 (ceiling) | `linear` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| T3_charts (pure k=5) | `linear` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| T3-5 frozen | `linear` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| T3-5 trained | `linear` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| T3-20 frozen | `linear` | 0.003 | 0.017 | 0.015 | 0.015 | 0.009 | 0.009 | 0.007 | 0.049 | 0.201 |
| T3-20 trained | `linear` | 0.003 | 0.012 | 0.019 | 0.039 | 0.022 | 0.022 | 0.015 | 0.197 | 0.149 |
| T3-50 frozen | `linear` | 0.005 | 0.045 | 0.024 | 0.011 | 0.029 | 0.021 | 0.025 | 0.049 | 0.092 |
| T3-50 trained | `linear` | 0.004 | 0.044 | 0.026 | 0.029 | 0.028 | 0.027 | 0.049 | 0.156 | 0.040 |
| T6 (floor) | `linear` | 0.001 | 0.031 | 0.024 | 0.013 | 0.036 | 0.012 | 0.008 | 0.016 | 0.004 |
| NLPIN-b trained | `linear` | 0.001 | 0.043 | 0.011 | 0.032 | 0.016 | 0.015 | 0.033 | 0.031 | 0.104 |
| pair-MLP null | `linear` | 0.001 | 0.007 | 0.010 | 0.028 | 0.019 | 0.037 | 0.021 | 0.055 | 0.028 |
| model seed0 | `linear` | 0.006 | 0.029 | 0.064 | 0.040 | 0.015 | 0.025 | 0.044 | 0.027 | 0.028 |
| model seed1 | `linear` | 0.003 | 0.045 | 0.055 | 0.014 | 0.038 | 0.049 | 0.027 | 0.061 | 0.043 |
| model seed2 | `linear` | 0.003 | 0.023 | 0.009 | 0.056 | 0.018 | 0.032 | 0.043 | 0.014 | 0.011 |

## Unmatched reference (control OFF, same code path)

| subject | reader | 31 | 58 | 72 | 112 | 145 | 212 | 402 | 810 | 1546 | crossing km [CI95] |
|---|---|---|---|---|---|---|---|---|---|---|---|
| model seed0 | `linear` | +0.725 | +0.509 | +0.495 | +0.406 | +0.573 | +0.368 | +0.104 | -0.200 | -1.290 | 510.8 [397–567] |
| model seed0 | `krr_rbf` | +0.938 | +0.930 | +0.892 | +0.774 | +0.908 | +0.689 | +0.471 | -0.378 | -1.758 | 593.0 [568–614] |
| model seed0 | `mlp_reg` | +0.914 | +0.899 | +0.898 | +0.656 | +0.803 | +0.704 | +0.586 | -0.206 | -1.340 | 675.5 [647–698] |
| model seed1 | `linear` | +0.734 | +0.599 | +0.596 | +0.350 | +0.436 | +0.609 | +0.491 | -0.151 | -1.084 | 687.3 [632–707] |
| model seed1 | `krr_rbf` | +0.916 | +0.962 | +0.951 | +0.636 | +0.856 | +0.837 | +0.509 | -0.342 | -1.980 | 611.3 [577–643] |
| model seed1 | `mlp_reg` | +0.919 | +0.927 | +0.931 | +0.558 | +0.816 | +0.801 | +0.529 | -0.225 | -1.361 | 657.2 [631–681] |
| model seed2 | `linear` | +0.785 | +0.583 | +0.712 | +0.377 | +0.770 | +0.377 | +0.361 | -0.233 | -1.391 | 615.4 [575–650] |
| model seed2 | `krr_rbf` | +0.936 | +0.926 | +0.936 | +0.800 | +0.885 | +0.791 | +0.515 | -0.100 | -1.924 | 723.1 [693–745] |
| model seed2 | `mlp_reg` | +0.929 | +0.933 | +0.909 | +0.736 | +0.861 | +0.768 | +0.619 | -0.061 | -1.405 | 760.9 [726–799] |

---

## New rows entered in §13 (claims retracted)

| Claim as originally made | What measurement showed |
|---|---|
| §13 / §41b / §45: "T3 — an independent random rigid rotation per region, i.e. literal local charts — reads +1.000, indistinguishable from T1", used as the calibration point for "a fragmented frame is still read as coherent". | **The arithmetic reproduces; the reading is retracted. T3-5's charts ARE the scoring folds.** T3-5 partitions on `t43_region.npz`, the same k-means k=5 partition the coherence sweep holds its folds out of; the median chart count inside one scoring region is **1.0**, so within every fold T3-5 is a single rigid rotation of truth and a linear reader inverts it exactly. The +1.000 measures blindness to fragmentation **whose boundaries coincide with the instrument's own fold boundaries**, not blindness to fragmentation. §55e |
| Implicit in §41b and everything resting on the crossing point: that a finite crossing distinguishes a fragmented frame from no frame. | **It does not, below ~4,000 km chart scale.** Matched-count, with valid train fits: T3-20 frozen crosses at **582 km** under `linear` against the model's **597 ± 84**; T3-50 frozen at **591 km** under `krr_rbf` against **601 ± 65**; T3-50 trained at **474–503 km** under all three readers. The instrument's discriminating window is 1–4 charts per fold and it returns nothing at all beyond 10. §55h / §55j |
| §54d: "under `krr_rbf` a provably complete curved frame crosses at 731 km against the model's 642 ± 70 — inside one seed sd", i.e. the sweep discriminates weakly. | **That cell was uncontrolled. Under the matched fit-set count NLPIN-b's `krr_rbf` crossing is 1,014 km against the model's 601 ± 65 — NOT inside one seed sd.** Its `linear` and `mlp_reg` cells barely move (942→952, 935→911), so the effect is specific to that reader. The "weak discrimination" conclusion at that cell is withdrawn; the rest of §54d stands. §55i |
| Implicit in §53's frozen/trained delta: that "frozen vs trained" is one correction with one sign. | **It has opposite signs on different encodings.** Training a *fragmented* frame makes it read as MORE coherent (T3-50 `linear` 66 km void → 502 km; T3-20 582 → 828 km), because the pin frees 61 of 64 dimensions and the trained complement supplies globally-organised content a linear reader can use. Training a *curved* frame costs it nearly everything (§54c). §55i |
