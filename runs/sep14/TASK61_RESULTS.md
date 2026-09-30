# Task 61 — Gradient walk: calibration, and causal consumption at L1

**Complete results.** Generated 2026-09-14 from artifacts only —
`runs/sep14/t61_blockA/*.json` (13 cells), `t61_blockA_table.json`, `t61_sigma.json`,
`runs/sep14/t61_blockB/model_seed{0,1,2}.json`, `t61_report.json`,
`t61_preflight_{start,end}.json`. `check_runs.py` not consulted.

**Operating point.** `cities_cities15000_wdedup_pop50000.parquet`, V=9,521, n=250,
r=3,000 km, k=6, W=50, `winlocal`, α=19.0247, `--shared-run t28`, d_embed=64, body 128×6.
**(trained-on, evaluated-on)** is carried per subject in `t61_common.py` and written into
every artifact — every subject trained on the t28 fresh-per-batch stream at the operating
point (the untrained arm not trained at all), every subject evaluated on **`t28_heldwin`**.
`runs/t46sp_shared/eval_heldwin.npz` is confirmed identical to
`data/examples/t28_heldwin/shard_00000.npz` on every valid entry
(`t61_preflight_start.json`). Every checkpoint read was written **17–435 hours before
launch**; none was written during the task.

**Scale.** Block A: 600 windows × 40 destinations = **24,000 pairs per subject per site**,
separation 10.3 – 12,829 km (p5–p95 341 – 5,546), identical across sites and subjects.
Block B: 300 windows × 8 magnitudes × 2 axes × 3 seeds = **1,019,967 observations per arm**.

---

## Verdict, in two lines

- **The gradient walk survives calibration narrowly and not where it is quoted.** §51 b3's
  numbers reproduce **7 of 7 sites within one seed sd**; the pre-registered gate **fires**
  (T6-frozen differs by >2 seed sd at 5 of 7 sites) — but T6-frozen still walks two thirds
  as far and still crosses −1.000, and **T1, a perfect global linear frame, is at +0.2 σ /
  −0.0 σ / +0.7 σ at L1 / L4 / L5**.
- **The model's computation does NOT consume the L1 probe direction.** Slope
  **+0.000 ± 0.000**, identical to a random direction of matched norm, against a positive
  control at **+1.059**. Per the brief's pre-registered reading, **the depth finding stays
  correlational**.

## Headline, one line each

- **§51 b3 reproduces exactly** — same eval set, same regressor, 15× the data: largest
  deviation **0.015** across seven sites. This is the first instrument in Tasks 58–61 to
  replicate without qualification.
- **The published untrained row was never a slope.** Against true separation it reads
  **+0.001 with fit R² 0.000**; §51's −0.257 → −0.148 came from regressing on the model's
  *own prediction*, at R² 0.001. The conclusion strengthens, the numbers are withdrawn.
- **The gate fires at 5 of 7 sites** — the first calibration gate in four tasks to open.
- **But T6-frozen walks anyway**: −0.819 → −1.231, an excursion of 0.41 against the
  model's 0.59, crossing −1.000 by L5 with an embedding that provably contains no position.
- **The walk cannot separate the model from a correct map.** T1 +0.2 σ (L1), −0.0 σ (L4),
  +0.7 σ (L5); T3-50 and NLPIN-b inside 2 σ at 5 of 7 sites.
- **The walk has seven sites and they are not the depth curve's seven.** `L6` and `final`
  are **structurally zero** — no attention layer remains between the source slot and the
  position-wise head — measured at exactly 0.0 for every subject.
- **The L1 probe direction is causally inert**, and three controls establish that this is
  the model and not the instrument: real-city substitution **+1.059** (R² 0.871), the
  empirical relocation direction at the same slot **+0.183**, a random matched-norm
  direction **+0.000**.
- **Mechanism**: the probe's 3-d readout subspace receives **0.0073** of the source-slot
  gradient against **0.0265** for a random 3-d subspace — 3.6× *below* chance — and is
  **orthogonal** (cos +0.006) to the direction a real relocation moves the activation.
- **Not an out-of-distribution artifact**: the displacement's whitened norm is **2.12**
  against **10.93** for a real centred activation. Scaling ×30 (whitened 63.58) still
  returns **+0.006 ± 0.058**.
- **Centroid and source-relative are not distinguishable here either**, as §56d warned:
  principal cosines 0.87 / 0.78 / 0.63 between the directions, and slopes agreeing to 0.004.
- **Scope.** This bounds the INSTRUMENTS. It says what the gradient walk and the L1 probe
  cannot license; it does not establish what the model does or does not represent. One
  task, one architecture, one corpus.

---

## Block status

| block | status | note |
|---|---|---|
| A — gradient walk on the ladder | **complete** | 10 subjects × 7 readable sites × 3 regressors, heldwin; 3 model seeds also on seenwin |
| gate on B | **FIRED** | 5 of 7 sites > 2 seed sd; decision and numbers in `t61_blockA_table.json` under `heldwin.gate` |
| B — causal consumption at L1 | **complete** | 3 seeds, 20 arms, 1,019,967 observations per arm |
| C caveat | **answered in-line** | the two directions are not distinguishable; stated in the deliverable, not left to the reader |
| literature note | **complete** | FINDINGS §57i |

---

## TABLE 1 — Block A. Subject × site: slope, 95% CI, fit R², N pairs

Slope of `log‖∇ log d̂‖` on `log(true travel separation)`, `t28_heldwin`. CI is a **300×
window bootstrap** (the window, not the pair, is the unit of independence: gradients inside
one window share a source token, a set and a forward pass). N = 24,000 pairs / 600 windows
in **every** cell.

Site names: `embed` = the 64-d embedding-table row (§51's "embedding"); `L0` = the
projected residual stream (**Task 60's "embedding"**); `L1…L5` = after each encoder layer.
`L6` and `final` are structurally zero and are not slopes.

| subject | `embed` | `L0` | `L1` | `L2` | `L3` | `L4` | `L5` |
|---|---|---|---|---|---|---|---|
| **model seed 0** | −0.797 [−0.82,−0.77] (0.63) | −0.670 [−0.69,−0.65] (0.60) | −0.996 [−1.02,−0.97] (0.77) | −0.987 [−1.02,−0.96] (0.76) | −1.122 [−1.15,−1.09] (0.70) | −1.180 [−1.21,−1.15] (0.73) | −1.437 [−1.48,−1.40] (0.71) |
| **model seed 1** | −0.821 [−0.84,−0.80] (0.66) | −0.659 [−0.68,−0.64] (0.61) | −0.975 [−1.00,−0.94] (0.71) | −1.019 [−1.05,−0.99] (0.75) | −1.029 [−1.05,−1.01] (0.79) | −1.089 [−1.11,−1.07] (0.82) | −1.123 [−1.15,−1.10] (0.72) |
| **model seed 2** | −0.809 [−0.83,−0.79] (0.65) | −0.595 [−0.62,−0.57] (0.56) | −0.859 [−0.88,−0.83] (0.68) | −1.005 [−1.03,−0.98] (0.71) | −0.977 [−1.00,−0.95] (0.73) | −1.358 [−1.39,−1.33] (0.77) | −1.650 [−1.69,−1.61] (0.78) |
| **model 3-seed mean ± sd** | **−0.809 ± 0.012** | **−0.641 ± 0.041** | **−0.943 ± 0.074** | **−1.003 ± 0.016** | **−1.043 ± 0.074** | **−1.209 ± 0.137** | **−1.403 ± 0.265** |
| untrained | +0.001 [−0.00,+0.00] **(0.000 VOID)** | +0.001 **(0.000 VOID)** | −0.001 **(0.001 VOID)** | −0.001 **(0.002 VOID)** | −0.001 **(0.002 VOID)** | −0.001 **(0.002 VOID)** | −0.001 **(0.002 VOID)** |
| T1 trained (ceiling) | −0.966 [−0.99,−0.95] (0.79) | −0.820 [−0.84,−0.80] (0.77) | −0.929 [−0.95,−0.91] (0.83) | −0.923 [−0.94,−0.91] (0.83) | −0.844 [−0.86,−0.83] (0.81) | −1.215 [−1.25,−1.18] (0.76) | −1.212 [−1.25,−1.18] (0.75) |
| T3-50 trained | −0.716 [−0.74,−0.69] (0.64) | −0.618 [−0.64,−0.60] (0.62) | −0.956 [−0.98,−0.93] (0.76) | −0.947 [−0.97,−0.92] (0.76) | −0.945 [−0.97,−0.92] (0.82) | −0.910 [−0.93,−0.89] (0.86) | −1.267 [−1.30,−1.24] (0.75) |
| NLPIN-b trained | −0.693 [−0.71,−0.67] (0.66) | −0.589 [−0.61,−0.57] (0.56) | −0.942 [−0.96,−0.92] (0.80) | −0.915 [−0.94,−0.89] (0.76) | −0.913 [−0.94,−0.89] (0.76) | −0.945 [−0.97,−0.92] (0.81) | −1.383 [−1.42,−1.34] (0.67) |
| **T6-frozen trained** | **−0.819 [−0.84,−0.79] (0.57)** | **−0.818 [−0.85,−0.79] (0.59)** | **−0.792 [−0.82,−0.77] (0.63)** | **−0.781 [−0.81,−0.76] (0.58)** | **−0.801 [−0.83,−0.78] (0.61)** | **−0.859 [−0.89,−0.83] (0.62)** | **−1.231 [−1.27,−1.20] (0.63)** |
| T6-perm trained | −0.735 [−0.75,−0.72] (0.63) | −0.582 [−0.60,−0.56] (0.57) | −0.895 [−0.92,−0.87] (0.68) | −0.873 [−0.90,−0.84] (0.65) | −1.014 [−1.05,−0.98] (0.57) | −1.275 [−1.31,−1.24] (0.74) | −1.401 [−1.43,−1.37] (0.75) |
| pair-MLP null (set-blind) | −0.915 [−0.93,−0.90] (0.81) | *h1* −0.922 (0.81) | *h2* −0.528 (0.61) | *h3* **structurally constant** | — | — | — |

*(fit R² in parentheses. Every cell 0.56–0.86 except the seven untrained cells, which are
the only ones below the 0.05 floor and are VOID rather than null. The pair MLP is
set-blind: its hidden sites are per-(source,destination) PAIR, so "the gradient w.r.t. the
source's slot at layer k" has no referent past the input; `h1…h3` are read at the pair's
own slot and `h3` feeds a single Linear(→1), making ‖grad‖ constant by construction.)*

### The ladder in units of the model's own 3-seed sd

*(read with §39b's standing caution: a standard error from n=3 carries ~40% relative error,
and the L2 column divides by an sd of 0.016)*

| ladder − model, in seed sd | `embed` | `L0` | `L1` | `L2` | `L3` | `L4` | `L5` |
|---|---|---|---|---|---|---|---|
| untrained | +67.8 | +15.8 | +12.7 | +62.5 | +14.2 | +8.8 | +5.3 |
| T1 (perfect linear frame) | −13.2 | −4.4 | **+0.2** | +5.0 | +2.7 | **−0.0** | **+0.7** |
| T3-50 (fragmented ~547 km) | +7.7 | **+0.6** | **−0.2** | +3.5 | +1.3 | +2.2 | **+0.5** |
| NLPIN-b (complete curved) | +9.7 | **+1.3** | **+0.0** | +5.5 | +1.8 | +1.9 | **+0.1** |
| **T6-frozen (NO position)** | −0.8 | **−4.4** | **+2.0** | **+13.9** | **+3.3** | **+2.6** | +0.6 |
| T6-perm (scrambled frame) | +6.2 | **+1.4** | **+0.6** | +8.1 | **+0.4** | **−0.5** | **+0.0** |

### §51 b3 reproduction — its own eval set (`seenwin`), its own regressor

| site | published | (sd) | here | (sd) | Δ | within one sd? |
|---|---|---|---|---|---|---|
| `embed` | −0.792 | 0.027 | −0.798 | 0.021 | −0.006 | yes |
| `L0` | −0.646 | 0.032 | −0.649 | 0.029 | −0.003 | yes |
| `L1` | −0.931 | 0.077 | −0.946 | 0.071 | −0.015 | yes |
| `L2` | −0.984 | 0.003 | −0.999 | 0.019 | −0.015 | yes |
| `L3` | −1.020 | 0.060 | −1.028 | 0.059 | −0.008 | yes |
| `L4` | −1.182 | 0.121 | −1.181 | 0.125 | +0.001 | yes |
| `L5` | −1.351 | 0.237 | −1.356 | 0.244 | −0.005 | yes |

**7 of 7.**

### THE GATE — fired

Rule, pre-registered: *run Block B only if T6-frozen's slope profile differs from the
model's by more than 2 seed sd at a majority of sites.*

| site | model mean | seed sd | T6-frozen | Δ | in seed sd | >2 sd? |
|---|---|---|---|---|---|---|
| `embed` | −0.809 | 0.012 | −0.819 | −0.010 | −0.84 | no |
| `L0` | −0.641 | 0.041 | −0.818 | −0.177 | **−4.36** | **YES** |
| `L1` | −0.943 | 0.074 | −0.792 | +0.151 | **+2.04** | **YES** |
| `L2` | −1.003 | 0.016 | −0.781 | +0.223 | **+13.88** | **YES** |
| `L3` | −1.043 | 0.074 | −0.801 | +0.242 | **+3.29** | **YES** |
| `L4` | −1.209 | 0.137 | −0.859 | +0.350 | **+2.56** | **YES** |
| `L5` | −1.403 | 0.265 | −1.231 | +0.172 | +0.65 | no |

**5 of 7 > 3.5 → FIRE.** Robust: dropping the marginal `L1` cell still gives 4 of 7; on
Task 60's site set (`L0…L6`, `L6` unreadable) it is 5 of 6.

**One-line verdict on Block A:** *the gradient walk reproduces exactly and survives its
own gate, but it separates a no-position floor rather than a wrong map from a right one —
a perfect global linear frame is inside 1 σ of the trained model at L1, L4 and L5.*

---

## TABLE 2 — Block B. Predicted-vs-observed distance shift at L1, with both controls

Source displaced ±100 / 250 / 500 / 1,000 km east and north; `observed` =
`log d̂(s+dx, j) − log d̂(s, j)` for every other city in the set; `predicted` =
`log gc(x_s′, x_j) − log gc(x_s, x_j)`. **Slope 1.000 = a full relocation, 0.000 = not
consumed.** 3-seed mean ± seed sd.

| arm | role | slope | fit R² | corr | N | ‖dh‖/RMS‖h‖ | whitened ‖dh‖ |
|---|---|---|---|---|---|---|---|
| **`real_city`** | **POSITIVE CONTROL** — real city substituted at the source slot | **+1.059 ± 0.002** | +0.871 | +0.933 | 509,522 | — | — |
| `realdir_L1` | the **empirical** relocation direction, injected at the same slot | **+0.183 ± 0.035** | +0.285 | +0.531 | 509,522 | 0.312 | 10.64 |
| `mreg_L1` | the probe direction, data-matched (`h ~ M y`) | +0.026 ± 0.023 | +0.061 | +0.224 | 1,019,967 | 0.054 | 0.35 |
| **`pinv_L1`** | **THE L1 PROBE DIRECTION** (min-norm inverse) | **+0.000 ± 0.000** | +0.001 | +0.008 | 1,019,967 | 0.012 | 2.12 |
| **`rand_L1`** | **CONTROL: random direction, matched norm** | **+0.000 ± 0.000** | +0.001 | +0.012 | 1,019,967 | 0.012 | 1.63 |
| **`pinv_L4`** | **CONTROL: the L4 probe direction, injected at L4** | **−0.000 ± 0.000** | +0.001 | −0.006 | 1,019,967 | 0.026 | 1.78 |
| `rand_L4` | CONTROL: random, matched norm, at L4 | +0.000 ± 0.000 | +0.000 | +0.018 | 1,019,967 | 0.026 | 1.36 |
| `mreg_L4` | data-matched at L4 | +0.002 ± 0.001 | +0.015 | +0.116 | 1,019,967 | 0.043 | 0.32 |
| `realdir_L4` | empirical relocation direction at L4 | +0.054 ± 0.012 | +0.146 | +0.382 | 509,522 | 0.434 | 11.56 |
| `pinv_srcrel_L1` | **Block C**: the SOURCE-RELATIVE probe direction | +0.000 ± 0.000 | +0.000 | +0.008 | 1,019,967 | 0.008 | 1.49 |
| `mreg_srcrel_L1` | Block C, data-matched | +0.022 ± 0.020 | +0.058 | +0.227 | 1,019,967 | 0.039 | 0.24 |
| `pinv_L1_x3 / x10 / x30` | norm sweep on the probe direction | +0.001 / +0.005 / +0.006 ± 0.058 | ≤0.057 | ≤0.049 | 1,019,967 | 0.035 / 0.118 / 0.354 | 6.36 / 21.19 / **63.58** |
| `pinv_L1_dest` | the probe direction at the slot it was FITTED on | +0.001 ± 0.000 | +0.004 | +0.060 | 4,800 | 0.012 | 2.12 |
| `rand_L1_dest` | its matched random control | +0.001 ± 0.001 | +0.007 | +0.067 | 4,800 | 0.012 | 1.63 |
| `mreg_L1_dest` | data-matched, destination slot | +0.076 ± 0.018 | +0.209 | +0.454 | 4,800 | 0.054 | 0.35 |

*A real centred L1 activation has whitened norm **10.93**. The probe displacement at 2.12
is comfortably inside the distribution; `realdir_L1` at 10.64 is exactly the scale of a
real activation; `pinv_L1_x30` at 63.58 is 5.8× outside it and still returns noise.*

### Sign symmetry and linearity in magnitude

| arm | east +m | east −m | −1000 | −500 | −250 | −100 | +100 | +250 | +500 | +1000 |
|---|---|---|---|---|---|---|---|---|---|---|
| `real_city` | +1.059 | +1.059 | +1.060 | +1.073 | +1.014 | +1.011 | +1.011 | +1.014 | +1.073 | +1.060 |
| `realdir_L1` | +0.183 | +0.183 | +0.139 | +0.221 | +0.317 | +0.337 | +0.337 | +0.317 | +0.221 | +0.139 |
| `mreg_L1` | +0.037 | +0.036 | +0.033 | +0.028 | +0.021 | +0.013 | +0.010 | +0.015 | +0.020 | +0.025 |
| **`pinv_L1`** | **+0.000** | **+0.000** | −0.001 | −0.000 | −0.000 | −0.000 | +0.000 | +0.000 | +0.001 | +0.001 |

`pinv_L1` is symmetric at zero and flat at zero — no effect, not a cancelling one.

### Mechanism — the gradient-fraction test

| 3-d subspace | share of ‖∂pred/∂h[source]‖ | grad_norm_mean (asserted non-zero) |
|---|---|---|
| the L1 centroid probe's readout | **0.0073 ± 0.0005** | 1.35e−01 |
| the L1 source-relative probe's readout | 0.0066 ± 0.0017 | 1.29e−01 |
| the L4 centroid probe's readout | 0.0103 ± 0.0059 | 1.93e−02 |
| **a random 3-d subspace, measured** | **0.0265 ± 0.0040** | — |
| a random 3-d subspace, analytic (3/128) | 0.0234 | — |

cosine(empirical relocation direction at L1, probe `pinv` direction) = **+0.006**;
‖dh‖ **3.156** against **0.121**, a factor of 26.

### The trivial explanation, tested and refused

The encoder is `norm_first`, so every block after L1 begins by subtracting the channel
mean; a displacement along the all-ones direction would be deleted before it could act.
**98.18% of the `pinv` displacement survives mean-subtraction**; only 1.82% lies along the
removed direction (chance 0.78%, a real centred activation 0.13%, `mreg` 0.07%).
`runs/sep14/t61_blockB_lncheck.json`. **The null is not a LayerNorm artifact.**

Also worth stating: the **random** matched-norm direction perturbs the output *more* than
the probe direction does — observed sd **0.0037** against **0.0016**, against a predicted
sd of ~0.41 for a genuine relocation.

### Figures

- `runs/sep14/t61_blockB_scatter.png` — the six scatters, each drawn on the scale of the
  relocation it should have produced, with the observed sd annotated.
- `runs/sep14/t61_blockB_magnitude.png` — slope against displacement magnitude and sign.

### Block C's caveat, answered rather than deferred

Centroid vs source-relative L1 direction: per-axis cosine **0.813 / 0.754 / 0.686**,
principal cosines **0.873 / 0.780 / 0.626**. The intervention cannot tell them apart —
`pinv` +0.000 vs +0.000, `mreg` +0.026 vs +0.022, destination arm +0.001 vs +0.001.
**Whatever Block B measures, it does not distinguish general position from source-relative
geometry, and the null applies to both equally.**

**One-line verdict on Block B:** *the model's computation does not consume the L1 probe
direction — slope +0.000, identical to a random direction of matched norm, while a real
relocation returns +1.059 and the empirical relocation direction at the same slot returns
+0.183 — so per the pre-registered reading the depth finding stays correlational.*

---

## Standing requirements

| requirement | where |
|---|---|
| (trained-on, evaluated-on) on every cell | `t61_common.TRAINED_ON` / `EVALUATED_ON`, written into every artifact |
| `grad_norm_mean` asserted non-zero wherever gradients are computed | `t61_blockA.run_subject` and `t61_blockB.grad_fraction`; values in every row. The two structural zeros (`L6`, `final`) are labelled, not asserted |
| fit quality (log-log R²) asserted and reported in every cell | `t61_common.loglog_slope` range-asserts R² ≤ 1; reported per cell; 50 void/degenerate cells triaged in `t61_report.json` under `void_triage` |
| `stage_check.py` run, no HOLLOW stage | 7 Task 61 stages registered, all **OK**. The checker caught one registration error of mine (one `require_keys` list applied to two different schemas) and it was fixed, not suppressed |
| artifacts only; never `check_runs.py` | every number here is read from a `.json` on disk |
| every gated stage confirmed fired, with numbers | the Block B gate above: 5 of 7, decision `FIRE - run Block B`, recorded in `t61_blockA_table.json` under `heldwin.gate` and registered in `stage_check.py` as `t61 blockB (GATED)` |
| worker count and memory at start and end | `t61_preflight_start.json` / `t61_preflight_end.json`. Start: 39 processes, load 0.18, 10,495 / 515,369 MiB used, 3 GPUs idle. End: 28 processes, 0 Task 61 processes, 0 generator workers, load 2.43, 7,449 MiB used, all 3 GPUs at 0 MiB / 0% |
| kill orphans | none present at start or end. (The start-phase process counter matched its own `ps` line — §13's self-match hazard in miniature — and was fixed to exclude its own pid and parent; the start file is annotated to say so and the end file is the corrected one.) |
| checkpoint mtimes against launch time | all 10 checkpoints written 17–435 h **before** launch; `t61_preflight_start.json` |

**Pre-existing, not from this task:** `stage_check.py` reports `t57 B pinned_seed0` STALE
(`runs/sep09/t57_blockB/grads/pinned_seed0.json` older than its reader module). It was
STALE before Task 61 began and is left for whoever owns §53.
