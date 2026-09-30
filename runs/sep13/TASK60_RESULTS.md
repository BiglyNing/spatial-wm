# Task 60 — Depth curve: recomputation, calibration, and causal consumption

**Complete results.** Generated 2026-09-13 from artifacts only
(`runs/sep13/t60_cells/*.jsonl` — 322 cells, `t60_report.json`, `t60_blockC.json`,
`t60_gradcheck.json`, `runs/sep13/t60_t6pin/*.npz`, `runs/t60_T6*/summary.json`).
`check_runs.py` not consulted.

**Operating point.** `cities_cities15000_wdedup_pop50000.parquet`, V=9,521, n=250,
r=3,000 km, k=6, W=50, `winlocal`, α=19.0247, `--shared-run t28`, d_embed=64, body 128×6.
**(trained-on, evaluated-on)** on every cell: trained on the t28 fresh-per-batch stream at
the operating point, evaluated on **`t28_heldwin`** — 425 held-out windows, 90,000
destination tokens, 3 city-disjoint folds, N_fit 20,000 tokens / ~5,255 cities, N_eval
10,000 tokens / ~2,618 cities, city bootstrap 300×. All ten subjects read at one
`site_sha = 342a70461b1300a9`, asserted per subject; a mismatch refuses to score.

---

## Verdict, in three lines

- **The depth curve does NOT survive calibration at L4** — the only site it has ever been
  quoted at. It **does** survive at L1–L3.
- **The centroid-subtracted target is NOT separable from source-relative geometry**, and
  it carries a no-model identity floor of +0.538 (`linear`) / +0.821 (`mlp`).
- **Block D did not run**, by the pre-registered gate, on the numbers below.

## Headline, one line each

- **At L4 under `linear`, nothing is distinguishable from the model.** Against a model mean
  of **+0.3873 ± 0.0142**: T3-50 fragmented **+0.01 σ**, NLPIN-b curved **+0.12 σ**,
  T6-perm **+0.65 σ**, **T6-frozen −0.45 σ**. Only T1 separates (+34.85 σ).
- **T6-frozen has no position and reads like the model anyway.** Its embedding is the
  canonical T6 random table frozen whole (64/64 dims pinned, residual 2.6e−07 over 60k
  steps). Train R² 0.391 — a valid cell, not a void one.
- **At L1 the same instrument works.** T6-frozen **−14.2 σ** (`linear`) / **−79.9 σ**
  (`mlp`), T3-50 **+3.7 σ**, NLPIN-b **+5.6 σ**. Power decays monotonically with depth.
- **The rise across depth is reproduced by an arm with no map.** T6-frozen climbs −0.006 →
  +0.381 (`linear`), and by **L5 reads HIGHER than the trained model** (+4.3 σ).
- **The shape is withdrawn.** The curve peaks at **L1–L2** and declines through L4 to L6,
  3/3 seeds, both readers. §11's "rising then flat, peaking at L4" is wrong here.
- **The rise is NOT architectural.** An untrained transformer reads **−0.001** (`linear`) /
  **−0.238** (`mlp`) at L4, and near zero at every depth — though it reaches **+0.630** on
  *absolute* position, the set-composition leakage centroid subtraction removes (0.905 →
  0.027).
- **The "honest column" carries a no-model floor.** True coordinates of (token city,
  source city) alone give **+0.538 / +0.821**. The source is a uniformly drawn set member,
  hence a one-sample estimate of the centroid.
- **The set-blind pair-MLP null is no longer a null.** Its input site — a pure function of
  the two city IDs — scores **+0.950**, the transformer's peak. Its embedding reads
  absolute position at **+0.9967** on held-out cities while scoring **0.540** adversarial
  accuracy, near chance.
- **Scope.** All of this bounds the INSTRUMENT and the TARGET. It establishes what the
  depth curve cannot license, not what the model does or does not represent.

---

## Block status

| block | status | note |
|---|---|---|
| A — recomputation | **complete** | 7 sites × 2 readers × 5 subjects, + 4 no-model references |
| B — calibration ladder | **complete** | T1, T3-50, NLPIN-b, T6-frozen, T6-perm (two T6 arms built and trained for this task) |
| C — centroid separability | **complete** | c1–c4 |
| D — causal consumption | **correctly NOT RUN** | gate evaluated, returned `DO NOT FIRE`; decision and numbers on record |

## Standing requirements

| requirement | status |
|---|---|
| (trained-on, evaluated-on) on every cell | **322 / 322**, zero missing |
| `grad_norm_mean` non-zero, reported | `t60_gradcheck.json`, **ALL_PASS = True** |
| train R² asserted in range, reported every cell | yes; range assertion in `t60_probe.py` |
| VOID triage | 10 cells flagged; **all 10 triage as honest nulls**, none a failed fit |
| `stage_check.py`, no HOLLOW | **no Task 60 stage is NEVER RAN / STALE / HOLLOW** |
| artifacts only, never `check_runs.py` | honoured |
| gated stage fired / did not, with numbers | Block D gate recorded in `t60_report.json:gate` |
| checkpoint mtimes vs launch | all 26 T6 checkpoints after launch 02:22:14 |
| detached watcher disclosed | `scripts/t60_watch.sh`, fired 05:45 → 07:55 |
| workers/memory, orphans killed | 0 orphans on all 8 hosts at end |
## The table — subject × site × reader

Each cell: **test R² [city-bootstrap 95% CI] / train R²**, target `pos_vs_setmean` (centroid-subtracted). N_fit 20,000 tokens, N_eval 10,000 tokens, 3 folds, 300 bootstrap draws in every cell.


### reader = `linear`

| subject | embedding | L1 | L2 | L3 | L4 | L5 | L6 |
|---|---|---|---|---|---|---|---|
| model seed 0 | +0.093 [+0.087, +0.098] / 0.105 | +0.458 [+0.450, +0.465] / 0.479 | +0.443 [+0.435, +0.450] / 0.453 | +0.418 [+0.410, +0.426] / 0.428 | +0.372 [+0.364, +0.379] / 0.385 | +0.355 [+0.348, +0.364] / 0.365 | +0.344 [+0.335, +0.351] / 0.359 |
| model seed 1 | +0.086 [+0.081, +0.092] / 0.102 | +0.440 [+0.433, +0.447] / 0.456 | +0.465 [+0.459, +0.472] / 0.475 | +0.417 [+0.411, +0.424] / 0.427 | +0.399 [+0.393, +0.406] / 0.409 | +0.378 [+0.371, +0.384] / 0.389 | +0.370 [+0.363, +0.377] / 0.383 |
| model seed 2 | +0.125 [+0.119, +0.131] / 0.138 | +0.401 [+0.393, +0.410] / 0.416 | +0.425 [+0.417, +0.432] / 0.434 | +0.405 [+0.398, +0.412] / 0.422 | +0.391 [+0.383, +0.398] / 0.399 | +0.371 [+0.364, +0.379] / 0.380 | +0.371 [+0.363, +0.378] / 0.380 |
| untrained transformer | -0.005 [-0.007, -0.004] / 0.007 **VOID** | -0.002 [-0.005, +0.001] / 0.022 **VOID** | -0.002 [-0.004, +0.001] / 0.021 **VOID** | -0.002 [-0.005, +0.001] / 0.022 **VOID** | -0.001 [-0.004, +0.001] / 0.021 **VOID** | -0.002 [-0.005, +0.001] / 0.022 **VOID** | -0.000 [-0.003, +0.003] / 0.022 **VOID** |
| **T1** ceiling (global linear frame) | +0.242 [+0.235, +0.250] / 0.253 | +0.932 [+0.931, +0.934] / 0.935 | +0.941 [+0.939, +0.942] / 0.942 | +0.914 [+0.913, +0.916] / 0.916 | +0.883 [+0.880, +0.885] / 0.885 | +0.845 [+0.842, +0.848] / 0.847 | +0.835 [+0.833, +0.838] / 0.838 |
| **T3-50** fragmented (~547 km charts) | +0.156 [+0.149, +0.162] / 0.170 | +0.539 [+0.531, +0.544] / 0.549 | +0.472 [+0.465, +0.479] / 0.483 | +0.421 [+0.412, +0.427] / 0.431 | +0.387 [+0.380, +0.394] / 0.399 | +0.375 [+0.366, +0.382] / 0.384 | +0.369 [+0.361, +0.378] / 0.384 |
| **NLPIN-b** complete curved frame | +0.199 [+0.190, +0.206] / 0.211 | +0.594 [+0.589, +0.600] / 0.604 | +0.499 [+0.492, +0.505] / 0.506 | +0.439 [+0.433, +0.446] / 0.455 | +0.389 [+0.382, +0.395] / 0.394 | +0.370 [+0.362, +0.377] / 0.381 | +0.360 [+0.352, +0.366] / 0.378 |
| **T6-frozen** floor (table frozen whole) | -0.006 [-0.007, -0.004] / 0.007 **VOID** | +0.025 [+0.021, +0.028] / 0.045 **VOID** | +0.164 [+0.156, +0.171] / 0.183 | +0.313 [+0.305, +0.318] / 0.330 | +0.381 [+0.374, +0.388] / 0.391 | +0.418 [+0.409, +0.424] / 0.431 | +0.406 [+0.399, +0.413] / 0.417 |
| **T6-perm** floor (shuffled T1, ladder-matched) | +0.125 [+0.118, +0.131] / 0.138 | +0.463 [+0.454, +0.470] / 0.479 | +0.456 [+0.448, +0.463] / 0.465 | +0.419 [+0.411, +0.426] / 0.432 | +0.397 [+0.389, +0.405] / 0.412 | +0.386 [+0.378, +0.394] / 0.398 | +0.380 [+0.372, +0.386] / 0.393 |

| subject | input(e_src\|e_dst) | h1 | h2 | h3 |
|---|---|---|---|---|
| pair-MLP null (SET-BLIND) | +0.162 [+0.155, +0.168] / 0.177 | +0.216 [+0.209, +0.223] / 0.231 | +0.199 [+0.193, +0.205] / 0.208 | +0.136 [+0.131, +0.141] / 0.152 |

### reader = `mlp`

| subject | embedding | L1 | L2 | L3 | L4 | L5 | L6 |
|---|---|---|---|---|---|---|---|
| model seed 0 | +0.306 [+0.297, +0.315] / 0.412 | +0.957 [+0.956, +0.958] / 0.972 | +0.962 [+0.961, +0.963] / 0.974 | +0.948 [+0.947, +0.950] / 0.968 | +0.938 [+0.936, +0.940] / 0.966 | +0.928 [+0.926, +0.930] / 0.963 | +0.920 [+0.917, +0.922] / 0.959 |
| model seed 1 | +0.323 [+0.314, +0.332] / 0.417 | +0.960 [+0.959, +0.961] / 0.973 | +0.960 [+0.959, +0.962] / 0.973 | +0.948 [+0.946, +0.949] / 0.969 | +0.932 [+0.930, +0.934] / 0.964 | +0.924 [+0.921, +0.926] / 0.961 | +0.921 [+0.918, +0.923] / 0.961 |
| model seed 2 | +0.336 [+0.328, +0.346] / 0.416 | +0.936 [+0.934, +0.938] / 0.959 | +0.950 [+0.948, +0.951] / 0.968 | +0.940 [+0.938, +0.941] / 0.964 | +0.916 [+0.914, +0.918] / 0.957 | +0.902 [+0.899, +0.905] / 0.952 | +0.904 [+0.901, +0.906] / 0.954 |
| untrained transformer | -0.302 [-0.317, -0.287] / 0.442 | -0.370 [-0.385, -0.355] / 0.416 | -0.281 [-0.293, -0.269] / 0.333 | -0.279 [-0.293, -0.268] / 0.360 | -0.238 [-0.251, -0.227] / 0.308 | -0.159 [-0.168, -0.151] / 0.214 | -0.130 [-0.137, -0.123] / 0.168 |
| **T1** ceiling (global linear frame) | +0.387 [+0.378, +0.396] / 0.424 | +0.988 [+0.987, +0.988] / 0.990 | +0.994 [+0.994, +0.994] / 0.995 | +0.991 [+0.990, +0.991] / 0.992 | +0.987 [+0.987, +0.987] / 0.990 | +0.982 [+0.981, +0.982] / 0.987 | +0.980 [+0.980, +0.981] / 0.986 |
| **T3-50** fragmented (~547 km charts) | +0.363 [+0.355, +0.371] / 0.426 | +0.972 [+0.971, +0.972] / 0.980 | +0.961 [+0.960, +0.962] / 0.972 | +0.956 [+0.955, +0.958] / 0.972 | +0.948 [+0.947, +0.950] / 0.970 | +0.944 [+0.943, +0.946] / 0.968 | +0.942 [+0.940, +0.943] / 0.967 |
| **NLPIN-b** complete curved frame | +0.379 [+0.370, +0.387] / 0.428 | +0.976 [+0.975, +0.977] / 0.982 | +0.971 [+0.970, +0.971] / 0.980 | +0.961 [+0.961, +0.962] / 0.975 | +0.959 [+0.958, +0.960] / 0.974 | +0.959 [+0.958, +0.959] / 0.975 | +0.957 [+0.956, +0.958] / 0.975 |
| **T6-frozen** floor (table frozen whole) | -0.325 [-0.342, -0.308] / 0.449 | -0.084 [-0.097, -0.072] / 0.478 | +0.453 [+0.441, +0.466] / 0.832 | +0.800 [+0.795, +0.805] / 0.926 | +0.856 [+0.852, +0.859] / 0.939 | +0.883 [+0.880, +0.886] / 0.949 | +0.874 [+0.871, +0.877] / 0.944 |
| **T6-perm** floor (shuffled T1, ladder-matched) | +0.341 [+0.332, +0.350] / 0.423 | +0.960 [+0.959, +0.961] / 0.972 | +0.958 [+0.957, +0.959] / 0.971 | +0.946 [+0.945, +0.947] / 0.965 | +0.937 [+0.935, +0.938] / 0.964 | +0.927 [+0.925, +0.929] / 0.960 | +0.925 [+0.923, +0.927] / 0.961 |

| subject | input(e_src\|e_dst) | h1 | h2 | h3 |
|---|---|---|---|---|
| pair-MLP null (SET-BLIND) | +0.950 [+0.948, +0.952] / 0.972 | +0.934 [+0.932, +0.936] / 0.971 | +0.681 [+0.674, +0.687] / 0.888 | +0.499 [+0.490, +0.508] / 0.775 |

### No-model references (same path, same folds, same target)

| reference | `linear` | `mlp` |
|---|---|---|
| set composition only → **absolute** position | +0.905 | +0.905 |
| set composition only → centroid-subtracted | +0.007 | +0.027 |
| true xyz of **token city** → centroid-subtracted | +0.143 | +0.408 |
| true xyz of **token + source city** → centroid-subtracted | +0.538 | +0.821 |

### Model, 3-seed mean ± seed sd, and the old-corpus column

| site | `linear` new | `linear` old (V=2,092) | `mlp` new | `mlp` old (V=2,092) |
|---|---|---|---|---|
| embedding | **+0.101 ± 0.021** | +0.066 | **+0.322 ± 0.015** | +0.265 |
| L1 | **+0.433 ± 0.029** | +0.243 | **+0.951 ± 0.013** | +0.676 |
| L2 | **+0.444 ± 0.020** | +0.284 | **+0.957 ± 0.006** | +0.689 |
| L3 | **+0.413 ± 0.007** | +0.279 | **+0.945 ± 0.005** | +0.728 |
| L4 | **+0.387 ± 0.014** | +0.300 | **+0.929 ± 0.011** | +0.752 |
| L5 | **+0.368 ± 0.012** | — | **+0.918 ± 0.014** | +0.722 |
| L6 | **+0.361 ± 0.016** | +0.275 | **+0.915 ± 0.009** | +0.715 |

---

## The gate, and its numbers

**Rule (pre-registered, §56a).** Block D fires only if at least one Block B calibration
subject reads *materially below* the model at L4 under the `linear` reader — mean below
(model mean − one seed sd) **and** bootstrap CI disjoint from the model's 3-seed range.

**Model at L4, `linear`:** per seed **0.3716 / 0.3993 / 0.3910**, mean **+0.3873**, seed
sd **0.0142**, range [0.3716, 0.3993].

| subject | test R² | 95% CI | train R² | Δ in seed sd | materially below? | within 1 sd? |
|---|---|---|---|---|---|---|
| T1 | +0.8826 | [+0.8804,+0.8846] | 0.885 | +34.85 | no | no |
| T3-50 | +0.3874 | [+0.3803,+0.3944] | 0.399 | +0.01 | no | **yes** |
| NLPIN-b | +0.3890 | [+0.3823,+0.3952] | 0.394 | +0.12 | no | **yes** |
| T6-frozen | +0.3809 | [+0.3740,+0.3877] | 0.391 | **−0.45** | no | **yes** |
| T6-perm | +0.3966 | [+0.3891,+0.4052] | 0.412 | +0.65 | no | **yes** |

`materially_below = []` → **`DO NOT FIRE — curve does not discriminate`**. Block D not run.

## One paragraph per pre-registered branch

**"T6 reads within one seed sd of the model at L4 under `linear` → the curve does not
discriminate; claims resting on it are withdrawn."** **FIRED, on both arms.** T6-frozen
−0.45 σ, T6-perm +0.65 σ. Both cells have valid train fits (0.391, 0.412), so this is a
reading, not a void. Claims resting on the **L4** value are withdrawn; §56i records that
the same instrument retains 14–80 σ of discriminating power at L1–L3, so the withdrawal is
site-specific rather than a retirement of the instrument.

**"At least one calibration subject reads materially below the model at L4 → Block D
fires."** **DID NOT FIRE.** Nothing read materially below; the only subject that separated
at all read far *above* (T1, +34.85 σ). Block D was not run and its stage is registered as
GATE OPEN against the recorded decision, not as a skipped stage.

**"Every subject including T6 reads near the model → the curve is degenerate; spend the
night on the Block B grid at more depths."** This is the branch that obtains, and the
extra depths were **already run**: every subject was scored at all seven sites from the
start, which is what made §56i's "the instrument works at L1–L3" visible at all.

**"The untrained transformer reads high at L4 → much of the rise is architectural."**
**DID NOT FIRE.** Untrained reads −0.001 (`linear`) / −0.238 (`mlp`) at L4 and near zero
at every depth. The rise is not architectural. It *does* read +0.630 on absolute position,
which is the set-composition leakage the centroid subtraction is there to remove — and the
untrained rows are the proof that it removes it.

**"`pos_vs_setmean` and `source_rel_xyz` give near-identical R² at L4 → the targets are not
separable."** **FIRED.** ≤0.083 R² apart at any in-context site.

## Block C — the centroid target

**c3, how the source is drawn** (quoted from `src/swm/generate.py`): uniform, no centrality
weighting — `centre = int(self.centres[self.rng.integers(len(self.centres))]` (:245),
`rows = self.rng.choice(pool, size=n, replace=False)` (:294),
**`source = int(self.rng.integers(n))`** (:309).

**c1**, 425 windows: source-to-centroid median **1,389 km** (IQR 822–1,889, range
124–3,656) against a typical member-to-centroid median of **1,361 km** — ratio **1.021**,
and **0.0%** of windows put the source within 100 km of the centroid. The "centroid is
secretly the source" confound is **refuted**.

**c2**: but the two displacement vectors overlap — per-axis correlation 0.698/0.732/0.661,
mean cosine 0.579, and source displacement predicts centroid displacement at **R² 0.488**.

**c4**: and the instrument cannot tell them apart — ≤0.083 (`linear`) / ≤0.059 (`mlp`) at
any in-context site, with the gap **widening with depth in favour of source-relative**.
Geometrically distinct; instrumentally identical.

## The T6 design decision (made and recorded before any Block B L4 number existed)

The brief's T6 rationale — "its rows carry no position, so any rise is mixing" — is **not**
delivered by the ladder's usual pin, which freezes only **3 of 64** dims and leaves 61 free
to learn position. That is §55e's vacuity failure. Both arms were therefore built:

| arm | pin | task acc | what it bounds |
|---|---|---|---|
| **T6-perm** | f=0.900, **3/64**; `S = normalise(X[perm] @ R.T)` — T1 with the city→position map shuffled | 0.8137 | "no *given* frame, same pin budget"; ladder-matched to T1/T3-50/NLPIN-b |
| **T6-frozen** | **64/64**; canonical T6 table, asserted bit-identical to `t58_common.get_table("T6_random")` | 0.6632 | "no position in the embedding **at all**", 60k steps |

Build witnesses: T6-perm row-norm RMS 0.15986 (the ladder's), signal fraction 0.900, frame
residual 3.1e−16, global linear reader on **true** coordinates +0.00031 and on the
**permuted** ones 1.000000. T6-frozen `pin_is_identity_on_full_space` 5.5e−15.

**What T6 does not bound:** the body can still learn to decode a random code — T6-frozen
reaches 0.663 adversarial accuracy — so neither arm is an absolute floor on what the
residual stream can contain. T6-frozen bounds *no position handed to the model*; the
untrained transformer bounds *architecture without learning*.

## What Block D would have measured, and why it is still worth building

`scripts/t60_blockD.py` is written, smoke-tested end-to-end on the untrained subject
(slope ≈ 4e−05, i.e. no consumption, as it should be), and parameterised by `--site`. It
displaces a city's activation along `pinv(A) @ Δy` for Δy = ±100/200/500/1000 km east and
north, continues the forward pass from that site, and regresses observed against expected
log-distance shift, with a matched-norm random-direction control and an
effect-on-other-tokens specificity check. It did not run because the gate said not to. If
it is run later, **L1 is the site to run it at** — that is where the instrument
discriminates — and the watcher already dispatches L4 and L1 both.
