# Handoff — next work block

**Context.** Work in `/bigtemp/rnx2bc/spatial-wm` with `conda activate swm` (torch
2.5.1+cu121, shapely/pyproj/geopandas installed). Read `IMPLEMENTATION.md` first — it is
the plan of record. Phases 1–5 are built and gated: **G1** (`pytest tests/test_water.py`),
**G2** (`scripts/diagnose.py`), **G3** (`scripts/run_baselines.py`, graph oracle
100.0000% / haversine 0.0000%) and **G4** (`nullctl`: detour ≡ 1.0, haversine MSE ≡ 0)
all pass. `pytest tests/` gives **56 passing tests**. Six corpora under `data/examples/`:
`main` (50k, V=800, W=50 km), `winf`, `w0`, `nullctl`, `v800`, `smoke`.

**The five prerequisites listed in the previous handoff are done.** §13 of
`IMPLEMENTATION.md` carries the numbers. Summary of what changed and what it changed:

1. **Unreachable-position handling** — decided and implemented in `src/swm/recover.py`.
   Default `strategy="component"` restricts a reconstruction to the source's connected
   component and returns an `ExclusionReport` that must be quoted with any result;
   `strategy="weighted"` (weighted SMACOF over an explicit missing-entry mask) is the
   retained alternative. `triangle_violation_rate` and `on_path_candidates` skip
   unjudgeable entries and report how many. `scripts/diagnose.py` now prints the
   exclusion budget per corpus (29.0% of slots, 71.4% retained on `main`).
2. **Water- vs graph-determined key** — `evaluate.water_determined_mask`, stored in a
   **sidecar** beside each frozen triplet file so the frozen bytes are never rewritten.
   `evaluate()` emits `by_barrier` whenever the key is present.
3. **Pair MLP** — `baselines.PairMLP` + `scripts/train_pair_mlp.py`, budget-matched to
   +0.2%, three seeds trained, embedding tables saved for §7.
4. **Split B doubly-held-out column** — `split_B_heldctx`, a third frozen triplet set;
   `run_baselines.py`, `train_model.py`, `train_pair_mlp.py` and `score_seeds.py` all
   report three columns.
5. **Three seeds** — `main_pilot_seed{0,1,2}`, aggregated by the new
   `scripts/score_seeds.py` into `runs/main_pilot_summary.json`.

**Headline, now quotable with error bars.** Split A adversarial triplet accuracy
**74.7% ± 0.6%**; scored against the decision-optimal set-blind ceiling on the subset
where that ceiling is defined, **75.7% ± 0.6% vs 52.7%, +23.0 points**, jointly with
overall accuracy 96.9% ± 0.1% vs 93.7%. Log MSE 0.02424 ± 0.00042, 59% below the
mean-based oracle. H1 supported at three seeds.

---

## Three findings that change how §7 must be written

These came out of the five tasks and are more consequential than the tasks themselves.

### 1. The embedding-table collapse is not evidence of a world model

The transformer's embedding participation ratio is **4.79 ± 0.56**. The *set-blind* pair
MLP's is **5.04 ± 0.62** — indistinguishable. A low-dimensional collapse of the embedding
table is therefore something distance regression produces on its own, not a signature of
set-awareness. §7.1's effective-dimensionality result must be reported with the pair-MLP
figure beside it, and the §7.2 probe grid must be run on
`runs/main_pairmlp_seed{0,1,2}/embedding_table.npy` through the identical pipeline before
any probe result on the transformer is interpreted. If the pair MLP also decodes to 3D
position, the claim available is "distance regression yields coordinates", not "the
transformer induced a world model".

### 2. The model's barrier advantage inverts against per-stratum ceilings

27.4% of Split-A adversarial triples are water-determined. Raw model accuracy is higher
there (76.9% ± 1.0% vs 73.9% ± 0.4%), which is the direction the previous handoff
reported. But the two strata are **not equally predictable to a set-blind method**: the
decision-optimal ceiling is 60.7% on water-determined triples and 49.7% on
graph-determined ones. Measured against its own ceiling the model is **+16.2** on
water-determined and **+24.3** on graph-determined — the surplus over set-blindness is
*larger* on the graph stratum. Compute the ceiling within the stratum; never pool it.

Two further corrections to the previous handoff's prototype numbers, both measured on the
frozen Split-A set at three seeds: the water-determined share is 27.4% (not 25.9%), and
the advantage is **not** strongest on the hardest triples — it is ~0 in the two smallest
margin quartiles and +8.5 points in the largest (see the §13.3 table). Part of the
aggregate gap is a margin difference (median 0.266 vs 0.254), so the difficulty confound
is only partly ruled out.

### 3. Split B's 86% was carried by context familiarity

Held-out pair / **seen** context: 85.6% ± 0.4%. Held-out pair / **held-out** context:
**76.8% ± 0.9%** — 8.8 points lower, and roughly level with Split A. Both are real
results answering different questions, and both must appear. The doubly-held-out column
has only **190 adversarial triples** (binomial s.e. ≈ 3.6%), because a triple needs two
held-out destinations inside one held-out example; quote it with its n and do not compare
its decimals.

---

## Next: §7, in this order

1. **`probes.py` (§7.2).** Linear *and* matched-budget MLP probe on every target; the
   reported quantity is the gap. All three controls are mandatory — disjoint fit/eval
   city sets above all, untrained-model baseline, shuffled-label control. Procrustes with
   scaling before scoring coordinate targets. Run every probe on the pair-MLP table too
   (finding 1). Do not report the layer-0 nulls for source-relative targets as results:
   they are excluded by construction (§7.2 table).
2. **`recover.py` assembly (§7.1).** The missing-entry core is written and tested; what
   remains is the behavioural distance matrix (n forward passes per subset), the
   distance-matrix correlations, Isomap, and Procrustes against real coordinates. §9.2
   requires a **third** correlation against travel distances regenerated at W=∞ — without
   it, "barrier structure entered the representation" does not follow.
3. **`intervene.py` (§8).** A always; B only if the linear gap is small; C last, with the
   edit-norm and random-direction controls.

`scripts/score_seeds.py` re-scores existing checkpoints against whatever annotations the
frozen triplet sets have gained, without touching the triples. Run it after any new key
is added rather than retraining.

---

## Open decisions — still unanswered, still the user's call

I could not reach the user in this session (the question tool was unavailable), so both
remain open and nothing was decided unilaterally. Recommendations attached.

**RQ4 selection effects.** Three compound: the `disconnected` filter rejects 61% of
attempts and skews the accepted corpus 2:1 toward dense regions (22.6% / 32.9% / 44.5% by
centre stratum, from an index that is equal thirds by construction); top-800-by-population
underweights the Americas (longitude-band counts 122 / 222 / 456 versus 5935 / 9048 / 7896
at V=22,879); and `density_stratum` records the *window centre's* stratum while the centre
lands in the sampled subset only ~36% of the time.
*Recommendation:* re-key the RQ4/H5 stratification onto the subset's own `median_nn_km`,
which is **already recorded on every example** — that repairs the one part that is a
genuine measurement error, requires no regeneration, and keeps every corpus, frozen
triplet set and trained seed valid. Document the filter and population skew as a §6.4
caveat. Full spatially-stratified regeneration is the clean alternative but invalidates
the frozen triplet sets, the baseline table and all three seeds.

**Reachability head.** §9.2 shows water's dominant effect is severing connections
(blocks ≥1 edge in 97% of examples, causes unreachability in 59%), and masking discards
that signal entirely. An auxiliary binary head would supervise the ~29% of currently
unsupervised positions and supply exactly what §7.2 wants to probe for (connected-
component identity). It deviates from the §4 objective as specified.
*Recommendation:* train it as a **separate** run (`main_reachhead_seed{0,1,2}`, ~1 GPU-hour)
and keep the §4 objective as the headline, so the deviation is an ablation with a
comparison rather than a change to the number being reported.

---

## Cautions

- **Never quote the mean-based `SetBlindOracle` as a ceiling on an ordering metric.** It
  is provably optimal under squared error only, and scores 46.1% — below chance — on
  adversarial triplets. Use `SetBlindTripletOracle` (52.7%) for ordering and
  `SetBlindOracle` (0.05886 log MSE) for regression. See §5.2.
- **52.7% is not an unconditional ceiling.** A set-blind method that always answers the
  opposite of great-circle ordering scores 100% adversarial and ~9% overall. Always
  report adversarial and overall accuracy jointly so that degenerate strategy is visibly
  excluded.
- **Compute the ordering ceiling within whatever stratum you are reporting.** A pooled
  ceiling attributes a property of the stratification to the model (finding 2).
- **Score model and ceiling on the covered subset only** — the ceiling is undefined for
  24.3% of triples where the three cities never co-occurred in training.
  `SetBlindTripletOracle.covered_mask` gives the mask; `score_seeds.py` already does this.
  Measured: model 75.7% covered vs 71.7% uncovered, so mixing them understates the gap.
- **The frozen triplet sets in `runs/baselines_main/` must not be regenerated** —
  cross-run comparability depends on every model being scored on the identical exam. New
  annotations go in `triplets_<split>.strata.npz` sidecars; `TripletSet.save_strata`
  enforces this and `tests/test_evaluate.py` asserts the frozen bytes are unchanged.
- **Do not resolve a provenance hash mismatch by deleting the check.** Every shard carries
  the city-index and water-mask SHA256, and `cities.load_for_corpus` re-checks the city
  index before the barrier key is computed against it. A mismatch means the corpus was
  built against different inputs and must be regenerated.
- **Never read the readout head at unreachable positions.** It emits a mean of 2,927 km
  where the truth is infinity. Use `recover.reconstruct` and report its `ExclusionReport`.

## Machine note

`gpusrv11`'s fourth GPU dropped off the bus partway through this session and CUDA is now
unavailable host-wide there (`cudaGetDeviceCount` → error 101; `nvidia-smi` shows only 3
of 4 GPUs and all are idle). It needs a driver reset by someone with root. All three
transformer seeds finished before that; the pair-MLP seeds were completed on `gpusrv07`
(4× RTX 4000 Ada, idle). `/bigtemp` is NFS and visible from the other hosts, so
`ssh gpusrv07 'cd /bigtemp/rnx2bc/spatial-wm && …'` works — note the `cd`, the remote
shell starts in `$HOME`.
