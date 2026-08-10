# Handoff — next work block

**Context.** Work in `/bigtemp/rnx2bc/spatial-wm` with `conda activate swm` (torch 2.5.1+cu121, shapely/pyproj/geopandas installed). Read `IMPLEMENTATION.md` first — it is the plan of record and already contains four corrections made against the original proposal (§3.6 vocabulary sizing, §5.2 two set-blind oracles, §9.1 the H4 control, §9.2 water/disconnection). Phases 1–5 of that doc are built and gated: **G1** (water-mask calibration, `pytest tests/test_water.py`), **G2** (`scripts/diagnose.py`, task non-degenerate), **G3** (`scripts/run_baselines.py`, graph oracle 100.0000% / haversine 0.0000%), and **G4** (the `nullctl` corpus: detour ≡ 1.0, haversine MSE ≡ 0) all pass. Six corpora exist under `data/examples/`: `main` (50k examples, V=800 cities, W=50 km), `winf` (20k, W=∞), `w0` (20k, W=0), `nullctl`, `v800` (6k, development), `smoke`. One training run exists, `runs/main_pilot_seed0` — 30k steps, 19 min, scoring **74.2%** adversarial triplet accuracy against a **52.7%** decision-optimal set-blind ceiling and **0.02470** log MSE against the mean-based oracle's 0.05886. `pytest tests/` gives 30 passing tests. §7 (`probes.py`, `recover.py`) and §8 (`intervene.py`) are not written; the five tasks below must land before they do, because each one changes what those analyses would mean.

---

## 1. Unreachable-position handling — prerequisite for `recover.py`, do first

29% of destination slots in accepted examples are unreachable (98.5% of examples contain at least one). They are stored as `log_dist = NaN` with `valid = False` and masked out of the loss, but the token remains fully visible to attention and **the shared readout head still emits a value there** — measured mean 2,606 km against a ground truth of infinity, i.e. unsupervised extrapolation. §7.1's behavioural reconstruction (run the frozen model n times tagging each city as source, assemble the full predicted distance matrix, run MDS) would therefore be fed ~29% invented entries and would produce a silently distorted arrangement — no error, just a wrong map. Before writing `recover.py`, decide and implement: restrict the reconstruction to the largest connected component per source, or carry an explicit missing-entry mask into an MDS that supports it; either way report the excluded fraction. The same caution applies to the triangle-inequality violation rate and the path-recovery test in that section, both of which assume finite distances.

## 2. Water-determined vs graph-determined stratification in `src/swm/evaluate.py`

Add a permanent stratification key alongside the existing `margin_bins` and `by_stratum`. Method: for each triple, rebuild that **same** subset's graph with `EdgeRules(k=6, alpha=3.0, w_km=inf)` and re-run Dijkstra; if the b/c ordering flips relative to the W=50 label, the triple is **water-determined**, otherwise **graph-determined**. Already prototyped and validated: 25.9% of adversarial triples are water-determined, and the pilot model scores **80.4%** on them versus **74.8%** on graph-determined, with the difficulty confound ruled out (median margins 0.272 vs 0.261; the advantage holds within 3 of 4 margin quartiles, most strongly on the hardest — 79.7% vs 63.5%). This matters beyond a nicer table: §7.1 infers that better agreement between embedding distances and travel distance indicates *barrier* structure, but most travel-vs-straight-line disagreement is network sparsity, not water (see §9.2), so that inference does not follow without this control.

## 3. Pair MLP baseline in `src/swm/baselines.py`

The one remaining §5 baseline: its own embedding table, `MLP([e_i ; e_j]) → log distance`, parameter budget matched to `SetTransformer`. It is set-blind, so it is bounded by the same ordering ceiling and will not be competitive on adversarial triplets — its real value is for §7. Run its embedding table through the identical PCA and probe pipeline, because if a set-blind pair MLP *also* recovers coordinates, the claim "the transformer induced a world model" weakens to "distance regression yields coordinates," and you want that answer before interpreting any probe result.

## 4. Split B doubly-held-out column

`scripts/run_baselines.py` currently builds the Split B triplet set from `np.arange(corpus.n_examples)`, which includes training examples. The *pair* is never supervised, but the surrounding *context* may be familiar — so the reported 86.0% is **held-out pair / seen context**, not held-out pair in a held-out context, and that partly explains why Split B exceeds Split A. Add a third variant restricted to `spec.eval_example_idx` and report all three columns rather than replacing the existing one.

## 5. Three seeds

`python scripts/train_model.py --tag main --run pilot --steps 30000 --seed {1,2}` — 19 min each, runnable concurrently on separate GPUs. The protocol requires ≥3 seeds per headline number and only `seed=0` exists, so nothing above should be quoted with error bars yet. `gpusrv11` has 4× Quadro RTX 4000 (8 GB); `tools/gpuscan.py` will find better hosts (gpusrv03–09 and 17 carry RTX 4000 Ada, 20 GB). Note the eval trajectory plateaus at ~74% from step 16k, so the remaining 26% error is capacity-bound, not undertraining — the §9 depth-vs-hop-count sweep is the informative follow-up, not longer runs.

---

## Open decisions — ask the user, do not decide unilaterally

**RQ4 selection effects.** Three now compound: the `disconnected` filter rejects 61% of attempts and skews the accepted corpus 2:1 toward dense regions (accepted examples by centre stratum: 22.6% / 32.9% / 44.5%, from an index that is equal thirds by construction); taking the top 800 cities by population underweights the Americas (longitude-band counts 122 / 222 / 456 versus a balanced 5935 / 9048 / 7896 at V=22,879, minimum population 658,831); and `density_stratum` records the *window centre's* stratum while the centre lands in the sampled subset only ~36% of the time. None invalidates a result, but together they mean "sparse regions" reads as "sparse regions that survived filtering." Either accept and document as a §6.4 caveat, or switch generation to a spatially-stratified subsample.

**Reachability head.** §9.2 establishes that water's dominant effect is severing connections (blocking ≥1 edge in 97% of examples, causing unreachability in 59%) and that this signal is entirely discarded by masking. An auxiliary binary reachability head would recover ~29% of currently-unsupervised positions and would supply exactly what §7.2 wants to probe for (connected-component identity). It deviates from the §4 objective as specified, so it is the user's call.

## Cautions

- **Never quote the mean-based `SetBlindOracle` as a ceiling on an ordering metric.** It is provably optimal under squared error only, and scores 46.1% — below chance — on adversarial triplets. Use `SetBlindTripletOracle` (52.7%) for ordering and `SetBlindOracle` (0.05886 log MSE) for regression. See §5.2.
- **52.7% is not an unconditional ceiling.** A set-blind method that always answers the opposite of great-circle ordering scores 100% adversarial and ~9% overall. Always report adversarial and overall accuracy jointly so that degenerate strategy is visibly excluded.
- **The frozen triplet sets in `runs/baselines_main/` must not be regenerated** — cross-run comparability depends on every model being scored on the identical exam.
- **Do not resolve a provenance hash mismatch by deleting the check.** Every shard carries the city-index and water-mask SHA256; a mismatch means the corpus was built against different inputs and must be regenerated.
- When comparing the model against the ordering ceiling, score both on the **covered** subset only (the ceiling is undefined for 24.3% of triples where the three cities never co-occurred in training). Measured: model 75.3% covered vs 70.8% uncovered, so mixing them understates rather than inflates the gap.
