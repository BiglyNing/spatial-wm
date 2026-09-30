# Implicit Spatial World Models from Distance Supervision

Can a transformer trained only on shortest travel distances recover an accurate
coordinate map it was never given?

**[`IMPLEMENTATION.md`](IMPLEMENTATION.md) is the working plan** — modules, schemas,
gates, and execution order. Read it first.

## Status

| phase | state |
|---|---|
| Env (`swm` conda env) | ✅ built — `conda activate swm` |
| GeoNames + Natural Earth download | ✅ `data/raw/`, hashes in `PROVENANCE.md` |
| City index (§3.1) | ✅ 22,879 cities from `cities15000`, 10 km dedup |
| Water mask + `wet_km` (§3.3) | ✅ **Gate G1 passes** (15/15 calibration tests) |
| Graph + generator (§3.2–3.3) | ✅ working, ~70 examples/s on a warm cache |
| Diagnostics (§3.4, Gate G2) | ✅ **Gate G2 passes at V=800** — see below |
| Splits A/B (§4.3) | ✅ `src/swm/splits.py` |
| Model (§4) | ✅ `src/swm/model.py` — 7/7 invariant tests incl. permutation equivariance |
| Training loop (§4.2) | ✅ `src/swm/train.py` — logs embedding PCA spectrum per step |
| Baselines (§5) | ✅ **Gate G3 passes** — oracle 100%, haversine 0% |
| Evaluation (§6) | ✅ adversarial triplets, margin + density stratification |
| Representation analysis (§7) | ⬜ not started |
| Intervention (§8) | ⬜ not started |
| Ablations (§9) | ◐ `winf` / `w0` control corpora generated |

**Corpora built** (all at V=800, radius 1500–6000 km, n ∈ [20,50]):
`main` 50k examples · `winf` 20k (W=∞, H4 control) · `w0` 20k (W=0, land only) ·
`v800` 6k (development).

**Gate status on `main`:** G1 ✅ (11/11) · G2 ✅ (80.6% pair repetition, within-pair
σ 0.1225) · G3 ✅ (graph oracle 100.0000%, haversine 0.0000%).

**Baseline to beat** (Split A, 12,283 adversarial triples): set-blind oracle at
**46.1%** adversarial triplet accuracy / **0.05886** log MSE, with 98.9% pair coverage.
On Split B the oracle and retrieval both collapse to chance (49.7% overall), which is
the §10 memorization defence working as designed.

## Quickstart

```bash
conda activate swm

# 0. pick a machine (see tools/README.md)
python3 tools/gpuscan.py

# 1. data (already done; re-run only to change the population threshold)
python3 scripts/download_data.py --cities cities15000

# 2. GATE G1 -- the coastline must be right before anything else means anything
pytest tests/test_water.py -v

# 3. a small corpus, to check the pipeline end to end
python3 scripts/build_dataset.py --smoke

# 4. GATE G2 -- the task must not have degenerated into a lookup
python3 scripts/diagnose.py --tag smoke

# 5. the real corpus (note --max-cities: see "vocabulary size" below)
python3 scripts/build_dataset.py --tag main --max-cities 800 --examples 50000 \
    --shard-size 10000 --radius-lo 1500 --radius-hi 6000 --n-min 20 --n-max 50
python3 scripts/diagnose.py --tag main
```

## Pilot result

30k steps (19 min, one Quadro RTX 4000) on the `main` corpus, **one seed**:

| Split A (held-out contexts) | adv. triplet | log MSE |
|---|---|---|
| set-blind oracle | 46.1% | 0.05886 |
| haversine | 0.0% | 0.05606 |
| **model** | **74.2%** | **0.02470** |

**+28.1 points over the set-blind oracle — H1 supported.** Embedding participation ratio
collapsed 13 → 4.98 against an intrinsic dimension of 3, which is the first evidence for
H2 and the geometry collapse §4 predicts.

Caveats: one seed (protocol wants ≥3), and Split B is *held-out pair / seen context* —
see §13 of IMPLEMENTATION.md before quoting either number.

## Vocabulary size — read this before generating a corpus

Running the proposal literally (all 22,879 cities, 300–3000 km windows) produces a corpus
where **a labelled pair essentially never recurs** (0.05% of pairs). Two things break:
the set-blind oracle degenerates to *exactly zero* error, so the paper's headline
"model beats the oracle" gap is undefined; and the §10 memorization defence — "the same
pair receives different labels in different examples" — is never exercised.

Shrinking the vocabulary fixes it. At `--max-cities 800` with 1500–6000 km windows,
71.6% of pairs recur, within-pair label spread rises from 0.9% to 7.2%, and the oracle
lands at MSE 0.0223 against haversine's 0.0565 — a real, beatable baseline. Detour mass
stays at ~24% either way, so the phenomenon itself is unaffected.

`scripts/sweep_corpus.py` reproduces the sweep; §3.6 of IMPLEMENTATION.md has the
sizing rule and the full table.

## The two gates

Everything downstream is conditioned on these, and both failures are silent — they
produce plausible-looking numbers rather than errors.

- **G1 (`tests/test_water.py`)** — the water mask is right. Öresund ≈ 4 km, Gibraltar
  ≈ 14, Dover ≈ 34, Bering ≈ 82; Panama traversable at W=50; a land pair exactly 0;
  the antimeridian not traversed the long way round. Also that the two water rules
  agree on a single crossing and diverge on a grazing route (Vancouver → Seattle:
  113 km cumulative, 42 km widest), which is the distinction `--water-rule` selects.
- **G2 (`scripts/diagnose.py`)** — the task is non-degenerate. Enough detour mass that
  the phenomenon is present, and enough per-pair label variance that the set-blind
  oracle cannot win by memorizing. §10 of the proposal notes this property **is not
  detectable after training**, which is why it is checked before.

## Layout

```
IMPLEMENTATION.md    the plan
configs/             run configs, pinned env
data/raw/            GeoNames + Natural Earth (hashed in PROVENANCE.md)
data/cache/          city index, water mask WKB, wet-pair sqlite cache
data/examples/<tag>/ generated shards + generation_summary.json
src/swm/             cities, geo, graph, generate  (model/train/probes to come)
scripts/             download_data, build_dataset, diagnose
tools/gpuscan.py     fleet GPU survey + host picker  (see tools/README.md)
tests/               G1 water calibration, graph invariants
runs/                per-run metrics and checkpoints
```

## Provenance discipline

Labels are a deterministic function of (GeoNames dump, Natural Earth file, edge rules,
seed). Every shard carries the city-index SHA256, the water-mask SHA256, and the edge
rules in its `.meta.json`. A shard that cannot name the water file that produced it is
unusable — do not "fix" a hash mismatch by deleting the check.
