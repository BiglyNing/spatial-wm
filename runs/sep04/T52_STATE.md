# Task 52 — state, for a session with no memory of this one

Everything below is readable from artifacts alone. `python3 scripts/stage_check.py` exits 0.
The write-up is FINDINGS.md **§48**; `runs/sep04/t52_report.json` assembles every unit into
one file without recomputing anything.

**Read the banner first.** Every figure and number in §48 is an **ILLUSTRATION, NOT A
GLOBAL-STRUCTURE TEST**. UMAP discards global structure by construction and cannot
distinguish T1 from T3 from the model. This reverses §47f's "no UMAP anywhere" decision on
purpose: §47f wanted a discriminating figure, §48 wanted to see local structure.

## DONE

| unit | artifact | note |
|---|---|---|
| colouring vars | `runs/sep04/t52_vars.npz` | 10 colourings, frozen and hashed; every later stage reads identical bytes. Appearance counts come from Task 51's `t51_replay_merged/tally_ALL.npz` |
| PC1 question | `runs/sep04/t52_pc1.json` | **PC1 is not exposure.** Also the local/linear exposure ceilings and the geography floor |
| UMAP sweep | `runs/sep04/t52_umap/*.{json,npz}` (414 cells) | 4 n_neighbors × 3 min_dist × 2 metrics × 10 tables at umap_seed 0; +3 umap seeds on model/null/T6; +a second param-matched null over the full grid; +3 width-matched nulls at the representative cell |
| figures | `runs/sep04/t52_figs/f1..f6*.png` (7) | provenance tuple + ILLUSTRATION banner on every one |
| clusters | `runs/sep04/t52_clusters.json` | HDBSCAN over stored layouts; cluster count is a parameter (2–136 for one table) |
| null comparison | `runs/sep04/t52_nullcmp.json` | the §48d result: null region purity above the model's 3-seed max at 22/24 cells |
| report | `runs/sep04/t52_report.json` | rebuild with `python3 scripts/task52_umap.py manifest` |

## Headline results

* **PC1 is not exposure frequency** (r = +0.072 window, +0.110 on-path; ρ = +0.113, +0.216).
  25.7% of the table's variance is still unidentified.
* **No claim that the table encodes exposure beyond position survives.** T7 — a function of
  position alone — reaches linear R² 0.682 on window count, above the model's 0.132; the
  64-dim linear R² measures function-class richness, not exposure. On the comparable local
  instrument the model is **below** the true-position floor on all three counts.
* **The pair-MLP null's local map is cleaner than the model's**, replicated on a second
  training run and on §46's three width-matched nulls. Direction is the opposite of what
  the brief anticipated.
* **T6 is load-bearing, but not for the stated reason.** UMAP invents no *visible*
  structure here — T6 and untrained are featureless discs at all 24 settings. The artifact
  it catches is numerical: HDBSCAN cuts that disc into up to 47 pieces, all at the
  one-big-blob region-purity floor of 0.409. See §48g and the §13 corrections row.

## Code added

`scripts/task52_umap.py` (subcommands `vars`, `pc1`, `embed`, `sweep`, `figs`, `clusters`,
`nullcmp`, `manifest`, `table`); `scripts/stage_check.py` gains seven Task 52 stages.

## Environment — READ BEFORE RE-RUNNING

`umap-learn` 0.5.12 + `numba` 0.67.0 + `llvmlite` 0.49.0 + `pynndescent` 0.6.0 were installed
into the **`swm` conda env**. `numpy` 2.4.6, `scipy` 1.17.1, `scikit-learn` 1.9.0 and
`torch` 2.5.1 were **not** changed.

A first attempt installed into base, which put **scikit-learn 1.9.0 into `~/.local`** —
that directory is first on `sys.path` for *every* Python 3.11 process on this machine,
including the `swm` env, so it would have silently shadowed the project's sklearn. It was
uninstalled and the leftover package directories deleted; `~/.local/lib/python3.11/
site-packages` is now empty. **Do not `pip install` from the base env in this project.**

## To rebuild any unit

```
python3 scripts/task52_umap.py vars          # then, in order:
python3 scripts/task52_umap.py pc1
python3 scripts/task52_umap.py sweep --workers 30      # ~15 min, CPU only
python3 scripts/task52_umap.py clusters
python3 scripts/task52_umap.py nullcmp
python3 scripts/task52_umap.py figs
python3 scripts/task52_umap.py manifest
python3 scripts/task52_umap.py table         # prints the headline table, computes nothing
python3 scripts/stage_check.py
```

## NOT DONE

* ~~The figures were never looked at.~~ **Now done.** They were opened in a later session;
  §48g records the three claims that did not survive it (the T6 premise, f2's caption, and
  f5's clipped caption). Captions are fixed and the figures regenerated.
* Why the null's local map is cleaner than the model's — §48d states it, explains nothing.
* Whether the table encodes exposure *conditional on* position (a mediation question).
* PC1 remains unidentified after eight candidates.
