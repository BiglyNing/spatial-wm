# Task 51 — state, for a session with no memory of this one

Everything below is readable from artifacts alone. §47n and §47o of FINDINGS.md audit the first
pass against the brief: **six** items were missing, substituted or wrong and are now all
filled; three changed a reading (the barrier variable, the travel variable, and a residual
diagnostic that was vacuous as first written). `stage_check.py` exits 0. There are no known
outstanding items.

Everything below is readable from artifacts alone. `python3 scripts/stage_check.py` exits 0
as of 2026-09-04 05:4x; the write-up is FINDINGS.md §47, and `runs/sep04/t51_report.json`
assembles every unit's artifact into one file without recomputing anything.

## DONE — all four blocks complete

| unit | artifact | note |
|---|---|---|
| A replay | `/tmp/rnx2bc_swm/t51_replay_v2/shard{000..023}.npz` | **local disk on gpusrv11, expendable** — 24 shards × 100,000 accepted. v1 is alongside in `t51_replay/` and is element-for-element identical on win/lab/path (same RNG seeding); v2 adds `labsum` |
| A merge | `runs/sep04/t51_replay_merged/{tally_ALL,tally_A,tally_B}.npz` + `manifest.json` | **durable.** 2,400,000 examples; groups A/B are 1.2M each and independent. Schema **v2**: also carries `labsum`, the per-pair sum of log labels |
| A design | `runs/sep04/t51_blockA_design.npz` + `.json` | banded pair sample, 2 replicates, + the 4 cliff bands |
| A fits, proxy arm | `runs/sep04/t51_a_fit/*__ALL.json`, `*__{A,B}.json` | model s0/s1/s2, T1, T3, T6, untrained, pinned complement, and s0 against tally halves |
| A fits, **label arm** | `runs/sep04/t51_a_fit/*__ALL__label.json` (5) | routing's travel column filled by the corpus label, not the global-graph proxy — **§47o, the one to quote** |
| travel check | `runs/sep04/t51_travelcheck.json` | proxy vs label, Spearman 0.77–0.90 within band |
| B figures | `runs/sep04/t51_figs/*.png` (7) + `t51_blockB.json` | b1, b2, b3 (2D+3D), b4, b5, b6 |
| C1 mds | `runs/sep04/t51_c1/*.json` (11) | dims {2,3,4,6,10,20}, classical + SMACOF + Isomap |
| C2 tables | `runs/sep04/t51_c2_tables.json`, `t51_tables/{T7_redundant,T8_nonlinear,T8_hi}.npy` | frozen, hashed |
| C2 score | `runs/sep04/t51_c2/*.json` (11) | via `t48_score.score_table_at`, no parallel scorer |
| C3 global | `runs/sep04/t51_c3/*.json` (11) | fit all 9,521 / score all 9,521, 3 probe seeds each |
| D1 metrics | `runs/sep04/t51_d1_metrics.json` | `stored` = read from summary.json; `computed` = what it did not carry |
| D2 probe km | `runs/sep04/t51_d2/*.json` (11) | §7.2's km residual, per region, both fold designs |
| D3 ceiling | `runs/sep04/t51_d3/shard{000..007}.json` | 8/8 complete, 2,000 examples, 3,979 adversarial triples |
| C2 coherence | `runs/sep04/t51_c2_coherence.json` | T7/T8 on the 9-point sweep; **none has a finite coherence length** |
| A barrier (real) | `runs/sep04/t51_a_barrier/*.json` (5) | great-circle water crossing, bands < 3,000 km; supersedes the same-landmass proxy in §47d |
| A residuals | `runs/sep04/t51_a_residuals.json` + `t51_figs/a_residuals_vs_distance.png` | 200 bins against a 40-knot basis |
| C1 scree | `runs/sep04/t51_figs/c1_mds_scree.png` | figure for §47g's numbers |
| D final losses | `runs/sep04/t51_d_final_losses.json` | train **and held-out**, 3 seeds |
| report | `runs/sep04/t51_report.json` | rebuild with `python3 scripts/t51_report.py` |

## Code added

`scripts/t51_replay.py` · `t51_merge_replay.py` · `t51_blockA.py` · `t51_blockB.py` ·
`t51_blockC.py` · `t51_blockD.py` · `t51_gapfill.py` · `t51_report.py`; `swm/frames.py` gains `random_R7`,
`table_redundant` (T7), `smooth_warp` / `warp_inverse` / `table_nonlinear` (T8);
`scripts/stage_check.py` gains the eleven Task 51 stages.

## To rebuild any unit

```
python3 scripts/t51_blockC.py tables                      # T7/T8, then
python3 scripts/t51_blockC.py {score,mds,global} --table NAME
python3 scripts/t51_blockD.py d1
python3 scripts/t51_blockD.py d2 --table NAME
python3 scripts/t51_blockD.py d3 --shard N --nshards 8 --examples 250
python3 scripts/t51_blockB.py all
bash .scratch/t51_launch_replay.sh                        # only if the tally is lost
python3 scripts/t51_merge_replay.py
python3 scripts/t51_blockA.py design
python3 scripts/t51_blockA.py fit --table NAME --group {ALL,A,B} [--travel-source label]
python3 scripts/t51_travelcheck.py --examples 3000
python3 scripts/t51_gapfill.py {barrier,residuals,scree,loss}
python3 scripts/task46_a2_coherence.py --extra T7_redundant=runs/sep04/t51_tables/T7_redundant.npy \
    T8_nonlinear=... T8_hi=... --out runs/sep04/t51_c2_coherence.json
```

`t51_blockA.py fit` needs `runs/sep04/t51_replay_merged/tally_<group>.npz`, which is on
/bigtemp and does not depend on the /tmp shards surviving.

## NOT DONE — deliberately out of scope (brief §6)

Behavioural reconstruction; the causal intervention / synthetic-embedding sweep (Block B's
effective-subspace results were its prerequisite and are now available); duplicate-coordinate
tokens; the 300k-step extension.

## Open, and now sharply posed

* **PC1.** 25.7% of the trained table's variance, r = −0.033 with remoteness, +0.038 with
  latitude, −0.028 with longitude, 0.107 with the best true coordinate axis. Unidentified.
* **DEGREE's dominance.** Per-city appearance totals are the largest family in the GBM at
  every distance band. Training-dynamics artifact or representational fact is undecided;
  the untrained control cannot decide it, having received no gradient.
* **Causality.** §47's mechanism claim is associational. The synthetic-embedding sweep is
  the next instrument.
