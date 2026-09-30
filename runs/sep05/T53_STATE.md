# Task 53 — causal intervention. STATE (resume from artifacts alone)

Host gpusrv11. Env: /u/rnx2bc/.conda/envs/swm/bin/python. GPUs via `scripts/gpurun`
(§44a dead-card mask; without it cuInit dies with error 101).

## Code
- `scripts/t53_common.py`   subjects, forward pass with substituted embeddings, direction
                            bases, OOD guard, atomic/incremental IO.
- `scripts/t53_prep.py`     64 windows -> true travel matrix T, onpath counts, gc.
- `scripts/t53_prep_pred.py` predecessor matrices (e5 ground truth), separate files.
- `scripts/t53_blockB.py`   b1 b2 b3 b4  (`--unit all`)
- `scripts/t53_blockC.py`   substitution + interpolation
- `scripts/t53_blockE.py`   behavioural matrix, e1-e5
- launchers: `scripts/t53_launch_{B,C,E}.sh`

## Artifacts
- `runs/sep05/t53_windows/win_*.npz`  ids, source_pos, T, onpath, gc, latlon, region,
  log_dist, valid, swin.  `pred_*.npz` predecessors.  `_selfcheck.jsonl` label residual.
- `runs/sep05/t53_b/{b1,b2,b3,b4}/<subject>/`  per-context / per-city / per-window npz
- `runs/sep05/t53_c/<subject>/pair*.npz`, `_progress.jsonl`
- `runs/sep05/t53_e/<subject>/win*.npz`, `_rows.jsonl`
- logs in `logs/sep05/`

Every unit skips an output that already exists, so re-running a launcher resumes.

## Facts established during setup (already load-bearing)
1. The wet cache is keyed on the FULL 23,224-row frame via `global_id` (§19). Passing
   vocabulary row indices silently returns another city pair's water. With the correct
   keying the rebuilt travel matrix reproduces the production labels to 4.7e-07
   (float32) on 58 of 64 windows; the other 6 differ by <=0.094 in log because
   `cap_mode='winlocal'` needs the window's POOL, which a frozen eval example does not
   carry (§51 D's documented approximation). Reachability matches exactly on all 64.
   Same hazard applies to `city_coast_dist_wd.npz` and `city_landmass_full_wd.npz`.
2. The brief's row-norm RMS 0.15986 is the random INIT's (§42's `a`), not the trained
   table's. Trained t39_d64 seed0 measures 0.40628. Sweeps use each subject's own RMS.
3. Nearest OTHER real embedding row: median 0.187 = 0.46 RMS, p99 0.319 = 0.79 RMS.
   So |t| <~ 0.4 RMS is inside the real-row neighbourhood; +-3 RMS is far outside and
   the response saturates there. b5 marks every measurement accordingly.
4. Centre split reproduces: 8,569 training centres, sha b11faccc43e2d0dd.
5. No orphaned workers at session start (29 procs, all editor/shell infra).
