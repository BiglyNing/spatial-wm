# Task 54 — live state  (updated 2026-09-06 ~05:55 EDT)

Resume from ARTIFACTS ONLY. Everything below is detached (`setsid`) and survives the
launching session. Scripts: `scripts/t54_{common,prep,blockA,blockB,launch,reportE}.py`.

## Launched, long pole first

| what | where | artifact | status |
|---|---|---|---|
| **C: t50_L60 seed1** 384×8 60k annealed | gpusrv09 dev0 pid 1769893 | `runs/t50_L60_transformer_seed1/` | training, ~1.08 it/s |
| **C: t50_L60 seed2** 384×8 60k annealed | gpusrv07 dev0 pid 2479862 | `runs/t50_L60_transformer_seed2/` | training, ~1.03 it/s |
| A: inversion ×7 subjects | gpusrv13,15,16,12,10,02,03 | `runs/sep06/t54_a/<subject>/_rows.jsonl` | running |
| B: encoder b1+b2 ×5 subjects | gpusrv04,05,06,08,14 | `runs/sep06/t54_b/<subject>/_rows_b{1,2}.jsonl` | running |
| E: behavioural, L60_seed0 | gpusrv14 | `runs/sep05/t53_e/L60_seed0/` | **DONE** |
| prep: 139 targets + truth | gpusrv13 | `runs/sep06/t54_targets/` | **DONE** (207 s) |

Logs: `logs/t54/*.log`, `logs/t50/t50_L60_seed{1,2}.*.log`.

## Decisions already taken (do not silently revisit)

1. **Horizon fixed at 60k, and that is forced by measurement.** t50_L60 seed0 ran
   384×8 for 60,000 annealed steps in **14 h 27 m** on an RTX 4000 Ada (gpusrv08,
   02:15:14 → 16:42:21, 0.867 s/step). Projected for the same 14.22M body:
   **240k = 57.8 h, 300k = 72.3 h** — 4–5× the whole budget. 60k is the longest annealed
   horizon that fits, and it is the horizon that makes the arm comparable to the
   `t39_d64` baseline that defines −2.181. The brief's "horizon where the loss flattens"
   is NOT reachable on this hardware and is reported as infeasible, not approximated.
2. **Block D is already on disk; re-running it was skipped as redundant.** The machine
   diff of `t39_d64_seed0` against `t50_L60_seed0` is exactly **3 real entries**
   (`model.d_model` 128→384, `model.n_layers` 6→8, `model.d_ff` 512→1536) plus 4
   schema no-ops. Schedule, horizon (60,000), warmup, lr, batch, weight decay, grad clip,
   corpus, edge rules and worker count are IDENTICAL. So `t39_d64_seed{0,1,2}` *is* the
   128×6 step control at the matched horizon, with 3 seeds. Spending ~9 GPU-h to
   reproduce it would have bought nothing; the two seeds went to arm C instead, which is
   what the brief says to prefer when wall-clock forces the choice.
3. **What the C launch actually buys.** §46 reports L60 at **1 seed** (gap −1.530)
   against a baseline seed sd of 0.503 — the exact single-seed weakness that failed P5.
   Seeds 1 and 2 make the load-bearing size contrast a 3-seed vs 3-seed comparison.
4. **`gpurun` is broken in this environment.** It `unshare -r`s into a user namespace
   where the NFS home is root-squashed, so `site-packages` disappears and every import
   fails. Not repaired; all Task 54 work is placed on hosts that do not need it.
   gpusrv11's GPUs are therefore unusable for this task.

## Correction to the brief, already verified

The brief's frozen reference **"row-norm RMS baseline 0.15986" is the value of the random
INIT, not of the trained table.** §37: the initialiser constant is `a = 0.15986` and "the
mean row norm has grown 0.177 → 0.399" by step 60,000. Measured on
`t39_d64_transformer_seed0`: **row-norm RMS = 0.40628**, median row norm 0.3989, and
§45's own table lists the trained centred row-norm mean at 0.4066. Using 0.15986 as the
a6 reference band would declare essentially every REAL row out of distribution and make
the guard vacuous. a6 therefore uses each subject's own measured table
(`t53_common.OODGuard`), and both values are reported.

## Frozen-value gate — PASSED

`scripts/t54_reportE.py` on the three baseline seeds reproduces **Procrustes 0.04658 ±
0.00207** (frozen 0.0466 ± 0.0021) and the pair-MLP null at **0.12142** (frozen 0.1214).
The behavioural instrument is the one that produced §49.

## First result already in hand (E2)

`L60_seed0` (14.22M body) vs `transformer_seed{0,1,2}` (1.20M), same annealed 60k horizon,
same 64 windows: Procrustes **0.0424 vs 0.0466 ± 0.0021** (−2.01 baseline seed sd),
travel:gc beta ratio **6.41 vs 5.38**, triangle-violation rate **0.0307 vs 0.0323**,
symmetry disagreement **0.0332 vs 0.0377**, path precision @eps=0.005 **0.463 vs 0.425**.
Every behavioural measure improves with an 11.9× body, while §46 has the same arm's
registration gap moving toward the FLOOR (−1.530 vs −2.181). Single large seed until
seeds 1–2 land; do not report as multi-seed.

## Next actions for a fresh session

1. `python scripts/t54_reportE.py` — re-aggregates E; picks up L60 seeds 1/2 automatically
   once `t53_blockE.py --subject L60_seed{1,2}` has been run on their `ckpt_final.pt`.
2. `python scripts/t50_score.py` on the new seeds at 30k/60k for the registration half.
3. Aggregate Block A: `runs/sep06/t54_a/*/_rows.jsonl` (one row per target × n_train × arm).
4. `scripts/stage_check.py` at the end.
5. Check the process table on gpusrv02–16 for orphans before finishing (§48: 143 orphaned
   workers held 109.8 GB for a week and produced no bad artifact).


---

## Update ~05:55 — Blocks A, B, E complete except where noted

**Written up in FINDINGS.md §50 (50a–50j).** Results, one line each:

- **a3 transfer: YES.** Strict test (held-out windows sharing median 12.6% of their cities
  with training): held-out ×1.111 against the model's own ×1.068 floor, 5.2× its own row,
  29× better than a random in-band vector. Transfer improves with n_train, but that sweep
  is confounded by rising overlap (19.6%→75.0%) — the strict number is the claim.
- **a1: inversion does NOT recover the trained row** (cos 0.43–0.56, while restarts agree
  with each other at 0.76–0.80). a1b's self-target control shows the map row→behaviour is
  not injective (untrained reproduces its own outputs to 2.3e−08 at cos 0.043).
- **a6: the `prox` arm settles it.** free 0.000 in-distribution, clip 0.013, prox 0.50 —
  and prox costs nothing (×1.113 vs ×1.111). Transfer is not an off-distribution artifact.
- **a5: NOT a chart.** Locally smooth (traverse ρ +0.51…+0.80) but globally structureless
  (grid ρ ≈ 0) — and the real table behaves identically. PR 16.8, dim₉₅ 33, MDS residual
  0.67 at 3 dims. Higher intrinsic dimension than the table it came from.
- **a4: routing transfers, attenuated.** inv_water detour slope +0.323 (r +0.539) over 3
  seeds vs −0.53 for a random vector and +0.585 for a real row. L60 at +0.600 / r +0.874.
- **b3 verdict: b1 SUCCEEDS + b2 FAILS**, 4 subjects out of 4. Held-out region is
  indistinguishable from a random vector (× null 0.87–1.18). Direction does not matter.
- **Method validation PASSES** (50i): pinned frame recovered at r≈0.95 per axis,
  1,612 km median after one global scale; the trained-model control returns noise.
- **E2 fires** on the existing large seed; **E1 pending** the new seeds' checkpoints.
- **106 orphaned workers / 106.4 GB cleared** (gpusrv03/07/08/09), training unaffected.

## Still running / still pending

| what | where | ETA |
|---|---|---|
| `t50_L60` seed 1 (Block C) | gpusrv09 dev0 | 60k at ~16:50; 30k ckpt ~09:45 |
| `t50_L60` seed 2 (Block C) | gpusrv07 dev0 | 60k at ~17:05; 30k ckpt ~10:00 |
| Block A main sweep, `L60_seed0` | gpusrv03 dev0 | ~06:40 (slowest subject; 384×8) |
| expanded barrier targets (34 water + 34 land) | 7 hosts | ~06:10 |

**A fresh session should:** (1) `python scripts/t54_reportA.py`, `t54_a5.py`,
`t54_reportB.py`, `t54_reportE.py`, and `t54_a4.py --subject <s> --arm clip` to re-aggregate
— all are idempotent and read only artifacts; (2) once the new seeds pass 30k, run
`scripts/t50_score.py` on them for E1's registration cell and `scripts/t53_blockE.py
--subject L60_seed{1,2}` (112 s each) for E2 at 3 seeds; (3) `scripts/stage_check.py`.


## Update ~06:45 — interactive work complete; two things continue detached

1. **`t50_L60` seeds 1 and 2 are still training** (gpusrv09 / gpusrv07, ~1.15 / 1.13 it/s,
   stall 0.1–0.2%). 30k checkpoints ~09:45–10:00, 60k ~16:50–17:05.
2. **`scripts/t54_watch_CD.sh` is running detached on gpusrv13** and will, on its own,
   score each new seed's 30k and 60k tables for registration (E1) and run the §49
   behavioural set on each final checkpoint (E2 at 3 seeds), then re-aggregate
   `t54_E.json` and exit. Log: `logs/t54/watch_CD.log`. It polls every 10 min with a 16 h
   deadline and every unit is idempotent, so restarting it is free.
   *Bug caught before it mattered:* the first version omitted `--out`, so `t50_score.py`
   would have written `t50_score.json` instead of the per-step name the existence check
   looks for, and the loop would have re-scored the same checkpoint forever.

`scripts/stage_check.py --quiet` exits 0 — no stale stage anywhere in the project.
All Task 54 report scripts are idempotent and read artifacts only:
`t54_reportA.py`, `t54_a5.py`, `t54_a4.py --subject <s> --arm clip`, `t54_reportB.py`,
`t54_reportE.py`, `t54_pincheck.py`.
