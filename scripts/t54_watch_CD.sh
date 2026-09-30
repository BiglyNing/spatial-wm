#!/bin/bash
# Task 54 Blocks C/D -- SCORE THE NEW SEEDS AS THEIR CHECKPOINTS LAND.
#
# §45b lost a night to a gate that never re-fired: the manifests arrived after the parent
# had exited, so "gate not yet satisfied" and "gate satisfied, stage never ran" looked
# identical from outside. This watcher exists so that Block E's E1/E2 cells for
# t50_L60 seeds 1 and 2 do NOT depend on a session being alive at ~09:45 and ~16:50.
#
# Polls every 10 minutes. For each seed and each target step, as soon as the table is on
# disk it runs the registration scorer; when ckpt_final.pt appears it runs the §49
# behavioural set too. Every unit is idempotent and skips work already done, so a restart
# of this script is free. Exits once every unit for both seeds is present.
#
#   nohup setsid bash scripts/t54_watch_CD.sh >> logs/t54/watch_CD.log 2>&1 &
set -u
cd /bigtemp/rnx2bc/spatial-wm || exit 1
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate swm
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
SEEDS="1 2"
STEPS="30000 60000"
DEADLINE=$(( $(date +%s) + 16*3600 ))

log(){ echo "[$(date '+%F %T')] $*"; }
log "watcher up on $(hostname) pid=$$ seeds='$SEEDS' steps='$STEPS'"

while [ "$(date +%s)" -lt "$DEADLINE" ]; do
  ALL=1
  for s in $SEEDS; do
    RD="runs/t50_L60_transformer_seed${s}"
    [ -d "$RD" ] || { ALL=0; continue; }
    for st in $STEPS; do
      OUT="$RD/t50_score_$(printf '%06d' "$st").json"
      TBL="$RD/emb/emb_$(printf '%06d' "$st").npy"
      CKP="$RD/ckpt_$(printf '%06d' "$st").pt"
      if [ -f "$OUT" ]; then continue; fi
      if [ -f "$TBL" ] || [ -f "$CKP" ]; then
        # --out is REQUIRED: without it t50_score.py writes `t50_score.json`, not the
        # per-step name, so the existence check above would never match and this loop
        # would re-score the same checkpoint every 10 minutes forever. The per-step
        # files in seed 0's directory come from `t50_score_driver.sh`, which passes it.
        log "scoring seed$s @ ${st} (registration)"
        python -u scripts/t50_score.py --run-dir "$RD" --steps "$st" --out "$OUT" \
          && log "seed$s @ ${st} scored" || log "seed$s @ ${st} SCORER FAILED rc=$?"
      else
        ALL=0
      fi
    done
    # behavioural set: needs the FINAL annealed checkpoint, nothing earlier is comparable
    if [ -f "$RD/ckpt_final.pt" ]; then
      if [ ! -f "runs/sep05/t53_e/L60_seed${s}/_rows.jsonl" ]; then
        log "behavioural set for L60_seed${s}"
        python -u scripts/t53_blockE.py --subject "L60_seed${s}" \
          && log "L60_seed${s} behavioural done" || log "L60_seed${s} behavioural FAILED rc=$?"
      fi
    else
      ALL=0
    fi
  done
  if [ "$ALL" = "1" ]; then
    log "every unit present; re-aggregating and exiting"
    python -u scripts/t54_reportE.py || log "reportE failed"
    python -u scripts/stage_check.py | grep t54 || true
    exit 0
  fi
  sleep 600
done
log "deadline reached; exiting without all units"
exit 2
