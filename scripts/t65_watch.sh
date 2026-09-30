#!/bin/bash
# Task 65 -- DETACHED scoring watcher for the four Block C arms (t64_watch.sh pattern).
# Polls for each arm's ckpt_final.pt AND manifest.json, then fires t65_armscore.py on GPU
# through gpurun with the ABSOLUTE python path (gpusrv11: §13 / memory). Idempotent:
# an arm whose output JSON exists is skipped, so a restarted watcher never double-scores.
set -u
cd /bigtemp/rnx2bc/spatial-wm || exit 1
PY=/u/rnx2bc/.conda/envs/swm/bin/python
LOG=logs/t65/watcher.log
say () { echo "[$(date '+%F %T')] $*" >> "$LOG"; }
say "watcher up pid=$$ ppid=$PPID sid=$(ps -o sid= -p $$ | tr -d ' ') host=$(hostname)"
ARMS="t65_frozenown_transformer_seed1 t65_frozenown_transformer_seed2 t65_transplant_transformer_seed1 t65_transplant_transformer_seed2"
DEADLINE=$(( $(date +%s) + 3*24*3600 ))
while :; do
  left=0
  for r in $ARMS; do
    out=runs/sep29/t65_armscore_${r}.json
    [ -f "$out" ] && continue
    left=$((left+1))
    if [ -f runs/$r/ckpt_final.pt ] && [ -f runs/$r/manifest.json ]; then
      sleep 30
      say "$r ckpt_final+manifest seen -> scoring"
      bash scripts/gpurun $PY -u scripts/t65_armscore.py --run $r --device cuda >> logs/t65/score_${r}.log 2>&1
      say "$r scorer EXIT=$?"
    fi
  done
  [ "$left" -eq 0 ] && break
  [ "$(date +%s)" -gt "$DEADLINE" ] && { say "DEADLINE reached, giving up"; break; }
  sleep 300
done
say "watcher done"
