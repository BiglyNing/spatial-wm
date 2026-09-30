#!/bin/bash
# Task 58 Block B -- poll until L240 lands at 240,000 and every 30k cell of both arms is
# scored. L240 was at ~204k when Task 58 opened, at 1.16 it/s, so 240k is about 8.6 h out.
# Re-dispatching is idempotent: a cell with an output file or a live claim is skipped.
set -u
cd /bigtemp/rnx2bc/spatial-wm || exit 1
LOG=logs/t58/blockB_watch.log
for round in $(seq 1 200); do
  echo "[$(date '+%F %T')] round $round" >> "$LOG"
  bash scripts/t58_blockB_dispatch.sh >> "$LOG" 2>&1
  # clear stale claims whose job has been gone for over an hour
  find logs/t58/score -name '*.claimed' -mmin +90 -delete 2>/dev/null
  n=$(ls runs/t50_L240_transformer_seed0/t58_score_*.json 2>/dev/null | wc -l)
  m=$(ls runs/t50_S240_transformer_seed0/t58_score_*.json 2>/dev/null | wc -l)
  echo "[$(date '+%F %T')] L240 scored $n/8   S240 scored $m/8" >> "$LOG"
  if [ "$n" -ge 8 ] && [ "$m" -ge 8 ]; then
    echo "[$(date '+%F %T')] complete" >> "$LOG"; break
  fi
  sleep 600
done
