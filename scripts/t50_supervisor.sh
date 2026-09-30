#!/bin/bash
# Task 50 rolling scorer. Polls every 5 minutes and dispatches any (arm, step) whose
# table is on disk and whose score is not, so the final measurement window is short
# rather than a 35-scoring burst at the deadline.
#
# Scoring hosts are disjoint from training hosts by construction (see t50_score_driver.sh):
# a scoring job stealing cores from a trainer shows up as that trainer's stall, and stall
# is one of the numbers being reported.
#
# Stops when runs/sep03/.t50_stop exists.
set -u
cd /bigtemp/rnx2bc/spatial-wm || exit 1
STOP=runs/sep03/.t50_stop
mkdir -p logs/t50
while [ ! -f "$STOP" ]; do
  for ST in 30000 50000 60000 90000 120000 150000 180000; do
    bash scripts/t50_score_driver.sh "$ST" 2>&1 | grep -E '<-|EMERG' || true
  done
  # health: any arm whose trainer died without EXIT=0, or whose log shows a traceback
  for f in logs/t50/t50_*_seed*.log; do
    if grep -qE 'OutOfMemoryError|Traceback|RuntimeError|is void' "$f" 2>/dev/null; then
      echo "EMERG $(basename "$f") $(grep -oE 'OutOfMemoryError|Traceback|RuntimeError|is void' "$f" | head -1)"
    fi
    if grep -qE 'EXIT=[1-9]' "$f" 2>/dev/null; then
      echo "EMERG $(basename "$f") nonzero exit: $(grep -oE 'EXIT=[0-9]+' "$f" | tail -1)"
    fi
  done
  sleep 300
done
echo "supervisor stopped"
