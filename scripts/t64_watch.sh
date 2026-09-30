#!/bin/bash
# Task 64 -- DETACHED scoring watcher (Tasks 59-62 pattern).
#
# Polls for each arm's final checkpoint and fires its scorer the moment it lands, so a
# session teardown cannot strand the scoring. §13: detached setsid poll-loops have
# finished blocks ~20h after the session that launched them ended.
#
# Fires:
#   t64_frozenown -> t64_armscore.py  (Block B: frozen-own vs A4 transplant vs baseline)
#   t64_twininit  -> t64_twinscore.py (Block C1) then t64_swaptest.py (Block C2)
set -u
cd /bigtemp/rnx2bc/spatial-wm || exit 1
PY=/u/rnx2bc/.conda/envs/swm/bin/python
LOG=logs/t64/watcher.log
mkdir -p logs/t64
say () { echo "[$(date '+%F %T')] $*" >> "$LOG"; }
say "watcher up pid=$$ host=$(hostname)"

done_fo=0; done_tw=0
DEADLINE=$(( $(date +%s) + 3*24*3600 ))
while [ "$done_fo" -eq 0 ] || [ "$done_tw" -eq 0 ]; do
  if [ "$done_fo" -eq 0 ] && [ -f runs/t64_frozenown_transformer_seed0/ckpt_final.pt ]; then
    sleep 60   # let the manifest step finish writing
    say "frozenown ckpt_final seen -> scoring"
    $PY -u scripts/t64_armscore.py >> logs/t64/score_frozenown.log 2>&1
    say "frozenown scorer EXIT=$?"
    done_fo=1
  fi
  if [ "$done_tw" -eq 0 ] && [ -f runs/t64_twininit_transformer_seed0/ckpt_final.pt ]; then
    sleep 60
    say "twininit ckpt_final seen -> scoring C1 then C2"
    $PY -u scripts/t64_twinscore.py >> logs/t64/score_twininit.log 2>&1
    say "twininit C1 scorer EXIT=$?"
    $PY -u scripts/t64_swaptest.py --run t64_twininit_transformer_seed0 \
        --device cpu >> logs/t64/swaptest_twininit.log 2>&1
    say "twininit C2 swaptest EXIT=$?"
    done_tw=1
  fi
  [ "$(date +%s)" -gt "$DEADLINE" ] && { say "DEADLINE reached, giving up"; break; }
  sleep 120
done
say "watcher done (frozenown=$done_fo twininit=$done_tw)"
