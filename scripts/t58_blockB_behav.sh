#!/bin/bash
# Task 58 Block B -- the §49/§52 behavioural set at the FINAL checkpoint of both 240k arms.
# `t53_blockE.py --unit all` unchanged, so the numbers land in §49/§52's own columns
# (Procrustes vs true-travel MDS: baseline 0.0466 +/- 0.0021, null 0.1214, NLPIN-b 0.0470).
#
# Dispatched to gpusrv12: this is 64 windows x 250 forward passes per subject, and
# gpusrv11's GPU is unusable (§51b, cudaGetDeviceCount Error 101 -- torch falls back to
# CPU cleanly, but slowly). gpusrv09 is excluded: it is training L240.
# S240 has ckpt_final.pt already; L240 gets one when training ends, so this polls.
set -u
cd /bigtemp/rnx2bc/spatial-wm || exit 1
HOST=gpusrv12
for round in $(seq 1 60); do
  for S in S240_seed0 L240_seed0; do
    RUN=$(python3 - "$S" <<'PY'
import sys, re
s = open('scripts/t53_common.py').read()
m = re.search(r'"%s":\s*\("([^"]+)"' % re.escape(sys.argv[1]), s)
print(m.group(1) if m else "")
PY
)
    [ -n "$RUN" ] || continue
    CK="runs/$RUN/ckpt_final.pt"
    LOG="logs/t58/blockB_behav_${S}.log"
    [ -f "runs/sep05/t53_e/$S/_meta.json" ] && continue
    [ -f "$CK" ] || { echo "[$(date '+%F %T')] $S: no ckpt_final.pt yet" >> "$LOG"; continue; }
    [ -f "$LOG.claimed" ] && continue
    date "+%F %T claimed on $HOST" > "$LOG.claimed"
    echo "[$(date '+%F %T')] dispatch $S -> $HOST"
    timeout 60 ssh -o BatchMode=yes -o ConnectTimeout=10 "$HOST" \
        "S=$S LOG=$LOG bash -s" <<'REMOTE'
cd /bigtemp/rnx2bc/spatial-wm || exit 1
nohup setsid bash -c '
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate swm
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
echo "[$(date "+%F %T")] $(hostname) behavioural set for '"$S"'" >> '"$LOG"'
CUDA_VISIBLE_DEVICES=1 python -u scripts/t53_blockE.py --subject '"$S"' --unit all \
  >> '"$LOG"' 2>&1
echo "[$(date "+%F %T")] EXIT=$?" >> '"$LOG"'
rm -f '"$LOG"'.claimed
' >/dev/null 2>&1 </dev/null &
sleep 2
REMOTE
  done
  if [ -f runs/sep05/t53_e/L240_seed0/_meta.json ] && \
     [ -f runs/sep05/t53_e/S240_seed0/_meta.json ]; then break; fi
  find logs/t58 -name 'blockB_behav_*.claimed' -mmin +120 -delete 2>/dev/null
  sleep 600
done
