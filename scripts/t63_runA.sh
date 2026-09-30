#!/bin/bash
# Task 63 Block A -- the remaining subjects, 3 at a time with threads pinned.
#
# §28i: each numpy/OpenBLAS process grabs one thread per core by default, so three
# concurrent fits on a 40-core box would ask for ~120 threads and thrash.  OMP/MKL are
# pinned to 12 so three fits fit the box with headroom, and `ulimit -u` is never
# approached.
set -u
cd "$(dirname "$0")/.."
PY=/u/rnx2bc/.conda/envs/swm/bin/python
LOG=runs/sep18/t63_blockA.log
mkdir -p runs/sep18
export OMP_NUM_THREADS=12 MKL_NUM_THREADS=12 OPENBLAS_NUM_THREADS=12 \
       NUMEXPR_NUM_THREADS=12

say() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

SUBJECTS="${*:-model_seed0 model_seed1 model_seed2 pairmlp_null T3k50_trained NLPINb_trained T6perm_trained untrained}"

say "Block A start: $SUBJECTS"
n=0
for s in $SUBJECTS; do
  out=runs/sep18/t63_blockA_${s}.json
  if [ -f "$out" ]; then say "skip $s (exists)"; continue; fi
  say "launch $s"
  $PY -u scripts/t63_blockA.py --subject "$s" --n-boot 300 >> "$LOG" 2>&1 &
  n=$((n+1))
  # three concurrent fits; wait for one to finish before launching a fourth
  if [ $((n % 3)) -eq 0 ]; then wait -n 2>/dev/null || wait; fi
done
wait
say "Block A done"
