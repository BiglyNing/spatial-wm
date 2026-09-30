#!/bin/bash
# One ladder cell for Task 48.  usage: t48_ladder_job.sh <d> <table> <outdir> <logtag>
set -u
cd /bigtemp/rnx2bc/spatial-wm || exit 1
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate swm
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
       NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
D=$1; TABLE=$2; OUTDIR=$3; TAG=$4
# §44b: log path carries host AND pid, opened with >>, never > .
LOG="runs/sep02/logs/${TAG}.$(hostname).$$.log"
echo "[$(date '+%F %T')] $(hostname) pid=$$ d=$D table=$TABLE out=$OUTDIR" >> "$LOG"
python -u scripts/task45_stage0.py --d "$D" --table "$TABLE" --out-dir "$OUTDIR" >> "$LOG" 2>&1
echo "[$(date '+%F %T')] $(hostname) d=$D table=$TABLE EXIT=$?" >> "$LOG"
