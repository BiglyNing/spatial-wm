#!/bin/bash
# Task 53 Block B -- all subjects, sequentially on one GPU. Each unit writes per-context
# npz files as it goes, so a kill at any point leaves everything completed on disk.
cd /bigtemp/rnx2bc/spatial-wm || exit 1
PY=/u/rnx2bc/.conda/envs/swm/bin/python
for S in transformer_seed0 pairmlp_seed0 untrained pinned_seed0 transformer_seed1 transformer_seed2; do
  echo "=== $S  $(date -Is) ==="
  scripts/gpurun $PY -u scripts/t53_blockB.py --unit all --subject "$S" \
    --n-ctx 96 --n-cities 240 --per-window 4 --n-b3 24 --n-b4 12 --grid 81 \
    || echo "FAILED $S"
done
echo "ALL DONE $(date -Is)"
