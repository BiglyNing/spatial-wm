#!/bin/bash
cd /bigtemp/rnx2bc/spatial-wm || exit 1
PY=/u/rnx2bc/.conda/envs/swm/bin/python
for S in transformer_seed0 pairmlp_seed0 untrained pinned_seed0 transformer_seed1 transformer_seed2; do
  echo "=== $S $(date -Is) ==="
  scripts/gpurun $PY -u scripts/t53_blockB.py --unit b4 --subject "$S" --n-b4 12 \
     --grid 81 --b4-lim 0.79 || echo "FAILED $S"
done
echo "ALL DONE $(date -Is)"
