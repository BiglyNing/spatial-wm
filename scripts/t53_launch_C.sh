#!/bin/bash
cd /bigtemp/rnx2bc/spatial-wm || exit 1
PY=/u/rnx2bc/.conda/envs/swm/bin/python
for S in transformer_seed0 pairmlp_seed0 untrained pinned_seed0 transformer_seed1 transformer_seed2; do
  echo "=== $S  $(date -Is) ==="
  scripts/gpurun $PY -u scripts/t53_blockC.py --subject "$S" --n-per-cat 40 || echo "FAILED $S"
done
echo "ALL DONE $(date -Is)"
