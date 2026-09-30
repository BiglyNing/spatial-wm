#!/bin/bash
cd /bigtemp/rnx2bc/spatial-wm || exit 1
PY=/u/rnx2bc/.conda/envs/swm/bin/python
scripts/gpurun $PY -u scripts/t53_blockD.py --n-windows 24 || echo "FAILED D"
echo "ALL DONE $(date -Is)"
