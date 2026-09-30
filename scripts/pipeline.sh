#!/bin/bash
# End-to-end unattended run: corpus -> gates -> training -> scoring -> probes.
#
# The point of this script is that no human and no agent is needed between steps. Each
# stage waits for the one before it and the hard gates ABORT rather than continue: G2
# (is the task non-degenerate) and G3 (does the eval harness agree with the generator)
# exist precisely so a bad corpus is never trained on, and a chain that ignored them
# would defeat their purpose.
#
#   nohup ./scripts/pipeline.sh main5k gpusrv07 > logs/pipeline.log 2>&1 &
#
# Safe to start while generation is still running -- it waits for the corpus first.
set -u
TAG=${1:-main5k}
GPU_HOST=${2:-gpusrv07}          # gpusrv11's CUDA is down; override when it is fixed
ROOT=/bigtemp/rnx2bc/spatial-wm
SEEDS="0 1 2"
cd "$ROOT" || exit 1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate swm

say() { echo "[$(date '+%F %T')] $*"; }
die() { say "ABORT: $*"; exit 1; }

# -- 1. wait for generation ------------------------------------------------
# build_dataset writes generation_summary.json only after the last shard lands, so its
# existence is the completion signal.
say "waiting for corpus '$TAG' to finish generating"
until [ -f "data/examples/$TAG/generation_summary.json" ]; do sleep 120; done
say "corpus complete: $(ls data/examples/$TAG/shard_*.npz | wc -l) shards"

# -- 2. Gate G2 ------------------------------------------------------------
say "G2 diagnostics"
python -u scripts/diagnose.py --tag "$TAG" || die "G2 FAILED -- do not train on this corpus."

# -- 3. Gate G3 + frozen triplets + the barrier key -------------------------
say "G3 baselines"
python -u scripts/run_baselines.py --tag "$TAG" || die "G3 FAILED -- harness and generator disagree."

# -- 4. training ------------------------------------------------------------
# One seed per GPU, concurrently. The remote shell starts in $HOME, hence the cd.
say "training seeds $SEEDS on $GPU_HOST"
# Launch via a script rather than `ssh host "... &"`: backgrounding a compound command
# inside the remote shell does not survive the ssh exit, and a seed that never starts
# leaves the wait loop below hanging forever (it did, for 21 hours).
i=0
for s in $SEEDS; do
  ssh -o BatchMode=yes "$GPU_HOST" "$ROOT/scripts/_launch_train.sh $TAG $s $i" </dev/null \
    || die "could not launch seed $s on $GPU_HOST"
  i=$((i+1))
done
for s in $SEEDS; do
  until [ -f "runs/${TAG}_full_seed${s}/ckpt_final.pt" ]; do sleep 60; done
  say "seed $s done"
done

# -- 5. scoring and analysis -----------------------------------------------
say "aggregating seeds"
python -u scripts/score_seeds.py --tag "$TAG" --run full --seeds $SEEDS --device cpu \
  || die "scoring failed"
say "pair-MLP baseline (the §7 control)"
for s in $SEEDS; do
  ssh -o BatchMode=yes "$GPU_HOST" \
    "cd $ROOT && source \$(conda info --base)/etc/profile.d/conda.sh && conda activate swm && \
     python -u scripts/train_pair_mlp.py --tag $TAG --seed $s > logs/${TAG}_pairmlp_${s}.log 2>&1" \
    </dev/null || die "pair-MLP seed $s failed"
done
say "probes"
python -u scripts/run_probes.py --tag "$TAG" --run full --seeds $SEEDS \
  || die "probes failed"
say "PIPELINE COMPLETE -- see runs/${TAG}_full_summary.json and runs/probes_${TAG}/"
