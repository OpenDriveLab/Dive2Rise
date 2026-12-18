#!/usr/bin/env bash
# Stage 1 of the save policy: Mjlab-Goalkeeper-Save-K1 from scratch ("oneshot2").
# 13000 iterations, 4096 envs, seed 42 (~10 h on one RTX 4090), then the save-rate grid.
#
#   bash scripts/run_save.sh                    # from k1_goalkeeper_mjlab/
#   PY=/path/to/python ENVS=4096 SEED=42 bash scripts/run_save.sh
#
# Needs the AMP motion library (retarget_v2/out or $K1_MOTION_ROOT, see README.md).
# Do NOT --agent.resume this task: its schedule runs on the step counter and restarts from
# stage 1 on resume. Continue a finished run with Mjlab-Goalkeeper-SaveDR-K1 (scripts/run_save_dr.sh).
set -uo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-python}
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export WANDB_MODE=${WANDB_MODE:-offline}
ENVS=${ENVS:-4096}
SEED=${SEED:-42}
RUN=${RUN:-oneshot2_HF}
OUT=logs/$RUN
mkdir -p "$OUT"

echo "=== Mjlab-Goalkeeper-Save-K1  $ENVS envs, seed $SEED  $(date +%F' '%T) ==="
if [ ! -f "$OUT/trained.done" ]; then
  $PY -m k1_goalkeeper_mjlab.cli train Mjlab-Goalkeeper-Save-K1 \
    --env.scene.num-envs "$ENVS" --agent.seed "$SEED" --agent.run-name "$RUN" \
    > "$OUT/train.log" 2>&1 && touch "$OUT/trained.done"
fi
[ -f "$OUT/trained.done" ] || { echo "training failed, tail of $OUT/train.log:"; tail -30 "$OUT/train.log"; exit 1; }

echo "=== grid eval $(date +%F' '%T) ==="
MUJOCO_GL=egl $PY scripts/point_grid_compare.py --out "$OUT/grid" --no-video \
  --ys=-1.3,-0.7,0,0.7,1.3 --zs 0.30,0.60,0.90,1.10,1.30 --reps 8 \
  --policy "$RUN:Mjlab-Goalkeeper-Save-K1:*_$RUN" \
  --policy "oneshot2_released:Mjlab-Goalkeeper-Save-K1:checkpoints/oneshot2_12999/model_12999.pt" \
  > "$OUT/grid.log" 2>&1
echo "=== done $(date +%F' '%T): $OUT/grid/grid.md ==="
