#!/usr/bin/env bash
# Stage 2 of the save policy: fine-tune oneshot2 with actuation DR (Mjlab-Goalkeeper-SaveDR-K1),
# then score EVERY snapshot on the save-rate grid next to oneshot2.
#
#   bash scripts/run_save_dr.sh                 # from k1_goalkeeper_mjlab/
#   WARM=logs/rsl_rl/k1_jump_save/<stamp>_oneshot2_HF/model_12999.pt ITERS=2000 bash scripts/run_save_dr.sh
#
# Released run: warm start checkpoints/oneshot2_12999/model_12999.pt, 2000 iterations
# (12999 -> 14999), 4096 envs, seed 42; best snapshot model_14500 (checkpoints/save_dr_14500).
# The warm start is copied into a fake run directory so mjlab's --agent.load-run finds it.
# The AMP discriminator is not in the checkpoint and restarts from scratch.
#
# The grid runs the play cfg (no DR): it answers "did the nominal save rate survive". The other
# half of the pass criteria -- goals conceded in the arm-calibrated sim -- is scored with the
# robot program on the exported ONNX (see README.md, "Evaluation").
set -uo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-python}
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export WANDB_MODE=${WANDB_MODE:-offline}
TASK_ID=Mjlab-Goalkeeper-SaveDR-K1
ITERS=${ITERS:-2000}
ENVS=${ENVS:-4096}
SEED=${SEED:-42}
WARM=${WARM:-checkpoints/oneshot2_12999/model_12999.pt}
RUN=${RUN:-save_dr}
OUT=logs/$RUN
WARM_DIR=logs/rsl_rl/k1_jump_save/00_warm_oneshot2
WARM_NAME=$(basename "$WARM")
mkdir -p "$OUT" "$WARM_DIR"

[ -f "$WARM" ] || { echo "missing warm-start checkpoint $WARM"; exit 1; }
[ -f "$WARM_DIR/$WARM_NAME" ] || cp "$WARM" "$WARM_DIR/$WARM_NAME"

echo "=== $TASK_ID  $ITERS it, $ENVS envs, seed $SEED  $(date +%F' '%T) ==="
if [ ! -f "$OUT/trained.done" ]; then
  $PY -m k1_goalkeeper_mjlab.cli train "$TASK_ID" \
    --env.scene.num-envs "$ENVS" --agent.seed "$SEED" --agent.max-iterations "$ITERS" \
    --agent.run-name "$RUN" \
    --agent.resume True --agent.load-run 00_warm_oneshot2 --agent.load-checkpoint "$WARM_NAME" \
    > "$OUT/train.log" 2>&1 && touch "$OUT/trained.done"
fi
[ -f "$OUT/trained.done" ] || { echo "training failed, tail of $OUT/train.log:"; tail -30 "$OUT/train.log"; exit 1; }

echo "=== snapshot grid $(date +%F' '%T) ==="
RUN_DIR=$(ls -d logs/rsl_rl/k1_jump_save/*_"$RUN" 2>/dev/null | tail -1)
[ -n "$RUN_DIR" ] || { echo "no run directory logs/rsl_rl/k1_jump_save/*_$RUN"; exit 1; }
ARGS=()
for ck in $(ls "$RUN_DIR"/model_*.pt | sort -t_ -k2 -n); do
  it=$(basename "$ck" .pt); it=${it#model_}
  ARGS+=(--policy "it${it}:${TASK_ID}:${ck}")
done
ARGS+=(--policy "oneshot2:Mjlab-Goalkeeper-Save-K1:$WARM")
MUJOCO_GL=egl $PY scripts/point_grid_compare.py --out "$OUT/snapshots" --no-video \
  --ys=-1.3,-0.7,0,0.7,1.3 --zs 0.30,0.60,0.90,1.10,1.30 --reps 8 \
  "${ARGS[@]}" > "$OUT/grid.log" 2>&1
echo "=== done $(date +%F' '%T): $OUT/snapshots/grid.md ==="
echo "Next: export a snapshot to ONNX and score it in the arm-calibrated sim (README.md, 'Evaluation')."
