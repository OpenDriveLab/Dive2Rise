#!/usr/bin/env bash
# Get-up teacher: official SuperMimic (SuperMimic-GenCoord-K1) tracking the 6 BONES-SEED get-up clips.
# Official defaults except max_iterations (= env steps) = 60000 (~1 h 50 min on one RTX 4090).
# The released checkpoint (checkpoints/bones6_official_55k) is the 55k-step save.
#
#   bash run_bones6_official.sh [PID_TO_WAIT_FOR]
#
# The runner overwrites actor.pt / world_model.pt / critic.pt on every save, so every save is
# copied into <run dir>/snap_<mtime>/ (score them with eval_loop.sh or eval_official.py).
set -u
cd "$(dirname "$0")"
PY=${PY:-python}
[ -n "${1:-}" ] && while kill -0 "$1" 2>/dev/null; do sleep 30; done
export WANDB_MODE=${WANDB_MODE:-offline}
mkdir -p logs
$PY train.py SuperMimic-GenCoord-K1 \
  --runner.max-iterations 60000 --runner.save-interval 5000 --runner.log-interval 250 \
  --runner.run-name bones6_official --motion-file "$PWD/motions/bones6/*.npz" > logs/bones6_official.log 2>&1 &
TRAIN=$!
sleep 60
D=$(ls -td logs/SuperMimic-GenCoord-K1/*/ | head -1)
last=""
while kill -0 $TRAIN 2>/dev/null; do
  if [ -f "$D/actor.pt" ]; then
    m=$(stat -c %Y "$D/actor.pt")
    if [ "$m" != "$last" ]; then sleep 20; mkdir -p "$D/snap_$m"; cp "$D"/*.pt "$D/snap_$m/"; last=$m; fi
  fi
  sleep 30
done
wait $TRAIN; echo "TRAIN EXIT $?" | tee -a logs/bones6_official.log
