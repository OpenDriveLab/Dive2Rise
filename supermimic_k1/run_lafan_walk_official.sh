#!/usr/bin/env bash
# Walk tracker for the web demo: official SuperMimic (SuperMimic-GenCoord-K1) tracking 119 x 20 s LAFAN1 walk segments.
# Official defaults except max_iterations (= env steps) = 100000.
# Our final save (lafan_walk_official_100k) is shipped only as web_demo/public/assets/walk.onnx. Clips: README.md.
#
#   bash run_lafan_walk_official.sh [PID_TO_WAIT_FOR]
#
# The runner overwrites actor.pt / world_model.pt / critic.pt on every save, so every save is
# copied into <run dir>/snap_<mtime>/ (score them with eval_official.py --motion-file ...).
set -u
cd "$(dirname "$0")"
PY=${PY:-python}
[ -n "${1:-}" ] && while kill -0 "$1" 2>/dev/null; do sleep 30; done
export WANDB_MODE=${WANDB_MODE:-offline}
mkdir -p logs
$PY train.py SuperMimic-GenCoord-K1 \
  --runner.max-iterations 100000 --runner.save-interval 5000 --runner.log-interval 250 \
  --runner.run-name lafan_walk_official --motion-file "$PWD/motions/lafan_walk/*.npz" > logs/lafan_walk_official.log 2>&1 &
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
wait $TRAIN; echo "TRAIN EXIT $?" | tee -a logs/lafan_walk_official.log
