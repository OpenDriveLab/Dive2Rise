#!/usr/bin/env bash
# Score every snapshot of the latest SuperMimic run with eval_official.py while it trains
# (start it next to run_bones6_official.sh; it stops after the training log says TRAIN EXIT).
#
#   bash eval_loop.sh [TRAIN_LOG]          # default logs/bones6_official.log
set -u
cd "$(dirname "$0")"
PY=${PY:-python}
LOG=${1:-logs/bones6_official.log}
R=$(ls -td logs/SuperMimic-GenCoord-K1/*/ | head -1); mkdir -p results
done_once=0
while true; do
  for s in "$R"snap_*; do
    o=results/$(basename "$s").json
    [ -f "$o" ] || [ ! -f "$s/actor.pt" ] && continue
    WANDB_MODE=offline $PY eval_official.py --ckpt-dir "$s" --num-envs 600 --out "$o" > /dev/null 2>results/eval_err.log \
      && $PY -c "import json;d=json.load(open('$o'));print('$s', 'failed',d['failed'],'ee_viol',d['ee_viol'],'body_pos',d['error_body_pos'],'anchor_pos',d['error_anchor_pos'], flush=True)" || echo "EVAL FAILED $s"
  done
  grep -q "TRAIN EXIT" "$LOG" && [ "$done_once" = 1 ] && break
  grep -q "TRAIN EXIT" "$LOG" && done_once=1
  sleep 60
done
echo EVAL LOOP DONE
