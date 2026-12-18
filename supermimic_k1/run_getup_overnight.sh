#!/usr/bin/env bash
# Get-up student: DAgger from the bones6 SuperMimic teacher to a sensor-only MLP, with wide DR, save-fall
# and random-drop starts, action / observation latency and IMU bias; then score the snapshots.
#   bash run_getup_overnight.sh RUN_NAME ITERS [extra train args...]
# Released student: bash run_getup_overnight.sh getup_dagger_wide_v1 24000   (~6 h train + ~1 h eval, RTX 5090)
# Results: logs/distill/RUN/student_*.pt|onnx, logs/distill/RUN/eval/*.json, logs/distill/RUN/summary.txt
set -u
cd "$(dirname "$0")"
export WANDB_MODE=offline
PY=${PY:-python}
RUN=${1:-getup_dagger_wide}
ITERS=${2:-24000}
shift 2 || true
BANK=motions/fall_banks/save_falls_4000.npz
OUT=logs/distill/$RUN
mkdir -p "$OUT/eval"

echo "[$(date)] train $RUN ($ITERS iters)" | tee -a "$OUT/driver.log"
$PY distill_getup.py --mode train --run-name "$RUN" --iters "$ITERS" --save-every 2000 \
  --dr wide --friction 0.3,1.6 \
  --p-start 0.5 --p-bank 0.4 --p-randfall 0.1 --bank "$BANK" \
  --act-noise 0.1 --delay-prob 0.5 --obs-delay-prob 0.5 --imu-bias \
  --buffer-iters 12 "$@" > "$OUT/train.out" 2>&1
echo "[$(date)] train exit $?" | tee -a "$OUT/driver.log"

ev() {  # name ckpt args...
  local name=$1 ck=$2; shift 2
  $PY distill_getup.py --student "$ck" --out "$OUT/eval/${name}.json" "$@" > "$OUT/eval/${name}.log" 2>&1 \
    || echo "eval $name failed" | tee -a "$OUT/driver.log"
}
for ck in $(ls "$OUT"/student_*.pt | sort); do
  b=$(basename "$ck" .pt)
  case $b in student_final|*0000|*4000|*8000|*2000) ;; *) continue ;; esac
  echo "[$(date)] eval $b" | tee -a "$OUT/driver.log"
  ev "${b}_clip_mu1"        "$ck" --mode eval --mu 1.0 --eval-noise
  ev "${b}_clip_wide_delay" "$ck" --mode eval --dr wide --friction 0.3,1.6 --eval-noise --eval-delay
  ev "${b}_fall_mu1"        "$ck" --mode fall-eval --num-envs 3980 --bank "$BANK" --mu 1.0 --eval-noise
  ev "${b}_fall_wide"       "$ck" --mode fall-eval --num-envs 3980 --bank "$BANK" --dr wide --friction 0.3,1.6 --eval-noise
  ev "${b}_fall_wide_delay" "$ck" --mode fall-eval --num-envs 3980 --bank "$BANK" --dr wide --friction 0.3,1.6 --eval-noise --eval-delay
  ev "${b}_fall_mu15"       "$ck" --mode fall-eval --num-envs 3980 --bank "$BANK" --mu 1.5 --eval-noise
  ev "${b}_randfall_wide"   "$ck" --mode fall-eval --num-envs 2048 --dr wide --friction 0.3,1.6 --eval-noise
done

$PY - "$OUT" <<'EOF' | tee "$OUT/summary.txt"
import json, glob, os, sys
out = sys.argv[1]
rows = {}
for f in sorted(glob.glob(f"{out}/eval/*.json")):
  b = os.path.basename(f)[:-5]
  ck, test = b.split("_", 2)[0] + "_" + b.split("_", 2)[1], b.split("_", 2)[2]
  d = json.load(open(f))
  v = (1 - d["failed"]) if "failed" in d else d["success"]
  rows.setdefault(ck, {})[test] = v
tests = ["clip_mu1", "clip_wide_delay", "fall_mu1", "fall_wide", "fall_wide_delay", "fall_mu15", "randfall_wide"]
print("success rate (clip = from frame 0 of each clip; fall = save-fall bank starts; randfall = random drops)")
print(f"{'ckpt':16s} " + " ".join(f"{t:>15s}" for t in tests))
for ck in sorted(rows):
  print(f"{ck:16s} " + " ".join(f"{rows[ck].get(t, float('nan')):15.3f}" for t in tests))
EOF
echo "[$(date)] done" | tee -a "$OUT/driver.log"
