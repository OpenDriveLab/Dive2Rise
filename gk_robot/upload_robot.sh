#!/usr/bin/env bash
# Upload the robot program (save / getup / save_getup) + all policies to the K1, make sure onnxruntime
# is there, and run a policy self-test on both sides.
#
#   gk_robot/upload_robot.sh           # push code + models (+ onnxruntime if missing), self-test
#   gk_robot/upload_robot.sh pull      # fetch the robot's logs (DEST/logs/*) into gk_robot/logs/real/
#
# Environment variables:
#   K1_ROBOT_HOST   ssh target of the robot             (default booster@192.168.10.102, the vendor default)
#   K1_DEST         directory on the robot, relative to its home   (default gk_robot_deploy)
#   K1_JUMP_HOST    optional ssh host to hop through when this machine cannot reach the robot directly,
#                   e.g. the LiDAR PC that shares the robot's network: K1_JUMP_HOST=user@lidar-pc.
#                   Files are staged in /tmp on that host; the jump host needs ssh key access to the robot.
#                   In jump mode onnxruntime must already be installed on the robot.
#   PY              local python for the laptop-side self-test   (default: python)
#   PIP_INDEX       package index for the onnxruntime wheel      (default: https://pypi.org/simple)
# (ROBOT / DEST / VIA are accepted as older aliases of K1_ROBOT_HOST / K1_DEST / K1_JUMP_HOST.)
set -euo pipefail
ROBOT="${K1_ROBOT_HOST:-${ROBOT:-booster@192.168.10.102}}"
DEST="${K1_DEST:-${DEST:-gk_robot_deploy}}"
VIA="${K1_JUMP_HOST:-${VIA:-}}"
PY="${PY:-python}"
PIP_INDEX="${PIP_INDEX:-https://pypi.org/simple}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SSH="ssh -o ConnectTimeout=5 $ROBOT"

CODE=(__init__ core getup getup_track balllink live_link program booster_backend run compare_logs sdk_probe)
ASSETS=(meta.json goalkeeper.onnx goalkeeper_oneshot2.onnx getup_static.onnx getup_track.onnx getup_ref.npz)
CODE_FILES=(); for f in "${CODE[@]}"; do CODE_FILES+=("$HERE/$f.py"); done
ASSET_FILES=(); for f in "${ASSETS[@]}"; do ASSET_FILES+=("$HERE/assets/$f"); done

if [[ -n "$VIA" ]]; then
  STAGE=/tmp/gk_upload_stage
  RSSH="ssh -o BatchMode=yes $ROBOT"
  if [[ "${1:-}" == "pull" ]]; then
    mkdir -p "$HERE/logs/real"
    ssh "$VIA" "rm -rf $STAGE/logs && mkdir -p $STAGE/logs && scp -q '$ROBOT:$DEST/logs/*' $STAGE/logs/"
    scp -q "$VIA:$STAGE/logs/*" "$HERE/logs/real/"
    ls -la "$HERE/logs/real"
    exit 0
  fi
  ssh "$VIA" "rm -rf $STAGE && mkdir -p $STAGE/gk_robot/assets"
  scp -q "${CODE_FILES[@]}" "$VIA:$STAGE/gk_robot/"
  scp -q "${ASSET_FILES[@]}" "$VIA:$STAGE/gk_robot/assets/"
  ssh "$VIA" "$RSSH 'mkdir -p $DEST/gk_robot/assets $DEST/logs' && scp -q $STAGE/gk_robot/*.py $ROBOT:$DEST/gk_robot/ \
    && scp -q $STAGE/gk_robot/assets/* $ROBOT:$DEST/gk_robot/assets/ && $RSSH 'cd $DEST && md5sum gk_robot/assets/*.onnx'"
  (cd "$HERE" && md5sum assets/*.onnx)
  ssh "$VIA" "$RSSH 'cd $DEST && python3 -c \"import onnxruntime; print(\\\"onnxruntime\\\", onnxruntime.__version__)\"'"
  echo "uploaded to $ROBOT:~/$DEST via $VIA (onnxruntime must already be on the robot)"
  exit 0
fi

if [[ "${1:-}" == "pull" ]]; then
  mkdir -p "$HERE/logs/real"
  scp -o ConnectTimeout=5 "$ROBOT:$DEST/logs/*" "$HERE/logs/real/"
  ls -la "$HERE/logs/real"
  exit 0
fi

$SSH "mkdir -p $DEST/gk_robot/assets $DEST/logs"
scp -o ConnectTimeout=5 "${CODE_FILES[@]}" "$ROBOT:$DEST/gk_robot/"
scp -o ConnectTimeout=5 "${ASSET_FILES[@]}" "$ROBOT:$DEST/gk_robot/assets/"
$SSH "cd $DEST && md5sum gk_robot/assets/*.onnx gk_robot/assets/getup_ref.npz"
(cd "$HERE" && md5sum assets/*.onnx assets/getup_ref.npz)

# onnxruntime on the robot (offline-safe: the wheel is downloaded here and copied)
if ! $SSH "python3 -c 'import onnxruntime, numpy; print(\"onnxruntime\", onnxruntime.__version__, \"numpy\", numpy.__version__)'"; then
  ARCH=$($SSH "uname -m")
  PYV=$($SSH "python3 -c 'import sys; print(f\"{sys.version_info[0]}{sys.version_info[1]}\")'")
  PLAT=$([[ "$ARCH" == "aarch64" ]] && echo manylinux2014_aarch64 || echo manylinux2014_x86_64)
  echo "robot: $ARCH python $PYV -> downloading onnxruntime wheel ($PLAT)"
  TMP=$(mktemp -d)
  pip download "onnxruntime>=1.16,<1.21" --no-deps --only-binary=:all: --platform "$PLAT" \
    --python-version "$PYV" -d "$TMP" -i "$PIP_INDEX"
  scp -o ConnectTimeout=5 "$TMP"/*.whl "$ROBOT:$DEST/"
  $SSH "cd $DEST && python3 -m pip install --user --no-deps ./onnxruntime-*.whl && python3 -m pip install --user 'coloredlogs' 'flatbuffers' 'protobuf' 'sympy' 'packaging' 2>/dev/null || true"
  $SSH "python3 -c 'import onnxruntime; print(\"onnxruntime\", onnxruntime.__version__)'"
fi

# offline self-test on the robot: policies load and give the same actions as here
$SSH "cd $DEST && python3 -c '
import numpy as np
from gk_robot.core import OnnxPolicy
p = OnnxPolicy(\"gk_robot/assets/goalkeeper.onnx\")
print(\"policy self-test action[:4]\", np.round(p(np.zeros(780, np.float32))[:4], 5))
g = OnnxPolicy(\"gk_robot/assets/getup_static.onnx\")
print(\"getup  self-test action[:4]\", np.round(g(np.full(72, 0.1, np.float32))[:4], 5))
import time; t = OnnxPolicy(\"gk_robot/assets/getup_track.onnx\"); x = np.full(1220, 0.1, np.float32); t(x); t0 = time.perf_counter()
for _ in range(100): y = t(x)
print(\"track  self-test action[:4]\", np.round(y[:4], 5), \"%.2f ms/step\" % ((time.perf_counter() - t0) * 10))
from gk_robot.getup_track import RefDB; print(\"getup_ref clips\", len(RefDB().clips))'"
"$PY" -c "
import numpy as np, sys; sys.path.insert(0, '$HERE/..')
from gk_robot.core import OnnxPolicy
p = OnnxPolicy('$HERE/assets/goalkeeper.onnx')
print('laptop     self-test action[:4]', np.round(p(np.zeros(780, np.float32))[:4], 5))
g = OnnxPolicy('$HERE/assets/getup_static.onnx')
print('laptop getup self-test action[:4]', np.round(g(np.full(72, 0.1, np.float32))[:4], 5))
t = OnnxPolicy('$HERE/assets/getup_track.onnx')
print('laptop track self-test action[:4]', np.round(t(np.full(1220, 0.1, np.float32))[:4], 5))"
echo "uploaded to $ROBOT:~/$DEST"
