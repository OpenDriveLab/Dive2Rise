#!/usr/bin/env bash
# Start the live chain on this machine:
#   [JT128 Hesai driver] -> /lidar_points -> jt128_web_ball_node.py (raw ball centre, field frame)
#   -> UDP :9870 -> tools/serve.mjs (:8000, SSE) -> browser http://localhost:8000/?live=1
#
#   tools/jt128/run_live.sh            # driver + ball node + web server (real LiDAR)
#   tools/jt128/run_live.sh --no-driver   # ball node + web server only (fake clouds / rosbag / driver started elsewhere)
#   tools/jt128/run_live.sh --calib    # + print calibration means (ball resting on the robot's home spot)
#   tools/jt128/run_live.sh stop
# Extra arguments go to jt128_web_ball_node.py (e.g. --home-x-b 0.6 --lidar-height 1.80 --robot-udp 192.168.10.102:9872).
# Logs: /tmp/k1_live/{driver,ball_node,serve,echo}.log, detections: /tmp/k1_live/ball_<time>.jsonl
#
# Environment:
#   K1_JT128_WS          colcon workspace with the Hesai ROS 2 driver built (HesaiLidar_ROS_2.0); its
#                        install/setup.bash is sourced. Required unless --no-driver.
#   K1_JT128_CONFIG      driver config (default: jt128_ros2_20hz.yaml next to this script)
#   K1_JT128_CORRECTION  optional angle-correction CSV for the driver (default: none, the driver reads the
#                        correction from the LiDAR over PTC); written into a copy of the config
#   K1_PERCEPTION_DIR    optional external perception checkout (default: the bundled ./perception)
#   K1_ROS_LOCALHOST_ONLY (default 0), RMW_IMPLEMENTATION (default rmw_cyclonedds_cpp), K1_ECHO_PORT (9873)
#   K1_LIVE_LOG          log directory (default /tmp/k1_live)
set -eo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DEMO="$(cd -- "$HERE/../.." && pwd)"
WS="${K1_JT128_WS:-${JT128_ROS_WORKSPACE:-}}"
LOG="${K1_LIVE_LOG:-/tmp/k1_live}"
mkdir -p "$LOG"

stop() {
  local pids=() f pid sig alive
  for f in "$LOG"/*.pid; do
    [[ -f "$f" ]] || continue
    pid="$(cat "$f")"
    rm -f "$f"
    # a stale pid file may point at a reused pid: only signal processes that are ours
    if [[ "$pid" =~ ^[0-9]+$ ]] && tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null \
         | grep -qE 'hesai_ros_driver|jt128_web_ball_node|serve\.mjs|udp_echo'; then
      pids+=("$pid")
    fi
  done
  for sig in INT TERM KILL; do
    alive=0
    for pid in "${pids[@]}"; do
      if kill -0 "$pid" 2>/dev/null; then
        alive=1
        kill -"$sig" -- "-$pid" 2>/dev/null || kill -"$sig" "$pid" 2>/dev/null || true
      fi
    done
    ((alive)) || break
    for _ in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15; do
      alive=0
      for pid in "${pids[@]}"; do kill -0 "$pid" 2>/dev/null && alive=1; done
      ((alive)) || break
      sleep 0.2
    done
  done
  if ss -Hltn "sport = :8000" | grep -q .; then
    echo "port 8000 is still in use by another process:" >&2; ss -ltnp "sport = :8000" >&2
  fi
}
# launch <name> <dir> <cmd...>: own session/process group; the pid file holds the real leader pid
launch() {
  local name="$1" dir="$2"; shift 2
  setsid bash -c 'cd "$1" && echo $$ > "$2" && shift 2 && exec "$@"' _ "$dir" "$LOG/$name.pid" "$@" \
    > "$LOG/$name.log" 2>&1 < /dev/null &
  for _ in 1 2 3 4 5 6 7 8 9 10; do [[ -s "$LOG/$name.pid" ]] && return 0; sleep 0.1; done
  echo "$name: NOT STARTED (no pid file), see $LOG/$name.log" >&2
  return 0   # keep going: the status loop below reports it too
}
if [[ "${1:-}" == "stop" ]]; then stop; echo "stopped"; exit 0; fi

DRIVER=1
NODE_ARGS=()
for a in "$@"; do
  if [[ "$a" == "--no-driver" ]]; then DRIVER=0; else NODE_ARGS+=("$a"); fi
done
stop

if [[ $DRIVER == 1 && ! -f "$WS/install/setup.bash" ]]; then
  echo "K1_JT128_WS is not set or has no install/setup.bash (Hesai ROS 2 driver workspace, see tools/jt128/README.md)." >&2
  echo "Set it, or run with --no-driver if the driver is started elsewhere." >&2
  exit 1
fi
set +u
source /opt/ros/humble/setup.bash
[[ $DRIVER == 1 ]] && source "$WS/install/setup.bash"
export NVM_DIR="$HOME/.nvm"; [[ -s "$NVM_DIR/nvm.sh" ]] && source "$NVM_DIR/nvm.sh" >/dev/null
set -u
# Set explicitly: /opt/ros/humble/setup.bash itself sets ROS_LOCALHOST_ONLY=0, and processes with different
# values never discover each other. 0 = what any freshly sourced terminal (ros2 CLI, rviz, viewer) uses.
export ROS_LOCALHOST_ONLY="${K1_ROS_LOCALHOST_ONLY:-0}"
export RMW_IMPLEMENTATION="${RMW_IMPLEMENTATION:-rmw_cyclonedds_cpp}"   # FastDDS sometimes fails on big clouds

if [[ $DRIVER == 1 ]]; then
  CONFIG="${K1_JT128_CONFIG:-${JT128_CONFIG:-$HERE/jt128_ros2_20hz.yaml}}"   # speed: 1200 RPM = 20 Hz
  if [[ -n "${K1_JT128_CORRECTION:-}" ]]; then
    sed "s|correction_file_path: \"\"  # LIDAR_CORRECTION|correction_file_path: \"$K1_JT128_CORRECTION\"|" "$CONFIG" > "$LOG/driver_config.yaml"
    CONFIG="$LOG/driver_config.yaml"
  fi
  launch driver "$WS" ros2 run hesai_ros_driver hesai_ros_driver_node --ros-args -p config_path:="$CONFIG"
  sleep 2
fi
STAMP="$(date +%Y%m%d_%H%M%S)"
PERC=()
[[ -n "${K1_PERCEPTION_DIR:-}" ]] && PERC=(--perception-dir "$K1_PERCEPTION_DIR")
launch ball_node "$HERE" python3 "$HERE/jt128_web_ball_node.py" "${PERC[@]}" \
  --log "$LOG/ball_$STAMP.jsonl" "${NODE_ARGS[@]}"
launch serve "$DEMO" node tools/serve.mjs
launch echo "$HERE" python3 "$HERE/udp_echo.py" --port "${K1_ECHO_PORT:-9873}"   # clock probe for the robot (gk_robot --clock-host)
sleep 3
NAMES=(ball_node serve echo); [[ $DRIVER == 1 ]] && NAMES=(driver "${NAMES[@]}")
for n in "${NAMES[@]}"; do
  if [[ ! -f "$LOG/$n.pid" ]]; then echo "$n: NOT STARTED, see $LOG/$n.log"; tail -5 "$LOG/$n.log" 2>/dev/null; continue; fi
  if kill -0 "$(cat "$LOG/$n.pid")" 2>/dev/null; then echo "$n: running"; else echo "$n: DIED, see $LOG/$n.log"; tail -5 "$LOG/$n.log"; fi
done
echo "page:  http://localhost:8000/?live=1   light page (no 3D): http://localhost:8000/lite.html   status: curl -s localhost:8000/ball/status"
echo "ball node log: tail -f $LOG/ball_node.log    stop: $0 stop"
