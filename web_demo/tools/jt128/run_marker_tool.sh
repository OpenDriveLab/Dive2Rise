#!/usr/bin/env bash
# Marker tool on the LiDAR PC (point cloud + robot markers + template + verification page):
#   tools/jt128/run_marker_tool.sh            # needs /lidar_points (run_live.sh, or the driver alone)
#   tools/jt128/run_marker_tool.sh --fake     # no LiDAR
# -> http://<lidar-pc>:8091   Extra arguments go to marker_tool.py.
set -eo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
set +u
source /opt/ros/humble/setup.bash
set -u
# same discovery settings as run_live.sh, else the tool never sees the driver's topic
export ROS_LOCALHOST_ONLY="${K1_ROS_LOCALHOST_ONLY:-0}"
export RMW_IMPLEMENTATION="${RMW_IMPLEMENTATION:-rmw_cyclonedds_cpp}"
exec python3 "$HERE/marker_tool.py" "$@"
