"""Stand-in for the LiDAR ball node (web_demo/tools/jt128): sends robot_pose messages (10 Hz) and synthetic LiDAR throws
(gk_robot/tools/throws_dump.mjs output) over UDP, like jt128_web_ball_node.py --robot-udp.
Timestamps are on an arbitrary sender clock (offset 1000 s) like the LiDAR's.

  python -m gk_robot.send_live /tmp/throws20.json --index 3 --wait 8 --pose 0.02 -0.01 2
"""
from __future__ import annotations

import argparse
import json
import math
import socket
import time

ap = argparse.ArgumentParser()
ap.add_argument("throws")
ap.add_argument("--index", type=int, default=0)
ap.add_argument("--host", default="127.0.0.1")
ap.add_argument("--port", type=int, default=9872)
ap.add_argument("--wait", type=float, default=8.0, help="s of pose messages before the throw")
ap.add_argument("--after", type=float, default=6.0, help="s of pose messages after the throw")
ap.add_argument("--pose", type=float, nargs=3, default=[0.0, 0.0, 0.0], metavar=("X", "Y", "YAW_DEG"))
ap.add_argument("--no-pose", action="store_true")
ap.add_argument("--flip-at", type=float, default=None,
                help="s after start: from then on report yaw + 180 deg (a flipped marker fit, as in pose_save2)")
ap.add_argument("--synced", action="store_true", help="LiDAR stamps on this host's wall clock (else +1000 s offset)")
ap.add_argument("--pipe-ms", type=float, default=30.0, help="simulated capture -> LiDAR PC callback delay")
a = ap.parse_args()
th = json.load(open(a.throws))["throws"][a.index]
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
OFF = 1000.0  # sender clock = local monotonic + 1000 s
t0 = time.monotonic()
meas = th["meas"]
t_throw = t0 + a.wait
end = t_throw + meas[-1]["t"] + a.after
mi, next_pose = 0, t0
print(f"throw {a.index}: target y={th['target'][1]:+.2f} z={th['target'][2]:.2f}, {len(meas)} pts, release at +{th['release']['t']:.2f}s", flush=True)
while True:
  now = time.monotonic()
  if now > end:
    break
  if not a.no_pose and now >= next_pose:
    x, y, yaw = a.pose
    if a.flip_at is not None and now - t0 >= a.flip_at:
      yaw += 180.0
    sock.sendto(json.dumps({"type": "robot_pose", "t": now + OFF, "x": x, "y": y, "yaw": math.radians(yaw), "rms": 0.004}).encode(), (a.host, a.port))
    next_pose += 0.1
  while mi < len(meas) and t_throw + meas[mi]["t"] <= now:
    m = meas[mi]
    w = time.time()
    stamp = (w - a.pipe_ms / 1e3) if a.synced else t_throw + m["t"] + OFF
    sock.sendto(json.dumps({"t": stamp, "p": m["p"], "tw": w, "pr": 10.0, "ag": round((w - 0.01 - stamp) * 1e3, 1)}).encode(), (a.host, a.port))
    mi += 1
  time.sleep(0.002)
print("sent", mi, "ball points", flush=True)
