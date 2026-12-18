#!/usr/bin/env python3
"""Clock probe responder on the LiDAR PC: replies to {"type":"ping","id":..,"t0":..} with the
same object plus "th" = this host's time.time(). The robot (gk_robot/live_link.py probe_clock) uses the
round trips to estimate the LiDAR PC <-> robot clock offset, so one-way latencies of the ball messages
(tw = LiDAR PC send time) can be computed on the robot. Started by run_live.sh.

  python3 udp_echo.py [--port 9873]
"""
import argparse
import json
import socket
import time

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=9873)
a = ap.parse_args()
s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
s.bind(("0.0.0.0", a.port))
print(f"udp echo (clock probe) on :{a.port}", flush=True)
while True:
    data, addr = s.recvfrom(2048)
    th = time.time()
    try:
        m = json.loads(data.decode())
        if not isinstance(m, dict) or m.get("type") != "ping":
            continue
        m["th"] = th
        s.sendto(json.dumps(m).encode(), addr)
    except (ValueError, UnicodeDecodeError):
        continue
