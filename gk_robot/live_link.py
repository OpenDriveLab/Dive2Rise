"""LiDAR PC -> robot: ball measurements and the robot pose from the markers, over UDP.

The ball node (web_demo/tools/jt128/jt128_web_ball_node.py --robot-udp <robot>:9872) sends the same
messages as to the web page:
  ball        {"t": capture stamp (LiDAR clock, s), "p": [x, y, z] field frame, ...}
  robot pose  {"type": "robot_pose", "t": ..., "x": .., "y": .., "yaw": .., "rms": .., "markers": n}

Clock (= web_demo balllink.BallFeed): the offset local - sender is taken from the first message
after a pause (> 1 s without data) and held, so the sender's spacing is kept exactly. The ball is then
treated as `latency` s older than its arrival (pipeline latency the offset cannot see; 0 = the page).
Local clock = time.monotonic() on the robot; in sim the caller passes its own clock to `drain`.
"""
from __future__ import annotations

import json
import math
import socket
import threading
import time

import numpy as np


class BallFeed:
  def __init__(self, latency=0.0):
    self.q = []
    self.off = None
    self.last_recv = -math.inf
    self.received = 0
    self.dropped = 0
    self.latency = latency

  def push_net(self, msg, now, recv_t=None, info=None):
    recv_t = now if recv_t is None else recv_t
    p = msg.get("p")
    if p is None and all(k in msg for k in "xyz"):
      p = [msg["x"], msg["y"], msg["z"]]
    if p is None or len(p) != 3 or not all(math.isfinite(float(v)) for v in p):
      self.dropped += 1
      return
    ts = msg.get("t")
    t = now
    if isinstance(ts, (int, float)) and math.isfinite(ts):
      off = now - ts
      if self.off is None or recv_t - self.last_recv > 1.0:
        self.off = off
      t = ts + self.off - self.latency
    self.last_recv = recv_t
    self.push(t, p, info)

  def push(self, t, p, info=None):
    self.received += 1
    i = len(self.q)
    while i > 0 and self.q[i - 1][0] > t:
      i -= 1
    self.q.insert(i, (t, [float(p[0]), float(p[1]), float(p[2])], info))

  def drain(self, now):
    i = 0
    while i < len(self.q) and self.q[i][0] <= now + 1e-9:
      i += 1
    out, self.q = self.q[:i], self.q[i:]
    return out

  def clear(self):
    self.q = []
    self.off = None


class PoseBuffer:
  """Robot pose messages; `estimate` = median over the last `window` s (robot standing still)."""

  def __init__(self):
    self.items = []  # (recv local t, x, y, yaw, rms)

  def push(self, msg, now):
    try:
      self.items.append((now, float(msg["x"]), float(msg["y"]), float(msg["yaw"]), float(msg.get("rms", 0.0))))
    except (KeyError, TypeError, ValueError):
      return
    self.items = self.items[-200:]

  def estimate(self, now, window=1.0, max_age=0.5):
    it = [x for x in self.items if now - x[0] <= window]
    if not it or now - it[-1][0] > max_age:
      return None
    a = np.array(it)
    y0 = a[-1, 3]
    dyaw = np.arctan2(np.sin(a[:, 3] - y0), np.cos(a[:, 3] - y0))  # unwrap around the newest
    yaw = float(y0 + np.median(dyaw))
    return dict(x=float(np.median(a[:, 1])), y=float(np.median(a[:, 2])), yaw=math.atan2(math.sin(yaw), math.cos(yaw)),
                rms=float(np.median(a[:, 4])), n=len(it), std_xy=float(np.hypot(a[:, 1].std(), a[:, 2].std())),
                std_yaw=float(np.std(dyaw)), span=float(a[-1, 0] - a[0, 0]))


class LiveLink:
  """UDP listener thread (robot side)."""

  def __init__(self, port=9872, host="0.0.0.0", latency=0.0, log=print, clock=time.monotonic):
    self.feed = BallFeed(latency)
    self.poses = PoseBuffer()
    self.clock = clock
    self.log = log
    self.lock = threading.Lock()
    self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    self.sock.bind((host, port))
    self.sock.settimeout(0.2)
    self.stats = dict(ball=0, pose=0, other=0, bad=0)
    self.pongs = []
    self.running = True
    self.thread = threading.Thread(target=self._loop, daemon=True)
    self.thread.start()

  def _loop(self):
    while self.running:
      try:
        data, _ = self.sock.recvfrom(65536)
      except socket.timeout:
        continue
      except OSError:
        break
      now = self.clock()
      wall = time.time()
      try:
        msg = json.loads(data.decode())
      except (ValueError, UnicodeDecodeError):
        self.stats["bad"] += 1
        continue
      for m in msg if isinstance(msg, list) else [msg]:
        if not isinstance(m, dict):
          continue
        typ = m.get("type")
        with self.lock:
          if typ is None:
            # latency bookkeeping: LiDAR stamp, LiDAR PC send time / processing / age, robot receive times
            info = dict(tl=m.get("t"), tw=m.get("tw"), pr=m.get("pr"), ag=m.get("ag"), rw=wall, rm=now)
            self.feed.push_net(m, now, info=info)
            self.stats["ball"] += 1
          elif typ == "ping":
            self.pongs.append((m, wall))
          elif typ == "robot_pose":
            self.poses.push(m, now)
            self.stats["pose"] += 1
          else:
            self.stats["other"] += 1

  def drain(self, now):
    with self.lock:
      return self.feed.drain(now)

  def probe_clock(self, host, port=9873, n=20, timeout=0.3):
    """Clock offset LiDAR PC - robot (wall clocks) from UDP round trips to udp_echo.py on the LiDAR host.
    Uses the sample with the smallest RTT: offset = th - (t0 + t1) / 2. Returns dict or None."""
    best, rtts = None, []
    for i in range(n):
      t0 = time.time()
      try:
        self.sock.sendto(json.dumps({"type": "ping", "id": i, "t0": t0}).encode(), (host, port))
      except OSError as e:
        return dict(error=repr(e))
      t_end = time.monotonic() + timeout
      got = None
      while time.monotonic() < t_end and got is None:
        with self.lock:
          for k, (m, t1) in enumerate(self.pongs):
            if m.get("id") == i and m.get("t0") == t0:
              got = (m, t1)
              del self.pongs[k]
              break
        time.sleep(0.001)
      if got is None:
        continue
      m, t1 = got
      rtt = t1 - t0
      rtts.append(rtt)
      off = m["th"] - (t0 + t1) / 2
      if best is None or rtt < best[0]:
        best = (rtt, off)
      time.sleep(0.01)
    if best is None:
      return None
    return dict(offset=best[1], rtt_min_ms=best[0] * 1e3, rtt_p50_ms=float(np.median(rtts)) * 1e3, n=len(rtts), at=time.time())

  def pose(self, now, **kw):
    with self.lock:
      return self.poses.estimate(now, **kw)

  def close(self):
    self.running = False
    try:
      self.sock.close()
    except OSError:
      pass
