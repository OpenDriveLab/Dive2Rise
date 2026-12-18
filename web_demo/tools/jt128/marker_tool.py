#!/usr/bin/env python3
"""Robot marker tool: live JT128 point cloud + the robot's reflective markers in a browser, marker
template setup, and verification of the LiDAR robot pose against tape-measured floor marks.

Standalone: subscribes to /lidar_points itself (a second subscriber next to jt128_web_ball_node.py is
fine), uses the same calibration file (~/.config/k1_jt128/calib.json) and the same pose fit
(robot_pose.RobotPoseTracker) as the ball node / robot, so what it shows is what the robot would get.

  python3 marker_tool.py                      # on the LiDAR PC, ROS sourced (run_marker_tool.sh does that)
  python3 marker_tool.py --fake               # no LiDAR / no ROS: synthetic cloud, robot movable from the page
  -> http://<host>:8091

Page:
  3D view       cloud (orange = reflectivity >= thr), marker candidates (green = usable, red = rejected,
                with the reason), fitted template (cyan), robot pose arrow, home ring, field axes,
                selected verification target (white), ball candidates (yellow)
  top view      1.2 m x 1.2 m around the robot, 5 cm grid: where the markers are, residuals
  pick + fit    click bright points (3D / top view / table) as T = trunk marker (robot position),
                L / R = shoulder balls; "fit rigid body" (1 s mean): origin = T (+ body offset) on the
                floor, x forward = perpendicular to the shoulder line -> template (T, L, R); every frame
                the rigid template is fitted to the three tracked points
  template      other ways (page "Other ways"): robot on home facing +x, or body coordinates typed in.
                "write to calibration" = ball node's control port (127.0.0.1:9871) if it runs, else the file
  verify        targets (x, y, yaw) that you tape on the floor; put the robot there, capture 2 s ->
                mean / std / error; results appended to ~/k1_marker_verify/results.jsonl
  floor axis    yellow = ball candidate (big bright cluster, 1 s mean): put the ball on (0,0) and
                (2,0) to tape the field +x axis on the floor
Every accepted pose is also logged to ~/k1_marker_verify/pose_<time>.jsonl (LiDAR stamp + wall time)
for offline comparison with the robot's IMU yaw.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import socket
import sys
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from jt128_web_ball_node import DEFAULT_CALIB_FILE, NOMINAL_RPY, FieldFrame, cluster_points, rot_rpy  # noqa: E402
from robot_pose import RobotPoseTracker, kabsch2  # noqa: E402

VENDOR = HERE.parent.parent / "public" / "vendor"
PASS_POS, PASS_YAW = 0.025, math.radians(2.0)
ROLES = ("T", "L", "R")  # trunk marker (= robot position), left shoulder, right shoulder
ROLE_NAME = {"T": "Trunk", "L": "L shoulder", "R": "R shoulder"}
GATE = 0.15  # m, a picked marker follows the nearest cluster within this between updates


def rot2(th):
  c, s = math.cos(th), math.sin(th)
  return np.array([[c, -s], [s, c]])


def wrap(a):
  return math.atan2(math.sin(a), math.cos(a))


def pairwise(P):
  P = np.asarray(P, float)
  return [round(float(np.linalg.norm(P[i] - P[j])), 4) for i, j in ((0, 1), (0, 2), (1, 2))]


def sym_template(C, pair, d):
  """Template from a mirror-symmetric marker pair (same height, same body x, left/right of the
  sagittal plane) + d = feet centre forward of the pair's midpoint (m, along the robot's heading).
  C: (3, 3) current marker positions (field). Returns (template (3,3) in body coords, pose dict)."""
  C = np.asarray(C, float)
  A, B = C[pair[0]], C[pair[1]]
  r = B[:2] - A[:2]
  fwd = np.array([-r[1], r[0]]) / max(np.linalg.norm(r), 1e-9)
  if fwd[0] < 0:  # the robot faces roughly +x (the thrower); fixes the left/right labelling
    fwd = -fwd
  yaw = math.atan2(fwd[1], fwd[0])
  origin = (A[:2] + B[:2]) / 2 + fwd * d
  Ri = rot2(-yaw)
  T = np.array([[*(Ri @ (P[:2] - origin)), P[2]] for P in C])
  return T, dict(x=float(origin[0]), y=float(origin[1]), yaw=yaw, dz_pair=float(A[2] - B[2]))


def geo_pose(P, offset):
  """P = (trunk, left shoulder, right shoulder) in the field frame. Heading = perpendicular to the
  shoulder line (left -> right turned +90 deg), position = trunk marker + R(yaw) offset."""
  T, L, R = (np.asarray(p, float) for p in P)
  r = R[:2] - L[:2]
  fwd = np.array([-r[1], r[0]]) / max(np.linalg.norm(r), 1e-9)
  yaw = math.atan2(fwd[1], fwd[0])
  o = T[:2] + rot2(yaw) @ np.asarray(offset, float)
  mid = (L[:2] + R[:2]) / 2
  rel = rot2(-yaw) @ (T[:2] - mid)
  return dict(x=float(o[0]), y=float(o[1]), yaw=yaw, width=float(np.linalg.norm(r)), dz_sh=float(L[2] - R[2]),
              trunk_rel=[float(rel[0]), float(rel[1]), float(T[2] - (L[2] + R[2]) / 2)])


class Lab:
  """Everything that is computed from the clouds; all access under self.lock."""

  def __init__(self, a):
    self.a = a
    self.lock = threading.Lock()
    self.frame = FieldFrame(0.56, 0.0, 1.79, list(NOMINAL_RPY))
    self.calib_mtime = None
    self.reload_calib(force=True)
    self.thr = a.thr
    self.tr = RobotPoseTracker(None, center=tuple(a.center), radius=a.radius)
    self.tpl_source = "none"
    self.local_tpl = None  # template set here and not yet written
    self._sync_template()
    self.axis_sign = np.array([float(v) for v in os.environ.get("JT128_LIDAR_AXIS_SIGN", "1 1 1").split()])
    self.cloud = np.zeros((0, 4), np.float32)
    self.n_raw = 0
    self.frames_t = deque(maxlen=40)
    self.pose = None
    self.pose_hist = deque(maxlen=400)  # (t, x, y, yaw) of accepted poses (active source)
    self.auto_pose = self.man_pose = self.geo_pose = None
    self.auto_t = -1e9
    self.sel = {}  # role -> {"f", "hist", "lost"}: markers picked on the page
    self.offset = [0.0, 0.0]  # robot position = trunk marker + R(yaw) offset (body fwd, left; m)
    self.bwin = deque(maxlen=6)  # bright points per frame (field), robot area
    self.cands = []
    self.balls = deque(maxlen=20)  # (t, centre) of the top ball candidate
    self.ball_now = []
    self.job = None
    self.results = []
    self.out_dir = Path(os.path.expanduser(a.out_dir))
    self.out_dir.mkdir(parents=True, exist_ok=True)
    self.pose_log = open(self.out_dir / time.strftime("pose_%Y%m%d_%H%M%S.jsonl"), "a", encoding="utf-8")
    self.last_t = None
    self.k = 0
    self.warn = None
    self.fake = {}

  # ------------------------------------------------------------------ calibration / template
  def reload_calib(self, force=False):
    p = self.a.calib_file
    m = os.path.getmtime(p) if p and os.path.isfile(p) else None
    if not force and m == self.calib_mtime:
      return False
    self.calib_mtime = m
    fr = FieldFrame(0.56, 0.0, 1.79, list(NOMINAL_RPY))
    fr.load(p)
    self.frame = fr
    return True

  def _sync_template(self):
    if self.local_tpl is not None:
      self.tr.set_template(self.local_tpl)
      return
    T = self.frame.markers_body
    self.tr.set_template(T)
    self.tpl_source = "calib.json" if self.tr.template is not None else "none"

  def poll_calib(self):
    with self.lock:
      if self.reload_calib():
        if self.local_tpl is not None and self.frame.markers_body is not None and \
           np.allclose(np.asarray(self.frame.markers_body, float)[:3], self.local_tpl, atol=1e-4):
          self.local_tpl = None
        self._sync_template()

  def to_field(self, L):
    B = L @ rot_rpy(self.frame.level_rpy).T
    fr = self.frame
    c, s = math.cos(fr.yaw), math.sin(fr.yaw)
    dx, dy = B[:, 0] - fr.home_x_b, B[:, 1] - fr.home_y_b
    return np.stack([c * dx + s * dy, -s * dx + c * dy, B[:, 2] + fr.lidar_height], axis=1)

  def to_lidar(self, F):
    """Inverse of to_field (fake source)."""
    fr = self.frame
    c, s = math.cos(fr.yaw), math.sin(fr.yaw)
    bx = c * F[:, 0] - s * F[:, 1] + fr.home_x_b
    by = s * F[:, 0] + c * F[:, 1] + fr.home_y_b
    B = np.stack([bx, by, F[:, 2] - fr.lidar_height], axis=1)
    return (B @ rot_rpy(fr.level_rpy)) / self.axis_sign

  # ------------------------------------------------------------------ per cloud
  def process(self, t, L, I):
    with self.lock:
      self._process(t, L, I)

  def _process(self, t, L, I):
    L = np.asarray(L, np.float64) * self.axis_sign
    I = np.zeros(len(L)) if I is None else np.asarray(I, np.float64)
    ok = np.isfinite(L).all(1)
    r = np.linalg.norm(L, axis=1)
    ok &= (r > 0.3) & (r < 8.0)
    L, I = L[ok], I[ok]
    F = self.to_field(L)
    self.n_raw = len(F)
    self.frames_t.append(time.monotonic())
    self.last_t = t
    self.k += 1
    # display cloud: dense near the robot, sparse elsewhere
    box = (F[:, 0] > -2.5) & (F[:, 0] < 7) & (np.abs(F[:, 1]) < 4.5) & (F[:, 2] > -0.3) & (F[:, 2] < 3.0)
    c = self.pose or dict(x=0.0, y=0.0)
    near = box & (np.hypot(F[:, 0] - c["x"], F[:, 1] - c["y"]) < 1.5)
    far = np.flatnonzero(box & ~near)
    nn = np.flatnonzero(near)
    rng = np.random.default_rng(self.k)
    if len(nn) > 25000:
      nn = rng.choice(nn, 25000, replace=False)
    if len(far) > 20000:
      far = rng.choice(far, 20000, replace=False)
    sel = np.concatenate([nn, far])
    self.cloud = np.concatenate([F[sel], I[sel, None]], axis=1).astype(np.float32)
    # markers: the automatic fit gets the same input as the ball node's track_robot
    bright = I >= self.thr
    Fb = F[bright]
    reg = (Fb[:, 0] > -2.0) & (Fb[:, 0] < 4.0) & (np.abs(Fb[:, 1]) < 3.0) & (Fb[:, 2] > 0.05) & (Fb[:, 2] < 2.2)
    self.bwin.append(Fb[reg])
    auto = self.tr.add(t, Fb)
    if auto is not None:
      self.auto_pose, self.auto_t = auto, t
    elif t - self.auto_t > 1.0:
      self.auto_pose = None
    man = None
    if self.k % 2 == 0:
      self.cands = self.analyze()
      man = self.track_manual(t)
    pose = man if self.manual_mode() else auto
    if pose is not None:
      self.pose = pose
      self.pose_hist.append((t, pose["x"], pose["y"], pose["yaw"]))
      self.pose_log.write(json.dumps(dict(t=t, wall=round(time.time(), 4), **{k: pose[k] for k in ("x", "y", "yaw", "rms", "rms_z")})) + "\n")
      if self.k % 40 == 0:
        self.pose_log.flush()
    elif self.pose is not None and self.pose_hist and t - self.pose_hist[-1][0] > 1.0:
      self.pose = None
    self.find_ball(t, F, I)
    j = self.job
    if j is not None and t >= j["t_end"]:
      self.finish_job()

  def manual_mode(self):
    return len(self.sel) == 3

  def track_manual(self, t):
    """Picked markers follow their nearest cluster; with all three: geometric pose (trunk point +
    shoulder line) and, with a template, the rigid fit of the template to the three picked points."""
    self.man_pose = self.geo_pose = None
    if not self.sel:
      return None
    cands = [c for c in self.cands if c["ext_cm"] < self.tr.max_extent * 100]
    used = set()
    for r in ROLES:
      sv = self.sel.get(r)
      if sv is None:
        continue
      best = None
      for i, c in enumerate(cands):
        d = math.dist(c["f"], sv["f"])
        if i not in used and d < GATE and (best is None or d < best[0]):
          best = (d, i)
      sv["lost"] = best is None
      if best is not None:
        used.add(best[1])
        sv["f"] = cands[best[1]]["f"]
        sv["hist"].append((t, sv["f"]))
    if not self.manual_mode() or any(self.sel[r]["lost"] for r in ROLES):
      return None
    P = np.array([self.sel[r]["f"] for r in ROLES])
    self.geo_pose = geo_pose(P, self.offset)
    T = self.tr.template
    if T is None:
      return None
    th, tt, rms, rmsz = kabsch2(T, P)
    self.man_pose = dict(t=t, x=float(tt[0]), y=float(tt[1]), yaw=wrap(th), rms=rms, rms_z=rmsz)
    return self.man_pose

  def analyze(self):
    """All small bright clusters in the robot area (last frames), with why each is (not) usable by the
    automatic fit."""
    tr = self.tr
    pts = [(i, p) for i, F in enumerate(self.bwin) for p in F]
    if not pts:
      return []
    idx = np.array([i for i, _ in pts])
    P = np.array([p for _, p in pts])
    if len(P) > 3000:
      s = np.random.default_rng(0).choice(len(P), 3000, replace=False)
      idx, P = idx[s], P[s]
    zband = None
    if tr.template is not None:
      zband = (tr.template[:, 2].min() - tr.z_band, tr.template[:, 2].max() + tr.z_band)
    out = []
    nfr = max(len(self.bwin), 1)
    for cl in cluster_points(P, tr.tol):
      q = P[cl]
      hit = len(np.unique(idx[cl])) / nfr
      ext = float(np.ptp(q, axis=0).max())
      z = float(q[:, 2].mean())
      why = []
      if ext >= tr.max_extent:
        why.append(f"too big {ext * 100:.0f}cm")
      if hit < tr.min_hit:
        why.append(f"hit rate {hit:.0%}")
      if zband and not (zband[0] <= z <= zband[1]):
        why.append("height outside template range")
      out.append(dict(f=[round(float(v), 4) for v in q.mean(0)], std_cm=round(float(q.std(0)[:2].max()) * 100, 2),
                      n=int(len(cl)), hit=round(hit, 2), ext_cm=round(ext * 100, 1), ok=not why, why=", ".join(why)))
    out.sort(key=lambda d: (not d["ok"], -d["hit"], -d["n"]))
    return out[:20]

  def find_ball(self, t, F, I):
    m = (I >= self.a.ball_thr) & (F[:, 0] > -1.5) & (F[:, 0] < 6.5) & (np.abs(F[:, 1]) < 4) & (F[:, 2] > -0.2)
    P = F[m]
    if len(P) > 1500:
      P = P[np.random.default_rng(1).choice(len(P), 1500, replace=False)]
    found = []
    if len(P) >= 2:
      for cl in cluster_points(P, 0.08):
        q = P[cl]
        ext = float(np.ptp(q, axis=0).max())
        if len(q) >= 2 and 0.08 <= ext <= 0.35:
          found.append(dict(f=q.mean(0), n=len(q), ext=ext))
    found.sort(key=lambda d: -d["n"])
    self.ball_now = found[:3]
    if found:
      self.balls.append((t, found[0]["f"]))

  # ------------------------------------------------------------------ verification capture
  def start_job(self, target, dur):
    if self.last_t is None:
      raise ValueError("no point cloud yet")
    if self.tr.template is None:
      raise ValueError("no template, build one first")
    self.job = dict(target=target, t0=self.last_t, t_end=self.last_t + dur, dur=dur)

  def finish_job(self):
    j, self.job = self.job, None
    P = np.array([(x, y, w) for t, x, y, w in self.pose_hist if j["t0"] <= t <= j["t_end"]]).reshape(-1, 3)
    tg = j["target"]
    row = dict(name=tg.get("name", "?"), target=[tg["x"], tg["y"], tg["yaw_deg"]], n=int(len(P)), dur=j["dur"],
               wall=time.strftime("%H:%M:%S"))
    if len(P) < 5:
      row.update(ok=False, note=f"only {len(P)} valid poses (markers not recognized?)")
    else:
      yaw = math.atan2(np.sin(P[:, 2]).mean(), np.cos(P[:, 2]).mean())
      dyaw = np.array([wrap(v - yaw) for v in P[:, 2]])
      mx, my = float(P[:, 0].mean()), float(P[:, 1].mean())
      ex, ey = mx - tg["x"], my - tg["y"]
      eyaw = wrap(yaw - math.radians(tg["yaw_deg"]))
      row.update(meas=[round(mx, 4), round(my, 4), round(math.degrees(yaw), 2)],
                 std=[round(float(P[:, 0].std()) * 100, 2), round(float(P[:, 1].std()) * 100, 2), round(math.degrees(float(dyaw.std())), 2)],
                 err=[round(ex * 100, 1), round(ey * 100, 1), round(math.degrees(eyaw), 2)],
                 ok=bool(math.hypot(ex, ey) <= PASS_POS and abs(eyaw) <= PASS_YAW))
    self.results.append(row)
    with open(self.out_dir / "results.jsonl", "a", encoding="utf-8") as f:
      f.write(json.dumps(dict(row, template=self.tr.template.tolist() if self.tr.template is not None else None,
                              date=time.strftime("%Y-%m-%d"))) + "\n")

  # ------------------------------------------------------------------ state for the page
  def matched(self):
    """Template placed at the current pose + nearest candidate for each template point."""
    if self.pose is None or self.tr.template is None:
      return None
    T = self.tr.template
    R = rot2(self.pose["yaw"])
    W = np.array([[*(R @ p[:2] + [self.pose["x"], self.pose["y"]]), p[2]] for p in T])
    C = [c for c in self.cands if c["ok"]]
    res = []
    for w in W:
      if C:
        d = [math.dist(w[:2], c["f"][:2]) for c in C]
        i = int(np.argmin(d))
        res.append(dict(t=[round(float(v), 4) for v in w], c=C[i]["f"], res_cm=round(d[i] * 100, 2)))
      else:
        res.append(dict(t=[round(float(v), 4) for v in w], c=None, res_cm=None))
    return res

  def state(self):
    ft = list(self.frames_t)
    hz = (len(ft) - 1) / (ft[-1] - ft[0]) if len(ft) > 2 and ft[-1] > ft[0] else 0.0
    if ft and time.monotonic() - ft[-1] > 1.5:
      hz = 0.0
    recent = [(t, x, y, w) for t, x, y, w in self.pose_hist if self.last_t is not None and self.last_t - t <= 1.0]
    stat = None
    if len(recent) >= 3:
      A = np.array(recent)
      yaw = math.atan2(np.sin(A[:, 3]).mean(), np.cos(A[:, 3]).mean())
      stat = dict(x=float(np.median(A[:, 1])), y=float(np.median(A[:, 2])), yaw=yaw,
                  sx_cm=float(A[:, 1].std() * 100), sy_cm=float(A[:, 2].std() * 100),
                  syaw_deg=math.degrees(float(np.std([wrap(v - yaw) for v in A[:, 3]]))), n=len(A))
    ok = [c for c in self.cands if c["ok"]][:3]
    sym = None
    if len(ok) == 3:
      C = np.array([c["f"] for c in ok])
      dz = [(abs(C[i][2] - C[j][2]), (i, j)) for i, j in ((0, 1), (0, 2), (1, 2))]
      sym = dict(auto_pair=min(dz)[1])
    ball = None
    if self.balls and self.last_t is not None:
      B = np.array([f for t, f in self.balls if self.last_t - t <= 1.0])
      if len(B) >= 3:
        ball = dict(f=[round(float(v), 4) for v in B.mean(0)], std_cm=round(float(B[:, :2].std(0).max()) * 100, 2), n=len(B))
    tpl = self.tr.template
    t0 = self.pose_hist[-1][0] if self.pose_hist else 0
    trace = [(round(t - t0, 3), round(math.degrees(w), 2)) for t, x, y, w in self.pose_hist if t0 - t <= 10]
    return dict(
      fake=self.a.fake, hz=round(hz, 1), n_raw=self.n_raw, n_cloud=len(self.cloud), thr=self.thr,
      calib=dict(path=self.frame.path, saved=self.frame.saved, home_x_b=self.frame.home_x_b, home_y_b=self.frame.home_y_b,
                 lidar_height=self.frame.lidar_height, yaw_deg=round(math.degrees(self.frame.yaw), 2),
                 markers_body=self.frame.markers_body),
      template=None if tpl is None else tpl.round(4).tolist(), tpl_source=self.tpl_source,
      tpl_dist=None if tpl is None else pairwise(tpl),
      unsaved=self.local_tpl is not None,
      pose=self.pose, stat=stat, cands=self.cands, ok3=[c["f"] for c in ok],
      ok3_dist=pairwise([c["f"] for c in ok]) if len(ok) == 3 else None,
      matched=self.matched(), sym=sym, ball=ball, ball_now=[dict(f=b["f"].round(3).tolist(), ext=round(b["ext"], 3)) for b in self.ball_now],
      job=None if self.job is None else dict(name=self.job["target"].get("name"), left=round(self.job["t_end"] - (self.last_t or 0), 1)),
      results=self.results[-60:], trace=trace,
      mode="manual" if self.manual_mode() else "auto", offset=self.offset,
      sel={r: dict(f=v["f"], lost=v["lost"]) for r, v in self.sel.items()},
      sel_dist=pairwise([self.sel[r]["f"] for r in ROLES]) if self.manual_mode() else None,
      auto_pose=self.auto_pose, man_pose=self.man_pose, geo_pose=self.geo_pose,
      lidar_f=self.lidar_pos(),
    )

  def lidar_pos(self):
    fr = self.frame
    c, s = math.cos(fr.yaw), math.sin(fr.yaw)
    return [c * -fr.home_x_b + s * -fr.home_y_b, -s * -fr.home_x_b + c * -fr.home_y_b, fr.lidar_height]

  # ------------------------------------------------------------------ commands
  def cmd(self, req):
    c = req.get("cmd")
    with self.lock:
      if c == "thr":
        self.thr = float(req["value"])
        self.tr.frames = []
      elif c == "capture":
        tg = req["target"]
        self.start_job(dict(name=str(tg.get("name", "")), x=float(tg["x"]), y=float(tg["y"]), yaw_deg=float(tg["yaw_deg"])),
                       float(req.get("dur", 2.0)))
      elif c == "clear_results":
        self.results = []
      elif c == "tpl_here":
        ok = [cc for cc in self.cands if cc["ok"] or cc["why"] == "height outside template range"]
        if len(ok) < 3:
          raise ValueError(f"need 3 usable markers, only {len(ok)} now")
        T = sorted([cc["f"] for cc in ok[:3]], key=lambda p: -p[1])
        self.set_local(np.array(T))
      elif c == "tpl_sym":
        C = np.array(req.get("points") or [cc["f"] for cc in self.cands if cc["ok"]][:3], float)
        if len(C) != 3:
          raise ValueError("need exactly 3 usable markers")
        T, pose = sym_template(C, [int(v) for v in req["pair"]], float(req.get("d", 0.0)))
        self.set_local(T)
        return dict(sym_pose=dict(x=pose["x"], y=pose["y"], yaw_deg=math.degrees(pose["yaw"]), dz_pair_cm=pose["dz_pair"] * 100))
      elif c == "pick":
        r = req["role"]
        if r not in ROLES:
          raise ValueError(f"role {r!r}")
        f = [float(v) for v in req["f"]]
        for k2 in [k2 for k2, v in self.sel.items() if k2 != r and math.dist(v["f"], f) < 0.02]:
          del self.sel[k2]
        self.sel[r] = dict(f=f, hist=deque(maxlen=60), lost=False)
      elif c == "unpick":
        if req.get("role"):
          self.sel.pop(req["role"], None)
        else:
          self.sel = {}
      elif c == "offset":
        self.offset = [float(req["fwd"]), float(req["left"])]
      elif c == "fit_body":
        return self.fit_body()
      elif c == "tpl_body":
        T = np.array(req["T"], float).reshape(3, 3)
        self.set_local(T)
      elif c == "tpl_discard":
        self.local_tpl = None
        self._sync_template()
      elif c == "tpl_write":
        if self.local_tpl is None:
          raise ValueError("no unsaved template")
        return self.write_template(self.local_tpl)
      elif c == "fake":
        if not self.a.fake:
          raise ValueError("not in --fake mode")
        self.fake.update({k: float(v) for k, v in req.items() if k in ("x", "y", "yaw_deg", "ball_x", "ball_y", "bias_deg")})
      else:
        raise ValueError(f"unknown cmd {c!r}")
    return {}

  def fit_body(self):
    """Rigid body from the three picked markers, averaged over the last 1 s: body frame = origin at
    the trunk marker (+ offset), x forward = perpendicular to the shoulder line, z up."""
    if not self.manual_mode():
      raise ValueError("pick 3 points first: Trunk, L shoulder, R shoulder")
    P = []
    for r in ROLES:
      h = [f for t, f in self.sel[r]["hist"] if self.last_t - t <= 1.0]
      if len(h) < 5 or self.sel[r]["lost"]:
        raise ValueError(f"{ROLE_NAME[r]}: tracking unstable over the last 1 s ({len(h)} hits); keep the robot still and retry")
      P.append(np.mean(h, axis=0))
    P = np.array(P)
    g = geo_pose(P, self.offset)
    note = ""
    if abs(g["yaw"]) > math.pi / 2:  # forward points away from the thrower: left/right swapped
      self.sel["L"], self.sel["R"] = self.sel["R"], self.sel["L"]
      P = P[[0, 2, 1]]
      g = geo_pose(P, self.offset)
      note = "L/R shoulders were swapped (heading pointed away from the thrower); swapped automatically."
    Ri = rot2(-g["yaw"])
    T = np.array([[*(Ri @ (p[:2] - [g["x"], g["y"]])), p[2]] for p in P])
    self.set_local(T)
    return dict(note=note, pose=dict(x=g["x"], y=g["y"], yaw_deg=math.degrees(g["yaw"])), width_cm=g["width"] * 100,
                dz_sh_cm=g["dz_sh"] * 100, trunk_rel_cm=[v * 100 for v in g["trunk_rel"]], T=T.round(4).tolist())

  def set_local(self, T):
    T = np.asarray(T, float)
    d = pairwise(T)
    if min(d) < 0.08:
      raise ValueError(f"markers too close {d} (min 8 cm, 15+ cm recommended)")
    if max(d) - min(d) < 0.02:
      self.warn = "triangle is nearly equilateral; the auto fit may mismatch the points"
    self.local_tpl = T
    self.tpl_source = "local (not written)"
    self.tr.set_template(T)
    self.tr.last = None

  def write_template(self, T):
    """Through the ball node's control port (it saves calib.json) if it runs, else directly."""
    T = [[round(float(v), 4) for v in p] for p in T]
    m0 = self.calib_mtime
    path = self.a.calib_file
    try:
      s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
      s.sendto(json.dumps({"cmd": "set", "calib": {"markers_body": T}}).encode(), ("127.0.0.1", self.a.ctl_port))
      s.close()
    except OSError:
      pass
    self.lock.release()
    try:
      for _ in range(15):
        time.sleep(0.1)
        m = os.path.getmtime(path) if os.path.isfile(path) else None
        if m != m0:
          break
    finally:
      self.lock.acquire()
    via = "ball node"
    if (os.path.getmtime(path) if os.path.isfile(path) else None) == m0:
      fr = FieldFrame(0.56, 0.0, 1.79, list(NOMINAL_RPY))
      fr.load(path)
      fr.path = path
      fr.markers_body = T
      fr.save()
      via = "file directly (ball node not running)"
    self.reload_calib(force=True)
    self.local_tpl = None
    self._sync_template()
    return dict(written=via, path=path)


# ---------------------------------------------------------------------- fake LiDAR
FAKE_MARKERS = np.array([[-0.08, 0.0, 0.62], [-0.02, 0.13, 0.84], [-0.02, -0.13, 0.84]])  # trunk patch, L/R shoulder balls


def box_pts(rng, c, size, n, R, p0):
  """Random points on the surface of a box (centre c, size) in body coords -> field."""
  u = rng.uniform(-0.5, 0.5, (n, 3)) * size
  ax = rng.integers(0, 3, n)
  u[np.arange(n), ax] = np.sign(rng.uniform(-1, 1, n)) * size[ax] / 2
  q = u + c
  return np.concatenate([q[:, :2] @ R.T + p0, q[:, 2:]], axis=1)


def fake_loop(lab, rate=20.0):
  rng = np.random.default_rng(0)
  lab.fake = dict(x=0.0, y=0.0, yaw_deg=0.0, ball_x=99.0, ball_y=0.0, bias_deg=0.0)
  gx, gy = np.meshgrid(np.arange(-1.5, 6, 0.06), np.arange(-3, 3, 0.06))
  floor = np.stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)], 1)
  goal = np.concatenate([np.stack([np.full(60, -0.6), np.full(60, s * 1.4), np.linspace(0, 1.4, 60)], 1) for s in (-1, 1)] +
                        [np.stack([np.full(100, -0.6), np.linspace(-1.4, 1.4, 100), np.full(100, 1.4)], 1)])
  t0 = time.time()
  k = 0
  while True:
    f = lab.fake
    yaw = math.radians(f["yaw_deg"])
    R, p0 = rot2(yaw), np.array([f["x"], f["y"]])
    body = np.concatenate([
      box_pts(rng, np.array([0.0, 0.0, 0.66]), np.array([0.14, 0.26, 0.32]), 1500, R, p0),
      box_pts(rng, np.array([0.0, 0.0, 0.92]), np.array([0.12, 0.12, 0.14]), 400, R, p0),
      box_pts(rng, np.array([0.0, 0.08, 0.25]), np.array([0.08, 0.07, 0.48]), 600, R, p0),
      box_pts(rng, np.array([0.0, -0.08, 0.25]), np.array([0.08, 0.07, 0.48]), 600, R, p0),
      box_pts(rng, np.array([0.0, 0.18, 0.6]), np.array([0.06, 0.06, 0.34]), 300, R, p0),
      box_pts(rng, np.array([0.0, -0.18, 0.6]), np.array([0.06, 0.06, 0.34]), 300, R, p0),
    ])
    # markers: the real ones may be stuck on slightly asymmetrically -> bias_deg rotates the true layout
    Mb = FAKE_MARKERS.copy()
    Mb[:, :2] = Mb[:, :2] @ rot2(math.radians(f["bias_deg"])).T
    mk = []
    lid = np.array(lab.lidar_pos())
    for i, m in enumerate(Mb):
      w = np.concatenate([R @ m[:2] + p0, m[2:]])
      if i == 0:  # flat patch on the trunk (normal = backwards, towards the LiDAR)
        a = rng.uniform(0, 2 * math.pi, 18)
        rr = 0.025 * np.sqrt(rng.uniform(0, 1, 18))
        d = np.stack([np.zeros(18), rr * np.cos(a), rr * np.sin(a)], 1)
        d[:, :2] = d[:, :2] @ R.T
      else:  # ball r = 2.5 cm: only the half facing the LiDAR returns points
        v = rng.normal(0, 1, (60, 3))
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        v = v[v @ (lid - w) > 0][:18]
        d = 0.025 * v
      mk.append(w + d + rng.normal(0, 0.004, d.shape))
    mk = np.concatenate(mk)
    parts = [floor + rng.normal(0, 0.005, floor.shape), goal, body + rng.normal(0, 0.005, body.shape), mk]
    inten = [np.full(len(floor), 8.0), np.full(len(goal), 40.0), np.full(len(body), 25.0), np.full(len(mk), 200.0)]
    if f["ball_x"] < 50:
      v = rng.normal(0, 1, (120, 3))
      v /= np.linalg.norm(v, axis=1, keepdims=True)
      ball = np.array([f["ball_x"], f["ball_y"], 0.115]) + 0.115 * v
      parts.append(ball)
      inten.append(np.full(len(ball), 180.0))
    F = np.concatenate(parts)
    with lab.lock:
      L = lab.to_lidar(F)
    lab.process(time.time(), L, np.concatenate(inten))
    k += 1
    time.sleep(max(0.0, t0 + k / rate - time.time()))


# ---------------------------------------------------------------------- ROS source
def cloud_arrays(msg):
  DT = {1: "i1", 2: "u1", 3: "i2", 4: "u2", 5: "i4", 6: "u4", 7: "f4", 8: "f8"}
  e = ">" if msg.is_bigendian else "<"
  fields = {f.name: f for f in msg.fields}
  names = [n for n in ("x", "y", "z", "intensity") if n in fields]
  dt = np.dtype(dict(names=names, formats=[e + DT[fields[n].datatype] for n in names],
                     offsets=[fields[n].offset for n in names], itemsize=msg.point_step))
  buf = memoryview(msg.data)
  if msg.row_step == msg.width * msg.point_step:
    arr = np.frombuffer(buf, dtype=dt, count=msg.width * msg.height)
  else:
    arr = np.concatenate([np.frombuffer(buf[r * msg.row_step:], dtype=dt, count=msg.width) for r in range(msg.height)])
  L = np.stack([arr["x"], arr["y"], arr["z"]], 1).astype(np.float64)
  I = arr["intensity"].astype(np.float64) if "intensity" in names else None
  return L, I


def ros_loop(lab, a):
  import rclpy
  from rclpy.node import Node
  from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
  from sensor_msgs.msg import PointCloud2

  class N(Node):
    def __init__(self):
      super().__init__("k1_marker_tool")
      rel = ReliabilityPolicy.RELIABLE if a.qos == "reliable" else ReliabilityPolicy.BEST_EFFORT
      self.create_subscription(PointCloud2, a.topic, self.cb, QoSProfile(depth=1, history=HistoryPolicy.KEEP_LAST, reliability=rel))
      self.get_logger().info(f"{a.topic} -> http://0.0.0.0:{a.port}")

    def cb(self, msg):
      st = msg.header.stamp
      t = st.sec + st.nanosec * 1e-9
      L, I = cloud_arrays(msg)
      lab.process(t if t > 0 else time.time(), L, I)

  rclpy.init()
  node = N()
  try:
    rclpy.spin(node)
  except KeyboardInterrupt:
    pass
  finally:
    node.destroy_node()
    if rclpy.ok():
      rclpy.shutdown()


# ---------------------------------------------------------------------- HTTP
def make_handler(lab):
  page = HERE / "marker_tool.html"

  class H(BaseHTTPRequestHandler):
    def log_message(self, *args):
      pass

    def send(self, code, body, ctype):
      self.send_response(code)
      self.send_header("Content-Type", ctype)
      self.send_header("Content-Length", str(len(body)))
      self.send_header("Cache-Control", "no-store")
      self.end_headers()
      self.wfile.write(body)

    def do_GET(self):
      p = self.path.split("?")[0]
      if p in ("/", "/index.html"):
        return self.send(200, page.read_bytes(), "text/html; charset=utf-8")
      if p == "/state":
        with lab.lock:
          s = lab.state()
        return self.send(200, json.dumps(s).encode(), "application/json")
      if p == "/cloud.bin":
        with lab.lock:
          b = lab.cloud.tobytes()
        return self.send(200, b, "application/octet-stream")
      if p.startswith("/vendor/"):
        f = (VENDOR / p[len("/vendor/"):]).resolve()
        if VENDOR.resolve() in f.parents and f.is_file():
          return self.send(200, f.read_bytes(), "text/javascript")
      self.send(404, b"not found", "text/plain")

    def do_POST(self):
      if self.path != "/cmd":
        return self.send(404, b"not found", "text/plain")
      n = int(self.headers.get("Content-Length", 0))
      try:
        out = lab.cmd(json.loads(self.rfile.read(n) or b"{}"))
        w = getattr(lab, "warn", None)
        if w:
          out["warn"], lab.warn = w, None
        self.send(200, json.dumps(dict(ok=True, **out)).encode(), "application/json")
      except Exception as e:
        self.send(200, json.dumps(dict(ok=False, error=str(e))).encode(), "application/json")

  return H


def main():
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--port", type=int, default=8091)
  ap.add_argument("--fake", action="store_true", help="synthetic clouds, no ROS (robot movable from the page)")
  ap.add_argument("--topic", default="/lidar_points")
  ap.add_argument("--qos", choices=("reliable", "best_effort"), default="reliable")
  ap.add_argument("--calib-file", default=None,
                  help=f"default {DEFAULT_CALIB_FILE} (--fake: /tmp/k1_marker_tool_fake_calib.json)")
  ap.add_argument("--ctl-port", type=int, default=9871, help="ball node control port (template write)")
  ap.add_argument("--thr", type=float, default=float(os.environ.get("K1_POSE_THR", "100")), help="marker reflectivity threshold (= ball node --pose-thr)")
  ap.add_argument("--ball-thr", type=float, default=120.0, help="reflectivity threshold for the ball (floor-axis helper)")
  ap.add_argument("--radius", type=float, default=1.0, help="markers searched within this of the last pose / home (= --pose-radius)")
  ap.add_argument("--center", type=float, nargs=2, default=[0.0, 0.0], metavar=("X", "Y"),
                  help="field xy where the robot stands (= ball node --pose-center), first search centre")
  ap.add_argument("--out-dir", default="~/k1_marker_verify")
  a = ap.parse_args()
  if a.calib_file is None:
    a.calib_file = "/tmp/k1_marker_tool_fake_calib.json" if a.fake else DEFAULT_CALIB_FILE
  if not (VENDOR / "three" / "three.module.js").is_file():
    print(f"WARNING: {VENDOR}/three missing (run 'npm run vendor' in web_demo): the 3D view will not load", file=sys.stderr)
  lab = Lab(a)
  srv = ThreadingHTTPServer(("0.0.0.0", a.port), make_handler(lab))
  threading.Thread(target=srv.serve_forever, daemon=True).start()

  def calib_watch():
    while True:
      time.sleep(1.0)
      lab.poll_calib()
  threading.Thread(target=calib_watch, daemon=True).start()
  print(f"marker tool: http://0.0.0.0:{a.port}  calib {a.calib_file}  results -> {lab.out_dir}", flush=True)
  if a.fake:
    try:
      fake_loop(lab)
    except KeyboardInterrupt:
      pass
  else:
    ros_loop(lab, a)


if __name__ == "__main__":
  main()
