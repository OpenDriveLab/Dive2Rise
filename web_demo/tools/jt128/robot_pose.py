"""Robot pose from 3 retro-reflective markers (continuous; pure numpy, no ROS).

Same model as the page's calibration step 4 (public/js/calib.js fitRobot / kabsch2): the template is
the 3 marker positions in the field frame with the robot standing exactly on the home spot, facing
+x (`markers_body` in calib.json, written by "Save as template"). A fit M ~ R(th) T + t over xy then gives
the robot pose directly: position (t_x, t_y), heading th (field frame, 0 = facing the thrower).

Per LiDAR frame: bright points (reflectivity >= thr) near the robot, field frame. Points of the last
`window` frames are clustered (single linkage, `tol`); clusters that are small (extent < max_extent,
i.e. not the ball) and seen in >= min_hit of the frames are candidates; the best 3-of-candidates x
permutation by rms_xy + 0.5 rms_z is the pose. Candidates must lie at marker height (template z
+- z_band: the ball on the floor is not one); a match needs rms_xy <= max_rms, every marker within
1.5 max_rms and rms_z <= max_rms_z. The robot side takes the median over ~1 s (gk_robot/live_link.py).
"""
from __future__ import annotations

import itertools
import math

import numpy as np


def cluster_points(P, tol):
  """Single-linkage clusters (union-find over pairs closer than tol). Points are first merged into
  tol/2 voxels and the voxels are clustered (a ball-sized blob of hundreds of bright points made the
  per-point O(n^2) Python loop take ~100 ms per LiDAR frame on the LiDAR PC)."""
  P = np.asarray(P, float)
  if len(P) == 0:
    return []
  _, inv, cnt = np.unique(np.floor(P / (tol / 2)).astype(np.int64), axis=0, return_inverse=True, return_counts=True)
  inv = inv.reshape(-1)
  V = np.zeros((len(cnt), 3))
  np.add.at(V, inv, P)
  V /= cnt[:, None]
  order = np.argsort(inv, kind="stable")
  members = np.split(order, np.cumsum(cnt)[:-1])
  return [np.concatenate([members[v] for v in c]) for c in _cluster(V, tol)]


def _cluster(P, tol):
  n = len(P)
  parent = np.arange(n)

  def find(i):
    while parent[i] != i:
      parent[i] = parent[parent[i]]
      i = parent[i]
    return i
  for i in range(n):
    d = np.linalg.norm(P[i + 1:] - P[i], axis=1)
    for j in np.nonzero(d < tol)[0] + i + 1:
      ri, rj = find(i), find(int(j))
      if ri != rj:
        parent[rj] = ri
  roots = np.array([find(i) for i in range(n)])
  return [np.nonzero(roots == r)[0] for r in np.unique(roots)]


def kabsch2(T, M):
  """2-D rigid fit M ~ R(th) T + t over xy -> (th, t, rms_xy, rms_z). T, M: (n, 3)."""
  T, M = np.asarray(T, float), np.asarray(M, float)
  ct, cm = T[:, :2].mean(0), M[:, :2].mean(0)
  a, b = T[:, :2] - ct, M[:, :2] - cm
  sxx = float((a * b).sum())
  sxy = float((a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum())
  th = math.atan2(sxy, sxx)
  c, s = math.cos(th), math.sin(th)
  R = np.array([[c, -s], [s, c]])
  t = cm - R @ ct
  e = (T[:, :2] @ R.T + t) - M[:, :2]
  return th, t, float(np.sqrt((e ** 2).sum(1).mean())), float(np.sqrt(((T[:, 2] - M[:, 2]) ** 2).mean()))


class RobotPoseTracker:
  def __init__(self, template=None, *, center=(0.0, 0.0), radius=1.0, z_min=0.05, window=6, tol=0.04,
               max_extent=0.1, min_hit=0.3, max_rms=0.03, max_rms_z=0.05, z_band=0.15, max_cand=6, every=2,
               yaw_center=0.0, yaw_max=math.radians(60.0)):
    self.template = None if template is None else np.asarray(template, float)
    self.center, self.radius, self.z_min = center, radius, z_min
    self.window, self.tol, self.max_extent, self.min_hit = window, tol, max_extent, min_hit
    self.max_rms, self.max_rms_z, self.z_band = max_rms, max_rms_z, z_band
    self.max_cand, self.every = max_cand, every
    # the keeper always stands with its back to the LiDAR, facing the thrower (field yaw ~ yaw_center):
    # marker assignments giving a yaw farther than yaw_max from it (e.g. the 180 deg flip of a near-symmetric
    # marker layout, seen in a real recording: +7 -> -174 deg) are never accepted
    self.yaw_center, self.yaw_max = yaw_center, yaw_max
    self.frames = []  # (t, F)
    self.n = 0
    self.last = None  # last accepted pose
    self.last_markers = None

  def set_template(self, template):
    self.template = None if template is None or len(template) < 3 else np.asarray(template, float)[:3]

  def add(self, t, F):
    """F: (n, 3) bright points in the field frame for one LiDAR frame. Returns a pose dict every
    `every` frames when the fit is accepted, else None."""
    F = np.asarray(F, float).reshape(-1, 3)
    c = self.last if self.last is not None else dict(x=self.center[0], y=self.center[1])
    k = (np.hypot(F[:, 0] - c["x"], F[:, 1] - c["y"]) < self.radius) & (F[:, 2] > self.z_min)
    self.frames.append((t, F[k]))
    self.frames = self.frames[-self.window:]
    self.n += 1
    if self.template is None or self.n % self.every or len(self.frames) < self.window:
      return None
    return self.fit(t)

  def candidates(self):
    pts = [(i, p) for i, (_, F) in enumerate(self.frames) for p in F]
    if len(pts) < 3:
      return []
    idx = np.array([i for i, _ in pts])
    P = np.array([p for _, p in pts])
    if len(P) > 3000:
      sel = np.random.default_rng(0).choice(len(P), 3000, replace=False)
      idx, P = idx[sel], P[sel]
    out = []
    zlo, zhi = self.template[:, 2].min() - self.z_band, self.template[:, 2].max() + self.z_band
    for c in cluster_points(P, self.tol):
      q = P[c]
      hit = len(np.unique(idx[c])) / len(self.frames)
      ext = float(np.ptp(q, axis=0).max())
      z = float(q[:, 2].mean())
      if ext < self.max_extent and hit >= self.min_hit and zlo <= z <= zhi:
        out.append(dict(f=q.mean(0), hit=hit, n=len(c)))
    out.sort(key=lambda d: -d["hit"])
    return out[: self.max_cand]

  def fit(self, t):
    cand = self.candidates()
    if len(cand) < 3:
      return None
    best = None
    for sel in itertools.combinations(cand, 3):
      for perm in itertools.permutations(sel):
        M = np.array([c["f"] for c in perm])
        th, tt, rms, rmsz = kabsch2(self.template, M)
        if abs(math.atan2(math.sin(th - self.yaw_center), math.cos(th - self.yaw_center))) > self.yaw_max:
          continue
        c_, s_ = math.cos(th), math.sin(th)
        res = np.linalg.norm(self.template[:, :2] @ np.array([[c_, -s_], [s_, c_]]).T + tt - M[:, :2], axis=1)
        if rms > self.max_rms or res.max() > 1.5 * self.max_rms or rmsz > self.max_rms_z:
          continue
        cost = rms + 0.5 * rmsz
        if best is None or cost < best[0]:
          best = (cost, th, tt, rms, rmsz, M)
    if best is None:
      return None
    _, th, tt, rms, rmsz, M = best
    self.last_markers = (float(t), M.copy())  # measured marker centres (field frame), for masking them out of the ball search
    self.last = dict(t=round(float(t), 6), x=round(float(tt[0]), 4), y=round(float(tt[1]), 4),
                     yaw=round(math.atan2(math.sin(th), math.cos(th)), 4), rms=round(rms, 4), rms_z=round(rmsz, 4),
                     candidates=len(cand))
    return self.last
