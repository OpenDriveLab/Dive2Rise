"""Get-up by clip tracking: DAgger student of the bones6 SuperMimic tracker (sensor-only, ONNX).

Policy: the DAgger student ``getup_dagger_wide_v1/student_final`` (exported to ONNX; the .pt is not shipped), copied to
``assets/getup_track.onnx``. Training code: ``supermimic_k1/distill_getup.py``.

Input (1220) = 10-frame history (oldest first) of the actor frame (72):
    projected gravity (3) | gyro (3) | q - default (22) | dq (22) | last action (22)
  + the official SuperMimic actor goal (500):
    10 reference frames t, t+5, ..., t+45 (clamped to the clip's last frame), each
    [joint_pos (22), joint_vel (22)] -> 440, then for the same frames the reference trunk
    orientation relative to the robot's, rot6d (first two columns of R_robot^T R_ref, row-major) -> 60.
    The reference heading is re-aligned to the robot every step:
    R_ref <- Rz(yaw(R_robot) - yaw(R_ref[t])) R_ref, yaw = ZYX Euler yaw (supermimic_k1/distill_common.yaw_of).
    So the robot's world yaw and position never enter: IMU yaw drift does not matter.
No normaliser outside the graph (the student's mu / var are inside the ONNX).

Action: training JointPositionAction, PD target = default + action_scale * a, held for the
20 ms control step, training kp / kd (same as the goalkeeper).

Start (training fall_starts.Matcher): candidate frames = reference trunk z < 0.25 m with more than
50 frames left in the clip; cost = 3 |g_b - g_b_ref|^2 + |q - q_ref|^2 / 22 (no height: the robot
cannot measure it, and training did not use it either). Training starts the student with a fresh
history (the first frame repeated) and last action 0, from a lying, nearly still robot.
Failure (training's anchor_ori termination, the only one the robot can evaluate):
|g_z - g_z_ref| > 0.8.

Physics: the SuperMimic env uses cone = pyramidal, impratio = 1 (the goalkeeper env elliptic, 10);
the sim backend switches with ``PHYSICS``.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from .core import mat_t_vec, quat_to_mat

ASSETS = Path(__file__).resolve().parent / "assets"
FRAME = 72
HIST = 10
GOAL_N = 10
GOAL_STRIDE = 5
GOAL_DIM = GOAL_N * 44 + GOAL_N * 6
IN_DIM = FRAME * HIST + GOAL_DIM
PHYSICS = dict(cone=0, impratio=1.0)  # SuperMimic env solver options (goalkeeper: 1, 10)

TRACK_CFG = dict(
  z_lying=0.25,      # matcher candidates: reference trunk z below this ...
  min_left=50,       # ... and more than this many frames left in the clip
  w_g=3.0, w_q=1.0,  # matcher cost weights (fall_starts.Matcher)
  fail_gz=0.8,       # |g_z - g_z_ref| (anchor_ori termination)
  fail_steps=10,     # consecutive steps over fail_gz -> failed attempt
)


def _yaw(R):
  return math.atan2(R[3], R[0])


def _rz(a):
  c, s = math.cos(a), math.sin(a)
  return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


class RefDB:
  def __init__(self, path=ASSETS / "getup_ref.npz"):
    d = np.load(path)
    self.joint_pos = d["joint_pos"].astype(np.float64)
    self.joint_vel = d["joint_vel"].astype(np.float64)
    self.root_pos = d["root_pos"].astype(np.float64)
    self.root_quat = d["root_quat"].astype(np.float64)
    self.ends = d["motion_ends"].astype(np.int64)
    self.clips = [str(c) for c in d["clips"]]
    self.joint_names = [str(n) for n in d["joint_names"]]
    T = self.joint_pos.shape[0]
    self.T = T
    t = np.arange(T)
    self.clip = np.minimum(np.searchsorted(self.ends, t, side="right"), len(self.ends) - 1)
    self.last = self.ends[self.clip] - 1
    self.R = np.array([np.reshape(quat_to_mat(q), (3, 3)) for q in self.root_quat])  # (T, 3, 3)
    self.yaw = np.arctan2(self.R[:, 1, 0], self.R[:, 0, 0])
    self.grav = -self.R[:, 2, :]  # R^T [0, 0, -1] = -(third row of R)

  def window(self, f):
    return np.minimum(f + np.arange(GOAL_N) * GOAL_STRIDE, self.last[f])

  def clip_start(self, c):
    return 0 if c == 0 else int(self.ends[c - 1])


class Matcher:
  def __init__(self, db: RefDB, cfg=TRACK_CFG):
    ok = (db.root_pos[:, 2] < cfg["z_lying"]) & (db.ends[db.clip] - np.arange(db.T) > cfg["min_left"])
    self.frames = np.nonzero(ok)[0]
    self.g = db.grav[self.frames]
    self.q = db.joint_pos[self.frames]
    self.w_g, self.w_q = cfg["w_g"], cfg["w_q"]

  def match(self, g, q):
    g = np.asarray(g, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    cost = self.w_g * ((self.g - g) ** 2).sum(1) + self.w_q * ((self.q - q) ** 2).sum(1) / q.shape[-1]
    i = int(np.argmin(cost))
    return int(self.frames[i]), float(cost[i])


class TrackGetupCore:
  """Same role as getup.GetupCore: start(s) once the robot lies still, then act(s) every 50 Hz tick."""

  def __init__(self, default_pos, policy, db: RefDB | None = None, cfg=TRACK_CFG):
    self.default_pos = np.asarray(default_pos, dtype=np.float64)
    self.policy = policy
    self.cfg = cfg
    self.db = db or RefDB()
    self.matcher = Matcher(self.db, cfg)
    self.hist = np.zeros((HIST, FRAME), dtype=np.float32)
    self.last_action = np.zeros(22, dtype=np.float32)
    self.last_obs = np.zeros(FRAME, dtype=np.float32)
    self.last_goal = np.zeros(GOAL_DIM, dtype=np.float32)
    self.f = None
    self.fresh = True
    self.bad = 0

  def reset(self):
    self.last_action[:] = 0.0
    self.fresh = True
    self.f = None
    self.bad = 0

  # ------------------------------------------------------------------ inputs
  def frame(self, s):
    o = np.empty(FRAME, dtype=np.float32)
    o[0:3] = mat_t_vec(s["R"], [0, 0, -1])
    o[3:6] = s["gyro"]
    o[6:28] = np.asarray(s["q"], dtype=np.float64) - self.default_pos
    o[28:50] = s["dq"]
    o[50:72] = self.last_action
    return o

  def goal(self, R_robot, f):
    db = self.db
    idx = db.window(f)
    content = np.concatenate([db.joint_pos[idx], db.joint_vel[idx]], 1).reshape(-1)
    Rr = np.reshape(R_robot, (3, 3))
    Rd = _rz(_yaw(R_robot) - db.yaw[f])
    rel = np.einsum("ji,jk,nkl->nil", Rr, Rd, db.R[idx])  # R_robot^T Rz(d) R_ref[n]
    rot6d = rel[:, :, :2].reshape(-1)
    return np.concatenate([content, rot6d]).astype(np.float32)

  # ------------------------------------------------------------------ control
  def start(self, s):
    """Match the lying robot to a clip frame. -> info dict."""
    g = mat_t_vec(s["R"], [0, 0, -1])
    self.f, cost = self.matcher.match(g, s["q"])
    self.f0 = self.f
    self.last_action[:] = 0.0
    self.fresh = True
    self.bad = 0
    c = int(self.db.clip[self.f])
    return dict(frame=self.f, clip=self.db.clips[c], offset=self.f - self.db.clip_start(c), cost=round(cost, 4))

  def act(self, s):
    """One tick: input at the current reference frame, then advance it (env: time_steps += 1)."""
    o = self.frame(s)
    if self.fresh:
      self.hist[:] = o
      self.fresh = False
    else:
      self.hist[:-1] = self.hist[1:]
      self.hist[-1] = o
    self.last_obs = o
    self.last_goal = self.goal(s["R"], self.f)
    x = np.concatenate([self.hist.reshape(-1), self.last_goal])
    a = self.policy(x)
    self.last_action[:] = a
    gz = o[2]
    self.bad = self.bad + 1 if abs(gz - self.db.grav[self.f, 2]) > self.cfg["fail_gz"] else 0
    if self.f < self.db.last[self.f]:
      self.f += 1
    return self.last_action.copy()

  @property
  def clip_done(self):
    return self.f is not None and self.f >= self.db.last[self.f]

  @property
  def failed(self):
    return self.bad > self.cfg["fail_steps"]

  def progress(self):
    c = int(self.db.clip[self.f])
    s0 = self.db.clip_start(c)
    return (self.f - s0) / max(1, int(self.db.last[self.f]) - s0)
