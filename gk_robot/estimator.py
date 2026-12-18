"""Port of web_demo/public/js/estimator.js: deployable estimate of the get-up tracker's two
privileged inputs (trunk height z, trunk linear velocity v, world frame) from robot sensors only.

  z_fk  = z_trunk - lowest point over all robot collision geoms (flat ground at z = 0), from
          forward kinematics with the measured joints and the IMU attitude
  v_kin = -d/dt (p_c - p_trunk) of the body-fixed support points touching the ground (no slip)
  v_imu = complementary filter: integrate R f_meas + g, pulled towards v_kin while in contact

Differences from the JS: the accelerometer is the measured one (no simulated bias / noise), and
the kinematics are computed here from (rpy, q) instead of reading the sim's geom poses, so the same
code runs on sim logs, real logs and the robot.
"""
from __future__ import annotations

import math

import mujoco
import numpy as np

from .core import rpy_to_mat

BOX, CYL, MESH = int(mujoco.mjtGeom.mjGEOM_BOX), int(mujoco.mjtGeom.mjGEOM_CYLINDER), int(mujoco.mjtGeom.mjGEOM_MESH)
EST_CFG = dict(contact_band=0.015, gain=0.03)


def _mesh_support_set(m, mesh, n=400):
  a, nv = m.mesh_vertadr[mesh], m.mesh_vertnum[mesh]
  V = m.mesh_vert[a:a + nv]
  ga = math.pi * (3 - math.sqrt(5))
  k = np.arange(n)
  y = 1 - (2 * k + 1) / n
  r = np.sqrt(1 - y * y)
  th = ga * k
  D = np.stack([np.cos(th) * r, y, np.sin(th) * r], 1)
  return V[np.unique(np.argmax(V @ D.T, axis=0))].astype(np.float64)


class StateEstimator:
  def __init__(self, model, root_body, qadr, cfg=EST_CFG, dt=0.02):
    self.m = model
    self.d = mujoco.MjData(model)
    self.qadr = np.asarray(qadr)
    self.cfg = cfg
    self.dt = dt
    m = model

    def in_robot(b):
      while b > 0:
        if b == root_body:
          return True
        b = m.body_parentid[b]
      return False

    self.geoms = []
    for g in range(m.ngeom):
      if not (m.geom_contype[g] or m.geom_conaffinity[g]):
        continue
      t = int(m.geom_type[g])
      if not in_robot(m.geom_bodyid[g]) or t not in (BOX, CYL, MESH):
        continue
      pts = _mesh_support_set(m, m.geom_dataid[g]) if t == MESH else None
      self.geoms.append((g, t, m.geom_size[g].copy(), pts))
    self.reset()

  def reset(self):
    self.prev = None
    self.v_kin = np.zeros(3)
    self.v_imu = None
    self.n_contact = 0
    self.z = None

  @staticmethod
  def _support(t, size, pts, R):
    dvec = -R[2]  # world -z in the geom frame
    if t == BOX:
      return np.where(dvec >= 0, 1.0, -1.0) * size
    if t == CYL:
      r, h = size[0], size[1]
      rho = math.hypot(dvec[0], dvec[1])
      rx, ry = (r * dvec[0] / rho, r * dvec[1] / rho) if rho > 1e-6 else (0.0, 0.0)
      return np.array([rx, ry, math.copysign(h, dvec[2]) if abs(dvec[2]) > 1e-6 else 0.0])
    return pts[np.argmax(pts @ dvec)]

  def update(self, rpy, q, acc):
    """One control step. rpy: IMU attitude, q: joint positions, acc: body specific force (m/s^2)."""
    m, d = self.m, self.d
    R_t = np.array(rpy_to_mat(rpy)).reshape(3, 3)
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, R_t.flatten())
    d.qpos[:] = 0
    d.qpos[3:7] = quat
    d.qpos[self.qadr] = q
    mujoco.mj_kinematics(m, d)
    cur = []
    zmin = math.inf
    for i, (g, t, size, pts) in enumerate(self.geoms):
      R = d.geom_xmat[g].reshape(3, 3)
      x = d.geom_xpos[g]  # trunk at the origin, so this is already relative to the trunk
      local = self._support(t, size, pts, R)
      rel = x + R @ local
      rel_prev_pt = x + R @ self.prev[i][0] if self.prev is not None else None
      cur.append((local, rel, rel_prev_pt))
      zmin = min(zmin, rel[2])
    self.z = -zmin
    v = np.zeros(3)
    n = 0
    band = self.cfg["contact_band"]
    if self.prev is not None:
      for i, (local, rel, rpp) in enumerate(cur):
        if self.prev[i][1][2] - zmin < band + 0.005 and rel[2] - zmin < band:
          v -= (rpp - self.prev[i][1]) / self.dt
          n += 1
    if n:
      self.v_kin = v / n
    self.n_contact = n
    if self.v_imu is None:
      self.v_imu = self.v_kin.copy()
    else:
      aw = R_t @ np.asarray(acc, dtype=np.float64)
      aw[2] -= 9.81
      self.v_imu = self.v_imu + aw * self.dt
      if n:
        self.v_imu += self.cfg["gain"] * (self.v_kin - self.v_imu)
    self.prev = cur
    return self.z, self.v_imu.copy()
