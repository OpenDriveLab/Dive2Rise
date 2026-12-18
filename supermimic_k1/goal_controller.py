"""Pose-error -> velocity-command controller for the K1 walk-back (numpy, deployable).

Input: the robot pose from field localization (x, y, yaw in the field frame) and a goal
pose (e.g. goal-mouth center + facing direction). Output: body-frame command
[vx, vy, wz] for the walking policy, like a quadruped joystick.

Omnidirectional P-control with saturation:
  e_b  = R(-yaw) (goal_xy - xy)            position error in the body frame
  vx   = clip(kp * e_b.x, vx_min, vx_max)  forward / backward
  vy   = clip(kp * e_b.y, -vy_max, vy_max) sidestep
  wz   = clip(k_yaw * wrap(goal_yaw - yaw), -wz_max, wz_max)  in-place turn
- Far from the goal (``dist > far_dist``) the heading target becomes the goal
  direction (or its opposite when backing up is shorter), so the robot walks
  forward instead of crabbing long distances; near the goal it turns to the final yaw.
- The translation command is scaled by the vector norm (not per axis) so the
  direction is kept when saturating.
- Hysteresis deadband: once inside (pos_tol, yaw_tol) it outputs zero until the
  error exceeds 2x the tolerance (position noise from lidar does not cause jitter).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def wrap(a):
  return (a + np.pi) % (2 * np.pi) - np.pi


@dataclass
class GoalControllerCfg:
  kp: float = 1.2
  k_yaw: float = 1.5
  vx_max: float = 0.6
  vx_min: float = -0.4
  vy_max: float = 0.35
  wz_max: float = 1.2
  v_min: float = 0.2      # minimum translation command while not yet arrived (the student barely moves below ~0.15)
  wz_min: float = 0.5     # same for turning (waypoint eval: 0.08/0.25 -> 0.2/0.5 = 71% -> 85% success)
  far_dist: float = 0.8   # beyond this, face the walking direction
  pos_tol: float = 0.06
  yaw_tol: float = 0.04   # rad (~2.3 deg)


class GoalController:
  def __init__(self, cfg: GoalControllerCfg | None = None, n: int = 1):
    self.cfg = cfg or GoalControllerCfg()
    self.arrived = np.zeros(n, bool)

  def reset(self, mask=None):
    if mask is None:
      self.arrived[:] = False
    else:
      self.arrived[mask] = False

  def __call__(self, xy, yaw, goal_xy, goal_yaw):
    """Batched: xy (n,2), yaw (n,), goal_xy (n,2), goal_yaw (n,) -> cmd (n,3)."""
    c = self.cfg
    xy, yaw = np.atleast_2d(xy), np.atleast_1d(yaw)
    goal_xy, goal_yaw = np.atleast_2d(goal_xy), np.atleast_1d(goal_yaw)
    d = goal_xy - xy
    dist = np.linalg.norm(d, axis=1)
    cy, sy = np.cos(yaw), np.sin(yaw)
    ex = cy * d[:, 0] + sy * d[:, 1]
    ey = -sy * d[:, 0] + cy * d[:, 1]

    # heading target: walking direction when far, final yaw when near
    travel = np.arctan2(d[:, 1], d[:, 0])
    back = np.abs(wrap(travel + np.pi - yaw)) < np.abs(wrap(travel - yaw)) - 0.5
    travel = np.where(back & (dist < 2.0), wrap(travel + np.pi), travel)
    blend = np.clip((dist - c.pos_tol * 3) / max(c.far_dist, 1e-6), 0, 1)  # 0 near, 1 far
    e_final = wrap(goal_yaw - yaw)
    e_travel = wrap(travel - yaw)
    e_yaw = np.where(blend >= 1, e_travel, wrap(e_final + blend * wrap(e_travel - e_final)))

    # hysteresis deadband on the final pose
    err_final_ok = (dist < c.pos_tol) & (np.abs(e_final) < c.yaw_tol)
    leave = (dist > 2 * c.pos_tol) | (np.abs(e_final) > 2 * c.yaw_tol)
    self.arrived = np.where(self.arrived, ~leave, err_final_ok)

    v = np.stack([c.kp * ex, c.kp * ey], 1)
    # slow down translation while badly mis-oriented (turn first, then walk)
    v *= np.clip(1.0 - (np.abs(e_yaw) - 0.6) / 0.9, 0.3, 1.0)[:, None]
    # saturate by ellipse (vx forward/backward limits, vy limit), keep direction
    vx_lim = np.where(v[:, 0] >= 0, c.vx_max, -c.vx_min)
    s = np.sqrt((v[:, 0] / vx_lim) ** 2 + (v[:, 1] / c.vy_max) ** 2)
    v /= np.maximum(s, 1.0)[:, None]
    # minimum speed while not at the goal
    vn = np.linalg.norm(v, axis=1)
    need = (dist > c.pos_tol) & (vn > 1e-6) & (vn < c.v_min)
    v[need] *= (c.v_min / vn[need])[:, None]
    wz = np.clip(c.k_yaw * e_yaw, -c.wz_max, c.wz_max)
    small = (np.abs(wz) > 1e-6) & (np.abs(wz) < c.wz_min) & (np.abs(e_yaw) > c.yaw_tol)
    wz[small] = np.sign(wz[small]) * c.wz_min

    cmd = np.concatenate([v, wz[:, None]], 1)
    cmd[self.arrived] = 0.0
    return cmd
