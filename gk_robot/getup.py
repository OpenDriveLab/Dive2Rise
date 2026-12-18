"""Get-up controller core: Mjlab-Getup-K1-Static-NoHands (static_nohands_v3 model_10248).

Observation (72, one frame, no history, no normaliser), same order as the training env:
  base_ang_vel (IMU gyro, body frame) | projected_gravity (R^T [0,0,-1]) | q - default | dq | last action

Action law in training (getup/mdp.py SettleRelativeJointPositionAction): the PD target is
`current q + 0.15 * a`, re-evaluated at EVERY physics sub-step (200 Hz). With a PD actuator that is a
constant torque `kp * 0.15 * a - kd * dq` over the 20 ms control step, not a fixed position target.
Command modes reproduce or approximate it:
  rel  target = latest q + 0.15 a, re-sent at 200 Hz (sim: every sub-step = exact training law;
       robot: a 200 Hz publisher thread on the newest /low_state).            <- default
  tau  kp = 0, feed-forward tau = kp_train * 0.15 a, kd = kd_train (exact law, needs the drivers'
       tau field).
  pos  target = q at the tick + 0.15 a, held for the whole 20 ms step (plain position control).
Settle (training: first 50 steps after a drop): target = current q -> pure joint damping
`-kd * dq`; the policy still runs so its last-action term is warm.
"""
from __future__ import annotations

import numpy as np

from .core import mat_t_vec

GETUP_SCALE = 0.15
OBS_DIM = 72
CMD_MODES = ("rel", "tau", "pos")


class GetupCore:
  def __init__(self, default_pos, policy, scale=GETUP_SCALE):
    self.default_pos = np.asarray(default_pos, dtype=np.float64)
    self.policy = policy
    self.scale = scale
    self.last_action = np.zeros(22, dtype=np.float32)
    self.last_obs = np.zeros(OBS_DIM, dtype=np.float32)

  def reset(self):
    self.last_action[:] = 0.0

  def frame(self, s):
    o = np.empty(OBS_DIM, dtype=np.float32)
    o[0:3] = s["gyro"]
    o[3:6] = mat_t_vec(s["R"], [0, 0, -1])
    o[6:28] = np.asarray(s["q"], dtype=np.float64) - self.default_pos
    o[28:50] = s["dq"]
    o[50:72] = self.last_action
    return o

  def act(self, s):
    self.last_obs = self.frame(s)
    a = self.policy(self.last_obs)
    self.last_action[:] = a
    return self.last_action.copy()


def getup_command(mode, q, a, kp, kd, scale=GETUP_SCALE):
  """-> (q_target, kp, kd, extra) for backend.command(q, kp, kd, **extra)."""
  q = np.asarray(q, dtype=np.float64)
  off = scale * np.asarray(a, dtype=np.float64)
  if mode == "rel":
    return q + off, kp, kd, dict(rel=off)
  if mode == "tau":
    return q.copy(), np.zeros_like(kp), kd, dict(tau=np.asarray(kp) * off)
  if mode == "pos":
    return q + off, kp, kd, {}
  raise ValueError(mode)


def gravity_from_acc(acc):
  """Gravity direction in the body frame from the IMU specific force (valid when nearly still)."""
  a = np.asarray(acc, dtype=np.float64)
  n = np.linalg.norm(a)
  return -a / n if n > 1e-6 else np.zeros(3)
