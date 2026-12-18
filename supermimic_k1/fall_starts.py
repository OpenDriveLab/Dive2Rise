"""Random-fall start states for the get-up tracker / its DAgger student.

1. ``gen_bank``: drop the robot with a uniformly random orientation and random joints from ~0.6 m,
   hold the random joint targets for ``hold_s`` (like the reference-free get-up env), then joint
   damping (target = current q) until ``settle_s``; keep the lying, nearly static results.
   Pure physics stepping (no env.step), so commands / terminations are untouched.
2. ``place``: motion matching over the lying frames of the clips (reference trunk z < ``z_lying``):
   cost = w_g * |gravity_b robot - gravity_b ref|^2 + w_q * |q robot - q ref|^2 / J.
   The robot is then moved rigidly in the ground plane (xy translation + yaw rotation, a symmetry of
   flat ground) onto the matched reference frame, and the motion command is pinned to that frame.
   This is what the robot program would do after a fall (IMU gravity + encoders -> clip, frame).
"""
from __future__ import annotations

import math

import torch
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse, quat_mul

G_W = torch.tensor([0.0, 0.0, -1.0])


def _rand_quat(n, dev):
  u = torch.rand(n, 3, device=dev)
  a, b, c = u.unbind(-1)
  return torch.stack([torch.sqrt(1 - a) * torch.sin(2 * math.pi * b), torch.sqrt(1 - a) * torch.cos(2 * math.pi * b),
                      torch.sqrt(a) * torch.sin(2 * math.pi * c), torch.sqrt(a) * torch.cos(2 * math.pi * c)], -1)[:, [3, 0, 1, 2]]


def _quat_z(angle):
  h = angle * 0.5
  z = torch.zeros_like(h)
  return torch.stack([torch.cos(h), z, z, torch.sin(h)], -1)


def heading(q):
  """Yaw of a body frame that is well defined for lying bodies: horizontal projection of the body x
  axis, or of the body z axis when x is nearly vertical."""
  n = q.shape[0]
  ex = quat_apply(q, torch.tensor([1.0, 0, 0], device=q.device).expand(n, 3))
  ez = quat_apply(q, torch.tensor([0, 0, 1.0], device=q.device).expand(n, 3))
  v = torch.where((ex[:, 2].abs() > 0.9)[:, None], ez, ex)
  return torch.atan2(v[:, 1], v[:, 0])


def heading_diff(q_ref, q):
  """Yaw that turns body ``q`` onto ``q_ref``: both headings from the SAME body axis (x, or z when x is
  nearly vertical in either of them). Choosing the axis per quaternion (``heading`` on each) gives a
  meaningless difference when the two straddle the 0.9 threshold. Note: the released get-up student
  (getup_dagger_wide_v1) was trained with the per-quaternion choice; the difference is rare for lying frames."""
  n = q.shape[0]
  ax = torch.tensor([1.0, 0, 0], device=q.device).expand(n, 3)
  az = torch.tensor([0, 0, 1.0], device=q.device).expand(n, 3)
  ex, ex_r = quat_apply(q, ax), quat_apply(q_ref, ax)
  use_z = ((ex[:, 2].abs() > 0.9) | (ex_r[:, 2].abs() > 0.9))[:, None]
  v = torch.where(use_z, quat_apply(q, az), ex)
  v_r = torch.where(use_z, quat_apply(q_ref, az), ex_r)
  return torch.atan2(v_r[:, 1], v_r[:, 0]) - torch.atan2(v[:, 1], v[:, 0])


def gravity_b(q):
  return quat_apply_inverse(q, G_W.to(q.device).expand(q.shape[0], 3))


@torch.no_grad()
def gen_bank(env, rounds=3, drop_z=0.6, joint_noise=0.8, hold_s=0.5, settle_s=2.0, max_speed=0.15, z_max=0.3):
  u = env.unwrapped
  robot = u.scene["robot"]
  dev = u.device
  n = u.num_envs
  dt = u.physics_dt
  lim = robot.data.soft_joint_pos_limits  # (n, J, 2)
  default = robot.data.default_joint_pos
  ids = torch.arange(n, device=dev)
  bank = {"pos_z": [], "quat": [], "q": []}
  for _ in range(rounds):
    root = torch.zeros(n, 13, device=dev)
    root[:, :2] = u.scene.env_origins[:, :2]
    root[:, 2] = u.scene.env_origins[:, 2] + drop_z
    root[:, 3:7] = _rand_quat(n, dev)
    q0 = default + (torch.rand_like(default) * 2 - 1) * joint_noise
    q0 = torch.clamp(q0, lim[..., 0], lim[..., 1])
    robot.write_root_state_to_sim(root, env_ids=ids)
    robot.write_joint_state_to_sim(q0, torch.zeros_like(q0), env_ids=ids)
    u.sim.forward()
    steps = int(settle_s / dt)
    for k in range(steps):
      tgt = q0 if k * dt < hold_s else robot.data.joint_pos
      robot.set_joint_position_target(tgt)
      u.scene.write_data_to_sim()
      u.sim.step()
      u.scene.update(dt=dt)
    u.sim.forward()
    pos = robot.data.root_link_pos_w - u.scene.env_origins
    vel = robot.data.root_link_lin_vel_w.norm(dim=-1)
    ok = (pos[:, 2] < z_max) & (vel < max_speed) & torch.isfinite(pos).all(-1)
    bank["pos_z"].append(pos[ok, 2].clone())
    bank["quat"].append(robot.data.root_link_quat_w[ok].clone())
    bank["q"].append(robot.data.joint_pos[ok].clone())
  return {k: torch.cat(v) for k, v in bank.items()}


class Matcher:
  def __init__(self, motion, z_lying=0.25, min_left=50, w_g=3.0, w_q=1.0):
    ends = motion.motion_ends
    starts = torch.cat([ends.new_zeros(1), ends[:-1]])
    T = motion.joint_pos.shape[0]
    t = torch.arange(T, device=ends.device)
    clip = torch.searchsorted(ends, t, right=True).clamp(max=len(ends) - 1)
    ok = (motion.root_pos_w[:, 2] < z_lying) & (ends[clip] - t > min_left)
    self.frames = t[ok]
    self.g = gravity_b(motion.root_quat_w[self.frames])
    self.q = motion.joint_pos[self.frames]
    self.clip = clip[self.frames]
    self.starts = starts
    self.motion = motion
    self.w_g, self.w_q = w_g, w_q

  def match(self, quat, q):
    g = gravity_b(quat)
    cost = self.w_g * torch.cdist(g, self.g) ** 2 + self.w_q * torch.cdist(q, self.q) ** 2 / q.shape[-1]
    best = cost.argmin(-1)
    return self.frames[best], cost.gather(1, best[:, None])[:, 0]


def categorize(quat):
  """Lying category from the body-frame gravity direction: 0 = prone (gravity along +x_body, chest
  down; K1 x = forward), 1 = supine (back down), 2 = on the side (|g_y| > 0.7)."""
  g = gravity_b(quat)
  side = g[:, 1].abs() > 0.7
  prone = g[:, 0] > 0  # gravity along +x_body = chest towards the floor (K1 x = forward)
  return torch.where(side, 2, torch.where(prone, 0, 1))


@torch.no_grad()
def place(env, cmd, matcher, bank, ids, idx=None):
  """Put envs ``ids`` into bank states (random unless ``idx``), aligned to their matched frames.
  Returns (frames, match cost, bank idx). Caller recomputes observations afterwards."""
  u = env.unwrapped
  robot = u.scene["robot"]
  dev = u.device
  m = len(ids)
  if idx is None:
    idx = torch.randint(bank["quat"].shape[0], (m,), device=dev)
  quat, q, z = bank["quat"][idx], bank["q"][idx], bank["pos_z"][idx]
  frames, cost = matcher.match(quat, q)
  ref_pos = matcher.motion.root_pos_w[frames]
  ref_quat = matcher.motion.root_quat_w[frames]
  dpsi = heading_diff(ref_quat, quat)
  new_quat = quat_mul(_quat_z(dpsi), quat)
  root = torch.zeros(m, 13, device=dev)
  root[:, :2] = ref_pos[:, :2] + u.scene.env_origins[ids, :2]
  root[:, 2] = z + u.scene.env_origins[ids, 2]
  root[:, 3:7] = new_quat
  cmd.set_time_steps(ids, frames)
  robot.write_root_state_to_sim(root, env_ids=ids)
  robot.write_joint_state_to_sim(q, torch.zeros_like(q), env_ids=ids)
  return frames, cost, idx


def load_bank(path, robot, dev):
  """npz from gk_robot/tools/dump_save_falls.py -> bank dict in the robot's joint order (+ 'src')."""
  import numpy as np
  d = np.load(path)
  names = [str(n) for n in d["joint_names"]]
  order = [names.index(n.rsplit("/", 1)[-1]) for n in robot.joint_names]
  q = torch.tensor(d["q"][:, order], dtype=torch.float32, device=dev)
  return {"quat": torch.tensor(d["quat"], dtype=torch.float32, device=dev), "q": q,
          "pos_z": torch.tensor(d["pos_z"], dtype=torch.float32, device=dev),
          "src": [str(s) for s in d["src"]]}
