"""MuJoCo backend: port of web_demo/public/js/sim.js (same MJB scene, same mjlab DC-motor PD law,
same physics sequence: decimation x [torques, mj_step], then mj_forward).

It offers the robot program exactly what the real robot offers (`sensors()`: IMU rpy / gyro /
specific force, joint q / dq) plus sim-only truth (root pose, ball, bodies) for the judge and the
'truth' IMU anchor.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import mujoco
import numpy as np

from .core import mat_t_vec, mat_to_rpy, quat_to_mat

ASSETS = Path(__file__).resolve().parents[1] / "web_demo" / "public" / "assets"

# Shoulder pitch/roll + elbow pitch/yaw, both arms (22-joint training order); see program.ARM_IDX.
ARM_IDX = tuple(range(2, 10))


class MujocoBackend:
  def __init__(self, assets=ASSETS):
    self.meta = json.loads((Path(assets) / "meta.json").read_text())
    m = self.meta
    self.model = mujoco.MjModel.from_binary_path(str(Path(assets) / "k1_scene.mjb"))
    self.set_physics(cone=1, impratio=10.0)  # goalkeeper physics (sim.js PHYSICS)
    self.data = mujoco.MjData(self.model)
    self.nj = len(m["joint_names"])
    self.dt_phys = m["timestep"]
    self.decimation = m["decimation"]
    self.dt = self.dt_phys * self.decimation
    self.train_kp = np.array(m["kp"], dtype=np.float64)
    self.train_kd = np.array(m["kd"], dtype=np.float64)
    self.kp = self.train_kp.copy()
    self.kd = self.train_kd.copy()
    self.effort = np.array(m["effort"])
    self.sat = np.array(m["saturation"])
    self.vlim = np.array(m["vel_limit"])
    self.default_pos = np.array(m["default_joint_pos"])
    self.action_scale = np.array(m["action_scale"])
    self.qadr = np.array(m["joint_qadr"])
    self.vadr = np.array(m["joint_vadr"])
    self.act = np.array(m["actuator_ids"])
    self.body_ids = m["body_ids"]
    self.targets = self.default_pos.copy()
    self.rel = None   # getup 'rel' mode: target = q + rel at every sub-step (training law)
    self.tau_ff = np.zeros(self.nj)
    self.time = 0.0
    self.prev_vel = np.zeros(3)
    self.cmd_delay = 0       # policy ticks of command latency (calibrate_arms)
    self._cmd_q: list = []

  # ------------------------------------------------------------------ physics
  def set_physics(self, cone, impratio):
    """Solver options of the policy's training env: goalkeeper (elliptic, 10) / SuperMimic (pyramidal, 1)."""
    self.model.opt.cone, self.model.opt.impratio = int(cone), float(impratio)
    self.physics = (int(cone), float(impratio))

  def _apply_torques(self):
    d = self.data
    q = d.qpos[self.qadr]
    qd = d.qvel[self.vadr]
    if self.rel is not None:
      self.targets = q + self.rel
    tau = self.kp * (self.targets - q) - self.kd * qd + self.tau_ff
    v_at_lim = self.vlim * (1 + self.effort / self.sat)
    vc = np.clip(qd, -v_at_lim, v_at_lim)
    top = np.minimum(self.sat * (1 - vc / self.vlim), self.effort)
    bot = np.maximum(self.sat * (-1 - vc / self.vlim), -self.effort)
    d.ctrl[self.act] = np.minimum(np.maximum(tau, bot), top)

  def step(self):
    """One control step holding the current command (= real robot: wait for the next tick)."""
    self.prev_vel = self.data.qvel[0:3].copy()
    for _ in range(self.decimation):
      self._apply_torques()
      mujoco.mj_step(self.model, self.data)
    mujoco.mj_forward(self.model, self.data)
    self.time += self.dt

  def command(self, q_target, kp, kd, rel=None, tau=None):
    if self.cmd_delay:
      # One queue slot per policy tick of command latency (real robot: ~1 tick, see
      # tools/arm_replay.py). After a reset the queue is empty and is padded with the first
      # command, so the delay never replays a command from the previous episode.
      new = (q_target, kp, kd, rel, tau)
      while len(self._cmd_q) < self.cmd_delay:
        self._cmd_q.append(new)
      self._cmd_q.append(new)
      q_target, kp, kd, rel, tau = self._cmd_q.pop(0)
    self.targets = np.array(q_target, dtype=np.float64)
    self.kp[:] = kp
    self.kd[:] = kd
    self.rel = None if rel is None else np.array(rel, dtype=np.float64)
    self.tau_ff = np.zeros(self.nj) if tau is None else np.array(tau, dtype=np.float64)

  # ------------------------------------------------------------- actuator calibration
  def calibrate_arms(self, armature=None, frictionloss=None, cmd_delay=None):
    """Fit of the real arm response (gk_robot/tools/arm_replay.py, 4 real save logs 2026-12-11):
    1 tick of command latency + arm armature 0.01 (model 0.001) + arm friction loss 0.2 N m.
    Without it the sim arms arrive 40-100 ms early. ``cmd_delay`` applies to every joint."""
    for j in ARM_IDX:
      if armature is not None:
        self.model.dof_armature[self.vadr[j]] = float(armature)
      if frictionloss is not None:
        self.model.dof_frictionloss[self.vadr[j]] = float(frictionloss)
    if cmd_delay is not None:
      self.cmd_delay = int(cmd_delay)
      self._cmd_q = []

  # ------------------------------------------------------------------ what the robot has
  def sensors(self):
    d = self.data
    R = quat_to_mat(d.qpos[3:7].tolist())
    vel = d.qvel[0:3]
    a = (vel - self.prev_vel) / self.dt
    acc = mat_t_vec(R, [a[0], a[1], a[2] + 9.81])  # IMU specific force, body frame
    return dict(t=self.time, rpy=mat_to_rpy(R), gyro=d.qvel[3:6].tolist(), acc=acc,
                q=d.qpos[self.qadr].copy(), dq=d.qvel[self.vadr].copy())

  # ------------------------------------------------------------------ sim-only truth
  def truth(self):
    d = self.data
    return dict(pos=d.qpos[0:3].tolist(), vel=d.qvel[0:3].tolist(), quat=d.qpos[3:7].tolist())

  def body_pos(self, name):
    return self.data.xpos[self.body_ids[name]].tolist()

  def ball(self):
    a, b = self.meta["ball_qadr"], self.meta["ball_vadr"]
    return self.data.qpos[a:a + 3].tolist(), self.data.qvel[b:b + 3].tolist()

  def set_ball(self, pos, vel=(0, 0, 0)):
    a, b = self.meta["ball_qadr"], self.meta["ball_vadr"]
    self.data.qpos[a:a + 3] = pos
    self.data.qpos[a + 3:a + 7] = [1, 0, 0, 0]
    self.data.qvel[b:b + 3] = vel
    self.data.qvel[b + 3:b + 6] = 0
    mujoco.mj_forward(self.model, self.data)

  def damp_ball(self, f):
    b = self.meta["ball_vadr"]
    self.data.qvel[b:b + 6] *= f

  def set_robot_state(self, pos, quat, joints):
    d = self.data
    d.qpos[0:3] = pos
    d.qpos[3:7] = quat
    d.qvel[0:6] = 0
    d.qpos[self.qadr] = joints
    d.qvel[self.vadr] = 0
    mujoco.mj_forward(self.model, self.data)

  # ------------------------------------------------------------------ episode start
  def reset_lying_from(self, rpy, joints, home=(1.5, 0.0), clearance=0.01):
    """Start from a real robot's lying state (IMU rpy, joint q from a log): that attitude and those
    joints, lowered until the lowest robot geom is `clearance` above the floor (dropped from there)."""
    from .core import rpy_to_mat
    mujoco.mj_resetData(self.model, self.data)
    self.time = 0.0
    self._cmd_q = []
    R = np.array(rpy_to_mat(rpy)).reshape(3, 3)
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, R.flatten())
    self.set_robot_state([home[0], home[1], 1.0], quat, joints)
    m, d = self.model, self.data
    root = m.body(self.meta["root_body"]).id if isinstance(self.meta["root_body"], str) else int(self.meta["root_body"])
    robot_geoms = [g for g in range(m.ngeom) if m.body_rootid[m.geom_bodyid[g]] == m.body_rootid[root]]
    lowest = min(d.geom_xpos[g][2] - m.geom_rbound[g] for g in robot_geoms)
    # rbound is conservative: refine with the contact distance by lowering until the first contact
    z = 1.0 - lowest + clearance
    for _ in range(200):
      self.set_robot_state([home[0], home[1], z - 0.002], quat, joints)
      if any(m.geom_bodyid[d.contact[i].geom1] != m.geom_bodyid[d.contact[i].geom2] and
             (m.body_rootid[m.geom_bodyid[d.contact[i].geom1]] != m.body_rootid[m.geom_bodyid[d.contact[i].geom2]])
             for i in range(d.ncon)):
        break
      z -= 0.002
    self.set_robot_state([home[0], home[1], z + clearance], quat, joints)
    self.set_ball((5.5, 0.0, 0.11))
    self.prev_vel = np.zeros(3)
    self.command(joints, np.zeros(self.nj), self.train_kd)

  def reset_fallen(self, rng, *, mode="random", home=(1.5, 0.0), fall_height=0.65, vel_range=0.5):
    """Get-up start like training (getup/mdp.py reset_fallen_or_standing, fallen branch): random
    orientation, joints uniform in the soft limits, root/joint velocities in +-vel_range, dropped from
    fall_height. 'prone' / 'supine' = getup_free_eval: lying flat, default joints, from 0.25 m.
    Placed at `home` (x = 1.5 m by default, clear of the goal frame). The caller then lets it land
    (the program's settle phase). rng = np.random.Generator."""
    mujoco.mj_resetData(self.model, self.data)
    self.time = 0.0
    self._cmd_q = []
    if mode == "random":
      q = rng.normal(size=4)
      quat = q / np.linalg.norm(q)
      lim = np.array(self.meta["soft_joint_pos_limits"])
      joints = rng.uniform(lim[:, 0], lim[:, 1])
      pos = [home[0], home[1], fall_height]
      vel = rng.uniform(-vel_range, vel_range, 6)
      jvel = rng.uniform(-vel_range, vel_range, self.nj)
    else:
      ang = (1 if mode == "prone" else -1) * math.pi / 4
      yaw = rng.uniform(0, 2 * math.pi)
      cz, sz, cy, sy = math.cos(yaw / 2), math.sin(yaw / 2), math.cos(ang), math.sin(ang)
      quat = np.array([cz * cy, -sz * sy, cz * sy, sz * cy])
      joints = self.default_pos.copy()
      pos = [home[0], home[1], 0.25]
      vel = np.zeros(6)
      jvel = np.zeros(self.nj)
    self.set_robot_state(pos, quat, joints)
    d = self.data
    d.qvel[0:6] = vel
    d.qvel[self.vadr] = jvel
    self.set_ball((5.5, 0.0, 0.11))
    self.prev_vel = d.qvel[0:3].copy()
    self.command(joints, np.zeros(self.nj), self.train_kd)

  def reset_stand(self, pose, ball_park=(5.5, 0.0, 0.11), at=(0.0, 0.0), yaw=0.0):
    """Director.resetRobot + placePvt: home (or `at`, heading `yaw`), PVT pose, feet on the ground."""
    mujoco.mj_resetData(self.model, self.data)
    self.time = 0.0
    self._cmd_q = []
    home = [float(at[0]), float(at[1]), self.meta["init_root_pos"][2]]
    q1 = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
    self.set_robot_state(home, q1, self.default_pos)
    self.set_ball(ball_park)
    foot_z = lambda: min(self.body_pos("left_foot_link")[2], self.body_pos("right_foot_link")[2])  # noqa: E731
    self.set_robot_state(home, q1, self.default_pos)
    z0 = foot_z()
    self.set_robot_state(home, q1, pose)
    p = list(home)
    p[2] += z0 - foot_z()
    self.set_robot_state(p, q1, pose)
    self.set_ball(ball_park)
    self.prev_vel = np.zeros(3)
