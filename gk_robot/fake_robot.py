"""Fake K1 for testing the REAL backend code path (booster_backend.py + run.py --backend real) on a PC.

Installs stand-ins for `rclpy`, `booster_interface.msg` and `booster_robotics_sdk_python`, then runs
gk_robot.run unchanged. A thread simulates the robot in MuJoCo in real time (5 ms physics step):
  - publishes /low_state every step (IMU rpy / gyro / specific force, joint q / dq / tau_est),
  - joint_ctrl LowCmd -> held by the "motor drivers": PD + feed-forward tau every physics step,
  - vendor modes: kDamping (joint damping), kPrepare / kWalking (stand: PD to STAND_PVT; no real gait), kCustom (LowCmd).
    ChangeMode / GetMode like the SDK.
Scenario 'lying': training-style random drop, settled 2 s in kDamping. 'standing': STAND_PVT pose in
kPrepare (the vendor stand). Truth (trunk height, tilt) is printed at the end.

  python -m gk_robot.fake_robot --scenario lying -- --backend real --live --task getup --out /tmp/x
"""
from __future__ import annotations

import argparse
import enum
import math
import sys
import threading
import time
import types
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent


class RobotMode(enum.IntEnum):
  kDamping = 0
  kPrepare = 1
  kWalking = 2
  kCustom = 3


class _Obj:
  def __init__(self, **kw):
    self.__dict__.update(kw)


class FakeRobot:
  def __init__(self, scenario, seed, drop_state_at=None, remote_prepare_at=None):
    from .program import STAND_PVT
    from .sim_backend import MujocoBackend
    self.be = be = MujocoBackend(HERE / "assets")
    self.pvt = STAND_PVT
    self.mode = RobotMode.kDamping
    self.cmd = None  # (q, kp, kd, tau) snapshot of the last LowCmd
    self.lock = threading.Lock()
    self.subs = []
    self.n_cmd = 0
    self.stop = False
    self.drop_state_at = drop_state_at  # s after the first command: stop publishing /low_state
    self.remote_prepare_at = remote_prepare_at  # s after the first command: 'remote' switches to kPrepare
    self.t_first_cmd = None
    if scenario == "lying":
      be.reset_fallen(np.random.default_rng(seed))
      for _ in range(400):  # 2 s in vendor damping
        self._physics(RobotMode.kDamping)
    else:
      be.reset_stand(np.array(STAND_PVT["pose"]))
      self.mode = RobotMode.kPrepare
    self.thread = threading.Thread(target=self._loop, daemon=True)

  def _physics(self, mode):
    be = self.be
    if mode == RobotMode.kDamping:
      be.command(be.data.qpos[be.qadr], np.zeros(22), np.full(22, 2.0))
    elif mode in (RobotMode.kPrepare, RobotMode.kWalking):  # kWalking: stand-in only (no vendor gait)
      be.command(self.pvt["pose"], self.pvt["kp"], self.pvt["kd"])
    elif self.cmd is not None:
      q, kp, kd, tau = self.cmd
      be.command(q, kp, kd, tau=tau)
    be.prev_vel = be.data.qvel[0:3].copy()
    be._apply_torques()
    mujoco.mj_step(be.model, be.data)
    mujoco.mj_forward(be.model, be.data)
    be.time += be.dt_phys

  def _state_msg(self):
    from .core import mat_t_vec, mat_to_rpy, quat_to_mat
    be, d = self.be, self.be.data
    R = quat_to_mat(d.qpos[3:7].tolist())
    a = (d.qvel[0:3] - be.prev_vel) / be.dt_phys
    acc = mat_t_vec(R, [a[0], a[1], a[2] + 9.81])
    q, dq, tau = d.qpos[be.qadr], d.qvel[be.vadr], d.ctrl[be.act]
    return _Obj(imu_state=_Obj(rpy=mat_to_rpy(R), gyro=d.qvel[3:6].tolist(), acc=list(acc)),
                motor_state_serial=[_Obj(q=float(q[i]), dq=float(dq[i]), tau_est=float(tau[i])) for i in range(22)])

  def _loop(self):
    nxt = time.perf_counter()
    while not self.stop:
      with self.lock:
        self._physics(self.mode)
        msg = self._state_msg()
      if (self.remote_prepare_at is not None and self.t_first_cmd is not None and self.mode == RobotMode.kCustom
          and time.perf_counter() - self.t_first_cmd > self.remote_prepare_at):
        with self.lock:
          self.mode = RobotMode.kPrepare
        self.remote_prepare_at = None
        print("[fake robot] remote: mode -> kPrepare", flush=True)
      dropped = (self.drop_state_at is not None and self.t_first_cmd is not None
                 and time.perf_counter() - self.t_first_cmd > self.drop_state_at)
      if not dropped:
        for cb in self.subs:
          cb(msg)
      nxt += self.be.dt_phys
      r = nxt - time.perf_counter()
      if r > 0:
        time.sleep(r)

  def on_cmd(self, msg):
    with self.lock:
      self.cmd = (np.array([c.q for c in msg.motor_cmd]), np.array([c.kp for c in msg.motor_cmd]),
                  np.array([c.kd for c in msg.motor_cmd]), np.array([c.tau for c in msg.motor_cmd]))
      self.n_cmd += 1
      if self.t_first_cmd is None:
        self.t_first_cmd = time.perf_counter()

  def truth(self):
    w, x, y, z = self.be.data.qpos[3:7]
    return dict(trunk_z=round(float(self.be.data.qpos[2]), 3), tilt_deg=round(math.degrees(math.acos(max(-1, min(1, 1 - 2 * (x * x + y * y))))), 1),
                mode=self.mode.name, n_cmd=self.n_cmd)


def install(robot: FakeRobot):
  rclpy = types.ModuleType("rclpy")
  qos = types.ModuleType("rclpy.qos")
  state = dict(ok=False)

  class Node:
    def create_subscription(self, _t, topic, cb, _q):
      assert topic == "/low_state"
      robot.subs.append(cb)

    def create_publisher(self, _t, topic, _q):
      assert topic == "joint_ctrl"
      return _Obj(publish=robot.on_cmd, get_subscription_count=lambda: 1)

    def destroy_node(self):
      pass

  def init():
    state["ok"] = True
    robot.thread.start()

  def shutdown():
    state["ok"] = False

  rclpy.init, rclpy.ok, rclpy.shutdown = init, lambda: state["ok"], shutdown
  rclpy.create_node = lambda name: Node()
  rclpy.spin_once = lambda node, timeout_sec=0.01: time.sleep(timeout_sec)
  qos.QoSProfile = lambda **kw: kw
  qos.ReliabilityPolicy = _Obj(BEST_EFFORT=0, RELIABLE=1)
  qos.HistoryPolicy = _Obj(KEEP_LAST=0)
  rclpy.qos = qos

  bi = types.ModuleType("booster_interface")
  msg = types.ModuleType("booster_interface.msg")

  class MotorCmd:
    def __init__(self):
      self.q = self.dq = self.tau = self.kp = self.kd = self.weight = 0.0

  class LowCmd:
    CMD_TYPE_SERIAL = 1

    def __init__(self):
      self.cmd_type = 0
      self.motor_cmd = []

  msg.MotorCmd, msg.LowCmd, msg.LowState = MotorCmd, LowCmd, object
  bi.msg = msg

  sdk = types.ModuleType("booster_robotics_sdk_python")

  class GetModeResponse:
    def __init__(self):
      self.mode = None

  class B1LocoClient:
    def Init(self):
      pass

    def ChangeMode(self, mode):
      with robot.lock:
        robot.mode = RobotMode(int(mode))
      print(f"[fake robot] mode -> {robot.mode.name}", flush=True)
      return 0

    def Move(self, vx, vy, wz):
      print(f"[fake robot] Move({vx}, {vy}, {wz}) in {robot.mode.name}", flush=True)
      return 0

    def GetMode(self, r):
      r.mode = int(robot.mode)
      return 0

  sdk.RobotMode, sdk.B1LocoClient, sdk.GetModeResponse = RobotMode, B1LocoClient, GetModeResponse
  sdk.ChannelFactory = _Obj(Instance=lambda: _Obj(Init=lambda *a: None))
  sys.modules.update({"rclpy": rclpy, "rclpy.qos": qos, "booster_interface": bi, "booster_interface.msg": msg,
                      "booster_robotics_sdk_python": sdk})


def main():
  argv = sys.argv[1:]
  split = argv.index("--") if "--" in argv else len(argv)
  ap = argparse.ArgumentParser()
  ap.add_argument("--scenario", choices=["lying", "standing"], required=True)
  ap.add_argument("--seed", type=int, default=0)
  ap.add_argument("--drop-state-at", type=float, default=None, help="stop /low_state this many s after the first command")
  ap.add_argument("--remote-prepare-at", type=float, default=None, help="switch to kPrepare (like the remote) this many s after the first command")
  a = ap.parse_args(argv[:split])
  robot = FakeRobot(a.scenario, a.seed, a.drop_state_at, a.remote_prepare_at)
  install(robot)
  from . import run
  sys.argv = ["gk_robot.run"] + argv[split + 1:]
  rc = run.main()
  time.sleep(0.5)
  print("[fake robot] truth at exit:", robot.truth(), flush=True)
  robot.stop = True
  return rc


if __name__ == "__main__":
  sys.exit(main())
