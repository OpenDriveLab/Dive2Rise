"""Real K1 backend: same interface as sim_backend.MujocoBackend (step / sensors / command).

  /low_state  (booster_interface LowState): imu_state.rpy / gyro / acc, motor_state_serial q / dq
  joint_ctrl  (LowCmd, CMD_TYPE_SERIAL): q, kp, kd per joint; PD runs in the motor drivers
  B1LocoClient.ChangeMode(kCustom) before the first command (only in --live)

shadow=True: nothing is published and the mode is never changed (robot stays in the vendor mode);
the program runs on the real sensors and everything is logged.

command(q, kp, kd, rel=None, tau=None):
  plain       published once per 50 Hz tick (the motor drivers hold it until the next one)
  tau=...     feed-forward torque in MotorCmd.tau (get-up 'tau' mode, kp = 0)
  rel=...     get-up training law: a 200 Hz thread re-publishes target = newest /low_state q + rel
              (training re-evaluates `current q + 0.15 a` every 5 ms physics sub-step). The thread
              stops publishing if /low_state is older than 50 ms; the 50 Hz loop then raises on its
              own stale check (100 ms) and the run goes to damping immediately (statistics such as the
              end-of-run clock probe come after the damping).
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import numpy as np

ASSETS = Path(__file__).resolve().parent / "assets"


class BoosterBackend:
  def __init__(self, *, shadow=True, net="127.0.0.1", assets=ASSETS, log=print):
    import rclpy
    from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
    from booster_interface.msg import LowCmd, LowState, MotorCmd

    self.meta = json.loads((Path(assets) / "meta.json").read_text())
    m = self.meta
    self.log = log
    self.custom_entered = False  # set by enter_custom(); the stop path only switches to kDamping after it
    self.nj = 22
    self.dt = m["timestep"] * m["decimation"]
    self.train_kp = np.array(m["kp"])
    self.train_kd = np.array(m["kd"])
    self.default_pos = np.array(m["default_joint_pos"])
    self.action_scale = np.array(m["action_scale"])
    self.shadow = shadow
    self.time = 0.0
    self._lock = threading.Lock()
    self._msg = None
    self._msg_t = 0.0
    self._n_msgs = 0

    rclpy.init()
    self.rclpy = rclpy
    self.node = rclpy.create_node("gk_robot")
    self.node.create_subscription(LowState, "/low_state", self._on_state,
                                  QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT,
                                             history=HistoryPolicy.KEEP_LAST))
    self.pub = None
    if not shadow:
      self.pub = self.node.create_publisher(LowCmd, "joint_ctrl", QoSProfile(
        depth=1, reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST))
      self.cmd = LowCmd()
      self.cmd.cmd_type = LowCmd.CMD_TYPE_SERIAL
      mc = [MotorCmd() for _ in range(self.nj)]
      for c in mc:
        c.q = c.dq = c.tau = c.kp = c.kd = c.weight = 0.0
      self.cmd.motor_cmd.extend(mc)
      from booster_robotics_sdk_python import B1LocoClient, ChannelFactory, RobotMode  # type: ignore
      ChannelFactory.Instance().Init(0, net)
      self.client = B1LocoClient()
      self.client.Init()
      self.RobotMode = RobotMode
    self._spin = threading.Thread(target=self._spin_loop, daemon=True)
    self._spin.start()
    self._next = None
    self._rel = None
    self._cmd_lock = threading.Lock()
    self.rel_stats = dict(sent=0, stale_skips=0)
    if not shadow:
      self._rel_thread = threading.Thread(target=self._rel_loop, daemon=True)
      self._rel_thread.start()

  # ------------------------------------------------------------------ ros
  def _spin_loop(self):
    while self.rclpy.ok():
      self.rclpy.spin_once(self.node, timeout_sec=0.01)

  def _on_state(self, msg):
    now = time.perf_counter()
    with self._lock:
      if self._msg is not None:
        self._max_gap = max(getattr(self, "_max_gap", 0.0), now - self._msg_t)
      self._msg = msg
      self._msg_t = now
      self._n_msgs += 1

  def wait_state(self, timeout=5.0, settle=3.0, max_gap=0.05, give_up=20.0):
    """First /low_state, then wait until the stream has run `settle` s without a gap > `max_gap`.
    On the K1 the stream stalls for up to ~0.3 s in the first seconds after a new DDS participant
    joins (measured 2026-12-11); starting the control loop inside that window trips the 100 ms check."""
    t0 = time.perf_counter()
    while True:
      with self._lock:
        ok = self._msg is not None and len(self._msg.motor_state_serial) == self.nj
      if ok:
        break
      if time.perf_counter() - t0 > timeout:
        raise RuntimeError("no /low_state with 22 serial joints (ROS env sourced? robot on?)")
      time.sleep(0.01)
    t_first = time.perf_counter()
    clean_since, worst = t_first, 0.0
    with self._lock:
      self._max_gap = 0.0
    while True:
      time.sleep(0.05)
      now = time.perf_counter()
      with self._lock:
        g = max(self._max_gap, now - self._msg_t)
        self._max_gap = 0.0
      worst = max(worst, g)
      if g > max_gap:
        clean_since = now
      if now - clean_since >= settle:
        self.log(f"/low_state steady ({settle:.0f} s without gaps > {max_gap * 1e3:.0f} ms; "
                 f"worst gap while settling {worst * 1e3:.0f} ms, first msg after {(t_first - t0) * 1e3:.0f} ms)")
        return True
      if now - t_first > give_up:
        raise RuntimeError(f"/low_state never steady for {settle} s within {give_up} s (worst gap {worst * 1e3:.0f} ms)")

  # ------------------------------------------------------------------ backend interface
  def step(self):
    """Wait for the next 50 Hz tick."""
    now = time.perf_counter()
    if self._next is None:
      self._next = now
    self._next += self.dt
    while True:
      r = self._next - time.perf_counter()
      if r <= 0:
        break
      time.sleep(min(r, 0.001) if r < 0.003 else r - 0.002)
    if time.perf_counter() - self._next > self.dt:  # overrun: resync instead of bursting
      self._next = time.perf_counter()
    self.time += self.dt

  def sensors(self):
    with self._lock:
      m, age = self._msg, time.perf_counter() - self._msg_t
    if age > 0.1:
      raise RuntimeError(f"/low_state stale ({age * 1000:.0f} ms)")
    imu = m.imu_state
    return dict(t=self.time, rpy=list(imu.rpy), gyro=list(imu.gyro), acc=list(imu.acc),
                q=np.array([s.q for s in m.motor_state_serial]),
                dq=np.array([s.dq for s in m.motor_state_serial]),
                tau=np.array([s.tau_est for s in m.motor_state_serial]), age=age)

  def command(self, q_target, kp, kd, rel=None, tau=None):
    if self.shadow:
      return
    with self._cmd_lock:
      for i in range(self.nj):
        c = self.cmd.motor_cmd[i]
        c.q, c.kp, c.kd, c.dq = float(q_target[i]), float(kp[i]), float(kd[i]), 0.0
        c.tau = 0.0 if tau is None else float(tau[i])
      self._rel = None if rel is None else np.asarray(rel, dtype=np.float64).copy()
      self.pub.publish(self.cmd)

  def _rel_loop(self, hz=200.0):
    period = 1.0 / hz
    nxt = time.perf_counter()
    while self.rclpy.ok():
      nxt += period
      r = nxt - time.perf_counter()
      if r > 0:
        time.sleep(r)
      else:
        nxt = time.perf_counter()
      if self._rel is None:
        continue
      with self._lock:
        m, age = self._msg, time.perf_counter() - self._msg_t
      if m is None or age > 0.05:
        self.rel_stats["stale_skips"] += 1
        continue
      q = [s.q for s in m.motor_state_serial]
      with self._cmd_lock:
        rel = self._rel
        if rel is None:
          continue
        for i in range(self.nj):
          self.cmd.motor_cmd[i].q = float(q[i] + rel[i])
        self.pub.publish(self.cmd)
        self.rel_stats["sent"] += 1

  # ------------------------------------------------------------------ live mode only
  def enter_custom(self, q_hold, kp, kd):
    """Hold the current joints with the given gains, then switch to custom mode (booster_deploy order)."""
    t_end = time.perf_counter() + 10.0
    while self.pub.get_subscription_count() == 0:
      if time.perf_counter() > t_end:
        raise RuntimeError("no joint_ctrl subscriber after 10 s: is the robot's low-level controller running?")
      self.log("waiting for a joint_ctrl subscriber ...")
      time.sleep(0.5)
    self.command(q_hold, kp, kd)
    time.sleep(0.1)
    want = int(self.RobotMode.kCustom)
    for attempt in range(5):
      rc = self.change_mode(self.RobotMode.kCustom)
      t_end = time.perf_counter() + 0.3
      while time.perf_counter() < t_end:  # keep the hold command streaming while the mode switches
        self.command(q_hold, kp, kd)
        time.sleep(0.01)
      mode = self.read_mode()
      if mode is not None:
        if mode == want:
          self.log(f"custom mode confirmed (GetMode/GetStatus = {mode})")
          self.custom_entered = True
          return
        self.log(f"attempt {attempt + 1}: robot reports mode {mode}, want {want}")
      elif rc == 0:
        self.log("custom mode: ChangeMode returned 0 (this SDK cannot report the mode)")
        self.custom_entered = True
        return
      elif rc is None:
        self.log("!! ChangeMode returned nothing and the mode cannot be read; assuming custom (like booster_deploy)")
        self.custom_entered = True
        return
    raise RuntimeError("could not enter custom mode (ChangeMode return codes != 0); put the robot in "
                       "the vendor's prepare/stand state first")

  def hand_off(self, modes, hold, timeout=1.5):
    """Leave custom mode for vendor modes in order (e.g. kPrepare -> kWalking). While still in custom
    mode, `hold()` keeps the stand command streaming. -> (ok, last mode read)."""
    self._rel = None
    custom = int(self.RobotMode.kCustom)
    mode = None
    for want in modes:
      self.change_mode(want)
      t_end = time.perf_counter() + timeout
      while time.perf_counter() < t_end:
        mode = self.read_mode()
        if mode == int(want):
          break
        if mode in (None, custom):
          hold()
        time.sleep(0.02)
      if mode is not None and mode != int(want):
        self.log(f"!! hand-off: robot reports mode {mode}, wanted {int(want)}")
        return False, mode
      self.log(f"hand-off: mode {int(want)} " + ("confirmed" if mode is not None else "(cannot read the mode)"))
    return True, mode

  def move(self, vx=0.0, vy=0.0, wz=0.0):
    try:
      rc = self.client.Move(float(vx), float(vy), float(wz))
    except Exception as e:  # noqa: BLE001
      self.log(f"Move raised {e!r}")
      return -1
    self.log(f"Move({vx}, {vy}, {wz}) -> {rc}")
    return rc

  def change_mode(self, mode):
    try:
      rc = self.client.ChangeMode(mode)
    except Exception as e:  # noqa: BLE001
      self.log(f"ChangeMode({mode}) raised {e!r}")
      return -1
    self.log(f"ChangeMode({mode}) -> {rc}")
    return None if rc is None else int(rc)

  def read_mode(self):
    """Current robot mode as int, or None if this SDK binding cannot report it."""
    import booster_robotics_sdk_python as sdk  # type: ignore
    for fn, resp_cls, field in (("GetMode", "GetModeResponse", "mode"),
                                ("GetStatus", "GetStatusResponse", "current_mode")):
      f, cls = getattr(self.client, fn, None), getattr(sdk, resp_cls, None)
      if f is None:
        continue
      try:
        try:
          r = f()  # SDK >= 1.7: GetStatus() -> GetStatusResponse
        except TypeError:
          if cls is None:
            continue
          r = cls()  # older bindings: GetStatus(resp) -> rc
          if f(r) != 0:
            continue
        m = getattr(r, field, None)
        if m is not None:
          return int(getattr(m, "value", m))
      except Exception:  # noqa: BLE001
        continue
    return None

  def damp_hold(self, kd, seconds=0.5):
    """Damping command (kp = 0) published for `seconds`. Must work without /low_state (it is the
    stop path for a stale state too): with kp = 0 the target q does not matter, so the last known q
    (or zeros) is used."""
    if self.shadow:
      return
    self._rel = None
    with self._lock:
      m = self._msg
    q = np.array([s.q for s in m.motor_state_serial]) if m is not None else np.zeros(self.nj)
    t_end = time.perf_counter() + seconds
    while time.perf_counter() < t_end:
      self.command(q, np.zeros(self.nj), kd)
      time.sleep(0.01)

  def close(self):
    self._rel = None
    try:
      self.node.destroy_node()
      self.rclpy.shutdown()
    except Exception:  # noqa: BLE001
      pass
