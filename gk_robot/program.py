"""Robot-side program: STAND_PVT wait -> virtual ball -> save -> (damping | get-up) -> STAND_PVT.

Backend-agnostic. One `tick()` per 50 Hz control step, called after the backend advanced one
step (sim: physics; robot: next /low_state). Order inside a tick is that of the web Director
(`armed: 'pvt', pvt: {pose: 'stand', hist: 'live'}`).

States
  stand  STAND_PVT: joint PD at booster prepare_state (stiff legs). The goalkeeper observes every
         step (10-frame history warm, action term = the PD target expressed as an action).
  save   from the shot: training gains, goalkeeper policy at 50 Hz.
  hold   save ended with the robot upright: blend the targets back to the STAND_PVT pose.
  damp   save ended with the robot down (or fell while standing, or get-up gave up): kp = 0, joint
         damping only.
  settle get-up phase 1 (training: first 50 steps after a drop): joint damping (target = current q,
         training kd); the get-up policy runs so its last-action term is warm. At the end the IMU
         attitude is checked against the accelerometer's gravity direction.
  getup  get-up policy (getup.py). Done = upright + legs near the stand pose + still for up_still_s
         -> hold (blend into STAND_PVT). Fails after getup_max_s -> damp; a fall during hold -> settle
         again (up to max_getups attempts in total).

Flows: task 'save' (after_save='damp'), 'getup' (start='lying'), 'save_getup' (after_save='getup').
"""
from __future__ import annotations

import math

import numpy as np

from .core import GoalkeeperCore, VirtualBall, mat_t_vec, rpy_to_mat
from .getup import GetupCore, getup_command, gravity_from_acc
from .getup_track import PHYSICS as TRACK_PHYSICS
from .getup_track import TrackGetupCore

GK_PHYSICS = dict(cone=1, impratio=10.0)  # goalkeeper env solver options (sim only)

# Shoulder pitch/roll + elbow pitch/yaw, both arms, in the 22-joint training order (0-1 = head,
# 10-21 = legs). Used by ``arm_gain_scale``.
ARM_IDX = tuple(range(2, 10))

# Head + arm joints (0-9) of the vendor stand (kPrepare/kWalking), measured on a real K1.
# stand_arms="hold" keeps the arms here during the STAND_PVT wait: the ramp vendor -> STAND_PVT arms
# (up to 0.5 rad) was suspected of causing occasional forward tip-overs while waiting on the real robot;
# pure PD with the arms held stood for 20 s in our tests.
VENDOR_STAND_ARMS = (0.0, 0.0, 0.195, -1.45, 0.0, -0.49, 0.21, 1.45, 0.0, 0.48)

# booster_deploy/booster_deploy/robots/booster.py K1_CFG.prepare_state (joint order = training order)
STAND_PVT = dict(
  kp=[40, 40, 40, 50, 20, 20, 40, 50, 20, 20, 350, 350, 180, 350, 250, 250, 350, 350, 180, 350, 250, 250],
  kd=[1.5, 1.5, 0.5, 1.5, 0.2, 0.2, 0.5, 1.5, 0.2, 0.2, 7.5, 7.5, 3, 5.5, 5, 5, 7.5, 7.5, 3, 5.5, 5, 5],
  pose=[0, 0, 0, -1.3, 0, 0, 0, 1.3, 0, 0, 0, 0, 0, 0.105, -0.10, 0, 0, 0, 0, 0.105, -0.10, 0],
)

PROGRAM_CFG = dict(
  wait_s=2.0,            # minimum STAND_PVT time before a shot is accepted (history warm-up + settle)
  upright_gz=-0.85,      # projected gravity z below this = upright
  post_s=1.0,            # save lasts at least until the ball reached the plane + this
  max_save_s=5.0,
  still_s=0.4, still_gyro=1.0, still_dq=1.5,  # settled: |gyro| and max|dq| below for still_s
  hold_s=1.0,            # upright after the save: blend back to STAND_PVT over this
  damp_kd=[1.0] * 10 + [3.0] * 12,  # damping state: kp = 0
  # get-up
  settle_s=1.0,          # training: 50 steps of damping after the drop (minimum here) ...
  settle_still_s=0.2, settle_still_gyro=0.5, settle_extra_s=2.0,  # ... then until still (max +2 s)
  getup_max_s=12.0,      # per attempt (training episode 8 s incl. settle)
  max_getups=3,
  up_gz=-0.95,           # stood up: projected gravity z below this (tilt < ~18 deg) ...
  up_leg_tol=0.35,       # ... and every leg joint within this of the stand (default) pose ...
  up_still_s=0.5, up_gyro=0.5, up_dq=1.0,  # ... and still for up_still_s
  imu_check_tol=0.3,     # |gravity(rpy) - gravity(acc)| at the end of settle, else no get-up
  final_hold_s=3.0,      # getup flows: STAND_PVT time after the blend before the run ends
  handoff_at_up=False,   # getup flows: finish as soon as the get-up counts as stood up (no STAND_PVT blend /
                         # hold): the caller hands off to the vendor locomotion right away (run.py --after-up walk).
                         # Track get-up then counts as up early, before the clip ends: reference trunk z >= handoff_ref_z
                         # + upright (up_gz) + |gyro| < handoff_gyro for up_still_s (no joint-speed test; the
                         # vendor kWalking balances the rest). Sim 46 drops: 3.7 s earlier (median, min 2.1 s),
                         # trunk z 0.50-0.55 m and both feet down at the switch, no switch in a failing attempt.
  handoff_ref_z=0.45, handoff_gyro=0.5,
  # tracking get-up (getup_kind='track'): done = reference at the clip end + upright (up_gz) + still
  # (up_gyro / up_dq) for up_still_s; no leg-pose test (the clips end up to 0.42 rad off the default pose)
)


class SaveProgram:
  def __init__(self, *, default_pos, action_scale, train_kp, train_kd, policy, dt, seed=7,
               noise=True, anchor="robot", z_stand=0.52, cfg=PROGRAM_CFG, log=print,
               getup_policy=None, getup_cmd="rel", after_save="damp", start="stand", getup_kind="static",
               arm_gain_scale=(1.0, 1.0), stand_arms=None):
    self.cfg = cfg
    self.dt = dt
    self.log = log
    self.default_pos = np.asarray(default_pos, dtype=np.float64)
    self.action_scale = np.asarray(action_scale, dtype=np.float64)
    self.train_kp = np.asarray(train_kp, dtype=np.float64)
    self.train_kd = np.asarray(train_kd, dtype=np.float64)
    # Deploy-side arm stiffening of the SAVE policy only (2026-12-13): the real arms lag the sim
    # by 40-100 ms at the training gains (kp 3.95, kd 0.25). Only legal with a policy trained for
    # these gains (k1/save_dr_task.py ArmKp) or as an explicit experiment. The get-up policies
    # keep self.train_kp, which they were trained with.
    self.arm_gain_scale = (float(arm_gain_scale[0]), float(arm_gain_scale[1]))
    self.save_kp = self.train_kp.copy()
    self.save_kd = self.train_kd.copy()
    self.save_kp[list(ARM_IDX)] *= self.arm_gain_scale[0]
    self.save_kd[list(ARM_IDX)] *= self.arm_gain_scale[1]
    self.pvt_pose = np.asarray(STAND_PVT["pose"], dtype=np.float64)
    self.pvt_kp = np.asarray(STAND_PVT["kp"], dtype=np.float64)
    self.pvt_kd = np.asarray(STAND_PVT["kd"], dtype=np.float64)
    self.pvt_action = ((self.pvt_pose - self.default_pos) / self.action_scale).astype(np.float32)
    if stand_arms is not None:
      self.set_stand_arms(stand_arms)
    self.core = GoalkeeperCore(default_pos, policy, seed=seed, noise=noise, dt=dt, anchor=anchor, z_stand=z_stand)
    self.yaw_ref = None
    self.pending = None
    self.ball_source = None  # callable(t_since_shot) -> (pos, vel); default: VirtualBall
    self.on_fire = None      # sim hook: put the physics ball on the shot
    self.cmd = (self.pvt_pose.copy(), self.pvt_kp.copy(), self.pvt_kd.copy())
    self.cmd_extra = {}      # backend.command(*cmd, **cmd_extra): rel / tau for the get-up modes
    self.after_save = after_save
    self.getup_cmd = getup_cmd
    self.getup_kind = getup_kind
    if getup_policy is None:
      self.getup = None
    elif getup_kind == "track":
      self.getup = TrackGetupCore(default_pos, getup_policy)
    else:
      self.getup = GetupCore(default_pos, getup_policy)
    if (after_save == "getup" or start == "lying") and self.getup is None:
      raise ValueError("get-up flow needs getup_policy")
    self.leg = slice(10, 22)
    self.getups = 0          # get-up attempts started
    self.getup_log = []      # per attempt: dict(t, result, ...)
    self.finished = None     # reason string once the flow is over
    self.fire_step = None
    self.yaw_offset = 0.0      # field yaw of the robot at the reference tick (LiDAR markers); 0 = facing +x
    self.start_pose = None
    self.core.reset_episode()
    self.events = []
    if start == "lying":
      self.enter_settle(None)
    else:
      self.set_state("stand")

  # ------------------------------------------------------------------ helpers
  @property
  def physics(self):
    """Solver options of the env the active policy was trained in (the sim backend applies them)."""
    if self.getup_kind == "track" and self.state in ("settle", "getup"):
      return TRACK_PHYSICS
    return GK_PHYSICS

  def set_state(self, s):
    self.state, self.state_t, self.still_t = s, 0.0, 0.0
    self.log(f"-> {s}")

  def set_stand_arms(self, q10):
    """Head + arm targets (joints 0-9) of the stand / hold pose (legs stay STAND_PVT)."""
    self.pvt_pose = self.pvt_pose.copy()
    self.pvt_pose[:10] = np.asarray(q10, dtype=np.float64)[:10]
    self.pvt_action = ((self.pvt_pose - self.default_pos) / self.action_scale).astype(np.float32)
    self.cmd = (self.pvt_pose.copy(), self.pvt_kp.copy(), self.pvt_kd.copy())

  def sensors(self, raw):
    """Robot sensors -> what the core uses. Field yaw = IMU yaw - yaw at the first tick."""
    if self.yaw_ref is None:
      self.yaw_ref = raw["rpy"][2]
    r, p, y = raw["rpy"]
    yaw = math.atan2(math.sin(y - self.yaw_ref + self.yaw_offset), math.cos(y - self.yaw_ref + self.yaw_offset))
    return dict(R=rpy_to_mat([r, p, yaw]), gyro=list(raw["gyro"]), acc=list(raw["acc"]),
                q=np.asarray(raw["q"]), dq=np.asarray(raw["dq"]))

  def upright(self, s):
    return mat_t_vec(s["R"], [0, 0, -1])[2] < self.cfg["upright_gz"]

  def set_start_pose(self, x, y, yaw):
    """Robot pose in the field frame (LiDAR markers), valid for the current heading: the IMU anchor
    starts at (x, y) and the field yaw of the robot is `yaw` now (IMU yaw changes are added to it)."""
    self.core.home_xy = (float(x), float(y))
    # keep the reference consistent: field yaw = imu yaw - yaw_ref + yaw_offset = `yaw` at this moment
    self.yaw_offset = float(yaw) - self._yaw_rel_now
    self.start_pose = dict(x=float(x), y=float(y), yaw=float(yaw))

  def can_shoot(self):
    return self.state == "stand" and self.state_t >= self.cfg["wait_s"] and self.pending is None

  def request_shot(self, shot):
    if not self.can_shoot():
      return False
    self.pending = shot
    return True

  def _policy_cmd(self, a):
    return (self.default_pos + self.action_scale * a, self.save_kp, self.save_kd)

  # ------------------------------------------------------------------ main step
  def tick(self, raw, truth=None, now=None):
    """raw = backend.sensors(); truth only for anchor='truth' (sim); now = local clock (s) for a
    LiDAR ball (request_shot({'live': track})). Returns (q, kp, kd)."""
    if self.yaw_ref is None:
      self.yaw_ref = raw["rpy"][2]
    d = raw["rpy"][2] - self.yaw_ref
    self._yaw_rel_now = math.atan2(math.sin(d), math.cos(d))
    if now is not None:
      self.core.now = now
    s = self.sensors(raw)
    cfg, core = self.cfg, self.core
    self.state_t += self.dt
    st = self.state
    if st == "stand":
      if self.pending is not None:
        shot, self.pending = self.pending, None
        self.fire_state = dict(gz=mat_t_vec(s["R"], [0, 0, -1])[2], gyro=math.hypot(*s["gyro"]))
        if "live" in shot:  # LiDAR ball: the track has just detected the release
          tr = shot["live"]
          solved = core.fire_external(tr, core.now)
          r = tr.release
          self.log(f"live shot: release {r['nPts']} flight pts / {r['handPts']} hand pts, "
                   f"v=({r['v'][0]:.1f}, {r['v'][1]:.1f}, {r['v'][2]:.1f}) m/s")
        else:
          solved = core.fire(shot)
          if self.ball_source is None:
            vb = VirtualBall(solved)
            self.ball_source = vb.state
          self.log(f"shot -> y={solved['target'][1]:.2f} z={solved['target'][2]:.2f} flight={shot['flight']:.2f}s")
        self.fire_step = core.episode_step
        if self.on_fire:
          self.on_fire(solved)
        self.set_state("save")
        core.update_command(s, self._ball(), truth)
        core.observe(s)
        self.cmd = self._policy_cmd(core.act())
      else:
        core.update_command(s)
        core.last_action[:] = self.pvt_action
        core.observe(s)
        self.cmd = (self.pvt_pose, self.pvt_kp, self.pvt_kd)
        if not self.upright(s):
          self.log("fell while standing in STAND_PVT -> damp")
          self.enter_damp(s)
    elif st == "save":
      core.update_command(s, self._ball(), truth)
      core.observe(s)
      self.cmd = self._policy_cmd(core.act())
      still = math.hypot(*s["gyro"]) < cfg["still_gyro"] and float(np.max(np.abs(s["dq"]))) < cfg["still_dq"]
      self.still_t = self.still_t + self.dt if still else 0.0
      t_plane = core.shot["tTarget"]
      done = (self.state_t >= t_plane + cfg["post_s"] and self.still_t >= cfg["still_s"]) or self.state_t >= cfg["max_save_s"]
      if done:
        self.save_end = dict(t=self.state_t, upright=self.upright(s))
        if self.upright(s):
          self.enter_hold(s)
        elif self.after_save == "getup":
          self.enter_settle(s)
        else:
          self.enter_damp(s)
    elif st == "hold":
      self._track_after(s, truth)
      a = min(self.state_t / cfg["hold_s"], 1.0)
      w = a * a * (3 - 2 * a)
      self.cmd = ((1 - w) * self.hold_from + w * self.pvt_pose, self.pvt_kp, self.pvt_kd)
      if not self.upright(s):
        if self.getup is not None and self.getups < cfg["max_getups"]:
          self.log("fell during hold -> get up again")
          self.enter_settle(s)
        else:
          self.enter_damp(s)
      elif (self.getups > 0 or self.after_save == "getup") and self.state_t >= cfg["hold_s"] + cfg["final_hold_s"]:
        self.finished = "stood up" if self.getups > 0 else "save ended upright"
    elif st == "damp":
      self._track_after(s, truth)
      if self.state_t >= 0.3 and self.finished is None and (self.getups > 0 or self.after_save == "getup"):
        self.finished = "gave up (damping)"
    elif st in ("settle", "getup"):
      self._track_after(s, truth)
      self._tick_getup(s, raw)
    return self.cmd

  def _track_after(self, s, truth):
    """Keep the ball bookkeeping running after the save phase (sim judge needs it; harmless on the robot)."""
    if self.core.launched:
      self.core.update_command(s, self._ball(), truth)

  def _ball(self):
    if self.core.ext is not None and self.ball_source is None:
      return None  # LiDAR ball: the core reads the track's KF itself
    return self.ball_source((self.core.episode_step - self.fire_step) * self.dt)

  def enter_damp(self, s):
    self.cmd = (np.asarray(s["q"], dtype=np.float64).copy(), np.zeros(22), np.asarray(self.cfg["damp_kd"], dtype=np.float64))
    self.cmd_extra = {}
    self.set_state("damp")

  def enter_hold(self, s):
    self.hold_from = np.asarray(s["q"], dtype=np.float64).copy()
    self.cmd_extra = {}
    self.set_state("hold")

  # ------------------------------------------------------------------ get-up
  def enter_settle(self, s):
    """Start a get-up attempt: damping (training settle law) while the policy warms up."""
    self.getups += 1
    self.getup.reset()
    self.imu_check = None
    self.match = None
    self.settle_g = []
    q = self.pvt_pose if s is None else np.asarray(s["q"], dtype=np.float64)
    self.cmd = (q.copy(), np.zeros(22), self.train_kd.copy())
    self.cmd_extra = dict(rel=np.zeros(22))
    self.set_state("settle")
    self.log(f"get-up attempt {self.getups}")

  def _tick_getup(self, s, raw):
    cfg = self.cfg
    track = self.getup_kind == "track"
    # static: the policy runs every tick (settle too: warms the last-action term like training);
    # track: training starts the student from a still robot with a fresh history and last action 0
    a = None if track else self.getup.act(s)
    q = np.asarray(s["q"], dtype=np.float64)
    if self.state == "settle":
      self.cmd = (q.copy(), np.zeros(22), self.train_kd.copy())
      self.cmd_extra = dict(rel=np.zeros(22))
      still = math.hypot(*s["gyro"]) < cfg["settle_still_gyro"]
      self.still_t = self.still_t + self.dt if still else 0.0
      self.settle_g.append((np.asarray(mat_t_vec(s["R"], [0, 0, -1])), gravity_from_acc(raw["acc"])))
      self.settle_g = self.settle_g[-int(round(cfg["settle_still_s"] / self.dt)):]
      settled = self.still_t >= cfg["settle_still_s"]
      if self.state_t + 1e-9 < cfg["settle_s"] or (not settled and self.state_t < cfg["settle_s"] + cfg["settle_extra_s"]):
        return
      if settled:  # IMU attitude vs accelerometer gravity, averaged over the still window
        g_rpy = np.mean([g[0] for g in self.settle_g], 0)
        g_acc = np.mean([g[1] for g in self.settle_g], 0)
        err = float(np.linalg.norm(g_rpy - g_acc))
        self.imu_check = dict(g_rpy=g_rpy.round(3).tolist(), g_acc=g_acc.round(3).tolist(), err=round(err, 4), settle_s=round(self.state_t, 2))
        if err > cfg["imu_check_tol"]:
          self.log(f"!! IMU check failed: gravity from rpy {g_rpy.round(2)} vs acc {g_acc.round(2)} (|d| {err:.2f}) -> damp")
          self.getup_log.append(dict(attempt=self.getups, result="imu_check", imu=self.imu_check))
          self.enter_damp(s)
          return
      else:
        self.imu_check = dict(skipped="not still", settle_s=round(self.state_t, 2))
        self.log("settle: robot not still after the extra wait, IMU check skipped")
      if track:
        self.match = self.getup.start(s)
        self.log(f"get-up match: clip {self.match['clip'][:8]} frame +{self.match['offset']} cost {self.match['cost']:.3f}")
      self.set_state("getup")
      if track:  # first student step on this tick (the env acts right after the reset)
        a = self.getup.act(s)
    elif track:
      a = self.getup.act(s)
    # getup
    if track:  # training JointPositionAction: default + scale * a, held for the control step
      self.cmd, self.cmd_extra = self._policy_cmd(a), {}
      up = mat_t_vec(s["R"], [0, 0, -1])[2] < cfg["up_gz"] and self.getup.clip_done
    else:
      q_t, kp, kd, extra = getup_command(self.getup_cmd, q, a, self.train_kp, self.train_kd)
      self.cmd, self.cmd_extra = (q_t, kp, kd), extra
      up = (mat_t_vec(s["R"], [0, 0, -1])[2] < cfg["up_gz"]
            and float(np.max(np.abs(q[self.leg] - self.default_pos[self.leg]))) < cfg["up_leg_tol"])
    still = math.hypot(*s["gyro"]) < cfg["up_gyro"] and float(np.max(np.abs(s["dq"]))) < cfg["up_dq"]
    if track and cfg.get("handoff_at_up"):  # early hand-off: mostly up + calm trunk is enough for kWalking
      f = self.getup.f
      up = (mat_t_vec(s["R"], [0, 0, -1])[2] < cfg["up_gz"]
            and (self.getup.clip_done or self.getup.db.root_pos[f, 2] >= cfg["handoff_ref_z"]))
      still = math.hypot(*s["gyro"]) < cfg["handoff_gyro"]
    self.still_t = self.still_t + self.dt if (up and still) else 0.0
    if track and self.getup.failed:
      self.getup_log.append(dict(attempt=self.getups, result="lost_ref", t=self.state_t, imu=self.imu_check,
                                 match=self.match, progress=round(self.getup.progress(), 3)))
      if self.getups < cfg["max_getups"]:
        self.log(f"get-up lost the reference (|g_z - g_z_ref| > {self.getup.cfg['fail_gz']}) -> settle and retry")
        self.enter_settle(s)
      else:
        self.log("get-up lost the reference, no attempts left -> damp")
        self.enter_damp(s)
      return
    if self.still_t >= cfg["up_still_s"]:
      self.getup_log.append(dict(attempt=self.getups, result="up", t=self.state_t, imu=self.imu_check,
                                 **(dict(match=self.match) if track else {})))
      if cfg.get("handoff_at_up"):  # keep the policy's last target; the caller switches modes now
        self.log(f"stood up after {self.state_t:.2f}s -> hand-off (no STAND_PVT blend)")
        self.finished = "stood up"
        return
      self.log(f"stood up after {self.state_t:.2f}s -> blend to STAND_PVT")
      self.enter_hold(s)
    elif self.state_t >= cfg["getup_max_s"]:
      self.getup_log.append(dict(attempt=self.getups, result="timeout", t=self.state_t, imu=self.imu_check,
                                 **(dict(match=self.match) if track else {})))
      if self.getups < cfg["max_getups"]:
        self.log("get-up timed out -> settle and retry")
        self.enter_settle(s)
      else:
        self.log("get-up timed out, no attempts left -> damp")
        self.enter_damp(s)
