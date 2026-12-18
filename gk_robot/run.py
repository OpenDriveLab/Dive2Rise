"""One run of a robot flow, sim or real, same program; everything is logged for sim-vs-real comparison.

  --task save        STAND_PVT -> shot (sim: automatic; real: Enter or --auto-fire) -> save ->
                     robot down: damping / upright: blend back to STAND_PVT -> stop
  --task getup       robot lying on the floor -> settle (damping 1 s) -> get-up policy -> STAND_PVT
                     (final_hold_s) -> stop. Sim: training-style random drop (--fall).
  --task save_getup  save, then if down: settle -> get-up -> STAND_PVT -> stop

  sim  : python -m gk_robot.run --backend sim --task save_getup --out logs/sim_sg [--video]
  real : python3 -m gk_robot.run --backend real --shadow --task getup --out logs/real_getup_shadow (no motion)
         python3 -m gk_robot.run --backend real --live   --task getup --out logs/real_getup  (robot moves!)

Real --live end: after a successful get-up with --after-up walk (default for getup / save_getup) the robot
is handed to the vendor locomotion (kPrepare -> kWalking) and left standing. Every other end (task save,
--after-up damp, failed get-up, Ctrl-C, errors, stale /low_state): damping command for 1 s, then
ChangeMode(kDamping), exit. The robot collapses: keep it on the safety rope.

Log (<out>.npz + <out>.json): per 50 Hz tick t, state, IMU rpy/gyro/acc, joint q/dq/(tau), command
q/kp/kd, policy obs frame (78) + action, KF intercept/sigma, loop timing; sim also root pos/quat, ball.
"""
from __future__ import annotations

import argparse
import json
import math
import signal
import sys
import threading
import time
from pathlib import Path

import numpy as np

from .core import SHOT_CFG, OnnxPolicy, solve_shot
from .getup import CMD_MODES
from .program import PROGRAM_CFG, STAND_PVT, VENDOR_STAND_ARMS, SaveProgram

HERE = Path(__file__).resolve().parent
STATES = ["stand", "save", "hold", "damp", "settle", "getup"]


class Recorder:
  def __init__(self):
    self.rows = []

  def add(self, **kw):
    self.rows.append(kw)

  def save(self, out: Path, meta: dict):
    out.parent.mkdir(parents=True, exist_ok=True)
    keys = self.rows[0].keys()
    arrs = {}
    for k in keys:
      v = [r[k] for r in self.rows]
      arrs[k] = np.array([STATES.index(x) for x in v]) if k == "state" else np.asarray(v, dtype=np.float64)
    np.savez_compressed(out.with_suffix(".npz"), **arrs)
    meta = dict(meta, states=STATES, n=len(self.rows), keys=list(keys))
    out.with_suffix(".json").write_text(json.dumps(meta, indent=1, default=str))
    print(f"log: {out.with_suffix('.npz')} ({len(self.rows)} ticks)")


def make_shot(a):
  return dict(start=[a.start_x, a.start_y, a.start_z], target_y=a.y, target_z=a.z, end_x=a.end_x, flight=a.flight)


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--backend", choices=["sim", "real"], required=True)
  g = ap.add_mutually_exclusive_group()
  g.add_argument("--shadow", action="store_true", help="real: read sensors, run the program, publish nothing")
  g.add_argument("--live", action="store_true", help="real: custom mode, the robot moves")
  ap.add_argument("--task", choices=["save", "getup", "save_getup"], default="save")
  ap.add_argument("--save", choices=["dr", "oneshot2"], default="dr",
                  help="save policy: dr = save_dr_14500 model_14500 (actuator-DR fine-tune, robust to the real arm lag; "
                       "assets/goalkeeper.onnx), oneshot2 = oneshot2_12999 model_12999 (backup, assets/goalkeeper_oneshot2.onnx). "
                       "Same obs, action and gains")
  ap.add_argument("--getup", choices=["track", "static"], default="track",
                  help="get-up policy: track = DAgger student tracking the 6 BONES clips (getup_track.py), "
                       "static = Static-NoHands model_10248 (getup.py)")
  ap.add_argument("--getup-cmd", choices=CMD_MODES, default="rel", help="static get-up command law (see getup.py); track always uses the training position law")
  ap.add_argument("--fall", choices=["random", "prone", "supine"], default="random", help="sim --task getup start")
  ap.add_argument("--init-from", type=Path, default=None, help="sim --task getup: start from the first tick (rpy, q) of this log")
  ap.add_argument("--final-hold", type=float, default=None,
                  help=f"getup flows: STAND_PVT s before the end (default {PROGRAM_CFG['final_hold_s']}; 0.5 with --after-up walk)")
  ap.add_argument("--after-up", choices=["damp", "walk"], default=None,
                  help="real live, after a successful get-up: walk = hand off to the vendor locomotion (kPrepare -> kWalking, "
                       "Move(0,0,0)) and exit with the robot standing in kWalking (default for getup / save_getup); "
                       "damp = damping + kDamping (default for save)")
  ap.add_argument("--after-up-log", type=float, default=5.0, help="--after-up walk: s of IMU logged after the hand-off")
  ap.add_argument("--handoff-z", type=float, default=PROGRAM_CFG["handoff_ref_z"],
                  help="--after-up walk: hand off once the reference trunk height reaches this (m; stand 0.55)")
  ap.add_argument("--handoff-gyro", type=float, default=PROGRAM_CFG["handoff_gyro"],
                  help="--after-up walk: ... and |gyro| (rad/s) stays below this for --up-still s")
  ap.add_argument("--up-still", type=float, default=None,
                  help="get-up counts as stood up after this many s upright + still (default 0.5; 0.2 with --after-up walk)")
  ap.add_argument("--ball", choices=["virtual", "live"], default="virtual",
                  help="real: live = LiDAR ball from the ball node on the LiDAR PC (--robot-udp), release detection on the robot")
  ap.add_argument("--pose", choices=["off", "use", "require"], default="off",
                  help="robot pose from the LiDAR markers (deferred to the final stage, default off): use = anchor "
                       "the IMU at it; require = also no shot unless the robot stands within --pose-tol / --pose-yaw-tol of home")
  ap.add_argument("--home", type=float, nargs=3, default=None, metavar=("X", "Y", "YAW_DEG"),
                  help="--ball live: where the robot stands (field frame of the LiDAR calibration, m / deg; facing the "
                       "thrower = 0). The save plane, the IMU anchor and the release gate move with it (plane = X + 0.1). "
                       "For a robot the LiDAR cannot see (tape-measure its spot). With --pose use/require the markers "
                       "override it and --pose-tol is checked against it. Default: 0 0 0 = the calibrated home spot")
  ap.add_argument("--pose-tol", type=float, default=0.10, help="m, distance from home")
  ap.add_argument("--pose-yaw-tol", type=float, default=8.0, help="deg")
  ap.add_argument("--pose-lock-s", type=float, default=2.0,
                  help="--pose use/require: the marker pose is taken ONCE, after it has been steady this long "
                       "(< --pose-lock-xy / --pose-lock-yaw spread, yaw within --pose-max-dyaw of home), then frozen")
  ap.add_argument("--pose-lock-xy", type=float, default=0.02, help="m, max xy std over the lock window")
  ap.add_argument("--pose-lock-yaw", type=float, default=2.0, help="deg, max yaw std over the lock window")
  ap.add_argument("--pose-max-dyaw", type=float, default=60.0,
                  help="deg, marker poses farther than this from the home yaw are rejected (e.g. a 180 deg flipped "
                       "marker fit; the keeper always faces the thrower)")
  ap.add_argument("--listen-port", type=int, default=9872, help="UDP port for ball / robot_pose messages")
  ap.add_argument("--ball-latency", type=float, default=0.0, help="s added to the LiDAR pipeline age of each ball point")
  ap.add_argument("--repeat", action="store_true",
                  help="--shadow --task save only: re-arm after every save and keep recording shots until Ctrl-C / --max-s "
                       "(virtual ball: Enter = next shot; live ball: just keep throwing)")
  ap.add_argument("--clock-host", default="192.168.10.101",
                  help="LiDAR host for the clock probe (udp_echo.py :9873), '' = none; gives the one-way LiDAR PC -> robot latency")
  ap.add_argument("--ball-sigma", type=float, default=0.03, help="LiDAR ball centre noise (m) for the release test / KF")
  ap.add_argument("--out", type=Path, required=True)
  # shot (field frame: robot home = origin, +x towards the shooter); default = a low dive to the right
  ap.add_argument("--y", type=float, default=-0.5)
  ap.add_argument("--z", type=float, default=0.5)
  ap.add_argument("--flight", type=float, default=0.85)
  ap.add_argument("--start-x", type=float, default=4.0)
  ap.add_argument("--start-y", type=float, default=0.0)
  ap.add_argument("--start-z", type=float, default=0.6)
  ap.add_argument("--end-x", type=float, default=-0.4)
  ap.add_argument("--wait", type=float, default=3.0, help="min STAND_PVT time before the shot")
  ap.add_argument("--auto-fire", type=float, default=None, help="real: fire automatically after this many s (default: Enter)")
  ap.add_argument("--ramp", type=float, default=2.0, help="real live: current joints -> STAND_PVT pose")
  ap.add_argument("--stand-arms", choices=["hold", "pvt"], default="hold",
                  help="arms while waiting: hold = keep the vendor-stand arm pose (no arm swing at the switch; real: the measured "
                       "pose, sim: VENDOR_STAND_ARMS), pvt = STAND_PVT arms (before 2026-12-16; real robot tipped over)")
  ap.add_argument("--max-save", type=float, default=3.0)
  ap.add_argument("--post", type=float, default=0.6)
  ap.add_argument("--z-stand", type=float, default=0.55, help="trunk height in STAND_PVT (sim: 0.550)")
  ap.add_argument("--noise", type=int, default=1, help="virtual ball sensor noise (training model)")
  ap.add_argument("--seed", type=int, default=7)
  ap.add_argument("--net", default="127.0.0.1")
  ap.add_argument("--video", action="store_true", help="sim: render an mp4 next to the log")
  ap.add_argument("--max-s", type=float, default=30.0)
  a = ap.parse_args()
  if a.backend == "real" and not (a.shadow or a.live):
    ap.error("real: choose --shadow (no motion) or --live (robot moves)")
  if a.ball == "live":
    a.max_s = max(a.max_s, 600.0)  # wait for throws
  if a.home is not None and a.ball != "live":
    ap.error("--home only applies to --ball live (virtual shots are generated relative to the robot)")
  if a.backend == "sim" and (a.ball == "live" or a.pose != "off"):
    ap.error("sim: --ball live / --pose need the LiDAR; use gk_robot.run_live_sim (synthetic throws) or fake_robot + send_live.py")
  if a.task == "getup" and a.ball == "live":
    ap.error("--task getup has no ball")
  if a.repeat and not (a.backend == "real" and a.shadow and a.task == "save"):
    ap.error("--repeat is for --backend real --shadow --task save (a live robot has to be reset after every save)")
  if a.repeat:
    a.max_s = max(a.max_s, 3600.0)
  if a.after_up is None:
    a.after_up = "damp" if a.task == "save" else "walk"
  if a.final_hold is None:
    a.final_hold = 0.5 if a.after_up == "walk" else PROGRAM_CFG["final_hold_s"]
  if a.up_still is None:
    a.up_still = 0.2 if a.after_up == "walk" else PROGRAM_CFG["up_still_s"]

  cfg = dict(PROGRAM_CFG, wait_s=a.wait, max_save_s=a.max_save, post_s=a.post, final_hold_s=a.final_hold,
             up_still_s=a.up_still, handoff_at_up=a.after_up == "walk", handoff_ref_z=a.handoff_z,
             handoff_gyro=a.handoff_gyro)
  lying = a.task == "getup"
  if a.shadow:
    cfg["max_getups"] = 1  # the robot does not move: one attempt is enough to log the policy's output
  if lying or a.task == "save_getup":  # a get-up (up to max_getups attempts) can follow
    a.max_s = max(a.max_s, (0 if lying else a.max_s) + cfg["max_getups"] * (cfg["settle_s"] + cfg["getup_max_s"]) + cfg["hold_s"] + a.final_hold + 2)
  t0w = time.perf_counter()
  log = lambda m: print(f"[{time.perf_counter() - t0w:6.2f}s] {m}", flush=True)  # noqa: E731
  if a.backend == "sim":
    from .sim_backend import MujocoBackend
    be = MujocoBackend(HERE / "assets")
    if lying and a.init_from is not None:
      src = np.load(a.init_from.with_suffix(".npz"))
      be.reset_lying_from(src["rpy"][0], src["q"][0])
      log(f"start from {a.init_from}: rpy {np.round(src['rpy'][0], 3).tolist()}")
    elif lying:
      be.reset_fallen(np.random.default_rng(a.seed), mode=a.fall)
    else:
      p0 = np.array(STAND_PVT["pose"], dtype=np.float64)
      if a.stand_arms == "hold":
        p0[:10] = VENDOR_STAND_ARMS
      be.reset_stand(p0)
  else:
    from .booster_backend import BoosterBackend
    be = BoosterBackend(shadow=a.shadow, net=a.net, assets=HERE / "assets", log=log)
    be.wait_state()
  policy = OnnxPolicy(HERE / "assets" / {"dr": "goalkeeper.onnx", "oneshot2": "goalkeeper_oneshot2.onnx"}[a.save])
  log(f"save policy: {a.save}")
  getup_file = {"track": "getup_track.onnx", "static": "getup_static.onnx"}[a.getup]
  getup_policy = OnnxPolicy(HERE / "assets" / getup_file) if a.task != "save" else None
  stand_arms = VENDOR_STAND_ARMS if a.stand_arms == "hold" else None
  if a.stand_arms == "hold" and a.backend == "real" and not lying:
    stand_arms = be.sensors()["q"][:10].copy()  # the robot's own vendor-stand arm pose
    log(f"stand arms: hold vendor pose {np.round(stand_arms[2:10], 2).tolist()}")

  def make_prog(seed):
    return SaveProgram(default_pos=be.default_pos, action_scale=be.action_scale, train_kp=be.train_kp,
                       train_kd=be.train_kd, policy=policy, dt=be.dt, seed=seed, noise=bool(a.noise),
                       anchor="robot", z_stand=a.z_stand, cfg=cfg, log=log, getup_policy=getup_policy,
                       getup_cmd=a.getup_cmd, after_save="getup" if a.task == "save_getup" else "damp",
                       start="lying" if lying else "stand", getup_kind=a.getup, stand_arms=stand_arms)
  prog = make_prog(a.seed)
  shots = []  # one entry per fired shot (several with --repeat)
  shot = make_shot(a)
  solved = solve_shot(shot, SHOT_CFG)
  link = track = None
  if a.backend == "real" and (a.ball == "live" or a.pose != "off"):
    from .balllink import BallTrack, anchor_track
    from .live_link import LiveLink
    link = LiveLink(port=a.listen_port, latency=a.ball_latency, log=log)
    track = BallTrack()
    track.cfg["sigma"] = a.ball_sigma
    log(f"listening on udp :{a.listen_port} (ball={a.ball}, pose={a.pose}); start the LiDAR ball node with --robot-udp <this robot>:{a.listen_port}")
  clock = dict(start=None, end=None)
  if link is not None and a.clock_host:
    clock["start"] = link.probe_clock(a.clock_host)
    c = clock["start"]
    log("clock probe: no reply from " + a.clock_host + ":9873 (udp_echo.py running?) -> one-way latency not available" if not c or "error" in c
        else f"clock probe {a.clock_host}: offset lidar-robot {c['offset'] * 1e3:+.1f} ms, RTT min {c['rtt_min_ms']:.2f} / p50 {c['rtt_p50_ms']:.2f} ms")
  live_meas, live_events = [], []
  pose_state = dict(ok=a.pose != "require", est=None, last_log=-1e9, used=None, rejected=0)
  home = (a.home[0], a.home[1], math.radians(a.home[2])) if a.home is not None else (0.0, 0.0, 0.0)
  if a.home is not None:
    log(f"home (manual): x={home[0]:+.3f} y={home[1]:+.3f} yaw={a.home[2]:+.1f}deg -> save plane at x={home[0] + SHOT_CFG['catch_x']:+.3f}")
  if not lying:
    log(f"shot: start {shot['start']} -> plane y={a.y:.2f} z={a.z:.2f} in {solved['tTarget']:.2f}s, v={[round(v, 2) for v in solved['vel']]}")
  sim = a.backend == "sim"
  if sim:
    prog.on_fire = lambda s: be.set_ball(s["start"], s["vel"])  # visual / contact only; the program sees the virtual ball
  rec = Recorder()

  # ---- stop handling (real): Ctrl-C or any error -> damping
  stop = threading.Event()
  for _sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):  # kill / ssh drop / systemd stop -> damping too
    signal.signal(_sig, lambda *_: stop.set())
  fire_req = threading.Event()
  if not sim and a.auto_fire is None and not lying and a.ball == "virtual":
    def wait_enter():
      while True:
        input()
        fire_req.set()
    threading.Thread(target=wait_enter, daemon=True).start()

  renderer = frames = None
  if sim and a.video:
    import os
    os.environ.setdefault("MUJOCO_GL", "egl")
    import mujoco
    renderer = mujoco.Renderer(be.model, 480, 640)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.0, 0.0, 0.45]
    cam.distance, cam.azimuth, cam.elevation = 3.2, 155.0, -12.0
    frames = []

  fired = False
  fire_tick = None
  end_tick = None
  status = "ok"
  try:
    # ---- real live, lying: enter custom mode holding pure joint damping (the program's settle law)
    if not sim and a.live and lying:
      s0 = be.sensors()
      log(f"IMU rpy {np.round(s0['rpy'], 3).tolist()} acc {np.round(s0['acc'], 2).tolist()} -> entering custom mode (damping)")
      be.enter_custom(s0["q"].copy(), np.zeros(22), be.train_kd)
    # ---- real live, standing: enter custom mode and ramp into STAND_PVT
    elif not sim and a.live:
      s0 = be.sensors()
      q0 = s0["q"].copy()
      log(f"IMU rpy {np.round(s0['rpy'], 3).tolist()}  -> entering custom mode, ramp {a.ramp}s to STAND_PVT")
      be.enter_custom(q0, STAND_PVT["kp"], STAND_PVT["kd"])
      n = max(1, int(a.ramp / be.dt))
      for i in range(n):
        be.step()
        w = (i + 1) / n
        be.command((1 - w) * q0 + w * prog.pvt_pose, STAND_PVT["kp"], STAND_PVT["kd"])
    if not sim and not lying:
      log("STAND_PVT. " + ("Throw the ball (LiDAR)." if a.ball == "live" else "Press Enter to shoot." if a.auto_fire is None
                            else f"auto shot after {a.auto_fire}s") + "  Ctrl-C = damping + exit")
    if not sim and lying:
      log("get-up starts now.  Ctrl-C = damping + exit")
    if sim:
      be.set_physics(**prog.physics)
    be.command(*prog.cmd, **prog.cmd_extra)
    for k in range(int(a.max_s / be.dt)):
      if stop.is_set():
        status = "ctrl-c"
        break
      tw = time.perf_counter()
      be.step()
      raw = be.sensors()
      now = time.monotonic()
      if link is not None:
        # ---- robot pose (markers): anchor the program while standing, gate the shot
        if prog.state == "stand" and not fired and prog.yaw_ref is not None and a.home is not None and \
           (a.pose == "off" or pose_state["used"] is None):
          # manual start pose (robot out of the LiDAR's view); markers, once seen, take over below
          prog.set_start_pose(*home)
          anchor_track(track, home[0])
        if a.pose != "off" and prog.state == "stand" and not fired and pose_state["used"] is None:
          # take the marker pose ONCE: after it has been steady for --pose-lock-s, then freeze it (the IMU
          # carries the heading from there). Updating it every tick let a 180 deg flipped marker fit
          # (pose_save2: yaw +7 -> -174 deg) through, which mirrored the ball left/right -> wrong-side dive.
          est = link.pose(now, window=a.pose_lock_s)
          pose_state["est"] = est
          dyaw = math.degrees(math.atan2(math.sin(est["yaw"] - home[2]), math.cos(est["yaw"] - home[2]))) if est else None
          why = ("markers not seen (no robot_pose from the LiDAR PC)" if est is None else
                 f"yaw {dyaw:+.0f}deg from home > {a.pose_max_dyaw:.0f} -> rejected (flipped marker fit?)" if abs(dyaw) > a.pose_max_dyaw else
                 f"settling ({est['span']:.1f}/{a.pose_lock_s:.1f} s)" if est["span"] < 0.9 * a.pose_lock_s else
                 f"not steady (xy std {est['std_xy'] * 100:.1f} cm, yaw std {math.degrees(est['std_yaw']):.1f} deg)"
                 if est["std_xy"] > a.pose_lock_xy or math.degrees(est["std_yaw"]) > a.pose_lock_yaw else None)
          if why is None and prog.yaw_ref is not None:
            prog.set_start_pose(est["x"], est["y"], est["yaw"])
            anchor_track(track, est["x"])
            pose_state["used"] = est
            off_xy = math.hypot(est["x"] - home[0], est["y"] - home[1])
            ok = off_xy <= a.pose_tol and abs(dyaw) <= a.pose_yaw_tol
            if a.pose == "require":
              pose_state["ok"] = ok
            log(f"robot pose LOCKED x={est['x']:+.3f} y={est['y']:+.3f} yaw={math.degrees(est['yaw']):+.1f}deg "
                f"(n={est['n']}, xy std {est['std_xy'] * 100:.1f} cm, yaw std {math.degrees(est['std_yaw']):.1f} deg)"
                + ("" if ok else (" -> NOT on home, no shot: restart with the robot on home" if a.pose == "require" else " -> off home (pose used)")))
          elif why is not None and now - pose_state["last_log"] > 2.0:
            pose_state["last_log"] = now
            log("robot pose: " + why)
        # ---- LiDAR ball
        for t_b, p_b, info in link.drain(now):
          track.add(t_b, p_b)
          row_m = dict(t=round(t_b, 5), p=[round(v, 4) for v in p_b], cm=round(now, 5))
          row_m.update(info or {})
          live_meas.append(row_m)
        if track.last_t is not None and now - track.last_t > track.cfg["gapReset"]:
          track.reset()
        for ev in track.drain_events():
          live_events.append({k: (round(v, 4) if isinstance(v, float) else v) for k, v in ev.items() if k in ("type", "t", "tDetect", "nPts", "handPts", "v", "p", "nis")})
          if ev["type"] == "release":
            if a.ball == "live" and not fired and prog.can_shoot() and pose_state["ok"]:
              prog.request_shot({"live": track})
              fired = True
              log(f"FIRE (live ball: {ev['nPts']} flight pts, detected {(now - ev['t']) * 1000:.0f} ms after the first one)"
                  + (" [pose NOT locked: using --home / IMU]" if a.pose != "off" and pose_state["used"] is None else ""))
            elif a.ball == "live":
              log(f"ball released but not ready (state {prog.state}{'' if pose_state['ok'] else ', robot not on home'}) -> only tracked")
          elif ev["type"] == "manoeuvre":
            log(f"ball track broke (NIS {ev['nis']:.0f}) -> re-segmenting")
      cmd = prog.tick(raw, now=now)
      if sim:
        be.set_physics(**prog.physics)  # solver options of the active policy's training env
      be.command(*cmd, **prog.cmd_extra)
      tc = time.perf_counter() - tw
      core = prog.core
      gu = prog.getup
      ex = prog.cmd_extra
      row = dict(t=be.time, state=prog.state, rpy=raw["rpy"], gyro=raw["gyro"], acc=raw["acc"], q=raw["q"],
                 dq=raw["dq"], cmd_q=np.array(cmd[0]), cmd_kp=np.array(cmd[1]), cmd_kd=np.array(cmd[2]),
                 cmd_rel=np.array(ex["rel"]) if "rel" in ex else np.full(22, np.nan),
                 cmd_tau=np.array(ex["tau"]) if "tau" in ex else np.zeros(22), frame=getattr(core, "last_frame", np.zeros(78, np.float32)).copy(),
                 action=core.last_action.copy(), kf_intercept=list(core.kf_intercept), kf_sigma=list(core.kf_sigma),
                 getup_obs=gu.last_obs.copy() if gu else np.zeros(72), getup_action=gu.last_action.copy() if gu else np.zeros(22),
                 getup_ref=float(gu.f) if getattr(gu, "f", None) is not None else -1.0,
                 kf_plane=list(core.kf_plane), kf_ready=float(core.kf_ready), mono=now, loop_s=tc, track_phase=["idle", "search", "flight", "done"].index(track.phase) if track else -1,
                pose_est=[pose_state["est"][k] for k in ("x", "y", "yaw")] if pose_state["est"] else [np.nan] * 3)
      if sim:
        tr = be.truth()
        bp, _ = be.ball()
        row.update(root_pos=tr["pos"], root_quat=tr["quat"], ball=bp, tau=be.data.ctrl[be.act].copy())
      else:
        row.update(tau=raw["tau"], state_age=raw["age"])
      rec.add(**row)
      if renderer is not None:
        renderer.update_scene(be.data, cam)
        frames.append(renderer.render())
      if a.task != "save":
        if prog.finished is not None:
          status = prog.finished
          log(f"end: {status}" + (" (sim: the real robot hands off to kPrepare -> kWalking here)"
                                  if sim and a.after_up == "walk" and status == "stood up" else ""))
          end_tick = k
          break
        if lying:
          continue
      # trigger
      if not fired and a.ball == "virtual" and prog.can_shoot() and pose_state["ok"]:
        if sim or (a.auto_fire is not None and be.time >= a.auto_fire) or fire_req.is_set():
          prog.request_shot(shot)
          fired = True
          log("FIRE")
      if fire_tick is None and prog.state == "save":
        fire_tick = k
      if prog.state == "damp" and fire_tick is None:
        status = "fell while standing"
        log(status)
        end_tick = k
        break
      if a.task == "save" and fire_tick is not None and prog.state in ("damp", "hold"):
        if end_tick is None:
          end_tick = k
          log(f"save over after {(k - fire_tick) * be.dt:.2f}s -> {prog.state}")
        if (k - end_tick) * be.dt >= (1.0 if sim or a.repeat else 0.3):
          shots.append(dict(fire_tick=fire_tick, end_tick=end_tick, fire_state=getattr(prog, "fire_state", None),
                            save_end=getattr(prog, "save_end", None), live=prog.core.ext is not None,
                            t_plane=(prog.core.shot or {}).get("tTarget")))
          if not a.repeat:
            break
          prog = make_prog(a.seed + len(shots))
          if pose_state["used"] is not None:  # the new program has a fresh IMU reference: lock the pose again
            pose_state.update(used=None, est=None, ok=a.pose != "require")
          fired, fire_tick, end_tick = False, None, None
          fire_req.clear()
          log(f"shot {len(shots)} recorded -> re-armed (STAND_PVT wait {cfg['wait_s']:.1f} s). "
              + ("Throw the next ball." if a.ball == "live" else "Enter = next shot.") + "  Ctrl-C = end")
    else:
      status = f"max time {a.max_s}s reached"
      log(status)
  except Exception as e:  # noqa: BLE001
    status = f"error: {e!r}"
    log(status)
  finally:
    # Order matters: stop the robot first (damping / hand-off), statistics (clock probe) afterwards.
    after_up = taken_over = None
    if not sim and a.live:
      try:  # someone switched the robot to a vendor mode (remote) -> leave it there: no hand-off, no damping
        m = be.read_mode()
        if m is not None and m != int(be.RobotMode.kCustom):
          taken_over = m
      except Exception:  # noqa: BLE001
        pass
      if taken_over is not None:
        log(f"stop: robot is in vendor mode {taken_over} (not custom: taken over by the remote) -> no damping, left as is")
      elif a.after_up == "walk" and status in ("stood up", "save ended upright") and not stop.is_set():
        try:
          after_up = hand_off_walk(be, prog, stop, a.after_up_log, log)
        except Exception as e:  # noqa: BLE001
          log(f"!! after-up hand-off raised {e!r} -> damping")
          after_up = dict(ok=False, error=repr(e))
    if not sim and a.live and not (after_up and after_up["ok"]) and taken_over is None:
      log("stop: damping 1 s, then kDamping")
      try:
        be.damp_hold(np.asarray(PROGRAM_CFG["damp_kd"]), 1.0)
      except Exception as e:  # noqa: BLE001
        log(f"!! damping command failed: {e!r}")
      if getattr(be, "custom_entered", True):
        try:  # independent of the damping command: always try the vendor damping mode
          be.change_mode(be.RobotMode.kDamping)
        except Exception as e:  # noqa: BLE001
          log(f"!! ChangeMode(kDamping) failed: {e!r} -> switch the robot to damping by hand")
      else:  # custom mode was never entered (and the mode can't be read): leave the vendor mode alone
        log("stop: custom mode was never entered -> no ChangeMode(kDamping)")
    if link is not None and a.clock_host:
      try:
        clock["end"] = link.probe_clock(a.clock_host, n=10)
      except Exception:  # noqa: BLE001
        pass
    meta = dict(backend=a.backend, mode="live" if a.live else ("shadow" if a.shadow else "sim"), args=vars(a),
                task=a.task, getup_cmd=a.getup_cmd, repeat=a.repeat, shots=shots, getup_attempts=prog.getups, getup_log=prog.getup_log,
                shot=None if lying else shot, solved=None if lying else solved, status=status, fire_tick=fire_tick, end_tick=end_tick,
                fire_state=getattr(prog, "fire_state", None), save_end=getattr(prog, "save_end", None),
                default_pos=be.default_pos.tolist(), joint_names=be.meta["joint_names"],
                rel_stats=getattr(be, "rel_stats", None), ball=a.ball, pose_mode=a.pose, pose_used=pose_state["used"], home_used=list(prog.core.home_xy), plane_x=prog.core.plane_x,
                live_link=link.stats if link else None, live_meas=live_meas, live_events=live_events, clock=clock,
                start_pose=prog.start_pose, after_up=after_up, taken_over=taken_over)
    if rec.rows:
      rec.save(a.out, meta)
    if not sim:
      be.close()
    if link is not None:
      link.close()
  if frames:
    import imageio
    path = a.out.with_suffix(".mp4")
    imageio.mimwrite(path, frames, fps=int(round(1 / be.dt)), quality=8)
    print(f"video: {path}")
  return 0


def hand_off_walk(be, prog, stop, log_s, log):
  """After the get-up: custom -> kPrepare -> kWalking, zero velocity, then watch the IMU for `log_s` s.
  On success the robot is left standing in the vendor locomotion (no damping)."""
  log("after-up: hand-off to the vendor locomotion (kPrepare -> kWalking)")
  cmd = prog.cmd
  ok, mode = be.hand_off([be.RobotMode.kPrepare, be.RobotMode.kWalking], hold=lambda: be.command(*cmd))
  out = dict(ok=bool(ok), mode=mode, imu=[])
  if not ok:
    log("!! after-up: hand-off failed -> damping")
    return out
  if stop.is_set():  # Ctrl-C / SIGTERM during the mode switches: the operator wants the robot stopped
    log("after-up: stop requested during the hand-off -> damping")
    out["ok"] = False
    return out
  be.move(0.0, 0.0, 0.0)
  t0 = time.perf_counter()
  while time.perf_counter() - t0 < log_s and not stop.is_set():
    try:
      s = be.sensors()
    except RuntimeError as e:
      log(f"after-up: {e}")
      break
    t = time.perf_counter() - t0
    out["imu"].append([round(t, 3)] + [round(float(x), 4) for x in list(s["rpy"]) + list(s["gyro"])])
    if len(out["imu"]) % 25 == 1:
      log(f"after-up t {t:4.1f}s roll {math.degrees(s['rpy'][0]):+5.1f} pitch {math.degrees(s['rpy'][1]):+5.1f} deg")
    time.sleep(0.02)
  r = np.array([x[1:3] for x in out["imu"]]) if out["imu"] else np.zeros((1, 2))
  out["max_tilt_deg"] = round(float(np.degrees(np.abs(r).max())), 1)
  log(f"after-up: robot left in kWalking (max |roll|,|pitch| {out['max_tilt_deg']} deg). "
      "Stop it with the remote, or ChangeMode(kDamping).")
  return out


if __name__ == "__main__":
  rc = main()
  if "--backend" in sys.argv and sys.argv[sys.argv.index("--backend") + 1] == "real":
    # Everything is done (robot in kDamping, log saved). Skip interpreter teardown: the booster SDK's C++
    # threads are still joinable when its statics are destroyed -> "terminate called without an active
    # exception / Aborted" (seen 2026-12-11 after a normal run). Harmless, but looks like a crash.
    sys.stdout.flush()
    sys.stderr.flush()
    import os
    os._exit(rc or 0)
  sys.exit(rc)
