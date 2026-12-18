"""Phase A in MuJoCo: the robot program (program.py) on the sim backend, shots into the effective
save region, outcome judged exactly like the web page (goalkeeper.js bookkeeping + director.js).

  python -m gk_robot.run_sim --episodes 40 --seed 3 --out gk_robot/results/x.json
  options: --anchor truth|robot  --ball physics|virtual  --trace t.json (per-step frames, first N)
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

from .core import SHOT_CFG, OnnxPolicy, Rng, random_shot, sample_effective
from .program import SaveProgram
from .sim_backend import ASSETS, MujocoBackend

GOAL = dict(x=-0.6, halfWidth=1.4, height=1.4)
NET_X = -0.75


def make_judge(be):
  c = SHOT_CFG

  def judge(core, bp, bv):
    hx, hy = core.home_xy  # robot start (field frame): the goal / miss lines move with it
    bp = [bp[0] - hx, bp[1] - hy, bp[2]]
    deflected = bv[0] - core.initial_vel[0] > c["block_delta_vx"]
    stopped = bv[0] >= -c["stopped_vx_threshold"]
    dist = min(math.dist(np.subtract(be.body_pos(b), [hx, hy, 0]), bp) for b in ("Trunk", "left_hand_link", "right_hand_link"))
    if (stopped or deflected) and bp[0] > c["stop_min_x"] and dist < c["block_distance"]:
      core.block_flag = True
    if deflected or (stopped and bp[0] > 0) or bp[0] < c["miss_x"] or abs(bp[1]) > 2.5:
      core.save_done = True
      core.save_step = core.episode_step
      core.outcome = "save" if core.block_flag else (
        "goal" if bp[0] < c["miss_x"] and abs(bp[1]) < 1.45 and bp[2] < 1.4 else "wide")
  return judge


def run_episode(be, policy, shot, *, gk_seed, anchor, ball_mode, noise, z_stand, trace=None, quiet=True,
                arm_gain_scale=(1.0, 1.0), stand_arms=None):
  pose = np.array([0, 0, 0, -1.3, 0, 0, 0, 1.3, 0, 0, 0, 0, 0, 0.105, -0.10, 0, 0, 0, 0, 0.105, -0.10, 0], dtype=np.float64)
  if stand_arms is not None:
    pose[:10] = stand_arms
  be.reset_stand(pose)
  log = (lambda m: None) if quiet else (lambda m: print(f"[{be.time:.2f}s] {m}"))
  prog = SaveProgram(default_pos=be.default_pos, action_scale=be.action_scale, train_kp=be.train_kp,
                     train_kd=be.train_kd, policy=policy, dt=be.dt, seed=gk_seed, noise=noise,
                     anchor=anchor, z_stand=z_stand, log=log, arm_gain_scale=arm_gain_scale,
                     stand_arms=stand_arms)
  core = prog.core
  core.judge = make_judge(be)
  if ball_mode == "physics":
    prog.ball_source = lambda t: be.ball()
  prog.on_fire = lambda s: be.set_ball(s["start"], s["vel"])
  be.command(*prog.cmd)
  fired_t, outcome, logged, rec = None, None, False, dict(shot=shot)
  stand_z = []
  for step in range(50 * 20):
    be.step()
    bp, _ = be.ball()
    if bp[0] < NET_X and abs(bp[1]) < 1.6 and bp[2] < 1.5:
      be.damp_ball(0.85)
    raw = be.sensors()
    prog.tick(raw, be.truth())
    be.command(*prog.cmd)
    if trace is not None:
      trace.append(dict(st=prog.state, f=core.last_frame.tolist(), a=core.last_action.tolist(),
                        qpos=be.data.qpos.tolist()))
    if prog.can_shoot() and fired_t is None:
      prog.request_shot(shot)
    if prog.state == "stand":
      stand_z.append(be.truth()["pos"][2])
    if fired_t is None and prog.state != "stand":
      if prog.state != "save":
        break  # fell while standing
      fired_t = be.time
      rec["fire"] = dict(prog.fire_state, z=be.truth()["pos"][2])
    if fired_t is not None:
      since_fire = be.time - fired_t
      if core.outcome and not logged:
        o = "save" if core.outcome == "save" else None
        if not o:
          b, _ = be.ball()
          since = (core.episode_step - core.save_step) * be.dt
          if b[0] < GOAL["x"]:
            o = "goal" if abs(b[1]) < GOAL["halfWidth"] and b[2] < GOAL["height"] else "wide"
          elif since > 1.5:
            o = "blocked"
        if o:
          outcome, logged = o, True
      if not logged and since_fire > 5.0:
        outcome, logged = "blocked", True
      if logged and prog.state in ("hold", "damp") and prog.state_t >= 1.0:
        break
  rec.update(outcome=outcome or "none", final=prog.state, end=getattr(prog, "save_end", None),
             stand_z=stand_z[-1] if stand_z else None, steps=step + 1,
             trunk_z_end=be.truth()["pos"][2])
  return rec


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--episodes", type=int, default=40)
  ap.add_argument("--seed", type=int, default=3)
  ap.add_argument("--anchor", default="truth", choices=["truth", "robot"])
  ap.add_argument("--ball", default="physics", choices=["physics", "virtual"])
  ap.add_argument("--noise", type=int, default=1)
  ap.add_argument("--z-stand", type=float, default=0.52)
  ap.add_argument("--trace", type=Path)
  ap.add_argument("--trace-episodes", type=int, default=5)
  ap.add_argument("--out", type=Path)
  ap.add_argument("--verbose", action="store_true")
  # Real-robot actuation calibration (tools/arm_replay.py) and the deploy-side arm gain bump.
  ap.add_argument("--calib", action="store_true", help="fitted arm armature/friction + 1-tick latency")
  ap.add_argument("--arm-armature", type=float, default=0.01)
  ap.add_argument("--arm-friction", type=float, default=0.2)
  ap.add_argument("--cmd-delay", type=int, default=1, help="policy ticks of command latency (--calib)")
  ap.add_argument("--arm-kp-scale", type=float, default=1.0)
  ap.add_argument("--arm-kd-scale", type=float, default=1.0)
  ap.add_argument("--policy", type=Path, default=None, help="goalkeeper ONNX (default: assets)")
  a = ap.parse_args()
  be = MujocoBackend()
  if a.calib:
    be.calibrate_arms(armature=a.arm_armature, frictionloss=a.arm_friction, cmd_delay=a.cmd_delay)
  policy = OnnxPolicy(a.policy or ASSETS / "goalkeeper.onnx")
  rng = Rng(a.seed * 7919 + 13)
  stats, eps, traces = {}, [], []
  t0 = time.time()
  for i in range(a.episodes):
    eff = sample_effective(rng)
    shot = random_shot(rng, target_y=eff["y"], target_z=eff["z"])
    tr = [] if a.trace and i < a.trace_episodes else None
    r = run_episode(be, policy, shot, gk_seed=a.seed * 1000 + i, anchor=a.anchor, ball_mode=a.ball,
                    noise=bool(a.noise), z_stand=a.z_stand, trace=tr, quiet=not a.verbose,
                    arm_gain_scale=(a.arm_kp_scale, a.arm_kd_scale))
    if tr is not None:
      traces.append(tr)
    eps.append(r)
    stats[r["outcome"]] = stats.get(r["outcome"], 0) + 1
    e = r["end"] or {}
    print(f"#{i} y={shot['target_y']:.2f} z={shot['target_z']:.2f} T={shot['flight']:.2f} -> {r['outcome']}"
          f" final={r['final']} save_end={e.get('t', 0):.2f}s upright={e.get('upright')} trunk_z={r['trunk_z_end']:.2f}",
          flush=True)
  print("stats", json.dumps(stats), f"({time.time() - t0:.0f} s wall)")
  if a.out:
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(dict(args={k: str(v) for k, v in vars(a).items()}, stats=stats, episodes=eps), indent=1))
  if a.trace:
    a.trace.write_text(json.dumps(traces))


if __name__ == "__main__":
  sys.exit(main())
