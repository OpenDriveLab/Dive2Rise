"""Batch sim test of the get-up flows with the robot program (program.py) on the MuJoCo backend.

  getup      : training-style random drops (or prone / supine), settle -> get-up -> STAND_PVT hold
  save_getup : STAND_PVT -> random shot into the effective region -> save -> if down: get-up -> STAND_PVT

Success = the program reports "stood up" / "save ended upright" AND sim truth at the end of the final
hold: trunk z >= 0.50 m, tilt < 15 deg. Also: attempts, time to stand, peak torque / effort limit.

  python -m gk_robot.run_getup_sim --task getup --episodes 50 --cmd rel
  python -m gk_robot.run_getup_sim --task save_getup --episodes 40
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from .core import OnnxPolicy, Rng, random_shot, sample_effective
from .program import PROGRAM_CFG, STAND_PVT, SaveProgram
from .run_sim import make_judge
from .sim_backend import MujocoBackend

HERE = Path(__file__).resolve().parent


def tilt_deg(quat):
  w, x, y, z = quat
  return math.degrees(math.acos(max(-1.0, min(1.0, 1 - 2 * (x * x + y * y)))))


def episode(be, gk, gu, *, task, cmd, seed, fall="random", max_s=60.0, kind="static"):
  rng = np.random.default_rng(seed)
  if task == "getup":
    be.reset_fallen(rng, mode=fall)
  else:
    be.reset_stand(np.array(STAND_PVT["pose"]))
  prog = SaveProgram(default_pos=be.default_pos, action_scale=be.action_scale, train_kp=be.train_kp,
                     train_kd=be.train_kd, policy=gk, dt=be.dt, seed=seed, noise=True, anchor="robot",
                     z_stand=0.55, cfg=dict(PROGRAM_CFG), log=lambda m: None, getup_policy=gu, getup_cmd=cmd,
                     after_save="getup", start="lying" if task == "getup" else "stand", getup_kind=kind)
  rec = dict(seed=seed)
  if task == "save_getup":
    r = Rng(seed + 1000)
    eff = sample_effective(r)
    ty, tz = eff["y"], eff["z"]
    shot = random_shot(r, target_y=ty, target_z=tz)
    prog.core.judge = make_judge(be)
    prog.ball_source = lambda t: be.ball()  # physics ball (same path as the virtual one until contact) so the judge sees deflections
    prog.on_fire = lambda s: be.set_ball(s["start"], s["vel"])
    rec["shot"] = dict(y=ty, z=tz, flight=shot["flight"])
  be.set_physics(**prog.physics)
  be.command(*prog.cmd, **prog.cmd_extra)
  peak = 0.0
  fired = False
  t_getup0 = None
  for k in range(int(max_s / be.dt)):
    be.step()
    raw = be.sensors()
    cmd = prog.tick(raw)
    be.set_physics(**prog.physics)
    be.command(*cmd, **prog.cmd_extra)
    if prog.state in ("getup", "settle"):
      t_getup0 = t_getup0 if t_getup0 is not None else be.time
      peak = max(peak, float(np.max(np.abs(be.data.ctrl[be.act]) / be.effort)))
    if task == "save_getup" and not fired and prog.can_shoot():
      prog.request_shot(shot)
      fired = True
    if prog.finished is not None:
      break
  tr = be.truth()
  rec.update(status=prog.finished or "timeout", attempts=prog.getups, getup_log=prog.getup_log,
             z=tr["pos"][2], tilt=tilt_deg(tr["quat"]), xy=[round(v, 3) for v in tr["pos"][:2]],
             peak_tau_ratio=peak, t=be.time)
  if task == "save_getup":
    rec["outcome"] = prog.core.outcome if prog.core.save_done else None
    rec["down_after_save"] = prog.getups > 0
  rec["ok"] = rec["status"] in ("stood up", "save ended upright") and rec["z"] >= 0.50 and rec["tilt"] < 15
  return rec


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--task", choices=["getup", "save_getup"], default="getup")
  ap.add_argument("--getup", choices=["track", "static"], default="track")
  ap.add_argument("--cmd", choices=["rel", "tau", "pos"], default="rel", help="static get-up command law")
  ap.add_argument("--fall", choices=["random", "prone", "supine"], default="random")
  ap.add_argument("--episodes", type=int, default=50)
  ap.add_argument("--seed", type=int, default=0)
  ap.add_argument("--out", type=Path, default=None)
  a = ap.parse_args()
  be = MujocoBackend(HERE / "assets")
  gk = OnnxPolicy(HERE / "assets" / "goalkeeper.onnx")
  gu = OnnxPolicy(HERE / "assets" / ("getup_track.onnx" if a.getup == "track" else "getup_static.onnx"))
  recs = []
  for e in range(a.episodes):
    r = episode(be, gk, gu, task=a.task, cmd=a.cmd, seed=a.seed + e, fall=a.fall, kind=a.getup)
    recs.append(r)
    ups = [g["t"] for g in r["getup_log"] if g["result"] == "up"]
    print(f"{e:3d} seed {r['seed']:4d} {r['status']:20s} ok={int(r['ok'])} att={r['attempts']} "
          f"t_up={ups[-1] if ups else float('nan'):5.2f} z={r['z']:.3f} tilt={r['tilt']:4.1f} "
          f"peak_tau={r['peak_tau_ratio']:.2f}" + (f" save={r['outcome']} down={int(r['down_after_save'])}" if a.task == "save_getup" else ""),
          flush=True)
  ok = sum(r["ok"] for r in recs)
  first = sum(r["ok"] and r["attempts"] <= 1 for r in recs)
  t_up = [g["t"] for r in recs for g in r["getup_log"] if g["result"] == "up"]
  summ = dict(task=a.task, getup=a.getup, cmd=a.cmd if a.getup == "static" else "pos(train)", fall=a.fall, episodes=a.episodes, ok=ok, ok_first_attempt=first,
              t_up_p50=float(np.median(t_up)) if t_up else None, t_up_max=max(t_up) if t_up else None,
              peak_tau_ratio_max=max(r["peak_tau_ratio"] for r in recs))
  if a.task == "save_getup":
    summ["outcomes"] = {o: sum(r["outcome"] == o for r in recs) for o in ("save", "goal", "wide", None)}
    summ["down_after_save"] = sum(r["down_after_save"] for r in recs)
  print(json.dumps(summ))
  out = a.out or HERE / "results" / (f"getup_{a.task}_{a.cmd}_{a.fall}.json" if a.getup == "static" else f"getup_track_{a.task}_{a.fall}.json")
  out.parent.mkdir(parents=True, exist_ok=True)
  out.write_text(json.dumps(dict(summary=summ, episodes=recs), indent=1, default=str))


if __name__ == "__main__":
  main()
