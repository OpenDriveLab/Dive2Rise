"""Tracking get-up from real robots' lying states (gk_robot/logs/real/*getup*), offline.

1. Matcher on the real sensors at the end of settle (last 'settle' tick of the log; else first tick):
   clip / frame / cost vs the sim distribution.
2. Program closed loop in sim from that state (reset_lying_from: real IMU attitude + joints) at several
   foot frictions (the static policy got stuck on the real floor, reproduced in sim at mu >= 1.0).

  python -m gk_robot.tools.real_init_track [--mu 0.8,1.2,1.5] [--getup track|static]
"""
from __future__ import annotations

import argparse
import glob
import json
import math
from pathlib import Path

import numpy as np

from ..core import OnnxPolicy, rpy_to_mat
from ..getup_track import TrackGetupCore
from ..program import PROGRAM_CFG, SaveProgram
from ..run_getup_sim import tilt_deg
from ..sim_backend import MujocoBackend

HERE = Path(__file__).resolve().parents[1]


def set_foot_mu(be, mu):
  m = be.model
  for g in range(m.ngeom):
    if "foot_link_collision" in (m.geom(g).name or ""):
      m.geom_friction[g, 0] = mu


def run(be, gk, gu, kind, rpy, q, seed=0, max_s=40.0, delay=False):
  be.reset_lying_from(rpy, q)
  prog = SaveProgram(default_pos=be.default_pos, action_scale=be.action_scale, train_kp=be.train_kp,
                     train_kd=be.train_kd, policy=gk, dt=be.dt, seed=seed, cfg=dict(PROGRAM_CFG), log=lambda m: None,
                     getup_policy=gu, after_save="getup", start="lying", getup_kind=kind)
  be.set_physics(**prog.physics)
  be.command(*prog.cmd, **prog.cmd_extra)
  peak = 0.0
  prev = None
  for _ in range(int(max_s / be.dt)):
    be.step()
    cmd = prog.tick(be.sensors())
    be.set_physics(**prog.physics)
    now = (cmd, dict(prog.cmd_extra))
    if delay:  # actuation one control step late (real: command published after /low_state + driver latency)
      now, prev = (prev or now), now
    be.command(*now[0], **now[1])
    if prog.state == "getup":
      peak = max(peak, float(np.max(np.abs(be.data.ctrl[be.act]) / be.effort)))
    if prog.finished is not None:
      break
  tr = be.truth()
  ups = [g["t"] for g in prog.getup_log if g["result"] == "up"]
  ok = prog.finished == "stood up" and tr["pos"][2] >= 0.50 and tilt_deg(tr["quat"]) < 15
  return dict(ok=bool(ok), status=prog.finished, attempts=prog.getups, t_up=ups[-1] if ups else None,
              results=[g["result"] for g in prog.getup_log], peak_tau=round(peak, 2),
              hip_roll=[round(float(be.data.qpos[be.qadr][i]), 2) for i in (11, 17)])


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--logs", default=str(HERE / "logs/real/*getup*.npz"))
  ap.add_argument("--mu", default="0.8,1.2,1.5")
  ap.add_argument("--getup", choices=["track", "static"], default="track")
  ap.add_argument("--delay", action="store_true", help="apply every command one control step late")
  ap.add_argument("--out", type=Path, default=None)
  a = ap.parse_args()
  be = MujocoBackend()
  gk = OnnxPolicy(HERE / "assets/goalkeeper.onnx")
  gu = OnnxPolicy(HERE / "assets" / ("getup_track.onnx" if a.getup == "track" else "getup_static.onnx"))
  core = TrackGetupCore(be.default_pos, gu if a.getup == "track" else (lambda x: np.zeros(22, np.float32)))
  res = []
  for f in sorted(glob.glob(a.logs)):
    d = np.load(f, allow_pickle=True)
    names = ["stand", "save", "hold", "damp", "settle", "getup"]  # run.py STATES (logged as index)
    st = [names[int(float(s))] if str(s).replace(".", "").isdigit() else str(s) for s in d["state"]]
    idx = [i for i, s in enumerate(st) if s == "settle"]
    i0 = idx[-1] if idx else 0
    rpy, q = d["rpy"][i0], d["q"][i0]
    s = dict(R=rpy_to_mat(rpy), gyro=d["gyro"][i0], q=q, dq=d["dq"][i0])
    m = core.start(s)
    r = dict(log=Path(f).stem, tick=i0, rpy=np.round(rpy, 2).tolist(), match=m)
    for mu in (float(x) for x in a.mu.split(",")):
      set_foot_mu(be, mu)
      r[f"mu{mu}"] = run(be, gk, gu, a.getup, rpy, q, delay=a.delay)
    res.append(r)
    print(json.dumps(r), flush=True)
  out = a.out or HERE / f"results/real_init_{a.getup}{'_delay' if a.delay else ''}.json"
  out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
  main()
