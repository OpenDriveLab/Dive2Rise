"""Bank of lying states after real saves, for the get-up student's start distribution.

sim: the robot program (STAND_PVT wait -> oneshot2 save) on the MuJoCo backend with random shots; the state
     is taken when the program finishes its post-fall settle (joint damping, robot static), i.e. exactly
     where the get-up would start on the robot.
real: the same moment from gk_robot logs (getup: first get-up tick; save: last tick), trunk pose from IMU
     rpy, trunk height from forward kinematics (gk_robot.estimator).

Output npz: quat (N,4 wxyz, world), q (N,J), pos_z (N,), joint_names, plus per-state source / shot info.

  python -m gk_robot.tools.dump_save_falls --shots 2000 --workers 8 --out /tmp/save_falls.npz \
      --real gk_robot/logs/real/{v_save,v_save_n0,s_r_high,s_r_low,getup_layup,getup_laydown2}
"""
from __future__ import annotations

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]


def one(seed, full):
  from gk_robot.core import OnnxPolicy, Rng, random_shot, sample_effective
  from gk_robot.program import PROGRAM_CFG, STAND_PVT, SaveProgram
  from gk_robot.run_sim import make_judge
  from gk_robot.sim_backend import MujocoBackend
  g = globals()
  if "_be" not in g:
    g["_be"] = MujocoBackend(HERE / "assets")
    g["_gk"] = OnnxPolicy(HERE / "assets" / "goalkeeper.onnx")
    g["_gu"] = OnnxPolicy(HERE / "assets" / "getup_static.onnx")
  be, gk, gu = g["_be"], g["_gk"], g["_gu"]
  be.reset_stand(np.array(STAND_PVT["pose"]))
  prog = SaveProgram(default_pos=be.default_pos, action_scale=be.action_scale, train_kp=be.train_kp,
                     train_kd=be.train_kd, policy=gk, dt=be.dt, seed=seed, noise=True, anchor="robot",
                     z_stand=0.55, cfg=dict(PROGRAM_CFG), log=lambda m: None, getup_policy=gu, getup_cmd="rel",
                     after_save="getup", start="stand")
  r = Rng(seed + 1000)
  if full:
    ty, tz = -1.6 + 3.2 * r.uniform(), 0.1 + 1.2 * r.uniform()
  else:
    eff = sample_effective(r)
    ty, tz = eff["y"], eff["z"]
  shot = random_shot(r, target_y=ty, target_z=tz)
  prog.core.judge = make_judge(be)
  prog.ball_source = lambda t: be.ball()
  prog.on_fire = lambda s: be.set_ball(s["start"], s["vel"])
  be.command(*prog.cmd, **prog.cmd_extra)
  fired = False
  for _ in range(int(20.0 / be.dt)):
    be.step()
    cmd = prog.tick(be.sensors())
    be.command(*cmd, **prog.cmd_extra)
    if not fired and prog.can_shoot():
      prog.request_shot(shot)
      fired = True
    if prog.state == "getup" or prog.finished is not None:
      break
  if prog.state != "getup":
    return None  # stayed upright (or timeout)
  tr = be.truth()
  return dict(quat=np.array(tr["quat"], float), q=be.data.qpos[be.qadr].copy(), pos_z=float(tr["pos"][2]),
              ty=ty, tz=tz, outcome=prog.core.outcome if prog.core.save_done else None, seed=seed)


def real_states(paths):
  import mujoco
  from gk_robot.core import rpy_to_mat
  from gk_robot.estimator import StateEstimator
  from gk_robot.sim_backend import MujocoBackend
  be = MujocoBackend()
  out = []
  for p in paths:
    d = np.load(Path(p).with_suffix(".npz"))
    g = np.where(d["state"] == 5)[0]
    i = int(g[0]) if len(g) else len(d["t"]) - 1
    est = StateEstimator(be.model, be.meta["root_body"], be.qadr)
    z, _ = est.update(d["rpy"][i], d["q"][i], d["acc"][i])
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, np.array(rpy_to_mat(d["rpy"][i])).flatten())
    out.append(dict(quat=quat, q=d["q"][i].copy(), pos_z=float(z), src=Path(p).name))
  return out


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--shots", type=int, default=1000)
  ap.add_argument("--full-frac", type=float, default=0.3, help="fraction of shots over the whole goal")
  ap.add_argument("--workers", type=int, default=8)
  ap.add_argument("--seed", type=int, default=100000)
  ap.add_argument("--real", nargs="*", default=[])
  ap.add_argument("--out", type=Path, required=True)
  a = ap.parse_args()
  meta = json.loads((HERE / "assets" / "meta.json").read_text())
  jobs = [(a.seed + i, i < a.shots * a.full_frac) for i in range(a.shots)]
  with Pool(a.workers) as pool:
    sims = [r for r in pool.starmap(one, jobs, chunksize=8) if r is not None]
  reals = real_states(a.real) if a.real else []
  allr = sims + reals
  np.savez(a.out, quat=np.stack([r["quat"] for r in allr]), q=np.stack([r["q"] for r in allr]),
           pos_z=np.array([r["pos_z"] for r in allr]), joint_names=np.array(meta["joint_names"]),
           src=np.array(["sim"] * len(sims) + [r["src"] for r in reals]),
           outcome=np.array([str(r.get("outcome")) for r in allr]))
  oc = {}
  for r in sims:
    oc[str(r["outcome"])] = oc.get(str(r["outcome"]), 0) + 1
  print(f"shots {a.shots}: down {len(sims)} (outcomes {oc}), real {len(reals)} -> {a.out}")
  for r in reals:
    print(f"  real {r['src']}: z {r['pos_z']:.3f}")


if __name__ == "__main__":
  main()
