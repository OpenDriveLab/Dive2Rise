"""Get-up port vs the training env (Mjlab-Getup-K1-Static-NoHands, play config, no noise, no DR).

1. Roll out the policy in mjlab (CPU, mujoco_warp) from training-style random drops; record every
   step's full robot state, actor observation and action.
2. For every recorded step: put that state into the gk_robot MuJoCo backend (MJB scene, C MuJoCo),
   build the observation with getup.GetupCore from the backend's *robot-like* sensors (IMU rpy ->
   gravity, gyro, encoders) -> compare with mjlab's observation.
3. One control step from the same state with the program's command law ('rel', and 'pos' for
   reference) -> compare the next joint / root state with mjlab's next state.
4. mjlab success rate (trunk >= 0.514 m and tilt < 18 deg over the last 1 s) as the closed-loop
   reference for run_getup_sim.py.

  python -m gk_robot.check_getup_parity --envs 32 --steps 400
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .core import OnnxPolicy
from .getup import GetupCore, getup_command
from .sim_backend import MujocoBackend

HERE = Path(__file__).resolve().parent
TASK = "Mjlab-Getup-K1-Static-NoHands"


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--envs", type=int, default=32)
  ap.add_argument("--steps", type=int, default=400)
  ap.add_argument("--seed", type=int, default=0)
  ap.add_argument("--out", type=Path, default=HERE / "results" / "getup_parity.json")
  a = ap.parse_args()

  import k1_goalkeeper_mjlab  # noqa: F401
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.tasks.registry import load_env_cfg

  cfg = load_env_cfg(TASK, play=True)
  cfg.scene.num_envs = a.envs
  cfg.events.pop("base_com", None)
  cfg.events.pop("encoder_bias", None)
  cfg.terminations.pop("time_out", None)
  cfg.episode_length_s = 1e4
  torch.manual_seed(a.seed)
  env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
  policy = OnnxPolicy(HERE / "assets" / "getup_static.onnx")
  obs, _ = env.reset()
  mm = env.sim.mj_model
  be = MujocoBackend(HERE / "assets")
  names = be.meta["joint_names"]
  jq = np.array([mm.jnt_qposadr[[mm.joint(j).name for j in range(mm.njnt)].index(f"robot/{n}")] for n in names])
  jv = np.array([mm.jnt_dofadr[[mm.joint(j).name for j in range(mm.njnt)].index(f"robot/{n}")] for n in names])
  origins = env.scene.env_origins.numpy()

  def snap():
    qp = env.sim.data.qpos.numpy().copy()
    qv = env.sim.data.qvel.numpy().copy()
    return dict(root_p=qp[:, 0:3] - origins, root_q=qp[:, 3:7], root_v=qv[:, 0:6], q=qp[:, jq], dq=qv[:, jv])

  states, obses, acts = [], [], []
  for t in range(a.steps):
    o = obs["actor"].numpy().copy()
    act = np.stack([policy(o[i]) for i in range(a.envs)])
    states.append(snap())
    obses.append(o)
    acts.append(act)
    obs, *_ = env.step(torch.from_numpy(act))
  states.append(snap())

  # ---- per-step comparison
  gu = GetupCore(be.default_pos, policy)
  shift = np.array([1.5, 0.0, 0.0])
  d_obs = {k: [] for k in ("gyro", "grav", "q", "dq", "act")}
  d_next = {m: dict(q=[], root_p=[], tilt=[]) for m in ("rel", "pos")}
  for t in range(a.steps):
    for i in range(a.envs):
      st = states[t]

      def put():
        be.set_robot_state(st["root_p"][i] + shift, st["root_q"][i], st["q"][i])
        be.data.qvel[0:6] = st["root_v"][i]
        be.data.qvel[be.vadr] = st["dq"][i]
        import mujoco
        mujoco.mj_forward(be.model, be.data)
        be.prev_vel = be.data.qvel[0:3].copy()
      put()
      s = be.sensors()
      from .core import rpy_to_mat
      s = dict(s, R=rpy_to_mat(s["rpy"]))
      gu.last_action[:] = acts[t - 1][i] if t > 0 else 0.0
      f = gu.frame(s)
      o = obses[t][i]
      for k, sl in (("gyro", slice(0, 3)), ("grav", slice(3, 6)), ("q", slice(6, 28)), ("dq", slice(28, 50)), ("act", slice(50, 72))):
        d_obs[k].append(float(np.abs(f[sl] - o[sl]).max()))
      if t % 4 == 0:  # one control step, sub-sampled
        settling = t < 50
        for m in ("rel", "pos"):
          put()
          if settling:
            be.command(st["q"][i], np.zeros(22), be.train_kd, rel=np.zeros(22))
          else:
            qt, kp, kd, ex = getup_command(m, st["q"][i], acts[t][i], be.train_kp, be.train_kd)
            be.command(qt, kp, kd, **ex)
          be.step()
          nx = states[t + 1]
          d_next[m]["q"].append(float(np.abs(be.data.qpos[be.qadr] - nx["q"][i]).max()))
          d_next[m]["root_p"].append(float(np.linalg.norm(be.data.qpos[0:3] - shift - nx["root_p"][i])))
          q1, q2 = be.data.qpos[3:7], nx["root_q"][i]
          d_next[m]["tilt"].append(float(2 * np.arccos(min(1.0, abs(float(np.dot(q1, q2)))))))

  # ---- mjlab closed-loop success
  zs = np.array([s["root_p"][:, 2] for s in states])  # (T+1, E) root = Trunk
  def tilt(qw):
    w, x, y, z = qw.T
    gz = -(1 - 2 * (x * x + y * y))
    return np.degrees(np.arccos(np.clip(-gz, -1, 1)))
  tl = np.array([tilt(s["root_q"]) for s in states])
  last = slice(-50, None)
  ok = (zs[last] >= 0.544 - 0.03).all(0) & (tl[last] < 18).all(0)
  pct = lambda v, p: float(np.percentile(v, p))  # noqa: E731
  res = dict(
    envs=a.envs, steps=a.steps,
    obs_max_abs={k: dict(p50=pct(v, 50), p99=pct(v, 99), max=max(v)) for k, v in d_obs.items()},
    next_state={m: {k: dict(p50=pct(v, 50), p90=pct(v, 90), max=max(v)) for k, v in dd.items()} for m, dd in d_next.items()},
    mjlab_success=int(ok.sum()), mjlab_final_trunk_z=dict(min=float(zs[-1].min()), p50=float(np.median(zs[-1]))),
  )
  a.out.parent.mkdir(parents=True, exist_ok=True)
  a.out.write_text(json.dumps(res, indent=1))
  print(json.dumps(res, indent=1))


if __name__ == "__main__":
  main()
