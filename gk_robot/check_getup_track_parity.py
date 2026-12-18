"""Tracking get-up port (getup_track.py) vs the training env.

Reference: ``supermimic_k1/dump_getup_parity.py`` on the GPU server = the training code path
(distill_getup GetupTeacher.act_goal + the student .pt, play config, no noise / delay, DR events pinned
to the MJB's nominal values), rolled out from save-fall bank starts; every step's robot state, actor
obs, goal, student input and action. Here, per env and step:

  (t = 0 is skipped: the dump's first obs / goal are stale, see below.)
  1. state -> gk_robot MuJoCo backend -> *robot-like* sensors (IMU rpy -> R, gyro, encoders)
  2. TrackGetupCore replays the episode open loop: own matcher (start frame), own history, own goal,
     ONNX student -> compare frame / goal / input / action with the dump.
  3. one control step from the same state (pos law, SuperMimic solver options) -> next joint / root state.
  4. closed loop in the backend from the same start states (core only, until the clip ends):
     success = trunk z > 0.45 m at the clip end and never |g_z - g_z_ref| > 0.8 (vs the dump's own).

  python -m gk_robot.check_getup_track_parity --dump gk_robot/results/parity_wide_v1.npz
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from .core import OnnxPolicy, rpy_to_mat
from .getup_track import PHYSICS, TrackGetupCore
from .sim_backend import MujocoBackend

HERE = Path(__file__).resolve().parent
SHIFT = np.array([1.5, 0.0, 0.0])


def put(be, qpos, qvel):
  d = be.data
  mujoco.mj_resetData(be.model, d)
  d.qpos[0:3] = qpos[0:3] + SHIFT
  d.qpos[3:7] = qpos[3:7]
  d.qpos[be.qadr] = qpos[7:]
  d.qvel[0:6] = qvel[0:6]
  d.qvel[be.vadr] = qvel[6:]
  a, b = be.meta["ball_qadr"], be.meta["ball_vadr"]
  d.qpos[a:a + 3] = (5.5, 0.0, 0.11)
  d.qpos[a + 3:a + 7] = (1, 0, 0, 0)
  mujoco.mj_forward(be.model, d)
  be.prev_vel = d.qvel[0:3].copy()


def sens(be):
  s = be.sensors()
  return dict(s, R=rpy_to_mat(s["rpy"]))


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--dump", type=Path, default=HERE / "results" / "parity_wide_v1.npz")
  ap.add_argument("--policy", type=Path, default=HERE / "assets" / "getup_track.onnx")
  ap.add_argument("--step-every", type=int, default=4, help="one-step physics check every n steps")
  ap.add_argument("--envs", type=int, default=0, help="only the first n envs (0 = all)")
  ap.add_argument("--out", type=Path, default=HERE / "results" / "getup_track_parity.json")
  a = ap.parse_args()
  with np.load(a.dump) as z:
    D = {k: z[k] for k in z.files}  # NpzFile decompresses on every access
  T, E = D["action"].shape[:2]
  if a.envs:
    E = min(E, a.envs)
  be = MujocoBackend()
  be.set_physics(**PHYSICS)
  assert list(D["joint_names"]) == be.meta["joint_names"]
  policy = OnnxPolicy(a.policy)

  keys = ("grav", "gyro", "q", "dq", "act")
  sl = dict(grav=slice(0, 3), gyro=slice(3, 6), q=slice(6, 28), dq=slice(28, 50), act=slice(50, 72))
  d_obs = {k: [] for k in keys}
  d_goal, d_x, d_a_onnx, d_a_replay = [], [], [], []
  d_next = dict(q=[], root_p=[], tilt=[])
  match_ok = 0
  closed = []
  for i in range(E):
    core = TrackGetupCore(be.default_pos, policy)
    put(be, D["qpos"][0, i], D["qvel"][0, i])
    info = core.start(sens(be))
    match_ok += int(info["frame"] == int(D["start_frame"][i]))
    for t in range(T):
      if not D["valid"][t, i]:
        break
      put(be, D["qpos"][t, i], D["qvel"][t, i])
      s = sens(be)
      f_ref = int(D["time"][t, i])
      core.f = f_ref  # isolate from the matcher (counted separately)
      act = core.act(s)
      o = D["obs"][t, i]
      # t = 0: the dump's obs / goal are stale (env.get_observations() after fall_starts.place still
      # returns the pre-placement reset state; training has the same quirk) -> skip; the replayed
      # history differs from the dump's for the first HIST steps because of it.
      if t == 0:
        core.last_action[:] = D["action"][t, i]
        continue
      for k in keys:
        d_obs[k].append(float(np.abs(core.last_obs[sl[k]] - o[sl[k]]).max()))
      d_goal.append(float(np.abs(core.last_goal - D["goal"][t, i]).max()))
      x_mine = np.concatenate([core.hist.reshape(-1), core.last_goal])
      d_x.append(float(np.abs(x_mine - D["x"][t, i]).max()))
      d_a_onnx.append(float(np.abs(policy(D["x"][t, i]) - D["action"][t, i]).max()))
      if t >= 10:
        d_a_replay.append(float(np.abs(act - D["action"][t, i]).max()))
      core.last_action[:] = D["action"][t, i]  # keep the replay on the dumped trajectory
      if t % a.step_every == 0 and D["valid"][t + 1, i] if t + 1 < T else False:
        put(be, D["qpos"][t, i], D["qvel"][t, i])
        be.command(be.default_pos + be.action_scale * D["action"][t, i], be.train_kp, be.train_kd)
        be.step()
        nq, nqv = D["qpos"][t + 1, i], D["qvel"][t + 1, i]
        d_next["q"].append(float(np.abs(be.data.qpos[be.qadr] - nq[7:]).max()))
        d_next["root_p"].append(float(np.linalg.norm(be.data.qpos[0:3] - SHIFT - nq[0:3])))
        d_next["tilt"].append(float(2 * np.arccos(min(1.0, abs(float(np.dot(be.data.qpos[3:7], nq[3:7])))))))

    # ---- closed loop from the same start
    core = TrackGetupCore(be.default_pos, policy)
    put(be, D["qpos"][0, i], D["qvel"][0, i])
    core.start(sens(be))
    fell = False
    while True:
      s = sens(be)
      a_ = core.act(s)
      fell |= core.bad > 0
      be.command(be.default_pos + be.action_scale * a_, be.train_kp, be.train_kd)
      be.step()
      if core.clip_done:
        break
    closed.append(dict(ok=bool((not fell) and be.data.qpos[2] > 0.45), z=float(be.data.qpos[2]), ref_ok=bool(D["success"][i])))

  pct = lambda v, p: float(np.percentile(v, p))  # noqa: E731
  st = lambda v: dict(p50=pct(v, 50), p99=pct(v, 99), max=float(np.max(v)))  # noqa: E731
  res = dict(
    envs=E, steps_checked=len(d_goal),
    matcher_same_frame=f"{match_ok}/{E}",
    obs_max_abs={k: st(v) for k, v in d_obs.items()},
    goal_max_abs=st(d_goal), input_max_abs=st(d_x),
    action_onnx_vs_pt=st(d_a_onnx), action_replay=st(d_a_replay),
    next_state_pos_law={k: dict(p50=pct(v, 50), p90=pct(v, 90), max=float(np.max(v))) for k, v in d_next.items()},
    closed_loop_success=f"{sum(c['ok'] for c in closed)}/{E}",
    training_env_success=f"{int(D['success'][:E].sum())}/{E}",
    closed_loop_disagree=[dict(env=i, **c) for i, c in enumerate(closed) if c["ok"] != c["ref_ok"]],
  )
  a.out.parent.mkdir(parents=True, exist_ok=True)
  a.out.write_text(json.dumps(res, indent=1))
  print(json.dumps(res, indent=1))


if __name__ == "__main__":
  main()
