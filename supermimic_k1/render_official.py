"""Render an official-SuperMimic K1 checkpoint tracking each clip from its first frame.

Same rollout as eval_official.py (deterministic, env i starts at frame 0 of clip i, no pose
noise) with one env per clip. Records sim qpos and the reference pose every step, then
renders offscreen with MuJoCo (EGL): solid robot = policy in sim, translucent green = the
reference clip. Writes one mp4 per clip + a 2x3 grid mp4 (50 fps, real time).

  MUJOCO_GL=egl python supermimic_k1/render_official.py --ckpt-dir supermimic_k1/checkpoints/bones6_official_55k --out-dir videos/
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import k1_task  # noqa: E402,F401
from mjlab.tasks.registry import load_env_cfg  # noqa: E402

from supermimic.runners.supermimic_runner import SuperMimicRunner, SuperMimicRunnerCfg  # noqa: E402
from supermimic.scripts.train_utils import create_env  # noqa: E402

TASK = "SuperMimic-GenCoord-K1"


def rollout(ckpt: Path, motion_file: str, dev: str = "cuda:0"):
  torch.manual_seed(0)
  cfg = load_env_cfg(TASK, play=True)
  cfg.commands["motion"].motion_file = motion_file
  n_clips = len(sorted(Path(motion_file).parent.glob(Path(motion_file).name)))
  env = create_env(cfg, n_clips, dev)
  runner = SuperMimicRunner(env=env, cfg=SuperMimicRunnerCfg(sampling_mode="start"),
                            task_id=TASK, registry_name=None, device=dev)
  runner._wm.load_bundle(torch.load(ckpt / "world_model.pt", map_location=dev))
  runner.policy_learner.actor.load_state_dict(torch.load(ckpt / "actor.pt", map_location=dev))
  runner.policy_learner.actor.eval()

  u = env.unwrapped
  cmd = u.command_manager.get_term("motion")
  ends = cmd.motion.motion_ends
  starts = torch.cat([ends.new_zeros(1), ends[:-1]])
  ids = torch.arange(u.num_envs, device=u.device)
  env.reset()
  cmd.set_time_steps(ids, starts[ids])
  cmd._write_reference_state_to_sim(
    ids, cmd.body_pos_w[:, 0].clone(), cmd.body_quat_w[:, 0].clone(),
    cmd.body_lin_vel_w[:, 0].clone(), cmd.body_ang_vel_w[:, 0].clone(),
    cmd.joint_pos.clone(), cmd.joint_vel.clone())
  u.sim.forward()
  cmd.update_relative_body_poses()
  runner._seed_sim_history()

  origins = u.scene.env_origins.cpu().numpy()
  lengths = (ends - starts - 1).cpu().numpy()
  mot = cmd.motion
  sim_q = [[] for _ in range(u.num_envs)]
  ref_q = [[] for _ in range(u.num_envs)]
  failed = [False] * u.num_envs

  def record(t):
    q = u.sim.data.qpos.cpu().numpy()
    for i in range(u.num_envs):
      if t > lengths[i] or failed[i]:
        continue
      qi = q[i].copy()
      qi[:3] -= origins[i]
      sim_q[i].append(qi)
      f = int(starts[i]) + t
      ref_q[i].append(np.concatenate([mot.root_pos_w[f].cpu().numpy(), mot.root_quat_w[f].cpu().numpy(),
                                      mot.joint_pos[f].cpu().numpy()]))

  record(0)
  for t in range(1, int(lengths.max()) + 1):
    runner.step()
    tm = u.termination_manager
    bad = (tm.get_term("anchor_pos") | tm.get_term("anchor_ori")).cpu().numpy()
    for i in range(u.num_envs):
      if t <= lengths[i] and bad[i]:
        failed[i] = True
    record(t)
  names = list(mot.motion_names)
  mj_model = u.sim.mj_model
  env.close()
  return mj_model, names, sim_q, ref_q, failed


def render(model, sim_q, ref_q, title_rgba=None, w=640, h=480):
  model.vis.global_.offwidth = max(model.vis.global_.offwidth, w)
  model.vis.global_.offheight = max(model.vis.global_.offheight, h)
  r = mujoco.Renderer(model, h, w)
  d, dref = mujoco.MjData(model), mujoco.MjData(model)
  opt = mujoco.MjvOption()
  pert = mujoco.MjvPerturb()
  cam = mujoco.MjvCamera()
  cam.type = mujoco.mjtCamera.mjCAMERA_FREE
  cam.distance, cam.azimuth, cam.elevation = 2.4, 135.0, -18.0
  frames = []
  for qs, qr in zip(sim_q, ref_q):
    d.qpos[:] = qs
    dref.qpos[:] = qr
    mujoco.mj_forward(model, d)
    mujoco.mj_forward(model, dref)
    cam.lookat[:] = [qs[0], qs[1], 0.35]
    r.update_scene(d, camera=cam, scene_option=opt)
    n0 = r.scene.ngeom
    mujoco.mjv_addGeoms(model, dref, opt, pert, mujoco.mjtCatBit.mjCAT_DYNAMIC, r.scene)
    for g in range(n0, r.scene.ngeom):
      r.scene.geoms[g].rgba[:] = (0.2, 0.9, 0.3, 0.35)
    frames.append(r.render().copy())
  r.close()
  return frames


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--ckpt-dir", type=Path, required=True)
  ap.add_argument("--motion-file", default=k1_task.DEFAULT_MOTION)
  ap.add_argument("--out-dir", type=Path, required=True)
  ap.add_argument("--device", default="cuda:0")
  args = ap.parse_args()
  args.out_dir.mkdir(parents=True, exist_ok=True)

  model, names, sim_q, ref_q, failed = rollout(args.ckpt_dir, args.motion_file, args.device)
  per_clip = []
  for i, name in enumerate(names):
    frames = render(model, sim_q[i], ref_q[i])
    imageio.mimwrite(args.out_dir / f"{name}.mp4", frames, fps=50, macro_block_size=1)
    print(f"{name}: {len(frames)} frames, failed={failed[i]}")
    per_clip.append(frames)

  # 2x3 grid at half resolution; shorter clips hold their last frame.
  T = max(len(f) for f in per_clip)
  cols = 3
  rows = math.ceil(len(per_clip) / cols)
  grid = []
  for t in range(T):
    tiles = [f[min(t, len(f) - 1)][::2, ::2] for f in per_clip]
    while len(tiles) < rows * cols:
      tiles.append(np.zeros_like(tiles[0]))
    grid.append(np.vstack([np.hstack(tiles[r * cols:(r + 1) * cols]) for r in range(rows)]))
  imageio.mimwrite(args.out_dir / "grid_all_clips.mp4", grid, fps=50, macro_block_size=1)
  print("wrote", args.out_dir)


if __name__ == "__main__":
  main()
