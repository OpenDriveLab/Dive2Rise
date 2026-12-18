"""Deterministic per-clip evaluation of an official-SuperMimic K1 checkpoint (no W&B).

Official play.py needs an online W&B run; this builds the official SuperMimicRunner on the
play env cfg, loads world_model.pt + actor.pt from a local dir and drives it with the
runner's own ``step()`` (same obs/actor path as training collection).

Every env starts at frame 0 of clip ``env_id % n_clips`` with no pose noise and is followed
for exactly its clip's length. failed = an anchor_pos / anchor_ori termination (official
termination set; thresholds 0.25 m z / 0.8) before the clip end. Also reported: tracking
errors over alive steps, ee-z violation rate (the extra ee_body_pos termination of the
port env, 0.25 m, not active here), final Trunk-height error.

  python supermimic_k1/eval_official.py --ckpt-dir supermimic_k1/checkpoints/bones6_official_55k [--num-envs 600]
  python supermimic_k1/eval_official.py --ckpt-dir <walk run dir> \
      --motion-file "supermimic_k1/motions/lafan_walk/*.npz"
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import k1_task  # noqa: E402,F401
from mjlab.tasks.registry import load_env_cfg  # noqa: E402

from supermimic.runners.supermimic_runner import SuperMimicRunner, SuperMimicRunnerCfg  # noqa: E402
from supermimic.scripts.train_utils import create_env  # noqa: E402

TASK = "SuperMimic-GenCoord-K1"
ERR = ("error_joint_pos", "error_anchor_pos", "error_anchor_rot", "error_body_pos", "error_body_rot")
EE = ("left_foot_link", "right_foot_link", "left_hand_link", "right_hand_link")


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--ckpt-dir", type=Path, required=True)
  ap.add_argument("--num-envs", type=int, default=600)
  ap.add_argument("--motion-file", default=k1_task.DEFAULT_MOTION)
  ap.add_argument("--out", type=Path, default=None)
  ap.add_argument("--device", default="cuda:0")
  args = ap.parse_args()
  dev = args.device
  torch.manual_seed(0)

  cfg = load_env_cfg(TASK, play=True)
  cfg.commands["motion"].motion_file = args.motion_file
  env = create_env(cfg, args.num_envs, dev)
  runner = SuperMimicRunner(env=env, cfg=SuperMimicRunnerCfg(sampling_mode="start"),
                            task_id=TASK, registry_name=None, device=dev)
  runner._wm.load_bundle(torch.load(args.ckpt_dir / "world_model.pt", map_location=dev))
  runner.policy_learner.actor.load_state_dict(torch.load(args.ckpt_dir / "actor.pt", map_location=dev))
  runner.policy_learner.actor.eval()

  u = env.unwrapped
  cmd = u.command_manager.get_term("motion")
  robot = u.scene["robot"]
  ends = cmd.motion.motion_ends
  starts = torch.cat([ends.new_zeros(1), ends[:-1]])
  names = cmd.motion.motion_names
  n = u.num_envs
  ids = torch.arange(n, device=u.device)
  clip = ids % len(starts)

  env.reset()
  # Pin every env to the first frame of its clip (play cfg: no pose/vel/joint noise).
  cmd.set_time_steps(ids, starts[clip])
  cmd._write_reference_state_to_sim(
    ids, cmd.body_pos_w[:, 0].clone(), cmd.body_quat_w[:, 0].clone(),
    cmd.body_lin_vel_w[:, 0].clone(), cmd.body_ang_vel_w[:, 0].clone(),
    cmd.joint_pos.clone(), cmd.joint_vel.clone())
  u.sim.forward()
  cmd.update_relative_body_poses()
  u.obs_buf = u.observation_manager.compute()
  runner._seed_sim_history()

  steps_left = (ends[clip] - starts[clip] - 1).clone()
  alive = torch.ones(n, dtype=torch.bool, device=u.device)
  active = torch.ones(n, dtype=torch.bool, device=u.device)
  ee_idx = [cmd.cfg.body_names.index(b) for b in EE]
  ee_viol = torch.zeros(n, dtype=torch.bool, device=u.device)
  err_sum = {k: torch.zeros(n, device=u.device) for k in ERR}
  cnt = torch.zeros(n, device=u.device)
  final_h = torch.full((n,), float("nan"), device=u.device)
  anchor = robot.body_names.index("Trunk")

  for _ in range(int(steps_left.max())):
    runner.step()
    tm = u.termination_manager
    m = active & alive
    for k in ERR:
      err_sum[k] += torch.where(m, cmd.metrics[k], 0)
    cnt += m.float()
    ee_dz = (cmd.body_pos_relative_w[:, ee_idx, 2] - cmd.robot_body_pos_w[:, ee_idx, 2]).abs()
    ee_viol |= m & (ee_dz > 0.25).any(-1)
    failed = tm.get_term("anchor_pos").bool() | tm.get_term("anchor_ori").bool()
    alive &= ~(active & failed)
    steps_left -= active.long()
    done_now = active & (steps_left <= 0)
    # Height error at the last tracked frame (before the env wraps to a new clip).
    final_h = torch.where(done_now, (robot.data.body_link_pos_w[:, anchor, 2] - cmd.anchor_pos_w[:, 2]).abs(), final_h)
    active &= ~done_now

  res = {"ckpt": str(args.ckpt_dir), "n": n, "clips": {}}
  for c, name in enumerate(names):
    s = clip == c
    res["clips"][name] = {
      "failed": round(float((~alive[s]).float().mean()), 4),
      "ee_viol": round(float(ee_viol[s].float().mean()), 4),
      "final_trunk_dz": round(float(final_h[s & alive].nanmean()), 4) if (s & alive).any() else None,
      **{k: round(float((err_sum[k][s] / cnt[s].clamp(min=1)).mean()), 4) for k in ERR},
    }
  res["failed"] = round(float((~alive).float().mean()), 4)
  res["ee_viol"] = round(float(ee_viol.float().mean()), 4)
  for k in ERR:
    res[k] = round(float((err_sum[k] / cnt.clamp(min=1)).mean()), 4)
  print(json.dumps(res, indent=1))
  if args.out:
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=1))
  env.close()


if __name__ == "__main__":
  main()
