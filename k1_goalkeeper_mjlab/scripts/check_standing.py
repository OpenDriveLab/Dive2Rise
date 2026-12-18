#!/usr/bin/env python3
"""Standing sanity check: zero action must hold the ready pose.

A random policy falls over, so "it trains" proves nothing about the actuator gains, the
ready pose, or the spawn height. This script applies the default (zero) action to a FREE robot
(the task's idle hold, which pins the robot in the ready pose before the shot, is switched off)
and reports whether the PD alone holds the ready pose through a short settling window. A PD-only
humanoid drifts over seconds (the full-run numbers show that); balancing is the policy's job.

    python scripts/check_standing.py
    python scripts/check_standing.py --steps 200 --envs 8
"""

from __future__ import annotations

import argparse
import sys

import torch


def main(argv: list[str] | None = None) -> int:
  parser = argparse.ArgumentParser(description="Zero-action standing check.")
  parser.add_argument("--steps", type=int, default=150, help="Policy steps (50 Hz).")
  parser.add_argument("--envs", type=int, default=4, help="Number of parallel environments.")
  args = parser.parse_args(argv)

  import k1_goalkeeper_mjlab  # noqa: F401  (registers the task)
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.tasks.registry import load_env_cfg

  from k1_goalkeeper_mjlab.mdp import entity_access as ea

  from k1_goalkeeper_mjlab.k1.env_cfg import without_amp

  cfg = without_amp(load_env_cfg(k1_goalkeeper_mjlab.SAVE_TASK_ID, play=False))
  cfg.scene.num_envs = args.envs
  shot = cfg.commands["shot"]
  shot.launch_delay_prob = 0.0      # no idle phase ...
  shot.launch_hold_robot = False    # ... and never pin the robot: test the free PD stance
  device = "cuda:0" if torch.cuda.is_available() else "cpu"
  cfg.sim.device = device
  env = ManagerBasedRlEnv(cfg, device=device)
  env.reset()

  robot = env.scene["robot"]
  command = env.command_manager.get_term("shot")
  actions = torch.zeros(args.envs, 22, device=device)

  start_height = command.anchor_height().clone()
  print(f"device={device}  envs={args.envs}  steps={args.steps}")
  print(f"spawn trunk height: {start_height.mean().item():.3f} m")

  # The pass criterion is the settling window: a PD-only humanoid drifts over seconds
  # without balance feedback, so long-horizon standing is the policy's job, not the rig's.
  settle_steps = 25
  settle_height = start_height.clone()
  settle_tilt = torch.zeros_like(start_height)
  min_height = start_height.clone()
  max_tilt = torch.zeros_like(start_height)
  first_termination = None
  for step in range(args.steps):
    _, _, terminated, _, _ = env.step(actions)
    height = command.anchor_height()
    tilt = command.anchor_tilt()
    min_height = torch.minimum(min_height, height)
    max_tilt = torch.maximum(max_tilt, tilt)
    if step < settle_steps:
      settle_height = torch.minimum(settle_height, height)
      settle_tilt = torch.maximum(settle_tilt, tilt)
    if first_termination is None and bool(terminated.any()):
      first_termination = (step, int(terminated.sum().item()))

  final_height = command.anchor_height()
  print(f"trunk height: min {min_height.mean().item():.3f}  final {final_height.mean().item():.3f} m")
  print(f"max tilt (0 = upright, 1 = horizontal): {max_tilt.mean().item():.3f}")
  if first_termination is not None:
    print(f"first termination at step {first_termination[0]} ({first_termination[1]} envs)")
  else:
    print("no termination")

  settle_drop = (start_height - settle_height).clamp(min=0.0).mean().item()
  settle_tilt_value = settle_tilt.mean().item()
  long_drop = (start_height - min_height).clamp(min=0.0).mean().item()
  print()
  print(
    f"settling window ({settle_steps} steps): sag {settle_drop * 100:.1f} cm, "
    f"tilt {settle_tilt_value:.3f}"
  )
  print(f"full run: sag {long_drop * 100:.1f} cm, tilt {max_tilt.mean().item():.3f}")
  ok = settle_drop < 0.03 and settle_tilt_value < 0.15
  if ok:
    print("STANDING OK: the ready pose is held through the settling window")
    return 0
  print("STANDING FAILED: the rig sags immediately")
  print("  -> check actuator stiffness/damping (k1/constants.py) or the spawn height")
  return 1


if __name__ == "__main__":
  sys.exit(main())
