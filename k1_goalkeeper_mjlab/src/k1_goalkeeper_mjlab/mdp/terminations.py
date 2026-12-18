"""Termination terms for the K1 jump-save task."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from . import entity_access as ea

if TYPE_CHECKING:
  from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv
  from mjlab.managers.scene_entity_config import SceneEntityCfg

  from .commands import JumpSaveCommand


def _cmd(env: "ManagerBasedRlEnv", command_name: str) -> "JumpSaveCommand":
  return env.command_manager.get_term(command_name)


def ball_passed(
  env: "ManagerBasedRlEnv", command_name: str, x_threshold: float = -0.25
) -> torch.Tensor:
  """Terminate once the ball is clearly behind the goal line."""

  return _cmd(env, command_name).ball_local_x() < float(x_threshold)


def post_save_done(
  env: "ManagerBasedRlEnv", command_name: str, hold_steps: int = 45
) -> torch.Tensor:
  """End the episode a fixed number of steps after the save resolves.

  The jump-height reward is paid retroactively inside a post-save window, so the episode
  must outlive the landing. Terminating on ``ball_passed`` alone would cut that window and
  silently zero the jump reward on well-executed saves.
  """

  command = _cmd(env, command_name)
  return (command.save_step >= 0) & (command.save_window() >= int(hold_steps))


def bad_orientation(
  env: "ManagerBasedRlEnv",
  command_name: str,
  threshold: float = 0.85,
  allow_after_shot: bool = True,
) -> torch.Tensor:
  """Terminate on a fallen trunk, optionally only before the shot resolves."""

  command = _cmd(env, command_name)
  bad = command.anchor_tilt() > float(threshold)
  if allow_after_shot:
    bad = bad & (~command.after_shot())
  return bad


def robot_too_low(
  env: "ManagerBasedRlEnv", command_name: str, min_height: float = 0.32
) -> torch.Tensor:
  """Terminate when the trunk collapses below the allowed height."""

  command = _cmd(env, command_name)
  return command.anchor_height() < float(min_height)


def knee_too_low(
  env: "ManagerBasedRlEnv",
  asset_cfg: "SceneEntityCfg",
  min_height: float = 0.05,
) -> torch.Tensor:
  """Terminate when a shank nearly touches the floor (real collapse, not a crouch)."""

  from . import entity_access as ea_local

  robot = env.scene[asset_cfg.name]
  ids = ea_local.resolve_body_ids(robot, asset_cfg)
  heights = ea_local.body_pos_w(robot, ids)[:, :, 2].amin(dim=-1)
  return heights < float(min_height)
