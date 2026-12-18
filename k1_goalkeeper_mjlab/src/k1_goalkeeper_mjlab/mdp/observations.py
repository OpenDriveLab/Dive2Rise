"""Observation terms for the K1 jump-save task (78-D, no history stack)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from . import entity_access as ea

if TYPE_CHECKING:
  from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv

  from .commands import JumpSaveCommand


def _cmd(env: "ManagerBasedRlEnv", command_name: str) -> "JumpSaveCommand":
  return env.command_manager.get_term(command_name)


def base_ang_vel_b(env: "ManagerBasedRlEnv", command_name: str) -> torch.Tensor:
  command = _cmd(env, command_name)
  return ea.quat_apply_inverse(
    command.anchor_quat_w(), ea.body_ang_vel_w(command.robot, [command.trunk_id])[:, 0]
  )


def projected_gravity_b(env: "ManagerBasedRlEnv", command_name: str) -> torch.Tensor:
  command = _cmd(env, command_name)
  gravity = torch.tensor([0.0, 0.0, -1.0], device=env.device)
  return ea.projected_gravity_b(command.anchor_quat_w(), gravity)


def ball_pos_b(env: "ManagerBasedRlEnv", command_name: str) -> torch.Tensor:
  return _cmd(env, command_name).ball_pos_b()


def ball_vel_b(env: "ManagerBasedRlEnv", command_name: str) -> torch.Tensor:
  return _cmd(env, command_name).ball_vel_b()


def kf_intercept_yzt(env: "ManagerBasedRlEnv", command_name: str) -> torch.Tensor:
  """Trunk-frame predicted save-plane point and arrival time ``[y*, z*, t*]``."""

  return _cmd(env, command_name).kf_intercept_b()


def kf_sigma_yzt(env: "ManagerBasedRlEnv", command_name: str) -> torch.Tensor:
  """Normalised 1-sigma of the prediction: ``[sigma_y/0.3, sigma_z/0.3, sigma_t/0.2]``."""

  sigma = _cmd(env, command_name).kf_sigma_yzt()
  scale = torch.tensor([0.3, 0.3, 0.2], device=sigma.device, dtype=sigma.dtype)
  return sigma / scale

