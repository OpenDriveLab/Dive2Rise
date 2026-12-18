"""Episode metrics for the jump-save task.

mjlab logs custom metrics through ``env_cfg.metrics`` (``MetricsTermCfg``) with an explicit
reduction, not through ``CommandTerm.metrics``. These functions expose the command's jump
diagnostics under that mechanism so ``smoke_check.py`` can judge a run.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
  from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv

  from .commands import JumpSaveCommand


def _cmd(env: "ManagerBasedRlEnv", command_name: str) -> "JumpSaveCommand":
  return env.command_manager.get_term(command_name)


def root_gain_m(env: "ManagerBasedRlEnv", command_name: str) -> torch.Tensor:
  """Peak trunk rise above the reset height this step (use reduce="max")."""

  return _cmd(env, command_name).root_height_gain


def airborne_steps(env: "ManagerBasedRlEnv", command_name: str) -> torch.Tensor:
  return _cmd(env, command_name).airborne_steps.to(torch.float32)


def airborne_at_save(env: "ManagerBasedRlEnv", command_name: str) -> torch.Tensor:
  return _cmd(env, command_name).airborne_at_save.to(torch.float32)


def hand_span_m(env: "ManagerBasedRlEnv", command_name: str) -> torch.Tensor:
  return _cmd(env, command_name).hand_span


def impact_knee_pitch(env: "ManagerBasedRlEnv", command_name: str) -> torch.Tensor:
  command = _cmd(env, command_name)
  return torch.where(
    command.impact_latched,
    command.impact_knee_pitch,
    torch.zeros_like(command.impact_knee_pitch),
  )


def impact_speed_mps(env: "ManagerBasedRlEnv", command_name: str) -> torch.Tensor:
  return torch.abs(_cmd(env, command_name).impact_vz)


def peak_support_force_n(env: "ManagerBasedRlEnv", command_name: str) -> torch.Tensor:
  return _cmd(env, command_name).peak_support_force


def success(env: "ManagerBasedRlEnv", command_name: str) -> torch.Tensor:
  return _cmd(env, command_name).success_flag.to(torch.float32)


def band_top_m(env: "ManagerBasedRlEnv", command_name: str) -> torch.Tensor:
  command = _cmd(env, command_name)
  return torch.full((env.num_envs,), float(command.band_top), device=env.device)


def jump_lead_time_s(env: "ManagerBasedRlEnv", command_name: str) -> torch.Tensor:
  """Predicted contact time when the trunk first rose 3 cm (seconds of lead)."""

  return _cmd(env, command_name).jump_lead_time


def curriculum_rate_left(env: "ManagerBasedRlEnv", command_name: str) -> torch.Tensor:
  """Save rate of the left side inside the current curriculum window."""

  return _cmd(env, command_name).window_success_rate()[0].expand(env.num_envs)


def curriculum_rate_right(env: "ManagerBasedRlEnv", command_name: str) -> torch.Tensor:
  """Save rate of the right side inside the current curriculum window."""

  return _cmd(env, command_name).window_success_rate()[1].expand(env.num_envs)


def kf_intercept_error(env: "ManagerBasedRlEnv", command_name: str) -> torch.Tensor:
  """Distance between the KF prediction and the true save-plane target, in the trunk frame."""

  command = _cmd(env, command_name)
  # Both sides in the launch frame: converting the prediction into the trunk frame while
  # the commanded target still goes through the legacy (forward-rotation) helper is a
  # frame mismatch worth ~2 theta once the robot tilts.
  predicted = command.kf_plane_anchor[:, 1:3]
  target = (command.target_pos_w - env.scene.env_origins)[:, 1:3]
  return torch.linalg.vector_norm(predicted - target, dim=-1)


def kf_intercept_error_at_decision(
  env: "ManagerBasedRlEnv", command_name: str
) -> torch.Tensor:
  """Prediction error latched when the true t* first drops under 0.2 s (metres)."""

  return _cmd(env, command_name).kf_err_decision


# ---------------------------------------------------------------------------- smoothness
# Per-step values; with reduce="mean" they are episode means over all steps.


def joint_vel_sq(env: "ManagerBasedRlEnv", command_name: str) -> torch.Tensor:
  """sum(qd^2) over all joints (rad^2/s^2)."""

  return torch.sum(torch.square(_cmd(env, command_name).robot.data.joint_vel), dim=-1)


def idle_joint_vel_sq(env: "ManagerBasedRlEnv", command_name: str) -> torch.Tensor:
  """sum(qd^2) while waiting for the shot (0 on other steps)."""

  command = _cmd(env, command_name)
  cost = torch.sum(torch.square(command.robot.data.joint_vel), dim=-1)
  return cost * (~command.launched).to(torch.float32)


def action_rate_sq(env: "ManagerBasedRlEnv", command_name: str) -> torch.Tensor:
  del command_name
  am = env.action_manager
  return torch.sum(torch.square(am.action - am.prev_action), dim=-1)


def mech_power_w(env: "ManagerBasedRlEnv", command_name: str) -> torch.Tensor:
  data = _cmd(env, command_name).robot.data
  return torch.sum(torch.clamp(data.qfrc_actuator * data.joint_vel, min=0.0), dim=-1)


def excess_lateral_m(env: "ManagerBasedRlEnv", command_name: str) -> torch.Tensor:
  """Trunk travel at the save beyond the shot's need (reach 0.50 m), reduce="last"."""

  command = _cmd(env, command_name)
  return torch.clamp(command.lateral_at_save - command.lateral_need(0.50), min=0.0)
