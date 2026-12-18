"""MDP terms for the reference-free K1 get-up task.

Ported from 66Leslie/booster-mjlab (``mjlab_playground/tasks/getup/mdp``, Apache-2.0),
itself adapted from MuJoCo Playground (Zakka et al., 2025, arXiv:2502.08844).
Logic is unchanged; the four upstream modules are merged into one file.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from mjlab.entity import Entity
from mjlab.envs.mdp import *  # noqa: F401, F403
from mjlab.envs.mdp.actions.actions import (
  RelativeJointPositionAction,
  RelativeJointPositionActionCfg,
)
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.velocity.mdp.rewards import self_collision_cost  # noqa: F401
from mjlab.utils.lab_api.math import sample_uniform
from mjlab.utils.lab_api.string import resolve_matching_names_values

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


##
# Actions.
##

@dataclass(kw_only=True)
class SettleRelativeJointPositionActionCfg(RelativeJointPositionActionCfg):
  """RelativeJointPositionActionCfg that disables actions for the first N steps.

  Since the robot is dropped from a height in a random configuration, actions are
  suppressed until ``settle_steps`` env steps have passed, allowing the robot to land
  and settle before the policy takes over.
  """

  settle_steps: int = 0
  """Number of env steps after reset during which the policy action is ignored and the
  robot holds its current position. Set to 0 to disable."""

  def build(self, env: ManagerBasedRlEnv) -> SettleRelativeJointPositionAction:
    return SettleRelativeJointPositionAction(self, env)


class SettleRelativeJointPositionAction(RelativeJointPositionAction):
  """RelativeJointPositionAction that disables actions for the first N steps."""

  def __init__(
    self,
    cfg: SettleRelativeJointPositionActionCfg,
    env: ManagerBasedRlEnv,
  ):
    super().__init__(cfg=cfg, env=env)
    self._settle_steps = cfg.settle_steps

  def apply_actions(self) -> None:
    current_pos = self._entity.data.joint_pos[:, self._target_ids]
    encoder_bias = self._entity.data.encoder_bias[:, self._target_ids]
    target = current_pos + self._raw_actions * self._scale - encoder_bias
    if self._settle_steps > 0:
      in_window = self._env.episode_length_buf < self._settle_steps
      was_fallen = self._env.extras.get("settle_mask", in_window)
      settling = (in_window & was_fallen).unsqueeze(-1)
      target = torch.where(settling, current_pos - encoder_bias, target)
    self._entity.set_joint_position_target(target, joint_ids=self._target_ids)


##
# Events.
##

def reset_fallen_or_standing(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  fall_probability: float = 0.6,
  fall_height: float = 0.5,
  velocity_range: float = 0.5,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> None:
  """Reset robots to either a random fallen configuration or standing.

  With ``fall_probability``, the robot is placed at ``fall_height`` with a random
  orientation, random joint positions across the full joint range, and random root
  velocities. Otherwise it starts in the default standing pose.

  Args:
    env: The environment.
    env_ids: Environment IDs to reset. If None, resets all environments.
    fall_probability: Probability of starting in a fallen configuration.
    fall_height: Height (m) to place the robot when fallen.
    velocity_range: Root velocity sampled uniformly in [-range, range].
    asset_cfg: Asset configuration.
  """
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.int)

  n = len(env_ids)
  asset: Entity = env.scene[asset_cfg.name]

  default_root_state = asset.data.default_root_state
  assert default_root_state is not None
  default_joint_pos = asset.data.default_joint_pos
  assert default_joint_pos is not None
  default_joint_vel = asset.data.default_joint_vel
  assert default_joint_vel is not None
  soft_joint_pos_limits = asset.data.soft_joint_pos_limits
  assert soft_joint_pos_limits is not None

  # Sample fall mask and store it so the action term can skip settle for standing envs.
  fall_mask = torch.rand(n, device=env.device) < fall_probability
  if "settle_mask" not in env.extras:
    env.extras["settle_mask"] = torch.zeros(
      env.num_envs, device=env.device, dtype=torch.bool
    )
  env.extras["settle_mask"][env_ids] = fall_mask

  # Root state.
  root_states = default_root_state[env_ids].clone()

  # Fallen: random quaternion, fixed height, random velocities.
  random_quat = torch.randn(n, 4, device=env.device)
  random_quat = F.normalize(random_quat, dim=-1)

  fallen_positions = env.scene.env_origins[env_ids].clone()
  fallen_positions[:, 2] += fall_height

  fallen_velocities = sample_uniform(
    -velocity_range, velocity_range, (n, 6), env.device
  )

  # Standing: default state offset to env origin with a small z bump to avoid ground
  # penetration.
  standing_positions = root_states[:, 0:3] + env.scene.env_origins[env_ids]
  standing_positions[:, 2] += 0.02

  mask = fall_mask.unsqueeze(-1)
  positions = torch.where(mask, fallen_positions, standing_positions)
  orientations = torch.where(mask, random_quat, root_states[:, 3:7])
  velocities = torch.where(mask, fallen_velocities, root_states[:, 7:13])

  asset.write_root_link_pose_to_sim(
    torch.cat([positions, orientations], dim=-1), env_ids=env_ids
  )
  asset.write_root_link_velocity_to_sim(velocities, env_ids=env_ids)

  # Joint state.
  # MJLab stores invariant limits once, while per-world variants may expose
  # one row per environment. Support both layouts.
  joint_limits = (
    soft_joint_pos_limits.expand(n, -1, -1)
    if soft_joint_pos_limits.shape[0] == 1
    else soft_joint_pos_limits[env_ids]
  )
  random_joint_pos = sample_uniform(
    joint_limits[..., 0], joint_limits[..., 1], joint_limits[..., 0].shape, env.device
  )

  joint_pos = torch.where(mask, random_joint_pos, default_joint_pos[env_ids].clone())
  joint_vel = torch.where(
    mask,
    sample_uniform(-velocity_range, velocity_range, joint_pos.shape, env.device),
    default_joint_vel[env_ids].clone(),
  )

  asset.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids)


##
# Rewards.
##

# Projected gravity in body frame when upright.
_UP_VEC = torch.tensor([0.0, 0.0, -1.0])


def orientation_reward(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Reward for upright orientation."""
  asset: Entity = env.scene[asset_cfg.name]
  gravity = asset.data.projected_gravity_b
  up = _UP_VEC.to(gravity.device)
  error = torch.sum(torch.square(up - gravity), dim=-1)
  return torch.exp(-2.0 * error)


def height_reward(
  env: ManagerBasedRlEnv,
  desired_height: float,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Reward for raising a body to the desired height."""
  asset: Entity = env.scene[asset_cfg.name]
  height = asset.data.body_link_pos_w[:, asset_cfg.body_ids, 2].squeeze(-1)
  clamped = torch.clamp(height, max=desired_height)
  return (torch.exp(clamped) - 1.0) / (math.exp(desired_height) - 1.0)


def _is_upright(asset: Entity, orientation_threshold: float) -> torch.Tensor:
  gravity = asset.data.projected_gravity_b
  up = _UP_VEC.to(gravity.device)
  error = torch.sum(torch.square(up - gravity), dim=-1)
  return (error < orientation_threshold).float()


def _is_at_desired_height(
  asset: Entity, desired_height: float, height_tolerance: float
) -> torch.Tensor:
  height = asset.data.root_link_pos_w[:, 2]
  clamped = torch.clamp(height, max=desired_height)
  error = desired_height - clamped
  return (error < height_tolerance).float()


class gated_posture_reward:
  """Reward for returning to default pose, gated on being upright."""

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    asset: Entity = env.scene[cfg.params["asset_cfg"].name]
    default_joint_pos = asset.data.default_joint_pos
    assert default_joint_pos is not None
    self.default_joint_pos = default_joint_pos

    _, joint_names = asset.find_joints(
      cfg.params["asset_cfg"].joint_names,
    )

    _, _, std = resolve_matching_names_values(
      data=cfg.params["std"],
      list_of_strings=joint_names,
    )
    self.std = torch.tensor(std, device=env.device, dtype=torch.float32)

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    std: dict[str, float],
    orientation_threshold: float = 0.01,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  ) -> torch.Tensor:
    del std  # Resolved in __init__.
    asset: Entity = env.scene[asset_cfg.name]
    gate = _is_upright(asset, orientation_threshold)
    current_joint_pos = asset.data.joint_pos[:, asset_cfg.joint_ids]
    desired_joint_pos = self.default_joint_pos[:, asset_cfg.joint_ids]
    error_squared = torch.square(current_joint_pos - desired_joint_pos)
    return gate * torch.exp(-torch.mean(error_squared / (self.std**2), dim=1))


class getup_success:
  """Binary success metric: 1 once the robot has stood up, 0 otherwise."""

  def __init__(self, cfg: MetricsTermCfg, env: ManagerBasedRlEnv):
    self._stood_up = torch.zeros(env.num_envs, device=env.device)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    if env_ids is None:
      self._stood_up[:] = 0.0
    else:
      self._stood_up[env_ids] = 0.0

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    desired_height: float = 0.275,
    height_tolerance: float = 0.02,
    orientation_threshold: float = 0.05,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  ) -> torch.Tensor:
    asset: Entity = env.scene[asset_cfg.name]
    standing = _is_upright(asset, orientation_threshold) * _is_at_desired_height(
      asset, desired_height, height_tolerance
    )
    self._stood_up = torch.maximum(self._stood_up, standing)
    return self._stood_up


##
# Terminations.
##

def energy_termination(
  env: ManagerBasedRlEnv,
  threshold: float = float("inf"),
  settle_steps: int = 0,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Terminate when mechanical power exceeds threshold.

  Power = sum(|actuator_force * joint_vel|). Skips the first settle_steps steps so
  drop/settle dynamics don't trigger early termination.
  """
  asset: Entity = env.scene[asset_cfg.name]
  power = torch.sum(
    torch.abs(
      asset.data.actuator_force[:, asset_cfg.actuator_ids]
      * asset.data.joint_vel[:, asset_cfg.joint_ids]
    ),
    dim=-1,
  )
  past_settle = env.episode_length_buf > settle_steps
  return past_settle & (power > threshold)


##
# v2 ("slow") additions: HoST-style action-bound curriculum and deployability costs.
##


class action_bound_curriculum:
  """Adaptive action-scale curriculum (HoST, arXiv:2502.08378, "action rescaler").

  The getup action is a per-step joint delta, so its scale bounds joint speed and,
  through the PD loop, torque. Only episodes that started fallen are counted. Every
  ``window`` such episodes: success rate >= ``up_rate`` shrinks the scale by ``delta``,
  < ``down_rate`` loosens it by ``delta``; clamped to [``min_scale``, ``max_scale``].
  Success = trunk upright and at height when the episode ends.
  """

  def __init__(self, cfg, env: ManagerBasedRlEnv):
    p = cfg.params
    self._term = env.action_manager.get_term(p["action_name"])
    self._scale = float(p["max_scale"])
    self._term._scale = self._scale
    self._n = 0
    self._ok = 0

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    env_ids,
    action_name: str,
    max_scale: float,
    min_scale: float,
    delta: float,
    window: int = 1024,
    up_rate: float = 0.8,
    down_rate: float = 0.5,
    desired_height: float = 0.544,
    height_tolerance: float = 0.03,
    orientation_threshold: float = 0.1,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  ):
    if isinstance(env_ids, slice):
      env_ids = torch.arange(env.num_envs, device=env.device)[env_ids]
    asset: Entity = env.scene[asset_cfg.name]
    fallen = env.extras.get("settle_mask")
    ended = env.episode_length_buf[env_ids] > 0
    if fallen is not None and len(env_ids) > 0:
      sel = env_ids[fallen[env_ids] & ended]
      if len(sel) > 0:
        ok = _is_upright(asset, orientation_threshold)[sel] * _is_at_desired_height(
          asset, desired_height, height_tolerance
        )[sel]
        self._n += len(sel)
        self._ok += int(ok.sum().item())
    if self._n >= window:
      rate = self._ok / self._n
      if rate >= up_rate:
        self._scale = max(min_scale, self._scale - delta)
      elif rate < down_rate:
        self._scale = min(max_scale, self._scale + delta)
      self._term._scale = self._scale
      self._n = self._ok = 0
    return {"action_scale": torch.tensor(self._scale)}


def body_ground_contact_cost(
  env: ManagerBasedRlEnv, sensor_name: str, settle_steps: int = 0
) -> torch.Tensor:
  """1 while the sensor's bodies touch the ground (ignored during the drop/settle)."""
  sensor = env.scene[sensor_name]
  found = sensor.data.found.reshape(env.num_envs, -1).float().amax(dim=-1)
  return found * (env.episode_length_buf > settle_steps).float()


def trunk_rise_speed_cost(
  env: ManagerBasedRlEnv,
  max_speed: float = 0.8,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Squared excess of the root's upward speed over ``max_speed`` (m/s)."""
  asset: Entity = env.scene[asset_cfg.name]
  return torch.square(torch.relu(asset.data.root_link_lin_vel_w[:, 2] - max_speed))


class torque_ratio_cost:
  """Mean over actuators of (|torque| / effort limit)^2."""

  def __init__(self, cfg, env: ManagerBasedRlEnv):
    from ..k1.constants import ACTUATOR_GROUPS, TORQUE_SCALE
    import re

    asset: Entity = env.scene[cfg.params.get("asset_cfg", _DEFAULT_ASSET_CFG).name]
    names = asset.actuator_names
    lim = torch.ones(len(names), device=env.device)
    for patterns, effort, *_ in ACTUATOR_GROUPS:
      for i, n in enumerate(names):
        if any(re.fullmatch(p, n) for p in patterns):
          lim[i] = effort * TORQUE_SCALE
    self._lim = lim

  def __call__(
    self, env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
  ) -> torch.Tensor:
    asset: Entity = env.scene[asset_cfg.name]
    return torch.mean(torch.square(asset.data.actuator_force / self._lim), dim=-1)
