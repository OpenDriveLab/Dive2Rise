"""Reward terms for the K1 jump-save task.

The design constraint from the Isaac experiments is preserved: the jump height reward is
*pairwise gated* by landing quality, so height can never be traded against a hard impact,
and every tight term is masked to the facing side of the shot.

Contents (weights are set in ``k1/env_cfg.py``; which variant switches a term on is in
``SmoothCfg`` / ``k1/arms.py``):

* base task        : landing_gate, jump_height, lateral_dive, jump_height_bonus,
                     hand_extension, hand_span, hand_reach, stop_ball, landing_knee_flexion,
                     landing_impact_speed, landing_force, tilt_cost, feet_slip
* smoothness (P/A) : phased_joint_vel_l2, phased_joint_acc_l2, phased_action_rate_l2,
                     phased_torque_l2, phased_power, ready_posture  (phase / need / step
                     window helpers: _phase_weight, _need_scale, step_window)
* lateral need (N) : excess_lateral
* step (round 11)  : pre_dive_shift
* hand shake (r12) : hand_acc_trunk
* ball height (r13): foot_lift_excess, low_ball_foot_reach
* AMP style        : lives in ``amp/style_reward.py`` (amp_style)
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
  from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv

  from .commands import JumpSaveCommand


def _cmd(env: "ManagerBasedRlEnv", command_name: str) -> "JumpSaveCommand":
  return env.command_manager.get_term(command_name)


def _in_window(command: "JumpSaveCommand", start: int, end: int) -> torch.Tensor:
  elapsed = command.save_window()
  return (command.save_step >= 0) & (elapsed >= int(start)) & (elapsed < int(end))


def _post_save(command: "JumpSaveCommand") -> torch.Tensor:
  return command.save_step >= 0


def _region_mask(command: "JumpSaveCommand", region_ids: tuple[int, ...] | None) -> torch.Tensor:
  """Select the active regions; ``None`` means "every sampled region"."""

  if region_ids is None:
    return torch.ones(command.num_envs, dtype=torch.bool, device=command.device)
  allowed = torch.tensor(region_ids, dtype=torch.long, device=command.device)
  return torch.isin(command.region, allowed)


def landing_gate(
  env: "ManagerBasedRlEnv",
  command_name: str,
  max_force: float,
  min_knee_pitch: float,
  knee_tolerance: float,
) -> torch.Tensor:
  """Soft gate in (0, 1]: 1 for a clean landing, collapsing when the impact is harsh."""

  if max_force <= 0.0 or knee_tolerance <= 0.0:
    raise ValueError(
      f"landing gate thresholds must be positive, got max_force={max_force}, "
      f"knee_tolerance={knee_tolerance}."
    )
  command = _cmd(env, command_name)
  force_ratio = command.peak_support_force / float(max_force)
  # 1 / (1 + r^4): ~1.0 well below the limit, 0.5 at the limit, sharply small above it.
  # exp(-r^2) was too punitive: a perfectly good 800 N landing would have scored 0.58.
  gate = 1.0 / (1.0 + force_ratio**4)
  # Judge the knee at impact; after the robot stands the ready pose is only ~0.35 rad.
  knee = torch.where(
    command.impact_latched, command.impact_knee_pitch, command.leg_knee_pitch()
  )
  knee_score = torch.sigmoid((knee - float(min_knee_pitch)) / float(knee_tolerance))
  return torch.where(command.feet_contact, gate * knee_score, gate)


def target_height(env: "ManagerBasedRlEnv", command: "JumpSaveCommand") -> torch.Tensor:
  """Shot target height (m above the env origin) at the save plane."""

  return (command.target_pos_w - env.scene.env_origins)[:, 2]


def _height_gate(env, command, height_gate) -> torch.Tensor | float:
  """0 below ``z0``, ramping to 1 at ``z1`` (ball height). None = always 1.

  Jumping only helps for balls above the robot's head; for low / mid balls a vertical jump
  is exactly the excess motion to drop.
  """

  if height_gate is None:
    return 1.0
  z0, z1 = (float(v) for v in height_gate)
  return torch.clamp((target_height(env, command) - z0) / (z1 - z0), 0.0, 1.0)


def jump_height(
  env: "ManagerBasedRlEnv",
  command_name: str,
  *,
  region_ids: tuple[int, ...] | None = None,
  min_gain: float,
  start_step: int,
  end_step: int,
  max_force: float,
  min_knee_pitch: float,
  knee_tolerance: float,
  height_gate: tuple[float, float] | None = None,
) -> torch.Tensor:
  """Peak takeoff height, paid retroactively in the post-save window and landing-gated."""

  command = _cmd(env, command_name)
  # The height reward must be conditional on the ball actually being stopped, otherwise
  # "jump high and let it through" pays 35 steps of height for a guaranteed miss.
  active = (
    _in_window(command, start_step, end_step)
    & (command.airborne_steps > 0)
    & command.success_flag
  ).to(torch.float32)
  target = torch.clamp(
    torch.as_tensor(command.target_gain, device=env.device, dtype=torch.float32),
    min=float(min_gain) + 1.0e-3,
  )
  progress = torch.clamp((command.root_height_gain - min_gain) / (target - min_gain), 0.0, 1.0)
  active = active * _height_gate(env, command, height_gate)
  gate = landing_gate(env, command_name, max_force, min_knee_pitch, knee_tolerance)
  return progress * gate * active * _region_mask(command, region_ids).to(torch.float32)


def lateral_dive(
  env: "ManagerBasedRlEnv",
  command_name: str,
  min_gain: float,
  start_step: int,
  end_step: int,
  max_force: float,
  min_knee_pitch: float,
  knee_tolerance: float,
  *,
  region_ids: tuple[int, ...] | None = None,
  need_reach: float | None = None,
) -> torch.Tensor:
  """Reward lateral trunk travel toward the shot side, paid on a successful save.

  With ``need_reach`` the target travel is per shot, ``|y_target| - need_reach``
  (capped at ``lateral_target_gain``), and shots inside the reach pay nothing: a dive
  for a ball the arm could have reached standing is exactly the excess motion to drop.

  This replaces the vertical jump height for the wide regions: a side dive does not raise
  the trunk, it throws it sideways, so ``root_height_gain`` cannot see it.
  """

  command = _cmd(env, command_name)
  active = (
    _in_window(command, start_step, end_step) & command.success_flag
  ).to(torch.float32)
  target = torch.clamp(
    torch.as_tensor(command.cfg.lateral_target_gain, device=env.device, dtype=torch.float32),
    min=float(min_gain) + 1.0e-3,
  )
  if need_reach is not None:
    need = command.lateral_need(need_reach)
    active = active * (need > float(min_gain)).to(torch.float32)
    target = torch.clamp(need, min=float(min_gain) + 1.0e-3, max=float(target))
  progress = torch.clamp((command.lateral_gain - float(min_gain)) / (target - float(min_gain)), 0.0, 1.0)
  gate = landing_gate(env, command_name, max_force, min_knee_pitch, knee_tolerance)
  return progress * gate * active * _region_mask(command, region_ids).to(torch.float32)


def jump_height_bonus(
  env: "ManagerBasedRlEnv",
  command_name: str,
  *,
  region_ids: tuple[int, ...] | None = None,
  bonus_margin: float,
  start_step: int,
  end_step: int,
  max_force: float,
  min_knee_pitch: float,
  knee_tolerance: float,
  height_gate: tuple[float, float] | None = None,
) -> torch.Tensor:
  """Extra credit above the current curriculum target, still landing-gated."""

  if bonus_margin <= 0.0:
    raise ValueError(f"bonus_margin must be positive, got {bonus_margin}.")
  command = _cmd(env, command_name)
  active = (
    _in_window(command, start_step, end_step)
    & (command.airborne_steps > 0)
    & command.success_flag
  ).to(torch.float32)
  bonus = torch.clamp((command.root_height_gain - command.target_gain) / bonus_margin, 0.0, 1.0)
  active = active * _height_gate(env, command, height_gate)
  gate = landing_gate(env, command_name, max_force, min_knee_pitch, knee_tolerance)
  return bonus * gate * active * _region_mask(command, region_ids).to(torch.float32)


def hand_extension(
  env: "ManagerBasedRlEnv",
  command_name: str,
  *,
  region_ids: tuple[int, ...] | None = None,
  elbow_scale: float,
  roll_target: float,
) -> torch.Tensor:
  """Straight elbow plus a raised shoulder on the ball side, while the shot is in flight."""

  if elbow_scale <= 0.0 or roll_target <= 0.0:
    raise ValueError("hand extension scales must be positive.")
  command = _cmd(env, command_name)
  straight = torch.exp(-torch.square(command.selected_elbow_pitch() / elbow_scale))
  roll = torch.clamp(torch.abs(command.selected_shoulder_roll()) / roll_target, 0.0, 1.0)
  airborne = 0.5 + 0.5 * command.airborne_now.to(torch.float32)
  active = command.in_flight().to(torch.float32)
  return (0.6 * straight + 0.4 * roll) * active * airborne * _region_mask(command, region_ids).to(torch.float32)


def hand_span(
  env: "ManagerBasedRlEnv",
  command_name: str,
  *,
  region_ids: tuple[int, ...] | None = None,
  span_min: float,
  span_target: float,
  far_hand_target: float,
  need_reach: float | None = None,
) -> torch.Tensor:
  """Spread the non-ball-side arm wide while the ball-side hand reaches."""

  if span_target <= span_min or far_hand_target <= 0.0:
    raise ValueError("hand span targets must satisfy span_target > span_min and far_hand_target > 0.")
  command = _cmd(env, command_name)
  span_score = torch.clamp((command.hand_span - span_min) / (span_target - span_min), 0.0, 1.0)
  far_hand = torch.abs(command.other_hand_pos_b()[:, 1])
  far_score = torch.clamp(far_hand / far_hand_target, 0.0, 1.0)
  airborne = 0.5 + 0.5 * command.airborne_now.to(torch.float32)
  active = command.in_flight().to(torch.float32)
  if need_reach is not None:
    # Only spread the far arm when the shot actually needs a dive.
    active = active * torch.clamp(command.lateral_need(need_reach) / 0.30, 0.0, 1.0)
  return (0.5 * span_score + 0.5 * far_score) * active * airborne * _region_mask(command, region_ids).to(torch.float32)


def hand_reach(
  env: "ManagerBasedRlEnv",
  command_name: str,
  *,
  region_ids: tuple[int, ...] | None = None,
  sigma: float,
) -> torch.Tensor:
  """Dense pull of the ball-side hand to the predicted save point."""

  command = _cmd(env, command_name)
  distance = command.hand_target_distance()
  active = ((command.catch_step > 0) & command.launched).to(torch.float32)
  return torch.exp(-float(sigma) * torch.square(distance)) * active * _region_mask(command, region_ids).to(torch.float32)


def stop_ball(
  env: "ManagerBasedRlEnv",
  command_name: str,
) -> torch.Tensor:
  """One-shot reward the first time the ball is deflected in front of the line."""

  command = _cmd(env, command_name)
  return command.block_now.to(torch.float32)


def landing_knee_flexion(
  env: "ManagerBasedRlEnv",
  command_name: str,
  *,
  region_ids: tuple[int, ...] | None = None,
  min_knee_pitch: float,
  start_step: int,
  end_step: int,
) -> torch.Tensor:
  """Cost a straight-leg impact, judged only on airborne saves."""

  command = _cmd(env, command_name)
  knee = torch.where(
    command.impact_latched, command.impact_knee_pitch, command.leg_knee_pitch()
  )
  deficit = torch.clamp((min_knee_pitch - knee) / min_knee_pitch, 0.0, 1.0)
  active = (
    _in_window(command, start_step, end_step)
    & command.impact_latched
    & (command.airborne_steps > 0)
    & command.feet_contact
  ).to(torch.float32)
  return deficit * active * _region_mask(command, region_ids).to(torch.float32)


def landing_impact_speed(
  env: "ManagerBasedRlEnv",
  command_name: str,
  *,
  region_ids: tuple[int, ...] | None = None,
  max_vz: float,
) -> torch.Tensor:
  """One-shot cost when the first ground contact after the save is too fast."""

  if max_vz <= 0.0:
    raise ValueError(f"max_vz must be positive, got {max_vz}.")
  command = _cmd(env, command_name)
  excess = torch.clamp((torch.abs(command.impact_vz) - max_vz) / max_vz, 0.0, 1.0)
  return excess * command.impact_now.to(torch.float32) * _region_mask(command, region_ids).to(torch.float32)


def landing_force(
  env: "ManagerBasedRlEnv",
  command_name: str,
  *,
  region_ids: tuple[int, ...] | None = None,
  max_force: float,
  start_step: int,
  end_step: int,
) -> torch.Tensor:
  """Quadratic cost above the allowed support force, inside the landing window."""

  if max_force <= 0.0:
    raise ValueError(f"max_force must be positive, got {max_force}.")
  command = _cmd(env, command_name)
  ratio = torch.clamp(command.peak_support_force / max_force - 1.0, min=0.0)
  active = _in_window(command, start_step, end_step).to(torch.float32)
  return torch.square(ratio) * active * _region_mask(command, region_ids).to(torch.float32)


def tilt_cost(
  env: "ManagerBasedRlEnv",
  command_name: str,
  *,
  region_ids: tuple[int, ...] | None = None,
) -> torch.Tensor:
  """Penalise an unstable trunk orientation before the shot resolves."""

  command = _cmd(env, command_name)
  active = ((command.catch_step > 0) & (~command.after_shot())).to(torch.float32)
  return torch.square(command.anchor_tilt()) * active * _region_mask(command, region_ids).to(torch.float32)


def feet_slip(
  env: "ManagerBasedRlEnv",
  command_name: str,
  speed_threshold: float = 0.2,
) -> torch.Tensor:
  """Penalise horizontal foot motion while the feet are loaded."""

  command = _cmd(env, command_name)
  robot = command.robot
  names = robot.body_names if hasattr(robot, "body_names") else None
  if names is None:
    return torch.zeros(env.num_envs, device=env.device)
  from . import entity_access as ea

  ids = [names.index(n) for n in ("left_foot_link", "right_foot_link") if n in names]
  if not ids:
    return torch.zeros(env.num_envs, device=env.device)
  velocities = ea.body_lin_vel_w(robot, ids)[:, :, :2]
  speed = torch.linalg.vector_norm(velocities, dim=-1)
  loaded = command.feet_contact.to(torch.float32).unsqueeze(-1)
  return (torch.clamp(speed - speed_threshold, min=0.0) * loaded).sum(dim=-1)


# ---------------------------------------------------------------------------- smoothness
#
# Phase-weighted regularisers. The save itself needs violent motion, so one global weight
# either does nothing (the old -0.008 action rate) or kills the dive. Each term takes
# ``phase_weights = (idle, pre_decision, action, post)`` and scales its per-env cost by
# the weight of the phase that env is in (see ``JumpSaveCommand.phase_masks``).


def _phase_weight(
  command: "JumpSaveCommand",
  phase_weights: tuple[float, float, float, float],
  decision_time: float,
  settle_steps: int,
  step_free: tuple[float, float] | None = None,
) -> torch.Tensor:
  masks = command.phase_masks(decision_time, settle_steps)
  w = torch.zeros(command.num_envs, device=command.device)
  for mask, value in zip(masks, phase_weights):
    w = torch.where(mask, torch.full_like(w, float(value)), w)
  if step_free is not None:
    # Step window: time left for a step and the ball out of standing reach -> the
    # "keep still before the decision" pressure is lifted so the policy may reposition.
    w = torch.where(masks[1] & step_window(command, *step_free), torch.zeros_like(w), w)
  return w


def step_window(command: "JumpSaveCommand", t_min: float, reach: float) -> torch.Tensor:
  """Ball in flight, unsaved, > ``t_min`` s to the plane and outside standing reach."""

  return (
    command.launched & (command.save_step < 0)
    & (command.prediction_time() > float(t_min))
    & (command.lateral_need(reach) > 0.0)
  )


_SUBSET_CACHE: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}


def _subset_ids(env: "ManagerBasedRlEnv", command: "JumpSaveCommand", joint_names) -> tuple:
  """(joint ids, action columns) for a regex joint subset; (slice, slice) when None."""

  if joint_names is None:
    return slice(None), slice(None)
  key = (id(env), tuple(joint_names))
  if key not in _SUBSET_CACHE:
    jids, names = command.robot.find_joints(tuple(joint_names), preserve_order=False)
    term = env.action_manager.get_term("joint_pos")
    cols = [term.target_names.index(n) for n in names]
    dev = command.device
    _SUBSET_CACHE[key] = (
      torch.tensor(jids, device=dev, dtype=torch.long),
      torch.tensor(cols, device=dev, dtype=torch.long),
    )
  return _SUBSET_CACHE[key]


def _need_scale(command: "JumpSaveCommand", need_scale) -> torch.Tensor | float:
  """Weight 1 for shots that need no lateral travel, down to ``floor`` at ``full`` metres.

  ``need_scale = (reach, full, floor)``; None means no scaling.
  """

  if need_scale is None:
    return 1.0
  reach, full, floor = (float(v) for v in need_scale)
  frac = torch.clamp(command.lateral_need(reach) / full, 0.0, 1.0)
  return 1.0 - (1.0 - floor) * frac


def phased_joint_vel_l2(
  env: "ManagerBasedRlEnv",
  command_name: str,
  phase_weights: tuple[float, float, float, float],
  decision_time: float = 0.35,
  settle_steps: int = 15,
  joint_names: tuple[str, ...] | None = None,
  step_free: tuple[float, float] | None = None,
) -> torch.Tensor:
  command = _cmd(env, command_name)
  jids, cols = _subset_ids(env, command, joint_names)
  cost = torch.sum(torch.square(command.robot.data.joint_vel[:, jids]), dim=-1)
  return cost * _phase_weight(command, phase_weights, decision_time, settle_steps, step_free)


def phased_joint_acc_l2(
  env: "ManagerBasedRlEnv",
  command_name: str,
  phase_weights: tuple[float, float, float, float],
  decision_time: float = 0.35,
  settle_steps: int = 15,
  joint_names: tuple[str, ...] | None = None,
  need_scale: tuple[float, float, float] | None = None,
  step_free: tuple[float, float] | None = None,
) -> torch.Tensor:
  command = _cmd(env, command_name)
  jids, cols = _subset_ids(env, command, joint_names)
  cost = torch.sum(torch.square(command.robot.data.joint_acc[:, jids]), dim=-1)
  cost = cost * _need_scale(command, need_scale)
  return cost * _phase_weight(command, phase_weights, decision_time, settle_steps, step_free)


def phased_action_rate_l2(
  env: "ManagerBasedRlEnv",
  command_name: str,
  phase_weights: tuple[float, float, float, float],
  decision_time: float = 0.35,
  settle_steps: int = 15,
  joint_names: tuple[str, ...] | None = None,
  need_scale: tuple[float, float, float] | None = None,
  step_free: tuple[float, float] | None = None,
) -> torch.Tensor:
  command = _cmd(env, command_name)
  jids, cols = _subset_ids(env, command, joint_names)
  am = env.action_manager
  cost = torch.sum(torch.square((am.action - am.prev_action)[:, cols]), dim=-1)
  cost = cost * _need_scale(command, need_scale)
  return cost * _phase_weight(command, phase_weights, decision_time, settle_steps, step_free)


def phased_torque_l2(
  env: "ManagerBasedRlEnv",
  command_name: str,
  phase_weights: tuple[float, float, float, float],
  decision_time: float = 0.35,
  settle_steps: int = 15,
  step_free: tuple[float, float] | None = None,
) -> torch.Tensor:
  command = _cmd(env, command_name)
  cost = torch.sum(torch.square(command.robot.data.actuator_force), dim=-1)
  return cost * _phase_weight(command, phase_weights, decision_time, settle_steps, step_free)


def phased_power(
  env: "ManagerBasedRlEnv",
  command_name: str,
  phase_weights: tuple[float, float, float, float],
  decision_time: float = 0.35,
  settle_steps: int = 15,
  step_free: tuple[float, float] | None = None,
) -> torch.Tensor:
  """Positive mechanical power sum(max(tau * qd, 0)), in watts."""

  command = _cmd(env, command_name)
  data = command.robot.data
  cost = torch.sum(torch.clamp(data.qfrc_actuator * data.joint_vel, min=0.0), dim=-1)
  return cost * _phase_weight(command, phase_weights, decision_time, settle_steps, step_free)


def ready_posture(
  env: "ManagerBasedRlEnv",
  command_name: str,
  std: float,
  phase_weights: tuple[float, float, float, float],
  decision_time: float = 0.35,
  settle_steps: int = 15,
  step_free: tuple[float, float] | None = None,
) -> torch.Tensor:
  """Positive: stay near the ready pose with a still trunk while there is nothing to do."""

  command = _cmd(env, command_name)
  data = command.robot.data
  err = torch.mean(torch.square(data.joint_pos - data.default_joint_pos), dim=-1)
  pose = torch.exp(-err / float(std) ** 2)
  return pose * _phase_weight(command, phase_weights, decision_time, settle_steps, step_free)


def excess_lateral(
  env: "ManagerBasedRlEnv",
  command_name: str,
  reach: float,
  margin: float,
) -> torch.Tensor:
  """Squared trunk travel beyond what the shot needs (``lateral_need`` + margin).

  Only before the save: after it the trunk falls/rolls sideways as part of the landing,
  which is the landing terms' business, not excess reaching.
  """

  command = _cmd(env, command_name)
  excess = torch.clamp(command.lateral_gain - command.lateral_need(reach) - float(margin), min=0.0)
  active = command.launched & (command.save_step < 0)
  return torch.square(excess) * active.to(torch.float32)


def pre_dive_shift(
  env: "ManagerBasedRlEnv",
  command_name: str,
  t_min: float,
  reach: float,
  v_max: float = 0.6,
  frac: float = 0.5,
  step_max: float = 0.30,
  need_full: float = 0.30,
) -> torch.Tensor:
  """Reward stepping toward the shot side before the dive while time allows.

  Active in the step window (``step_window``) with at least one foot loaded: pays the
  trunk's lateral speed toward the shot (clamped at ``v_max``, normalised to 0..1) until
  the trunk has covered ``min(frac * need, step_max)`` m. Scaled by need (full at
  ``need_full`` m) so balls just outside reach pay little. Uprightness factor keeps a
  sideways fall from counting as a step.
  """

  command = _cmd(env, command_name)
  from . import entity_access as ea

  robot = command.robot
  need = command.lateral_need(reach)
  goal = torch.clamp(float(frac) * need, max=float(step_max))
  from .commands import SIDE_LEFT

  side_sign = torch.where(command.side == SIDE_LEFT, 1.0, -1.0).to(need.dtype)
  vy = ea.root_lin_vel_w(robot)[:, 1] * side_sign
  speed = torch.clamp(vy, 0.0, float(v_max)) / float(v_max)
  upright = torch.clamp(1.0 - torch.square(command.anchor_tilt()) / 0.25, 0.0, 1.0)
  active = (
    step_window(command, t_min, reach) & command.feet_contact & (command.lateral_gain < goal)
  ).to(need.dtype)
  scale = torch.clamp(need / float(need_full), 0.0, 1.0)
  return speed * upright * active * scale


_HAND_VEL_CACHE: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}


def hand_acc_trunk(
  env: "ManagerBasedRlEnv",
  command_name: str,
  phase_weights: tuple[float, float, float, float],
  decision_time: float = 0.45,
  settle_steps: int = 15,
  need_scale: tuple[float, float, float] | None = None,
) -> torch.Tensor:
  """Squared hand acceleration in the trunk frame, summed over both hands (m^2/s^4).

  Velocity of each hand relative to the trunk, expressed in the trunk frame, is
  ``R^T (v_h - v_t - w_t x (p_h - p_t))``; its change over one policy step / dt is the
  acceleration. This is the end-effector shake as seen on the robot: the whole-body dive
  (trunk motion) is not penalised, only the hands moving around the trunk. First step of an
  episode (no previous velocity) costs 0.
  """

  from . import entity_access as ea

  command = _cmd(env, command_name)
  robot = command.robot
  ids = [command.trunk_id, command.left_hand_id, command.right_hand_id]
  pos = ea.body_pos_w(robot, ids)
  vel = ea.body_lin_vel_w(robot, ids)
  w_t = ea.body_ang_vel_w(robot, [command.trunk_id])[:, 0]
  r = pos[:, 1:] - pos[:, :1]
  v_rel_w = vel[:, 1:] - vel[:, :1] - torch.cross(w_t.unsqueeze(1).expand_as(r), r, dim=-1)
  q = command.anchor_quat_w()
  v_rel = torch.stack([ea.quat_apply_inverse(q, v_rel_w[:, k]) for k in range(2)], dim=1)
  step = command.episode_step.clone()
  key = id(env)
  prev = _HAND_VEL_CACHE.get(key)
  if prev is None or prev[0].shape != v_rel.shape:
    acc_sq = torch.zeros(env.num_envs, device=env.device)
  else:
    valid = (step == prev[1] + 1).to(v_rel.dtype)
    acc = (v_rel - prev[0]) / float(env.step_dt)
    acc_sq = torch.sum(torch.square(acc), dim=(-1, -2)) * valid
  _HAND_VEL_CACHE[key] = (v_rel.detach().clone(), step)
  cost = acc_sq * _need_scale(command, need_scale)
  return cost * _phase_weight(command, phase_weights, decision_time, settle_steps)


def foot_lift_excess(
  env: "ManagerBasedRlEnv",
  command_name: str,
  foot_z0: float = 0.05,
  base: float = 0.15,
  head_z: float = 0.80,
  k_height: float = 1.0,
  reach: float = 0.50,
  k_lateral: float = 0.40,
  low_ball_z: float = 0.45,
) -> torch.Tensor:
  """Squared foot height above what the shot needs, summed over both feet, before the save.

  Allowance (m above the standing foot height ``foot_z0``):
    base + k_height * max(ball_z - head_z, 0) + k_lateral * lateral_need(reach)
  e.g. 0.15 m for a low centre ball, ~0.40 m for a 1.05 m ball at 0.5 m, ~1.0 m for a
  1.3 m ball at the post. Swinging a leg up to tilt the body is only paid for when the ball
  is high and wide. Active from launch until the save latches.
  """

  from . import entity_access as ea

  command = _cmd(env, command_name)
  robot = command.robot
  names = ea.body_names(robot)
  ids = [names.index(n) for n in ("left_foot_link", "right_foot_link")]
  fz = ea.body_pos_w(robot, ids)[:, :, 2] - env.scene.env_origins[:, 2:3]
  z = target_height(env, command)
  allow = (
    float(base)
    + float(k_height) * torch.clamp(z - float(head_z), min=0.0)
    + float(k_lateral) * command.lateral_need(reach)
  )
  # Low balls may be blocked with a foot: allow the foot up to the ball height.
  allow = torch.maximum(allow, torch.where(z < float(low_ball_z), z + 0.10, torch.zeros_like(z)))
  excess = torch.clamp(fz - float(foot_z0) - allow.unsqueeze(-1), min=0.0)
  active = (command.launched & (command.save_step < 0)).to(fz.dtype)
  return torch.sum(torch.square(excess), dim=-1) * active
