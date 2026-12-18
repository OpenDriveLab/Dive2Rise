"""Shot sampling and jump-save episode bookkeeping for the K1 goalkeeper.

The ball is launched from 3-5 m so that it crosses the save plane (``catch_x`` metres in
front of the trunk) inside a sliding height band. The band starts inside the reachable
envelope and is raised only while both sides keep saving, which is what turns "high ball"
from an unreachable target into a progressive one.

Everything the rewards need (jump height, airborne state, impact knee angle, hand span)
is tracked here, because mjlab has no privileged-critic channel for it.

The ball sensor models (Kalman tracker, IMU-dead-reckoned anchor, head camera) live in
``ball_tracker.BallTrackerMixin``; they share this command's state and are only active
when ``tracker_enabled`` / ``imu_enabled`` / ``camera_enabled`` are set.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import torch

from mjlab.managers.command_manager import CommandTerm, CommandTermCfg

from . import entity_access as ea
from .ball_tracker import (  # noqa: F401  (re-exported: scripts import these from here)
  BallTrackerMixin,
  _quat_to_matrix,
  _rot_y_inverse,
  _rot_y_matrix,
  _rotvec_to_matrix,
  t_star_cap,
)

if TYPE_CHECKING:
  from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv
  from mjlab.viewer.debug_visualizer import DebugVisualizer


SIDE_LEFT = 0
SIDE_RIGHT = 1
NUM_SIDES = 2


class JumpSaveCommand(BallTrackerMixin, CommandTerm):
  """Region-conditioned (left/right) high-ball sampler with a height curriculum."""

  cfg: JumpSaveCommandCfg

  def __init__(self, cfg: JumpSaveCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)

    self.robot = env.scene[cfg.robot_name]
    self.ball = env.scene[cfg.ball_name]

    body_names = ea.body_names(self.robot)
    self.trunk_id = body_names.index(cfg.anchor_body_name)
    self.left_hand_id = body_names.index(cfg.left_hand_body_name)
    self.right_hand_id = body_names.index(cfg.right_hand_body_name)

    joint_names = ea.joint_names(self.robot)
    self.left_knee_id = joint_names.index(cfg.left_knee_joint)
    self.right_knee_id = joint_names.index(cfg.right_knee_joint)
    self.left_elbow_id = joint_names.index(cfg.left_elbow_joint)
    self.right_elbow_id = joint_names.index(cfg.right_elbow_joint)
    self.left_roll_id = joint_names.index(cfg.left_shoulder_roll_joint)
    self.right_roll_id = joint_names.index(cfg.right_shoulder_roll_joint)

    n = self.num_envs
    dev = self.device
    self.side = torch.zeros(n, dtype=torch.long, device=dev)
    self.region = torch.zeros(n, dtype=torch.long, device=dev)
    self.catch_step = torch.full((n,), int(cfg.catch_steps), dtype=torch.long, device=dev)
    self.target_pos_w = torch.zeros(n, 3, device=dev)
    self.ball_start_w = torch.zeros(n, 3, device=dev)
    self.initial_ball_vel_w = torch.zeros(n, 3, device=dev)
    self.ball_vel_w = torch.zeros(n, 3, device=dev)

    self.block_flag = torch.zeros(n, dtype=torch.bool, device=dev)
    self.stopped_flag = torch.zeros(n, dtype=torch.bool, device=dev)
    self.block_now = torch.zeros(n, dtype=torch.bool, device=dev)
    self.success_flag = torch.zeros(n, dtype=torch.bool, device=dev)
    self.save_step = torch.full((n,), -1, dtype=torch.long, device=dev)
    self.episode_step = torch.zeros(n, dtype=torch.long, device=dev)

    # ---- idle phase (launch delay) ------------------------------------------------------
    # On the real robot the policy runs for seconds before any shot, seeing a zero ball
    # observation (deploy contract: no fresh ball -> zeros). With ``launch_delay_*`` the
    # ball is parked at its launch point for a random number of steps and the actor sees
    # exactly that zero observation. ``launched`` is True for every env when the delay is
    # off, so the original tasks are unchanged.
    self.launched = torch.ones(n, dtype=torch.bool, device=dev)
    self.fired_now = torch.zeros(n, dtype=torch.bool, device=dev)
    self.idle_steps = torch.zeros(n, dtype=torch.long, device=dev)
    self.launch_step = torch.zeros(n, dtype=torch.long, device=dev)
    self.pending_start_w = torch.zeros(n, 3, device=dev)
    self.pending_vel_w = torch.zeros(n, 3, device=dev)
    self.pending_flight = torch.ones(n, device=dev)
    self._idle_enabled = float(cfg.launch_delay_prob) > 0.0 and float(cfg.launch_delay_range_s[1]) > 0.0
    if self._idle_enabled and bool(cfg.camera_enabled):
      raise ValueError("launch delay is only implemented for the position tracker / clean ball.")

    self.anchor_height_at_reset = torch.full((n,), float("nan"), device=dev)
    self.anchor_y_at_reset = torch.full((n,), float("nan"), device=dev)
    self.root_height_gain = torch.zeros(n, device=dev)
    # Lateral trunk travel toward the shot side: the dive metric (vertical rise is the
    # wrong measure for a side dive, where the trunk actually drops).
    self.lateral_gain = torch.zeros(n, device=dev)
    # Lateral travel when the shot resolved: excludes the post-save fall/roll.
    self.lateral_at_save = torch.zeros(n, device=dev)
    self.airborne_steps = torch.zeros(n, dtype=torch.long, device=dev)
    self.airborne_now = torch.zeros(n, dtype=torch.bool, device=dev)
    self.previous_airborne = torch.zeros(n, dtype=torch.bool, device=dev)
    self.airborne_at_save = torch.zeros(n, dtype=torch.bool, device=dev)
    self.feet_contact = torch.ones(n, dtype=torch.bool, device=dev)
    self.impact_latched = torch.zeros(n, dtype=torch.bool, device=dev)
    self.impact_now = torch.zeros(n, dtype=torch.bool, device=dev)
    self.impact_knee_pitch = torch.zeros(n, device=dev)
    self.impact_vz = torch.zeros(n, device=dev)
    self.hand_span = torch.zeros(n, device=dev)
    self.peak_support_force = torch.zeros(n, device=dev)
    # Predicted contact time at the moment the trunk first rises 3 cm: "how early it jumped".
    self.jump_lead_time = torch.zeros(n, device=dev)
    self.jump_lead_latched = torch.zeros(n, dtype=torch.bool, device=dev)

    self._alloc_tracker_state(cfg, env, n, dev, body_names)

    # Height curriculum state.
    self.band_top = float(cfg.height_band[1])
    self.lateral_max = float(cfg.max_abs_y)
    self.band_bottom = float(cfg.height_band[0])
    self.target_gain = float(cfg.target_gain_start)
    self._curriculum_steps = 0
    self._ready_windows = 0
    self._window_success = torch.zeros(NUM_SIDES, device=dev)
    self._window_attempt = torch.zeros(NUM_SIDES, device=dev)

    for name in (
      "success",
      "block",
      "airborne_at_save",
      "airborne_steps",
      "root_gain_m",
      "hand_span_m",
      "impact_knee_pitch",
      "impact_vz_mps",
      "peak_support_force_n",
      "band_top_m",
      "target_gain_m",
      "success_rate/left",
      "success_rate/right",
    ):
      self.metrics[name] = torch.zeros(n, device=dev)

  # ------------------------------------------------------------------ command api

  @property
  def command(self) -> torch.Tensor:
    """Ball position in the trunk frame; used for debug visualisation only."""

    return self.ball_pos_b()

  def compute_success(self) -> torch.Tensor:
    return self.success_flag

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> dict[str, float]:
    # Record the finished episode before ``_resample_command`` clears the flags.
    self._record_episode_results(env_ids)
    return super().reset(env_ids)

  # ------------------------------------------------------------------ sampling

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
    count = int(ids.numel())
    if count == 0:
      return
    cfg = self.cfg
    origins = self._env.scene.env_origins[ids]
    dtype = torch.float32
    dev = self.device

    start_x = _uniform(cfg.start_x_range, count, dev)
    start_y = _uniform(cfg.start_width_range, count, dev)
    start_z = _uniform(cfg.start_height_range, count, dev)
    end_x = _uniform(cfg.end_x_range, count, dev)
    flight = _uniform(cfg.flight_time_range, count, dev)
    if float(cfg.flight_fast_frac) > 0.0:
      # Mixture: a fixed share of fast shots so a wide flight range does not starve them.
      fast = torch.rand(count, device=dev) < float(cfg.flight_fast_frac)
      flight = torch.where(fast, _uniform(cfg.flight_fast_range, count, dev), flight)

    side = torch.randint(0, NUM_SIDES, (count,), device=dev)
    sign = torch.where(side == SIDE_LEFT, 1.0, -1.0).to(dtype)
    lateral = _uniform((cfg.min_abs_y, self.lateral_max), count, dev)
    target_y = sign * lateral

    band_low, band_high = self.band_bottom, self.band_top
    replay = torch.rand(count, device=dev) < float(cfg.replay_fraction)
    target_z = _uniform((band_low, band_high), count, dev)
    if bool(replay.any()):
      # Keep a slice of the easy band so raising the ceiling cannot erase it.
      replay_z = _uniform((band_low, min(band_low + cfg.band_width, band_high)), count, dev)
      target_z = torch.where(replay, replay_z, target_z)
    region = torch.where(side == SIDE_LEFT, 0, 1).to(torch.long)

    self.region[ids] = region
    self.side[ids] = side
    self._launch(ids, count, origins, start_x, start_y, start_z, target_y, target_z, end_x, flight)

  def _launch(
    self,
    ids: torch.Tensor,
    count: int,
    origins: torch.Tensor,
    start_x: torch.Tensor,
    start_y: torch.Tensor,
    start_z: torch.Tensor,
    target_y: torch.Tensor,
    target_z: torch.Tensor,
    end_x: torch.Tensor,
    flight: torch.Tensor,
  ) -> None:
    """Solve the launch velocity through the save plane and write the ball state."""

    cfg = self.cfg
    dev = self.device
    target_time = torch.clamp(
      (cfg.catch_x - start_x) / (end_x - start_x) * flight, min=1.0e-3
    )
    vel_x = (end_x - start_x) / flight
    vel_y = (target_y - start_y) / target_time
    vel_z = (
      target_z - start_z - 0.5 * cfg.gravity_z * torch.square(target_time)
    ) / target_time

    start_w = torch.stack((start_x, start_y, start_z), dim=-1) + origins
    target_w = torch.stack(
      (torch.full_like(target_y, float(cfg.catch_x)), target_y, target_z), dim=-1
    ) + origins
    vel_w = torch.stack((vel_x, vel_y, vel_z), dim=-1)


    self.ball_start_w[ids] = start_w
    self.target_pos_w[ids] = target_w
    self.initial_ball_vel_w[ids] = vel_w
    self.ball_vel_w[ids] = vel_w

    self.catch_step[ids] = int(cfg.catch_steps)
    self.episode_step[ids] = 0
    self.block_flag[ids] = False
    self.stopped_flag[ids] = False
    self.block_now[ids] = False
    self.success_flag[ids] = False
    self.save_step[ids] = -1
    self.anchor_height_at_reset[ids] = float("nan")
    self.root_height_gain[ids] = 0.0
    self.airborne_steps[ids] = 0
    self.airborne_now[ids] = False
    self.previous_airborne[ids] = False
    self.airborne_at_save[ids] = False
    self.feet_contact[ids] = True
    self.impact_latched[ids] = False
    self.impact_now[ids] = False
    self.impact_knee_pitch[ids] = 0.0
    self.impact_vz[ids] = 0.0
    self.hand_span[ids] = 0.0
    self.peak_support_force[ids] = 0.0
    self.jump_lead_time[ids] = 0.0
    self.jump_lead_latched[ids] = False
    self.lateral_gain[ids] = 0.0
    self.anchor_y_at_reset[ids] = float("nan")
    self.ball_hist[ids] = float("nan")
    self.ball_hist_len[ids] = 0
    self.tracker_sigma[ids] = 0.0
    self.kf_mu[ids] = 0.0
    self.kf_P[ids] = 0.0
    self.kf_ready[ids] = False
    self.kf_intercept[ids] = 0.0
    self.kf_sigma[ids] = 0.0
    self.kf_err_decision[ids] = 0.0
    self.kf_err_latched[ids] = False
    self.kf_plane_anchor[ids] = 0.0


    self.pending_start_w[ids] = start_w
    self.pending_vel_w[ids] = vel_w
    self.pending_flight[ids] = flight

    # Idle phase: a random fraction of episodes wait before the shot is fired.
    steps = torch.zeros(count, dtype=torch.long, device=dev)
    if self._idle_enabled:
      lo_s, hi_s = (float(v) for v in cfg.launch_delay_range_s)
      delay_s = lo_s + (hi_s - lo_s) * torch.rand(count, device=dev)
      delayed = torch.rand(count, device=dev) < float(cfg.launch_delay_prob)
      steps = torch.where(
        delayed, torch.round(delay_s / self._kf_dt).to(torch.long), steps
      )
    self.idle_steps[ids] = steps
    self.launched[ids] = False
    self.fired_now[ids] = False
    self.launch_step[ids] = 0
    now = ids[steps == 0]
    later = ids[steps > 0]
    if now.numel() > 0:
      self._fire(now)
    if later.numel() > 0:
      self._park(later)

    if self.camera_enabled:
      lo, hi = (int(v) for v in cfg.camera_delay_steps)
      self.cam_delay[ids] = torch.randint(lo, hi + 1, (count,), device=self.device)
      self.cam_buf_obs[ids] = 0.0
      self.cam_buf_meas[ids] = 0.0
      self.cam_buf_R[ids] = 0.0
      self.cam_buf_has[ids] = False
      self.cam_obs[ids] = 0.0
      self.cam_in_view[ids] = False
      self.cam_since_seen[ids] = 0.0
      self.cam_last[ids] = 0.0
      self.cam_seen_steps[ids] = 0.0
      self.cam_total_steps[ids] = 0.0
      self.cam_since_seen_at_save[ids] = 0.0
      self.cam_out_of_view_at_save[ids] = False


  def _park(self, ids: torch.Tensor) -> None:
    """Hold the ball still at its launch point (idle phase, before the shot)."""

    count = int(ids.numel())
    quat = torch.zeros((count, 4), device=self.device)
    quat[:, 0] = 1.0
    self.ball.write_root_link_pose_to_sim(
      torch.cat((self.pending_start_w[ids], quat), dim=-1), env_ids=ids
    )
    self.ball.write_root_link_velocity_to_sim(
      torch.zeros((count, 6), device=self.device), env_ids=ids
    )
    if bool(self.cfg.launch_hold_robot):
      # Deploy ARMED state: the controller holds the ready pose while the policy runs
      # unreleased (its raw action is only recorded as last_action). Pin the robot to the
      # reset state so the policy neither has to nor can move it before the shot.
      data = self.robot.data
      root = data.default_root_state[ids].clone()
      root[:, :3] += self._env.scene.env_origins[ids]
      self.robot.write_root_state_to_sim(root, env_ids=ids)
      self.robot.write_joint_state_to_sim(
        data.default_joint_pos[ids].clone(), torch.zeros_like(data.default_joint_vel[ids]), env_ids=ids
      )
    # No ball for the actor: the deploy contract maps "no fresh ball" to zeros.
    self.kf_ready[ids] = False
    self.kf_intercept[ids] = 0.0
    self.kf_sigma[ids] = 0.0

  def _fire(self, ids: torch.Tensor) -> None:
    """Launch the pending shot and restart every per-shot quantity from here."""

    cfg = self.cfg
    count = int(ids.numel())
    start_w = self.pending_start_w[ids]
    vel_w = self.pending_vel_w[ids]
    quat = torch.zeros((count, 4), device=self.device)
    quat[:, 0] = 1.0
    self.ball.write_root_link_pose_to_sim(torch.cat((start_w, quat), dim=-1), env_ids=ids)
    self.ball.write_root_link_velocity_to_sim(
      torch.cat((vel_w, torch.zeros_like(vel_w)), dim=-1), env_ids=ids
    )
    self.launched[ids] = True
    self.launch_step[ids] = self.episode_step[ids]
    self.catch_step[ids] = int(cfg.catch_steps)
    self.ball_vel_w[ids] = vel_w
    # Robot-side baselines are taken at the shot, not at the reset, so drift during the
    # idle phase is neither rewarded as a dive nor counted as a landing.
    self.anchor_height_at_reset[ids] = float("nan")
    self.anchor_y_at_reset[ids] = float("nan")
    self.root_height_gain[ids] = 0.0
    self.lateral_gain[ids] = 0.0
    self.airborne_steps[ids] = 0
    self.peak_support_force[ids] = 0.0
    self.lateral_at_save[ids] = 0.0
    self.jump_lead_time[ids] = 0.0
    self.jump_lead_latched[ids] = False
    if bool(cfg.tracker_enabled):
      self._init_tracker(ids)

  def _update_command(self, env_ids: torch.Tensor | None = None) -> None:
    del env_ids
    cfg = self.cfg
    self._curriculum_steps += 1
    self.episode_step = self.episode_step + 1

    # Idle phase: count down, fire the shot when due, keep the rest parked. An env that
    # fires this step still reads the stale (parked) sim state below, so it only becomes
    # ``live`` from the next step on.
    self.fired_now = torch.zeros_like(self.launched)
    if self._idle_enabled:
      pending = ~self.launched
      self.idle_steps = torch.where(pending, self.idle_steps - 1, self.idle_steps)
      fire = pending & (self.idle_steps <= 0)
      if bool(fire.any()):
        self._fire(fire.nonzero(as_tuple=False).squeeze(-1))
        self.fired_now = fire
      still = ~self.launched
      if bool(still.any()):
        self._park(still.nonzero(as_tuple=False).squeeze(-1))
    live = self.launched & (~self.fired_now)
    self.catch_step = torch.where(
      live, torch.clamp(self.catch_step - 1, min=0), self.catch_step
    )

    ball_pos = ea.root_pos_w(self.ball)
    ball_vel = ea.root_lin_vel_w(self.ball)
    self.ball_vel_w = ball_vel
    origins = self._env.scene.env_origins
    local_x = ball_pos[:, 0] - origins[:, 0]
    delta_vx = ball_vel[:, 0] - self.initial_ball_vel_w[:, 0]
    deflected = (delta_vx > float(cfg.block_delta_vx)) & live

    root_pos = ea.body_pos_w(self.robot, [self.trunk_id])[:, 0]
    missing = ~torch.isfinite(self.anchor_height_at_reset)
    if bool(missing.any()):
      self.anchor_height_at_reset[missing] = root_pos[missing, 2]
    baseline = torch.where(
      torch.isfinite(self.anchor_height_at_reset),
      self.anchor_height_at_reset,
      root_pos[:, 2],
    )
    self.root_height_gain = torch.maximum(self.root_height_gain, root_pos[:, 2] - baseline)
    y_missing = ~torch.isfinite(self.anchor_y_at_reset)
    if bool(y_missing.any()):
      self.anchor_y_at_reset[y_missing] = root_pos[y_missing, 1]
    y_base = torch.where(torch.isfinite(self.anchor_y_at_reset), self.anchor_y_at_reset, root_pos[:, 1])
    side_sign = torch.where(self.side == SIDE_LEFT, 1.0, -1.0)
    self.lateral_gain = torch.maximum(self.lateral_gain, (root_pos[:, 1] - y_base) * side_sign)

    self.previous_airborne = self.airborne_now
    self.feet_contact = ea.contact_found(self._env, cfg.foot_sensor_name)
    self.airborne_now = ~self.feet_contact
    self.airborne_steps = torch.where(
      self.airborne_now, self.airborne_steps + 1, self.airborne_steps
    )

    save_distance = self._save_body_distance()
    # "Stopped" is the primary save criterion now: the ball is no longer advancing on the
    # goal (its forward speed has decayed to ~0 or reversed). A crisp deflection still
    # counts, so a punched ball is not lost when it keeps travelling forward.
    stopped = (ball_vel[:, 0] >= -float(cfg.stopped_vx_threshold)) & live
    self.stopped_flag = stopped
    block_event = (
      (stopped | deflected)
      & (local_x > float(cfg.stop_min_x))
      & (save_distance < float(cfg.block_distance))
    )
    new_block = block_event & (~self.block_flag)
    self.block_flag = torch.logical_or(self.block_flag, block_event)
    self.block_now = new_block
    self.success_flag = torch.logical_or(self.success_flag, new_block)
    self.airborne_at_save = torch.logical_or(
      self.airborne_at_save, new_block & (self.airborne_now | self.previous_airborne)
    )

    # Save complete: blocked, or the ball is behind the line / far off target.
    local_y = ball_pos[:, 1] - origins[:, 1]
    save_done = (
      deflected
      | (stopped & (local_x > 0.0))
      | (local_x < float(cfg.miss_x))
      | (torch.abs(local_y) > 2.5)
    ) & live
    unmarked = self.save_step < 0
    self.save_step[save_done & unmarked] = self.episode_step[save_done & unmarked]
    self.lateral_at_save = torch.where(save_done & unmarked, self.lateral_gain, self.lateral_at_save)

    knee = self.leg_knee_pitch()
    post_save = self.save_step >= 0
    first_ground = post_save & self.feet_contact & (~self.impact_latched)
    self.impact_now = first_ground
    self.impact_knee_pitch = torch.where(first_ground, knee, self.impact_knee_pitch)
    self.impact_vz = torch.where(
      first_ground, ea.root_lin_vel_w(self.robot)[:, 2], self.impact_vz
    )
    self.impact_latched = torch.logical_or(self.impact_latched, first_ground)
    self.peak_support_force = torch.maximum(
      self.peak_support_force, ea.max_contact_force(self._env, cfg.support_sensor_name)
    )

    took_off = (self.root_height_gain > 0.03) & (~self.jump_lead_latched)
    self.jump_lead_time = torch.where(took_off, self.prediction_time(), self.jump_lead_time)
    self.jump_lead_latched = torch.logical_or(self.jump_lead_latched, took_off)

    left = ea.body_pos_w(self.robot, [self.left_hand_id])[:, 0]
    right = ea.body_pos_w(self.robot, [self.right_hand_id])[:, 0]
    trunk_pos = ea.body_pos_w(self.robot, [self.trunk_id])[:, 0]
    trunk_quat = ea.body_quat_w(self.robot, [self.trunk_id])[:, 0]
    self.hand_span = torch.abs(
      ea.quat_apply_inverse(trunk_quat, left - trunk_pos)[:, 1]
      - ea.quat_apply_inverse(trunk_quat, right - trunk_pos)[:, 1]
    )

    self._update_tracker()
    self._latch_decision_error()
    self._update_height_curriculum()

  # ------------------------------------------------------------------ helpers

  def anchor_quat_w(self) -> torch.Tensor:
    return ea.body_quat_w(self.robot, [self.trunk_id])[:, 0]

  def anchor_pos_w(self) -> torch.Tensor:
    return ea.body_pos_w(self.robot, [self.trunk_id])[:, 0]

  def ball_pos_b(self) -> torch.Tensor:
    return ea.quat_apply_inverse(
      self.anchor_quat_w(), ea.root_pos_w(self.ball) - self.anchor_pos_w()
    )

  def ball_vel_b(self) -> torch.Tensor:
    return ea.quat_apply_inverse(
      self.anchor_quat_w(), ea.root_lin_vel_w(self.ball)
    )

  def target_pos_b(self) -> torch.Tensor:
    return ea.quat_apply_inverse(
      self.anchor_quat_w(), self.target_pos_w - self.anchor_pos_w()
    )

  def hand_pos_b(self, side: int | None = None) -> torch.Tensor:
    if side is None:
      side = self.side
    left = ea.quat_apply_inverse(
      self.anchor_quat_w(),
      ea.body_pos_w(self.robot, [self.left_hand_id])[:, 0] - self.anchor_pos_w(),
    )
    right = ea.quat_apply_inverse(
      self.anchor_quat_w(),
      ea.body_pos_w(self.robot, [self.right_hand_id])[:, 0] - self.anchor_pos_w(),
    )
    use_left = torch.as_tensor(side, device=self.device) == SIDE_LEFT
    return torch.where(use_left.unsqueeze(-1), left, right)

  def other_hand_pos_b(self) -> torch.Tensor:
    return self.hand_pos_b(NUM_SIDES - 1 - self.side)

  def selected_elbow_pitch(self) -> torch.Tensor:
    values = ea.joint_pos(self.robot)
    left = values[:, self.left_elbow_id]
    right = values[:, self.right_elbow_id]
    return torch.where(self.side == SIDE_LEFT, left, right)

  def selected_shoulder_roll(self) -> torch.Tensor:
    values = ea.joint_pos(self.robot)
    left = values[:, self.left_roll_id]
    right = values[:, self.right_roll_id]
    return torch.where(self.side == SIDE_LEFT, left, right)

  def leg_knee_pitch(self) -> torch.Tensor:
    values = ea.joint_pos(self.robot)
    return 0.5 * (values[:, self.left_knee_id] + values[:, self.right_knee_id])

  def anchor_tilt(self) -> torch.Tensor:
    gravity = torch.tensor([0.0, 0.0, -1.0], device=self.device)
    projected = ea.projected_gravity_b(self.anchor_quat_w(), gravity)
    return torch.linalg.vector_norm(projected[:, :2], dim=-1)

  def anchor_height(self) -> torch.Tensor:
    return self.anchor_pos_w()[:, 2]

  def ball_local_x(self) -> torch.Tensor:
    return ea.root_pos_w(self.ball)[:, 0] - self._env.scene.env_origins[:, 0]

  def after_shot(self) -> torch.Tensor:
    return (self.ball_local_x() < 0.0) | self.block_flag

  def in_flight(self) -> torch.Tensor:
    """Shot launched and not resolved yet (the window the reach/dive terms act in)."""

    return self.launched & (self.catch_step > 0) & (~self.after_shot())

  def phase_masks(
    self, decision_time: float, settle_steps: int
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Boolean masks ``(idle, pre_decision, action, post)``; exactly one is True per env.

    - idle: ball not launched yet.
    - pre_decision: ball in flight, true time-to-plane above ``decision_time``.
    - action: the save itself, up to ``settle_steps`` after the save latched.
    - post: from ``settle_steps`` after the save on (the post-save hold).
    """

    idle = ~self.launched
    saved = self.save_step >= 0
    post = saved & (self.save_window() >= int(settle_steps))
    t = self.prediction_time()
    pre = self.launched & (~saved) & (t > float(decision_time))
    action = ~(idle | pre | post)
    return idle, pre, action, post

  def lateral_need(self, reach: float) -> torch.Tensor:
    """How far (m) the trunk must travel sideways for the hand to reach the target."""

    target_y = (self.target_pos_w - self._env.scene.env_origins)[:, 1]
    return torch.clamp(torch.abs(target_y) - float(reach), min=0.0)

  def save_window(self) -> torch.Tensor:
    """Post-save step counter, mirroring the Isaac task's reward window."""

    elapsed = self.episode_step - self.save_step
    return torch.where(self.save_step >= 0, elapsed, torch.zeros_like(elapsed))

  def prediction_time(self) -> torch.Tensor:
    """Time until the ball reaches the save plane, clamped to a sane range."""

    vx = self.ball_vel_b()[:, 0]
    raw = (float(self.cfg.catch_x) - self.ball_pos_b()[:, 0]) / torch.clamp(vx, max=-1.0e-6)
    approaching = vx < -1.0e-6
    return torch.where(
      approaching, torch.clamp(raw, 0.0, t_star_cap(self.cfg)), torch.zeros_like(raw)
    )

  def hand_target_distance(self) -> torch.Tensor:
    return torch.linalg.vector_norm(self.target_pos_b() - self.hand_pos_b(), dim=-1)

  def _save_body_distance(self) -> torch.Tensor:
    ids = [self.trunk_id, self.left_hand_id, self.right_hand_id]
    body_pos = ea.body_pos_w(self.robot, ids)
    ball_pos = ea.root_pos_w(self.ball).unsqueeze(1)
    return torch.linalg.vector_norm(body_pos - ball_pos, dim=-1).amin(dim=-1)

  # ------------------------------------------------------------------ curriculum

  def _record_episode_results(self, env_ids: torch.Tensor | slice | None) -> None:
    if env_ids is None or isinstance(env_ids, slice):
      ids = torch.arange(self.num_envs, device=self.device)
    else:
      ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
    finished = ids[(self.episode_step[ids] > 0) & self.launched[ids]]
    if finished.numel() == 0:
      return
    sides = self.side[finished]
    success = self.success_flag[finished].to(self._window_success.dtype)
    onehot = torch.nn.functional.one_hot(sides, NUM_SIDES).to(success.dtype)
    self._window_attempt += onehot.sum(dim=0)
    self._window_success += (onehot * success.unsqueeze(-1)).sum(dim=0)

  def window_success_rate(self) -> torch.Tensor:
    """Live per-side save rate inside the current curriculum window (shape: 2)."""

    return self._window_success / torch.clamp(self._window_attempt, min=1.0)

  def _latch_decision_error(self) -> None:
    """Record the prediction error once, at the moment t* first drops under 0.2 s."""

    if not bool(self.cfg.tracker_enabled):
      return
    t_true = self.prediction_time()  # true time to the plane, 0 once it has passed
    ready = (t_true > 0.0) & (t_true <= 0.2) & (~self.kf_err_latched) & self.launched
    if bool(ready.any()):
      # Compare in the launch frame: both sides are exact there.
      target_anchor = self.target_pos_w - self._env.scene.env_origins
      err = torch.linalg.vector_norm(
        self.kf_plane_anchor[:, 1:3] - target_anchor[:, 1:3], dim=-1
      )
      self.kf_err_decision = torch.where(ready, err, self.kf_err_decision)
      self.kf_err_latched = torch.logical_or(self.kf_err_latched, ready)

  def _update_height_curriculum(self) -> None:
    """Widen the shot distribution when both sides keep saving.

    Height and lateral widen independently on the same save-rate gate. Chaining the
    lateral widening behind the height cap wasted a whole run: the height cap only
    arrived at iteration ~3200, so max |y| moved 0.90 -> 0.95 once.
    """

    cfg = self.cfg
    if self._curriculum_steps < int(cfg.curriculum_interval_steps):
      return
    self._curriculum_steps = 0
    attempts = self._window_attempt
    if not bool((attempts > 0).all()):
      self._ready_windows = 0
      return
    rate = self._window_success / torch.clamp(attempts, min=1.0)
    self._window_success = torch.zeros_like(self._window_success)
    self._window_attempt = torch.zeros_like(self._window_attempt)
    if not bool((rate >= float(cfg.success_rate_threshold)).all()):
      self._ready_windows = 0
      return
    self._ready_windows += 1
    if self._ready_windows < int(cfg.required_windows):
      return
    self._ready_windows = 0

    if self.band_top < float(cfg.band_max) - 1.0e-6:
      self.band_top = min(self.band_top + float(cfg.band_step), float(cfg.band_max))
      self.band_bottom = min(
        max(self.band_top - float(cfg.band_width), float(cfg.height_band[0])),
        self.band_top,
      )
      self.target_gain = min(
        self.target_gain + float(cfg.target_gain_step), float(cfg.target_gain_max)
      )
      print(
        f"[INFO] jump-save curriculum (gate {float(cfg.success_rate_threshold):.2f}): "
        f"z band=({self.band_bottom:.3f}, {self.band_top:.3f}), "
        f"target_root_gain={self.target_gain:.3f} m"
      )
    if self.lateral_max < float(cfg.lateral_cap) - 1.0e-6:
      self.lateral_max = min(
        self.lateral_max + float(cfg.lateral_step), float(cfg.lateral_cap)
      )
      print(f"[INFO] lateral curriculum: max |y| = {self.lateral_max:.3f} m")

  # ------------------------------------------------------------------ metrics

  def _update_metrics(self) -> None:
    n = self.num_envs
    self.metrics["success"] = self.success_flag.to(torch.float32)
    self.metrics["block"] = self.block_flag.to(torch.float32)
    self.metrics["stopped"] = self.stopped_flag.to(torch.float32)
    self.metrics["airborne_at_save"] = self.airborne_at_save.to(torch.float32)
    self.metrics["airborne_steps"] = self.airborne_steps.to(torch.float32)
    self.metrics["root_gain_m"] = self.root_height_gain
    self.metrics["hand_span_m"] = self.hand_span
    self.metrics["lateral_gain_m"] = self.lateral_gain
    self.metrics["impact_knee_pitch"] = self.impact_knee_pitch
    self.metrics["impact_vz_mps"] = self.impact_vz
    self.metrics["peak_support_force_n"] = self.peak_support_force
    self.metrics["band_top_m"] = torch.full((n,), float(self.band_top), device=self.device)
    self.metrics["region_id"] = self.region.to(torch.float32)
    self.metrics["target_gain_m"] = torch.full(
      (n,), float(self.target_gain), device=self.device
    )

  def _debug_vis_impl(self, visualizer: "DebugVisualizer") -> None:
    """Visualise the save plane, the KF prediction and its uncertainty.

    A translucent plane sits on the save plane (x = catch_x); on it:
      * red dot      -- the true crossing point the ball is aimed at;
      * green dot    -- the KF's predicted crossing point;
      * green ring   -- 1 sigma (sigma_y, sigma_z) around the prediction;
      * yellow ring  -- 2 sigma;
      * white arrow  -- prediction -> truth error vector.
    """

    env_indices = visualizer.get_env_indices(self.num_envs)
    if not env_indices:
      return
    cfg = self.cfg
    origins = self._env.scene.env_origins.detach().cpu().numpy()
    eye = np.eye(3, dtype=np.float32)
    for batch in env_indices:
      origin = origins[batch]
      # Virtual save plane: thin in x, 3 m wide, 1.2 m tall, centred at z = 1.0.
      visualizer.add_box(
        center=origin + np.array([float(cfg.catch_x), 0.0, 1.0], dtype=np.float32),
        size=np.array([0.004, 1.5, 0.6], dtype=np.float32),
        mat=eye,
        color=(0.25, 0.55, 1.0, 0.16),
      )
      target = self.target_pos_w[batch].detach().cpu().numpy()
      visualizer.add_sphere(
        center=target, radius=0.025, color=(1.0, 0.25, 0.1, 1.0)
      )
      if not bool(cfg.tracker_enabled):
        continue
      pred = (self.kf_plane_anchor[batch] + self._env.scene.env_origins[batch]).detach().cpu().numpy()
      sy = max(float(self.kf_sigma[batch, 0]), 0.005)
      sz = max(float(self.kf_sigma[batch, 1]), 0.005)
      # 2 sigma ring, then 1 sigma ring (thin discs in the plane).
      visualizer.add_ellipsoid(
        center=pred, size=np.array([0.003, 2 * sy, 2 * sz]), mat=eye,
        color=(1.0, 0.75, 0.1, 0.30),
      )
      visualizer.add_ellipsoid(
        center=pred, size=np.array([0.005, sy, sz]), mat=eye,
        color=(0.15, 0.9, 0.35, 0.55),
      )
      visualizer.add_sphere(center=pred, radius=0.018, color=(0.1, 1.0, 0.25, 1.0))
      visualizer.add_arrow(
        start=pred, end=target, color=(1.0, 1.0, 1.0, 0.8), width=0.004
      )

def _uniform(
  bounds: tuple[float, float], count: int, device: torch.device
) -> torch.Tensor:
  low, high = float(bounds[0]), float(bounds[1])
  return low + torch.rand(count, device=device) * (high - low)


@dataclass(kw_only=True)
class JumpSaveCommandCfg(CommandTermCfg):
  """Configuration for :class:`JumpSaveCommand`."""

  robot_name: str = "robot"
  ball_name: str = "ball"
  anchor_body_name: str = "Trunk"
  left_hand_body_name: str = "left_hand_link"
  right_hand_body_name: str = "right_hand_link"
  left_knee_joint: str = "Left_Knee_Pitch"
  right_knee_joint: str = "Right_Knee_Pitch"
  left_elbow_joint: str = "Left_Elbow_Pitch"
  right_elbow_joint: str = "Right_Elbow_Pitch"
  left_shoulder_roll_joint: str = "Left_Shoulder_Roll"
  right_shoulder_roll_joint: str = "Right_Shoulder_Roll"
  foot_sensor_name: str = "feet_ground_contact"
  support_sensor_name: str = "support_contact"

  catch_x: float = 0.10
  miss_x: float = -0.25
  start_x_range: tuple[float, float] = (3.0, 5.0)
  start_width_range: tuple[float, float] = (-1.3, 1.3)
  start_height_range: tuple[float, float] = (0.25, 1.05)
  end_x_range: tuple[float, float] = (-0.6, -0.15)
  flight_time_range: tuple[float, float] = (0.65, 0.85)
  # Upper clamp of the time-to-plane observation (t*). None = flight_time_range[1] (old
  # behaviour). Set it explicitly when the policy must keep the same observation scale while
  # an eval changes flight_time_range (slow-ball arms).
  t_star_cap: float | None = None
  # Share of shots drawn from ``flight_fast_range`` instead of ``flight_time_range``
  # (0 = plain uniform). Evals that set flight_time_range must reset this to 0.
  flight_fast_frac: float = 0.0
  flight_fast_range: tuple[float, float] = (0.65, 0.85)
  catch_steps: int = 50

  min_abs_y: float = 0.0
  max_abs_y: float = 0.90
  height_band: tuple[float, float] = (0.88, 1.03)
  band_width: float = 0.15
  band_max: float = 1.20
  band_step: float = 0.05
  target_gain_start: float = 0.08
  target_gain_step: float = 0.03
  target_gain_max: float = 0.15
  lateral_step: float = 0.05
  lateral_cap: float = 1.30
  lateral_target_gain: float = 0.45
  success_rate_threshold: float = 0.40
  required_windows: int = 2
  curriculum_interval_steps: int = 20000
  replay_fraction: float = 0.25

  # Ball measurement-noise schedule. IMPORTANT: the Kalman tracker below uses these fields as its
  # measurement model (mdp/ball_tracker.py), even though the two *_enabled flags are False:
  #   sigma(t) = tracker_noise_scale * (end + (start - end) * clamp(t / ref, 0, 1) ** decay)
  # with ball_noise_pos_start/end and prediction_noise_ref_time/decay. They are part of the observation
  # pipeline the released policies were trained with: do not change or remove them.
  # The *_enabled flags (direct noise on the ball state / an extra noisy prediction term) are off in every
  # released task; ball_noise_vel_* and prediction_noise_pos/time_* only belong to those switched-off variants.
  prediction_noise_enabled: bool = False
  ball_noise_enabled: bool = False
  ball_noise_pos_start: float = 0.25
  ball_noise_pos_end: float = 0.02
  ball_noise_vel_start: float = 1.0
  ball_noise_vel_end: float = 0.10
  prediction_noise_pos_start: float = 0.25
  prediction_noise_pos_end: float = 0.02
  prediction_noise_time_start: float = 0.20
  prediction_noise_time_end: float = 0.02
  prediction_noise_decay: float = 1.0
  prediction_noise_ref_time: float = 0.85

  # Position-only Kalman tracker (E1). ``tracker_enabled`` switches the actor's ball
  # observation to the fused prediction; the measurement always carries the tracker noise.
  tracker_enabled: bool = False
  tracker_noise_scale: float = 1.0
  tracker_p_vel: float = 10.0
  tracker_q_pos: float = 1.0e-6
  tracker_q_vel: float = 1.0e-4
  tracker_hist_len: int = 40
  # Shot prior for the first velocity estimate. Measured from the task's launch
  # distribution: mean (-5.89, 0, 3.99) m/s, std (0.91, 1.61, 0.42). Using the prior
  # (not the true state) avoids the filter starting at v=0, which starves the policy of
  # the ball velocity for the first ~0.2 s. The prior is corrected by the measurements.
  tracker_v_prior: tuple[float, float, float] = (-5.89, 0.0, 3.99)
  tracker_v_prior_std: tuple[float, float, float] = (1.82, 3.22, 0.84)
  tracker_sigma_floor: float = 0.02
  # Deploy gap: the robot has no absolute pose, so the launch-frame estimate it uses to
  # map camera measurements in (and predictions out) drifts. Units are rates per episode.
  # ~0.05 covers an IMU-integrated anchor; ~1.0 covers "rotation only, no translation"
  # (the effective rate is then the robot's own dive speed, 2-3 m/s).
  anchor_drift_vel_std: float = 0.0
  anchor_drift_rot_std_deg: float = 0.0

  # Physical IMU model for the anchor estimate (supersedes the drift knobs above).
  # Defaults are a cheap MEMS after a rough rest calibration; the deploy estimate is then
  # produced by integrating accel/gyro rather than by dialling in a drift.
  imu_enabled: bool = False
  imu_accel_bias_std: float = 0.05  # m/s^2 per axis, sampled per episode
  imu_gyro_bias_std_deg: float = 0.2  # deg/s per axis, sampled per episode
  imu_accel_noise: float = 0.05  # m/s^2 per sample
  imu_gyro_noise_deg: float = 0.2  # deg/s per sample

  # Covariance inflation while the ball is out of view. Without it the filter keeps a
  # tiny sigma and the actor over-trusts a dead-reckoned prediction; the physical truth
  # is that the uncertainty grows with every blind step.
  camera_q_blind_pos: float = 2.5e-4
  camera_q_blind_vel: float = 9.0e-3

  # ---- camera (E3/E4/E5) -----------------------------------------------------------
  # Eye-in-head stereo proxy: the sensor reports (az, el, r) in the Head_2 frame. The
  # defaults match the Booster K1 head camera: fx/W = 216.4857/320 = 0.6765, i.e.
  # 2*atan(W/2fx) = 72.9 deg horizontal and 58.0 deg vertical (4:3, plumb_bob).
  camera_enabled: bool = False
  camera_body_name: str = "Head_2"
  # Mount tilt around +y, same sign convention as Head_pitch: positive looks down.
  camera_mount_pitch_deg: float = 0.0
  camera_hfov_deg: float = 73.0
  camera_vfov_deg: float = 58.0
  camera_fov_hysteresis_deg: float = 1.0  # per side; the exit threshold adds this
  camera_range_min: float = 0.15
  camera_range_max: float = 6.0
  camera_sigma_az_deg: float = 0.5
  camera_sigma_el_deg: float = 0.5
  camera_sigma_r_base: float = 0.02
  camera_sigma_r_scale: float = 0.01
  camera_detect_prob: float = 0.95
  camera_delay_steps: tuple[int, int] = (1, 2)  # sampled per episode
  camera_use_elevation: bool = True
  # When False the reported az/el/r are zeroed on a miss (plan default). Holding the last
  # detection keeps the direction and lets since_seen carry the staleness; worth an
  # ablation because zeros wipe the only directional cue during the 0.2 s before contact.
  camera_hold_last: bool = False
  # V4 ablation: False freezes the estimate while the ball is out of view (no propagate).
  camera_propagate_when_invisible: bool = True
  # E5 ablation: when False the head yaw action scale is zeroed (pitch is always frozen).
  head_yaw_enabled: bool = True

  # Idle phase before the shot (see ``JumpSaveCommand.launched``). Off by default.
  launch_delay_prob: float = 0.0
  launch_delay_range_s: tuple[float, float] = (0.0, 0.0)
  # True: robot pinned to the ready pose while waiting (deploy ARMED hold). False: the
  # policy must balance on its own (the ready pose is NOT passively stable past ~1.5 s).
  launch_hold_robot: bool = True

  gravity_z: float = -9.81
  # Save criterion: the ball's forward speed decays to ~0 (or reverses). A deflection
  # beyond ``block_delta_vx`` still counts so a punched ball is not lost.
  stopped_vx_threshold: float = 0.30
  stop_min_x: float = 0.0
  block_delta_vx: float = 2.0
  block_distance: float = 0.38

  def build(self, env: ManagerBasedRlEnv) -> JumpSaveCommand:
    return JumpSaveCommand(self, env)
