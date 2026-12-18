"""Ball sensor models for the jump-save command (mixed into ``JumpSaveCommand``).

* Position-only Kalman filter over noisy ball measurements -> trunk-frame intercept
  ``[y*, z*, t*]`` and its sigma (the KF actor observation).
* Anchor drift / IMU dead reckoning: the robot has no absolute pose, so measurements are
  mapped into the launch frame through an estimated trunk pose.
* Head camera with finite FOV and delay (``az, el, r, visible, since_seen``).

The state lives on the command (not in an observation term) because the observation
manager deep-copies term configs, which would fork a stateful filter. Methods here rely on
attributes set up by ``JumpSaveCommand.__init__`` (robot, ball, trunk_id, cfg, ...).
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from . import entity_access as ea

if TYPE_CHECKING:
  from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv


class BallTrackerMixin:
  """Kalman tracker, IMU anchor and camera model. Not usable on its own."""

  def _alloc_tracker_state(
    self, cfg, env: "ManagerBasedRlEnv", n: int, dev, body_names: list[str]
  ) -> None:
    # ---- ball tracker (position-only Kalman filter, E1) --------------------------------
    # The tracker lives here, not in an observation term: the obs manager deep-copies
    # term configs, so a stateful term would be duplicated and the filter state would
    # diverge between terms.
    self._kf_dt = float(getattr(env, "step_dt", 0.02))
    A = torch.eye(6, device=dev)
    A[:3, 3:] = torch.eye(3, device=dev) * self._kf_dt
    self._kf_A = A
    gvec = torch.zeros(6, device=dev)
    gvec[2] = -0.5 * 9.81 * self._kf_dt * self._kf_dt
    gvec[5] = -9.81 * self._kf_dt
    self._kf_g = gvec
    self._kf_Q = torch.diag(
      torch.tensor(
        [cfg.tracker_q_pos] * 3 + [cfg.tracker_q_vel] * 3, device=dev, dtype=torch.float32
      )
    )
    hist_len = int(cfg.tracker_hist_len)
    self.ball_hist = torch.full((n, hist_len, 3), float("nan"), device=dev)
    self.ball_hist_len = torch.zeros(n, dtype=torch.long, device=dev)
    self.tracker_sigma = torch.zeros(n, device=dev)
    self.kf_mu = torch.zeros(n, 6, device=dev)
    self.kf_P = torch.zeros(n, 6, 6, device=dev)
    self.kf_ready = torch.zeros(n, dtype=torch.bool, device=dev)
    # Trunk-frame prediction fed to the actor: [y*, z*, t*] and [sigma_y, sigma_z, sigma_t].
    self.kf_intercept = torch.zeros(n, 3, device=dev)
    self.kf_sigma = torch.zeros(n, 3, device=dev)
    # Prediction error latched once, when the (true) time to the plane first drops to
    # 0.2 s: the decision moment. Unlike the step-mean over the whole episode, this is
    # not polluted by the post-plane steps where the intercept degenerates.
    self.kf_err_decision = torch.zeros(n, device=dev)
    self.kf_err_latched = torch.zeros(n, dtype=torch.bool, device=dev)
    # Intercept in the launch frame. Metrics compare against the commanded target there,
    # so they never go through the trunk-frame conversion (mixing frames was worth 0.4 m
    # once the trunk tilts during a dive).
    self.kf_plane_anchor = torch.zeros(n, 3, device=dev)
    # Anchor drift: the robot cannot measure its absolute pose, so the trunk pose it uses
    # to map camera measurements into (and predictions out of) the launch frame drifts.
    # The error is a per-episode constant rate, not a constant offset: a constant offset
    # cancels because the same wrong transform is used on both sides.
    self.anchor_drift_vel = torch.zeros(n, 3, device=dev)  # m/s
    self.anchor_drift_rot = torch.zeros(n, 3, device=dev)  # rad/s
    self._anchor_drift_enabled = bool(
      float(cfg.anchor_drift_vel_std) > 0.0 or float(cfg.anchor_drift_rot_std_deg) > 0.0
    )

    # ---- IMU-dead-reckoned anchor (the deploy reality: no absolute pose) ---------------
    # When enabled, the sensor model uses the *estimated* trunk pose (integrated from a
    # noisy IMU) instead of the true one, so the anchor drift is produced by the physics
    # of the sensor rather than dialled in by hand.
    self.imu_enabled = bool(cfg.imu_enabled)
    if self.imu_enabled:
      self.imu_p = torch.zeros(n, 3, device=dev)
      self.imu_v = torch.zeros(n, 3, device=dev)
      self.imu_R = torch.eye(3, device=dev).expand(n, 3, 3).clone()
      self.imu_ba = torch.zeros(n, 3, device=dev)  # accel bias, m/s^2
      self.imu_bg = torch.zeros(n, 3, device=dev)  # gyro bias, rad/s
      self._prev_trunk_vel = torch.zeros(n, 3, device=dev)
      self._imu_steps = torch.zeros(n, dtype=torch.long, device=dev)

    # ---- camera model (eye-in-head sensor with a finite FOV) ---------------------------
    # The sensor reports (azimuth, elevation, range) in the Head_2 frame, exactly like the
    # deployed detector; the actor never sees ball coordinates in this task.
    self.camera_enabled = bool(cfg.camera_enabled)
    if self.camera_enabled:
      if cfg.camera_body_name not in body_names:
        raise ValueError(
          f"camera body {cfg.camera_body_name!r} not found on the robot; "
          f"available bodies: {body_names}"
        )
      self.head_id = body_names.index(cfg.camera_body_name)
      self._cam_pitch = math.radians(float(cfg.camera_mount_pitch_deg))
      self._cam_buf = max(int(d) for d in cfg.camera_delay_steps) + 1
      self._cam_ptr = 0
      self.cam_delay = torch.zeros(n, dtype=torch.long, device=dev)
      self.cam_buf_obs = torch.zeros(n, self._cam_buf, 5, device=dev)
      self.cam_buf_meas = torch.zeros(n, self._cam_buf, 3, device=dev)
      self.cam_buf_R = torch.zeros(n, self._cam_buf, 3, 3, device=dev)
      self.cam_buf_has = torch.zeros(n, self._cam_buf, dtype=torch.bool, device=dev)
      # Delayed detector frame handed to the actor: [az, el, r, visible, since_seen_s].
      self.cam_obs = torch.zeros(n, 5, device=dev)
      self.cam_in_view = torch.zeros(n, dtype=torch.bool, device=dev)
      self.cam_since_seen = torch.zeros(n, device=dev)
      self.cam_last = torch.zeros(n, 3, device=dev)  # az, el, r of the last detection
      self.cam_seen_steps = torch.zeros(n, device=dev)
      self.cam_total_steps = torch.zeros(n, device=dev)
      self.cam_since_seen_at_save = torch.zeros(n, device=dev)
      self.cam_out_of_view_at_save = torch.zeros(n, dtype=torch.bool, device=dev)

  def _init_tracker(self, ids: torch.Tensor) -> None:
    cfg = self.cfg
    count = int(ids.numel())
    origins = self._env.scene.env_origins[ids]
    start_w = self.pending_start_w[ids]
    flight = self.pending_flight[ids]

    # Initialise the filter at the launch point. Without this the first observation
    # after a reset would read kf_mu == 0, i.e. "the ball is at my feet", and that bad
    # frame would sit in the 10-frame history for the first 0.2 s of the flight.
    ref = max(float(cfg.prediction_noise_ref_time), 1.0e-6)
    ratio = torch.clamp(flight / ref, 0.0, 1.0) ** float(cfg.prediction_noise_decay)
    sigma0 = float(cfg.tracker_noise_scale) * (
      float(cfg.ball_noise_pos_end)
      + (float(cfg.ball_noise_pos_start) - float(cfg.ball_noise_pos_end)) * ratio
    )
    sigma0 = torch.clamp(sigma0, min=float(cfg.tracker_sigma_floor))
    self.kf_mu[ids, :3] = start_w - origins
    self.kf_mu[ids, 3:] = torch.tensor(
      cfg.tracker_v_prior, device=self.device, dtype=torch.float32
    )
    P = torch.zeros((count, 6, 6), device=self.device)
    s2 = torch.square(sigma0)
    P[:, 0, 0] = s2
    P[:, 1, 1] = s2
    P[:, 2, 2] = s2
    v_std = torch.tensor(
      cfg.tracker_v_prior_std, device=self.device, dtype=torch.float32
    )
    pv2 = torch.square(v_std)
    P[:, 3, 3] = pv2[0]
    P[:, 4, 4] = pv2[1]
    P[:, 5, 5] = pv2[2]
    self.kf_P[ids] = P
    self.kf_ready[ids] = True
    self.ball_hist[ids, -1] = start_w - origins
    if float(cfg.anchor_drift_vel_std) > 0.0:
      self.anchor_drift_vel[ids] = (
        torch.randn((count, 3), device=self.device) * float(cfg.anchor_drift_vel_std)
      )
    if float(cfg.anchor_drift_rot_std_deg) > 0.0:
      self.anchor_drift_rot[ids] = (
        torch.randn((count, 3), device=self.device)
        * math.radians(float(cfg.anchor_drift_rot_std_deg))
      )
    if self.imu_enabled:
      self.imu_p[ids] = 0.0
      self.imu_v[ids] = 0.0
      self.imu_R[ids] = torch.eye(3, device=self.device)
      self.imu_ba[ids] = (
        torch.randn((count, 3), device=self.device) * float(cfg.imu_accel_bias_std)
      )
      self.imu_bg[ids] = (
        torch.randn((count, 3), device=self.device)
        * math.radians(float(cfg.imu_gyro_bias_std_deg))
      )
      self._prev_trunk_vel[ids] = 0.0
      self._imu_steps[ids] = 0


  # ------------------------------------------------------------------ per-step

  # ------------------------------------------------------------------ tracker

  def _update_tracker(self) -> None:
    """Run the Kalman filter over whichever sensor model is active.

    Both models feed the same env-local world-frame constant-acceleration filter:
    position (E1, ``z = p_true + N(0, sigma(t))``) and camera (E3, az/el/range in the
    ``Head_2`` frame, gated by the FOV). The only structural difference is that the
    camera samples are delayed, so its filter runs on the delayed stream and the reported
    intercept is propagated forward by the same number of frames.
    """

    cfg = self.cfg
    if not bool(cfg.tracker_enabled):
      return
    if self.imu_enabled:
      self._update_imu_anchor()
    if self.camera_enabled:
      self._update_camera_tracker()
      self._update_kf_intercept(lag_steps=self.cam_delay)
    else:
      self._update_position_tracker()
      self._update_kf_intercept(lag_steps=None)

  def _kf_predict(self, ids: torch.Tensor, Q: torch.Tensor | None = None) -> None:
    mu = self.kf_mu[ids] @ self._kf_A.T + self._kf_g
    P = self._kf_A @ self.kf_P[ids] @ self._kf_A.T + (self._kf_Q if Q is None else Q)
    self.kf_mu[ids] = mu
    self.kf_P[ids] = P

  def _kf_correct(self, ids: torch.Tensor, meas: torch.Tensor, R: torch.Tensor) -> None:
    """Kalman correction. ``R`` is (m, 3, 3) so a rotated camera covariance fits."""

    P = self.kf_P[ids]
    S = P[:, :3, :3] + R
    K = P[:, :, :3] @ torch.linalg.inv(S)
    mu = self.kf_mu[ids] + (K @ (meas - self.kf_mu[ids][:, :3]).unsqueeze(-1)).squeeze(-1)
    P = P - K @ P[:, :3, :]
    self.kf_mu[ids] = mu
    self.kf_P[ids] = P

  def _anchor_error(self) -> tuple[torch.Tensor, torch.Tensor]:
    """Rigid error of the robot's launch-frame estimate at the current step.

    ``E(x) = R x + t`` maps a true launch-frame point to where the robot *thinks* it is.
    The error is sampled as a constant rate, not a constant offset, because a constant
    offset cancels: the same wrong transform is inverted on the way out, so only the
    drift between "measurement taken" and "prediction emitted" reaches the actor.
    """

    t = (self.episode_step - self.launch_step).to(torch.float32) * self._kf_dt
    offset = self.anchor_drift_vel * t.unsqueeze(-1)
    rot = _rotvec_to_matrix(self.anchor_drift_rot * t.unsqueeze(-1))
    return offset, rot

  def _update_position_tracker(self) -> None:
    """Position-only filter over the noisy tracked ball (E1)."""

    cfg = self.cfg
    dev = self.device
    origins = self._env.scene.env_origins
    ball_pos = ea.root_pos_w(self.ball) - origins
    ball_vel = ea.root_lin_vel_w(self.ball)
    local_x = ball_pos[:, 0]
    vx = ball_vel[:, 0]
    approaching = vx < -0.5
    t_pred = torch.where(
      approaching,
      (float(cfg.catch_x) - local_x) / torch.clamp(-vx, min=1.0e-6),
      torch.zeros_like(vx),
    )
    t_pred = torch.clamp(t_pred, 0.0, t_star_cap(cfg))
    ratio = torch.clamp(
      t_pred / max(float(cfg.prediction_noise_ref_time), 1.0e-6), 0.0, 1.0
    )
    w = ratio ** float(cfg.prediction_noise_decay)
    sigma = float(cfg.tracker_noise_scale) * (
      float(cfg.ball_noise_pos_end)
      + (float(cfg.ball_noise_pos_start) - float(cfg.ball_noise_pos_end)) * w
    )
    sigma = torch.clamp(sigma, min=float(cfg.tracker_sigma_floor))
    meas = ball_pos + torch.randn_like(ball_pos) * sigma.unsqueeze(-1)
    if self._anchor_drift_enabled:
      offset, rot = self._anchor_error()
      meas = torch.einsum("nij,nj->ni", rot, meas) + offset
    active = approaching & (local_x > float(cfg.catch_x) - 0.05) & (~self.block_flag) & self.launched

    # Keep every noisy position since launch (used for inspection / future batch fit).
    self.ball_hist = torch.roll(self.ball_hist, shifts=-1, dims=1)
    self.ball_hist[:, -1, :] = torch.where(active.unsqueeze(-1), meas, self.ball_hist[:, -1, :])
    self.ball_hist_len = torch.clamp(self.ball_hist_len + active.long(), max=int(cfg.tracker_hist_len))
    self.tracker_sigma = sigma

    # Initialise from the first measurement with a diffuse velocity prior.
    init = active & (~self.kf_ready)
    if bool(init.any()):
      ids = init.nonzero(as_tuple=False).squeeze(-1)
      mu = torch.zeros((ids.numel(), 6), device=dev)
      mu[:, :3] = meas[ids]
      mu[:, 3:] = torch.tensor(
        cfg.tracker_v_prior, device=dev, dtype=torch.float32
      )
      P = torch.zeros((ids.numel(), 6, 6), device=dev)
      s2 = torch.square(sigma[ids])
      P[:, 0, 0] = s2
      P[:, 1, 1] = s2
      P[:, 2, 2] = s2
      v_std = torch.tensor(cfg.tracker_v_prior_std, device=dev, dtype=torch.float32)
      pv2 = torch.square(v_std)
      P[:, 3, 3] = pv2[0]
      P[:, 4, 4] = pv2[1]
      P[:, 5, 5] = pv2[2]
      self.kf_mu[ids] = mu
      self.kf_P[ids] = P
      self.kf_ready[ids] = True

    # Predict, then correct with the current measurement.
    upd = active & self.kf_ready
    if bool(upd.any()):
      ids = upd.nonzero(as_tuple=False).squeeze(-1)
      self._kf_predict(ids)
      R = torch.square(sigma[ids])[:, None, None] * torch.eye(3, device=dev)
      self._kf_correct(ids, meas[ids], R)

  def _update_imu_anchor(self) -> None:
    """Integrate a noisy IMU into the trunk pose estimate used by the sensor model.

    The robot starts each shot at rest, so the anchor is (p=0, v=0, R=I). Every step the
    true trunk acceleration and body rate are turned into accelerometer/gyro readings
    (bias + white noise) and integrated forward. This reproduces the real deploy error:
    accel bias grows the position error as t^2, attitude error leaks gravity, and the
    gyro bias tilts the frame.

    The trunk -> head transform is treated as exact: it comes from joint angles, which
    the robot does have.
    """

    cfg = self.cfg
    dev = self.device
    dt = self._kf_dt
    origins = self._env.scene.env_origins
    trunk_pos = ea.body_pos_w(self.robot, [self.trunk_id])[:, 0] - origins
    trunk_quat = ea.body_quat_w(self.robot, [self.trunk_id])[:, 0]
    trunk_vel = ea.body_lin_vel_w(self.robot, [self.trunk_id])[:, 0]
    trunk_ang = ea.body_ang_vel_w(self.robot, [self.trunk_id])[:, 0]
    rot_true = _quat_to_matrix(trunk_quat)

    first = self._imu_steps == 0
    # The robot knows its pose locally at launch; the drift starts from there. Without
    # this the estimate would start at the origin and the measurement would be offset by
    # the standing height (~0.55 m).
    self.imu_p = torch.where(first.unsqueeze(-1), trunk_pos, self.imu_p)
    self.imu_v = torch.where(first.unsqueeze(-1), trunk_vel, self.imu_v)
    self.imu_R = torch.where(first.unsqueeze(-1).unsqueeze(-1), rot_true, self.imu_R)

    accel_true = (trunk_vel - self._prev_trunk_vel) / dt
    accel_true = torch.where(first.unsqueeze(-1), torch.zeros_like(accel_true), accel_true)
    grav = torch.tensor([0.0, 0.0, -9.81], device=dev)
    # Specific force and body rate as the chip would report them.
    f_body = torch.einsum("nji,nj->ni", rot_true, accel_true - grav)
    w_body = torch.einsum("nji,nj->ni", rot_true, trunk_ang)
    f_meas = f_body + self.imu_ba + torch.randn_like(f_body) * float(cfg.imu_accel_noise)
    w_meas = (
      w_body
      + self.imu_bg
      + torch.randn_like(w_body) * math.radians(float(cfg.imu_gyro_noise_deg))
    )
    self.imu_R = self.imu_R @ _rotvec_to_matrix(w_meas * dt)
    # Re-orthonormalise to stop the rotation matrix from drifting numerically.
    u, _, vh = torch.linalg.svd(self.imu_R)
    self.imu_R = u @ vh
    accel_est = torch.einsum("nij,nj->ni", self.imu_R, f_meas) + grav
    self.imu_p = self.imu_p + self.imu_v * dt + 0.5 * accel_est * dt * dt
    self.imu_v = self.imu_v + accel_est * dt
    self._imu_steps = self._imu_steps + 1
    self._prev_trunk_vel = trunk_vel

  def _estimated_trunk_pose(self) -> tuple[torch.Tensor, torch.Tensor]:
    """Trunk pose the robot believes it has, in the launch frame."""

    origins = self._env.scene.env_origins
    if not self.imu_enabled:
      return self.anchor_pos_w() - origins, _quat_to_matrix(self.anchor_quat_w())
    return self.imu_p, self.imu_R

  def _update_camera_tracker(self) -> None:
    """Sample the head-mounted detector and update the delayed Kalman filter.

    ``p_cam = R_y(pitch)^T R_head^T (p_ball - p_head)``. Visibility is decided from the
    noiseless geometry (a detector does not decide FOV membership from its own noise),
    the FOV check has hysteresis, and the reported az/el/r carry the detector error. The
    filter runs one frame behind the simulator so a delayed sample can be applied at its
    own timestamp instead of the current one.
    """

    cfg = self.cfg
    dev = self.device
    n = self.num_envs
    origins = self._env.scene.env_origins

    ball_pos = ea.root_pos_w(self.ball) - origins
    ball_vel = ea.root_lin_vel_w(self.ball)
    approaching = ball_vel[:, 0] < -0.5

    head_pos = ea.body_pos_w(self.robot, [self.head_id])[:, 0] - origins
    head_quat = ea.body_quat_w(self.robot, [self.head_id])[:, 0]
    head_rot = _quat_to_matrix(head_quat)
    if self.imu_enabled:
      # Same head, but posed by the dead-reckoned trunk instead of the true one.
      trunk_pos = ea.body_pos_w(self.robot, [self.trunk_id])[:, 0] - origins
      trunk_rot = _quat_to_matrix(ea.body_quat_w(self.robot, [self.trunk_id])[:, 0])
      rel_pos = torch.einsum("nji,nj->ni", trunk_rot, head_pos - trunk_pos)
      head_rot = self.imu_R @ torch.einsum("nji,njk->nik", trunk_rot, head_rot)
      head_pos = self.imu_p + torch.einsum("nij,nj->ni", self.imu_R, rel_pos)
    mount_rot = _rot_y_matrix(self._cam_pitch, dev)
    # NOTE: entity_access.quat_apply_inverse applies the FORWARD rotation (it matches
    # mju_rotVecQuat, not its conjugate), which would double-rotate the camera round trip
    # once the head tilts during a dive. Go through the rotation matrix instead: the
    # measurement must be exact, while the legacy helper stays untouched for the existing
    # tasks and checkpoints.
    rel = torch.einsum("nji,nj->ni", head_rot, ball_pos - head_pos)
    p_cam = _rot_y_inverse(rel, self._cam_pitch)

    r = torch.linalg.vector_norm(p_cam, dim=-1)
    az = torch.atan2(p_cam[:, 1], p_cam[:, 0])
    el = torch.atan2(p_cam[:, 2], torch.hypot(p_cam[:, 0], p_cam[:, 1]))

    half_h = 0.5 * math.radians(float(cfg.camera_hfov_deg))
    half_v = 0.5 * math.radians(float(cfg.camera_vfov_deg))
    pad = torch.where(
      self.cam_in_view, math.radians(float(cfg.camera_fov_hysteresis_deg)), 0.0
    )
    in_view = (
      (az.abs() < half_h + pad)
      & (r > float(cfg.camera_range_min))
      & (r < float(cfg.camera_range_max))
    )
    if bool(cfg.camera_use_elevation):
      in_view = in_view & (el.abs() < half_v + pad)
    in_view = in_view & approaching
    self.cam_in_view = in_view

    detected = in_view & (torch.rand(n, device=dev) < float(cfg.camera_detect_prob))
    self.cam_since_seen = torch.where(
      detected, torch.zeros_like(self.cam_since_seen), self.cam_since_seen + 1.0
    )

    # Detector noise in the (az, el, r) parameterisation, then back to world.
    s_az = math.radians(float(cfg.camera_sigma_az_deg))
    s_el = math.radians(float(cfg.camera_sigma_el_deg))
    s_r = float(cfg.camera_sigma_r_base) + float(cfg.camera_sigma_r_scale) * r
    # A detector without elevation reports a horizontal-only bearing; keep the
    # measurement consistent with that instead of feeding the filter the true el.
    el_det = el if bool(cfg.camera_use_elevation) else torch.zeros_like(el)
    az_n = az + torch.randn(n, device=dev) * s_az
    el_n = el_det + torch.randn(n, device=dev) * s_el
    r_n = r + torch.randn(n, device=dev) * s_r
    ce_n = torch.cos(el_n)
    p_cam_n = torch.stack(
      (
        r_n * ce_n * torch.cos(az_n),
        r_n * ce_n * torch.sin(az_n),
        r_n * torch.sin(el_n),
      ),
      dim=-1,
    )
    meas = head_pos + torch.einsum(
      "nij,nj->ni", head_rot, torch.einsum("ij,nj->ni", mount_rot, p_cam_n)
    )
    if self._anchor_drift_enabled:
      offset, rot = self._anchor_error()
      meas = torch.einsum("nij,nj->ni", rot, meas) + offset

    # J_sph = d(p_cam)/d(az, el, r); world covariance = M J D J^T M^T, M = R_head R_y.
    sa, ca = torch.sin(az), torch.cos(az)
    se, ce = torch.sin(el), torch.cos(el)
    J = torch.zeros((n, 3, 3), device=dev)
    J[:, 0, 0] = -r * ce * sa
    J[:, 1, 0] = r * ce * ca
    J[:, 0, 1] = -r * se * ca
    J[:, 1, 1] = -r * se * sa
    J[:, 2, 1] = r * ce
    J[:, 0, 2] = ce * ca
    J[:, 1, 2] = ce * sa
    J[:, 2, 2] = se
    ones = torch.ones_like(r)
    D = torch.diag_embed(torch.stack((s_az**2 * ones, s_el**2 * ones, s_r**2), dim=-1))
    M = head_rot @ mount_rot
    R_world = M @ (J @ D @ J.transpose(1, 2)) @ M.transpose(1, 2)
    R_world = R_world + 1.0e-8 * torch.eye(3, device=dev)

    # What the actor sees this step, before the pipeline delay.
    since_s = torch.clamp(self.cam_since_seen * self._kf_dt, max=2.0)
    if bool(cfg.camera_hold_last):
      held = self.cam_last
      az_out = torch.where(detected, az, held[:, 0])
      el_out = torch.where(detected, el, held[:, 1])
      r_out = torch.where(detected, r, held[:, 2])
      self.cam_last = torch.where(
        detected.unsqueeze(-1), torch.stack((az, el, r), dim=-1), held
      )
    else:
      az_out = torch.where(detected, az, torch.zeros_like(az))
      el_out = torch.where(detected, el, torch.zeros_like(el))
      r_out = torch.where(detected, r, torch.zeros_like(r))
    if not bool(cfg.camera_use_elevation):
      el_out = torch.zeros_like(el_out)
    obs_now = torch.stack(
      (az_out, el_out, r_out, detected.to(torch.float32), since_s), dim=-1
    )

    slot = self._cam_ptr
    self.cam_buf_obs[:, slot] = obs_now
    self.cam_buf_meas[:, slot] = meas
    self.cam_buf_R[:, slot] = R_world
    self.cam_buf_has[:, slot] = detected
    rows = torch.arange(n, device=dev)
    # Slots are written newest-first and the pointer walks backwards, so the sample from
    # ``delay`` steps ago sits at ptr + delay (modulo the buffer length).
    delayed = (slot + self.cam_delay) % self._cam_buf
    self.cam_obs = self.cam_buf_obs[rows, delayed]
    self._cam_ptr = (slot - 1) % self._cam_buf

    # Diagnostics: visible fraction over the in-flight window (launch -> save plane), and
    # the detector state when the save latched. Counting past the plane would dilute the
    # fraction with steps on which the ball is gone by construction.
    in_flight = (
      approaching
      & (ball_pos[:, 0] > float(cfg.catch_x) - 0.05)
      & (~self.block_flag)
    )
    self.cam_total_steps = self.cam_total_steps + in_flight.to(torch.float32)
    self.cam_seen_steps = self.cam_seen_steps + (detected & in_flight).to(torch.float32)
    self.cam_since_seen_at_save = torch.where(
      self.block_now, since_s, self.cam_since_seen_at_save
    )
    self.cam_out_of_view_at_save = torch.logical_or(
      self.cam_out_of_view_at_save, self.block_now & (~detected)
    )

    # Predict every step the ball is in flight, correct only with delayed detections.
    propagate = approaching if bool(cfg.camera_propagate_when_invisible) else in_view
    valid = propagate & self.kf_ready
    if bool(valid.any()):
      ids = valid.nonzero(as_tuple=False).squeeze(-1)
      # Blind steps widen the process noise. While the ball is out of view the model
      # (constant velocity + gravity) is never corrected, so the uncertainty has to grow
      # with the number of blind steps instead of staying at the 1e-6/1e-4 floor.
      blind = (self.cam_since_seen[ids] > 0.0).to(self.kf_sigma.dtype).unsqueeze(-1)
      q_step = torch.tensor(
        [
          float(cfg.camera_q_blind_pos),
          float(cfg.camera_q_blind_pos),
          float(cfg.camera_q_blind_pos),
          float(cfg.camera_q_blind_vel),
          float(cfg.camera_q_blind_vel),
          float(cfg.camera_q_blind_vel),
        ],
        device=dev,
        dtype=self.kf_sigma.dtype,
      )
      Q = self._kf_Q.unsqueeze(0) + torch.diag_embed(blind * q_step)
      self._kf_predict(ids, Q)
    has = valid & self.cam_buf_has[rows, delayed]
    if bool(has.any()):
      ids = has.nonzero(as_tuple=False).squeeze(-1)
      self._kf_correct(
        ids,
        self.cam_buf_meas[rows, delayed][ids],
        self.cam_buf_R[rows, delayed][ids],
      )

  def _update_kf_intercept(self, lag_steps: torch.Tensor | None = None) -> None:
    """Save-plane intercept and 1-sigma from the filter state.

    ``lag_steps`` propagates a per-env-lagged state to the current step; the camera
    branch runs its filter on the delayed sensor stream, so the reported prediction must
    be advanced by the same number of frames.
    """

    cfg = self.cfg
    dev = self.device
    mu, P = self.kf_mu, self.kf_P
    if lag_steps is not None and int(lag_steps.max()) > 0:
      mu = mu.clone()
      P = P.clone()
      for i in range(int(lag_steps.max())):
        step = lag_steps > i
        mu_next = mu @ self._kf_A.T + self._kf_g
        P_next = self._kf_A @ P @ self._kf_A.T + self._kf_Q
        mu = torch.where(step.unsqueeze(-1), mu_next, mu)
        P = torch.where(step.unsqueeze(-1).unsqueeze(-1), P_next, P)
    p, v = mu[:, :3], mu[:, 3:]
    vx = v[:, 0]
    valid = self.kf_ready & (vx < -0.1)
    if not bool(valid.any()):
      return
    vx_safe = torch.where(valid, vx, torch.full_like(vx, -1.0))
    t = (float(cfg.catch_x) - p[:, 0]) / vx_safe
    t = torch.clamp(t, 0.0, 2.0)
    y = p[:, 1] + v[:, 1] * t
    z = p[:, 2] + v[:, 2] * t - 0.5 * 9.81 * t * t
    J = torch.zeros((self.num_envs, 3, 6), device=dev)
    J[:, 0, 0] = -1.0 / vx_safe
    J[:, 0, 3] = (float(cfg.catch_x) - p[:, 0]) / torch.square(vx_safe)
    J[:, 1, 1] = 1.0
    J[:, 1, 4] = t
    J[:, 1, 0] = -v[:, 1] / vx_safe
    J[:, 1, 3] = v[:, 1] * t / vx_safe
    dzdt = v[:, 2] - 9.81 * t
    J[:, 2, 2] = 1.0
    J[:, 2, 5] = t
    J[:, 2, 0] = -dzdt / vx_safe
    J[:, 2, 3] = dzdt * t / vx_safe
    S = J @ P @ J.transpose(1, 2)
    sy = torch.sqrt(torch.clamp(S[:, 1, 1], min=1.0e-8))
    sz = torch.sqrt(torch.clamp(S[:, 2, 2], min=1.0e-8))
    st = torch.sqrt(torch.clamp(S[:, 0, 0], min=1.0e-8))
    origins = self._env.scene.env_origins
    trunk_local, trunk_rot = self._estimated_trunk_pose()
    plane = torch.stack(
      (torch.full_like(t, float(cfg.catch_x)), y, z), dim=-1
    )
    if self._anchor_drift_enabled and not self.imu_enabled:
      offset, rot = self._anchor_error()
      plane = torch.einsum("nji,nj->ni", rot, plane - offset)
    self.kf_plane_anchor = torch.where(
      valid.unsqueeze(-1), plane, self.kf_plane_anchor
    )
    pb = torch.einsum("nji,nj->ni", trunk_rot, plane - trunk_local)
    intercept = torch.stack((pb[:, 1], pb[:, 2], t), dim=-1)
    sig = torch.stack((sy, sz, st), dim=-1)
    self.kf_intercept = torch.where(valid.unsqueeze(-1), intercept, self.kf_intercept)
    self.kf_sigma = torch.where(valid.unsqueeze(-1), sig, self.kf_sigma)

  def kf_intercept_b(self) -> torch.Tensor:
    return self.kf_intercept

  def kf_sigma_yzt(self) -> torch.Tensor:
    return self.kf_sigma

  # ------------------------------------------------------------------ camera api

  def camera_observation(self) -> torch.Tensor:
    """Delayed detector frame ``[az, el, r, visible, since_seen_s]`` for the actor."""

    return self.cam_obs

  def camera_visible_fraction(self) -> torch.Tensor:
    """Fraction of in-flight steps (since launch) with a detection."""

    return self.cam_seen_steps / torch.clamp(self.cam_total_steps, min=1.0)

  def camera_since_seen_at_save(self) -> torch.Tensor:
    """Seconds since the last detection at the moment the save latched."""

    return self.cam_since_seen_at_save

  def camera_out_of_view_at_save(self) -> torch.Tensor:
    """1.0 if the ball was not detected on the save step."""

    return self.cam_out_of_view_at_save.to(torch.float32)

  def kf_debug_summary(self) -> dict:
    """Numbers behind the debug view, for logging next to the spheres."""

    if not bool(self.cfg.tracker_enabled):
      return {}
    err = torch.linalg.vector_norm(
      self.kf_plane_anchor[:, 1:3]
      - (self.target_pos_w - self._env.scene.env_origins)[:, 1:3],
      dim=-1,
    )
    return {
      "kf_plane_y": self.kf_plane_anchor[:, 1].mean().item(),
      "kf_plane_z": self.kf_plane_anchor[:, 2].mean().item(),
      "kf_sigma_y": self.kf_sigma[:, 0].mean().item(),
      "kf_sigma_z": self.kf_sigma[:, 1].mean().item(),
      "kf_plane_err": err.mean().item(),
    }


def t_star_cap(cfg) -> float:
  """Clamp for the time-to-plane observation (see ``t_star_cap`` in the command cfg)."""
  cap = getattr(cfg, "t_star_cap", None)
  return float(cap) if cap is not None else float(cfg.flight_time_range[1])


def _rotvec_to_matrix(vec: torch.Tensor) -> torch.Tensor:
  """Rodrigues formula for a batch of rotation vectors: (n, 3) -> (n, 3, 3)."""

  theta = torch.linalg.vector_norm(vec, dim=-1).clamp(min=1.0e-9)
  axis = vec / theta.unsqueeze(-1)
  x, y, z = axis.unbind(dim=-1)
  zero = torch.zeros_like(x)
  K = torch.stack(
    (
      torch.stack((zero, -z, y), dim=-1),
      torch.stack((z, zero, -x), dim=-1),
      torch.stack((-y, x, zero), dim=-1),
    ),
    dim=-2,
  )
  s = torch.sin(theta).unsqueeze(-1).unsqueeze(-1)
  c = (1.0 - torch.cos(theta)).unsqueeze(-1).unsqueeze(-1)
  eye = torch.eye(3, device=vec.device, dtype=vec.dtype).expand_as(K)
  return eye + s * K + c * (K @ K)


def _quat_to_matrix(quat: torch.Tensor) -> torch.Tensor:
  """Rotation matrix (body -> world) from a (w, x, y, z) quaternion."""

  w, x, y, z = quat.unbind(dim=-1)
  row0 = torch.stack(
    (1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)), dim=-1
  )
  row1 = torch.stack(
    (2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)), dim=-1
  )
  row2 = torch.stack(
    (2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)), dim=-1
  )
  return torch.stack((row0, row1, row2), dim=-2)


def _rot_y_matrix(angle: float, device: torch.device | None = None) -> torch.Tensor:
  """R_y(angle): camera frame -> head frame for a mount pitched down by ``angle``."""

  c, s = math.cos(angle), math.sin(angle)
  dtype = torch.float32
  return torch.tensor(
    [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], device=device, dtype=dtype
  )


def _rot_y_inverse(vec: torch.Tensor, angle: float) -> torch.Tensor:
  """Apply R_y(angle)^T to a batch of vectors, i.e. head frame -> camera frame."""

  c, s = math.cos(angle), math.sin(angle)
  x, y, z = vec.unbind(dim=-1)
  return torch.stack((c * x - s * z, y, s * x + c * z), dim=-1)
