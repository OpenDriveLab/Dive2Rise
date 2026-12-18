"""Environment configuration for the K1 jump-save specialist."""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab.viewer import ViewerConfig

from dataclasses import dataclass

from ..mdp import commands as cmd_mdp
from ..mdp import metrics as metrics_mdp
from ..mdp import observations as obs_mdp
from ..mdp import rewards as rew_mdp
from ..mdp import terminations as term_mdp
from .robot_cfg import get_ball_entity_cfg, get_k1_entity_cfg

# Landing-safety thresholds, shared by the reward terms and the landing gate.
#
# Calibration: a 19.7 kg robot dropping 0.15 m reaches 1.7 m/s; absorbing that over a
# 0.15 m knee crouch gives ~380 N average and a 700-900 N peak. A stiff (0.05 m) landing
# peaks around 1200-1400 N. 650 N would have gated out every clean landing, so the knee
# point is 1100 N with a forgiving below-threshold shape (see rewards.landing_gate).
MAX_SUPPORT_FORCE_N = 1100.0
MIN_IMPACT_KNEE_PITCH = 0.45
KNEE_TOLERANCE = 0.08
IMPACT_VZ_LIMIT = 2.0
SAVE_WINDOW_END = 35
IMPACT_WINDOW_END = 12
POST_SAVE_HOLD_STEPS = 45
ACTOR_HISTORY = 10

FEET = r"^(left_foot_link|right_foot_link)$"
SUPPORT = r"^(Trunk|Head_1|Head_2|left_hand_link|right_hand_link|Left_Shank|Right_Shank|left_foot_link|right_foot_link)$"


def _sensors() -> tuple[ContactSensorCfg, ...]:
  feet = ContactSensorCfg(
    name="feet_ground_contact",
    primary=ContactMatch(mode="subtree", pattern=FEET, entity="robot"),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
    track_air_time=True,
  )
  support = ContactSensorCfg(
    name="support_contact",
    primary=ContactMatch(mode="subtree", pattern=SUPPORT, entity="robot"),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
  )
  return (feet, support)


def _observations(kf: bool = False) -> dict[str, ObservationGroupCfg]:
  command_params = {"command_name": "shot"}
  # Terms shared by every variant. The KF variant replaces the two ball terms with the
  # filter's explicit prediction, so the actor never sees the ball's coordinates.
  base_terms = {
    "base_ang_vel": ObservationTermCfg(
      func=obs_mdp.base_ang_vel_b,
      params=command_params,
      noise=Unoise(n_min=-0.05, n_max=0.05),
    ),
    "projected_gravity": ObservationTermCfg(
      func=obs_mdp.projected_gravity_b,
      params=command_params,
      noise=Unoise(n_min=-0.05, n_max=0.05),
    ),
    "joint_pos": ObservationTermCfg(
      func=envs_mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01)
    ),
    "joint_vel": ObservationTermCfg(
      func=envs_mdp.joint_vel_rel, noise=Unoise(n_min=-0.075, n_max=0.075)
    ),
    "actions": ObservationTermCfg(func=envs_mdp.last_action),
  }
  if kf:
    # [sigma 3 | intercept 3]; the last three are the router's.
    actor_terms = {**base_terms}
    actor_terms["kf_sigma"] = ObservationTermCfg(
      func=obs_mdp.kf_sigma_yzt, params=command_params
    )
    actor_terms["kf_intercept"] = ObservationTermCfg(
      func=obs_mdp.kf_intercept_yzt, params=command_params
    )
  else:
    actor_terms = {
      **base_terms,
      "ball_pos_b": ObservationTermCfg(
        func=obs_mdp.ball_pos_b,
        params=command_params,
        noise=Unoise(n_min=-0.02, n_max=0.02),
      ),
      "ball_vel_b": ObservationTermCfg(
        func=obs_mdp.ball_vel_b,
        params=command_params,
        noise=Unoise(n_min=-0.05, n_max=0.05),
      ),
    }
  # The critic always sees the true ball state: it is the value function, not perception.
  critic_terms = {
    **base_terms,
    "ball_pos_b": ObservationTermCfg(func=obs_mdp.ball_pos_b, params=command_params),
    "ball_vel_b": ObservationTermCfg(func=obs_mdp.ball_vel_b, params=command_params),
  }
  return {
    # 10-frame history on the actor only: 78 x 10 = 780, matching the deploy contract.
    # The circular buffer flattens oldest -> newest, so the last 6 dims are the newest
    # ball prediction (KF variant) or ball position/velocity (baseline), which is what
    # the region router reads.
    "actor": ObservationGroupCfg(actor_terms, enable_corruption=True, history_length=ACTOR_HISTORY),
    "critic": ObservationGroupCfg(critic_terms, enable_corruption=False),
  }


def _rewards() -> dict[str, RewardTermCfg]:
  command_name = "shot"
  gate = {
    "command_name": command_name,
    "max_force": MAX_SUPPORT_FORCE_N,
    "min_knee_pitch": MIN_IMPACT_KNEE_PITCH,
    "knee_tolerance": KNEE_TOLERANCE,
  }
  return {
    # One-shot save signal. Deliberately the only terminal reward: the latched
    # "success" term in the Isaac task paid its weight on every post-save step and
    # dominated everything once the post-save hold was lengthened.
    "stop_ball": RewardTermCfg(
      func=rew_mdp.stop_ball, weight=500.0, params={"command_name": command_name}
    ),
    # Vertical takeoff is not achievable on this hardware (torque-speed limited); keep a
    # small weight so a hop is still mildly rewarded, and move the budget to the dive.
    "jump_height": RewardTermCfg(
      func=rew_mdp.jump_height,
      weight=5.0,
      params={
        **gate,
        "min_gain": 0.05,
        "start_step": 0,
        "end_step": SAVE_WINDOW_END,
      },
    ),
    "jump_height_bonus": RewardTermCfg(
      func=rew_mdp.jump_height_bonus,
      weight=8.0,
      params={
        **gate,
        "bonus_margin": 0.08,
        "start_step": 0,
        "end_step": SAVE_WINDOW_END,
      },
    ),
    "lateral_dive": RewardTermCfg(
      func=rew_mdp.lateral_dive,
      weight=25.0,
      params={
        **gate,
        "min_gain": 0.10,
        "start_step": 0,
        "end_step": SAVE_WINDOW_END,
      },
    ),
    "hand_reach": RewardTermCfg(
      func=rew_mdp.hand_reach,
      weight=8.0,
      params={"command_name": command_name, "sigma": 8.0},
    ),
    "hand_extension": RewardTermCfg(
      func=rew_mdp.hand_extension,
      weight=3.0,
      params={"command_name": command_name, "elbow_scale": 0.60, "roll_target": 1.50},
    ),
    "hand_span": RewardTermCfg(
      func=rew_mdp.hand_span,
      weight=2.5,
      params={
        "command_name": command_name,
        "span_min": 0.30,
        "span_target": 0.85,
        "far_hand_target": 0.30,
      },
    ),
    "landing_knee_flexion": RewardTermCfg(
      func=rew_mdp.landing_knee_flexion,
      weight=-15.0,
      params={
        "command_name": command_name,
        "min_knee_pitch": MIN_IMPACT_KNEE_PITCH,
        "start_step": 0,
        "end_step": IMPACT_WINDOW_END,
      },
    ),
    "landing_impact_speed": RewardTermCfg(
      func=rew_mdp.landing_impact_speed,
      weight=-15.0,
      params={"command_name": command_name, "max_vz": IMPACT_VZ_LIMIT},
    ),
    "landing_force": RewardTermCfg(
      func=rew_mdp.landing_force,
      weight=-60.0,
      params={
        "command_name": command_name,
        "max_force": MAX_SUPPORT_FORCE_N,
        "start_step": 0,
        "end_step": SAVE_WINDOW_END,
      },
    ),
    "tilt": RewardTermCfg(
      func=rew_mdp.tilt_cost, weight=-0.5, params={"command_name": command_name}
    ),
    "feet_slip": RewardTermCfg(
      func=rew_mdp.feet_slip,
      weight=-0.5,
      params={"command_name": command_name, "speed_threshold": 0.2},
    ),
    "action_rate_l2": RewardTermCfg(func=envs_mdp.action_rate_l2, weight=-0.008),
    "joint_pos_limits": RewardTermCfg(
      func=envs_mdp.joint_pos_limits,
      weight=-10.0,
      params={"asset_cfg": SceneEntityCfg("robot", joint_names=(".*",))},
    ),
  }


def _terminations() -> dict[str, TerminationTermCfg]:
  return {
    "time_out": TerminationTermCfg(func=envs_mdp.time_out, time_out=True),
    "post_save_done": TerminationTermCfg(
      func=term_mdp.post_save_done,
      params={"command_name": "shot", "hold_steps": POST_SAVE_HOLD_STEPS},
    ),
    "bad_orientation": TerminationTermCfg(
      func=term_mdp.bad_orientation,
      params={"command_name": "shot", "threshold": 0.85, "allow_after_shot": True},
    ),
    "robot_too_low": TerminationTermCfg(
      func=term_mdp.robot_too_low,
      params={"command_name": "shot", "min_height": 0.32},
    ),
  }


def _metrics() -> dict[str, MetricsTermCfg]:
  command_name = "shot"

  def term(func, reduce: str) -> MetricsTermCfg:
    return MetricsTermCfg(func=func, params={"command_name": command_name}, reduce=reduce)

  return {
    "root_gain_m": term(metrics_mdp.root_gain_m, "max"),
    "airborne_steps": term(metrics_mdp.airborne_steps, "mean"),
    # This flag latches True on the save and stays True for the rest of the episode, so a
    # step-mean reports "fraction of post-save steps that are airborne", not "fraction of
    # saves that are airborne". It read 38% / 88% when the true per-episode values were
    # 85% / 100%. Use "last" so the logged number is the episode indicator.
    "airborne_at_save": term(metrics_mdp.airborne_at_save, "last"),
    "hand_span_m": term(metrics_mdp.hand_span_m, "mean"),
    "impact_knee_pitch": term(metrics_mdp.impact_knee_pitch, "max"),
    "impact_speed_mps": term(metrics_mdp.impact_speed_mps, "max"),
    "peak_support_force_n": term(metrics_mdp.peak_support_force_n, "max"),
    "success": term(metrics_mdp.success, "last"),
    "jump_lead_time_s": term(metrics_mdp.jump_lead_time_s, "max"),
    # The height curriculum is gated on the SAVE rate (not on jumping); exposing it makes
    # the gate observable against ``success_rate_threshold`` on the command cfg.
    "curriculum_rate_left": term(metrics_mdp.curriculum_rate_left, "max"),
    "curriculum_rate_right": term(metrics_mdp.curriculum_rate_right, "max"),
    "band_top_m": term(metrics_mdp.band_top_m, "last"),
  }


@dataclass(frozen=True)
class SmoothCfg:
  """Training-variant switches layered on the KF jump-save task (one instance per arm).

  Started as the sim-to-real smoothness ablation and grew one section per round; every
  default is "off", so ``SmoothCfg()`` is the KF task plus smoothness metrics. Arms are
  defined in ``k1/arms.py``; ``_apply_smooth`` below maps each section onto the env cfg.
  Phase-weight tuples are always (idle, pre_decision, action, post_save); need-scale tuples
  are (reach, full, floor): 1 with no lateral need -> ``floor`` at ``full`` m of need.
  """

  # --- rounds 1-3: switches -------------------------------------------------------------
  # penalties : phase-weighted joint vel / acc / action-rate / torque / power costs,
  #             ready-pose reward while idle (and lightly pre-decision).
  # idle      : random launch delay; the actor sees the zero (no-ball) observation.
  # need      : dive/far-arm rewards scaled by the shot's lateral need + excess-travel cost.
  penalties: bool = False
  idle: bool = False
  need: bool = False

  # --- phase-weighted whole-body smoothness (penalties) ----------------------------------
  # Calibrated on KF@5500 (sum qd^2: pre 773, action 795, post 353). Pre-decision is kept
  # light so far shots can still start the dive early.
  phase_weights: tuple[float, float, float, float] = (1.0, 0.3, 0.05, 0.5)
  decision_time: float = 0.45
  settle_steps: int = 15
  w_joint_vel: float = -0.01
  w_joint_acc: float = -1.0e-6
  w_action_rate: float = -0.1
  w_torque: float = -2.0e-4
  w_power: float = -2.0e-3
  w_ready_pose: float = 2.0

  # --- idle wait phase (idle) -------------------------------------------------------------
  launch_delay_prob: float = 0.6
  launch_delay_range_s: tuple[float, float] = (0.3, 2.0)
  # Robot pinned while waiting (matches deploy ARMED hold; the ready pose is not passively
  # stable past ~1.5 s with zero action).
  hold_robot: bool = True

  # --- lateral need (need) ----------------------------------------------------------------
  reach: float = 0.50
  excess_margin: float = 0.15
  w_excess_lateral: float = -20.0

  # --- rounds 4-6: arm-only regularisers (arm_extra) -------------------------------------
  # Joint acc + action rate only (not velocity), so fast reaching stays free and only
  # jerky / looping arm motion pays. Phase weights mainly hit the action phase.
  arm_extra: bool = False
  arm_joint_names: tuple[str, ...] = (".*_Shoulder_Pitch", ".*_Shoulder_Roll", ".*_Elbow_Pitch", ".*_Elbow_Yaw")
  arm_phase_weights: tuple[float, float, float, float] = (0.0, 0.3, 1.0, 0.3)
  w_arm_acc: float = -2.0e-6
  w_arm_action_rate: float = -0.3
  arm_need_scale: tuple[float, float, float] | None = None  # None = uniform

  # --- rounds 8-10: AMP style reward (amp/style_reward.py) -------------------------------
  # 0 = off. ``amp_params`` are (name, value) overrides of AmpParams (tuple of pairs keeps
  # the dataclass hashable).
  amp_weight: float = 0.0
  amp_params: tuple[tuple[str, object], ...] = ()

  # --- rounds 10-11: shot distribution ----------------------------------------------------
  # Flight-time range override (slower balls) and a fixed t* observation clamp, so the
  # policy's observation scale does not change when an eval narrows the flight range.
  flight_time_range: tuple[float, float] | None = None
  t_star_cap: float | None = None
  # Share of training shots drawn from the fast band (0.65-0.85 s) on top of flight_time_range.
  flight_fast_frac: float = 0.0

  # --- round 11: step before the dive -----------------------------------------------------
  # Step window (t_min s to plane, reach m): lift the pre-decision whole-body penalties and
  # ready-pose pull when there is time to step and the ball is outside standing reach.
  step_free: tuple[float, float] | None = None
  # Pre-dive shift reward weight (rew_mdp.pre_dive_shift); uses step_free's window.
  w_pre_dive_shift: float = 0.0

  # --- round 12: end-effector shake -------------------------------------------------------
  # Hand acceleration around the trunk, trunk frame, phase-weighted and need-scaled.
  w_hand_acc: float = 0.0
  hand_acc_phase_weights: tuple[float, float, float, float] = (0.0, 1.0, 1.0, 1.0)
  hand_acc_need_scale: tuple[float, float, float] | None = (0.5, 0.6, 0.3)

  # --- round 13: ball heights below the head ----------------------------------------------
  # Jump rewards only for balls above head height (gate z0 -> z1 ramp), and a cost on feet
  # lifted beyond what the ball needs.
  jump_height_gate: tuple[float, float] | None = None
  w_foot_lift: float = 0.0


def _phase_params(smooth: SmoothCfg) -> dict:
  return {
    "command_name": "shot",
    "phase_weights": smooth.phase_weights,
    "decision_time": smooth.decision_time,
    "settle_steps": smooth.settle_steps,
  }


def _add_smoothness_terms(cfg: ManagerBasedRlEnvCfg, smooth: SmoothCfg) -> None:
  """Whole-body phase-weighted costs + ready pose (penalties), arm-only costs (arm_extra)."""

  phase = _phase_params(smooth)
  # Whole-body pre-decision terms get the step window; the arm-only terms do not.
  body_phase = {**phase, "step_free": smooth.step_free}
  if smooth.penalties:
    for name, func, weight in (
      ("smooth_joint_vel", rew_mdp.phased_joint_vel_l2, smooth.w_joint_vel),
      ("smooth_joint_acc", rew_mdp.phased_joint_acc_l2, smooth.w_joint_acc),
      ("smooth_action_rate", rew_mdp.phased_action_rate_l2, smooth.w_action_rate),
      ("smooth_torque", rew_mdp.phased_torque_l2, smooth.w_torque),
      ("smooth_power", rew_mdp.phased_power, smooth.w_power),
    ):
      cfg.rewards[name] = RewardTermCfg(func=func, weight=weight, params=dict(body_phase))
    # Ready pose only while there is nothing to react to (idle, and lightly pre-decision).
    cfg.rewards["ready_pose"] = RewardTermCfg(
      func=rew_mdp.ready_posture,
      weight=smooth.w_ready_pose,
      params={**body_phase, "std": 0.25, "phase_weights": (1.0, 0.3, 0.0, 0.0)},
    )
  if smooth.arm_extra:
    arm = {**phase, "phase_weights": smooth.arm_phase_weights, "joint_names": smooth.arm_joint_names,
           "need_scale": smooth.arm_need_scale}
    cfg.rewards["arm_joint_acc"] = RewardTermCfg(
      func=rew_mdp.phased_joint_acc_l2, weight=smooth.w_arm_acc, params=dict(arm)
    )
    cfg.rewards["arm_action_rate"] = RewardTermCfg(
      func=rew_mdp.phased_action_rate_l2, weight=smooth.w_arm_action_rate, params=dict(arm)
    )


def _add_amp(cfg: ManagerBasedRlEnvCfg, smooth: SmoothCfg) -> None:
  """AMP style reward (discriminator lives inside the reward term) + its metrics."""

  if smooth.amp_weight <= 0.0:
    return
  from ..amp.style_reward import amp_metric, amp_style

  cfg.rewards["amp_style"] = RewardTermCfg(
    func=amp_style, weight=smooth.amp_weight, params={"command_name": "shot", **dict(smooth.amp_params)}
  )
  for key in ("style", "d_ref", "d_pol", "acc", "gp", "zero"):
    cfg.metrics[f"amp_{key}"] = MetricsTermCfg(
      func=amp_metric, params={"command_name": "shot", "key": key}, reduce="mean"
    )


def _set_shot_distribution(cfg: ManagerBasedRlEnvCfg, smooth: SmoothCfg) -> None:
  """Ball flight-time range / fast-ball mixture, and the idle wait before the shot."""

  shot = cfg.commands["shot"]
  if smooth.flight_time_range is not None:
    shot.flight_time_range = tuple(smooth.flight_time_range)
  if smooth.t_star_cap is not None:
    shot.t_star_cap = float(smooth.t_star_cap)
  shot.flight_fast_frac = float(smooth.flight_fast_frac)
  if smooth.idle:
    shot.launch_delay_prob = smooth.launch_delay_prob
    shot.launch_delay_range_s = smooth.launch_delay_range_s
    shot.launch_hold_robot = smooth.hold_robot
    # Room for the longest wait + flight + post-save hold.
    cfg.episode_length_s = max(cfg.episode_length_s, 5.0 + smooth.launch_delay_range_s[1])


def _add_step_terms(cfg: ManagerBasedRlEnvCfg, smooth: SmoothCfg) -> None:
  """Pre-dive lateral shift reward inside the step window."""

  if smooth.w_pre_dive_shift == 0.0:
    return
  assert smooth.step_free is not None, "pre_dive_shift needs step_free"
  t_min, reach = smooth.step_free
  cfg.rewards["pre_dive_shift"] = RewardTermCfg(
    func=rew_mdp.pre_dive_shift, weight=smooth.w_pre_dive_shift,
    params={"command_name": "shot", "t_min": t_min, "reach": reach},
  )


def _add_need_terms(cfg: ManagerBasedRlEnvCfg, smooth: SmoothCfg) -> None:
  """Scale dive / hand-span rewards by lateral need; charge travel beyond it."""

  if not smooth.need:
    return
  cfg.rewards["lateral_dive"].params["need_reach"] = smooth.reach
  cfg.rewards["hand_span"].params["need_reach"] = smooth.reach
  cfg.rewards["excess_lateral"] = RewardTermCfg(
    func=rew_mdp.excess_lateral,
    weight=smooth.w_excess_lateral,
    params={"command_name": "shot", "reach": smooth.reach, "margin": smooth.excess_margin},
  )


def _add_hand_acc(cfg: ManagerBasedRlEnvCfg, smooth: SmoothCfg) -> None:
  if smooth.w_hand_acc == 0.0:
    return
  cfg.rewards["hand_acc"] = RewardTermCfg(
    func=rew_mdp.hand_acc_trunk, weight=smooth.w_hand_acc,
    params={"command_name": "shot", "phase_weights": smooth.hand_acc_phase_weights,
            "decision_time": smooth.decision_time, "settle_steps": smooth.settle_steps,
            "need_scale": smooth.hand_acc_need_scale},
  )


def _add_height_terms(cfg: ManagerBasedRlEnvCfg, smooth: SmoothCfg) -> None:
  """Round 13: jump-reward height gate, foot-lift excess cost."""

  if smooth.jump_height_gate is not None:
    for name in ("jump_height", "jump_height_bonus"):
      cfg.rewards[name].params["height_gate"] = tuple(smooth.jump_height_gate)
  if smooth.w_foot_lift != 0.0:
    cfg.rewards["foot_lift"] = RewardTermCfg(
      func=rew_mdp.foot_lift_excess, weight=smooth.w_foot_lift, params={"command_name": "shot"},
    )


def _add_smooth_metrics(cfg: ManagerBasedRlEnvCfg) -> None:
  def term(func, reduce: str) -> MetricsTermCfg:
    return MetricsTermCfg(func=func, params={"command_name": "shot"}, reduce=reduce)

  cfg.metrics["joint_vel_sq"] = term(metrics_mdp.joint_vel_sq, "mean")
  cfg.metrics["idle_joint_vel_sq"] = term(metrics_mdp.idle_joint_vel_sq, "mean")
  cfg.metrics["action_rate_sq"] = term(metrics_mdp.action_rate_sq, "mean")
  cfg.metrics["mech_power_w"] = term(metrics_mdp.mech_power_w, "mean")
  cfg.metrics["excess_lateral_m"] = term(metrics_mdp.excess_lateral_m, "last")


def _apply_smooth(cfg: ManagerBasedRlEnvCfg, smooth: SmoothCfg) -> None:
  """Layer one training variant onto the KF task. Call order fixes the reward-term order."""

  _add_smoothness_terms(cfg, smooth)
  _add_amp(cfg, smooth)
  _set_shot_distribution(cfg, smooth)
  _add_step_terms(cfg, smooth)
  _add_need_terms(cfg, smooth)
  _add_hand_acc(cfg, smooth)
  _add_height_terms(cfg, smooth)
  _add_smooth_metrics(cfg)


def make_jump_save_env_cfg(
  play: bool = False,
  *,
  kf_obs: bool = False,
  smooth: SmoothCfg | None = None,
) -> ManagerBasedRlEnvCfg:
  """Build the jump-save environment configuration.

  ``kf_obs=True`` (used by every released task): the actor sees the ball tracker's predicted
  intercept and its uncertainty instead of the ball state. ``smooth`` layers the training
  recipe (``k1/arms.py``) on top.
  """

  cfg = ManagerBasedRlEnvCfg(
    scene=SceneCfg(
      terrain=TerrainEntityCfg(terrain_type="plane"),
      num_envs=4096,
      env_spacing=4.0,
      sensors=_sensors(),
    ),
    observations=_observations(kf=kf_obs),
    actions={
      "joint_pos": JointPositionActionCfg(
        entity_name="robot",
        actuator_names=(".*",),
        scale=0.25,  # replaced per-actuator below
        use_default_offset=True,
      )
    },
    commands={
      "shot": cmd_mdp.JumpSaveCommandCfg(
        robot_name="robot",
        ball_name="ball",
        foot_sensor_name="feet_ground_contact",
        support_sensor_name="support_contact",
        # Only resample on reset: the shot must not change mid-episode.
        resampling_time_range=(1.0e9, 1.0e9),
        # Debug spheres (save target + KF prediction) are cheap and only useful in the
        # viewer, so keep them off during training.
        debug_vis=bool(play),
      )
    },
    events={
      "reset_base": EventTermCfg(
        func=envs_mdp.reset_root_state_uniform,
        mode="reset",
        params={"pose_range": {}, "velocity_range": {}},
      ),
      "reset_robot_joints": EventTermCfg(
        func=envs_mdp.reset_joints_by_offset,
        mode="reset",
        params={
          "position_range": (0.0, 0.0),
          "velocity_range": (0.0, 0.0),
          "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
        },
      ),
    },
    rewards=_rewards(),
    terminations=_terminations(),
    metrics=_metrics(),
    curriculum={},
    viewer=ViewerConfig(
      origin_type=ViewerConfig.OriginType.ASSET_BODY,
      entity_name="robot",
      body_name="Trunk",
      distance=3.0,
      elevation=-10.0,
      azimuth=120.0,
    ),
    sim=SimulationCfg(
      nconmax=55,
      njmax=400,
      mujoco=MujocoCfg(
        timestep=0.005,
        iterations=10,
        ls_iterations=20,
        impratio=10,
        cone="elliptic",
      ),
    ),
    decimation=4,
    episode_length_s=5.0,
  )

  cfg.scene.entities = {
    "robot": get_k1_entity_cfg(),
    "ball": get_ball_entity_cfg(),
  }

  joint_pos_action = cfg.actions["joint_pos"]
  assert isinstance(joint_pos_action, JointPositionActionCfg)
  from .constants import action_scale

  joint_pos_action.scale = action_scale()

  if kf_obs:
    # The actor only sees the tracker's prediction; the critic keeps the clean state.
    cfg.commands["shot"].tracker_enabled = True
    # Train and play must agree: the IMU-anchor model is part of the sensor, not a
    # training-only trick, and it used to be enabled by CLI flag only.
    cfg.commands["shot"].imu_enabled = True
    cfg.metrics["kf_err_m"] = MetricsTermCfg(
      func=metrics_mdp.kf_intercept_error,
      params={"command_name": "shot"},
      reduce="mean",
    )
    # Decision-moment error: not polluted by the post-plane steps (see the metric doc).
    cfg.metrics["kf_err_0p2"] = MetricsTermCfg(
      func=metrics_mdp.kf_intercept_error_at_decision,
      params={"command_name": "shot"},
      reduce="mean",
    )

  if smooth is not None:
    _apply_smooth(cfg, smooth)

  if play:
    cfg.episode_length_s = max(10.0, cfg.episode_length_s)
    cfg.observations["actor"].enable_corruption = False
    # Play/eval must see the true ball state and intercept, not a sampled estimate.
    cfg.commands["shot"].prediction_noise_enabled = False
    cfg.commands["shot"].ball_noise_enabled = False
    # Show the distribution the current policy was trained on, not the *initial* curriculum
    # (0.90 m / 0.88-1.03 m). Without this, `k1-play` silently shows the easy-day shots.
    shot = cfg.commands["shot"]
    shot.max_abs_y = 1.35
    shot.height_band = (1.05, 1.20)
    shot.band_max = 1.20
    shot.band_step = 0.0
    shot.lateral_cap = 1.35
    shot.curriculum_interval_steps = 10**9

  return cfg


def without_amp(cfg: ManagerBasedRlEnvCfg) -> ManagerBasedRlEnvCfg:
  """Drop the AMP style reward and its metrics from a save env cfg, in place.

  The style reward builds its discriminator reference from the retargeted motion library
  (``amp/motion_lib.py``), which is not shipped. Rollouts that do not train (evaluation,
  scene export, parity checks) do not need it: rewards never reach the policy's observations
  or actions, so removing the term does not change the dynamics (only the torch random stream,
  because the discriminator is no longer initialised, so sampled shots differ by seed).
  """

  cfg.rewards.pop("amp_style", None)
  for key in [k for k in cfg.metrics if k.startswith("amp_")]:
    cfg.metrics.pop(key)
  # Save-K1's training schedule ramps the style weight (``schedule_amp_style``).
  for key in [k for k, t in cfg.curriculum.items() if (t.params or {}).get("reward_name") == "amp_style"]:
    cfg.curriculum.pop(key)
  return cfg
