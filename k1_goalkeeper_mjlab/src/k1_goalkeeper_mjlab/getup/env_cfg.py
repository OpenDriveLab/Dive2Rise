"""Reference-free K1 get-up task (no mocap).

Port of ``Mjlab-Getup-Flat-Booster-K1`` from 66Leslie/booster-mjlab (Apache-2.0):
the base ``make_getup_env_cfg`` plus its K1 overrides, folded into one function.

Differences from upstream, all deliberate:
* robot = our ``get_k1_entity_cfg`` (K1_22dof.xml, DC-motor torque-speed curve, foot
  friction, self-collision) instead of upstream's constant-torque position servos, so
  the policy sees the same actuator model as the goalkeeper tasks;
* body names follow our MJCF (``Trunk`` instead of ``torso``);
* target heights come from our ready pose with feet on the floor
  (trunk 0.547 m, hip pitch 0.470 m) minus ~3 mm;
* default pose (posture reward target, standing resets) is our goalkeeper ready pose,
  so a stood-up robot ends where the save policy starts;
* contact buffers sized like our tracking task.

Rewards: upright + trunk height + hip heights + posture (gated on upright) and
regularisers whose weights ramp up by curriculum, so early training may swing freely.
Resets: 60 % random fallen states (random orientation, random joints, dropped from
0.65 m, actions held for 50 steps while it lands), 40 % standing.
"""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.managers.action_manager import ActionTermCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab.viewer import ViewerConfig

from ..k1.robot_cfg import get_k1_entity_cfg
from . import mdp

TRUNK_BODY = "Trunk"
TRUNK_HEIGHT = 0.544
HIP_HEIGHT = 0.467
SETTLE_STEPS = 50


def make_k1_getup_env_cfg(play: bool = False, slow: bool = False) -> ManagerBasedRlEnvCfg:
  """``slow=True`` adds the v2 deployability terms, see ``_make_slow``."""
  actor_terms = {
    "base_ang_vel": ObservationTermCfg(
      func=mdp.base_ang_vel, noise=Unoise(n_min=-0.2, n_max=0.2)
    ),
    "projected_gravity": ObservationTermCfg(
      func=mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05)
    ),
    "joint_pos": ObservationTermCfg(
      func=mdp.joint_pos_rel,
      noise=Unoise(n_min=-0.03, n_max=0.03),
      params={"biased": True},
    ),
    "joint_vel": ObservationTermCfg(
      func=mdp.joint_vel_rel, noise=Unoise(n_min=-1.5, n_max=1.5)
    ),
    "actions": ObservationTermCfg(func=mdp.last_action),
  }
  critic_terms = {
    **actor_terms,
    "joint_pos": ObservationTermCfg(func=mdp.joint_pos_rel),
    "base_lin_vel": ObservationTermCfg(func=mdp.base_lin_vel),
  }
  observations = {
    "actor": ObservationGroupCfg(
      terms=actor_terms, concatenate_terms=True, enable_corruption=not play
    ),
    "critic": ObservationGroupCfg(
      terms=critic_terms, concatenate_terms=True, enable_corruption=False
    ),
  }

  actions: dict[str, ActionTermCfg] = {
    "joint_pos": mdp.SettleRelativeJointPositionActionCfg(
      entity_name="robot",
      actuator_names=(".*",),
      scale=0.6,
      settle_steps=SETTLE_STEPS,
    )
  }

  events = {
    "reset_fallen_or_standing": EventTermCfg(
      func=mdp.reset_fallen_or_standing,
      mode="reset",
      params={
        "fall_probability": 1.0 if play else 0.6,
        "fall_height": 0.65,
        "velocity_range": 0.5,
      },
    ),
    "encoder_bias": EventTermCfg(
      mode="startup",
      func=dr.encoder_bias,
      params={"asset_cfg": SceneEntityCfg("robot"), "bias_range": (-0.015, 0.015)},
    ),
    "base_com": EventTermCfg(
      mode="startup",
      func=dr.body_com_offset,
      params={
        "asset_cfg": SceneEntityCfg("robot", body_names=(TRUNK_BODY,)),
        "operation": "add",
        "ranges": {0: (-0.025, 0.025), 1: (-0.025, 0.025), 2: (-0.03, 0.03)},
      },
    ),
  }

  metrics = {
    "getup_success": MetricsTermCfg(
      func=mdp.getup_success,
      reduce="last",
      params={
        "desired_height": TRUNK_HEIGHT,
        "height_tolerance": 0.02,
        "orientation_threshold": 0.05,
      },
    ),
  }

  self_collision = ContactSensorCfg(
    name="self_collision",
    primary=ContactMatch(mode="subtree", pattern=TRUNK_BODY, entity="robot"),
    secondary=ContactMatch(mode="subtree", pattern=TRUNK_BODY, entity="robot"),
    fields=("found", "force"),
    reduce="none",
    num_slots=1,
    history_length=4,
  )

  def hip(side: str) -> RewardTermCfg:
    return RewardTermCfg(
      func=mdp.height_reward,
      weight=0.5,
      params={
        "desired_height": HIP_HEIGHT,
        "asset_cfg": SceneEntityCfg("robot", body_names=(f"{side}_Hip_Pitch",)),
      },
    )

  rewards = {
    "orientation": RewardTermCfg(func=mdp.orientation_reward, weight=1.0),
    "torso_height": RewardTermCfg(
      func=mdp.height_reward,
      weight=1.0,
      params={
        "desired_height": TRUNK_HEIGHT,
        "asset_cfg": SceneEntityCfg("robot", body_names=(TRUNK_BODY,)),
      },
    ),
    "left_hip_height": hip("Left"),
    "right_hip_height": hip("Right"),
    "posture": RewardTermCfg(
      func=mdp.gated_posture_reward,
      weight=1.0,
      params={
        "orientation_threshold": 0.01,
        "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
        "std": {
          r".*_Hip_Roll": 0.08,
          r".*_Hip_Yaw": 0.08,
          r".*_Hip_Pitch": 0.12,
          r".*_Knee_Pitch": 0.15,
          r".*_Ankle_Pitch": 0.2,
          r".*_Ankle_Roll": 0.2,
          r"(AAHead_yaw|Head_pitch)": 0.15,
          r"(.*_Shoulder.*|.*_Elbow.*)": 0.5,
        },
      },
    ),
    "self_collisions": RewardTermCfg(
      func=mdp.self_collision_cost,
      weight=-0.1,
      params={"sensor_name": self_collision.name},
    ),
    "action_rate_l2": RewardTermCfg(func=mdp.action_rate_l2, weight=-0.005),
    "joint_vel_l2": RewardTermCfg(func=mdp.joint_vel_l2, weight=0.0),
    "dof_pos_limits": RewardTermCfg(func=mdp.joint_pos_limits, weight=-1.0),
  }

  # K1 has no waist joint, so supine recovery needs large full-body swings; upstream
  # delays regularisation accordingly (steps are env steps = iterations * 24).
  curriculum = {
    "action_rate_weight": CurriculumTermCfg(
      func=mdp.reward_curriculum,
      params={
        "reward_name": "action_rate_l2",
        "stages": [
          {"step": 0, "weight": -0.005},
          {"step": 1500 * 24, "weight": -0.01},
          {"step": 2500 * 24, "weight": -0.03},
          {"step": 3500 * 24, "weight": -0.05},
          {"step": 4500 * 24, "weight": -0.08},
        ],
      },
    ),
    "joint_vel_weight": CurriculumTermCfg(
      func=mdp.reward_curriculum,
      params={
        "reward_name": "joint_vel_l2",
        "stages": [
          {"step": 0, "weight": 0.0},
          {"step": 2500 * 24, "weight": -0.002},
          {"step": 3500 * 24, "weight": -0.005},
          {"step": 4500 * 24, "weight": -0.008},
        ],
      },
    ),
  }

  terminations = {
    "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
    # Upstream K1 disables the energy cut (threshold inf); kept as a hook.
    "energy": TerminationTermCfg(
      func=mdp.energy_termination,
      params={"threshold": float("inf"), "settle_steps": SETTLE_STEPS},
    ),
  }

  cfg = ManagerBasedRlEnvCfg(
    scene=SceneCfg(
      terrain=TerrainEntityCfg(terrain_type="plane"),
      num_envs=1,
      extent=2.0,
      entities={"robot": get_k1_entity_cfg()},
      sensors=(self_collision,),
    ),
    observations=observations,
    actions=actions,
    commands={},
    events=events,
    rewards=rewards,
    terminations=terminations,
    curriculum=curriculum,
    metrics=metrics,
    viewer=ViewerConfig(
      origin_type=ViewerConfig.OriginType.ASSET_BODY,
      entity_name="robot",
      body_name=TRUNK_BODY,
      distance=1.5,
      elevation=-10.0,
      azimuth=90.0,
    ),
    sim=SimulationCfg(
      nconmax=80,
      njmax=500,
      mujoco=MujocoCfg(
        timestep=0.005,
        iterations=10,
        ls_iterations=20,
        impratio=10,
        cone="elliptic",
      ),
    ),
    decimation=4,
    episode_length_s=8.0,
  )
  if slow:
    _make_slow(cfg, play)
  return cfg


# v2: HoST-style action-bound curriculum + head contact / torque / rise-speed costs.
# Meant to be fine-tuned from a v1 checkpoint (same observation and action spaces).
SLOW_MIN_ACTION_SCALE = 0.15
SLOW_MAX_RISE_SPEED = 0.8


def _make_slow(cfg: ManagerBasedRlEnvCfg, play: bool) -> None:
  head = ContactSensorCfg(
    name="head_ground",
    primary=ContactMatch(mode="subtree", pattern="Head_1", entity="robot"),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found",),
    reduce="netforce",
    num_slots=1,
  )
  cfg.scene.sensors = tuple(cfg.scene.sensors) + (head,)
  cfg.rewards["head_ground"] = RewardTermCfg(
    func=mdp.body_ground_contact_cost,
    weight=-5.0,
    params={"sensor_name": head.name, "settle_steps": SETTLE_STEPS},
  )
  cfg.rewards["torque_ratio"] = RewardTermCfg(func=mdp.torque_ratio_cost, weight=-5.0)
  cfg.rewards["rise_speed"] = RewardTermCfg(
    func=mdp.trunk_rise_speed_cost,
    weight=-10.0,
    params={"max_speed": SLOW_MAX_RISE_SPEED},
  )
  # Start from v1's final regularisation instead of re-running its ramp.
  cfg.rewards["action_rate_l2"].weight = -0.08
  cfg.rewards["joint_vel_l2"].weight = -0.008
  cfg.curriculum = {}
  if play:
    cfg.actions["joint_pos"].scale = SLOW_MIN_ACTION_SCALE
  else:
    cfg.curriculum["action_bound"] = CurriculumTermCfg(
      func=mdp.action_bound_curriculum,
      params={
        "action_name": "joint_pos",
        "max_scale": 0.6,
        "min_scale": SLOW_MIN_ACTION_SCALE,
        "delta": 0.012,
        "desired_height": TRUNK_HEIGHT,
      },
    )
