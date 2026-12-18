"""Register the official SuperMimic tasks for the Booster K1.

The official package (HybridRobotics/supermimic + mjlab_research) only ships G1 tasks:
``gencoord_env_cfg()`` = mjlab_research's G1 BeyondMimic tracking cfg + SuperMimic's
actor / full_state / goal observation groups + a few edits. Here the same edits are
applied on top of a K1 tracking cfg built from mjlab_research's ``make_tracking_env_cfg``
with the K1 robot of this repository (``k1_goalkeeper_mjlab/src/k1_goalkeeper_mjlab/k1/robot_cfg.py``,
loaded from its file so the rest of that package -- and its task registrations -- is not imported).

K1-specific choices: 14 tracked bodies, Trunk anchor (= root, so the official ``anchor = root`` override is a
no-op), K1 action scale, foot geoms for friction DR, larger contact buffers (lying on
the ground). K1 has a gyro but no velocimeter, so the critic's velocities read the root
state; the actor's gyro reads ``robot/angular-velocity`` exactly like the official actor
reads ``robot/imu_ang_vel`` on G1.

Task IDs: ``SuperMimic-GenCoord-K1``, ``SuperMimic-MaxCoord-K1``.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import mjlab.envs.mdp as mdp
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers import ObservationTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.registry import load_rl_cfg, register_mjlab_task
from mjlab.tasks.tracking.mdp import MotionCommandCfg
from mjlab.tasks.tracking.tracking_env_cfg import make_tracking_env_cfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise

import supermimic.tasks  # noqa: F401  (registers the G1 base task we borrow rl_cfg from)
from supermimic.tasks import env_cfgs as sm

REPO = Path(__file__).resolve().parents[1]
_K1_DIR = REPO / "k1_goalkeeper_mjlab/src/k1_goalkeeper_mjlab/k1"
DEFAULT_MOTION = str(REPO / "supermimic_k1/motions/bones6/*.npz")

TRACKED_BODIES = (
  "Trunk", "Head_2",
  "Left_Hip_Roll", "Left_Shank", "left_foot_link",
  "Right_Hip_Roll", "Right_Shank", "right_foot_link",
  "Left_Arm_2", "Left_Arm_3", "left_hand_link",
  "Right_Arm_2", "Right_Arm_3", "right_hand_link",
)
EE_BODIES = ("left_foot_link", "right_foot_link", "left_hand_link", "right_hand_link")
GYRO = "robot/angular-velocity"


def _load_k1_robot_module():
  """Import k1/constants.py + k1/robot_cfg.py as a private package (no k1/__init__)."""
  pkg = "_k1_robot"
  if f"{pkg}.robot_cfg" in sys.modules:
    return sys.modules[f"{pkg}.robot_cfg"]
  mod = types.ModuleType(pkg)
  mod.__path__ = [str(_K1_DIR)]
  sys.modules[pkg] = mod
  for name in ("constants", "robot_cfg"):
    spec = importlib.util.spec_from_file_location(f"{pkg}.{name}", _K1_DIR / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules[f"{pkg}.{name}"] = m
    spec.loader.exec_module(m)
  return sys.modules[f"{pkg}.robot_cfg"]


def k1_tracking_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """mjlab_research BeyondMimic tracking on K1 (analogue of unitree_g1_flat_tracking_env_cfg)."""
  robot = _load_k1_robot_module()
  constants = sys.modules["_k1_robot.constants"]

  cfg = make_tracking_env_cfg()
  cfg.scene.entities = {"robot": robot.get_k1_entity_cfg()}
  cfg.scene.sensors = (
    ContactSensorCfg(
      name="self_collision",
      primary=ContactMatch(mode="subtree", pattern="Trunk", entity="robot"),
      secondary=ContactMatch(mode="subtree", pattern="Trunk", entity="robot"),
      fields=("found", "force"),
      reduce="none",
      num_slots=1,
      history_length=4,
    ),
  )
  cfg.sim.nconmax = 80
  cfg.sim.njmax = 500

  act = cfg.actions["joint_pos"]
  assert isinstance(act, JointPositionActionCfg)
  act.scale = constants.action_scale()

  # Critic: no velocimeter on K1 -> root-link state.
  critic = cfg.observations["critic"].terms
  critic["base_lin_vel"] = ObservationTermCfg(func=mdp.base_lin_vel)
  critic["base_ang_vel"] = ObservationTermCfg(func=mdp.base_ang_vel)

  motion = cfg.commands["motion"]
  assert isinstance(motion, MotionCommandCfg)
  motion.motion_file = DEFAULT_MOTION
  motion.anchor_body_name = "Trunk"
  motion.body_names = TRACKED_BODIES

  cfg.events["foot_friction"].params["asset_cfg"].geom_names = (
    r"^(left|right)_foot_link_collision_.*$"
  )
  cfg.events["base_com"].params["asset_cfg"].body_names = ("Trunk",)
  cfg.terminations["ee_body_pos"].params["body_names"] = EE_BODIES
  cfg.viewer.body_name = "Trunk"

  if play:
    cfg.episode_length_s = int(1e9)
    cfg.observations["actor"].enable_corruption = False
    cfg.events.pop("push_robot", None)
    motion.pose_range = {}
    motion.velocity_range = {}
    motion.sampling_mode = "start"
  return cfg


def _swap_gyro(cfg: ManagerBasedRlEnvCfg) -> ManagerBasedRlEnvCfg:
  term = cfg.observations["actor"].terms["base_ang_vel"]
  term.params = {"sensor_name": GYRO}
  return cfg


def gencoord_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Official ``gencoord_env_cfg`` with the K1 base cfg swapped in."""
  orig = sm.unitree_g1_flat_tracking_env_cfg
  sm.unitree_g1_flat_tracking_env_cfg = lambda play=False: k1_tracking_env_cfg(play=play)
  try:
    cfg = sm.gencoord_env_cfg(play=play)
  finally:
    sm.unitree_g1_flat_tracking_env_cfg = orig
  cfg.commands["motion"].anchor_body_name = "Trunk"  # official sets "pelvis" (G1 root)
  return _swap_gyro(cfg)


def maxcoord_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  orig = sm.unitree_g1_flat_tracking_env_cfg
  sm.unitree_g1_flat_tracking_env_cfg = lambda play=False: k1_tracking_env_cfg(play=play)
  try:
    cfg = sm.maxcoord_env_cfg(play=play)
  finally:
    sm.unitree_g1_flat_tracking_env_cfg = orig
  cfg.commands["motion"].anchor_body_name = "Trunk"
  return _swap_gyro(cfg)


for _tid, _fn in (("SuperMimic-GenCoord-K1", gencoord_env_cfg),
                  ("SuperMimic-MaxCoord-K1", maxcoord_env_cfg)):
  try:
    register_mjlab_task(
      task_id=_tid,
      env_cfg=_fn(),
      play_env_cfg=_fn(play=True),
      # Same as official: the rl_cfg of the base tracking task (unused by SuperMimicRunner
      # except for bookkeeping).
      rl_cfg=load_rl_cfg("Mjlab-Tracking-Flat-Unitree-G1"),
    )
  except ValueError:
    pass
