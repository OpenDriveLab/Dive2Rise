"""Fine-tune of the one-shot save policy with actuation randomisation: ``Mjlab-Goalkeeper-SaveDR-K1``.

Why: four real-robot saves, with their command sequences replayed open-loop in MuJoCo, show
the legs lagging the sim by ~1 policy tick (20 ms, system latency) and the arms by 40-100 ms.
Best fit: 1-tick delay + arm armature 0.01 (model 0.001) + arm friction loss 0.2 N m. In that
calibrated sim oneshot2 lets in ~4-5x more goals (``gk_robot/tools/save_dr_eval.py``). oneshot2 trained with no delay and no
DR at all.

The env is the oneshot2 endpoint, without its schedule:
  * Save-K1 rewards at the final (HF) weights, final ball distribution (z 0.25-1.30 m,
    |y| <= 1.35 m from the start; the lateral curriculum was finished), jump target 0.08 m
    (what oneshot2 ended with: the stage-4 reset left it there).
plus actuation DR:
  * per-episode action delay 0..2 policy ticks (``FilteredJointPositionAction``, alpha 1,
    so deploy is unchanged: the delay is a robustness randomisation, not a filter),
  * per-env arm armature / arm friction loss around the fitted values,
  * per-env PD gain scale on all joints.
Observation layout and deploy contract are identical to oneshot2, so ``model_12999.pt`` loads
directly (``--agent.resume`` with the checkpoint copied into ``logs/rsl_rl/k1_jump_save/``,
see ``scripts/run_save_dr.sh``). The AMP discriminator is not in the checkpoint and restarts
fresh, as in every warm-started mainline round.

A variant that also trained with 2.5x / 1.6x arm kp / kd (deploy-contract change) was not
better and is not part of this release.
"""

from __future__ import annotations

from dataclasses import dataclass

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.rl import RslRlOnPolicyRunnerCfg

from ..mdp import actions as act_mdp
from . import save_task
from .env_cfg import make_jump_save_env_cfg

ARM_JOINTS = (".*_Shoulder_Pitch", ".*_Shoulder_Roll", ".*_Elbow_Pitch", ".*_Elbow_Yaw")


@dataclass(frozen=True)
class ActuationDR:
  delay_steps: tuple[int, int] = (0, 2)
  arm_armature: tuple[float, float] = (0.001, 0.025)  # fitted 0.01; model 0.001
  arm_friction: tuple[float, float] = (0.0, 0.35)  # fitted 0.2 N m
  kp_scale: tuple[float, float] = (0.85, 1.15)
  kd_scale: tuple[float, float] = (0.85, 1.15)


SAVE_DR_TASK_ID = "Mjlab-Goalkeeper-SaveDR-K1"
DEFAULT_DR = ActuationDR()
ITERATIONS = 2000  # the released run (checkpoints/save_dr_14500/params/agent.yaml)


def save_dr_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  cfg = save_task.save_ppo_runner_cfg()
  cfg.max_iterations = ITERATIONS
  cfg.save_interval = 250
  return cfg


def _final_shots(cfg: ManagerBasedRlEnvCfg) -> None:
  shot = cfg.commands["shot"]
  shot.height_band = save_task.HEIGHT_BAND
  shot.band_max = save_task.HEIGHT_BAND[1]
  shot.replay_fraction = 0.0
  shot.lateral_cap = save_task.LATERAL_CAP
  shot.max_abs_y = save_task.LATERAL_CAP


def add_actuation_dr(cfg: ManagerBasedRlEnvCfg, d: ActuationDR) -> None:
  old = cfg.actions["joint_pos"]
  assert type(old).__name__ == "JointPositionActionCfg", f"recipe already filters actions: {old}"
  cfg.actions["joint_pos"] = act_mdp.FilteredJointPositionActionCfg(
    entity_name=old.entity_name,
    actuator_names=old.actuator_names,
    scale=old.scale,
    use_default_offset=old.use_default_offset,
    alpha=1.0,
    delay_steps=tuple(d.delay_steps),
  )
  arms = SceneEntityCfg("robot", joint_names=ARM_JOINTS)
  ev = cfg.events
  ev["arm_armature"] = EventTermCfg(mode="startup", func=dr.joint_armature, params={
    "asset_cfg": arms, "ranges": tuple(d.arm_armature), "operation": "abs"})
  ev["arm_friction"] = EventTermCfg(mode="startup", func=dr.joint_friction, params={
    "asset_cfg": arms, "ranges": tuple(d.arm_friction), "operation": "abs"})
  ev["pd_gains"] = EventTermCfg(mode="startup", func=dr.pd_gains, params={
    "asset_cfg": SceneEntityCfg("robot", actuator_names=(".*",)),
    "kp_range": tuple(d.kp_scale), "kd_range": tuple(d.kd_scale)})


def make_save_dr_env_cfg(play: bool = False, d: ActuationDR = DEFAULT_DR) -> ManagerBasedRlEnvCfg:
  cfg = make_jump_save_env_cfg(play, kf_obs=True, smooth=save_task.RECIPE)
  _final_shots(cfg)
  if play:
    return cfg  # play / eval: nominal actuators (eval DR explicitly)
  add_actuation_dr(cfg, d)
  return cfg
