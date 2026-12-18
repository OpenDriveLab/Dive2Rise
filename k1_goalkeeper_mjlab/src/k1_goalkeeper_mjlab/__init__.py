"""Booster K1 goalkeeper tasks for mjlab.

Importing this package registers:

* ``Mjlab-Goalkeeper-Save-K1`` -- the dive-save task trained from scratch with a built-in
  schedule (``k1/save_task.py``). Its final checkpoint is "oneshot2" (``model_12999``).
* ``Mjlab-Goalkeeper-SaveDR-K1`` -- fine-tune of oneshot2 with actuation domain randomisation
  (``k1/save_dr_task.py``). Main save policy: ``model_14500``.
* ``Mjlab-Getup-K1``, ``Mjlab-Getup-K1-Slow``, ``Mjlab-Getup-K1-Static-NoHands`` -- the
  reference-free get-up chain that produced the fallback get-up policy
  (free -> slow -> quasi-static without hands, ``getup/``).

    k1-train Mjlab-Goalkeeper-Save-K1 --env.scene.num-envs 4096
"""

from __future__ import annotations

from mjlab.tasks.registry import register_mjlab_task

from .k1.save_dr_task import SAVE_DR_TASK_ID, make_save_dr_env_cfg, save_dr_ppo_runner_cfg
from .k1.save_task import SAVE_TASK_ID, make_save_env_cfg, save_ppo_runner_cfg

GETUP_TASK_ID = "Mjlab-Getup-K1"
GETUP_SLOW_TASK_ID = "Mjlab-Getup-K1-Slow"
GETUP_STATIC_NOHANDS_TASK_ID = "Mjlab-Getup-K1-Static-NoHands"


def _register(task_id: str, env_builder, rl_builder) -> None:
  try:
    register_mjlab_task(
      task_id=task_id,
      env_cfg=env_builder(play=False),
      play_env_cfg=env_builder(play=True),
      rl_cfg=rl_builder(),
      runner_cls=None,
    )
  except ValueError as exc:  # safe to call twice (e.g. after a module reload)
    if "already registered" not in str(exc):
      raise


def register() -> None:
  """Register the save tasks and the reference-free get-up tasks."""

  _register(SAVE_TASK_ID, make_save_env_cfg, save_ppo_runner_cfg)
  _register(SAVE_DR_TASK_ID, make_save_dr_env_cfg, save_dr_ppo_runner_cfg)

  from .getup import k1_getup_ppo_runner_cfg, make_k1_getup_env_cfg
  from .getup.static import make_k1_getup_static_env_cfg

  # free_v1 (from scratch) -> slow_v2 (warm start) -> static_nohands_v3 (warm start).
  _register(GETUP_TASK_ID, lambda play=False: make_k1_getup_env_cfg(play=play, slow=False), k1_getup_ppo_runner_cfg)
  _register(GETUP_SLOW_TASK_ID, lambda play=False: make_k1_getup_env_cfg(play=play, slow=True), k1_getup_ppo_runner_cfg)
  _register(
    GETUP_STATIC_NOHANDS_TASK_ID,
    lambda play=False: make_k1_getup_static_env_cfg(play=play, no_hands=True),
    k1_getup_ppo_runner_cfg,
  )


register()

__all__ = [
  "GETUP_SLOW_TASK_ID",
  "GETUP_STATIC_NOHANDS_TASK_ID",
  "GETUP_TASK_ID",
  "SAVE_DR_TASK_ID",
  "SAVE_TASK_ID",
  "register",
]
