#!/usr/bin/env python3
"""Offline checks for the K1 save tasks.

Runs without a GPU: it validates the MJCF preprocessing, the registered task shape, the
actuator coverage, and the shot-sampling physics. Use it as the first command after
install, and again after touching the model or the config.

    python scripts/check_setup.py
    python scripts/check_setup.py --probe     # also dump EntityData fields
"""

from __future__ import annotations

import argparse
import sys
import traceback


def _ok(message: str) -> None:
  print(f"  [ok]   {message}")


def _fail(message: str) -> None:
  print(f"  [FAIL] {message}")


def check_model() -> bool:
  print("model")
  try:
    import mujoco

    from k1_goalkeeper_mjlab.k1.constants import K1_MJCF
    from k1_goalkeeper_mjlab.k1.robot_cfg import COLLISION_SUFFIX, get_k1_spec
  except Exception:
    traceback.print_exc()
    _fail("cannot import the model helpers")
    return False

  _ok(f"MJCF: {K1_MJCF}")
  spec = get_k1_spec()
  n_actuators = len(list(spec.actuators))
  if n_actuators:
    _fail(f"{n_actuators} actuators survived preprocessing; mjlab adds its own")
    return False
  _ok("legacy <motor> actuators removed")

  names = [geom.name for body in spec.bodies for geom in body.geoms]
  collidable = [name for name in names if COLLISION_SUFFIX in name]
  unnamed = [name for name in names if not name]
  if unnamed:
    _fail(f"{len(unnamed)} geoms are still unnamed")
    return False
  _ok(f"{len(collidable)} collidable geoms named, {len(names)} geoms total")

  # mjlab adds the floating base joint and the position actuators when the Entity is
  # built, so compile through Entity rather than the raw spec.
  from mjlab.entity import Entity

  from k1_goalkeeper_mjlab.k1.robot_cfg import get_k1_entity_cfg

  robot = Entity(get_k1_entity_cfg())
  model = robot.spec.compile()
  _ok(
    f"compiled: {model.nbody} bodies, {model.njnt} joints "
    f"(1 free + 22 hinge), {model.ngeom} geoms, {model.nu} actuators"
  )
  if model.nu != 22:
    _fail(f"expected 22 actuators from the articulation info, got {model.nu}")
    return False
  actuator_names = [model.actuator(i).name for i in range(model.nu)]
  joint_names = [model.joint(i).name for i in range(model.njnt)][1:]
  if actuator_names != joint_names:
    _fail("actuator order does not follow joint order; check sort_actuators=True")
    return False
  _ok("22 position actuators, in joint order")
  _ = mujoco
  return True


def check_task() -> bool:
  print("task")
  try:
    import k1_goalkeeper_mjlab as pkg
  except Exception:
    traceback.print_exc()
    _fail("package import failed (is it installed? `uv pip install -e .`)")
    return False
  _ok(f"registered {pkg.SAVE_TASK_ID}, {pkg.SAVE_DR_TASK_ID}")

  from k1_goalkeeper_mjlab.k1.constants import ACTUATOR_GROUPS, READY_JOINT_POS
  from k1_goalkeeper_mjlab.k1.env_cfg import make_jump_save_env_cfg
  from mjlab.tasks.registry import load_env_cfg

  cfg = make_jump_save_env_cfg(kf_obs=True)
  entities = cfg.scene.entities or {}
  for required in ("robot", "ball"):
    if required not in entities:
      _fail(f"scene is missing the {required!r} entity")
      return False
  _ok(f"entities: {sorted(entities)}")

  sensors = [s.name for s in (cfg.scene.sensors or ())]
  for required in ("feet_ground_contact", "support_contact"):
    if required not in sensors:
      _fail(f"missing contact sensor {required!r}")
      return False
  _ok(f"sensors: {sensors}")

  rewards = cfg.rewards or {}
  expected_rewards = {
    "stop_ball",
    "jump_height",
    "jump_height_bonus",
    "hand_reach",
    "hand_extension",
    "hand_span",
    "landing_knee_flexion",
    "landing_impact_speed",
    "landing_force",
  }
  missing = expected_rewards - set(rewards)
  if missing:
    _fail(f"missing reward terms: {sorted(missing)}")
    return False
  _ok(f"rewards: {len(rewards)} terms, jump/landing set present")

  terminations = cfg.terminations or {}
  for required in ("post_save_done", "bad_orientation", "robot_too_low"):
    if required not in terminations:
      _fail(f"missing termination {required!r}")
      return False
  _ok(f"terminations: {sorted(terminations)}")

  obs = cfg.observations["actor"]
  order = list(obs.terms)
  if order[-2:] != ["kf_sigma", "kf_intercept"]:
    _fail(f"actor obs must end with kf_sigma, kf_intercept (MoE router reads that tail); got {order[-3:]}")
    return False
  _ok(f"actor observation terms: {len(order)}, KF intercept last (router tail)")

  from rsl_rl.utils import resolve_callable

  from k1_goalkeeper_mjlab.rl.moe import RegionMoEActorIntercept
  from mjlab.tasks.registry import load_rl_cfg

  for task_id in (pkg.SAVE_TASK_ID, pkg.SAVE_DR_TASK_ID):
    variant_cfg = load_env_cfg(task_id)
    rl_cfg = load_rl_cfg(task_id)
    resolved = resolve_callable(rl_cfg.actor.class_name)
    if resolved is not RegionMoEActorIntercept:
      _fail(f"{task_id}: actor resolves to {resolved}, expected RegionMoEActorIntercept")
      return False
    command = variant_cfg.commands["shot"]
    if command.ball_noise_enabled or command.prediction_noise_enabled or not command.tracker_enabled:
      _fail(f"{task_id}: expected the KF tracker on and the legacy noise models off")
      return False
    total = 78 * int(variant_cfg.observations["actor"].history_length or 1)
    if total != 780:
      _fail(f"{task_id}: actor input {total}, expected 780")
      return False
  _ok("Save-K1 / SaveDR-K1: 780-dim actor input (78 x 10 history), RegionMoEActorIntercept")

  # Every K1 joint must be covered by exactly one actuator group.
  from k1_goalkeeper_mjlab.k1.robot_cfg import get_k1_spec

  spec = get_k1_spec()
  model = spec.compile()
  joint_names = [
    model.joint(i).name for i in range(model.njnt) if model.jnt_type[i] != 0
  ]
  import re

  covered: dict[str, int] = {name: 0 for name in joint_names}
  for patterns, *_ in ACTUATOR_GROUPS:
    for name in joint_names:
      if any(re.fullmatch(p, name) for p in patterns):
        covered[name] += 1
  uncovered = [n for n, c in covered.items() if c != 1]
  if uncovered:
    _fail(f"joints not covered exactly once by an actuator group: {uncovered}")
    return False
  _ok(f"all {len(joint_names)} joints covered by exactly one actuator group")

  missing_ready = set(joint_names) - set(READY_JOINT_POS)
  if missing_ready:
    _fail(f"ready pose is missing joints: {sorted(missing_ready)}")
    return False
  _ok("ready pose covers every joint")
  return True


def check_physics() -> bool:
  print("shot sampling")
  try:
    import torch

    from k1_goalkeeper_mjlab.mdp.commands import JumpSaveCommandCfg
  except Exception:
    traceback.print_exc()
    _fail("cannot import torch/command cfg")
    return False

  cfg = JumpSaveCommandCfg(resampling_time_range=(1.0e9, 1.0e9))
  torch.manual_seed(0)
  n = 512
  start_x = torch.empty(n).uniform_(*cfg.start_x_range)
  start_y = torch.empty(n).uniform_(*cfg.start_width_range)
  start_z = torch.empty(n).uniform_(*cfg.start_height_range)
  end_x = torch.empty(n).uniform_(*cfg.end_x_range)
  flight = torch.empty(n).uniform_(*cfg.flight_time_range)
  target_y = torch.empty(n).uniform_(-cfg.max_abs_y, cfg.max_abs_y)
  target_z = torch.empty(n).uniform_(*cfg.height_band)

  target_time = (cfg.catch_x - start_x) / (end_x - start_x) * flight
  vx = (end_x - start_x) / flight
  vy = (target_y - start_y) / target_time
  vz = (target_z - start_z - 0.5 * cfg.gravity_z * target_time**2) / target_time

  t = target_time
  x_at = start_x + vx * t
  y_at = start_y + vy * t
  z_at = start_z + vz * t + 0.5 * cfg.gravity_z * t**2
  err_x = (x_at - cfg.catch_x).abs().max().item()
  err_y = (y_at - target_y).abs().max().item()
  err_z = (z_at - target_z).abs().max().item()
  if max(err_x, err_y, err_z) > 1e-4:
    _fail(f"ballistic solve misses the save plane: dx={err_x:.2e} dy={err_y:.2e} dz={err_z:.2e}")
    return False
  _ok(
    f"ballistic solve hits the plane: max |dz|={err_z:.2e} m over {n} shots "
    f"(band {cfg.height_band[0]:.2f}-{cfg.height_band[1]:.2f} m)"
  )

  speed = torch.sqrt(vx**2 + vy**2 + vz**2)
  _ok(
    f"launch speed {speed.median():.2f} m/s (p5 {speed.quantile(0.05):.2f}, "
    f"p95 {speed.quantile(0.95):.2f})"
  )
  _ok(f"time to save plane {target_time.median():.3f} s (max {target_time.max():.3f})")
  return True


def probe() -> None:
  """Best effort: build one environment and dump the EntityData fields."""

  print("probe (requires a GPU)")
  try:
    import torch

    from k1_goalkeeper_mjlab.k1.env_cfg import make_jump_save_env_cfg

    cfg = make_jump_save_env_cfg()
    cfg.scene.num_envs = 1
    if torch.cuda.is_available():
      cfg.sim.device = "cuda:0"
    import mjlab.envs as mjlab_envs

    env_cls = getattr(mjlab_envs, "ManagerBasedRlEnv")
    env = env_cls(cfg, device=cfg.sim.device)
    env.reset()
    robot = env.scene["robot"]
    fields = ", ".join(sorted(a for a in dir(robot.data) if not a.startswith("_")))
    print(f"  robot.data: {fields}")
    sensor = env.scene.sensors["feet_ground_contact"]
    fields = ", ".join(sorted(a for a in dir(sensor.data) if not a.startswith("_")))
    print(f"  feet sensor data: {fields}")
  except Exception:
    traceback.print_exc()
    print("  [warn] probe failed; the offline checks above still stand")


def main(argv: list[str] | None = None) -> int:
  parser = argparse.ArgumentParser(description="Offline checks for the K1 jump-save task.")
  parser.add_argument("--probe", action="store_true", help="Also build one env and dump data fields.")
  args = parser.parse_args(argv)

  results = [check_model(), check_task(), check_physics()]
  if args.probe:
    probe()
  if all(results):
    print("\nALL CHECKS PASSED")
    return 0
  print("\nSOME CHECKS FAILED")
  return 1


if __name__ == "__main__":
  sys.exit(main())
