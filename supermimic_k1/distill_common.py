"""Shared pieces of the DAgger distillation (``distill_getup.py``).

``Teacher`` wraps an official-SuperMimic rep_state actor (privileged full state + reference
window) so it can label states visited by a student; ``History`` is the student's observation
history buffer.

Device: ``$SMK_DEVICE`` (default ``cuda:0``).
"""

from __future__ import annotations

import glob
import os
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import k1_task  # noqa: E402,F401  (registers the K1 SuperMimic tasks)
from mjlab.utils.lab_api.math import quat_mul  # noqa: E402

from supermimic.representations import (  # noqa: E402
  _compiled_assemble_goal,
  motion_anchor_window,
  motion_goal_window,
)
from supermimic.runners.supermimic_runner import SuperMimicRunner, SuperMimicRunnerCfg  # noqa: E402
from supermimic.tasks.task_spec import build_actor_obs_td  # noqa: E402

TASK = "SuperMimic-GenCoord-K1"
DEV = os.environ.get("SMK_DEVICE", "cuda:0")


def yaw_of(q: torch.Tensor) -> torch.Tensor:
  w, x, y, z = q.unbind(-1)
  return torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def quat_z(angle: torch.Tensor) -> torch.Tensor:
  h = angle * 0.5
  zero = torch.zeros_like(h)
  return torch.stack([torch.cos(h), zero, zero, torch.sin(h)], -1)


def motion_files(spec: str) -> list[str]:
  out: list[str] = []
  for s in spec.split(","):
    out += sorted(glob.glob(s))
  return out


class Teacher:
  def __init__(self, env, ckpt_dir: Path):
    self.env = env
    self.runner = SuperMimicRunner(
      env=env, cfg=SuperMimicRunnerCfg(sampling_mode=_runner_mode(env), buffer_size=2),
      task_id=TASK, registry_name=None, device=DEV)
    self.runner._wm.load_bundle(torch.load(ckpt_dir / "world_model.pt", map_location=DEV))
    self.actor = self.runner.policy_learner.actor
    self.actor.load_state_dict(torch.load(ckpt_dir / "actor.pt", map_location=DEV))
    self.actor.eval()
    self.rep = self.runner._representation
    self.motion = self.runner.motion
    self.cmd = self.runner.motion_cmd

  @torch.no_grad()
  def act(self, obs) -> torch.Tensor:
    r = self.runner
    curr = obs["full_state"].to(DEV)
    rep_state = self.rep.represent(curr)
    aux = self.rep.extract_aux_state(curr)
    ctx = r._sim_context.read(self.env.unwrapped)
    sensor = self.rep.compute_actor_sensor(rep_state, ctx, aux_state=aux, noisy=False)
    times = self.cmd.time_steps
    content = motion_goal_window(self.motion, times)
    tp, tq = motion_anchor_window(self.motion, times)
    # Re-align the reference heading to the robot's: rotate all window frames about z
    # by (robot yaw - reference yaw at t). Relative heading changes within the window
    # (the upcoming turn) and tilt errors are kept.
    d = yaw_of(aux[:, 3:7]) - yaw_of(self.motion.root_quat_w[times])
    tq = quat_mul(quat_z(d)[:, None].expand_as(tq), tq)
    _, goal = _compiled_assemble_goal(content, aux[:, :3], aux[:, 3:7], tp, tq)
    td = build_actor_obs_td({"motion": goal}, sensor.unsqueeze(1))
    return self.actor(td)


def _runner_mode(env) -> str:
  mode = env.unwrapped.command_manager.get_term("motion").cfg.sampling_mode
  return mode


class History:
  def __init__(self, n: int, dim: int, hist: int):
    self.buf = torch.zeros(n, hist, dim, device=DEV)
    self.fresh = torch.ones(n, dtype=torch.bool, device=DEV)

  def push(self, obs: torch.Tensor, reset: torch.Tensor | None = None) -> None:
    if reset is not None:
      self.fresh |= reset.bool()
    shifted = torch.cat([self.buf[:, 1:], obs[:, None]], 1)
    filled = obs[:, None].expand_as(self.buf)
    self.buf = torch.where(self.fresh[:, None, None], filled, shifted)
    self.fresh[:] = False

  def flat(self) -> torch.Tensor:
    return self.buf.flatten(1)
