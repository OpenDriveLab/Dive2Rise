"""Low-pass filtered joint-position action, for sim-to-real smoothness.

target_t = scale * a_f(t - d) + offset,   a_f(t) = alpha * a_raw(t) + (1 - alpha) * a_f(t - 1)

- ``alpha`` is part of the controller: the deploy loop MUST apply the same EMA on the raw
  policy output before scaling (``a_f`` starts at 0 on arming, i.e. the default pose).
- ``delay_steps`` is a per-episode random actuation delay (in policy steps). It is a
  robustness randomisation only; deploy does not add it.

``last_action`` observations and ``action_rate_l2`` still read the RAW policy output, which
is what the deploy wrapper records as ``last_action``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


@dataclass(kw_only=True)
class FilteredJointPositionActionCfg(JointPositionActionCfg):
  alpha: float = 1.0
  delay_steps: tuple[int, int] = (0, 0)
  # Regexes of the joints the EMA applies to (others pass through, alpha 1). None = all.
  alpha_joints: tuple[str, ...] | None = None

  def build(self, env: "ManagerBasedRlEnv") -> "FilteredJointPositionAction":
    return FilteredJointPositionAction(self, env)


class FilteredJointPositionAction(JointPositionAction):
  cfg: FilteredJointPositionActionCfg

  def __init__(self, cfg: FilteredJointPositionActionCfg, env: "ManagerBasedRlEnv"):
    super().__init__(cfg=cfg, env=env)
    if not 0.0 < float(cfg.alpha) <= 1.0:
      raise ValueError(f"alpha must be in (0, 1], got {cfg.alpha}")
    lo, hi = (int(v) for v in cfg.delay_steps)
    if lo < 0 or hi < lo:
      raise ValueError(f"bad delay_steps {cfg.delay_steps}")
    self._buf_len = hi + 1
    self._filtered = torch.zeros_like(self._raw_actions)
    self._buf = torch.zeros(self.num_envs, self._buf_len, self.action_dim, device=self.device)
    self._delay = torch.full((self.num_envs,), lo, dtype=torch.long, device=self.device)
    self._rows = torch.arange(self.num_envs, device=self.device)
    alpha = torch.full((self.action_dim,), float(cfg.alpha), device=self.device)
    if cfg.alpha_joints is not None:
      import re

      pats = [re.compile(p) for p in cfg.alpha_joints]
      hit = torch.tensor([any(p.fullmatch(n) for p in pats) for n in self.target_names], device=self.device)
      if not bool(hit.any()):
        raise ValueError(f"alpha_joints {cfg.alpha_joints} matched no action joint")
      alpha = torch.where(hit, alpha, torch.ones_like(alpha))
    self._alpha = alpha

  def process_actions(self, actions: torch.Tensor):
    self._raw_actions[:] = actions
    a = self._alpha
    self._filtered = a * actions + (1.0 - a) * self._filtered
    # buf[:, 0] is the newest filtered action, buf[:, k] is k policy steps old.
    self._buf = torch.roll(self._buf, shifts=1, dims=1)
    self._buf[:, 0] = self._filtered
    used = self._buf[self._rows, self._delay]
    self._processed_actions = used * self._scale + self._offset
    if self.cfg.clip is not None:
      self._processed_actions = torch.clamp(
        self._processed_actions, min=self._clip[:, :, 0], max=self._clip[:, :, 1]
      )

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    super().reset(env_ids)
    if env_ids is None:
      env_ids = slice(None)
    self._filtered[env_ids] = 0.0
    self._buf[env_ids] = 0.0
    lo, hi = (int(v) for v in self.cfg.delay_steps)
    n = self._delay[env_ids].numel()
    self._delay[env_ids] = torch.randint(lo, hi + 1, (n,), device=self.device)
