"""Region mixture-of-experts actor for rsl_rl / mjlab.

The released save policies use ``RegionMoEActorIntercept`` (``k1/rl_cfg.py``) with 2 experts (left / right).
The actor observation ends with the Kalman-filter save-plane intercept ``(y*, z*, t*)``; the gate is the
analytic left/right split of that intercept (``rl/routing.py: gate_logits``) plus a small learned correction
(``router_scale``) once a ball is in flight (t* > 0). The mixture is near one-hot, so each side's dive is
learned by its own expert. The base class ``RegionMoEActor`` instead re-derives the intercept from a trailing
``ball_pos_b`` / ``ball_vel_b`` observation (clean-ball-state tasks, not part of this release).
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from rsl_rl.models.mlp_model import MLPModel
from rsl_rl.modules.mlp import MLP

from .routing import NUM_REGIONS, gate_logits, predict_intercept, regions_from_intercept

BALL_OBS_TAIL = 6


class RegionMoEActor(MLPModel):
  """One MLP per region, mixed by a ball-derived gate."""

  is_recurrent = False

  def __init__(
    self,
    *args: Any,
    num_regions: int = NUM_REGIONS,
    router_scale: float = 0.25,
    router_hidden: int = 128,
    catch_x: float = 0.10,
    router_mode: str = "ball_state",
    **kwargs: Any,
  ) -> None:
    super().__init__(*args, **kwargs)
    if int(num_regions) not in (2, 4):
      raise ValueError(
        f"num_regions must be 2 (left/right) or 4 (near/far x left/right), got {num_regions}."
      )
    if self.obs_dim <= BALL_OBS_TAIL:
      raise ValueError(
        f"actor observations must end with ball position+velocity ({BALL_OBS_TAIL} dims), "
        f"got obs_dim={self.obs_dim}."
      )

    if router_mode not in ("ball_state", "intercept"):
      raise ValueError(
        f"router_mode must be 'ball_state' or 'intercept', got {router_mode!r}."
      )
    self.num_regions = int(num_regions)
    self.router_scale = float(router_scale)
    self.catch_x = float(catch_x)
    self.router_mode = router_mode

    hidden_dims = tuple(kwargs.get("hidden_dims", (256, 256, 256)))
    activation = kwargs.get("activation", "elu")
    if self.distribution is not None:
      output_dim = self.distribution.input_dim
    else:
      raise ValueError("RegionMoEActor expects a distribution (use it for the actor, not the critic).")

    latent_dim = self._get_latent_dim()
    # Replace the single MLP with one expert per region.
    self.experts = nn.ModuleList(
      MLP(latent_dim, output_dim, hidden_dims, activation) for _ in range(self.num_regions)
    )
    self.router = nn.Sequential(
      nn.Linear(latent_dim, int(router_hidden)),
      nn.ELU(),
      nn.Linear(int(router_hidden), self.num_regions),
    )
    # Start with the analytic gate only; the learned residual grows during training.
    nn.init.zeros_(self.router[-1].weight)
    nn.init.zeros_(self.router[-1].bias)

    self.router_weights: torch.Tensor | None = None
    self.last_regions: torch.Tensor | None = None

  # ------------------------------------------------------------------ core

  def _route(self, latent: torch.Tensor, raw_obs: torch.Tensor) -> torch.Tensor:
    if self.router_mode == "intercept":
      # The observation ends with (y*, z*, t*), already the save-plane prediction.
      intercept = raw_obs[..., -3:]
    else:
      ball = raw_obs[..., -BALL_OBS_TAIL:]
      intercept = predict_intercept(ball[..., :3], ball[..., 3:], catch_x=self.catch_x)
    analytic = gate_logits(intercept, self.num_regions)
    learned = self.router(latent)
    active = (intercept[..., 2] > 0.0).unsqueeze(-1)
    logits = torch.where(active, analytic + self.router_scale * learned, analytic)
    self.last_regions = regions_from_intercept(intercept, self.num_regions).detach()
    return logits

  def _raw_obs(self, obs) -> torch.Tensor:
    return torch.cat([obs[group] for group in self.obs_groups], dim=-1)

  def forward(
    self,
    obs,
    masks: torch.Tensor | None = None,
    hidden_state=None,
    stochastic_output: bool = False,
  ) -> torch.Tensor:
    latent = self.get_latent(obs, masks, hidden_state)
    logits = self._route(latent, self._raw_obs(obs))
    weights = torch.softmax(logits, dim=-1)
    self.router_weights = weights

    expert_out = torch.stack([expert(latent) for expert in self.experts], dim=1)
    mean = (expert_out * weights.unsqueeze(-1)).sum(dim=1)

    if self.distribution is not None:
      if stochastic_output:
        self.distribution.update(mean)
        return self.distribution.sample()
      return self.distribution.deterministic_output(mean)
    return mean

  def as_jit(self) -> nn.Module:
    raise NotImplementedError(
      "RegionMoEActor has no TorchScript export path; export through the deploy pipeline "
      "or add a dedicated scripted wrapper."
    )

class RegionMoEActorIntercept(RegionMoEActor):
  """MoE actor for observation layouts that end with ``(y*, z*, t*)``.

  Used by the save tasks (Save-K1, SaveDR): the prediction replaces the ball coordinates in the observation,
  so the analytic gate reads it directly instead of re-deriving it from ball pos/vel.
  """

  def __init__(self, *args: Any, **kwargs: Any) -> None:
    kwargs["router_mode"] = "intercept"
    super().__init__(*args, **kwargs)
