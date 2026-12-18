"""Region routing for the K1 goalkeeper MoE actor.

Only the split that the task actually samples is used:

* ``num_regions=2``: left / right (default). The whole sampled band is "high ball", so the
  height axis carries no information and splitting on it would only create dead experts.
* ``num_regions=4``: near-left, near-right, far-left, far-right, for when the sampler is
  widened past ``NEAR_HALF_WIDTH``.

The region is decided from the ball itself: predict where it crosses the save plane and
look the side up in the table. Same idea as the Isaac analytic gate, without the 10-region
height segmentation.

Frame note: ``ball_pos_b`` is expressed in the trunk frame, whose origin already sits
~0.57 m above the floor, so no extra origin shift is applied here.
"""

from __future__ import annotations

import torch

NUM_REGIONS = 2
NEAR_HALF_WIDTH = 1.0


def predict_intercept(
  ball_pos_b: torch.Tensor,
  ball_vel_b: torch.Tensor,
  catch_x: float = 0.10,
  gravity_z: float = -9.81,
  max_time: float = 2.0,
) -> torch.Tensor:
  """Predict ``[y, z, t]`` of the ball at the save plane, in the trunk frame."""

  if ball_pos_b.shape[-1] != 3 or ball_vel_b.shape[-1] != 3:
    raise ValueError(
      "ball_pos_b and ball_vel_b must end with 3 values, got "
      f"{tuple(ball_pos_b.shape)} and {tuple(ball_vel_b.shape)}."
    )
  vx = ball_vel_b[..., 0]
  eps = 1.0e-6
  safe_vx = torch.where(vx.abs() > eps, vx, torch.full_like(vx, -1.0))
  raw_t = (float(catch_x) - ball_pos_b[..., 0]) / safe_vx
  approaching = (vx < -eps) & (raw_t >= 0.0)
  t = torch.where(
    approaching, torch.clamp(raw_t, 0.0, float(max_time)), torch.zeros_like(raw_t)
  )
  y = ball_pos_b[..., 1] + ball_vel_b[..., 1] * t
  z = ball_pos_b[..., 2] + ball_vel_b[..., 2] * t + 0.5 * float(gravity_z) * t.square()
  return torch.stack((y, z, t), dim=-1)


def regions_from_intercept(
  intercept_yzt: torch.Tensor,
  num_regions: int = NUM_REGIONS,
  near_half_width: float = NEAR_HALF_WIDTH,
) -> torch.Tensor:
  """Map ``[y, z, t]`` to a region id.

  ``num_regions=2`` orders regions as (left, right); ``num_regions=4`` orders them as
  (near-left, near-right, far-left, far-right).
  """

  if intercept_yzt.shape[-1] != 3:
    raise ValueError(
      f"intercept_yzt must end with 3 values, got {tuple(intercept_yzt.shape)}."
    )
  y = intercept_yzt[..., 0]
  left = y >= 0.0
  zeros = torch.zeros_like(y, dtype=torch.long)
  if int(num_regions) == 2:
    return torch.where(left, zeros, zeros + 1)
  if int(num_regions) == 4:
    far = y.abs() > float(near_half_width)
    near_region = torch.where(left, zeros, zeros + 1)
    return torch.where(far, near_region + 2, near_region)
  raise ValueError(f"num_regions must be 2 or 4, got {num_regions}.")


def gate_logits(
  intercept_yzt: torch.Tensor,
  num_regions: int = NUM_REGIONS,
  near_half_width: float = NEAR_HALF_WIDTH,
) -> torch.Tensor:
  """One-hot logits (hard in the softmax limit), matching the Isaac gate."""

  region = regions_from_intercept(intercept_yzt, num_regions, near_half_width)
  weights = torch.nn.functional.one_hot(region, int(num_regions)).to(intercept_yzt.dtype)
  inactive = intercept_yzt[..., 2] <= 0.0
  if bool(inactive.any()):
    fallback = torch.nn.functional.one_hot(
      torch.zeros_like(region), int(num_regions)
    ).to(weights.dtype)
    weights = torch.where(inactive.unsqueeze(-1), fallback, weights)
  return torch.log(torch.clamp(weights, min=1.0e-6))
