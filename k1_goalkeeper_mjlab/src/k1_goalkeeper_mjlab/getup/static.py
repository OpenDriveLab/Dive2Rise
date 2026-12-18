"""Quasi-static get-up: weight onto the feet first, then stand up slowly.

``Mjlab-Getup-K1-Static-NoHands`` = ``Mjlab-Getup-K1-Slow`` + two constraints + a hand/forearm
floor-contact cost (``no_hands``), fine-tuned from slow_v2. Motivation (COM-over-support analysis of slow_v2 recordings): slow_v2
pops up from a deep squat with the COM 1.5-3 cm OUTSIDE the feet while the hands leave the
floor, then rises 0.20 -> 0.50 m in ~0.3 s at ~0.85 m/s with only 3-4 cm of COM margin --
dynamic, and fragile on hardware.

* ``com_feet_margin``: once the trunk is above squat height (ramp ``h0`` -> ``h1``), cost
  ``clamp((m_req - margin) / m_req, 0, 3)^2`` where ``margin`` is the signed distance (+ inside)
  of the whole-robot COM ground projection to the convex hull of the sole corners of the feet
  that are on the floor. So the robot may only rise once its weight is over its feet.
* ``rise_speed``: trunk vertical speed limit lowered 0.8 -> ``max_rise`` m/s.
* action-scale curriculum pinned at slow_v2's final 0.15 (a new run would restart at 0.6).
"""

from __future__ import annotations

import torch
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.utils.lab_api.math import quat_apply

from .env_cfg import SETTLE_STEPS, SLOW_MIN_ACTION_SCALE, make_k1_getup_env_cfg

FEET = ("left_foot_link", "right_foot_link")


class _FeetHull:
  """Shared geometry: COM and the support-hull margin, computed once per env step."""

  def __init__(self, env, contact_tol: float = 0.02):
    import mujoco

    robot = env.scene["robot"]
    m = env.sim.mj_model
    self.robot = robot
    self.root = int(robot.indexing.root_body_id)
    self.feet = [list(robot.body_names).index(n) for n in FEET]
    corners = []
    for n in FEET:
      gid = [g for g in range(m.ngeom)
             if m.body(m.geom_bodyid[g]).name.rsplit("/", 1)[-1] == n and m.geom_contype[g] > 0][0]
      assert m.geom_type[gid] == mujoco.mjtGeom.mjGEOM_BOX, "sole hull assumes box foot geoms"
      hx, hy, hz = m.geom_size[gid]
      cx, cy, cz = m.geom_pos[gid]
      corners.append([[cx + sx * hx, cy + sy * hy, cz - hz] for sx in (-1, 1) for sy in (-1, 1)])
    self.local = torch.tensor(corners, dtype=torch.float32, device=env.device)  # (2, 4, 3)
    self.tol = float(contact_tol)
    self.env = env
    self._step = -1
    self.margin = torch.zeros(env.num_envs, device=env.device)
    ij = [(i, j) for i in range(8) for j in range(8) if i != j]
    self.ei = torch.tensor([p[0] for p in ij], device=env.device)
    self.ej = torch.tensor([p[1] for p in ij], device=env.device)

  def update(self) -> torch.Tensor:
    env = self.env
    if self._step == env.common_step_counter:
      return self.margin
    self._step = env.common_step_counter
    d = self.robot.data
    o = env.scene.env_origins
    com = env.sim.data.subtree_com[:, self.root] - o  # whole-robot COM (root subtree)
    pos = d.body_link_pos_w[:, self.feet] - o[:, None]
    quat = d.body_link_quat_w[:, self.feet]
    n = pos.shape[0]
    pts = pos[:, :, None] + quat_apply(
      quat[:, :, None].expand(n, 2, 4, 4).reshape(-1, 4), self.local.expand(n, 2, 4, 3).reshape(-1, 3)
    ).reshape(n, 2, 4, 3)
    down = pts[..., 2].amin(-1) < self.tol  # (n, 2) foot on the floor
    # Lifted foot -> its corners collapse onto the other foot's, so the hull is one sole.
    other = pts.flip(1)
    pts = torch.where(down[:, :, None, None], pts, other)
    p = pts[..., :2].reshape(n, 8, 2)
    a, b = p[:, self.ei], p[:, self.ej]  # (n, 56, 2)
    e = b - a
    elen = torch.linalg.vector_norm(e, dim=-1)
    rel = p[:, None] - a[:, :, None]  # (n, 56, 8, 2)
    cross = e[..., None, 0] * rel[..., 1] - e[..., None, 1] * rel[..., 0]
    hull_edge = (cross >= -1e-6).all(-1) & (elen > 1e-4)  # CCW hull edges: all points on the left
    c = com[:, None, :2] - a
    dist = (e[..., 0] * c[..., 1] - e[..., 1] * c[..., 0]) / elen.clamp_min(1e-4)
    margin = torch.where(hull_edge, dist, torch.full_like(dist, 1e3)).amin(-1)
    no_feet = ~down.any(-1)
    self.margin = torch.where(no_feet | (margin > 1e2), torch.full_like(margin, -0.2), margin)
    return self.margin


_HULLS: dict[int, _FeetHull] = {}


def _hull(env) -> _FeetHull:
  key = id(env)
  if key not in _HULLS:
    _HULLS[key] = _FeetHull(env)
  return _HULLS[key]


def _rising(env, h0: float, h1: float) -> torch.Tensor:
  z = env.scene["robot"].data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
  past = (env.episode_length_buf > SETTLE_STEPS).float()
  return torch.clamp((z - h0) / (h1 - h0), 0.0, 1.0) * past


def com_feet_margin_cost(env, m_req: float = 0.03, h0: float = 0.25, h1: float = 0.30) -> torch.Tensor:
  margin = _hull(env).update()
  deficit = torch.clamp((m_req - margin) / m_req, 0.0, 3.0)
  return deficit**2 * _rising(env, h0, h1)


def com_feet_margin_metric(env, h0: float = 0.25, h1: float = 0.30) -> torch.Tensor:
  """COM margin (m) while rising; 0.1 m reported when not rising (metric mean is then biased up,
  so read it together with the eval script, which looks at the rise phase only)."""

  margin = _hull(env).update()
  return torch.where(_rising(env, h0, h1) > 0.5, margin, torch.full_like(margin, 0.1))


def make_k1_getup_static_env_cfg(
  play: bool = False, m_req: float = 0.03, max_rise: float = 0.25, w_margin: float = -20.0,
  w_rise: float = -40.0, no_hands: bool = False, w_hands: float = -2.0,
) -> ManagerBasedRlEnvCfg:
  """``no_hands``: also cost forearm / hand contact with the floor after the drop/settle, the
  whole episode (weight per step while touching; standing-reward scale is ~3.4 per second)."""
  # Weights: with slow_v2's behaviour, margin -2 / rise -10 summed to < 1 per 8 s episode while
  # standing up 1 s later costs ~2 of height reward, so the policy would just pay them.
  cfg = make_k1_getup_env_cfg(play=play, slow=True)
  cfg.rewards["com_feet_margin"] = RewardTermCfg(func=com_feet_margin_cost, weight=w_margin, params={"m_req": m_req})
  cfg.rewards["rise_speed"].params["max_speed"] = max_rise
  cfg.rewards["rise_speed"].weight = w_rise
  cfg.metrics["com_feet_margin_rise"] = MetricsTermCfg(func=com_feet_margin_metric, reduce="mean")
  if "action_bound" in cfg.curriculum:
    cfg.curriculum["action_bound"].params["max_scale"] = SLOW_MIN_ACTION_SCALE
  if no_hands:
    from mjlab.sensor import ContactMatch, ContactSensorCfg

    from . import mdp

    hands = ContactSensorCfg(
      name="hands_ground",
      primary=ContactMatch(mode="subtree", pattern=r"^(Left_Arm_2|Right_Arm_2)$", entity="robot"),
      secondary=ContactMatch(mode="body", pattern="terrain"),
      fields=("found",),
      reduce="netforce",
      num_slots=1,
    )
    cfg.scene.sensors = tuple(cfg.scene.sensors) + (hands,)
    cfg.rewards["hands_ground"] = RewardTermCfg(
      func=mdp.body_ground_contact_cost, weight=w_hands,
      params={"sensor_name": hands.name, "settle_steps": SETTLE_STEPS},
    )
  return cfg
