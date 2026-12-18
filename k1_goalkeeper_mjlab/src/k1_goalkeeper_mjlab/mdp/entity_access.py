"""Compatibility layer over mjlab ``EntityData`` / sensor data field names.

mjlab is young and has already renamed some ``EntityData`` fields between releases
(``body_pos_w`` vs ``body_link_pos_w``, contact ``force`` vs ``netforce``, ...). Every
simulation-state read in this package goes through this module, so a rename on your
mjlab version shows up as one actionable error instead of a stack trace buried inside a
reward function.

If an error here fires, run ``python scripts/check_setup.py --probe`` and paste the
printed attribute list; each ``_pick`` call needs exactly one name added.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any, Sequence

import torch

if TYPE_CHECKING:
  from mjlab.entity import Entity
  from mjlab.managers.scene_entity_config import SceneEntityCfg


_BODY_POS = ("body_link_pos_w", "body_pos_w")
_BODY_QUAT = ("body_link_quat_w", "body_quat_w")
_BODY_LIN_VEL = ("body_link_lin_vel_w", "body_lin_vel_w")
_BODY_ANG_VEL = ("body_link_ang_vel_w", "body_ang_vel_w")
_ROOT_POS = ("root_link_pos_w", "root_pos_w")  # verified
_ROOT_QUAT = ("root_link_quat_w", "root_quat_w")
_ROOT_LIN_VEL = ("root_link_lin_vel_w", "root_lin_vel_w")
_ROOT_ANG_VEL = ("root_link_ang_vel_w", "root_ang_vel_w")
_JOINT_POS = ("joint_pos",)
_JOINT_VEL = ("joint_vel",)
_APPLIED_TORQUE = ("applied_torque", "applied_torques")
# Legacy switch for reproducing pre-fix results: ``K1_LEGACY_BODY_FRAME=1`` restores the
# forward-rotation behaviour that every checkpoint before 2026-11-10 was trained under.
_LEGACY_BODY_FRAME = os.environ.get("K1_LEGACY_BODY_FRAME", "0") not in ("0", "", "false", "False")


_BODY_NAMES = ("body_names", "body_link_names")
_JOINT_NAMES = ("joint_names",)


def _pick(data: Any, names: Sequence[str], what: str) -> torch.Tensor:
  for name in names:
    if hasattr(data, name):
      return getattr(data, name)
  available = ", ".join(sorted(a for a in dir(data) if not a.startswith("_")))
  raise AttributeError(
    f"mjlab EntityData has no {what} field among {tuple(names)}. "
    f"Available attributes: {available}. "
    "Add the correct name to mdp/entity_access.py."
  )


def _names(obj: Any, candidates: Sequence[str], what: str) -> list[str]:
  for name in candidates:
    value = getattr(obj, name, None)
    if value is not None:
      return list(value)
  available = ", ".join(sorted(a for a in dir(obj) if not a.startswith("_")))
  raise AttributeError(
    f"Cannot read {what} names from {type(obj).__name__}; tried {tuple(candidates)}. "
    f"Available attributes: {available}."
  )


# --------------------------------------------------------------------------- naming


def body_names(entity: "Entity") -> list[str]:
  return _names(entity, _BODY_NAMES, "body")


def joint_names(entity: "Entity") -> list[str]:
  return _names(entity, _JOINT_NAMES, "joint")


def resolve_body_ids(entity: "Entity", asset_cfg: "SceneEntityCfg | None") -> list[int]:
  if asset_cfg is None:
    return list(range(len(body_names(entity))))
  ids = getattr(asset_cfg, "body_ids", None)
  if ids is not None:
    return [int(i) for i in ids]
  names = getattr(asset_cfg, "body_names", None)
  if names is None:
    raise AttributeError(
      "SceneEntityCfg has neither body_ids nor body_names; pass "
      "SceneEntityCfg('robot', body_names=('left_hand_link',)) where the term is declared."
    )
  all_names = body_names(entity)
  resolved = []
  for name in names:
    if name not in all_names:
      raise ValueError(f"body {name!r} not found on the entity; available: {all_names}")
    resolved.append(all_names.index(name))
  return resolved


# --------------------------------------------------------------------------- state


def body_pos_w(entity: "Entity", body_ids: Sequence[int] | None = None) -> torch.Tensor:
  values = _pick(entity.data, _BODY_POS, "body position")
  return values if body_ids is None else values[:, list(body_ids)]


def body_quat_w(entity: "Entity", body_ids: Sequence[int] | None = None) -> torch.Tensor:
  values = _pick(entity.data, _BODY_QUAT, "body orientation")
  return values if body_ids is None else values[:, list(body_ids)]


def body_lin_vel_w(entity: "Entity", body_ids: Sequence[int] | None = None) -> torch.Tensor:
  values = _pick(entity.data, _BODY_LIN_VEL, "body linear velocity")
  return values if body_ids is None else values[:, list(body_ids)]


def body_ang_vel_w(entity: "Entity", body_ids: Sequence[int] | None = None) -> torch.Tensor:
  values = _pick(entity.data, _BODY_ANG_VEL, "body angular velocity")
  return values if body_ids is None else values[:, list(body_ids)]


def root_pos_w(entity: "Entity") -> torch.Tensor:
  return _pick(entity.data, _ROOT_POS, "root position")


def root_quat_w(entity: "Entity") -> torch.Tensor:
  return _pick(entity.data, _ROOT_QUAT, "root orientation")


def root_lin_vel_w(entity: "Entity") -> torch.Tensor:
  return _pick(entity.data, _ROOT_LIN_VEL, "root linear velocity")


def joint_pos(entity: "Entity") -> torch.Tensor:
  return _pick(entity.data, _JOINT_POS, "joint position")


def joint_vel(entity: "Entity") -> torch.Tensor:
  return _pick(entity.data, _JOINT_VEL, "joint velocity")


def applied_torque(entity: "Entity") -> torch.Tensor | None:
  for name in _APPLIED_TORQUE:
    value = getattr(entity.data, name, None)
    if value is not None:
      return value
  return None


# --------------------------------------------------------------------------- sensors


def max_contact_force(env: Any, sensor_name: str) -> torch.Tensor:
  """Per-env maximum contact force magnitude over the sensor slots, in newtons."""

  sensor = env.scene.sensors[sensor_name]
  data = sensor.data
  force = None
  for name in ("force", "netforce", "forces", "net_forces"):
    value = getattr(data, name, None)
    if value is not None:
      force = value
      break
  if force is None:
    available = ", ".join(sorted(a for a in dir(data) if not a.startswith("_")))
    raise AttributeError(
      f"Contact sensor data has no force field; available: {available}. "
      "Set fields=('found', 'force') on the ContactSensorCfg and update "
      "mdp/entity_access.py if your mjlab version renamed it."
    )
  magnitude = torch.linalg.vector_norm(force, dim=-1)
  if magnitude.ndim < 2:
    return magnitude
  return magnitude.amax(dim=-1)


def contact_found(env: Any, sensor_name: str) -> torch.Tensor:
  """Per-env boolean: did any matched geom pair touch this step."""

  sensor = env.scene.sensors[sensor_name]
  found = getattr(sensor.data, "found", None)
  if found is None:
    available = ", ".join(sorted(a for a in dir(sensor.data) if not a.startswith("_")))
    raise AttributeError(
      f"Contact sensor data has no 'found' field; available: {available}. "
      "Add found to ContactSensorCfg.fields."
    )
  if found.ndim == 1:
    return found.bool()
  return found.bool().any(dim=-1)


# --------------------------------------------------------------------------- math


def quat_apply_inverse(quat: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
  """Rotate ``vec`` by the inverse of ``quat`` (w, x, y, z convention).

  This used to expand the rotation matrix by hand and apply the FORWARD rotation
  (``quat_apply``), which mirrored every body-frame quantity once the trunk tilted: at a
  30 deg pitch the gravity x-component flipped sign. The deploy code uses
  ``lab_api.math.quat_apply_inverse`` (the true inverse), so the bug also made the sim
  disagree with the robot during a dive. Now matches mjlab's implementation.
  """

  if _LEGACY_BODY_FRAME:
    # Reproduces the forward-rotation bug so the checkpoints trained before the fix can
    # still be evaluated under the convention they learned. Never enable for training.
    w, x, y, z = quat.unbind(dim=-1)
    r00 = 1.0 - 2.0 * (y * y + z * z)
    r01 = 2.0 * (x * y + w * z)
    r02 = 2.0 * (x * z - w * y)
    r10 = 2.0 * (x * y - w * z)
    r11 = 1.0 - 2.0 * (x * x + z * z)
    r12 = 2.0 * (y * z + w * x)
    r20 = 2.0 * (x * z + w * y)
    r21 = 2.0 * (y * z - w * x)
    r22 = 1.0 - 2.0 * (x * x + y * y)
    vx, vy, vz = vec.unbind(dim=-1)
    return torch.stack(
      (
        r00 * vx + r10 * vy + r20 * vz,
        r01 * vx + r11 * vy + r21 * vz,
        r02 * vx + r12 * vy + r22 * vz,
      ),
      dim=-1,
    )
  xyz = quat[..., 1:]
  t = 2.0 * torch.cross(xyz, vec, dim=-1)
  return vec - quat[..., :1] * t + torch.cross(xyz, t, dim=-1)


def projected_gravity_b(quat: torch.Tensor, gravity_w: torch.Tensor) -> torch.Tensor:
  gravity = gravity_w.to(quat.device, quat.dtype)
  if gravity.ndim == 1:
    gravity = gravity.unsqueeze(0).expand(quat.shape[0], -1)
  return quat_apply_inverse(quat, gravity)
