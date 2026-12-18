"""Differentiable K1 forward kinematics (torch), built directly from K1_22dof.xml.

Everything here is in MJCF joint order (= mjlab order, see MJCF_JOINTS).

K1 arm note: the joint called ``Elbow_Pitch`` sits 4.4 cm from the shoulder and twists the
upper arm about its own axis; the real elbow flexion is ``Elbow_Yaw`` at ``hand_link``,
16.6 cm from the shoulder. So human shoulder->elbow maps to Arm_2 -> hand_link and human
elbow->wrist maps to hand_link -> hand tip.
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
K1_XML = ROOT / "booster_assets/robots/K1/K1_22dof.xml"

MJCF_JOINTS = (
  "AAHead_yaw", "Head_pitch",
  "ALeft_Shoulder_Pitch", "Left_Shoulder_Roll", "Left_Elbow_Pitch", "Left_Elbow_Yaw",
  "ARight_Shoulder_Pitch", "Right_Shoulder_Roll", "Right_Elbow_Pitch", "Right_Elbow_Yaw",
  "Left_Hip_Pitch", "Left_Hip_Roll", "Left_Hip_Yaw", "Left_Knee_Pitch", "Left_Ankle_Pitch",
  "Left_Ankle_Roll",
  "Right_Hip_Pitch", "Right_Hip_Roll", "Right_Hip_Yaw", "Right_Knee_Pitch", "Right_Ankle_Pitch",
  "Right_Ankle_Roll",
)

# = k1_goalkeeper_mjlab k1/constants.py READY_JOINT_POS
READY = {
  "ALeft_Shoulder_Pitch": 0.10, "ARight_Shoulder_Pitch": 0.10,
  "Left_Shoulder_Roll": -1.10, "Right_Shoulder_Roll": 1.10,
  "Left_Elbow_Pitch": 0.40, "Right_Elbow_Pitch": 0.40,
  "Left_Hip_Pitch": -0.15, "Right_Hip_Pitch": -0.15,
  "Left_Knee_Pitch": 0.35, "Right_Knee_Pitch": 0.35,
  "Left_Ankle_Pitch": -0.18, "Right_Ankle_Pitch": -0.18,
}

# Foot collision box (both feet): pos (0.026, 0, -0.02), half size (0.09, 0.035, 0.018).
_FX0, _FX1, _FY, _FZ = 0.026 - 0.09, 0.026 + 0.09, 0.035, -0.02 - 0.018

# Named robot points: body, offset in body frame.
POINTS = {
  "pelvis": ("Trunk", (0.0, 0.0, -0.077)),
  "l_hip": ("Left_Hip_Pitch", (0, 0, 0)), "r_hip": ("Right_Hip_Pitch", (0, 0, 0)),
  "l_knee": ("Left_Shank", (0, 0, 0)), "r_knee": ("Right_Shank", (0, 0, 0)),
  "l_ankle": ("Left_Ankle_Cross", (0, 0, 0)), "r_ankle": ("Right_Ankle_Cross", (0, 0, 0)),
  "l_toe": ("left_foot_link", (_FX1, 0, _FZ)), "r_toe": ("right_foot_link", (_FX1, 0, _FZ)),
  "l_heel": ("left_foot_link", (_FX0, 0, _FZ)), "r_heel": ("right_foot_link", (_FX0, 0, _FZ)),
  "l_shoulder": ("Left_Arm_2", (0, 0, 0)), "r_shoulder": ("Right_Arm_2", (0, 0, 0)),
  "l_elbow": ("left_hand_link", (0, 0, 0)), "r_elbow": ("right_hand_link", (0, 0, 0)),
  "l_wrist": ("left_hand_link", (0.0, 0.0846, 0.0087)), "r_wrist": ("right_hand_link", (0.0, -0.0846, 0.0087)),
  "head": ("Head_2", (0.0, 0.0, 0.05)),
}

# Sole corners (contact), per foot: toe pair then heel pair.
SOLE = {
  "l": [("left_foot_link", (x, y, _FZ)) for x in (_FX1, _FX0) for y in (_FY, -_FY)],
  "r": [("right_foot_link", (x, y, _FZ)) for x in (_FX1, _FX0) for y in (_FY, -_FY)],
}

# Ground-penetration probes (hand-placed, kept for reference; PROBES below is generated from
# the collision geoms' bounding boxes, which also covers the arm / hand meshes).
_HAND_PROBES = (
  [(b, o, 0.0) for side in ("l", "r") for b, o in SOLE[side]]
  + [(f"{s}_Shank", (0, 0, z), 0.035) for s in ("Left", "Right") for z in (0.0, -0.08, -0.18)]
  + [(f"{s}_Hip_Yaw", (0, 0, -0.03), 0.04) for s in ("Left", "Right")]
  + [("Trunk", (x, y, z), 0.0) for x in (-0.06, 0.06) for y in (-0.08, 0.08) for z in (0.0, 0.2)]
  + [("Trunk", (0, 0, -0.06), 0.05), ("Head_2", (0, 0, 0.05), 0.08)]
  + [(f"{s}_Arm_2", (0, 0, 0), 0.035) for s in ("Left", "Right")]
  + [("left_hand_link", (0, 0, 0), 0.03), ("right_hand_link", (0, 0, 0), 0.03)]
  + [("left_hand_link", (0, 0.0846, 0.0087), 0.02), ("right_hand_link", (0, -0.0846, 0.0087), 0.02)]
)


def _quat_to_mat(q):
  w, x, y, z = q
  return np.array([
    [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
    [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
    [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
  ])


def _collision_probes():
  """8 bounding-box corners of every collidable geom, in its body frame."""
  m = mujoco.MjModel.from_xml_path(str(K1_XML))
  out = []
  signs = np.array([[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)], float)
  for g in range(m.ngeom):
    if m.geom_contype[g] == 0 or m.geom_bodyid[g] == 0:
      continue
    c, h = m.geom_aabb[g][:3], m.geom_aabb[g][3:]
    R = _quat_to_mat(m.geom_quat[g])
    for s in signs:
      out.append((m.body(m.geom_bodyid[g]).name, tuple(m.geom_pos[g] + R @ (c + h * s)), 0.0))
  return tuple(out)


PROBES = _collision_probes()

# Self-collision spheres (body, offset, radius), sized from the collision geoms. The forearm
# + hand mesh runs ~0.23 m from hand_link along +-y.
def _arm(side):
  b, sg = ("left_hand_link", 1) if side == "l" else ("right_hand_link", -1)
  return [(b, (0.0, sg * y, 0.0), 0.033) for y in (0.0, 0.05, 0.10, 0.15, 0.20)]


def _leg(side):
  p = "Left" if side == "l" else "Right"
  return [(f"{p}_Hip_Roll", (0, 0, 0), 0.042), (f"{p}_Hip_Yaw", (0, 0, -0.03), 0.042),
          (f"{p}_Shank", (0, 0, 0), 0.045), (f"{p}_Shank", (0, 0, -0.10), 0.035), (f"{p}_Shank", (0, 0, -0.17), 0.035)]


def _foot(side):
  b = "left_foot_link" if side == "l" else "right_foot_link"
  return [(b, (x, 0.0, -0.02), 0.03) for x in (0.09, 0.03, -0.035)]


TRUNK_SPHERES = [("Trunk", (0.0, y, z), 0.06) for y in (-0.035, 0.035) for z in (0.05, 0.15)] + [("Trunk", (0, 0, -0.06), 0.05)]
SELF_PAIRS = [  # (group A, group B)
  (_arm("l"), _leg("l") + _leg("r") + TRUNK_SPHERES),
  (_arm("r"), _leg("l") + _leg("r") + TRUNK_SPHERES),
  (_foot("l") + _leg("l")[3:], _foot("r") + _leg("r")[3:]),
]


def axis_angle(axis: torch.Tensor, ang: torch.Tensor) -> torch.Tensor:
  """axis (3,), ang (T,) -> (T,3,3)."""
  x, y, z = axis
  c, s = torch.cos(ang), torch.sin(ang)
  C = 1 - c
  return torch.stack([
    torch.stack([c + x * x * C, x * y * C - z * s, x * z * C + y * s], -1),
    torch.stack([y * x * C + z * s, c + y * y * C, y * z * C - x * s], -1),
    torch.stack([z * x * C - y * s, z * y * C + x * s, c + z * z * C], -1),
  ], -2)


def rot6d_to_mat(r6: torch.Tensor) -> torch.Tensor:
  a, b = r6[..., :3], r6[..., 3:]
  x = torch.nn.functional.normalize(a, dim=-1)
  y = torch.nn.functional.normalize(b - (x * b).sum(-1, keepdim=True) * x, dim=-1)
  z = torch.cross(x, y, dim=-1)
  return torch.stack([x, y, z], -1)


def mat_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
  out = np.zeros((R.shape[0], 4))
  for i, m in enumerate(R):
    q = np.empty(4)
    mujoco.mju_mat2Quat(q, m.reshape(-1).astype(np.float64))
    out[i] = q
  for i in range(1, len(out)):
    if np.dot(out[i], out[i - 1]) < 0:
      out[i] = -out[i]
  return out


class K1:
  def __init__(self, device="cpu", dtype=torch.float32):
    self.device, self.dtype = torch.device(device), dtype
    m = mujoco.MjModel.from_xml_path(str(K1_XML))
    self.model = m
    t = lambda a: torch.as_tensor(np.asarray(a), dtype=dtype, device=self.device)  # noqa: E731
    jidx = {n: i for i, n in enumerate(MJCF_JOINTS)}
    self.bodies = []  # (name, parent_idx, pos, rot, axis or None, q index)
    names = [m.body(b).name for b in range(m.nbody)]
    self.body_index = {}
    for b in range(1, m.nbody):
      name = names[b]
      p = m.body_parentid[b]
      parent = self.body_index.get(names[p], -1)
      axis, qi = None, None
      if m.body_jntnum[b] == 1 and m.jnt_type[m.body_jntadr[b]] == mujoco.mjtJoint.mjJNT_HINGE:
        j = m.body_jntadr[b]
        axis, qi = t(m.jnt_axis[j]), jidx[m.joint(j).name]
      self.body_index[name] = len(self.bodies)
      self.bodies.append((name, parent, t(m.body_pos[b]), t(_quat_to_mat(m.body_quat[b])), axis, qi))
    jid = [m.joint(n).id for n in MJCF_JOINTS]
    self.lo, self.hi = t(m.jnt_range[jid, 0]), t(m.jnt_range[jid, 1])
    self.ready = t([READY.get(n, 0.0) for n in MJCF_JOINTS])

  def fk(self, root_pos: torch.Tensor, root_R: torch.Tensor, q: torch.Tensor):
    """root_pos (T,3), root_R (T,3,3), q (T,22) -> dict body -> (pos (T,3), R (T,3,3))."""
    out = {}
    for name, parent, pos, R, axis, qi in self.bodies:
      if parent < 0:
        out[name] = (root_pos, root_R)
        continue
      pp, pR = out[self.bodies[parent][0]]
      wp = pp + torch.einsum("tij,j->ti", pR, pos)
      wR = torch.einsum("tij,jk->tik", pR, R)
      if axis is not None:
        wR = wR @ axis_angle(axis, q[:, qi])
      out[name] = (wp, wR)
    return out

  def point(self, fk, body: str, off) -> torch.Tensor:
    p, R = fk[body]
    return p + torch.einsum("tij,j->ti", R, torch.as_tensor(off, dtype=self.dtype, device=self.device))

  def points(self, fk) -> dict[str, torch.Tensor]:
    return {k: self.point(fk, b, o) for k, (b, o) in POINTS.items()}


def _selftest():
  k = K1("cpu", torch.float64)
  m, d = k.model, mujoco.MjData(k.model)
  rng = np.random.default_rng(0)
  q = rng.uniform(k.lo.numpy(), k.hi.numpy())
  rq = rng.normal(size=4); rq /= np.linalg.norm(rq)
  rp = np.array([0.1, -0.2, 0.5])
  d.qpos[:3], d.qpos[3:7] = rp, rq
  for i, n in enumerate(MJCF_JOINTS):
    d.qpos[m.joint(n).qposadr[0]] = q[i]
  mujoco.mj_kinematics(m, d)
  fk = k.fk(torch.tensor(rp)[None], torch.tensor(_quat_to_mat(rq))[None], torch.tensor(q)[None])
  err = max(np.abs(fk[n][0][0].numpy() - d.xpos[m.body(n).id]).max() for n in k.body_index)
  print("fk max err", err)


if __name__ == "__main__":
  _selftest()
