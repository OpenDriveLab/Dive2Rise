"""Reference-motion library for the AMP style reward.

Loads the K1 clips produced by ``retarget_v2`` (whole-trajectory floating-base IK, see
``retarget_v2/README.md``), maps them to the MJCF joint order (= mjlab robot joint order).
Libraries (directory names under the motion root):

  v2fapesp : fapesp/    goalkeeper penalty dives (FAPESP 3D reconstruction)
  v2gvhmr  : gvhmr/     goalkeeper dives / step-and-dive, GVHMR reconstructions from video
  v2style  : 100style/  100STYLE locomotion
  v2lafan  : lafan1/    LAFAN1 locomotion

The motion root defaults to ``<repo>/retarget_v2/out`` and can be overridden with the
``K1_MOTION_ROOT`` environment variable. The raw datasets are not redistributed; how to
obtain them and rebuild the libraries is in ``retarget_v2/README.md``.

Every clip comes back as a ``Clip`` with joint positions in MJCF order at ``fps`` Hz plus the
root (Trunk) pose.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]  # repository root
K1_XML = ROOT / "booster_assets/robots/K1/K1_22dof.xml"
MOTION_ROOT_ENV = "K1_MOTION_ROOT"


def motion_root() -> Path:
  """Directory holding the retarget_v2 libraries (``$K1_MOTION_ROOT`` or ``<repo>/retarget_v2/out``)."""

  env = os.environ.get(MOTION_ROOT_ENV)
  return Path(env).expanduser() if env else ROOT / "retarget_v2/out"

# MJCF order (mjlab joint order).
MJCF_JOINTS = (
  "AAHead_yaw", "Head_pitch",
  "ALeft_Shoulder_Pitch", "Left_Shoulder_Roll", "Left_Elbow_Pitch", "Left_Elbow_Yaw",
  "ARight_Shoulder_Pitch", "Right_Shoulder_Roll", "Right_Elbow_Pitch", "Right_Elbow_Yaw",
  "Left_Hip_Pitch", "Left_Hip_Roll", "Left_Hip_Yaw", "Left_Knee_Pitch", "Left_Ankle_Pitch",
  "Left_Ankle_Roll",
  "Right_Hip_Pitch", "Right_Hip_Roll", "Right_Hip_Yaw", "Right_Knee_Pitch", "Right_Ankle_Pitch",
  "Right_Ankle_Roll",
)

# Left/right mirror in MJCF order: (index of the partner joint, sign).
# Pitch joints keep their sign, roll / yaw joints flip (sagittal-plane reflection).
def _mirror_table() -> tuple[np.ndarray, np.ndarray]:
  idx, sign = [], []
  for n in MJCF_JOINTS:
    if n == "AAHead_yaw":
      idx.append(MJCF_JOINTS.index(n)); sign.append(-1.0); continue
    if n == "Head_pitch":
      idx.append(MJCF_JOINTS.index(n)); sign.append(1.0); continue
    if "Left" in n:
      p = n.replace("Left", "Right")
    else:
      p = n.replace("Right", "Left")
    idx.append(MJCF_JOINTS.index(p))
    sign.append(-1.0 if ("Roll" in n or "Yaw" in n) else 1.0)
  return np.array(idx), np.array(sign)


MIRROR_IDX, MIRROR_SIGN = _mirror_table()


@dataclass
class Clip:
  name: str
  lib: str
  fps: float
  q: np.ndarray  # (T, 22) MJCF order
  root_pos: np.ndarray | None = None  # (T, 3)
  root_quat: np.ndarray | None = None  # (T, 4) wxyz
  meta: dict = field(default_factory=dict)

  @property
  def T(self) -> int:
    return int(self.q.shape[0])


def _to_mjcf(q: np.ndarray, names) -> np.ndarray:
  names = [str(n) for n in names]
  out = np.zeros((q.shape[0], len(MJCF_JOINTS)), np.float64)
  for j, n in enumerate(MJCF_JOINTS):
    out[:, j] = q[:, names.index(n)]
  return out


def _np(x) -> np.ndarray:
  if hasattr(x, "detach"):
    x = x.detach().cpu().numpy()
  return np.asarray(x, dtype=np.float64)


# retarget_v2 (whole-trajectory floating-base IK, see retarget_v2/README.md): joint limits
# respected, |qd| <= 15 rad/s, no ground penetration. Stored in MJCF order at the true fps.
V2_DIRS = {"v2fapesp": "fapesp", "v2gvhmr": "gvhmr", "v2style": "100style", "v2lafan": "lafan1"}


def load_v2(lib: str) -> list[Clip]:
  import json

  lib_dir = motion_root() / V2_DIRS[lib]
  files = sorted(lib_dir.glob("*.npz"))
  if not files:
    raise FileNotFoundError(
      f"AMP motion library '{lib}' not found: no *.npz in {lib_dir}. The AMP style reward of "
      f"the save tasks needs the retargeted reference clips, which are not shipped. Build them "
      f"with retarget_v2 (see retarget_v2/README.md, 'Getting the data'), or point "
      f"{MOTION_ROOT_ENV} at a directory containing {sorted(set(V2_DIRS.values()))}."
    )
  clips = []
  for f in files:
    d = np.load(f, allow_pickle=True)
    meta = json.loads(str(d["meta"])) if "meta" in d else {}
    clips.append(Clip(
      name=f.stem, lib=lib, fps=float(d["fps"]),
      q=_to_mjcf(np.asarray(d["joint_pos"], np.float64), d["joint_names"]),
      root_pos=np.asarray(d["root_pos"], np.float64), root_quat=np.asarray(d["root_quat_wxyz"], np.float64),
      meta={"side_label": meta.get("meta", {}).get("side", "?")},
    ))
  return clips


LOADERS = {k: (lambda k=k: load_v2(k)) for k in V2_DIRS}


def load_library(libs: tuple[str, ...] = tuple(V2_DIRS)) -> list[Clip]:
  out = []
  for lib in libs:
    out += LOADERS[lib]()
  return out


def resample(clip: Clip, fps: float) -> Clip:
  """Linear resampling in joint space (quats: normalised lerp)."""

  if abs(clip.fps - fps) < 1e-6:
    return clip
  dur = (clip.T - 1) / clip.fps
  n = int(np.floor(dur * fps)) + 1
  t_src = np.arange(clip.T) / clip.fps
  t_dst = np.arange(n) / fps

  def interp(x):
    return np.stack([np.interp(t_dst, t_src, x[:, k]) for k in range(x.shape[1])], 1)

  rq = None
  if clip.root_quat is not None:
    q = clip.root_quat.copy()
    for i in range(1, len(q)):  # hemisphere continuity
      if np.dot(q[i], q[i - 1]) < 0:
        q[i] = -q[i]
    rq = interp(q)
    rq /= np.linalg.norm(rq, axis=1, keepdims=True)
  return Clip(
    name=clip.name, lib=clip.lib, fps=fps, q=interp(clip.q),
    root_pos=None if clip.root_pos is None else interp(clip.root_pos), root_quat=rq, meta=dict(clip.meta),
  )


def mirror_q(q: np.ndarray) -> np.ndarray:
  """Mirror joint trajectories left <-> right (MJCF order)."""

  return q[..., MIRROR_IDX] * MIRROR_SIGN
