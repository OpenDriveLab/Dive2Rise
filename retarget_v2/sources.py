"""Human motion sources -> canonical keypoints (world, z-up, right-handed, metres).

Canonical keypoints (all (T,3)):
  pelvis l_hip r_hip l_knee r_knee l_ankle r_ankle l_toe r_toe l_heel r_heel
  neck head l_shoulder r_shoulder l_elbow r_elbow l_wrist r_wrist

Sources
  fapesp : OpenPose BODY_25 3D reconstruction (+1 extra point), 120 Hz capture (files claim
           nothing; ballistic fit of the flight phase gives ~110 fps), left-handed axes
           (x forward, y right, z up) -> y flipped.
  bvh    : 100STYLE (60 fps) and LAFAN1 (30 fps), y-up, centimetres.
  gvhmr  : GVHMR smpl_params_global (y-up). No SMPL model file is needed: the rest skeleton
           is the SMPL neutral mean-shape joint template (zero betas), good to ~1-2 cm, which
           is far below what the direction-based retarget is sensitive to.
"""

from __future__ import annotations

import os
import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
KP = ("pelvis", "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle", "l_toe", "r_toe",
      "l_heel", "r_heel", "neck", "head", "l_shoulder", "r_shoulder", "l_elbow", "r_elbow",
      "l_wrist", "r_wrist")


@dataclass
class Human:
  name: str
  lib: str
  fps: float
  kp: dict[str, np.ndarray]
  meta: dict = field(default_factory=dict)

  @property
  def T(self) -> int:
    return len(self.kp["pelvis"])


# ----------------------------------------------------------------------------- helpers
def gaussian_smooth(x: np.ndarray, sigma_frames: float) -> np.ndarray:
  if sigma_frames <= 0:
    return x
  r = int(np.ceil(3 * sigma_frames))
  k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma_frames) ** 2)
  k /= k.sum()
  pad = np.concatenate([np.repeat(x[:1], r, 0), x, np.repeat(x[-1:], r, 0)], 0)
  out = np.empty_like(x)
  flat = pad.reshape(pad.shape[0], -1)
  o = out.reshape(out.shape[0], -1)
  for j in range(flat.shape[1]):
    o[:, j] = np.convolve(flat[:, j], k, mode="valid")
  return out


def resample(h: Human, fps: float) -> Human:
  if abs(h.fps - fps) < 1e-6:
    return h
  dur = (h.T - 1) / h.fps
  n = int(np.floor(dur * fps + 1e-6)) + 1
  ts, td = np.arange(h.T) / h.fps, np.arange(n) / fps
  kp = {k: np.stack([np.interp(td, ts, v[:, i]) for i in range(3)], 1) for k, v in h.kp.items()}
  return Human(h.name, h.lib, fps, kp, dict(h.meta, source_fps=h.meta.get("source_fps", h.fps)))


def add_heels(kp: dict[str, np.ndarray]) -> None:
  """Heel proxy for skeletons without a heel joint: below the ankle, slightly behind."""
  for s in ("l", "r"):
    if f"{s}_heel" in kp:
      continue
    a, t = kp[f"{s}_ankle"], kp[f"{s}_toe"]
    fwd = t - a
    fwd[:, 2] = 0
    fwd /= np.linalg.norm(fwd, axis=1, keepdims=True) + 1e-9
    ankle_h = np.percentile(a[:, 2] - np.minimum(a[:, 2], t[:, 2]), 50)
    kp[f"{s}_heel"] = a - 0.05 * fwd - np.array([0, 0, max(ankle_h, 0.05)])


def ground_and_check(h: Human) -> Human:
  """Shift so the ground is z=0 (2nd percentile of the lowest foot point) and check
  handedness (forward = left x up must point from ankle to toe)."""
  low = np.minimum.reduce([h.kp[k][:, 2] for k in ("l_toe", "r_toe", "l_heel", "r_heel")])
  g = float(np.percentile(low, 2))
  for k in h.kp:
    h.kp[k] = h.kp[k] - np.array([0, 0, g])
  lat = h.kp["l_hip"] - h.kp["r_hip"]
  up = h.kp["neck"] - h.kp["pelvis"]
  fwd = np.cross(lat, up)
  foot = (h.kp["l_toe"] - h.kp["l_heel"]) + (h.kp["r_toe"] - h.kp["r_heel"])
  s = float(np.mean(np.sum(fwd * foot, 1) > 0))
  h.meta["handedness_ok_frac"] = s
  if s < 0.5:
    raise ValueError(f"{h.lib}/{h.name}: left/right looks mirrored ({s:.2f})")
  return h


def leg_length(h: Human) -> float:
  ls = []
  for s in ("l", "r"):
    ls.append(np.linalg.norm(h.kp[f"{s}_knee"] - h.kp[f"{s}_hip"], axis=1)
              + np.linalg.norm(h.kp[f"{s}_ankle"] - h.kp[f"{s}_knee"], axis=1))
  return float(np.median(np.concatenate(ls)))


# ----------------------------------------------------------------------------- FAPESP
# Raw human data (not redistributed; see README.md, "Getting the data"):
#   $K1_RAW_DATA/{fapesp/*.3d, 100style/*.bvh + Frame_Cuts.csv, lafan1/*.bvh, gvhmr/<cut>/hmr4d_results.pt}
RAW = Path(os.environ.get("K1_RAW_DATA", ROOT / "retarget_source_data")).expanduser()
FAPESP_DIR = RAW / "fapesp"
FAPESP_FPS = 120.0
_B25 = {"neck": [1], "r_shoulder": [2], "r_elbow": [3], "r_wrist": [4], "l_shoulder": [5],
        "l_elbow": [6], "l_wrist": [7], "r_hip": [9], "r_knee": [10], "r_ankle": [11],
        "l_hip": [12], "l_knee": [13], "l_ankle": [14], "head": [17, 18], "l_toe": [19, 20],
        "l_heel": [21], "r_toe": [22, 23], "r_heel": [24]}


def load_fapesp(path: Path) -> Human:
  d = np.loadtxt(path)
  k = d.reshape(len(d), -1, 3) * np.array([1, -1, 1])  # left-handed -> right-handed
  k = gaussian_smooth(k, 1.5)  # ~12 ms at 120 Hz: marker jitter only
  kp = {n: k[:, ids].mean(1) for n, ids in _B25.items()}
  kp["pelvis"] = 0.5 * (kp["l_hip"] + kp["r_hip"])
  side = {"D": "right", "E": "left"}[path.stem[-1]]
  return ground_and_check(Human(path.stem, "fapesp", FAPESP_FPS, kp, {"side": side, "source": str(path)}))


# ----------------------------------------------------------------------------- BVH
def _rot(axis: str, deg: np.ndarray) -> np.ndarray:
  a = np.deg2rad(deg); c, s = np.cos(a), np.sin(a); o, z = np.ones_like(a), np.zeros_like(a)
  m = {"X": [[o, z, z], [z, c, -s], [z, s, c]], "Y": [[c, z, s], [z, o, z], [-s, z, c]],
       "Z": [[c, -s, z], [s, c, z], [z, z, o]]}[axis]
  return np.stack([np.stack(r, -1) for r in m], -2)


def bvh_positions(path: Path, start: int = 0, stop: int | None = None, step: int = 1):
  lines = path.read_text().splitlines()
  joints, stack, cur = [], [], None
  i = 0
  while lines[i].strip() != "MOTION":
    tok = lines[i].split()
    if tok and tok[0] in ("ROOT", "JOINT"):
      joints.append([tok[1], stack[-1] if stack else None, None, ()]); cur = tok[1]
    elif tok and tok[0] == "End":
      joints.append([None, stack[-1], None, ()]); cur = None
    elif tok and tok[0] == "OFFSET":
      joints[-1][2] = np.array([float(v) for v in tok[1:4]])
    elif tok and tok[0] == "CHANNELS":
      joints[-1][3] = tuple(tok[2:])
    elif tok and tok[0] == "{":
      stack.append(cur)
    elif tok and tok[0] == "}":
      stack.pop()
    i += 1
  n = int(lines[i + 1].split(":")[1]); ft = float(lines[i + 2].split(":")[1])
  rows = lines[i + 3 + start: i + 3 + (stop if stop is not None else n): step]
  F = np.array([[float(v) for v in r.split()] for r in rows])
  T = len(F); pos, rot, c = {}, {}, 0
  for name, parent, off, ch in joints:
    lp = np.repeat(off[None], T, 0).astype(np.float64); lr = np.repeat(np.eye(3)[None], T, 0)
    for chn in ch:
      v = F[:, c]; c += 1
      if chn.endswith("position"):
        lp[:, "XYZ".index(chn[0])] = v
      else:
        lr = lr @ _rot(chn[0], v)
    if name is None:
      continue
    if parent is None:
      pos[name], rot[name] = lp, lr
    else:
      pos[name] = pos[parent] + np.einsum("tij,tj->ti", rot[parent], lp)
      rot[name] = rot[parent] @ lr
  return pos, 1.0 / ft / step


def _yup_to_zup(x: np.ndarray) -> np.ndarray:
  return np.stack([x[..., 2], x[..., 0], x[..., 1]], -1)  # (x,y,z)_yup -> (z,x,y): right-handed


_BVH_MAPS = {
  "100style": {"pelvis": "Hips", "l_hip": "LeftHip", "r_hip": "RightHip", "l_knee": "LeftKnee",
               "r_knee": "RightKnee", "l_ankle": "LeftAnkle", "r_ankle": "RightAnkle",
               "l_toe": "LeftToe", "r_toe": "RightToe", "neck": "Neck", "head": "Head",
               "l_shoulder": "LeftShoulder", "r_shoulder": "RightShoulder", "l_elbow": "LeftElbow",
               "r_elbow": "RightElbow", "l_wrist": "LeftWrist", "r_wrist": "RightWrist"},
  "lafan1": {"pelvis": "Hips", "l_hip": "LeftUpLeg", "r_hip": "RightUpLeg", "l_knee": "LeftLeg",
             "r_knee": "RightLeg", "l_ankle": "LeftFoot", "r_ankle": "RightFoot", "l_toe": "LeftToe",
             "r_toe": "RightToe", "neck": "Neck", "head": "Head", "l_shoulder": "LeftArm",
             "r_shoulder": "RightArm", "l_elbow": "LeftForeArm", "r_elbow": "RightForeArm",
             "l_wrist": "LeftHand", "r_wrist": "RightHand"},
}


def load_bvh(path: Path, lib: str, name: str, start: int, stop: int, step: int = 1, meta=None) -> Human:
  pos, fps = bvh_positions(path, start, stop, step)
  kp = {k: _yup_to_zup(pos[v]) * 0.01 for k, v in _BVH_MAPS[lib].items()}
  # BVH "Hips" sits above the hip joints; use the hip-joint midpoint like the other sources.
  kp["pelvis"] = 0.5 * (kp["l_hip"] + kp["r_hip"])
  add_heels(kp)
  return ground_and_check(Human(name, lib, fps, kp, dict(meta or {}, source=str(path), frames=[start, stop])))


# ----------------------------------------------------------------------------- GVHMR / SMPL
SMPL_PARENTS = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19]
# SMPL neutral, zero betas, rest joints (y-up, x = body left).
SMPL_J = np.array([
  [-0.0018, -0.2233, 0.0282], [0.0695, -0.3166, 0.0219], [-0.0677, -0.3147, 0.0214],
  [-0.0025, -0.1089, 0.0011], [0.1038, -0.6995, 0.0161], [-0.1060, -0.7063, 0.0198],
  [0.0055, 0.0256, 0.0262], [0.0886, -1.1009, -0.0234], [-0.0919, -1.1034, -0.0249],
  [0.0027, 0.0794, 0.0287], [0.1194, -1.1585, 0.0960], [-0.1213, -1.1559, 0.1007],
  [-0.0019, 0.2908, -0.0172], [0.0770, 0.2001, -0.0050], [-0.0787, 0.1991, -0.0115],
  [0.0042, 0.3570, 0.0393], [0.1717, 0.2290, -0.0185], [-0.1744, 0.2259, -0.0227],
  [0.4320, 0.2135, -0.0397], [-0.4317, 0.2111, -0.0430], [0.6811, 0.2210, -0.0453],
  [-0.6827, 0.2196, -0.0482],
])
_SMPL_MAP = {"l_hip": 1, "r_hip": 2, "l_knee": 4, "r_knee": 5, "l_ankle": 7, "r_ankle": 8,
             "l_toe": 10, "r_toe": 11, "neck": 12, "head": 15, "l_shoulder": 16, "r_shoulder": 17,
             "l_elbow": 18, "r_elbow": 19, "l_wrist": 20, "r_wrist": 21}


def _aa_to_mat(aa: np.ndarray) -> np.ndarray:
  th = np.linalg.norm(aa, axis=-1, keepdims=True)
  k = aa / np.maximum(th, 1e-9)
  K = np.zeros(aa.shape[:-1] + (3, 3))
  K[..., 0, 1], K[..., 0, 2], K[..., 1, 0] = -k[..., 2], k[..., 1], k[..., 2]
  K[..., 1, 2], K[..., 2, 0], K[..., 2, 1] = -k[..., 0], -k[..., 1], k[..., 0]
  th = th[..., None]
  return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)


def smpl_joints(go: np.ndarray, bp: np.ndarray, tr: np.ndarray) -> np.ndarray:
  T = go.shape[0]
  R = np.concatenate([go[:, None], bp.reshape(T, 21, 3)], 1)
  Rm = _aa_to_mat(R)
  J = np.zeros((T, 22, 3)); G = np.zeros((T, 22, 3, 3))
  for j, p in enumerate(SMPL_PARENTS):
    if p < 0:
      G[:, j] = Rm[:, j]; J[:, j] = SMPL_J[0] + tr
    else:
      G[:, j] = G[:, p] @ Rm[:, j]
      J[:, j] = J[:, p] + np.einsum("tij,j->ti", G[:, p], SMPL_J[j] - SMPL_J[p])
  return J


def mp4_fps(path: Path) -> float:
  """Video frame rate from the mp4 header (mdhd timescale / stts delta of the video track)."""
  data = path.read_bytes()

  def boxes(buf, off, end):
    while off + 8 <= end:
      size, typ = struct.unpack(">I4s", buf[off:off + 8])
      hdr = 8
      if size == 1:
        size = struct.unpack(">Q", buf[off + 8:off + 16])[0]; hdr = 16
      if size == 0:
        size = end - off
      yield typ.decode("latin1"), off + hdr, off + size
      off += size

  def find(buf, off, end, path_):
    for typ, s, e in boxes(buf, off, end):
      if typ == path_[0]:
        if len(path_) == 1:
          yield s, e
        else:
          yield from find(buf, s, e, path_[1:])

  for s, e in find(data, 0, len(data), ["moov", "trak"]):
    hdlr = next(find(data, s, e, ["mdia", "hdlr"]), None)
    if hdlr is None or data[hdlr[0] + 8:hdlr[0] + 12] != b"vide":
      continue
    ms, _ = next(find(data, s, e, ["mdia", "mdhd"]))
    ver = data[ms]
    ts = struct.unpack(">I", data[ms + (20 if ver == 1 else 12): ms + (24 if ver == 1 else 16)])[0]
    ss, _ = next(find(data, s, e, ["mdia", "minf", "stbl", "stts"]))
    n = struct.unpack(">I", data[ss + 4:ss + 8])[0]
    cnt, tot = 0, 0
    for i in range(n):
      c, dlt = struct.unpack(">II", data[ss + 8 + 8 * i: ss + 16 + 8 * i]); cnt += c; tot += c * dlt
    return ts * cnt / tot
  raise ValueError(f"no video track in {path}")


def load_gvhmr(result: Path, name: str, fps: float, meta=None, start: int = 0) -> Human:
  import torch

  d = torch.load(result, map_location="cpu", weights_only=False)["smpl_params_global"]
  g = {k: v.numpy().astype(np.float64)[start:] for k, v in d.items()}
  J = smpl_joints(g["global_orient"], g["body_pose"], g["transl"])
  kp = {k: _yup_to_zup(J[:, i]) for k, i in _SMPL_MAP.items()}
  # SMPL x = body left; y-up -> (z, x, y) keeps it right-handed.
  kp["pelvis"] = 0.5 * (kp["l_hip"] + kp["r_hip"])
  add_heels(kp)
  return ground_and_check(Human(name, "gvhmr", fps, kp, dict(meta or {}, source=str(result))))
