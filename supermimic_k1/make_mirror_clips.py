"""Left/right mirror of fork-format K1 clips (reflection through the world x-z plane).

joints: swap Left<->Right partners; roll / yaw joints (and head yaw) flip sign, pitch joints keep it
root:   pos (x, -y, z), quat wxyz (w, -x, y, -z), lin vel (vx, -vy, vz), ang vel (-wx, wy, -wz)

usage: python make_mirror_clips.py SRC_DIR DST_DIR [--check]
--check verifies with the task's FK that every mirrored tracked body equals its reflected partner.
"""
from __future__ import annotations

import argparse
import glob
import os
from pathlib import Path

import numpy as np


def mirror_table(names: list[str]) -> tuple[np.ndarray, np.ndarray]:
  idx, sign = [], []
  for n in names:
    if n in ("AAHead_yaw", "Head_pitch"):
      idx.append(names.index(n))
      sign.append(-1.0 if n == "AAHead_yaw" else 1.0)
      continue
    p = n.replace("Left", "Right") if "Left" in n else n.replace("Right", "Left")
    idx.append(names.index(p))
    sign.append(-1.0 if ("Roll" in n or "Yaw" in n) else 1.0)
  return np.array(idx), np.array(sign, np.float32)


def mirror_clip(d: dict) -> dict:
  names = [str(x) for x in d["joint_names"]]
  idx, sign = mirror_table(names)
  out = dict(d)
  out["joint_pos"] = (d["joint_pos"][:, idx] * sign).astype(d["joint_pos"].dtype)
  out["joint_vel"] = (d["joint_vel"][:, idx] * sign).astype(d["joint_vel"].dtype)
  out["root_pos_w"] = d["root_pos_w"] * np.array([1, -1, 1], np.float32)
  out["root_quat_w"] = d["root_quat_w"] * np.array([1, -1, 1, -1], np.float32)
  out["root_lin_vel_w"] = d["root_lin_vel_w"] * np.array([1, -1, 1], np.float32)
  out["root_ang_vel_w"] = d["root_ang_vel_w"] * np.array([-1, 1, -1], np.float32)
  return out


def check(src: list[str], dst: list[str]) -> None:
  """FK both and compare mirrored bodies against reflected partner bodies."""
  import sys

  import torch

  sys.path.insert(0, str(Path(__file__).resolve().parent))
  import k1_task  # noqa: F401
  from k1_task import TRACKED_BODIES
  from mjlab.tasks.registry import load_env_cfg
  from supermimic.scripts.train_utils import create_env

  cfg = load_env_cfg("SuperMimic-GenCoord-K1", play=True)
  cfg.commands["motion"].motion_file = src[:3] + dst[:3]
  dev = os.environ.get("SMK_DEVICE", "cuda:0")
  env = create_env(cfg, 1, dev)
  m = env.unwrapped.command_manager.get_term("motion").motion
  ends = m.motion_ends.tolist()
  starts = [0] + ends[:-1]
  partner = [TRACKED_BODIES.index(b.replace("Left", "Right").replace("left", "right")) if ("Left" in b or "left" in b)
             else TRACKED_BODIES.index(b.replace("Right", "Left").replace("right", "left")) if ("Right" in b or "right" in b)
             else i for i, b in enumerate(TRACKED_BODIES)]
  for c in range(3):
    fa = torch.arange(starts[c], ends[c], device=dev)
    fb = torch.arange(starts[c + 3], ends[c + 3], device=dev)
    pa = m.body_state(fa)[0]
    pb = m.body_state(fb)[0]
    refl = pa[:, partner] * torch.tensor([1, -1, 1], device=dev)
    err = (pb - refl).norm(dim=-1)
    print(f"[check] clip {c}: max body err {float(err.max()) * 1000:.2f} mm, mean {float(err.mean()) * 1000:.3f} mm")
  env.close()


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("src")
  ap.add_argument("dst")
  ap.add_argument("--check", action="store_true")
  a = ap.parse_args()
  os.makedirs(a.dst, exist_ok=True)
  src = sorted(glob.glob(os.path.join(a.src, "*.npz")))
  dst = []
  for f in src:
    d = dict(np.load(f))
    out = os.path.join(a.dst, "mirror_" + os.path.basename(f))
    np.savez(out, **mirror_clip(d))
    dst.append(out)
  print(f"wrote {len(dst)} mirrored clips to {a.dst}")
  if a.check:
    check(src, dst)


if __name__ == "__main__":
  main()
