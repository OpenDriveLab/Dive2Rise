"""Convert our mjlab-1.x tracking npz (body_* arrays) to the mjlab_research format.

mjlab_research's MotionLoader wants per-frame root_pos_w / root_quat_w / root_lin_vel_w /
root_ang_vel_w + joint_pos / joint_vel + joint_names + fps and computes the tracked bodies
by FK. Our files store all bodies; body 0 is the free-joint root (Trunk).

usage: python convert_motion.py OUT_DIR IN.npz [IN.npz ...]
"""

import sys
from pathlib import Path

import numpy as np


def convert(src: Path, dst: Path) -> None:
  d = np.load(src)
  names = [str(n) for n in d["body_names"]]
  if names[0] != "Trunk":
    raise ValueError(f"{src}: body 0 is {names[0]}, expected root Trunk")
  np.savez(
    dst,
    fps=np.asarray(float(np.asarray(d["fps"]).reshape(-1)[0])),
    joint_names=d["joint_names"],
    joint_pos=d["joint_pos"].astype(np.float32),
    joint_vel=d["joint_vel"].astype(np.float32),
    root_pos_w=d["body_pos_w"][:, 0].astype(np.float32),
    root_quat_w=d["body_quat_w"][:, 0].astype(np.float32),
    root_lin_vel_w=d["body_lin_vel_w"][:, 0].astype(np.float32),
    root_ang_vel_w=d["body_ang_vel_w"][:, 0].astype(np.float32),
  )
  print(f"{src.name} -> {dst} ({d['joint_pos'].shape[0]} frames)")


if __name__ == "__main__":
  out = Path(sys.argv[1])
  out.mkdir(parents=True, exist_ok=True)
  for p in map(Path, sys.argv[2:]):
    convert(p, out / p.name)
