#!/usr/bin/env python3
"""BONES-SEED get-up clips retargeted to K1 by GMR (30 Hz qpos) -> 50 Hz mjlab tracking npz.

Input: a directory of ``NN_<clip>.npz`` files with ``qpos`` (T, 29) = free root [x y z qw qx qy qz]
+ 22 hinges in GMR ``K1_serial.xml`` order, ``timestamps`` (s) and ``joint_names`` (see
README.md, "Getting the data"). Per clip -> ``bones_NN_<clip>_50hz.npz`` on OUR K1_22dof.xml via
export_mjlab_motion.export(..., do_reground=True). Re-grounding matters: GMR's K1_serial.xml has
legs 1.5 cm shorter (hip z -0.062 vs -0.077 below the Trunk), so on our model the feet would
sit ~2.7 cm under the floor in the final stance.

  python import_bones_getup.py <package>/motions out/getup/bones
  python ../supermimic_k1/convert_motion.py ../supermimic_k1/motions/bones6 out/getup/bones/bones_0*_50hz.npz
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from export_mjlab_motion import export  # noqa: E402

JOINTS_PER_QPOS = 22


def to_beyondmimic(src: Path, dst: Path) -> None:
  z = np.load(src, allow_pickle=False)
  q, ts = z["qpos"].astype(np.float64), z["timestamps"].astype(np.float64)
  assert q.shape[1] == 7 + JOINTS_PER_QPOS, q.shape
  fps = (len(ts) - 1) / (ts[-1] - ts[0])
  quat = q[:, 3:7] / np.linalg.norm(q[:, 3:7], axis=1, keepdims=True)  # wxyz, root = Trunk
  np.savez(dst, fps=np.array([fps]), joint_pos=q[:, 7:], joint_names=np.array([str(s) for s in z["joint_names"]]),
           anchor_pos_w=q[:, :3], anchor_quat_w=quat)


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("motions_dir", type=Path)
  ap.add_argument("out_dir", type=Path)
  ap.add_argument("--fps", type=float, default=50.0)
  a = ap.parse_args()
  a.out_dir.mkdir(parents=True, exist_ok=True)
  with tempfile.TemporaryDirectory() as tmp:
    for src in sorted(a.motions_dir.glob("*.npz")):
      bm = Path(tmp) / src.name
      to_beyondmimic(src, bm)
      dst = a.out_dir / f"bones_{src.stem}_50hz.npz"
      meta = export(bm, dst, a.fps, do_reground=True)
      print(dst.name, meta["frames"], "frames", flush=True)


if __name__ == "__main__":
  main()
