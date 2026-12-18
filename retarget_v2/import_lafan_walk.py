#!/usr/bin/env python3
"""LAFAN1 walk clips retargeted to K1 by GMR (30 Hz qpos on GMR's K1_serial.xml) -> 50 Hz mjlab
tracking npz on OUR K1_22dof.xml (per-frame re-ground, like import_bones_getup.py).

Input directory: ``lafan_<clip>.npz`` with ``qpos`` (T, 29) and ``timestamps`` (s), plus
``qpos_layout.json`` giving the joint name of every qpos column (README.md, "Getting the data").

  python import_lafan_walk.py <package_dir> out/lafan_walk
  python segment_lafan_walk.py out/lafan_walk out/lafan_walk_seg
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from export_mjlab_motion import export  # noqa: E402


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("pkg_dir", type=Path)
  ap.add_argument("out_dir", type=Path)
  ap.add_argument("--fps", type=float, default=50.0)
  a = ap.parse_args()
  layout = json.loads((a.pkg_dir / "qpos_layout.json").read_text())
  hinges = [j for j in layout["joints"] if j["type"] == "hinge"]
  names = [j["joint"] for j in hinges]
  cols = [j["qpos_start"] for j in hinges]
  a.out_dir.mkdir(parents=True, exist_ok=True)
  with tempfile.TemporaryDirectory() as tmp:
    for src in sorted(a.pkg_dir.glob("*.npz")):
      z = np.load(src, allow_pickle=False)
      q, ts = z["qpos"].astype(np.float64), z["timestamps"].astype(np.float64)
      assert q.shape[1] == layout["nq"], q.shape
      fps = (len(ts) - 1) / (ts[-1] - ts[0])
      quat = q[:, 3:7] / np.linalg.norm(q[:, 3:7], axis=1, keepdims=True)
      bm = Path(tmp) / src.name
      np.savez(bm, fps=np.array([fps]), joint_pos=q[:, cols], joint_names=np.array(names),
               anchor_pos_w=q[:, :3], anchor_quat_w=quat)
      dst = a.out_dir / f"{src.stem}_50hz.npz"
      meta = export(bm, dst, a.fps, do_reground=True)
      print(dst.name, meta["frames"], "frames", flush=True)


if __name__ == "__main__":
  main()
