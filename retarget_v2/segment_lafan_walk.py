#!/usr/bin/env python3
"""Cut the 50 Hz LAFAN1 walk clips (import_lafan_walk.py output) into the 20 s training segments.

Every clip is cut into consecutive 1000-frame (20 s) windows ``<clip>_t<start s>``; the last window
may be shorter. Only the 119 windows in ``KEEP`` were used to train the walk tracker
(``lafan_walk_official_100k``, shipped as ``web_demo/public/assets/walk.onnx``); the others were left out of the
training set. Windows are plain slices (no re-grounding, velocities unchanged).

  python segment_lafan_walk.py out/lafan_walk out/lafan_walk_seg
  python ../supermimic_k1/convert_motion.py ../supermimic_k1/motions/lafan_walk out/lafan_walk_seg/*.npz
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

WINDOW = 1000  # frames at 50 Hz
# clip -> window start times (s) kept for training
KEEP = {
  "walk1_subject1": (0, 20, 40, 60, 80, 100, 120, 140, 160, 180, 200),
  "walk1_subject2": (20, 40, 60, 80, 100, 120, 140, 160, 180, 200, 220, 240),
  "walk1_subject5": (20, 40, 60, 80, 100, 120, 140, 160, 180, 200, 220, 240),
  "walk2_subject1": (0, 20, 40, 60, 80, 100, 120, 140, 200, 220),
  "walk2_subject3": (0, 20, 40, 60, 80, 100, 220),
  "walk2_subject4": (0, 20, 40, 60, 80, 100, 120, 140, 160, 180, 200, 220),
  "walk3_subject1": (0, 20, 40, 60, 80, 100, 120, 140, 160),
  "walk3_subject2": (0, 20, 40, 60, 80, 100, 120, 140, 160, 180, 200, 220),
  "walk3_subject3": (0, 20, 40, 60, 80, 100, 120, 140),
  "walk3_subject4": (0, 20, 40, 60, 80, 100, 140, 160),
  "walk3_subject5": (20, 40, 60, 80, 100, 120, 160, 180, 200, 220),
  "walk4_subject1": (0, 20, 40, 60, 80, 100, 120, 140),
}
PER_FRAME = ("joint_pos", "joint_vel", "body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w")


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("src_dir", type=Path, help="lafan_<clip>_50hz.npz from import_lafan_walk.py")
  ap.add_argument("out_dir", type=Path)
  a = ap.parse_args()
  a.out_dir.mkdir(parents=True, exist_ok=True)
  n = 0
  for clip, starts in KEEP.items():
    src = a.src_dir / f"lafan_{clip}_50hz.npz"
    z = np.load(src)
    fps = float(np.ravel(z["fps"])[0])
    assert abs(fps * 20 - WINDOW) < 1e-6, f"{src}: expected 50 Hz, got {fps}"
    for t in starts:
      i = int(t * fps)
      assert i < len(z["joint_pos"]), (src, t)
      out = {k: z[k][i:i + WINDOW] for k in PER_FRAME}
      np.savez(a.out_dir / f"{clip}_t{t:03d}.npz", fps=z["fps"], joint_names=z["joint_names"],
               body_names=z["body_names"], **out)
      n += 1
  print(f"wrote {n} segments to {a.out_dir}")


if __name__ == "__main__":
  main()
