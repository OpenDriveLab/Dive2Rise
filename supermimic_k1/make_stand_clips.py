"""Synthetic stand-still clips for the walk distillation (zero-command data).

Picks frames from the LAFAN walk segments where the 1 s smoothed root speed is ~0
(the subject really stands), and holds each pose for ``--seconds`` with zero
velocities. Output uses the same npz layout as ``motions/lafan_walk``.

  $PY supermimic_k1/make_stand_clips.py --out supermimic_k1/motions/lafan_walk_stand
"""

from __future__ import annotations

import argparse
import glob
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--src", default=str(HERE / "motions/lafan_walk/*.npz"))
  ap.add_argument("--out", type=Path, default=HERE / "motions/lafan_walk_stand")
  ap.add_argument("--num", type=int, default=12)
  ap.add_argument("--seconds", type=float, default=8.0)
  args = ap.parse_args()

  cands = []  # (score, file, frame)
  k = np.ones(50) / 50
  for f in sorted(glob.glob(args.src)):
    d = np.load(f)
    v = np.linalg.norm(d["root_lin_vel_w"][:, :2], axis=1)
    w = np.abs(d["root_ang_vel_w"][:, 2])
    jv = np.abs(d["joint_vel"]).mean(1)
    score = np.convolve(v, k, "same") + 0.2 * np.convolve(w, k, "same") + 0.1 * np.convolve(jv, k, "same")
    t = int(np.argmin(score[50:-50])) + 50
    cands.append((float(score[t]), f, t))
  cands.sort()
  args.out.mkdir(parents=True, exist_ok=True)
  for old in args.out.glob("*.npz"):
    old.unlink()
  for i, (s, f, t) in enumerate(cands[: args.num]):
    d = np.load(f)
    fps = float(d["fps"])
    n = int(args.seconds * fps)
    rep = lambda a: np.repeat(a[t : t + 1], n, axis=0)  # noqa: E731
    out = {
      "fps": d["fps"],
      "joint_names": d["joint_names"],
      "joint_pos": rep(d["joint_pos"]),
      "joint_vel": np.zeros((n, d["joint_vel"].shape[1]), np.float32),
      "root_pos_w": rep(d["root_pos_w"]),
      "root_quat_w": rep(d["root_quat_w"]),
      "root_lin_vel_w": np.zeros((n, 3), np.float32),
      "root_ang_vel_w": np.zeros((n, 3), np.float32),
    }
    name = f"stand_{i:02d}_{Path(f).stem}_f{t}.npz"
    np.savez(args.out / name, **out)
    print(f"{name}  score={s:.3f}  trunk_z={d['root_pos_w'][t, 2]:.3f}")


if __name__ == "__main__":
  main()
