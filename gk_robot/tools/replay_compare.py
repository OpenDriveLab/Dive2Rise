"""Side-by-side replay of two gk_robot logs (e.g. real vs sim started from the same pose).

Both logs are replayed kinematically with the same method: IMU rpy (yaw relative to the get-up start)
+ joint q, the root lowered until the robot touches the floor. That way real and sim look alike even
though the real log has no root position. Time 0 = first get-up tick of each log.

  python -m gk_robot.tools.replay_compare REAL SIM --out x.mp4 [--labels real sim] [--t1 4]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from gk_robot.core import rpy_to_mat
from gk_robot.sim_backend import MujocoBackend

STATE_GETUP = 5


def ground(be, rpy, q, xy):
  m, d = be.model, be.data
  R = np.array(rpy_to_mat(rpy)).reshape(3, 3)
  quat = np.zeros(4)
  mujoco.mju_mat2Quat(quat, R.flatten())
  be.set_robot_state([xy[0], xy[1], 1.0], quat, q)
  rootb = m.body_rootid[m.jnt_bodyid[0]]
  geoms = [g for g in range(m.ngeom) if m.body_rootid[m.geom_bodyid[g]] == rootb and m.geom_contype[g] | m.geom_conaffinity[g]]
  floor = [g for g in range(m.ngeom) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE][0]
  fromto = np.zeros(6)
  dmin = min(mujoco.mj_geomDistance(m, d, g, floor, 2.0, fromto) for g in geoms)
  be.set_robot_state([xy[0], xy[1], 1.0 - dmin], quat, q)


def load(path):
  d = np.load(Path(path).with_suffix(".npz"))
  g = np.where(d["state"] == STATE_GETUP)[0]
  i0 = g[0]
  t = d["t"] - d["t"][i0]
  rpy = d["rpy"].copy()
  rpy[:, 2] -= rpy[i0, 2]
  return dict(t=t, rpy=rpy, q=d["q"], state=d["state"], i0=i0)


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("a")
  ap.add_argument("b")
  ap.add_argument("--out", required=True)
  ap.add_argument("--labels", nargs=2, default=["REAL", "SIM"])
  ap.add_argument("--t0", type=float, default=-0.5)
  ap.add_argument("--t1", type=float, default=4.0)
  ap.add_argument("--az", type=float, default=135.0)
  a = ap.parse_args()
  be = MujocoBackend()
  # park the ball out of view
  be.set_ball((8.0, 5.0, 0.11))
  logs = [load(a.a), load(a.b)]
  W, H = 480, 400
  r = mujoco.Renderer(be.model, H, W)
  frames = []
  dt = be.dt
  for k in range(int((a.t1 - a.t0) / dt) + 1):
    tt = a.t0 + k * dt
    tiles = []
    for L, lab in zip(logs, a.labels):
      idx = int(np.clip(np.searchsorted(L["t"], tt), 0, len(L["t"]) - 1))
      ended = tt > L["t"][-1] + 1e-6
      ground(be, L["rpy"][idx], L["q"][idx], (1.5, 0.0))
      cam = mujoco.MjvCamera()
      cam.lookat[:] = [1.5, 0.0, 0.3]
      cam.distance, cam.azimuth, cam.elevation = 2.0, a.az, -15.0
      r.update_scene(be.data, cam)
      img = Image.fromarray(r.render())
      dr = ImageDraw.Draw(img)
      dr.rectangle([0, 0, W, 26], fill=(0, 0, 0))
      txt = f"{lab}  t={tt:+.2f}s"
      if ended:
        txt += "  (log ended)"
      dr.text((8, 7), txt, fill=(255, 80, 80) if ended else (255, 255, 255))
      tiles.append(np.asarray(img))
    frames.append(np.concatenate(tiles, 1))
  import imageio
  imageio.mimwrite(a.out, frames, fps=int(round(1 / dt)), quality=8)
  # contact sheet every 0.5 s
  sel = [frames[int((s - a.t0) / dt)] for s in np.arange(0.0, a.t1 + 1e-6, 0.5) if 0 <= int((s - a.t0) / dt) < len(frames)]
  sheet = np.concatenate([np.concatenate(sel[i:i + 3], 1) for i in range(0, len(sel) - len(sel) % 3, 3)], 0) if len(sel) >= 3 else sel[0]
  Image.fromarray(sheet).resize((sheet.shape[1] // 2, sheet.shape[0] // 2)).save(Path(a.out).with_name(Path(a.out).stem + "_sheet.png"))
  print("video:", a.out)


if __name__ == "__main__":
  main()
