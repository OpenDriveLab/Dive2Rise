#!/usr/bin/env python3
"""BeyondMimic npz (any fps, Isaac joint order, subset of bodies) -> mjlab tracking npz.

mjlab's MotionLoader advances one motion frame per env step and indexes body_pos_w with the
robot entity's body indices, so the output must be
  * at the control rate (default 50 Hz = 0.005 s x decimation 4),
  * joint_pos in K1 MJCF hinge order,
  * body_* for ALL K1 bodies in model order (world excluded).

  python export_mjlab_motion.py in.npz out.npz [--fps 50] [--reground]

Input npz: ``fps``, ``joint_names``, ``joint_pos`` (T, J), ``anchor_pos_w`` (T, 3) and
``anchor_quat_w`` (T, 4, wxyz) of the root (Trunk).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
K1_XML = ROOT / "booster_assets/robots/K1/K1_22dof.xml"


def _quat_slerp(first: np.ndarray, second: np.ndarray, weight: np.ndarray) -> np.ndarray:
  """Interpolate wxyz quaternions frame-wise."""
  first = first / np.clip(np.linalg.norm(first, axis=-1, keepdims=True), 1.0e-8, None)
  second = second / np.clip(np.linalg.norm(second, axis=-1, keepdims=True), 1.0e-8, None)
  dot = np.sum(first * second, axis=-1, keepdims=True)
  second = np.where(dot < 0.0, -second, second)
  dot = np.abs(dot).clip(0.0, 1.0)
  angle = np.arccos(dot)
  sin_angle = np.sin(angle)
  weight = weight[..., None, None]
  linear = (1.0 - weight) * first + weight * second
  slerp = (
    np.sin((1.0 - weight) * angle) / np.clip(sin_angle, 1.0e-8, None) * first
    + np.sin(weight * angle) / np.clip(sin_angle, 1.0e-8, None) * second
  )
  result = np.where(sin_angle > 1.0e-5, slerp, linear)
  return (result / np.clip(np.linalg.norm(result, axis=-1, keepdims=True), 1.0e-8, None)).astype(np.float32)


def _quat_angular_velocity(quat: np.ndarray, fps: float) -> np.ndarray:
  result = np.zeros(quat.shape[:-1] + (3,), dtype=np.float32)
  if quat.shape[0] <= 1:
    return result
  previous = quat[:-1]
  current = quat[1:]
  pw, px, py, pz = np.moveaxis(previous, -1, 0)
  cw, cx, cy, cz = np.moveaxis(current, -1, 0)
  delta = np.stack(
    (
      cw * pw + cx * px + cy * py + cz * pz,
      -cw * px + cx * pw - cy * pz + cz * py,
      -cw * py + cx * pz + cy * pw - cz * px,
      -cw * pz - cx * py + cy * px + cz * pw,
    ),
    axis=-1,
  )
  delta /= np.clip(np.linalg.norm(delta, axis=-1, keepdims=True), 1.0e-8, None)
  delta *= np.where(delta[..., :1] < 0.0, -1.0, 1.0)
  vector = delta[..., 1:]
  vector_norm = np.linalg.norm(vector, axis=-1, keepdims=True)
  angle = 2.0 * np.arctan2(vector_norm, np.clip(delta[..., :1], -1.0, 1.0))
  result[:-1] = vector / np.clip(vector_norm, 1.0e-8, None) * angle * fps
  result[-1] = result[-2]
  return result


def k1_order(m):
  joints = [m.joint(j).name for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
  bodies = [m.body(b).name for b in range(1, m.nbody)]
  return joints, bodies


def reground(m, d, joints, q, rp, rq):
  """Per-frame lowest collision-box corner -> z = 0 (5-frame moving average)."""
  from k1_model import PROBES
  bid = {m.body(b).name: b for b in range(m.nbody)}
  qadr = [m.joint(n).qposadr[0] for n in joints]
  g = np.zeros(len(q))
  for t in range(len(q)):
    d.qpos[:3], d.qpos[3:7], d.qpos[qadr] = rp[t], rq[t], q[t]
    mujoco.mj_kinematics(m, d)
    g[t] = min((d.xpos[bid[b]] + d.xmat[bid[b]].reshape(3, 3) @ np.asarray(o))[2] for b, o, _ in PROBES)
  g = np.convolve(np.pad(g, 2, mode="edge"), np.ones(5) / 5, mode="valid")
  rp = rp.copy(); rp[:, 2] -= g
  return rp


def export(src: Path, dst: Path, fps_out: float = 50.0, do_reground: bool = False) -> dict:
  z = np.load(src, allow_pickle=True)
  m = mujoco.MjModel.from_xml_path(str(K1_XML)); d = mujoco.MjData(m)
  joints, bodies = k1_order(m)
  names_in = [str(s) for s in z["joint_names"]]
  q_in = z["joint_pos"][:, [names_in.index(n) for n in joints]].astype(np.float64)
  fps_in = float(np.ravel(z["fps"])[0])
  rp_in, rq_in = z["anchor_pos_w"].astype(np.float64), z["anchor_quat_w"].astype(np.float64)
  if do_reground:
    rp_in = reground(m, d, joints, q_in, rp_in, rq_in)
  T_in = len(q_in)
  dur = (T_in - 1) / fps_in
  T = int(np.floor(dur * fps_out)) + 1
  s = np.arange(T) / fps_out * fps_in
  left = np.clip(np.floor(s).astype(int), 0, T_in - 1)
  right = np.clip(left + 1, 0, T_in - 1)
  a = (s - left)
  q = (1 - a)[:, None] * q_in[left] + a[:, None] * q_in[right]
  rp = (1 - a)[:, None] * rp_in[left] + a[:, None] * rp_in[right]
  rq = _quat_slerp(rq_in[left][:, None], rq_in[right][:, None], a.astype(np.float32))[:, 0].astype(np.float64)
  qadr = [m.joint(n).qposadr[0] for n in joints]
  bp = np.zeros((T, len(bodies), 3)); bq = np.zeros((T, len(bodies), 4))
  for t in range(T):
    d.qpos[:3], d.qpos[3:7], d.qpos[qadr] = rp[t], rq[t], q[t]
    mujoco.mj_kinematics(m, d)
    bp[t] = d.xpos[1:]; bq[t] = d.xquat[1:]
  for t in range(1, T):
    flip = (bq[t] * bq[t - 1]).sum(-1) < 0
    bq[t, flip] *= -1
  jv = np.gradient(q, 1.0 / fps_out, axis=0)
  blv = np.gradient(bp, 1.0 / fps_out, axis=0)
  bav = _quat_angular_velocity(bq.astype(np.float32), fps_out)
  meta = dict(source=str(src.resolve()), fps_in=fps_in, fps=fps_out, frames=T, joints=joints, bodies=bodies,
              tool="retarget_v2/export_mjlab_motion.py")
  dst.parent.mkdir(parents=True, exist_ok=True)
  np.savez(dst, fps=np.array([fps_out]), joint_pos=q.astype(np.float32), joint_vel=jv.astype(np.float32),
           body_pos_w=bp.astype(np.float32), body_quat_w=bq.astype(np.float32),
           body_lin_vel_w=blv.astype(np.float32), body_ang_vel_w=bav.astype(np.float32),
           joint_names=np.array(joints), body_names=np.array(bodies), metadata=json.dumps(meta))
  return meta


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("src", type=Path)
  ap.add_argument("dst", type=Path)
  ap.add_argument("--fps", type=float, default=50.0)
  ap.add_argument("--reground", action="store_true", help="per-frame lowest collision point -> z=0")
  a = ap.parse_args()
  meta = export(a.src, a.dst, a.fps, a.reground)
  print(a.dst, meta["frames"], "frames @", meta["fps"], "Hz")


if __name__ == "__main__":
  main()
