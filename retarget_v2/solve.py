"""Whole-trajectory K1 retarget: floating base, segment-direction matching, contacts.

Variables (all frames at once): root position, root rotation (6D), 22 joint angles through a
sigmoid onto [lo, hi] shrunk by a small margin (hard limits by construction). Head joints
stay at 0 (frozen on the robot).

Loss
  direction : unit vectors of torso / hip line / shoulder line / thigh / shank / foot /
              upper arm / forearm match the human's. Proportions differ a lot (K1 forearm is
              ~1/3 of the human's relative length), so directions, not positions.
  root      : K1 pelvis follows the human pelvis scaled by leg-length ratio.
  contact   : sole corners under a human toe/heel that is on the ground stay at z=0 and
              do not slide.
  ground    : no collision probe below the floor.
  smooth    : joint / root acceleration.
  prior     : weak pull to the ready pose (upper-arm twist and ankle roll a bit stronger,
              they are poorly determined by directions).
"""

from __future__ import annotations

import numpy as np
import torch

from k1_model import K1, MJCF_JOINTS, PROBES, SELF_PAIRS, SOLE, mat_to_quat_wxyz, rot6d_to_mat
from sources import Human, leg_length

SEGMENTS = {  # name: (from, to, weight)
  "torso_up": ("pelvis", "mid_shoulder", 4.0),
  "hip_line": ("r_hip", "l_hip", 2.0),
  "shoulder_line": ("r_shoulder", "l_shoulder", 1.0),
  "l_thigh": ("l_hip", "l_knee", 3.0), "r_thigh": ("r_hip", "r_knee", 3.0),
  "l_shank": ("l_knee", "l_ankle", 3.0), "r_shank": ("r_knee", "r_ankle", 3.0),
  "l_foot": ("l_heel", "l_toe", 1.5), "r_foot": ("r_heel", "r_toe", 1.5),
  "l_upper": ("l_shoulder", "l_elbow", 2.0), "r_upper": ("r_shoulder", "r_elbow", 2.0),
  "l_fore": ("l_elbow", "l_wrist", 1.5), "r_fore": ("r_elbow", "r_wrist", 1.5),
}

W = dict(self_col=2000.0, pos_xy=30.0, pos_z=15.0, contact_z=400.0, skate=2.0, ground=2000.0,
         acc_q=2e-6, vel_q=1e-4, vel_arm=4e-4, acc_root=2e-4, acc_rot=2e-6, prior=0.01, prior_twist=0.08, prior_ankle_roll=0.08)
MARGIN = 0.02  # fraction of each joint range kept free at both ends
# Retarget speed caps (rad/s): legs 80% of the K1 actuator limit; arms 15 (actuator 33.5, but
# no human dive needs that at K1 scale, and the cap stops the solver from sweeping the
# shoulder round through the front when a pose is out of K1's reach, e.g. arm up-and-back).
VCAP = {"Hip_Pitch": 0.8 * 14.66, "Hip_Roll": 0.8 * 12.57, "Hip_Yaw": 0.8 * 17.59,
        "Knee": 0.8 * 12.57, "Ankle": 0.8 * 18.1, "Shoulder": 15.0, "Elbow": 15.0, "Head": 7.0}
W_VCAP = 5.0


def _with_mid(kp: dict) -> dict:
  kp = dict(kp)
  kp["mid_shoulder"] = 0.5 * (kp["l_shoulder"] + kp["r_shoulder"])
  return kp


def _unit(v):
  return v / (v.norm(dim=-1, keepdim=True) + 1e-9)


def contacts(h: Human, height: float = 0.05, speed: float = 0.6) -> dict[str, np.ndarray]:
  """Per human toe / heel: on the ground (low and slow), small holes filled."""
  out = {}
  for k in ("l_toe", "l_heel", "r_toe", "r_heel"):
    p = h.kp[k]
    v = np.zeros(len(p))
    v[1:] = np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1) * h.fps
    v[0] = v[1] if len(v) > 1 else 0
    c = (p[:, 2] < height) & (v < speed)
    gap = max(1, int(round(0.05 * h.fps)))
    for i in range(1, len(c) - 1):  # fill short holes
      if not c[i] and c[max(0, i - gap):i].any() and c[i + 1:i + 1 + gap].any():
        c[i] = True
    out[k] = c
  return out


def human_frame(kp: dict) -> np.ndarray:
  z = kp["mid_shoulder"] - kp["pelvis"]
  z /= np.linalg.norm(z, axis=1, keepdims=True)
  y = (kp["l_hip"] - kp["r_hip"]) + (kp["l_shoulder"] - kp["r_shoulder"])
  y -= np.sum(y * z, 1, keepdims=True) * z
  y /= np.linalg.norm(y, axis=1, keepdims=True)
  x = np.cross(y, z)
  return np.stack([x, y, z], -1)  # columns = body axes


def retarget(h: Human, k1: K1, iters: int = 1500, lr: float = 0.02, verbose: bool = False) -> dict:
  dev, dt = k1.device, k1.dtype
  T, fps = h.T, h.fps
  kp_np = _with_mid({k: v.astype(np.float64) for k, v in h.kp.items()})

  # leg-length scale
  ready_fk = k1.fk(torch.zeros(1, 3, device=dev, dtype=dt), torch.eye(3, device=dev, dtype=dt)[None],
                   torch.zeros(1, 22, device=dev, dtype=dt))
  P0 = k1.points(ready_fk)
  k1_leg = float((P0["l_knee"] - P0["l_hip"]).norm() + (P0["l_ankle"] - P0["l_knee"]).norm())
  s = k1_leg / leg_length(h)

  tt = lambda a: torch.as_tensor(a, dtype=dt, device=dev)  # noqa: E731
  hk = {k: tt(v) for k, v in kp_np.items()}
  dirs = {n: _unit(hk[b] - hk[a]) for n, (a, b, _) in SEGMENTS.items()}
  pelvis_t = tt(kp_np["pelvis"] * s)
  con = contacts(h)
  con_t = {k: tt(v.astype(np.float64)) for k, v in con.items()}

  # init
  Rh = human_frame(kp_np)
  r6 = tt(np.concatenate([Rh[..., 0], Rh[..., 1]], -1)).clone().requires_grad_(True)
  root0 = pelvis_t - torch.einsum("tij,j->ti", tt(Rh), tt([0.0, 0.0, -0.077]))
  dpos = torch.zeros(T, 3, dtype=dt, device=dev, requires_grad=True)
  span = k1.hi - k1.lo
  lo, hi = k1.lo + MARGIN * span, k1.hi - MARGIN * span
  frac = ((k1.ready - lo) / (hi - lo)).clamp(1e-3, 1 - 1e-3)
  u = torch.logit(frac).repeat(T, 1).clone().requires_grad_(True)
  head = torch.tensor([n.startswith(("AAHead", "Head")) for n in MJCF_JOINTS], device=dev)
  twist = torch.tensor(["Elbow_Pitch" in n for n in MJCF_JOINTS], device=dev)
  aroll = torch.tensor(["Ankle_Roll" in n for n in MJCF_JOINTS], device=dev)
  prior_w = torch.full((22,), W["prior"], dtype=dt, device=dev)
  prior_w[twist] = W["prior_twist"]; prior_w[aroll] = W["prior_ankle_roll"]
  # velocity penalty, stronger on the arms: near shoulder-roll = 90 deg the upper arm lines up
  # with the pitch axis and pitch becomes nearly unobservable -> large free sweeps otherwise.
  vcap = torch.tensor([next(v for k, v in VCAP.items() if k in n) for n in MJCF_JOINTS], dtype=dt, device=dev)
  arm = torch.tensor([("Shoulder" in n) or ("Elbow" in n) for n in MJCF_JOINTS], device=dev)
  vel_w = torch.where(arm, torch.full((22,), W["vel_arm"], dtype=dt, device=dev),
                      torch.full((22,), W["vel_q"], dtype=dt, device=dev))

  opt = torch.optim.Adam([r6, dpos, u], lr=lr)
  sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters, eta_min=lr * 0.05)

  def decode():
    q = lo + (hi - lo) * torch.sigmoid(u)
    q = torch.where(head, torch.zeros_like(q), q)
    R = rot6d_to_mat(r6)
    p = root0 + dpos
    return p, R, q

  def losses(p, R, q):
    fk = k1.fk(p, R, q)
    P = _with_mid(k1.points(fk))
    L = {}
    L["dir"] = sum(w * ((_unit(P[b] - P[a]) - dirs[n]) ** 2).sum(-1).mean() for n, (a, b, w) in SEGMENTS.items())
    e = P["pelvis"] - pelvis_t
    L["pos"] = W["pos_xy"] * (e[:, :2] ** 2).sum(-1).mean() + W["pos_z"] * (e[:, 2] ** 2).mean()
    lc, ls = 0.0, 0.0
    for side in ("l", "r"):
      corners = torch.stack([k1.point(fk, b, o) for b, o in SOLE[side]], 1)  # (T,4,3) toe,toe,heel,heel
      c = torch.stack([con_t[f"{side}_toe"]] * 2 + [con_t[f"{side}_heel"]] * 2, 1)  # (T,4)
      lc = lc + (c * corners[..., 2] ** 2).sum(-1).mean()
      if T > 1:
        v = (corners[1:, :, :2] - corners[:-1, :, :2]) * fps
        cc = c[1:] * c[:-1]
        ls = ls + (cc * (v ** 2).sum(-1)).sum(-1).mean()
    L["contact"] = W["contact_z"] * lc + W["skate"] * ls
    pen = torch.stack([k1.point(fk, b, o)[:, 2] - r for b, o, r in PROBES], 1)
    L["ground"] = W["ground"] * (torch.relu(-pen) ** 2).sum(-1).mean()
    sc = 0.0
    for ga, gb in SELF_PAIRS:
      pa = torch.stack([k1.point(fk, b, o) for b, o, _ in ga], 1)  # (T,A,3)
      pb = torch.stack([k1.point(fk, b, o) for b, o, _ in gb], 1)  # (T,B,3)
      ra = torch.tensor([r for *_, r in ga], dtype=dt, device=dev)
      rb = torch.tensor([r for *_, r in gb], dtype=dt, device=dev)
      dist = (pa[:, :, None] - pb[:, None]).norm(dim=-1)
      sc = sc + (torch.relu(ra[:, None] + rb[None] - dist) ** 2).sum((-1, -2)).mean()
    L["self"] = W["self_col"] * sc
    if T > 2:
      a_q = (q[2:] - 2 * q[1:-1] + q[:-2]) * fps * fps
      a_p = (p[2:] - 2 * p[1:-1] + p[:-2]) * fps * fps
      a_R = (R[2:] - 2 * R[1:-1] + R[:-2]) * fps * fps
      v_q = (q[1:] - q[:-1]) * fps
      L["vel"] = (vel_w * v_q ** 2).sum(-1).mean() + W_VCAP * (torch.relu(v_q.abs() - vcap) ** 2).sum(-1).mean()
      L["smooth"] = (W["acc_q"] * (a_q ** 2).sum(-1).mean() + W["acc_root"] * (a_p ** 2).sum(-1).mean()
                     + W["acc_rot"] * (a_R ** 2).sum((-1, -2)).mean())
    L["prior"] = (prior_w * (q - k1.ready) ** 2).sum(-1).mean()
    return L, fk, P

  for it in range(iters):
    opt.zero_grad()
    L, _, _ = losses(*decode())
    tot = sum(L.values())
    tot.backward()
    opt.step(); sched.step()
    if verbose and (it % 300 == 0 or it == iters - 1):
      print(f"  it {it:4d} " + " ".join(f"{k}={float(v):.4f}" for k, v in L.items()))

  with torch.no_grad():
    p, R, q = decode()
    L, fk, P = losses(p, R, q)
    seg_err = {n: float(torch.rad2deg(torch.acos(((_unit(P[b] - P[a]) * dirs[n]).sum(-1)).clamp(-1, 1))).mean())
               for n, (a, b, _) in SEGMENTS.items()}
  q_np, p_np, R_np = q.cpu().numpy(), p.cpu().numpy(), R.cpu().numpy()
  return {
    "fps": fps, "joint_names": np.array(MJCF_JOINTS), "joint_pos": q_np.astype(np.float32),
    "root_pos": p_np.astype(np.float32), "root_quat_wxyz": mat_to_quat_wxyz(R_np).astype(np.float32),
    "human_kp": np.stack([kp_np[k] * s for k in h.kp], 1).astype(np.float32),
    "human_kp_names": np.array(list(h.kp)),
    "contact": np.stack([con[k] for k in ("l_toe", "l_heel", "r_toe", "r_heel")], 1),
    "scale": s,
    "loss": {k: float(v) for k, v in L.items()},
    "seg_err_deg": seg_err,
  }
