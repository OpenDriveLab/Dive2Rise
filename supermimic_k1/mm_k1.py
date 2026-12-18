"""Omnidirectional motion matching (MM) for K1, batched on the GPU.

Motion-matching reference generator for K1 + the official SuperMimic walk tracker (used by the web demo's
walk-back; ``web_demo/tools/export_motions.py`` exports the database, ``web_demo/public/js/walk.js`` is the JS port):

  command (vf, vl, w) -> MM picks a clip frame whose pose matches the ROBOT body and whose next 1 s matches the
  command -> the reference plays on from there with a yaw warp omega -> the tracker (teacher) tracks it.

Database (``MMDB``), one row per 50 Hz frame of the concatenated clips:
  pose  (24) = head, both hands, both feet relative to the root in the root-yaw frame (15), root linear velocity
               in the yaw frame (3), foot linear velocities in the yaw frame (6)
  traj  (9)  = root xy displacement / k (yaw frame) and yaw change, k = 1/3, 2/3, 1 s ahead
  valid      = at least ``horizon`` s left in the clip (the tracker's 0.9 s goal window stays inside), every
               ``stride``-th frame as a jump target
Reference state per env: global frame f, yaw offset phi (reference root yaw = phi + clip yaw[f]), yaw warp omega.
Only yaw is anchored: the SuperMimic actor goal is joint window + anchor *orientation* window relative to the
robot (``representations._assemble_goal``: the actor goal has no rel_pos), so the reference xy never matters.

Character forward = root yaw + ``db.fwd`` (measured; ~0 for K1).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from mjlab.utils.lab_api.math import quat_mul

SEL = ("Head_2", "left_hand_link", "right_hand_link", "left_foot_link", "right_foot_link")
FEET = ("left_foot_link", "right_foot_link")
FPS = 50
DT = 1.0 / FPS
FUT_S = (1 / 3, 2 / 3, 1.0)
FUT_F = tuple(int(round(k * FPS)) for k in FUT_S)  # 17, 33, 50
GOAL_N, GOAL_STRIDE = 10, 5  # supermimic.representations NUM_GOAL_FRAMES / GOAL_FRAME_STRIDE


def wrap(a: torch.Tensor) -> torch.Tensor:
  return torch.remainder(a + math.pi, 2 * math.pi) - math.pi


def yaw_of(q: torch.Tensor) -> torch.Tensor:
  w, x, y, z = q.unbind(-1)
  return torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def quat_z(a: torch.Tensor) -> torch.Tensor:
  h = a * 0.5
  z = torch.zeros_like(h)
  return torch.stack([torch.cos(h), z, z, torch.sin(h)], -1)


def rot_xy(v: torch.Tensor, ang: torch.Tensor) -> torch.Tensor:
  """Rotate the xy part of v (..., 2 or 3) by ang (broadcast over the leading dims)."""
  c, s = torch.cos(ang), torch.sin(ang)
  x, y = v[..., 0], v[..., 1]
  out = [c * x - s * y, s * x + c * y]
  if v.shape[-1] == 3:
    out.append(v[..., 2])
  return torch.stack(out, -1)


@dataclass
class MMCfg:
  mm_every: int = 5          # control steps between searches (0.1 s), staggered over envs
  switch_margin: float = 0.5
  w_pose: float = 1.0
  w_traj: float = 1.5
  w_yaw: float = 2.0         # extra weight of the yaw-change entries
  turn_rate: float = 3.0     # rad/s cap of the desired path's yaw change
  kp: float = 2.0            # yaw warp gain
  omega_max: float = 1.2
  min_jump: int = 15         # frames: a jump inside the same clip must move at least this far
  horizon: float = 1.2       # s of clip that must remain after a jump target
  stride: int = 2            # jump targets every stride-th frame
  min_z: float = 0.35        # jump targets need the root above this


class MMDB:
  def __init__(self, motion, body_names: tuple[str, ...], cfg: MMCfg, device: str = "cuda:0"):
    self.m, self.cfg, self.dev = motion, cfg, device
    T = motion.time_step_total
    ends = motion.motion_ends
    starts = torch.cat([ends.new_zeros(1), ends[:-1]])
    f = torch.arange(T, device=device)
    clip = torch.searchsorted(ends, f, right=True).clamp(max=ends.numel() - 1)
    self.clip, self.first, self.last = clip, starts[clip], ends[clip] - 1
    sel = [body_names.index(b) for b in SEL]
    feet = [body_names.index(b) for b in FEET]
    pos, lin = [], []
    for a in range(0, T, 20000):
      fr = f[a:a + 20000]
      p, _, v, _ = motion.body_state(fr)
      pos.append(p[:, sel])
      lin.append(v[:, feet])
    pos, flin = torch.cat(pos), torch.cat(lin)
    root, yaw = motion.root_pos_w, yaw_of(motion.root_quat_w)
    self.yaw = yaw
    ny = -yaw
    p = rot_xy(pos - root[:, None], ny[:, None]).reshape(T, -1)
    v = rot_xy(motion.root_lin_vel_w, ny)
    fv = rot_xy(flin, ny[:, None]).reshape(T, -1)
    pose = torch.cat([p, v, fv], -1)
    tr = []
    for k, kf in zip(FUT_S, FUT_F, strict=True):
      g = torch.minimum(f + kf, self.last)
      d = rot_xy(root[g] - root, ny)[:, :2] / k
      tr += [d, wrap(yaw[g] - yaw)[:, None]]
    traj = torch.cat(tr, -1)
    span = int(round(cfg.horizon * FPS))
    self.has_future = (f + span) <= self.last
    tilt_ok = motion.root_pos_w[:, 2] > cfg.min_z
    self.valid = self.has_future & tilt_ok & ((f - self.first) % cfg.stride == 0)
    sp = motion.root_lin_vel_w[:, :2].norm(dim=-1)
    fast = sp > 0.4
    tdir = torch.atan2(motion.root_lin_vel_w[fast, 1], motion.root_lin_vel_w[fast, 0]) - yaw[fast]
    fw = float(torch.atan2(torch.sin(tdir), torch.cos(tdir)).median())
    # median of the travel-vs-facing angle is skewed by side/back steps; use the dominant mode instead
    h = torch.histc(wrap(tdir), bins=72, min=-math.pi, max=math.pi)
    mode = -math.pi + (int(h.argmax()) + 0.5) * (2 * math.pi / 72)
    near = wrap(tdir - mode).abs() < math.radians(30)
    t = tdir[near]
    self.fwd = float(torch.atan2(torch.sin(t).mean(), torch.cos(t).mean()))
    self.fwd_median = fw
    V = self.valid
    ps = pose[V].std(0) + 1e-3
    ts = traj[V].std(0) + 1e-3
    wt = torch.full((9,), cfg.w_traj, device=device)
    wt[[2, 5, 8]] *= cfg.w_yaw
    self.scale = torch.cat([math.sqrt(cfg.w_pose) / ps, wt.sqrt() / ts])
    self.feat = torch.cat([pose, traj], -1) * self.scale  # (T, 33), all frames
    self.cand = torch.nonzero(V).squeeze(-1)
    self.cand_feat = self.feat[self.cand]
    self.cand_sq = (self.cand_feat ** 2).sum(-1)
    self.pose_dim = pose.shape[1]
    self.raw_pose, self.raw_traj = pose, traj

  def stats(self) -> dict:
    """Command-space coverage of the jump targets: 1 s mean (vf, vl, w) in the character frame."""
    tr = self.raw_traj[self.cand]
    d = rot_xy(tr[:, 6:8], torch.full_like(tr[:, 0], -self.fwd))  # 1 s displacement / 1 s, character frame
    w = tr[:, 8]
    q = torch.tensor([0.02, 0.1, 0.5, 0.9, 0.98], device=self.dev)
    return {
      "frames": int(self.feat.shape[0]), "targets": int(self.cand.numel()),
      "fwd_deg": round(math.degrees(self.fwd), 1),
      "vf_q": [round(float(x), 2) for x in torch.quantile(d[:, 0], q)],
      "vl_q": [round(float(x), 2) for x in torch.quantile(d[:, 1], q)],
      "w_q": [round(float(x), 2) for x in torch.quantile(w, q)],
      "pure_side_frac": round(float(((d[:, 0].abs() < 0.1) & (d[:, 1].abs() > 0.12) & (w.abs() < 0.3)).float().mean()), 4),
      "pure_turn_frac": round(float(((d[:, 0].abs() < 0.1) & (d[:, 1].abs() < 0.1) & (w.abs() > 0.3)).float().mean()), 4),
      "back_frac": round(float(((d[:, 0] < -0.1) & (w.abs() < 0.3)).float().mean()), 4),
      "still_frac": round(float(((d.norm(dim=-1) < 0.05) & (w.abs() < 0.1)).float().mean()), 4),
    }


class OmniRef:
  """Batched omni reference: one MM reference per env."""

  def __init__(self, db: MMDB, n: int, robot, body_ids: list[int], cfg: MMCfg):
    self.db, self.cfg, self.n, self.robot = db, cfg, n, robot
    dev = db.dev
    self.sel_ids = [body_ids[i] for i in range(len(SEL))]
    self.feet_ids = body_ids[len(SEL):]
    self.f = db.cand[torch.randint(db.cand.numel(), (n,), device=dev)]
    self.phi = torch.zeros(n, device=dev)
    self.omega = torch.zeros(n, device=dev)
    self.k = torch.arange(n, device=dev) % cfg.mm_every  # stagger the searches
    self.cmd = torch.zeros(n, 3, device=dev)
    self.force = torch.ones(n, dtype=torch.bool, device=dev)
    self.jumps = torch.zeros(n, device=dev)
    self.o_s = torch.arange(GOAL_N, device=dev) * GOAL_STRIDE * DT

  # ---- robot features
  def body_pose(self) -> tuple[torch.Tensor, torch.Tensor]:
    d = self.robot.data
    root = d.root_link_pos_w
    yaw = yaw_of(d.root_link_quat_w)
    ny = -yaw
    p = rot_xy(d.body_link_pos_w[:, self.sel_ids] - root[:, None], ny[:, None]).reshape(self.n, -1)
    v = rot_xy(d.root_link_lin_vel_w, ny)
    fv = rot_xy(d.body_link_lin_vel_w[:, self.feet_ids], ny[:, None]).reshape(self.n, -1)
    return torch.cat([p, v, fv], -1), yaw

  def desired_traj(self, cmd: torch.Tensor) -> torch.Tensor:
    vf, vl, w = cmd.unbind(-1)
    out = []
    for k in FUT_S:
      lim = self.cfg.turn_rate * k
      turn = (w * k).clamp(-lim, lim)
      a = self.db.fwd + turn / 2
      c, s = torch.cos(a), torch.sin(a)
      out += [torch.stack([c * vf - s * vl, s * vf + c * vl], -1) / 1.0, turn[:, None]]
    return torch.cat(out, -1)

  # ---- per control step, before the teacher acts
  def update(self, done: torch.Tensor | None = None) -> None:
    db, cfg = self.db, self.cfg
    if done is not None:
      self.force |= done.bool()
    # advance (envs not just reset)
    adv = ~self.force
    self.f = torch.where(adv, torch.minimum(self.f + 1, db.last[self.f]), self.f)
    self.phi = torch.where(adv, self.phi + self.omega * DT, self.phi)
    self.k += 1
    pose, yaw = self.body_pose()
    cur_ok = db.has_future[self.f]
    search = self.force | (self.k % cfg.mm_every == 0) | ~cur_ok
    ids = torch.nonzero(search).squeeze(-1)
    if ids.numel():
      q = torch.cat([pose[ids], self.desired_traj(self.cmd[ids])], -1) * db.scale
      cost = db.cand_sq[None] - 2 * q @ db.cand_feat.T + (q * q).sum(-1, keepdim=True)
      bc, bi = cost.min(-1)
      best = db.cand[bi]
      fc = self.f[ids]
      cur = ((db.feat[fc] - q) ** 2).sum(-1)
      cur = torch.where(cur_ok[ids], cur, torch.full_like(cur, float("inf")))
      same = (db.clip[best] == db.clip[fc]) & ((best - fc).abs() < cfg.min_jump)
      jump = self.force[ids] | (~same & ((bc < cur - cfg.switch_margin) | ~cur_ok[ids]))
      jid = ids[jump]
      nb = best[jump]
      self.f[jid] = nb
      self.phi[jid] = yaw[jid] - db.yaw[nb]  # anchor the reference heading on the body
      self.jumps[jid] += 1
    self.force[:] = False
    # yaw warp: close (commanded 0.5 s turn - clip's own 0.5 s turn)
    g = torch.minimum(self.f + 25, db.last[self.f])
    own = wrap(db.yaw[g] - db.yaw[self.f])
    e = 0.5 * self.cmd[:, 2] - own
    self.omega = (cfg.kp * e).clamp(-cfg.omega_max, cfg.omega_max)

  def goal_window(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(content (N, 10*2J), anchor pos (N,10,3), anchor quat (N,10,4)) for ``_assemble_goal``."""
    m = self.db.m
    idx = torch.minimum(self.f[:, None] + torch.arange(GOAL_N, device=self.f.device) * GOAL_STRIDE,
                        self.db.last[self.f][:, None])
    content = torch.cat([m.joint_pos[idx], m.joint_vel[idx]], -1).reshape(self.n, -1)
    ang = self.phi[:, None] + self.omega[:, None] * self.o_s[None]
    tq = quat_mul(quat_z(ang), m.root_quat_w[idx])
    # xy is not part of the actor goal; keep the clip's displacement under the warp for completeness
    p0 = m.root_pos_w[idx[:, :1]]
    tp = rot_xy(m.root_pos_w[idx] - p0, (self.phi[:, None] + self.omega[:, None] * self.o_s[None] / 2))
    tp = tp + self.robot.data.root_link_pos_w[:, None] * torch.tensor([1.0, 1.0, 0.0], device=tp.device)
    tp[..., 2] = m.root_pos_w[idx][..., 2]
    return content, tp, tq


class CmdSampler:
  """Piecewise-constant commands (vf, vl, w), held U(t_lo, t_hi) s; each axis zeroed with p_zero (pure modes)."""

  def __init__(self, n: int, ranges: dict, p_stand=0.1, p_zero=0.5, t_lo=2.0, t_hi=4.0, device="cuda:0"):
    self.n, self.r, self.p_stand, self.p_zero, self.t_lo, self.t_hi = n, ranges, p_stand, p_zero, t_lo, t_hi
    self.dev = device
    self.cmd = torch.zeros(n, 3, device=device)
    self.left = torch.zeros(n, device=device)
    self.since = torch.zeros(n, device=device)  # s since the last change

  def resample(self, ids: torch.Tensor) -> None:
    m = ids.numel()
    if m == 0:
      return
    lo = torch.tensor([self.r["vf"][0], self.r["vl"][0], self.r["w"][0]], device=self.dev)
    hi = torch.tensor([self.r["vf"][1], self.r["vl"][1], self.r["w"][1]], device=self.dev)
    c = lo + (hi - lo) * torch.rand(m, 3, device=self.dev)
    c = c * (torch.rand(m, 3, device=self.dev) > self.p_zero)
    c = c * (torch.rand(m, 1, device=self.dev) > self.p_stand)
    self.cmd[ids] = c
    self.left[ids] = self.t_lo + (self.t_hi - self.t_lo) * torch.rand(m, device=self.dev)
    self.since[ids] = 0.0

  def step(self, done: torch.Tensor | None = None) -> torch.Tensor:
    self.left -= DT
    self.since += DT
    exp = self.left <= 0
    if done is not None:
      exp |= done.bool()
    self.resample(torch.nonzero(exp).squeeze(-1))
    return self.cmd
