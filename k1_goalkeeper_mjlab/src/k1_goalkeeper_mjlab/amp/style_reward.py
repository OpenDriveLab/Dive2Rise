"""AMP style reward as a self-contained mjlab reward term.

The discriminator lives inside the reward term and trains itself from the transitions it
sees each env step, so neither rsl_rl nor the runner needs to change and the deployed policy
keeps the exact KF observation/action interface (the discriminator is training-only).

  feature   : (q_t, q_{t+1}) of the 20 body joints (head excluded), policy rate (50 Hz)
  reference : motion_lib clips, resampled to the policy rate at several playback speeds,
              mirrored, clamped to the joint limits
  loss      : least-squares GAN (AMP, Peng et al. 2021): D(ref) -> +1, D(policy) -> -1,
              gradient penalty on reference samples
  reward    : max(0, 1 - 0.25 (D - 1)^2), times phase weight x lateral-need scale x warm-up

Only launched frames (pre-decision / dive / post-save, never the pinned idle wait) are
scored and fed to the discriminator.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import fnmatch

import numpy as np
import torch
from torch import nn

from . import motion_lib as ml

BODY_JOINTS = tuple(n for n in ml.MJCF_JOINTS if "Head" not in n)

# Default reference set; the released recipe (``k1/arms.py``: V2_LOCO + STEP_CLIPS) passes its
# own ``clips`` / ``lib_weights``, so this default is only used when no clips are given.
DEFAULT_CLIPS: tuple[str, ...] = ("v2fapesp/*", "v2gvhmr/*", "v2style/*", "v2lafan/*")


@dataclass
class AmpParams:
  command_name: str = "shot"
  clips: tuple[str, ...] = DEFAULT_CLIPS
  # >1 plays the clip faster. K1 is ~0.53x human size; Froude scaling says a physically
  # similar motion is ~1.37x faster, and the shots leave ~0.5 s, so faster versions are in.
  speeds: tuple[float, ...] = (1.0, 1.25, 1.5)
  mirror: bool = True
  # (idle, pre_decision, action, post) weights; idle must stay 0 (robot pinned).
  phase_weights: tuple[float, float, float, float] = (0.0, 0.5, 1.0, 1.0)
  decision_time: float = 0.45
  settle_steps: int = 15
  # (reach, full, floor) like the arm penalty: the library tops out at ~0.9 m of hand reach
  # (K1 scale), far shots need ~1.5 m, so the style pull fades on them. None = uniform.
  need_scale: tuple[float, float, float] | None = (0.5, 1.0, 0.3)
  hidden: tuple[int, ...] = (1024, 512)
  lr: float = 1.0e-4
  grad_penalty: float = 10.0
  logit_reg: float = 0.01
  weight_decay: float = 1.0e-4
  batch: int = 4096
  buffer: int = 200_000
  update_every: int = 2  # env steps between discriminator updates
  updates: int = 1
  min_buffer: int = 20_000
  warmup_updates: int = 300  # style reward ramps 0 -> 1 over these D updates
  std_floor: float = 0.05
  # "lsgan": max(0, 1 - 0.25 (D-1)^2) (AMP paper; flat zero for D < -1).
  # "sigmoid": sigmoid(2 D) -- same ordering, never flat, for when D dominates early.
  # Window: ``num_frames`` frames spaced ``frame_stride`` policy steps apart. Two frames only
  # show velocity; the 3-4 Hz arm flapping needs a window that spans a reversal
  # (e.g. 6 frames x stride 2 = 0.2 s).
  num_frames: int = 2
  frame_stride: int = 1
  # Joint subset (regexes on MJCF names); None = all 20 body joints.
  joints: tuple[str, ...] | None = None
  reward_kind: str = "lsgan"
  noise_std: float = 0.0  # Gaussian instance noise on normalised D inputs (training only)
  # Relative probability mass per library (default 1 each; libraries are equalised first).
  # Tuple of (lib, weight) pairs so the dataclass stays hashable.
  lib_weights: tuple[tuple[str, float], ...] = ()
  # Per-clip multipliers applied after library weighting: (fnmatch pattern on "lib/name", x).
  clip_weights: tuple[tuple[str, float], ...] = ()
  save_dir: str | None = "logs/amp_disc"
  save_every: int = 2000


def _resolve_clips(patterns: tuple[str, ...]) -> list[ml.Clip]:
  import fnmatch

  libs = sorted({p.split("/")[0] for p in patterns})
  pool = ml.load_library(tuple(libs))
  out = []
  for c in pool:
    key = f"{c.lib}/{c.name}"
    if any(fnmatch.fnmatch(key, p) for p in patterns):
      out.append(c)
  if not out:
    raise ValueError(f"no clips match {patterns}")
  return out


def build_reference(params: AmpParams, dt: float, joint_lo: np.ndarray, joint_hi: np.ndarray,
                    body_idx_mjcf: list[int]) -> tuple[np.ndarray, list[dict], np.ndarray]:
  """(N, 2 * J) reference transitions (+ info, per-pair sampling weights) in the order given by ``body_idx_mjcf``."""

  feats, info = [], []
  for c in _resolve_clips(params.clips):
    for s in params.speeds:
      fast = ml.Clip(name=c.name, lib=c.lib, fps=c.fps * float(s), q=c.q)
      r = ml.resample(fast, 1.0 / dt)
      variants = [("", r.q)] + ([("mirror", ml.mirror_q(r.q))] if params.mirror else [])
      for tag, q in variants:
        q = np.clip(q, joint_lo, joint_hi)[:, body_idx_mjcf]
        span = (params.num_frames - 1) * params.frame_stride
        n = q.shape[0] - span
        if n < 1:
          continue
        feats.append(np.concatenate([q[k * params.frame_stride: k * params.frame_stride + n]
                                     for k in range(params.num_frames)], 1))
        info.append({"clip": f"{c.lib}/{c.name}", "speed": float(s), "mirror": bool(tag), "pairs": n})
  # Equalise libraries: fapesp has ~10x more frames than gvhmr4; weight pairs so every
  # library contributes the same probability mass.
  libs = np.array([i["clip"].split("/")[0] for i in info])
  lw = dict(params.lib_weights)
  w = []
  for f, i in zip(feats, info):
    lib = i["clip"].split("/")[0]
    n_lib = sum(ff.shape[0] for ff, l in zip(feats, libs) if l == lib)
    mult = 1.0
    for pat, x in params.clip_weights:
      if fnmatch.fnmatch(i["clip"], pat):
        mult *= float(x)
    w.append(np.full(f.shape[0], float(lw.get(lib, 1.0)) * mult / n_lib))
  return np.concatenate(feats).astype(np.float32), info, np.concatenate(w).astype(np.float64)


class Discriminator(nn.Module):
  def __init__(self, dim: int, hidden: tuple[int, ...]):
    super().__init__()
    layers, d = [], dim
    for h in hidden:
      layers += [nn.Linear(d, h), nn.ReLU()]
      d = h
    self.trunk = nn.Sequential(*layers)
    self.head = nn.Linear(d, 1)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.head(self.trunk(x)).squeeze(-1)


class amp_style:  # noqa: N801  (mjlab class-term convention: lower-case like functions)
  """Class-based reward term; see module docstring."""

  def __init__(self, cfg, env):
    p = AmpParams(**{k: v for k, v in cfg.params.items() if k in AmpParams.__dataclass_fields__})
    self.p = p
    self.env = env
    self.device = env.device
    cmd = env.command_manager.get_term(p.command_name)
    robot = cmd.robot
    import re

    sel = BODY_JOINTS if p.joints is None else tuple(
      n for n in BODY_JOINTS if any(re.fullmatch(r, n) for r in p.joints))
    ids, names = robot.find_joints(sel, preserve_order=True)
    self.jids = torch.tensor(ids, device=self.device, dtype=torch.long)
    body_idx_mjcf = [ml.MJCF_JOINTS.index(n) for n in names]
    import mujoco

    m = mujoco.MjModel.from_xml_path(str(ml.K1_XML))
    lo = np.array([m.jnt_range[m.joint(n).id][0] for n in ml.MJCF_JOINTS])
    hi = np.array([m.jnt_range[m.joint(n).id][1] for n in ml.MJCF_JOINTS])
    ref, self.ref_info, w = build_reference(p, float(env.step_dt), lo, hi, body_idx_mjcf)
    with torch.inference_mode(False):
      self.ref = torch.tensor(ref, device=self.device)
      self.ref_w = torch.tensor(w / w.sum(), device=self.device, dtype=torch.float32)
      self.mu = self.ref.mean(0)
      self.sd = self.ref.std(0).clamp_min(p.std_floor)
      self.D = Discriminator(ref.shape[1], p.hidden).to(self.device)
      self.opt = torch.optim.Adam(self.D.parameters(), lr=p.lr, weight_decay=0.0)
      self.buf = torch.zeros((p.buffer, ref.shape[1]), device=self.device)
    self.buf_n, self.buf_i = 0, 0
    n = env.num_envs
    self.span = (p.num_frames - 1) * p.frame_stride
    # hist[:, -1] is the previous step, hist[:, 0] the oldest needed one.
    self.hist = torch.zeros((n, max(1, self.span), len(ids)), device=self.device)
    self.hist_n = torch.zeros(n, dtype=torch.long, device=self.device)
    self.calls, self.n_updates = 0, 0
    # Diagnostics, read by the amp_* metrics terms.
    self.stats = {"d_ref": 0.0, "d_pol": 0.0, "loss": 0.0, "gp": 0.0, "style": 0.0, "acc": 0.0, "zero": 0.0}
    self.last_style = torch.zeros(n, device=self.device)
    self.last_d = torch.zeros(n, device=self.device)
    self.save_path = None
    if p.save_dir:
      import time

      Path(p.save_dir).mkdir(parents=True, exist_ok=True)
      self.save_path = Path(p.save_dir) / f"disc_{time.strftime('%Y-%m-%d_%H-%M-%S')}_{id(self) % 10000}.pt"
    print(f"[amp] reference: {len(self.ref_info)} clip variants, {ref.shape[0]} pairs, dim {ref.shape[1]}")

  # --------------------------------------------------------------------------- manager API
  def reset(self, env_ids=None):
    if env_ids is None:
      self.hist_n[:] = 0
    else:
      self.hist_n[env_ids] = 0

  def __call__(self, env, **kwargs) -> torch.Tensor:
    from ..mdp.rewards import _need_scale, _phase_weight

    p = self.p
    cmd = env.command_manager.get_term(p.command_name)
    q = cmd.robot.data.joint_pos[:, self.jids]
    w = _phase_weight(cmd, p.phase_weights, p.decision_time, p.settle_steps)
    w = w * _need_scale(cmd, p.need_scale)
    use = (self.hist_n >= self.span) & (w > 0)
    reward = torch.zeros(env.num_envs, device=self.device)
    with torch.inference_mode(False):
      seq = torch.cat([self.hist, q[:, None]], 1)  # (n, span + 1, J)
      x = seq[:, :: p.frame_stride].reshape(q.shape[0], -1).clone()
      if bool(use.any()):
        with torch.no_grad():
          d = self.D(self._norm(x))
          style = self._reward(d)
        self.last_d = torch.where(use, d, torch.zeros_like(d))
        self.last_style = torch.where(use, style, torch.zeros_like(style))
        ramp = min(1.0, self.n_updates / max(1, p.warmup_updates))
        reward = torch.where(use, style * w * ramp, reward)
        self._push(x[use])
      self.calls += 1
      if self.buf_n >= p.min_buffer and self.calls % p.update_every == 0:
        for _ in range(p.updates):
          self._update()
    self.hist = torch.cat([self.hist[:, 1:], q[:, None]], 1) if self.span > 0 else self.hist
    self.hist_n = self.hist_n + 1
    return reward

  # --------------------------------------------------------------------------- internals
  def _reward(self, d: torch.Tensor) -> torch.Tensor:
    if self.p.reward_kind == "sigmoid":
      return torch.sigmoid(2.0 * d)
    return torch.clamp(1.0 - 0.25 * (d - 1.0) ** 2, min=0.0)

  def _norm(self, x: torch.Tensor) -> torch.Tensor:
    return (x - self.mu) / self.sd

  def _push(self, x: torch.Tensor) -> None:
    k = x.shape[0]
    if k == 0:
      return
    cap = self.buf.shape[0]
    idx = (torch.arange(k, device=self.device) + self.buf_i) % cap
    self.buf[idx] = x.detach()
    self.buf_i = (self.buf_i + k) % cap
    self.buf_n = min(cap, self.buf_n + k)

  def _update(self) -> None:
    p = self.p
    with torch.enable_grad():
      ri = torch.multinomial(self.ref_w, p.batch, replacement=True)
      pi = torch.randint(0, self.buf_n, (p.batch,), device=self.device)
      xr = self._norm(self.ref[ri]).requires_grad_(True)
      xp = self._norm(self.buf[pi])
      if p.noise_std > 0:
        xr = (xr + p.noise_std * torch.randn_like(xr)).detach().requires_grad_(True)
        xp = xp + p.noise_std * torch.randn_like(xp)
      dr, dp = self.D(xr), self.D(xp)
      loss = 0.5 * ((dr - 1.0) ** 2).mean() + 0.5 * ((dp + 1.0) ** 2).mean()
      g = torch.autograd.grad(dr.sum(), xr, create_graph=True)[0]
      gp = (g**2).sum(-1).mean()
      reg = (self.D.head.weight**2).sum()
      wd = sum((m.weight**2).sum() for m in self.D.trunk if isinstance(m, nn.Linear))
      total = loss + p.grad_penalty * 0.5 * gp + p.logit_reg * reg + p.weight_decay * 0.5 * wd
      self.opt.zero_grad(set_to_none=True)
      total.backward()
      self.opt.step()
    self.n_updates += 1
    a = 0.98 if self.n_updates > 1 else 0.0
    s = self.stats
    s["d_ref"] = a * s["d_ref"] + (1 - a) * float(dr.mean())
    s["d_pol"] = a * s["d_pol"] + (1 - a) * float(dp.mean())
    s["loss"] = a * s["loss"] + (1 - a) * float(loss)
    s["gp"] = a * s["gp"] + (1 - a) * float(gp)
    s["zero"] = a * s["zero"] + (1 - a) * float((dp < -1.0).float().mean())  # reward clamped to 0
    s["acc"] = a * s["acc"] + (1 - a) * 0.5 * (float((dr > 0).float().mean()) + float((dp < 0).float().mean()))
    if self.save_path is not None and self.n_updates % p.save_every == 0:
      self.save()

  def save(self, path: str | Path | None = None) -> None:
    path = Path(path or self.save_path)
    torch.save({"state_dict": self.D.state_dict(), "mu": self.mu, "sd": self.sd,
                "hidden": self.p.hidden, "n_updates": self.n_updates, "ref_info": self.ref_info,
                "jids": self.jids}, path)

  def score(self, x: torch.Tensor) -> torch.Tensor:
    """Style reward for raw (prev_q, q) features (eval helper)."""

    with torch.no_grad():
      d = self.D(self._norm(x))
    return self._reward(d)


# ----------------------------------------------------------------------------- metrics
def _term(env, name: str = "amp_style") -> amp_style:
  return env.reward_manager.get_term_cfg(name).func


def amp_metric(env, command_name: str = "shot", key: str = "d_pol") -> torch.Tensor:
  """Broadcast a discriminator statistic, or the per-env style reward ('style')."""

  t = _term(env)
  if key == "style":
    return t.last_style
  return torch.full((env.num_envs,), float(t.stats[key]), device=env.device)
