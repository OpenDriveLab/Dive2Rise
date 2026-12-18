"""DAgger distillation: bones6 get-up tracker (privileged rep_state teacher) -> deployable student.

Teacher: ``checkpoints/bones6_official_55k`` (official SuperMimic, rep_state actor: privileged trunk
height / velocity + DR params). Only used in sim.

Student: MLP, input =
  * history (``--hist`` frames) of the env's ``actor`` group = what the robot reads:
    projected gravity, gyro, joint pos (rel), joint vel, last action; noised with the official
    ``proprio_noise_bounds`` (``representation.add_proprio_noise``) unless ``--no-noise``;
  * the official deployable actor goal = [reference joint pos/vel window, reference anchor
    orientation relative to the robot (rot6d)], with the reference heading re-aligned to the robot's
    yaw (``distill_common.Teacher``), so only IMU roll/pitch + relative yaw changes matter.
No trunk height, no linear velocity, no root position -> exportable to ONNX for the robot.

Resets (train): ``sampling_mode="external"``. A fraction ``--p-bank`` starts from the fall bank
(``--bank``, e.g. motions/fall_banks/save_falls_4000.npz: lying states after simulated saves, placed and
matched to a clip frame by ``fall_starts``), ``--p-randfall`` from random drops, and the rest from the clips:
``--p-start`` of it on the first 0.2 s bin of each clip (lying), the remainder uniform over the clip; plus the
env's own pose / velocity / joint (+-0.52 rad) noise. The released run (run_getup_overnight.sh) used 40 % bank
and 10 % random-drop starts, wide DR (foot friction 0.3-1.6), a 1-step action / joint-obs delay in half
of the envs, action noise 0.1 and IMU bias.

modes:
  teacher-test  teacher alone on the training reset distribution (falls / min)
  train         DAgger (beta-mixed teacher driving first, then student only)
  eval          deterministic per-clip eval from frame 0 (like eval_official.py) for the
                teacher or a student checkpoint, optionally at a fixed foot friction
  fall-eval     success rate from fall-bank / random-drop starts (the get-up the robot actually needs)

  python distill_getup.py --mode teacher-test --friction 0.3,1.2
  bash run_getup_overnight.sh getup_dagger_wide_v1 24000      # the released student (train + eval)
  python distill_getup.py --mode eval --student logs/distill/getup_dagger_wide_v1/student_final.pt --mu 1.2

Device: $SMK_DEVICE (default cuda:0).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from distill_common import DEV, TASK, History, Teacher, motion_files, quat_z, yaw_of  # noqa: E402

import mjlab.envs.mdp as mdp  # noqa: E402,F401
from mjlab.tasks.registry import load_env_cfg  # noqa: E402
from mjlab.utils.lab_api.math import quat_mul  # noqa: E402

from supermimic.representations import (  # noqa: E402
  _compiled_assemble_goal,
  motion_anchor_window,
  motion_goal_window,
)
from supermimic.scripts.train_utils import create_env  # noqa: E402
from supermimic.tasks.task_spec import build_actor_obs_td  # noqa: E402

BONES6 = str(HERE / "motions/bones6/*.npz")
ERR = ("error_joint_pos", "error_anchor_pos", "error_anchor_rot", "error_body_pos", "error_body_rot")


# --------------------------------------------------------------------------------------- env
def add_wide_dr(cfg, push: bool):
  """Startup DR beyond the official three (foot friction, base CoM, encoder bias), per env."""
  from mjlab.envs.mdp import dr
  from mjlab.managers import EventTermCfg
  from mjlab.managers.scene_entity_config import SceneEntityCfg
  ev = cfg.events
  ev["encoder_bias"].params["bias_range"] = (-0.02, 0.02)
  ev["body_mass"] = EventTermCfg(mode="startup", func=dr.body_mass, params={
    "asset_cfg": SceneEntityCfg("robot", body_names=(".*",)), "ranges": (0.85, 1.15), "operation": "scale"})
  ev["trunk_payload"] = EventTermCfg(mode="startup", func=dr.body_mass, params={
    "asset_cfg": SceneEntityCfg("robot", body_names=("Trunk",)), "ranges": (0.0, 1.5), "operation": "add"})
  ev["pd_gains"] = EventTermCfg(mode="startup", func=dr.pd_gains, params={
    "asset_cfg": SceneEntityCfg("robot", actuator_names=(".*",)), "kp_range": (0.8, 1.2), "kd_range": (0.8, 1.2)})
  ev["effort_limits"] = EventTermCfg(mode="startup", func=dr.effort_limits, params={
    "asset_cfg": SceneEntityCfg("robot", actuator_names=(".*",)), "effort_limit_range": (0.75, 1.05)})
  ev["joint_friction"] = EventTermCfg(mode="startup", func=dr.joint_friction, params={
    "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)), "ranges": (0.0, 0.2), "operation": "abs"})
  if push:
    ev["push_robot"] = EventTermCfg(func=mdp.push_by_setting_velocity, mode="interval", interval_range_s=(2.0, 5.0),
                                    params={"velocity_range": {"x": (-0.3, 0.3), "y": (-0.3, 0.3), "yaw": (-0.4, 0.4)}})


def make_env(files, num_envs, play, friction=None, dr_wide=False, push=False):
  cfg = load_env_cfg(TASK, play=play)
  m = cfg.commands["motion"]
  m.motion_file = files
  if not play:
    m.sampling_mode = "external"
  if friction is not None:
    cfg.events["foot_friction"].params["ranges"] = tuple(friction)
  if dr_wide:
    add_wide_dr(cfg, push)
  env = create_env(cfg, num_envs, DEV)
  return env, cfg


def set_start_bias(cmd, p_start: float) -> None:
  """External reset distribution: p_start on each clip's first bin, the rest uniform."""
  nb = cmd.bin_count
  total = cmd.motion.time_step_total - 1
  probs = torch.full((nb,), (1.0 - p_start) / nb, device=cmd.device)
  ends = cmd.motion.motion_ends
  starts = torch.cat([ends.new_zeros(1), ends[:-1]])
  # first bin whose frame range starts at or after the clip start (never the previous clip's tail)
  b = torch.clamp((starts * nb + total - 1) // total, max=nb - 1)
  probs.index_add_(0, b, torch.full_like(b, p_start / len(starts), dtype=torch.float))
  cmd.set_sampling_distribution(probs)


# --------------------------------------------------------------------------------------- policies
class GetupTeacher(Teacher):
  @torch.no_grad()
  def act_goal(self, obs):
    """(teacher action, deployable actor goal) for the current step."""
    r = self.runner
    curr = obs["full_state"].to(DEV)
    rep_state = self.rep.represent(curr)
    aux = self.rep.extract_aux_state(curr)
    ctx = r._sim_context.read(self.env.unwrapped)
    sensor = self.rep.compute_actor_sensor(rep_state, ctx, aux_state=aux, noisy=False)
    times = self.cmd.time_steps
    content = motion_goal_window(self.motion, times)
    tp, tq = motion_anchor_window(self.motion, times)
    d = yaw_of(aux[:, 3:7]) - yaw_of(self.motion.root_quat_w[times])
    tq = quat_mul(quat_z(d)[:, None].expand_as(tq), tq)
    _, goal = _compiled_assemble_goal(content, aux[:, :3], aux[:, 3:7], tp, tq)
    td = build_actor_obs_td({"motion": goal}, sensor.unsqueeze(1))
    return self.actor(td), goal.clone()

  @torch.no_grad()
  def noisy(self, actor_obs, on: bool):
    """Official proprio noise (uniform, PROPRIO_NOISE_HALF_WIDTHS). The rep_state teacher never
    registers the bounds buffer, so compute them here."""
    if not on:
      return actor_obs
    if getattr(self, "_nb", None) is None:
      self._nb = self.rep.proprio_noise_bounds(self.env.num_actions, DEV)
      assert self._nb.numel() == actor_obs.shape[-1], (self._nb.shape, actor_obs.shape)
    return actor_obs + (torch.rand_like(actor_obs) * 2 - 1) * self._nb


class Student(nn.Module):
  def __init__(self, obs_dim, hist, goal_dim, act_dim, hidden=(1024, 512, 256)):
    super().__init__()
    self.obs_dim, self.hist, self.goal_dim, self.act_dim = obs_dim, hist, goal_dim, act_dim
    in_dim = obs_dim * hist + goal_dim
    self.register_buffer("mu", torch.zeros(in_dim))
    self.register_buffer("var", torch.ones(in_dim))
    self.register_buffer("count", torch.tensor(1e-4))
    layers, d = [], in_dim
    for h in hidden:
      layers += [nn.Linear(d, h), nn.ELU()]
      d = h
    layers.append(nn.Linear(d, act_dim))
    self.net = nn.Sequential(*layers)

  @torch.no_grad()
  def update_norm(self, x):
    b = x.shape[0]
    m, v = x.mean(0), x.var(0, unbiased=False)
    tot = self.count + b
    delta = m - self.mu
    self.mu += delta * b / tot
    self.var = (self.var * self.count + v * b + delta**2 * self.count * b / tot) / tot
    self.count = tot

  def forward(self, x):
    return self.net(((x - self.mu) / torch.sqrt(self.var + 1e-6)).clamp(-10, 10))


def falls_of(env):
  tm = env.unwrapped.termination_manager
  return tm.get_term("anchor_pos").bool() | tm.get_term("anchor_ori").bool()


def save(student, path, args, cfg):
  torch.save({
    "state_dict": student.state_dict(), "obs_dim": student.obs_dim, "hist": student.hist,
    "goal_dim": student.goal_dim, "act_dim": student.act_dim,
    "actor_obs_terms": list(cfg.observations["actor"].terms),
    "args": {k: str(v) for k, v in vars(args).items()},
  }, path)


def load_student(path):
  ck = torch.load(path, map_location=DEV)
  s = Student(ck["obs_dim"], ck["hist"], ck["goal_dim"], ck["act_dim"]).to(DEV)
  s.load_state_dict(ck["state_dict"])
  return s.eval()


def export_onnx(student, path):
  s = student.eval()
  x = torch.zeros(1, s.obs_dim * s.hist + s.goal_dim, device=DEV)
  torch.onnx.export(s, x, str(path), input_names=["obs"], output_names=["actions"], opset_version=17,
                    dynamo=False)
  print(f"[INFO] exported {path}", flush=True)


class FallStarter:
  """Replace a fraction of resets by fall starts: --p-bank from a save-fall bank (npz), --p-randfall from a
  freshly generated random-drop bank; motion-matched + aligned (fall_starts.place)."""

  def __init__(self, env, cmd, args):
    import fall_starts as fs
    self.fs, self.env, self.cmd, self.args = fs, env, cmd, args
    self.active = args.p_bank > 0 or args.p_randfall > 0
    if not self.active:
      return
    u = env.unwrapped
    robot = u.scene["robot"]
    env.reset()
    self.save_bank = fs.load_bank(args.bank, robot, DEV) if args.p_bank > 0 else None
    self.rand_bank = fs.gen_bank(env, rounds=2) if args.p_randfall > 0 else None
    env.reset()
    self.matcher = fs.Matcher(cmd.motion)
    self.lim = robot.data.soft_joint_pos_limits
    print(f"[INFO] fall starts: save bank {0 if self.save_bank is None else self.save_bank['q'].shape[0]}, "
          f"random bank {0 if self.rand_bank is None else self.rand_bank['q'].shape[0]}", flush=True)

  def _put(self, bank, ids):
    idx = torch.randint(bank["q"].shape[0], (len(ids),), device=DEV)
    b = {"quat": bank["quat"][idx], "pos_z": bank["pos_z"][idx],
         "q": torch.clamp(bank["q"][idx] + (torch.rand_like(bank["q"][idx]) * 2 - 1) * self.args.bank_qnoise,
                          self.lim[ids, :, 0], self.lim[ids, :, 1])}
    self.fs.place(self.env, self.cmd, self.matcher, b, ids, torch.arange(len(ids), device=DEV))

  def apply(self, ids):
    r = torch.rand(len(ids), device=DEV)
    a = self.args
    sb = ids[r < a.p_bank] if self.save_bank is not None else ids[:0]
    rb = ids[(r >= a.p_bank) & (r < a.p_bank + a.p_randfall)] if self.rand_bank is not None else ids[:0]
    if len(sb) == 0 and len(rb) == 0:
      return False
    if len(sb):
      self._put(self.save_bank, sb)
    if len(rb):
      self._put(self.rand_bank, rb)
    u = self.env.unwrapped
    u.sim.forward()
    self.cmd.update_relative_body_poses()
    u.obs_buf = u.observation_manager.compute()
    return True


# --------------------------------------------------------------------------------------- modes
def teacher_test(args):
  env, _ = make_env(motion_files(args.motion_file), args.num_envs, False, args.friction, args.dr == 'wide', args.push)
  teacher = GetupTeacher(env, args.teacher_dir)
  set_start_bias(teacher.cmd, args.p_start)
  env.reset()
  falls = 0.0
  for _ in range(args.steps):
    a, _ = teacher.act_goal(env.get_observations())
    env.step(a)
    falls += float(falls_of(env).sum())
  minutes = args.steps * env.num_envs * 0.02 / 60
  print(json.dumps({"friction": args.friction, "p_start": args.p_start,
                    "falls_per_env_min": round(falls / minutes, 4)}), flush=True)


def train(args):
  env, cfg = make_env(motion_files(args.motion_file), args.num_envs, False, args.friction, args.dr == 'wide', args.push)
  teacher = GetupTeacher(env, args.teacher_dir)
  set_start_bias(teacher.cmd, args.p_start)
  n = env.num_envs
  starter = FallStarter(env, teacher.cmd, args)
  env.reset()
  obs = env.get_observations()
  _, goal = teacher.act_goal(obs)
  obs_dim, goal_dim, act_dim = obs["actor"].shape[-1], goal.shape[-1], env.num_actions
  student = Student(obs_dim, args.hist, goal_dim, act_dim).to(DEV)
  opt = torch.optim.Adam(student.parameters(), lr=args.lr)
  in_dim = obs_dim * args.hist + goal_dim
  print(f"[INFO] obs {obs_dim} x {args.hist} + goal {goal_dim} = {in_dim} -> {act_dim}", flush=True)

  out = HERE / "logs/distill" / args.run_name
  out.mkdir(parents=True, exist_ok=True)
  (out / "args.json").write_text(json.dumps({k: str(v) for k, v in vars(args).items()}, indent=1))
  log = open(out / "log.jsonl", "a")

  T = args.steps_per_iter
  cap = args.buffer_iters * T * n
  bx = torch.zeros(cap, in_dim, device=DEV)
  by = torch.zeros(cap, act_dim, device=DEV)
  filled, ptr = 0, 0
  hist = History(n, obs_dim, args.hist)
  bias = torch.zeros(n, obs_dim, device=DEV)  # per-episode IMU bias: gravity [0:3], gyro [3:6]

  def resample_bias(ids):
    if not args.imu_bias or len(ids) == 0:
      return
    bias[ids, 0:3] = (torch.rand(len(ids), 3, device=DEV) * 2 - 1) * 0.03
    bias[ids, 3:6] = (torch.rand(len(ids), 3, device=DEV) * 2 - 1) * 0.05

  resample_bias(torch.arange(n, device=DEV))
  delayed = torch.rand(n, device=DEV) < args.delay_prob
  # observation-side joint latency: these envs see joint pos / vel of the previous control step
  jsl = slice(6, 6 + 2 * act_dim)
  obs_delayed = torch.rand(n, device=DEV) < args.obs_delay_prob
  prev_raw = obs["actor"].to(DEV).clone()

  def joint_lag(raw, reset_ids=None):
    nonlocal prev_raw
    out = raw.clone()
    lag = obs_delayed.clone()
    if reset_ids is not None and len(reset_ids):
      lag[reset_ids] = False
    out[lag, jsl] = prev_raw[lag, jsl]
    prev_raw = raw.clone()
    return out

  prev_a = torch.zeros(n, act_dim, device=DEV)
  fresh = torch.ones(n, dtype=torch.bool, device=DEV)
  hist.push(teacher.noisy(obs["actor"].to(DEV), not args.no_noise) + bias)
  t_start = time.time()
  for it in range(args.iters + 1):
    beta = max(0.0, 1.0 - it / args.beta_iters) if args.beta_iters > 0 else 0.0
    drive_teacher = torch.rand(n, device=DEV) < beta
    st = {"falls_student": 0.0, "steps_student": 0.0, "falls_all": 0.0}
    tc = time.time()
    student.eval()
    with torch.no_grad():
      for _ in range(T):
        obs = env.get_observations()
        a_t, goal = teacher.act_goal(obs)
        x = torch.cat([hist.flat(), goal], -1)
        a_s = student(x)
        a = torch.where(drive_teacher[:, None], a_t, a_s)
        bx[ptr:ptr + n] = x
        by[ptr:ptr + n] = a_t
        ptr = (ptr + n) % cap
        filled = min(filled + n, cap)
        if args.act_noise > 0:
          a = a + args.act_noise * torch.randn_like(a) * (~drive_teacher)[:, None]
        a_exec = torch.where((delayed & ~fresh)[:, None], prev_a, a)
        prev_a = a
        fresh[:] = False
        nobs, _, dones, _ = env.step(a_exec)
        dids = dones.nonzero(as_tuple=False).squeeze(-1)
        if len(dids):
          fresh[dids] = True
          delayed[dids] = torch.rand(len(dids), device=DEV) < args.delay_prob
          resample_bias(dids)
          obs_delayed[dids] = torch.rand(len(dids), device=DEV) < args.obs_delay_prob
        if starter.active and dones.any():
          if starter.apply(dones.nonzero(as_tuple=False).squeeze(-1)):
            nobs = env.get_observations()
        f = falls_of(env).float()
        st["falls_all"] += float(f.sum())
        st["falls_student"] += float((f * (~drive_teacher)).sum())
        st["steps_student"] += float((~drive_teacher).sum())
        hist.push(teacher.noisy(joint_lag(nobs["actor"].to(DEV), dids), not args.no_noise) + bias, dones)
    t_collect = time.time() - tc
    if it < args.norm_iters:
      idx = (torch.arange(T * n, device=DEV) + (ptr - T * n) % cap) % cap
      student.update_norm(bx[idx])
    tu = time.time()
    student.train()
    lr = args.lr_min + 0.5 * (args.lr - args.lr_min) * (1 + math.cos(math.pi * min(it / args.iters, 1)))
    for g in opt.param_groups:
      g["lr"] = lr
    tot = 0.0
    for _ in range(args.updates):
      idx = torch.randint(filled, (args.batch,), device=DEV)
      loss = nn.functional.mse_loss(student(bx[idx]), by[idx])
      opt.zero_grad(set_to_none=True)
      loss.backward()
      nn.utils.clip_grad_norm_(student.parameters(), 1.0)
      opt.step()
      tot += float(loss)
    env_min_s = st["steps_student"] * 0.02 / 60
    rec = {
      "it": it, "loss": round(tot / args.updates, 5), "beta": round(beta, 3), "lr": round(lr, 6),
      "falls_per_min_student": round(st["falls_student"] / env_min_s, 4) if env_min_s > 0 else None,
      "falls_per_min_all": round(st["falls_all"] / (T * n * 0.02 / 60), 4),
      "t_collect": round(t_collect, 2), "t_update": round(time.time() - tu, 2),
      "elapsed_min": round((time.time() - t_start) / 60, 1),
    }
    log.write(json.dumps(rec) + "\n")
    log.flush()
    if it % 10 == 0:
      print(json.dumps(rec), flush=True)
    if it % args.save_every == 0 or it == args.iters:
      save(student, out / f"student_{it:05d}.pt", args, cfg)
  save(student, out / "student_final.pt", args, cfg)
  export_onnx(student, out / "student_final.onnx")


def evaluate(args):
  """Every env starts at frame 0 of clip env_id % n_clips (no pose noise), followed for its clip."""
  torch.manual_seed(0)
  mu = None if args.mu is None else (args.mu, args.mu)
  env, _ = make_env(motion_files(args.motion_file), args.num_envs, True, mu if mu is not None else args.friction, args.dr == 'wide', args.push)
  teacher = GetupTeacher(env, args.teacher_dir)
  student = load_student(args.student) if args.student else None
  u = env.unwrapped
  cmd = u.command_manager.get_term("motion")
  robot = u.scene["robot"]
  ends = cmd.motion.motion_ends
  starts = torch.cat([ends.new_zeros(1), ends[:-1]])
  n = u.num_envs
  ids = torch.arange(n, device=u.device)
  clip = ids % len(starts)
  env.reset()
  cmd.set_time_steps(ids, starts[clip])
  cmd._write_reference_state_to_sim(
    ids, cmd.body_pos_w[:, 0].clone(), cmd.body_quat_w[:, 0].clone(),
    cmd.body_lin_vel_w[:, 0].clone(), cmd.body_ang_vel_w[:, 0].clone(),
    cmd.joint_pos.clone(), cmd.joint_vel.clone())
  u.sim.forward()
  cmd.update_relative_body_poses()
  u.obs_buf = u.observation_manager.compute()
  noise = args.eval_noise
  hist = None
  if student is not None:
    hist = History(n, student.obs_dim, student.hist)
    hist.push(teacher.noisy(env.get_observations()["actor"].to(DEV), noise))
  steps_left = (ends[clip] - starts[clip] - 1).clone()
  alive = torch.ones(n, dtype=torch.bool, device=DEV)
  active = torch.ones(n, dtype=torch.bool, device=DEV)
  err_sum = {k: torch.zeros(n, device=DEV) for k in ERR}
  cnt = torch.zeros(n, device=DEV)
  final_h = torch.full((n,), float("nan"), device=DEV)
  anchor = robot.body_names.index("Trunk")
  lag_a = lag_o = None
  with torch.no_grad():
    for _ in range(int(steps_left.max())):
      obs = env.get_observations()
      a_t, goal = teacher.act_goal(obs)
      a = a_t if student is None else student(torch.cat([hist.flat(), goal], -1))
      if args.eval_delay:
        a, lag_a = (lag_a if lag_a is not None else a), a
      nobs, _, dones, _ = env.step(a)
      if hist is not None:
        raw = nobs["actor"].to(DEV)
        if args.eval_delay:
          shown = raw.clone()
          if lag_o is not None:
            shown[:, 6:6 + 2 * env.num_actions] = lag_o[:, 6:6 + 2 * env.num_actions]
          lag_o = raw
          raw = shown
        hist.push(teacher.noisy(raw, noise), dones)
      m = active & alive
      for k in ERR:
        err_sum[k] += torch.where(m, cmd.metrics[k], 0)
      cnt += m.float()
      alive &= ~(active & falls_of(env))
      steps_left -= active.long()
      done_now = active & (steps_left <= 0)
      final_h = torch.where(done_now, (robot.data.body_link_pos_w[:, anchor, 2] - cmd.anchor_pos_w[:, 2]).abs(), final_h)
      active &= ~done_now
  res = {"policy": str(args.student or args.teacher_dir), "mu": args.mu, "noise": noise, "n": n, "clips": {}}
  for c, name in enumerate(cmd.motion.motion_names):
    s = clip == c
    res["clips"][name] = {
      "failed": round(float((~alive[s]).float().mean()), 4),
      "final_trunk_dz": round(float(final_h[s & alive].nanmean()), 4) if (s & alive).any() else None,
      "error_body_pos": round(float((err_sum["error_body_pos"][s] / cnt[s].clamp(min=1)).mean()), 4),
    }
  res["failed"] = round(float((~alive).float().mean()), 4)
  for k in ERR:
    res[k] = round(float((err_sum[k] / cnt.clamp(min=1)).mean()), 4)
  print(json.dumps(res, indent=1), flush=True)
  if args.out:
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=1))


def fall_eval(args):
  """Start every env from a random-fall bank state, motion-matched + aligned to a lying frame; follow
  the matched clip to its end. success = no anchor_pos/ori termination and trunk z > 0.45 m at the end."""
  import fall_starts as fs
  torch.manual_seed(args.seed)
  mu = None if args.mu is None else (args.mu, args.mu)
  env, _ = make_env(motion_files(args.motion_file), args.num_envs, True, mu if mu is not None else args.friction, args.dr == 'wide', args.push)
  teacher = GetupTeacher(env, args.teacher_dir)
  student = load_student(args.student) if args.student else None
  u = env.unwrapped
  cmd = u.command_manager.get_term("motion")
  robot = u.scene["robot"]
  n = u.num_envs
  ids = torch.arange(n, device=DEV)
  env.reset()
  bank = fs.load_bank(args.bank, robot, DEV) if args.bank else fs.gen_bank(env, rounds=args.bank_rounds)
  print(f"[INFO] bank {bank['quat'].shape[0]} states", flush=True)
  env.reset()
  matcher = fs.Matcher(cmd.motion)
  sel = torch.arange(n, device=DEV) % bank["quat"].shape[0]
  frames, cost, _ = fs.place(env, cmd, matcher, bank, ids, sel)
  cat = fs.categorize(bank["quat"][sel])
  u.sim.forward()
  cmd.update_relative_body_poses()
  u.obs_buf = u.observation_manager.compute()
  noise = args.eval_noise
  hist = None
  if student is not None:
    hist = History(n, student.obs_dim, student.hist)
    hist.push(teacher.noisy(env.get_observations()["actor"].to(DEV), noise))
  ends = cmd.motion.motion_ends
  clip = torch.searchsorted(ends, frames, right=True).clamp(max=len(ends) - 1)
  steps_left = (ends[clip] - frames - 1).clone()
  alive = torch.ones(n, dtype=torch.bool, device=DEV)
  active = torch.ones(n, dtype=torch.bool, device=DEV)
  final_z = torch.zeros(n, device=DEV)
  first_fail = torch.full((n,), -1, device=DEV)
  anchor = robot.body_names.index("Trunk")
  lag_a = lag_o = None
  with torch.no_grad():
    for k in range(int(steps_left.max())):
      obs = env.get_observations()
      a_t, goal = teacher.act_goal(obs)
      a = a_t if student is None else student(torch.cat([hist.flat(), goal], -1))
      if args.eval_delay:
        a, lag_a = (lag_a if lag_a is not None else a), a
      nobs, _, dones, _ = env.step(a)
      if hist is not None:
        raw = nobs["actor"].to(DEV)
        if args.eval_delay:
          shown = raw.clone()
          if lag_o is not None:
            shown[:, 6:6 + 2 * env.num_actions] = lag_o[:, 6:6 + 2 * env.num_actions]
          lag_o = raw
          raw = shown
        hist.push(teacher.noisy(raw, noise), dones)
      f = active & alive & falls_of(env)
      first_fail = torch.where(f, k, first_fail)
      alive &= ~f
      steps_left -= active.long()
      done_now = active & (steps_left <= 0)
      final_z = torch.where(done_now, robot.data.body_link_pos_w[:, anchor, 2] - u.scene.env_origins[:, 2], final_z)
      active &= ~done_now
  ok = alive & (final_z > 0.45)
  names = ["prone", "supine", "side"]
  res = {"policy": str(args.student or args.teacher_dir), "mu": args.mu, "noise": noise, "n": n,
         "success": round(float(ok.float().mean()), 4), "by_category": {}, "by_match_cost": {},
         "by_clip": {}}
  for c, nm in enumerate(names):
    s = cat == c
    res["by_category"][nm] = {"n": int(s.sum()), "success": round(float(ok[s].float().mean()), 4) if s.any() else None}
  qs = torch.quantile(cost, torch.tensor([0.25, 0.5, 0.75], device=DEV)).tolist()
  edges = [-1.0] + qs + [float("inf")]
  for i in range(4):
    s = (cost > edges[i]) & (cost <= edges[i + 1])
    res["by_match_cost"][f"q{i + 1} (<= {edges[i + 1]:.2f})"] = round(float(ok[s].float().mean()), 4)
  for c, nm in enumerate(cmd.motion.motion_names):
    s = clip == c
    res["by_clip"][nm[6:8]] = {"n": int(s.sum()), "success": round(float(ok[s].float().mean()), 4) if s.any() else None}
  if "src" in bank:
    src = [bank["src"][i] for i in sel.tolist()]
    res["by_src"] = {}
    for nm in sorted(set(src)):
      s = torch.tensor([x == nm for x in src], device=DEV)
      res["by_src"][nm] = {"n": int(s.sum()), "success": round(float(ok[s].float().mean()), 4)}
  ff = first_fail[first_fail >= 0].float() * 0.02
  res["fail_time_s_p50"] = round(float(ff.median()), 2) if ff.numel() else None
  print(json.dumps(res, indent=1), flush=True)
  if args.out:
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=1))


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--mode", choices=["teacher-test", "train", "eval", "fall-eval"], required=True)
  ap.add_argument("--teacher-dir", type=Path, default=HERE / "checkpoints/bones6_official_55k")
  ap.add_argument("--motion-file", default=BONES6)
  ap.add_argument("--num-envs", type=int, default=4096)
  ap.add_argument("--friction", type=lambda s: tuple(float(v) for v in s.split(",")), default=None,
                  help="foot friction DR range lo,hi (default: env's 0.3,1.2)")
  ap.add_argument("--p-start", type=float, default=0.5)
  ap.add_argument("--steps", type=int, default=1000)
  ap.add_argument("--run-name", default="getup_dagger")
  ap.add_argument("--iters", type=int, default=3000)
  ap.add_argument("--steps-per-iter", type=int, default=24)
  ap.add_argument("--buffer-iters", type=int, default=8)
  ap.add_argument("--updates", type=int, default=16)
  ap.add_argument("--batch", type=int, default=16384)
  ap.add_argument("--hist", type=int, default=10)
  ap.add_argument("--beta-iters", type=int, default=200)
  ap.add_argument("--norm-iters", type=int, default=300)
  ap.add_argument("--lr", type=float, default=5e-4)
  ap.add_argument("--lr-min", type=float, default=5e-5)
  ap.add_argument("--save-every", type=int, default=250)
  ap.add_argument("--no-noise", action="store_true", help="train without proprio noise")
  ap.add_argument("--p-bank", type=float, default=0.0, help="train: fraction of resets from --bank")
  ap.add_argument("--p-randfall", type=float, default=0.0, help="train: fraction of resets from random drops")
  ap.add_argument("--bank-qnoise", type=float, default=0.1, help="train: joint noise on bank states (rad)")
  ap.add_argument("--act-noise", type=float, default=0.0, help="train: gaussian noise on student actions")
  ap.add_argument("--dr", choices=["official", "wide"], default="official")
  ap.add_argument("--push", action="store_true", help="with --dr wide: interval velocity pushes")
  ap.add_argument("--delay-prob", type=float, default=0.0, help="train: P(env runs with a 1-step action delay)")
  ap.add_argument("--obs-delay-prob", type=float, default=0.0, help="train: P(env sees 1-step-old joint pos/vel)")
  ap.add_argument("--imu-bias", action="store_true", help="per-episode gravity (+-0.03) / gyro (+-0.05) obs bias")
  ap.add_argument("--student", type=Path, default=None)
  ap.add_argument("--mu", type=float, default=None, help="eval: fixed foot friction")
  ap.add_argument("--eval-noise", action="store_true", help="eval: proprio noise on")
  ap.add_argument("--eval-delay", action="store_true", help="eval: 1-step action delay + 1-step-old joint obs, all envs")
  ap.add_argument("--out", type=Path, default=None)
  ap.add_argument("--bank-rounds", type=int, default=1)
  ap.add_argument("--bank", type=Path, default=None, help="save-fall start bank (motions/fall_banks/save_falls_4000.npz, made by gk_robot/tools/dump_save_falls.py)")
  ap.add_argument("--seed", type=int, default=0)
  args = ap.parse_args()
  if args.mode == "eval":
    args.num_envs = min(args.num_envs, 600)
  {"teacher-test": teacher_test, "train": train, "eval": evaluate, "fall-eval": fall_eval}[args.mode](args)


if __name__ == "__main__":
  main()
