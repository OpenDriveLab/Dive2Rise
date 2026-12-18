#!/usr/bin/env python3
"""Save-rate grid: every policy plays identical shots aimed at a fixed (y, z) target grid.

Shot targets are pinned per env to the grid ``--ys`` x ``--zs``, ``--reps`` envs per point
(ball start and noise stay random), for each flight-time band (``BANDS`` or ``--bands``).
Each shot is preceded by a ``--idle-s`` wait with the robot held in the ready pose, as on the
real robot. Runs the play cfg of each policy's task: no domain randomisation, no
observation noise; the AMP style reward is removed (not needed to roll out, see
``k1.env_cfg.without_amp``), so no motion data is required. Outputs in ``--out``:

  grid.json / grid.md        save rate and pre-dive step rate per (band, z, y, policy)
  grid_<band>_z<z>.mp4       rows = policies, columns = y points (unless --no-video)

Grid used for the released numbers (5 x 5 points x 8 reps x 3 bands, ~1 min on a GPU):

    MUJOCO_GL=egl python scripts/point_grid_compare.py --out logs/grid --no-video \
      --ys=-1.3,-0.7,0,0.7,1.3 --zs 0.30,0.60,0.90,1.10,1.30 --reps 8 \
      --policy "save_dr:Mjlab-Goalkeeper-SaveDR-K1:checkpoints/save_dr_14500/model_14500.pt" \
      --policy "oneshot2:Mjlab-Goalkeeper-Save-K1:checkpoints/oneshot2_12999/model_12999.pt"

``--policy name:task:path`` takes a checkpoint (``*.pt``) or a run-directory glob under
``logs/rsl_rl/k1_jump_save/`` (its last checkpoint is used).
"""

from __future__ import annotations

import argparse
import glob
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

R = "logs/rsl_rl/k1_jump_save"
BANDS = {"fast_0.65-0.85s": (0.65, 0.85), "slow_0.9-1.1s": (0.9, 1.1), "slow_1.1-1.4s": (1.1, 1.4)}
GRID: dict = {}


def _last(pattern: str) -> str:
  runs = sorted(glob.glob(f"{R}/{pattern}"))
  if not runs:
    raise FileNotFoundError(f"no run directory matches {R}/{pattern}")
  return sorted(glob.glob(f"{runs[-1]}/model_*.pt"), key=lambda p: int(p.split("_")[-1][:-3]))[-1]


def _patch() -> None:
  from k1_goalkeeper_mjlab.mdp import commands as C

  orig = C.JumpSaveCommand._launch
  if getattr(orig, "_grid", False):
    return

  def launch(self, ids, count, origins, start_x, start_y, start_z, target_y, target_z, end_x, flight):
    gy = torch.as_tensor(GRID["y"], device=self.device, dtype=target_y.dtype)
    gz = torch.as_tensor(GRID["z"], device=self.device, dtype=target_z.dtype)
    target_y, target_z = gy[ids], gz[ids]
    left = target_y >= 0.0
    self.side[ids] = torch.where(left, C.SIDE_LEFT, 1 - C.SIDE_LEFT).to(self.side.dtype)
    self.region[ids] = torch.where(left, 0, 1).to(self.region.dtype)
    return orig(self, ids, count, origins, start_x, start_y, start_z, target_y, target_z, end_x, flight)

  launch._grid = True
  C.JumpSaveCommand._launch = launch


def motion_metrics(r: dict, envs) -> dict:
  """Median over shots: max foot rise (m) and mean hand |acc| in the trunk frame (m/s^2),
  launch -> save (pre + action phases)."""

  dt = r["dt"]
  rise, acc = [], []
  for e in envs:
    ph = r["phase"][e]
    idx = np.nonzero((ph == 1) | (ph == 2))[0]
    if idx.size < 4:
      continue
    base = np.nanmin(r["fz"][e, : idx[0]]) if idx[0] > 0 else np.nanmin(r["fz"][e, idx])
    rise.append(float(np.nanmax(r["fz"][e, idx]) - base))
    h = r["hand"][e, idx]
    a = np.diff(h, n=2, axis=0) / dt**2
    acc.append(float(np.nanmean(np.linalg.norm(a, axis=-1))))
  return {"foot_rise_m": float(np.median(rise)) if rise else float("nan"),
          "hand_acc": float(np.median(acc)) if acc else float("nan")}


def run(task: str, ckpt: str, band, args) -> dict:
  import k1_goalkeeper_mjlab  # noqa: F401
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
  from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

  from k1_goalkeeper_mjlab.mdp import entity_access as ea

  dev = args.device
  torch.manual_seed(args.seed)
  np.random.seed(args.seed)
  from k1_goalkeeper_mjlab.k1.env_cfg import without_amp

  cfg = without_amp(load_env_cfg(task, play=True))
  cfg.scene.num_envs = args.envs
  cfg.sim.device = dev
  cfg.seed = args.seed
  cfg.observations["actor"].enable_corruption = False
  cmd = cfg.commands["shot"]
  cmd.tracker_noise_scale = 1.0
  cmd.min_abs_y, cmd.max_abs_y, cmd.lateral_cap = 1.0, 1.35, 1.35
  cmd.height_band, cmd.band_max, cmd.band_step, cmd.band_width = (1.05, 1.20), 1.20, 0.0, 0.15
  cmd.replay_fraction = 0.0
  cmd.curriculum_interval_steps = 10**9
  from k1_goalkeeper_mjlab.mdp.commands import t_star_cap

  cmd.t_star_cap = t_star_cap(cmd)  # the clamp the policy was trained with
  cmd.flight_time_range = tuple(band)
  cmd.flight_fast_frac = 0.0
  cmd.launch_delay_prob = 1.0
  cmd.launch_delay_range_s = (args.idle_s, args.idle_s)
  cmd.launch_hold_robot = True
  cfg.episode_length_s = 10.0
  torch.manual_seed(args.seed)
  env = ManagerBasedRlEnv(cfg, device=dev)
  wrapper = RslRlVecEnvWrapper(env, clip_actions=None)
  runner = MjlabOnPolicyRunner(wrapper, asdict(load_rl_cfg(task)), log_dir=None, device=dev)
  runner.load(ckpt, load_cfg={"actor": True}, strict=True, map_location=dev)
  policy = runner.get_inference_policy(device=dev)
  command = env.command_manager.get_term("shot")
  robot = command.robot
  feet = [ea.body_names(robot).index(n) for n in ("left_foot_link", "right_foot_link")]
  origins = env.scene.env_origins
  ty = (command.target_pos_w - origins)[:, 1].cpu().numpy().copy()
  tz = (command.target_pos_w - origins)[:, 2].cpu().numpy().copy()

  n = args.envs
  alive = np.ones(n, bool)
  success = np.zeros(n, bool)
  qpos, qvel, fz, ph, hand = [], [], [], [], []
  obs = wrapper.get_observations()
  for _ in range(args.steps):
    masks = command.phase_masks(0.45, 15)
    phase = np.zeros(n, np.int8)
    for k, m in enumerate(masks):
      phase[m.cpu().numpy()] = k
    with torch.no_grad():
      act = policy(obs)
    succ_before = command.success_flag.cpu().numpy().copy()
    obs, _, done, _ = wrapper.step(act)
    done = done.cpu().numpy().astype(bool)
    success |= succ_before & alive
    still = alive & ~done
    qpos.append(env.sim.data.qpos.cpu().numpy().copy())
    qvel.append(env.sim.data.qvel.cpu().numpy().copy())
    fz.append(np.where(still[:, None], ea.body_pos_w(robot, feet)[:, :, 2].cpu().numpy(), np.nan))
    ph.append(np.where(still, phase, -1))
    tq, tp = command.anchor_quat_w(), command.anchor_pos_w()
    hb = [ea.quat_apply_inverse(tq, ea.body_pos_w(robot, [h])[:, 0] - tp).cpu().numpy()
          for h in (command.left_hand_id, command.right_hand_id)]
    hand.append(np.where(still[:, None, None], np.stack(hb, 1), np.nan))
    alive &= ~done
    if not alive.any():
      break
  r = {"qpos": np.stack(qpos, 1), "qvel": np.stack(qvel, 1), "fz": np.stack(fz, 1), "phase": np.stack(ph, 1), "hand": np.stack(hand, 1), "ty": ty, "tz": tz,
       "success": success, "model": env.sim.mj_model, "dt": float(env.step_dt)}
  r["steps"] = np.array([_steps(r["fz"][e], r["phase"][e]) for e in range(n)])
  # last in-episode frame per env (later frames are the auto-reset pose)
  r["end"] = np.array([np.nonzero(r["phase"][e] >= 0)[0][-1] for e in range(n)])
  env.close()
  return r


def _steps(fz: np.ndarray, ph: np.ndarray) -> int:
  """Lift -> touchdown events of either foot between launch and both-feet takeoff."""

  L = np.nonzero(ph >= 1)[0]
  if L.size < 5:
    return 0
  l0 = L[0]
  post = np.nonzero(ph == 3)[0]
  act = np.nonzero(ph >= 2)[0]
  end = post[0] if post.size else (act[-1] if act.size else L[-1])
  f = fz[l0:end + 1]
  base = np.nanmin(fz[:l0], axis=0) if l0 > 0 else np.nanmin(f, axis=0)
  up, down = f > base + 0.03, f < base + 0.012
  both = up.all(1)
  takeoff = int(np.argmax(both)) if both.any() else len(f)
  steps = 0
  for k in range(2):
    lifted = False
    for i in range(takeoff):
      if up[i, k]:
        lifted = True
      elif lifted and down[i, k]:
        steps += 1
        lifted = False
  return steps


def render_grid(rows: list[tuple[str, dict]], envs: list[int], out: Path, t0: float, width=360, height=300):
  """Rows = policies, columns = shots."""

  import imageio_ffmpeg
  import mujoco
  from PIL import Image, ImageDraw

  model = rows[0][1]["model"]
  data = mujoco.MjData(model)
  renderer = mujoco.Renderer(model, height=height, width=width)
  cam = mujoco.MjvCamera()
  cam.type = mujoco.mjtCamera.mjCAMERA_FREE
  cam.distance, cam.elevation, cam.azimuth = 3.0, -10.0, 180.0
  dt = rows[0][1]["dt"]
  T = max(int(r["end"][e]) for _, r in rows for e in envs) + int(0.5 / dt)
  from PIL import ImageFont

  try:
    font = ImageFont.truetype("DejaVuSans.ttf", 15 if width >= 320 else 12)
  except OSError:
    font = ImageFont.load_default()
  if not hasattr(font, "size"):
    font.size = 11
  W, H = len(envs) * width, len(rows) * height
  writer = imageio_ffmpeg.write_frames(str(out), (W, H), fps=25, macro_block_size=1)
  writer.send(None)
  look = {}
  for t in range(int(t0 / dt), T, 2):
    canvas = Image.new("RGB", (W, H))
    for ri, (name, r) in enumerate(rows):
      for ci, e in enumerate(envs):
        data.qpos[:] = r["qpos"][e, min(t, int(r["end"][e]))]
        mujoco.mj_forward(model, data)
        if (ri, ci) not in look:
          look[(ri, ci)] = data.qpos[0:3].copy()
        cam.lookat[:] = look[(ri, ci)] + np.array([0.0, 0.0, -0.1])
        renderer.update_scene(data, camera=cam)
        img = Image.fromarray(renderer.render())
        d = ImageDraw.Draw(img)
        res = "SAVE" if r["success"][e] else "MISS"
        d.text((8, 4), f"{name}", fill=(255, 255, 0), font=font)
        d.text((8, 4 + font.size + 4), f"y={r['ty'][e]:+.2f} z={r['tz'][e]:.2f}  t={t * dt - t0:4.2f}s", fill=(255, 255, 255), font=font)
        d.text((8, 4 + 2 * (font.size + 4)), f"{res}  steps={int(r['steps'][e])}", fill=(80, 255, 80) if res == "SAVE" else (255, 80, 80), font=font)
        canvas.paste(img, (ci * width, ri * height))
    writer.send(np.asarray(canvas))
  writer.close()


def main() -> None:
  p = argparse.ArgumentParser()
  p.add_argument("--policy", action="append", required=True, help="name:task:run-glob|ckpt")
  p.add_argument("--out", default="logs/grid")
  p.add_argument("--ys", default="-1.3,-0.9,-0.5,0,0.5,0.9,1.3")
  p.add_argument("--zs", default="0.90,1.05,1.20")
  p.add_argument("--reps", type=int, default=10)
  p.add_argument("--bands", default=None,
                 help="flight bands 'name:lo:hi,...' (default: BANDS)")
  p.add_argument("--steps", type=int, default=230)
  p.add_argument("--idle-s", type=float, default=1.0)
  p.add_argument("--seed", type=int, default=11)
  p.add_argument("--device", default="cuda:0")
  p.add_argument("--no-video", action="store_true")
  args = p.parse_args()
  out = Path(args.out)
  out.mkdir(parents=True, exist_ok=True)
  ys = [float(v) for v in args.ys.split(",")]
  zs = [float(v) for v in args.zs.split(",")]
  # env index = ((zi * len(ys)) + yi) * reps + rep
  pts = [(y, z) for z in zs for y in ys]
  GRID["y"] = np.repeat([y for y, _ in pts], args.reps)
  GRID["z"] = np.repeat([z for _, z in pts], args.reps)
  args.envs = len(GRID["y"])
  _patch()

  pols = []
  for spec in args.policy:
    name, task, pat = spec.split(":", 2)
    pols.append((name, task, pat if pat.endswith(".pt") else _last(pat)))
  report = {"policies": {n: c for n, _, c in pols}, "ys": ys, "zs": zs, "reps": args.reps, "bands": {}}
  bands = BANDS
  if args.bands:
    bands = {b.split(":")[0]: (float(b.split(":")[1]), float(b.split(":")[2])) for b in args.bands.split(",")}
  for bname, band in bands.items():
    res = {name: run(task, ckpt, band, args) for name, task, ckpt in pols}
    for r in res.values():
      assert np.allclose(r["ty"], GRID["y"], atol=1e-4) and np.allclose(r["tz"], GRID["z"], atol=1e-4)
    cells = {}
    for zi, z in enumerate(zs):
      first = [((zi * len(ys)) + yi) * args.reps for yi in range(len(ys))]
      if not args.no_video:
        render_grid(list(res.items()), first, out / f"grid_{bname}_z{z:.2f}.mp4", args.idle_s - 0.4,
                       width=260, height=230)
      for yi, y in enumerate(ys):
        sl = slice(first[yi], first[yi] + args.reps)
        cells[f"z{z:.2f}_y{y:+.1f}"] = {
          n: {"save": float(r["success"][sl].mean()), "step": float((r["steps"][sl] > 0).mean()),
              **motion_metrics(r, range(sl.start, sl.stop))}
          for n, r in res.items()
        }
    report["bands"][bname] = cells
    print(bname, "done", flush=True)
  (out / "grid.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))

  # markdown: per band, per policy a z x y table of save rates (step rate in brackets if > 0)
  lines = []
  for bname, cells in report["bands"].items():
    lines.append(f"## {bname}\n")
    for n, _, _ in pols:
      lines.append(f"**{n}**\n")
      lines.append("| z \\ y | " + " | ".join(f"{y:+.1f}" for y in ys) + " | mean |")
      lines.append("|---" * (len(ys) + 2) + "|")
      for z in zs:
        row, vals = [], []
        for y in ys:
          c = cells[f"z{z:.2f}_y{y:+.1f}"][n]
          vals.append(c["save"])
          row.append(f"{c['save']:.1f}" + (f" ({c['step']:.1f})" if c["step"] > 0 else ""))
        lines.append(f"| {z:.2f} | " + " | ".join(row) + f" | {np.mean(vals):.2f} |")
      lines.append("")
  lines.append("## Summary per flight band: mean save rate over all points / median foot rise m / hand acc m/s^2\n")
  lines.append("| policy | " + " | ".join(report["bands"]) + " |")
  lines.append("|---" * (len(report["bands"]) + 1) + "|")
  for n, _, _ in pols:
    row = []
    for bname, cells in report["bands"].items():
      c = [cells[k][n] for k in cells]
      row.append(f"{np.mean([x['save'] for x in c]):.2f} / {np.nanmedian([x['foot_rise_m'] for x in c]):.2f} / "
                 f"{np.nanmedian([x['hand_acc'] for x in c]):.1f}")
    lines.append(f"| {n} | " + " | ".join(row) + " |")
  lines.append("")
  lines.append("## Per ball height (all bands): save rate / median foot rise m\n")
  lines.append("| policy | " + " | ".join(f"z={z:.2f}" for z in zs) + " |")
  lines.append("|---" * (len(zs) + 1) + "|")
  for n, _, _ in pols:
    row = []
    for z in zs:
      c = [cells[k][n] for cells in report["bands"].values() for k in cells if k.startswith(f"z{z:.2f}_")]
      row.append(f"{np.mean([x['save'] for x in c]):.2f} / {np.nanmedian([x['foot_rise_m'] for x in c]):.2f}")
    lines.append(f"| {n} | " + " | ".join(row) + " |")
  (out / "grid.md").write_text("\n".join(lines))
  print("\n".join(lines))


if __name__ == "__main__":
  main()
