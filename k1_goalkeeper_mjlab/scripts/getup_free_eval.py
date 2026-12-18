"""Evaluate a reference-free get-up policy (default task ``Mjlab-Getup-K1-Static-NoHands``).

Start modes:
  random  - training-style fallen states (random orientation + random joints, 0.65 m drop);
            each env is classified after settling as prone / supine / side.
  prone   - lying flat face down, ready-pose joints, dropped from 0.25 m.
  supine  - lying flat face up, ready-pose joints, dropped from 0.25 m.

Success = trunk tilt < ~18 deg and trunk height >= target - 3 cm, held to episode end
(last 1 s). Reports success rate, median time to first stand, peak torque/limit ratio.

  python scripts/getup_free_eval.py --checkpoint checkpoints/getup_static_nohands_10248/model_10248.pt \
    --mode random prone supine --static-stats

Use ``--task Mjlab-Getup-K1`` / ``Mjlab-Getup-K1-Slow`` for the earlier stages of the chain.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

import k1_goalkeeper_mjlab  # noqa: F401  (registers tasks)
from k1_goalkeeper_mjlab.getup.env_cfg import TRUNK_HEIGHT
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

TASK = "Mjlab-Getup-K1-Static-NoHands"


def run(mode: str, args) -> dict:
  TASK = args.task
  cfg = load_env_cfg(TASK, play=True)
  cfg.scene.num_envs = args.num_envs
  if args.action_scale is not None:
    cfg.actions["joint_pos"].scale = args.action_scale
  cfg.events.pop("base_com", None)
  if args.foot_friction is not None or args.body_friction is not None:
    import dataclasses
    col = cfg.scene.entities["robot"].collisions[0]
    fr = dict(col.friction)
    if args.foot_friction is not None:
      fr[".*foot_link.*_collision_.*"] = (args.foot_friction, 0.02, 0.01)
    if args.body_friction is not None:
      fr[".*_collision_.*"] = (args.body_friction, 0.02, 0.01)
    cfg.scene.entities["robot"].collisions = (dataclasses.replace(col, friction=fr),) + tuple(
      cfg.scene.entities["robot"].collisions[1:])
  if args.static_stats and not any(getattr(x, "name", "") == "hands_ground" for x in cfg.scene.sensors):
    from mjlab.sensor import ContactMatch, ContactSensorCfg
    cfg.scene.sensors = tuple(cfg.scene.sensors) + (ContactSensorCfg(
      name="hands_ground", primary=ContactMatch(mode="subtree", pattern=r"^(Left_Arm_2|Right_Arm_2)$", entity="robot"),
      secondary=ContactMatch(mode="body", pattern="terrain"), fields=("found",), reduce="netforce", num_slots=1),)
  env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
  agent_cfg = load_rl_cfg(TASK)
  wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
  runner = (load_runner_cls(TASK) or MjlabOnPolicyRunner)(wrapped, asdict(agent_cfg), device=args.device)
  runner.load(str(args.checkpoint), load_cfg={"actor": True}, strict=True, map_location=args.device)
  policy = runner.get_inference_policy(device=args.device)

  torch.manual_seed(args.seed)
  env.reset()
  robot = env.scene["robot"]
  n = env.num_envs
  if mode in ("prone", "supine"):
    ang = (1 if mode == "prone" else -1) * math.pi / 4  # half-angle of +-90 deg pitch
    yaw = torch.rand(n, device=env.device) * 2 * math.pi
    # q = yaw(z) * pitch(y)
    cz, sz = torch.cos(yaw / 2), torch.sin(yaw / 2)
    cy, sy = math.cos(ang), math.sin(ang)
    quat = torch.stack([cz * cy, -sz * sy, cz * sy, sz * cy], dim=-1)
    pos = env.scene.env_origins.clone()
    pos[:, 2] += 0.25
    robot.write_root_link_pose_to_sim(torch.cat([pos, quat], -1))
    robot.write_root_link_velocity_to_sim(torch.zeros(n, 6, device=env.device))
    robot.write_joint_state_to_sim(robot.data.default_joint_pos.clone(),
                                   torch.zeros_like(robot.data.default_joint_pos))
    env.extras["settle_mask"][:] = True
  env.episode_length_buf[:] = 0
  env.sim.forward()

  settle = env.action_manager.get_term("joint_pos")._settle_steps
  steps = int(env.max_episode_length) - 2
  dt = env.step_dt
  ti = robot.body_names.index("Trunk")
  up_log, h_log, tau_log, cls = [], [], [], None
  K = min(args.save_envs, n)
  traj = {"root_pos": [], "root_quat": [], "q": [], "qd": [], "vz": []}
  obs = wrapped.get_observations()
  st = {"margin": [], "hand": [], "arate": [], "slip": []} if args.static_stats else None
  if st is not None:
    from k1_goalkeeper_mjlab.getup.static import _hull
    from mjlab.utils.lab_api.math import quat_apply
    hull, prev, prev_sole = _hull(env), None, None
  for step in range(steps):
    with torch.no_grad():
      act = policy(obs)
    obs, _, _, _ = wrapped.step(act)
    if st is not None:
      st["margin"].append(hull.update().cpu().numpy())
      st["hand"].append((env.scene["hands_ground"].data.found > 0).any(-1).cpu().numpy())
      st["arate"].append(((act - prev) ** 2).sum(-1).cpu().numpy() if prev is not None else np.zeros(n))
      prev = act.clone()
      # foot slip: horizontal motion of the sole centre while that foot touches the floor
      fp = robot.data.body_link_pos_w[:, hull.feet] - env.scene.env_origins[:, None]
      fq = robot.data.body_link_quat_w[:, hull.feet]
      cn = fp[:, :, None] + quat_apply(fq[:, :, None].expand(n, 2, 4, 4).reshape(-1, 4),
                                       hull.local.expand(n, 2, 4, 3).reshape(-1, 3)).reshape(n, 2, 4, 3)
      sole, down = cn.mean(2)[..., :2], cn[..., 2].amin(-1) < 0.015
      if prev_sole is None:
        st["slip"].append(np.zeros((n, 2)))
      else:
        dd = torch.linalg.vector_norm(sole - prev_sole[0], dim=-1) * (down & prev_sole[1])
        st["slip"].append(dd.cpu().numpy())
      prev_sole = (sole, down)
    q = robot.data.body_link_quat_w[:, ti]
    w, x, y, z = q.unbind(-1)
    up = 1 - 2 * (x * x + y * y)                 # trunk z . world z
    fwd_z = 2 * (x * z - w * y)                  # trunk x (chest) . world z
    if step == settle:
      cls = np.where(fwd_z.cpu().numpy() < -0.5, "prone",
                     np.where(fwd_z.cpu().numpy() > 0.5, "supine", "side"))
    up_log.append(up.cpu().numpy())
    h_log.append(robot.data.body_link_pos_w[:, ti, 2].cpu().numpy())
    tau_log.append(robot.data.actuator_force.abs().cpu().numpy())
    traj["root_pos"].append(robot.data.root_link_pos_w[:K].cpu().numpy())
    traj["root_quat"].append(robot.data.root_link_quat_w[:K].cpu().numpy())
    traj["q"].append(robot.data.joint_pos[:K].cpu().numpy())
    traj["qd"].append(robot.data.joint_vel.abs().max(-1).values.cpu().numpy())
    traj["vz"].append(robot.data.root_link_lin_vel_w[:, 2].cpu().numpy())
  up, h = np.stack(up_log), np.stack(h_log)
  stand = (up > 0.95) & (h > TRUNK_HEIGHT - 0.03)
  stand[: settle + 1] = False  # ignore the drop itself
  tail = int(1.0 / dt)
  ok = stand[-tail:].all(0)
  first = np.where(stand.any(0), stand.argmax(0) * dt, np.nan)
  peak_tau = np.stack(tau_log).max(0)  # (n, nu)
  res = {"mode": mode, "n": n, "success": float(ok.mean()),
         "t_stand_median": float(np.nanmedian(first)) if np.isfinite(first).any() else None,
         "t_stand_p90": float(np.nanpercentile(first, 90)) if np.isfinite(first).any() else None,
         "fell_after_standing": float((stand.any(0) & ~ok).mean())}
  if mode == "random":
    res["by_class"] = {c: {"n": int((cls == c).sum()), "success": float(ok[cls == c].mean())}
                       for c in ("prone", "supine", "side") if (cls == c).any()}
  if st is not None:
    mg, hd, ar = (np.stack(st[k]) for k in ("margin", "hand", "arate"))
    post = np.arange(steps)[:, None] > settle
    rise = post & (h >= 0.25) & (h <= 0.50)
    has = rise.any(0)
    rm = np.where(rise, mg, np.nan)
    hold = np.cumsum(stand, 0) > 0
    sl = np.stack(st["slip"]) * post[:, :, None]   # (steps, n, 2) metres per step, after settle
    slip_foot = sl.sum(0)                            # (n, 2)
    slip_ep = slip_foot.sum(-1)
    res["static"] = {
      "rise_s_median": round(float(np.median(rise.sum(0)[has] * dt)), 2),
      "rise_frames_com_in_feet": round(float((mg > 0)[rise].mean()), 3),
      "rise_frames_com_margin_ge3cm": round(float((mg >= 0.03)[rise].mean()), 3),
      "eps_com_in_feet_whole_rise": round(float(((mg > 0) | ~rise).all(0)[has].mean()), 3),
      "eps_com_margin_ge3cm_whole_rise": round(float(((mg >= 0.03) | ~rise).all(0)[has].mean()), 3),
      "min_rise_margin_p5_p50": [round(float(np.percentile(np.nanmin(rm[:, has], 0), q)), 3) for q in (5, 50)],
      "eps_hands_during_rise": round(float((hd & rise).any(0)[has].mean()), 3),
      "rise_frames_hands": round(float(hd[rise].mean()), 3),
      "eps_hands_after_settle": round(float((hd & post).any(0).mean()), 3),
      "action_rate_rising_mean": round(float(ar[post & ~hold].mean()), 4),
      "foot_slip_m_p50_p95": [round(float(np.percentile(slip_ep, q)), 3) for q in (50, 95)],
      "foot_slip_max_one_foot_p95": round(float(np.percentile(slip_foot.max(-1), 95)), 3),
      "action_rate_standing_mean": round(float(ar[post & hold].mean()), 4),
    }
  jn = robot.joint_names
  qd, vz = np.stack(traj["qd"])[settle:], np.stack(traj["vz"])[settle:]
  res["max_joint_speed_p95"] = round(float(np.percentile(qd.max(0), 95)), 1)
  res["max_trunk_vz_up_p95"] = round(float(np.percentile(vz.max(0), 95)), 2)
  if args.traj_dir:
    args.traj_dir.mkdir(parents=True, exist_ok=True)
    np.savez(args.traj_dir / f"{mode}.npz", dt=dt, joint_names=np.array(jn),
             **{k: np.stack(traj[k]) for k in ("root_pos", "root_quat", "q")})
  res["peak_tau_Nm_p95"] = {jn[j]: round(float(np.percentile(peak_tau[:, j], 95)), 1)
                           for j in range(len(jn)) if "Hip" in jn[j] or "Knee" in jn[j] or "Ankle" in jn[j] or "Shoulder" in jn[j]}
  env.close()
  return res


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--checkpoint", type=Path, required=True)
  ap.add_argument("--task", default=TASK)
  ap.add_argument("--action-scale", type=float, default=None, help="override the play action scale")
  ap.add_argument("--mode", nargs="+", default=["random", "prone", "supine"])
  ap.add_argument("--num-envs", type=int, default=256)
  ap.add_argument("--seed", type=int, default=0)
  ap.add_argument("--device", default="cuda:0")
  ap.add_argument("--out", type=Path, default=None)
  ap.add_argument("--traj-dir", type=Path, default=None, help="save root/joint trajectories of the first envs")
  ap.add_argument("--save-envs", type=int, default=4)
  ap.add_argument("--foot-friction", type=float, default=None, help="override sole sliding friction (train 0.8)")
  ap.add_argument("--body-friction", type=float, default=None, help="override non-foot friction (train 0.5)")
  ap.add_argument("--static-stats", action="store_true",
                  help="per-episode COM-in-feet margin / hand contact during the rise, action jitter")
  args = ap.parse_args()
  out = [run(m, args) for m in args.mode]
  for r in out:
    print(json.dumps(r))
  if args.out:
    args.out.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
  main()
