"""Reference rollouts of a DAgger get-up student in the training env, for gk_robot's parity check.

Same path as ``distill_getup.py --mode fall-eval`` (play config, no proprio noise, no delay), but with
the startup DR that the robot program's MuJoCo scene does not have removed (foot friction, base CoM,
encoder bias), and every step dumped:

  qpos / qvel of the robot (root + joints in mjlab joint order), actor obs (72), goal (500),
  student input (1220) and action (22), motion time step, clip, plus the env constants
  (default joint pos, PD gains, action scale, solver options) and per-env success.

Needs the student's PyTorch checkpoint (``student_final.pt`` from ``run_getup_overnight.sh``; only
its ONNX export is shipped, in gk_robot/assets/getup_track.onnx).

  python dump_getup_parity.py --student logs/distill/getup_dagger_wide_v1/student_final.pt \
      --bank motions/fall_banks/save_falls_4000.npz --envs 64 --out logs/distill/parity_wide_v1.npz
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fall_starts as fs  # noqa: E402
from distill_getup import BONES6, DEV, GetupTeacher, History, falls_of, load_student, make_env, motion_files  # noqa: E402


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--student", type=Path, required=True)
  ap.add_argument("--teacher-dir", type=Path, default=HERE / "checkpoints/bones6_official_55k")
  ap.add_argument("--bank", type=Path, default=HERE / "motions/fall_banks/save_falls_4000.npz")
  ap.add_argument("--envs", type=int, default=64)
  ap.add_argument("--seed", type=int, default=0)
  ap.add_argument("--out", type=Path, required=True)
  a = ap.parse_args()
  torch.manual_seed(a.seed)

  import mjlab.tasks.registry as reg
  orig = reg.load_env_cfg

  def load_nominal(task, play=False):
    cfg = orig(task, play=play)
    # the runner needs the DR events to exist (sim_ctx); pin them to the MJB's nominal values
    ev = cfg.events
    ev.pop("push_robot", None)
    ev["foot_friction"].params["ranges"] = (0.8, 0.8)
    ev["base_com"].params["ranges"] = {0: (0.0, 0.0), 1: (0.0, 0.0), 2: (0.0, 0.0)}
    ev["encoder_bias"].params["bias_range"] = (0.0, 0.0)
    return cfg

  import distill_getup
  distill_getup.load_env_cfg = load_nominal
  env, _ = make_env(motion_files(BONES6), a.envs, True)
  teacher = GetupTeacher(env, a.teacher_dir)
  student = load_student(a.student)
  u = env.unwrapped
  cmd = u.command_manager.get_term("motion")
  robot = u.scene["robot"]
  n = u.num_envs
  ids = torch.arange(n, device=DEV)
  env.reset()
  bank = fs.load_bank(a.bank, robot, DEV)
  env.reset()
  matcher = fs.Matcher(cmd.motion)
  sel = torch.randperm(bank["quat"].shape[0], device=DEV)[:n]
  frames, cost, _ = fs.place(env, cmd, matcher, bank, ids, sel)
  u.sim.forward()
  cmd.update_relative_body_poses()
  u.obs_buf = u.observation_manager.compute()

  mm = u.sim.mj_model
  jnames = [mm.joint(j).name for j in range(mm.njnt)]
  rj = [n_.rsplit("/", 1)[-1] for n_ in robot.joint_names]
  jq = np.array([mm.jnt_qposadr[jnames.index(f"robot/{nm}")] for nm in rj])
  jv = np.array([mm.jnt_dofadr[jnames.index(f"robot/{nm}")] for nm in rj])
  fq = mm.jnt_qposadr[[i for i in range(mm.njnt) if mm.jnt_type[i] == 0][0]]
  fv = mm.jnt_dofadr[[i for i in range(mm.njnt) if mm.jnt_type[i] == 0][0]]
  origins = u.scene.env_origins.cpu().numpy()

  def snap():
    qp = u.sim.data.qpos.cpu().numpy()
    qv = u.sim.data.qvel.cpu().numpy()
    return (np.concatenate([qp[:, fq:fq + 3] - origins, qp[:, fq + 3:fq + 7], qp[:, jq]], 1),
            np.concatenate([qv[:, fv:fv + 6], qv[:, jv]], 1))

  hist = History(n, student.obs_dim, student.hist)
  hist.push(env.get_observations()["actor"].to(DEV))
  ends = cmd.motion.motion_ends
  clip = torch.searchsorted(ends, frames, right=True).clamp(max=len(ends) - 1)
  steps_left = (ends[clip] - frames - 1).clone()
  T = int(steps_left.max())
  rec = {k: [] for k in ("qpos", "qvel", "obs", "goal", "x", "action", "time", "valid")}
  alive = torch.ones(n, dtype=torch.bool, device=DEV)
  active = torch.ones(n, dtype=torch.bool, device=DEV)
  final_z = torch.zeros(n, device=DEV)
  anchor = robot.body_names.index("Trunk")
  with torch.no_grad():
    for _ in range(T):
      obs = env.get_observations()
      _, goal = teacher.act_goal(obs)
      x = torch.cat([hist.flat(), goal], -1)
      act = student(x)
      qp, qv = snap()
      rec["qpos"].append(qp)
      rec["qvel"].append(qv)
      rec["obs"].append(obs["actor"].cpu().numpy())
      rec["goal"].append(goal.cpu().numpy())
      rec["x"].append(x.cpu().numpy())
      rec["action"].append(act.cpu().numpy())
      rec["time"].append(cmd.time_steps.cpu().numpy().copy())
      rec["valid"].append((active & alive).cpu().numpy())
      nobs, _, dones, _ = env.step(act)
      hist.push(nobs["actor"].to(DEV), dones)
      f = active & alive & falls_of(env)
      alive &= ~f
      steps_left -= active.long()
      done_now = active & (steps_left <= 0)
      final_z = torch.where(done_now, robot.data.body_link_pos_w[:, anchor, 2] - u.scene.env_origins[:, 2], final_z)
      active &= ~done_now
    qp, qv = snap()
    rec["qpos"].append(qp)
    rec["qvel"].append(qv)
  ok = (alive & (final_z > 0.45)).cpu().numpy()
  act_cfg = u.action_manager.get_term("joint_pos")

  def get(f):
    try:
      v = f()
      return np.asarray(v.cpu().numpy() if torch.is_tensor(v) else v, dtype=np.float32).reshape(-1)[-22:]
    except Exception as e:  # noqa: BLE001
      print("[WARN]", e)
      return np.zeros(0, np.float32)
  out = {k: np.stack(v).astype(np.float32 if k not in ("time", "valid") else (np.int64 if k == "time" else bool))
         for k, v in rec.items()}
  out.update(
    start_frame=frames.cpu().numpy(), start_cost=cost.cpu().numpy(), clip=clip.cpu().numpy(),
    bank_idx=sel.cpu().numpy(), success=ok, final_z=final_z.cpu().numpy(),
    joint_names=np.array(rj), default_joint_pos=robot.data.default_joint_pos[0].cpu().numpy(),
    action_scale=get(lambda: act_cfg._scale[0] if torch.is_tensor(act_cfg._scale) and act_cfg._scale.ndim == 2 else act_cfg._scale),
    action_offset=get(lambda: act_cfg._offset[0] if torch.is_tensor(act_cfg._offset) and act_cfg._offset.ndim == 2 else act_cfg._offset),
    opt_cone=int(mm.opt.cone), opt_impratio=float(mm.opt.impratio), opt_timestep=float(mm.opt.timestep),
    decimation=int(u.cfg.decimation),
    foot_friction=np.array([mm.geom_friction[g] for g in range(mm.ngeom) if "foot_link_collision" in (mm.geom(g).name or "")]),
  )
  a.out.parent.mkdir(parents=True, exist_ok=True)
  np.savez_compressed(a.out, **out)
  print(f"[INFO] wrote {a.out}: T={T}, envs={n}, success {ok.mean():.3f}, cone {mm.opt.cone} impratio {mm.opt.impratio}", flush=True)


if __name__ == "__main__":
  main()
