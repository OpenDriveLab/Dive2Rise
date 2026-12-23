"""Build the MuJoCo model + metadata for the web demo from the *training* env.

The goalkeeper env (``Mjlab-Goalkeeper-Save-K1``, play cfg) is built on CPU, and its compiled
``MjModel`` (robot + ball + floor, exactly what the policy was trained in) is saved as MJB.
The web page loads that binary with the official MuJoCo 4.0.1 WASM build, i.e. the same
engine version as the Python bindings that produced it, so the model is bit-identical.

The SuperMimic K1 env is built as well, only to check that it shares the robot model,
actuators, action scale, default pose and solver options with the goalkeeper env (all
three policies then drive one physics model).

  python web_demo/tools/build_scene.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import mujoco
import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "web_demo/public/assets"
sys.path.insert(0, str(REPO / "supermimic_k1"))


def actuator_table(env) -> dict:
  """Per-joint PD + DC-motor parameters, in action order."""
  robot = env.scene["robot"]
  act = env.action_manager.get_term("joint_pos")
  names = list(act.target_names) if hasattr(act, "target_names") else list(robot.joint_names)
  joint_names = list(robot.joint_names)
  assert names == joint_names, (names, joint_names)
  n = len(joint_names)
  kp, kd, eff, sat, vlim = (np.zeros(n) for _ in range(5))
  for a in robot.actuators:
    ids = [int(i) for i in a.target_ids] if hasattr(a, "target_ids") else None
    if ids is None:
      ids = [joint_names.index(t) for t in a._target_names]
    kp[ids] = a.stiffness[0].cpu().numpy()
    kd[ids] = a.damping[0].cpu().numpy()
    eff[ids] = a.force_limit[0].cpu().numpy()
    sat[ids] = a.saturation_effort[0].cpu().numpy()
    vlim[ids] = a.velocity_limit_motor[0].cpu().numpy()
  scale = act._scale
  scale = scale[0].cpu().numpy() if torch.is_tensor(scale) and scale.ndim > 1 else (
    scale.cpu().numpy() if torch.is_tensor(scale) else np.full(n, float(scale)))
  offset = act._offset[0].cpu().numpy()
  return {
    "joint_names": joint_names, "kp": kp.tolist(), "kd": kd.tolist(), "effort": eff.tolist(),
    "saturation": sat.tolist(), "vel_limit": vlim.tolist(), "action_scale": scale.tolist(),
    "default_joint_pos": offset.tolist(),
  }


def add_goal(spec) -> None:
  """The goal frame as static capsules, last body of the world (all other ids stay). Same pipes as FRAME in
  public/js/net.js, from GOAL in public/js/field.js. The net is not a geom: net.js handles it."""
  src = re.search(r"GOAL = \{(.*?)\}", (REPO / "web_demo/public/js/field.js").read_text(encoding="utf8")).group(1)
  g = {k: float(v) for k, v in re.findall(r"(\w+): (-?[\d.]+)", src)}
  x, hw, h, r = g["x"], g["halfWidth"], g["height"], g["tube"]
  back = x - g["depth"]
  pipes = {"bar": ([x, -hw, h], [x, hw, h], r), "back": ([back, -hw, r], [back, hw, r], r)}
  for n, s in (("right", -hw), ("left", hw)):
    pipes[f"post_{n}"] = ([x, s, 0], [x, s, h], r)
    pipes[f"ground_{n}"] = ([x, s, r], [back, s, r], r)
    pipes[f"stay_{n}"] = ([x, s, h], [back, s, r], 0.8 * r)
  body = spec.worldbody.add_body(name="goal")
  for n, (a, b, rad) in pipes.items():
    body.add_geom(name=f"goal/{n}", type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[*a, *b], size=[rad, 0, 0],
                  contype=1, conaffinity=1, group=3)


def with_goal(gk) -> mujoco.MjModel:
  """The goalkeeper env's model plus the goal frame; everything else must come out unchanged."""
  ref, spec = gk.sim.mj_model, gk.scene.spec
  add_goal(spec)
  m = spec.compile()
  for k in opt_dict(ref):
    setattr(m.opt, k, getattr(ref.opt, k))
  for f in ("body_mass", "body_inertia", "body_pos", "dof_armature", "dof_damping", "dof_frictionloss", "jnt_range", "geom_type",
            "geom_size", "geom_pos", "geom_friction", "geom_solref", "geom_solimp", "geom_priority", "geom_contype",
            "geom_conaffinity", "geom_condim", "geom_group", "geom_rgba", "actuator_gear", "qpos0"):
    a = getattr(ref, f)
    assert np.allclose(getattr(m, f)[:len(a)], a), f
  return m


def build_goalkeeper():
  import k1_goalkeeper_mjlab.k1  # noqa: F401  (registers the tasks)
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.tasks.registry import load_env_cfg

  cfg = load_env_cfg("Mjlab-Goalkeeper-Save-K1", play=True)
  cfg.scene.num_envs = 1
  env = ManagerBasedRlEnv(cfg, device="cpu")
  return env, cfg


def build_supermimic():
  import k1_task  # noqa: F401
  from mjlab.tasks.registry import load_env_cfg
  from supermimic.scripts.train_utils import create_env

  cfg = load_env_cfg("SuperMimic-GenCoord-K1", play=True)
  cfg.commands["motion"].motion_file = k1_task.DEFAULT_MOTION
  env = create_env(cfg, 1, "cpu")
  return env.unwrapped, cfg


def opt_dict(m: mujoco.MjModel) -> dict:
  o = m.opt
  return {k: (np.asarray(getattr(o, k)).tolist()) for k in (
    "timestep", "integrator", "impratio", "cone", "solver", "iterations", "tolerance",
    "ls_iterations", "ls_tolerance", "gravity", "jacobian", "noslip_iterations",
    "disableflags", "enableflags")}


def main() -> None:
  OUT.mkdir(parents=True, exist_ok=True)
  gk, gk_cfg = build_goalkeeper()
  m: mujoco.MjModel = gk.sim.mj_model
  robot = gk.scene["robot"]
  ball = gk.scene["ball"]

  def jadr(name):
    return int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)]), \
      int(m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)])

  jnames = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(m.njnt)]
  bnames = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in range(m.nbody)]
  anames = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, a) for a in range(m.nu)]
  print("joints:", jnames)
  print("bodies:", bnames)
  print("actuators:", anames)

  tab = actuator_table(gk)
  pref = "robot/"
  root_joint = next(j for j in jnames if j and j.startswith(pref) and
                    m.jnt_type[jnames.index(j)] == mujoco.mjtJoint.mjJNT_FREE)
  ball_joint = next(j for j in jnames if j and j.startswith("ball/"))
  qadr, vadr = [], []
  for jn in tab["joint_names"]:
    a, d = jadr(pref + jn)
    qadr.append(a)
    vadr.append(d)
  act_ids = []
  for jn in tab["joint_names"]:
    cand = [i for i, an in enumerate(anames) if an and an.endswith(jn)]
    assert len(cand) == 1, (jn, cand)
    act_ids.append(cand[0])
  body_id = {b.split("/", 1)[1]: i for i, b in enumerate(bnames) if b and b.startswith(pref)}
  root_body = int(m.jnt_bodyid[jnames.index(root_joint)])

  # Actuator sanity: motors with gear 1 (torque written to ctrl), as mjlab's ideal PD.
  for i in act_ids:
    assert m.actuator_trntype[i] == mujoco.mjtTrn.mjTRN_JOINT
    assert abs(m.actuator_gear[i, 0] - 1.0) < 1e-9, m.actuator_gear[i]
    assert m.actuator_gaintype[i] == mujoco.mjtGain.mjGAIN_FIXED and m.actuator_biastype[i] == 0, (
      "expected a plain motor actuator", m.actuator_gaintype[i], m.actuator_biastype[i])

  init = gk_cfg.scene.entities["robot"].init_state
  meta = {
    "source": "Mjlab-Goalkeeper-Save-K1 play cfg (mjlab_research 1.6, mujoco %s)" % mujoco.__version__,
    "timestep": float(m.opt.timestep), "decimation": int(gk_cfg.decimation),
    "nq": int(m.nq), "nv": int(m.nv), "nu": int(m.nu),
    "root_qadr": jadr(root_joint)[0], "root_vadr": jadr(root_joint)[1], "root_body": root_body,
    "ball_qadr": jadr(ball_joint)[0], "ball_vadr": jadr(ball_joint)[1],
    "ball_body": bnames.index("ball/ball"),
    "joint_qadr": qadr, "joint_vadr": vadr, "actuator_ids": act_ids,
    "body_ids": body_id,
    "init_root_pos": list(init.pos),
    "actuator_ctrlrange": m.actuator_ctrlrange[act_ids].tolist(),
    "actuator_ctrllimited": m.actuator_ctrllimited[act_ids].tolist(),
    "soft_joint_pos_limits": robot.data.soft_joint_pos_limits[0].cpu().numpy().tolist(),
    **tab,
  }
  # The goalkeeper policy's ready pose must be the default offset.
  from k1_goalkeeper_mjlab.k1.constants import READY_JOINT_POS
  ready = np.array([READY_JOINT_POS[j] for j in tab["joint_names"]])
  assert np.allclose(ready, tab["default_joint_pos"]), (ready, tab["default_joint_pos"])

  mujoco.mj_saveModel(with_goal(gk), str(OUT / "k1_scene.mjb"))
  (OUT / "meta.json").write_text(json.dumps(meta, indent=1))
  print("model opt:", opt_dict(m))
  print("wrote", OUT / "k1_scene.mjb", (OUT / "k1_scene.mjb").stat().st_size, "bytes")

  # ---- consistency with the SuperMimic env
  sm, _ = build_supermimic()
  ms: mujoco.MjModel = sm.sim.mj_model
  tab_s = actuator_table(sm)
  for k in tab:
    a, b = np.asarray(tab[k]), np.asarray(tab_s[k])
    same = (a == b).all() if a.dtype.kind in "US" else np.allclose(a, b)
    print(f"[check] {k:18s} same={bool(same)}")
  oa, ob = opt_dict(m), opt_dict(ms)
  for k in oa:
    if oa[k] != ob[k]:
      print(f"[check] opt.{k}: goalkeeper={oa[k]} supermimic={ob[k]}")
  # Robot geoms: friction / condim / solref / solimp must match.
  def geom_table(model):
    out = {}
    for g in range(model.ngeom):
      nm = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or f"#{g}"
      out[nm] = (tuple(np.round(model.geom_friction[g], 6)), int(model.geom_condim[g]),
                 tuple(np.round(model.geom_solref[g], 6)), tuple(np.round(model.geom_solimp[g], 6)),
                 int(model.geom_contype[g]), int(model.geom_conaffinity[g]), int(model.geom_priority[g]))
    return out
  ga, gb = geom_table(m), geom_table(ms)
  diff = [(k, ga[k], gb.get(k)) for k in ga if k in gb and ga[k] != gb[k]]
  print(f"[check] geoms in both: {len(set(ga) & set(gb))}, differing: {len(diff)}")
  for d in diff[:20]:
    print("   ", d)
  print("[check] goalkeeper-only geoms:", sorted(set(ga) - set(gb))[:10])
  print("[check] supermimic-only geoms:", sorted(set(gb) - set(ga))[:10])
  def body_inertia(model, prefix="robot/"):
    out = {}
    for b in range(model.nbody):
      nm = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b)
      if nm and nm.startswith(prefix):
        out[nm] = (round(float(model.body_mass[b]), 6), tuple(np.round(model.body_inertia[b], 8)))
    return out
  ia, ib = body_inertia(m), body_inertia(ms)
  print("[check] body mass/inertia equal:", ia == ib)
  print("[check] dof armature equal:", np.allclose(m.dof_armature[6:6 + len(qadr)], ms.dof_armature[6:6 + len(qadr)]),
        "damping equal:", np.allclose(m.dof_damping[6:6 + len(qadr)], ms.dof_damping[6:6 + len(qadr)]),
        "frictionloss equal:", np.allclose(m.dof_frictionloss[6:6 + len(qadr)], ms.dof_frictionloss[6:6 + len(qadr)]))


if __name__ == "__main__":
  main()
