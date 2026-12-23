"""Export the RoboNaldo G1 free-kick policy for the page (index.html).

  ROBONALDO_DIR=<checkout of OpenDriveLab/RoboNaldo_Deploy @ f60f244> ~/k1web_venv/bin/python -I tools/g1/build_g1.py

public/assets/: g1_scene.mjb (official g1_liao.xml + ball scene without the visual meshes, 2 ms), g1_visual.bin (those meshes), g1_kick.onnx (unchanged copy),
g1.json (freekick.yaml in MuJoCo joint order + reference motion), and test/g1_ref.json
(states / observations / actions of the official FreeKick class, for test/g1_parity.mjs).
"""
import json, os, shutil, sys
from pathlib import Path
import mujoco, numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from g1_kick_ref import Kick, RN, TAU
from policy.robonaldo import FreeKick as FK

OUT = HERE.parents[1] / "public/assets"
k = Kick(); m, p = k.m, k.pol
names = [m.joint(i).name for i in range(m.njnt)]
assert [n for n in names[1:30]] == [FK.ISAAC_JOINT_NAMES[i] for i in FK.MUJOCO_TO_ISAAC], names
assert m.jnt_qposadr[1] == 7 and m.nu == 29 and "ball_free" in names
# physics model = the official one minus the visual meshes (massless, non-colliding: every body has an
# explicit inertial); the meshes go to g1_visual.bin for three.js
sp = mujoco.MjSpec.from_file(str(RN / "g1_description/scene_with_ball.xml"))
for g in list(sp.geoms):
  if g.type == mujoco.mjtGeom.mjGEOM_MESH: sp.delete(g)
for a in list(sp.meshes): sp.delete(a)
mp = sp.compile(); mp.opt.timestep = 0.002
assert (mp.nq, mp.nbody, mp.nu, mp.npair) == (m.nq, m.nbody, m.nu, m.npair)
for f in ("body_mass", "body_inertia", "body_pos", "body_quat", "dof_armature", "dof_damping", "dof_frictionloss", "jnt_range", "pair_friction", "pair_solref"):
  assert np.array_equal(getattr(mp, f), getattr(m, f)), f
mujoco.mj_saveModel(mp, str(OUT / "g1_scene.mjb"))
blob, meshes, geoms, seen = b"", [], [], {}
for g in range(m.ngeom):
  if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH: continue
  i = int(m.geom_dataid[g])
  if i not in seen:
    va, vn, fa, fn = (int(x[i]) for x in (m.mesh_vertadr, m.mesh_vertnum, m.mesh_faceadr, m.mesh_facenum))
    seen[i] = len(meshes)
    v, f = m.mesh_vert[va:va+vn].astype("<f4").tobytes(), m.mesh_face[fa:fa+fn].astype("<u4").tobytes()
    meshes.append(dict(v=len(blob), nv=vn, f=len(blob) + len(v), nf=fn)); blob += v + f
  key = (seen[i], int(m.geom_bodyid[g]))
  mat = int(m.geom_matid[g]); rgba = m.mat_rgba[mat] if mat >= 0 else m.geom_rgba[g]
  e = dict(mesh=key[0], body=key[1], pos=m.geom_pos[g].tolist(), quat=m.geom_quat[g].tolist(), rgb=rgba[:3].round(3).tolist())
  if e not in geoms and not any((x["mesh"], x["body"]) == key for x in geoms): geoms.append(e)
(OUT / "g1_visual.bin").write_bytes(blob)
shutil.copy(RN / "policy/robonaldo/model/policy-obs-aic.onnx", OUT / "g1_kick.onnx")
r = lambda a: np.asarray(a, float).round(6).tolist()
A = FK.NPZ_ANCHOR_IDX
(OUT / "g1.json").write_text(json.dumps(dict(
  source="OpenDriveLab/RoboNaldo_Deploy f60f24459aaabc3aea9187a2b13f8923049b629c policy/robonaldo",
  kps=r(p.kps), kds=r(p.kds), tau=r(TAU), default_q=r(p.default_q_mj), action_scale=r(p.action_scale_mj),
  clip_lo=r(p.action_clip_lo_il), clip_hi=r(p.action_clip_hi_il), mj_to_isaac=FK.MUJOCO_TO_ISAAC.tolist(),
  visual=dict(meshes=meshes, geoms=geoms),
  warmup=p.WARMUP_STEPS, decimation=10, ball_every=5,
  torso_body=int(k.torso), ball_body=int(k.ball), ball_qadr=int(k.bq), ball_vadr=int(k.bv),
  motion=dict(joint_pos=r(p.motion_joint_pos), joint_vel=r(p.motion_joint_vel),
              root_pos=r(p.motion_body_pos[:, 0]), root_quat=r(p.motion_body_quat[:, 0]),
              anchor_pos=r(p.motion_body_pos[:, A]), anchor_quat=r(p.motion_body_quat[:, A])))))
# parity reference: two kicks of the official class
ref = []
orig = p._build_obs
for kw in (dict(ball=[1.45, -.2, .115], target=[6, 0, 1.6]), dict(ball=[1.3, .1, .115], target=[5, .8, 1.0])):
  rows = []
  def spy():
    o = orig(); rows.append(dict(qpos=k.d.qpos.tolist(), qvel=k.d.qvel.tolist(), xpos=k.d.xpos.ravel().tolist(), xquat=k.d.xquat.ravel().tolist(), obs=o.astype(float).tolist())); return o
  p._build_obs = spy
  k.reset(**kw); q0 = k.d.qpos.tolist(); rel = None
  for i in range(330):
    k.step()
    if len(rows): rows[-1].setdefault("target_q", k.po.actions.astype(float).tolist())
    if rel is None and k.bvel()[0] > 3 and k.bpos()[0] - k.d.qpos[0] > .9: rel = dict(n=k.n, p=k.bpos().tolist(), v=k.bvel().tolist())
  ref.append(dict(**kw, q0=q0, rows=rows, release=rel))
(HERE.parents[1] / "test/g1_ref.json").write_text(json.dumps(ref))
print("mjb %.2f MB, visual %.1f MB (%d meshes), release %s" % ((OUT / "g1_scene.mjb").stat().st_size / 1e6, len(blob) / 1e6, len(meshes), [x["release"] for x in ref]))
