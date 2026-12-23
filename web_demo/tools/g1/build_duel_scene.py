"""One MuJoCo world for index.html: the goalkeeper training scene (K1 + ball + ground) with the G1 attached.

  ROBONALDO_DIR=... ~/k1web_venv/bin/python tools/g1/build_duel_scene.py      (after build_g1.py)

K1 keeps its ids. The G1 brings its own foot-ground contact pairs (friction 1.0, as in g1_liao.xml) onto the
shared ground; K1's feet keep theirs (0.8). The ball is the goalkeeper's
(G1 - ball contact: RoboNaldo's parameters); the RoboNaldo scene's ball, floor
and 1 t wall are dropped. Step 2 ms (10 per 50 Hz control step; K1 trained at 5 ms).
Writes public/assets/{duel_scene.mjb, duel_meta.json, duel_g1.json}.
"""
import json, os, sys
from pathlib import Path
import mujoco, numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import build_scene as B
RN = Path(os.environ["ROBONALDO_DIR"])  # checkout of OpenDriveLab/RoboNaldo_Deploy
OUT = B.OUT

gk, _ = B.build_goalkeeper()
sp, ref = gk.scene.spec, gk.sim.mj_model
c = mujoco.MjSpec.from_file(str(RN / "g1_description/scene_with_ball.xml"))
pairs = [(p.geomname1, np.array(p.friction), np.array(p.solref), np.array(p.solimp), p.condim) for p in c.pairs if "foot" in p.geomname1]
for p in list(c.pairs): c.delete(p)
for g in list(c.geoms):
  if g.type == mujoco.mjtGeom.mjGEOM_MESH or g.name == "floor": c.delete(g)
for x in list(c.meshes) + list(c.lights): c.delete(x)
for n in ("box", "ball"): c.delete(c.body(n))
sp.attach(c, prefix="g1/", frame=sp.worldbody.add_frame(pos=[9.5, 0, 0]))
for n, fr, sr, si, cd in pairs:
  sp.add_pair(name=f"g1/{n}_ground", geomname1=f"g1/{n}", geomname2="terrain", friction=fr, solref=sr, solimp=si, condim=cd)
# G1 - ball contact as in the RoboNaldo scene (MuJoCo's mixing rule for equal priority: max friction, mean solref /
# solimp). With the goalkeeper ball's own, springier contact the kicks leave at 13.7 instead of ~10.5 m/s.
o = mujoco.MjModel.from_binary_path(str(OUT / "g1_scene.mjb")); ob = o.geom("ball_geom").id
for g in range(o.ngeom):
  n = o.geom(g).name
  if o.geom_contype[g] and n not in ("floor", "ball_geom", "box_geom"):
    mu = np.maximum(o.geom_friction[g], o.geom_friction[ob])
    sp.add_pair(name=f"g1/{n}_ball", geomname1=f"g1/{n}", geomname2="ball/ball_geom", condim=3, friction=[mu[0], mu[0], mu[1], mu[2], mu[2]],
                solref=(o.geom_solref[g] + o.geom_solref[ob]) / 2, solimp=(o.geom_solimp[g] + o.geom_solimp[ob]) / 2)
B.add_goal(sp)
m = sp.compile()
for k in ("integrator", "impratio", "cone", "solver", "tolerance", "ls_tolerance"): setattr(m.opt, k, getattr(ref.opt, k))
m.opt.timestep, m.opt.iterations, m.opt.ls_iterations = 0.002, 100, 50
for i in range(ref.nbody): assert m.body(i).name == ref.body(i).name
for f in ("body_mass", "body_inertia", "dof_armature", "dof_damping", "geom_friction", "geom_solref", "geom_priority", "actuator_gear"):
  a = getattr(ref, f); assert np.allclose(getattr(m, f)[:len(a)], a), f
g1 = mujoco.MjModel.from_binary_path(str(OUT / "g1_scene.mjb"))
for i in range(1, g1.nbody):
  n = g1.body(i).name
  if n not in ("box", "ball"):
    b = m.body("g1/" + n); assert np.allclose(b.mass, g1.body(i).mass) and np.allclose(b.inertia, g1.body(i).inertia), n
for i in range(1, 30):
  a, b = g1.joint(i), m.joint("g1/" + g1.joint(i).name)
  assert np.allclose(a.armature, b.armature) and np.allclose(a.frictionloss, b.frictionloss) and np.allclose(a.range, b.range), a.name
for g in range(ref.ngeom, m.ngeom): m.geom_group[g] = 3
mujoco.mj_saveModel(m, str(OUT / "duel_scene.mjb"))
meta = json.loads((OUT / "meta.json").read_text())
meta.update(timestep=0.002, decimation=10, nq=m.nq, nv=m.nv, nu=m.nu, source=meta["source"] + " + RoboNaldo G1")
(OUT / "duel_meta.json").write_text(json.dumps(meta, indent=1))
G = json.loads((OUT / "g1.json").read_text())
for e in G["visual"]["geoms"]: e["body"] = m.body("g1/" + g1.body(e["body"]).name).id
j = m.joint("g1/floating_base_joint")
names = [m.joint("g1/" + g1.joint(i).name) for i in range(1, 30)]
G.update(q0=int(j.qposadr[0]), v0=int(j.dofadr[0]), u0=int(m.actuator("g1/left_hip_pitch_joint").id), torso_body=m.body("g1/torso_link").id,
         ball_body=meta["ball_body"], ball_qadr=meta["ball_qadr"], ball_vadr=meta["ball_vadr"])
assert [int(x.qposadr[0]) for x in names] == list(range(G["q0"] + 7, G["q0"] + 36))
assert [int(m.actuator_trnid[G["u0"] + i, 0]) for i in range(29)] == [x.id for x in names]
(OUT / "duel_g1.json").write_text(json.dumps(G))
print("DUEL nq", m.nq, "pairs", m.npair, "ntendon", m.ntendon, "MB", (OUT / "duel_scene.mjb").stat().st_size / 1e6, "q0", G["q0"], "u0", G["u0"])
