"""G1 alone, official RoboNaldo FreeKick class + official MJCF, headless copy of deploy_mujoco.py's loop.
Reference for the JS port and the source of the ball-speed / aim statistics."""
import contextlib, io, os, sys
from pathlib import Path
import numpy as np, mujoco

RN = Path(os.environ["ROBONALDO_DIR"])  # checkout of OpenDriveLab/RoboNaldo_Deploy
sys.path.insert(0, str(RN))
TAU = np.array([88,139,88,139,50,50]*2+[88,50,50]+[25,25,25,25,25,5,5]*2, float)

def rot(q):
  R = np.zeros(9); mujoco.mju_quat2Mat(R, np.asarray(q, float)); return R.reshape(3, 3)

class Kick:
  def __init__(self, model=None):
    from common.ctrlcomp import StateAndCmd, PolicyOutput
    from policy.robonaldo.FreeKick import FreeKick, MUJOCO_TO_ISAAC
    self.m = model or mujoco.MjModel.from_xml_path(str(RN / "g1_description/scene_with_ball.xml"))
    self.m.opt.timestep = 0.002
    self.d = mujoco.MjData(self.m)
    self.sc, self.po = StateAndCmd(29), PolicyOutput(29)
    cwd = os.getcwd()
    with contextlib.redirect_stdout(io.StringIO()):
      self.pol = FreeKick(self.sc, self.po)
    os.chdir(cwd)
    self.q0 = self.pol.motion_joint_pos[0][MUJOCO_TO_ISAAC]
    self.torso = self.m.body("torso_link").id
    self.ball = self.m.body("ball").id
    self.bq = self.m.jnt_qposadr[self.m.body_jntadr[self.ball]]
    self.bv = self.m.jnt_dofadr[self.m.body_jntadr[self.ball]]

  def sense(self, ball=True):
    d, s = self.d, self.sc
    s.q = d.qpos[7:36].copy(); s.dq = d.qvel[6:35].copy()
    s.root_ang_vel_b = d.qvel[3:6].astype(np.float32)
    s.torso_pos_w = d.xpos[self.torso].astype(np.float32); s.torso_quat_w = d.xquat[self.torso].astype(np.float32)
    s.pelvis_pos_w = d.qpos[:3].astype(np.float32); s.pelvis_quat_w = d.qpos[3:7].astype(np.float32)
    if ball: s.ball_pos_w = d.xpos[self.ball].astype(np.float32)

  def reset(self, ball, ballv=(0, 0, 0), target=(5, 0, .115), yaw=0.0, z=None):
    m, d = self.m, self.d
    mujoco.mj_resetData(m, d)
    d.qpos[:3] = [0, 0, z or float(self.pol.motion_body_pos[0, 0, 2])]
    q = self.pol.motion_body_quat[0, 0].astype(float)
    y0 = np.arctan2(2*(q[0]*q[3]+q[1]*q[2]), 1-2*(q[2]**2+q[3]**2)); a = (yaw-y0)/2
    r = np.zeros(4); mujoco.mju_mulQuat(r, np.array([np.cos(a), 0, 0, np.sin(a)]), q)
    d.qpos[3:7] = r; d.qpos[7:36] = self.q0
    d.qpos[self.bq:self.bq+3] = ball; d.qvel[self.bv:self.bv+3] = ballv
    mujoco.mj_forward(m, d)
    self.pol.target_pos_w = np.array(target, np.float32)
    self.sense()
    with contextlib.redirect_stdout(io.StringIO()): self.pol.enter()
    self.n = 0

  def step(self, hook=None):
    """policy, then 10 physics steps"""
    self.sense(self.n % 5 == 0)
    with contextlib.redirect_stdout(io.StringIO()): self.pol.run()
    p, d = self.po, self.d
    for _ in range(10):
      d.ctrl[:] = np.clip((p.actions-d.qpos[7:36])*p.kps - d.qvel[6:35]*p.kds, -TAU, TAU)
      mujoco.mj_step(self.m, d)
      if hook: hook()
    self.n += 1

  def bpos(self): return self.d.qpos[self.bq:self.bq+3].copy()
  def bvel(self): return self.d.qvel[self.bv:self.bv+3].copy()

def rollout(k, planes=(3, 4, 5, 6, 7, 8), tmax=13.0, **kw):
  k.reset(**kw)
  out = dict(kick_t=None, fell=None, cross={})
  prev = k.bpos(); tpeak = 0
  for i in range(int(tmax/0.02)):
    k.step()
    p, v = k.bpos(), k.bvel(); s = np.linalg.norm(v); t = (i+1)*.02
    if s > 4.0 and v[0] > 2 and out["kick_t"] is None:
      out.update(kick_t=t, kick_pos=p.round(3).tolist(), kick_root=k.d.qpos[:3].round(2).tolist())
    if out["kick_t"] and t-out["kick_t"] <= .1 and s > tpeak: tpeak = s; out["v"] = v.round(2).tolist(); out["speed"] = round(s, 2)
    for X in planes:
      if prev[0] < X <= p[0]:
        a = (X-prev[0])/(p[0]-prev[0]); c = prev+a*(p-prev)
        out["cross"].setdefault(X, [round(float(c[1]), 2), round(float(c[2]), 2), round(t-(out["kick_t"] or t), 2)])
    prev = p
    if k.d.qpos[2] < .45 and out["fell"] is None: out["fell"] = t
    if out["fell"] and out["kick_t"] is None: break
    if out["kick_t"] and t > out["kick_t"]+3: break
  out["root_end"] = k.d.qpos[:3].round(2).tolist(); out["t_end"] = t
  return out
