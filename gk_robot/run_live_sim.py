"""LiDAR-ball save in sim with the robot program: synthetic hand throws (web_demo balllink.syntheticThrow,
aimed into the effective save region) -> BallTrack (release detection + KF, balllink.py) -> program.py
(STAND_PVT wait -> save). Same physics coupling as the page's director (liveBall): the sim ball follows
the KF state until it is within 0.8 m of the trunk, then contact physics decides; the held ball is
mirrored while it is > 1 m in front of the robot. Outcome judged like the page.

Robot pose: --offset dx dy dyaw_deg puts the robot off its home spot; --pose known feeds the true
pose to the program (what the LiDAR markers give), --pose none leaves it assuming home.

  node gk_robot/tools/throws_dump.mjs /tmp/throws20.json 40 20 1
  python -m gk_robot.run_live_sim /tmp/throws20.json [--offset 0.15 -0.1 8 --pose known]
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from .balllink import BallTrack, anchor_track
from .core import EFFECTIVE, OnnxPolicy
from .program import PROGRAM_CFG, STAND_PVT, SaveProgram
from .run_sim import make_judge
from .sim_backend import MujocoBackend

HERE = Path(__file__).resolve().parent
SYNC_DIST, HAND_MIN_X, HAND_STALE = 0.8, 1.0, 0.3


def episode(be, gk, th, *, seed, sigma, offset, pose_mode, wait=3.0, video=None):
  dx, dy, dyaw = offset
  be.reset_stand(np.array(STAND_PVT["pose"]), at=(dx, dy), yaw=math.radians(dyaw))
  prog = SaveProgram(default_pos=be.default_pos, action_scale=be.action_scale, train_kp=be.train_kp,
                     train_kd=be.train_kd, policy=gk, dt=be.dt, seed=seed, noise=True, anchor="robot",
                     z_stand=0.55, cfg=dict(PROGRAM_CFG, wait_s=wait), log=lambda m: None)
  core = prog.core
  core.judge = make_judge(be)
  prog.ball_source = lambda t: be.ball()  # judge only; the policy sees the track's KF
  tr = BallTrack()
  tr.cfg["sigma"] = sigma
  be.command(*prog.cmd)
  t_throw = None
  meas = [(m["t"], m["p"]) for m in th["meas"]]
  mi = 0
  rec = dict(seed=seed, target=th["target"][1:], outcome=None, fired=False)
  pose_set = False
  for k in range(int(20 / be.dt)):
    be.step()
    now = be.time
    raw = be.sensors()
    if pose_mode == "known" and not pose_set and prog.state_t >= 0.5:
      prog.set_start_pose(dx, dy, math.radians(dyaw))  # what the markers / --home report (robot standing still)
      anchor_track(tr, dx)
      pose_set = True
    if t_throw is None and prog.can_shoot():
      t_throw = now + 0.1
    if t_throw is not None:
      while mi < len(meas) and t_throw + meas[mi][0] <= now + 1e-9:
        tr.add(t_throw + meas[mi][0], meas[mi][1])
        mi += 1
      if tr.last_t is not None and now - tr.last_t > tr.cfg["gapReset"] and mi >= len(meas):
        tr.reset()
      for ev in tr.drain_events():
        if ev["type"] == "release" and not rec["fired"] and prog.can_shoot():
          prog.request_shot({"live": tr})
          rec["fired"] = True
          rec["release"] = dict(detect_delay=ev["tDetect"] - (t_throw + th["release"]["t"]), hand_pts=ev["handPts"])
    cmd = prog.tick(raw, now=now)
    be.command(*cmd)
    # physics coupling (director.liveBall)
    trunk = np.array(be.body_pos("Trunk"))
    owned = prog.state != "stand" and core.ext is tr
    consumed = owned and (core.save_done or core.block_flag)
    if tr.phase == "flight" and tr.kf.ready and not consumed:
      mu, _ = tr.kf.peek(now)
      bp, _ = be.ball()
      if np.linalg.norm(mu[:3] - trunk) > SYNC_DIST and np.linalg.norm(np.array(bp) - trunk) > SYNC_DIST:
        be.set_ball(mu[:3].tolist(), mu[3:].tolist())
    elif tr.phase == "search" and not owned:
      p = tr.latest()
      if p and now - p["t"] < HAND_STALE and p["p"][0] > HAND_MIN_X:
        be.set_ball(p["p"])
    if video is not None:
      video(be)
    if core.save_done and rec["outcome"] is None:
      rec["outcome"] = core.outcome
    if rec["fired"] and prog.state in ("damp", "hold") and (core.save_done or prog.state_t > 1.0):
      break
    if t_throw is not None and mi >= len(meas) and now > t_throw + meas[-1][0] + 3 and not rec["fired"]:
      break
  rec["outcome"] = rec["outcome"] or (core.outcome if core.save_done else ("not fired" if not rec["fired"] else "undecided"))
  rec["final"] = prog.state
  return rec


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("throws", type=Path)
  ap.add_argument("--n", type=int, default=None)
  ap.add_argument("--offset", type=float, nargs=3, default=[0.0, 0.0, 0.0], metavar=("DX", "DY", "DYAW_DEG"))
  ap.add_argument("--pose", choices=["known", "none"], default="known")
  ap.add_argument("--out", type=Path, default=None)
  a = ap.parse_args()
  data = json.loads(a.throws.read_text())
  be = MujocoBackend(HERE / "assets")
  gk = OnnxPolicy(HERE / "assets" / "goalkeeper.onnx")
  recs = []
  for i, th in enumerate(data["throws"][: a.n]):
    r = episode(be, gk, th, seed=1000 + i, sigma=data.get("sigma") or 0.03, offset=a.offset, pose_mode=a.pose)
    recs.append(r)
    rl = r.get("release", {})
    print(f"{i:3d} y={r['target'][0]:+.2f} z={r['target'][1]:.2f} -> {r['outcome']:10s} "
          f"detect {rl.get('detect_delay', float('nan')) * 1000:5.0f} ms  hand {rl.get('hand_pts', '-')}", flush=True)
  cnt = {}
  for r in recs:
    cnt[r["outcome"]] = cnt.get(r["outcome"], 0) + 1
  # fair subset for the policy: into the effective save region and not faster than ~training
  ths = data["throws"][: a.n]
  def fair(th):
    y, z = th["target"][1], th["target"][2]
    eff = th.get("in_effective")
    if eff is None:
      eff = bool(np.isfinite(y) and np.isfinite(z) and any(r_["y"][0] <= y <= r_["y"][1] and r_["z"][0] <= z <= r_["z"][1] for r_ in EFFECTIVE))
    fl = th.get("flight")
    return eff and (fl is None or fl >= 0.6)
  sub = {}
  for th, r in zip(ths, recs):
    if fair(th):
      sub[r["outcome"]] = sub.get(r["outcome"], 0) + 1
  dd = [r["release"]["detect_delay"] for r in recs if "release" in r]
  summ = dict(throws=str(a.throws), rate=data["rate"], n=len(recs), offset=a.offset, pose=a.pose, outcomes=cnt,
              effective_and_flight_ge_0_6s=dict(n=sum(sub.values()), outcomes=sub),
              detect_ms_p50=float(np.median(dd) * 1000) if dd else None)
  print(json.dumps(summ))
  if a.out:
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(dict(summary=summ, episodes=recs), indent=1))


if __name__ == "__main__":
  main()
