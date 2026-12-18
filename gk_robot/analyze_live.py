"""Latency + prediction error of a LiDAR-ball run (run.py --ball live, shadow or live).

  python -m gk_robot.analyze_live gk_robot/logs/real/real_live_shadow [--png out.png]

Latency per ball measurement (ms):
  ag     LiDAR PC: point cloud callback (wall) - LiDAR capture stamp. Only meaningful if the LiDAR clock is
         synced to the LiDAR PC (else reported as 'not synced'); includes scan time + driver + ROS transport.
  pr     LiDAR PC: processing in the ball node (callback -> UDP send).
  net    LiDAR PC send -> robot receive (one way, clock offset from the udp_echo probe; RTT/2 sanity).
  queue  robot receive -> consumed by the 50 Hz control loop.
Throws: the measurements are re-run through balllink.BallTrack (deterministic, = what the robot did):
release detection delay (first free-flight point -> detected), and the KF save-plane intercept the
program used at every control step vs. the 'measured' crossing (ballistic fit of all free-flight points
of that throw before the plane), as a function of time to the plane.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .balllink import BALL_CFG, BallTrack, fit_ballistic, intercept_of


def pct(v, ps=(50, 90, 100)):
  v = np.asarray([x for x in v if x is not None and np.isfinite(x)], float)
  return {f"p{p}" if p < 100 else "max": round(float(np.percentile(v, p)), 2) for p in ps} if len(v) else None


def crossing(pts, catch_x=BALL_CFG["catchX"], g=9.81):
  """Ballistic fit of free-flight points (t, p) -> (t, y, z) at x = catch_x (extrapolated if needed)."""
  pts = [q for q in pts if q[1][0] > catch_x - 0.3]
  if len(pts) < 3:
    return None
  t0 = pts[0][0]
  f = fit_ballistic(pts, t0, BALL_CFG["sigma"], g)
  mu = f["mu"]
  if not mu[3] < -0.1:
    return None
  tau = (catch_x - mu[0]) / mu[3]
  return dict(t=t0 + tau, y=float(mu[1] + mu[4] * tau), z=float(mu[2] + mu[5] * tau - 0.5 * g * tau * tau),
              n=len(pts), extrapolated=bool(pts[-1][1][0] > catch_x + 0.3), chi2_dof=f["chi2"] / max(f["dof"], 1))


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("log", type=Path)
  ap.add_argument("--png", type=Path, default=None)
  a = ap.parse_args()
  meta = json.loads(a.log.with_suffix(".json").read_text())
  d = dict(np.load(a.log.with_suffix(".npz")))
  M = meta.get("live_meas") or []
  out = dict(log=str(a.log), mode=meta.get("mode"), status=meta.get("status"), n_meas=len(M), link=meta.get("live_link"))
  if not M:
    print(json.dumps(out, indent=1))
    print("no ball measurements in this log")
    return

  # ---------------- latency
  ck = (meta.get("clock") or {}).get("start")
  off = ck["offset"] if ck and "offset" in ck else None
  ag = [m.get("ag") for m in M]
  synced = bool(ag and ag[0] is not None and np.nanmedian([x for x in ag if x is not None]) < 2000)
  net = [(m["rw"] - (m["tw"] - off)) * 1e3 if off is not None and m.get("tw") is not None else None for m in M]
  queue = [(m["cm"] - m["rm"]) * 1e3 for m in M if m.get("rm") is not None]
  tl = np.array([m["tl"] for m in M if m.get("tl") is not None])
  dt = np.diff(tl) if len(tl) > 1 else np.array([])
  rate = 1.0 / np.median(dt[(dt > 0) & (dt < 0.2)]) if len(dt) and np.any((dt > 0) & (dt < 0.2)) else None
  total = [((x or 0) + (n or 0) + q) for x, n, q in zip([m.get("pr") for m in M], net, queue)]
  out["latency_ms"] = dict(
    lidar_rate_hz=round(float(rate), 1) if rate else None,
    age_lidar_pc=pct(ag) if synced else "LiDAR clock not synced to the LiDAR PC (scan + driver delay unknown)",
    proc_lidar_pc=pct([m.get("pr") for m in M]),
    net_lidar_pc_to_robot=pct(net) if off is not None else "no clock probe (udp_echo.py on the LiDAR PC?)",
    queue_robot=pct(queue),
    sum_proc_net_queue=pct(total),
    clock_probe=ck, clock_probe_end=(meta.get("clock") or {}).get("end"),
  )

  # ---------------- throws: replay the track (deterministic = what the robot computed)
  tr = BallTrack()
  tr.cfg["sigma"] = meta["args"].get("ball_sigma", 0.03)
  throws = []
  cur = None
  for m in M:
    if tr.last_t is not None and m["t"] - tr.last_t > tr.cfg["gapReset"]:
      tr.reset()
    tr.add(m["t"], m["p"])
    for ev in tr.drain_events():
      if ev["type"] == "release":
        cur = dict(release=ev, track_id=tr.track_id, ics=[])
        throws.append(cur)
    if cur is not None and tr.track_id == cur["track_id"] and tr.phase == "flight" and tr.kf.ready:
      ic = intercept_of(tr.kf.mu, tr.kf.P)
      if ic and ic["t"] > 0:
        cur["ics"].append((m["t"], ic["plane"][1], ic["plane"][2]))
  mono = d.get("mono")
  shots = meta.get("shots") or ([dict(fire_tick=meta["fire_tick"], end_tick=meta.get("end_tick"))] if meta.get("fire_tick") is not None else [])
  rows = []
  for k, th in enumerate(throws):
    ev = th["release"]
    pts = [(m["t"], m["p"]) for m in M if ev["t"] - 1e-9 <= m["t"] <= ev["t"] + 2.5]
    flight = []
    for t, p in pts:
      if flight and t - flight[-1][0] > 0.3:
        break
      flight.append((t, p))
      if p[0] < BALL_CFG["catchX"] - 0.3:
        break
    cr = crossing(flight)
    r = dict(throw=k, detect_ms=round((ev["tDetect"] - ev["t"]) * 1e3, 1), hand_pts=ev["handPts"],
             v_release=[round(v, 2) for v in ev["v"]], crossing=cr, fired=False)
    if cr is not None and th["ics"]:
      ics = np.array(th["ics"])
      tt = cr["t"] - ics[:, 0]
      e = np.hypot(ics[:, 1] - cr["y"], ics[:, 2] - cr["z"]) * 100
      r["track_err_cm"] = {"at_release": round(float(e[0]), 1), "time_to_plane_at_release_s": round(float(tt[0]), 3),
                           **{f"at_{s_}s_before": round(float(e[np.argmin(np.abs(tt - s_))]), 1) for s_ in (0.4, 0.2, 0.1) if tt.max() >= s_}}
      r["_curve"] = (tt, e)
    # the program's own intercept, if this throw fired a shot
    if cr is not None and mono is not None and "kf_plane" in d:
      for sh in shots:
        f0 = sh.get("fire_tick")
        if f0 is None or not (abs(mono[f0] - ev["tDetect"]) < 0.1):
          continue
        f1 = sh.get("end_tick") or len(mono) - 1
        idx = np.arange(f0, f1 + 1)
        idx = idx[(d["kf_ready"][idx] > 0.5) & (mono[idx] <= cr["t"])]
        if len(idx):
          tt = cr["t"] - mono[idx]
          e = np.hypot(d["kf_plane"][idx, 1] - cr["y"], d["kf_plane"][idx, 2] - cr["z"]) * 100
          r["fired"] = True
          r["program_err_cm"] = {"at_fire": round(float(e[0]), 1), "time_to_plane_at_fire_s": round(float(tt[0]), 3),
                                 **{f"at_{s_}s_before": round(float(e[np.argmin(np.abs(tt - s_))]), 1) for s_ in (0.4, 0.2, 0.1) if tt.max() >= s_}}
    rows.append(r)
  out["throws"] = [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows]

  def agg(key, sub):
    return pct([r[key][sub] for r in rows if key in r and sub in r[key]])
  out["summary"] = dict(
    releases=len(rows), fired=sum(r["fired"] for r in rows), shots_logged=len(shots),
    crossing_found=sum(r["crossing"] is not None for r in rows),
    detect_ms=pct([r["detect_ms"] for r in rows]),
    track_err_cm=dict(at_release=agg("track_err_cm", "at_release"), at_0_4s=agg("track_err_cm", "at_0.4s_before"),
                      at_0_2s=agg("track_err_cm", "at_0.2s_before")),
    time_to_plane_at_release_s=agg("track_err_cm", "time_to_plane_at_release_s"),
    v_release_x=pct([r["v_release"][0] for r in rows]),
  )
  print(json.dumps(out, indent=1, default=str))

  if a.png:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    P = np.array([m["p"] for m in M])
    ax[0].plot(P[:, 0], P[:, 1], ".", ms=3)
    ax[0].axvline(BALL_CFG["catchX"], color="k", lw=0.5)
    ax[0].set(xlabel="x (m)", ylabel="y (m)", title="ball, top view")
    ax[1].plot(P[:, 0], P[:, 2], ".", ms=3)
    ax[1].axvline(BALL_CFG["catchX"], color="k", lw=0.5)
    ax[1].set(xlabel="x (m)", ylabel="z (m)", title="ball, side view")
    for r in rows:
      if "_curve" in r:
        ax[2].plot(r["_curve"][0], r["_curve"][1], label=f"throw {r['throw']}")
    ax[2].invert_xaxis()
    ax[2].set(xlabel="time to the save plane (s)", ylabel="|intercept - measured crossing| (cm)", title="KF intercept error")
    ax[2].legend()
    fig.tight_layout()
    fig.savefig(a.png, dpi=110)
    print(f"plot: {a.png}")


if __name__ == "__main__":
  main()
