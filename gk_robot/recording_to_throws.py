"""Real LiDAR ball recordings -> throws file for run_live_sim.py (stage 1: the save rate of the real
robot program on real throws, in sim).

Inputs (any mix):
  web_demo/recordings/*.jsonl      lite / main page "Record" button (serve.mjs: header line, then {rt, t, p, ...})
  /tmp/k1_live/ball_*.jsonl        the ball node's own log on the LiDAR PC ({t, p, p_b, conf, ...})
  gk_robot run log (<out>.json)    live_meas of run.py --ball live (t on the robot clock)

The measurements (LiDAR stamp t, field-frame p) are split at gaps > 0.6 s and run through
balllink.BallTrack (same release detection as the robot). Every detected release becomes one throw:
the points from the end of the previous throw (hand phase included) to the end of this flight, times
relative to its first point. 'target' = measured save-plane crossing (ballistic fit of the flight
points), 'flight' = release -> crossing.

  python -m gk_robot.recording_to_throws web_demo/recordings/x.jsonl [more ...] -o /tmp/real_throws.json
  python -m gk_robot.run_live_sim /tmp/real_throws.json --out gk_robot/results/real_throws_sim.json
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from .analyze_live import crossing
from .balllink import BALL_CFG, BallTrack
from .core import EFFECTIVE


def load_points(path: Path):
  pts = []
  if path.suffix == ".json":
    meta = json.loads(path.read_text())
    for m in meta.get("live_meas") or []:
      t = m.get("tl") if m.get("tl") is not None else m["t"]
      pts.append((float(t), [float(v) for v in m["p"]]))
    return pts
  for line in path.read_text(encoding="utf-8").splitlines():
    try:
      m = json.loads(line)
    except ValueError:
      continue
    if not isinstance(m, dict) or m.get("type") or "p" not in m:
      continue
    t = m.get("t", m.get("rt"))
    if t is None:
      continue
    pts.append((float(t), [float(v) for v in m["p"]]))
  return pts


def segments(pts, gap):
  pts = sorted(pts, key=lambda q: q[0])
  seg = []
  for q in pts:
    if seg and q[0] - seg[-1][0] > gap:
      yield seg
      seg = []
    if seg and q[0] <= seg[-1][0]:
      continue
    seg.append(q)
  if seg:
    yield seg


def in_effective(y, z):
  return any(r["y"][0] <= y <= r["y"][1] and r["z"][0] <= z <= r["z"][1] for r in EFFECTIVE)


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("inputs", type=Path, nargs="+")
  ap.add_argument("-o", "--out", type=Path, required=True)
  ap.add_argument("--sigma", type=float, default=0.03, help="measurement sigma for the release test (as on the robot)")
  a = ap.parse_args()
  throws, rates = [], []
  for path in a.inputs:
    pts = load_points(path)
    for seg in segments(pts, BALL_CFG["gapReset"]):
      ts = np.array([q[0] for q in seg])
      if len(ts) > 2:
        dt = np.diff(ts)
        rates.append(1 / np.median(dt))
      tr = BallTrack()
      tr.cfg["sigma"] = a.sigma
      start = 0
      rel = []
      for i, (t, p) in enumerate(seg):
        tr.add(t, p)
        for ev in tr.drain_events():
          if ev["type"] == "release":
            rel.append(ev)
      for j, ev in enumerate(rel):
        t_end = rel[j + 1]["t"] if j + 1 < len(rel) else math.inf
        # flight points: from the release until the plane / a 0.3 s hole / the next release
        flight = []
        for t, p in seg:
          if t < ev["t"] - 1e-9 or t >= t_end:
            continue
          if flight and t - flight[-1][0] > 0.3:
            break
          flight.append((t, p))
          if p[0] < BALL_CFG["catchX"] - 0.3:
            break
        last_t = flight[-1][0] if flight else ev["t"]
        meas = [(t, p) for t, p in seg[start:] if t <= last_t + 0.5 and t < t_end]
        start = next((k for k, q in enumerate(seg) if q[0] >= min(t_end, last_t + 0.5)), len(seg))
        if not meas:
          continue
        t0 = meas[0][0]
        cr = crossing(flight)
        throws.append(dict(
          source=str(path), meas=[dict(t=round(t - t0, 5), p=p) for t, p in meas],
          release=dict(t=round(ev["t"] - t0, 5), v=ev["v"], p=ev["p"]),
          target=[BALL_CFG["catchX"], cr["y"], cr["z"]] if cr else [BALL_CFG["catchX"], float("nan"), float("nan")],
          flight=round(cr["t"] - ev["t"], 3) if cr else None,
          in_effective=bool(cr and in_effective(cr["y"], cr["z"])),
        ))
  rate = float(np.median(rates)) if rates else None
  a.out.parent.mkdir(parents=True, exist_ok=True)
  a.out.write_text(json.dumps(dict(rate=round(rate, 1) if rate else None, sigma=a.sigma, source=[str(p) for p in a.inputs],
                                   throws=throws)))
  print(f"{len(throws)} throws ({sum(t['in_effective'] for t in throws)} into the effective save region), "
        f"LiDAR ~{rate:.1f} Hz -> {a.out}" if rate else f"{len(throws)} throws -> {a.out}")
  for k, t in enumerate(throws):
    y, z = t["target"][1], t["target"][2]
    print(f"  {k:3d} v=({t['release']['v'][0]:+.1f},{t['release']['v'][1]:+.1f},{t['release']['v'][2]:+.1f}) m/s  "
          f"plane y={y:+.2f} z={z:.2f}  flight {t['flight'] if t['flight'] is not None else float('nan'):.2f}s  "
          f"{'effective' if t['in_effective'] else 'outside'}")


if __name__ == "__main__":
  main()
