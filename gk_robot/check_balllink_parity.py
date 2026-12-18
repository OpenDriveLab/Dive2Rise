"""gk_robot/balllink.py vs web_demo/public/js/balllink.js on the same measurement streams.

  node gk_robot/tools/balllink_dump.mjs /tmp/balllink_js.json 40
  python -m gk_robot.check_balllink_parity /tmp/balllink_js.json

Synthetic hand throws (hold, wind-up, push in the hand, flight with drag + bounce; 10/15/20/30 Hz,
sigma 3 cm, 3 % drop-outs). Per measurement: same phase, same events, same final tags, KF mean /
covariance and the save-plane intercept equal to float precision.
"""
from __future__ import annotations

import json
import sys

import numpy as np

from .balllink import BallTrack, intercept_of


def main():
  src = sys.argv[1] if len(sys.argv) > 1 else "/tmp/balllink_js.json"
  ref = json.load(open(src))
  worst = dict(mu=0.0, P=0.0, ic=0.0)
  mism = dict(phase=0, events=0, tags=0)
  releases = 0
  for th in ref:
    tr = BallTrack()
    for m, st in zip(th["meas"], th["steps"]):
      tr.add(m["t"], m["p"])
      ev = [e["type"] for e in tr.drain_events()]
      releases += ev.count("release")
      mism["phase"] += tr.phase != st["phase"]
      mism["events"] += ev != st["ev"]
      if st["kf"] is not None and tr.kf.ready:
        worst["mu"] = max(worst["mu"], float(np.abs(tr.kf.mu - np.array(st["kf"]["mu"])).max()))
        worst["P"] = max(worst["P"], float(np.abs(tr.kf.P.ravel() - np.array(st["kf"]["P"])).max()))
        ic = intercept_of(tr.kf.mu, tr.kf.P)
        if ic and st["ic"]:
          worst["ic"] = max(worst["ic"], float(np.abs(np.array(ic["plane"] + ic["sigma"] + [ic["t"]]) -
                                                   np.array(st["ic"]["plane"] + st["ic"]["sigma"] + [st["ic"]["t"]])).max()))
      elif (st["kf"] is None) != (not tr.kf.ready):
        mism["phase"] += 1
    mism["tags"] += [p["tag"] for p in tr.pts] != th["tags"]
  print(json.dumps(dict(throws=len(ref), measurements=sum(len(t["meas"]) for t in ref), releases=releases,
                        mismatches=mism, max_abs_diff=worst)))
  ok = not any(mism.values()) and max(worst.values()) < 1e-6
  print("PARITY OK" if ok else "PARITY FAILED")
  return 0 if ok else 1


if __name__ == "__main__":
  sys.exit(main())
