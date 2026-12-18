"""Sim vs real: overlay two gk_robot logs aligned at the shot (fire tick = 0), or for --task getup logs
at the start of the first 'getup' state (windows: settle / get-up 0-1, 1-2, 2-3 s).

  python -m gk_robot.compare_logs logs/sim_save logs/real_save --out logs/cmp_save
Writes <out>_joints.png (q and command per joint), <out>_imu.png (rpy, gyro, acc, actions, loop
timing) and <out>.txt (RMS / max differences per signal in the stand and save windows).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def load(p):
  p = Path(p)
  d = dict(np.load(p.with_suffix(".npz")))
  m = json.loads(p.with_suffix(".json").read_text())
  if m.get("task") == "getup":
    gi = m["states"].index("getup")
    hits = np.flatnonzero(d["state"] == gi)
    f = int(hits[0]) if len(hits) else len(d["t"])
  else:
    f = m["fire_tick"] if m["fire_tick"] is not None else len(d["t"])
  d["tt"] = (np.arange(len(d["t"])) - f) * 0.02
  return d, m


def window(d, lo, hi):
  return (d["tt"] >= lo) & (d["tt"] < hi)


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("a")
  ap.add_argument("b")
  ap.add_argument("--out", type=Path, required=True)
  ap.add_argument("--t0", type=float, default=-1.0)
  ap.add_argument("--t1", type=float, default=2.5)
  a = ap.parse_args()
  import matplotlib
  matplotlib.use("Agg")
  import matplotlib.pyplot as plt

  (A, ma), (B, mb) = load(a.a), load(a.b)
  la, lb = f"{ma['mode']}", f"{mb['mode']}"
  names = ma["joint_names"]
  a.out.parent.mkdir(parents=True, exist_ok=True)

  # ---- text summary on the common time grid
  lines = [f"A = {a.a} ({la}, status {ma['status']}), B = {a.b} ({lb}, status {mb['status']})"]
  if ma.get("task") == "getup":
    wins = (("settle (-1..0 s)", -1.0, 0.0), ("getup (0..1 s)", 0.0, 1.0), ("getup (1..2 s)", 1.0, 2.0), ("getup (2..3 s)", 2.0, 3.0))
  else:
    wins = (("stand (-1..0 s)", -1.0, 0.0), ("save (0..1 s)", 0.0, 1.0), ("save (1..2 s)", 1.0, 2.0))
  for lab, lo, hi in wins:
    ia, ib = window(A, lo, hi), window(B, lo, hi)
    n = min(ia.sum(), ib.sum())
    if n == 0:
      continue
    lines.append(f"\n{lab}: {n} ticks")
    for key in ("q", "dq", "cmd_q", "action", "getup_action", "rpy", "gyro", "acc"):
      if key not in A or key not in B:
        continue
      x, y = A[key][ia][:n], B[key][ib][:n]
      dd = np.abs(x - y)
      rms = np.sqrt((dd ** 2).mean(0))
      worst = int(np.argmax(rms))
      wn = names[worst] if x.shape[1] == 22 else "xyz"[worst]
      lines.append(f"  {key:7s} rms mean {rms.mean():.3f}  max rms {rms.max():.3f} ({wn})  max |d| {dd.max():.3f}")
    if "q" in B:
      track = np.sqrt(((B["cmd_q"][ib] - B["q"][ib]) ** 2).mean(0))
      tracka = np.sqrt(((A["cmd_q"][ia] - A["q"][ia]) ** 2).mean(0))
      lines.append(f"  tracking |cmd-q| rms: A {tracka.mean():.3f}  B {track.mean():.3f} (worst B {names[int(np.argmax(track))]} {track.max():.3f})")
  if "loop_s" in B:
    lines.append(f"\nloop time B: p50 {np.median(B['loop_s']) * 1e3:.1f} ms, max {B['loop_s'].max() * 1e3:.1f} ms")
  if "state_age" in B:
    lines.append(f"/low_state age B: p50 {np.median(B['state_age']) * 1e3:.1f} ms, max {B['state_age'].max() * 1e3:.1f} ms")
  txt = "\n".join(lines)
  print(txt)
  a.out.with_suffix(".txt").write_text(txt + "\n")

  # ---- joints
  wa, wb = window(A, a.t0, a.t1), window(B, a.t0, a.t1)
  fig, axs = plt.subplots(6, 4, figsize=(20, 18), sharex=True)
  for j in range(22):
    ax = axs.flat[j]
    ax.plot(A["tt"][wa], A["q"][wa, j], "C0", label=f"{la} q")
    ax.plot(A["tt"][wa], A["cmd_q"][wa, j], "C0:", label=f"{la} cmd")
    ax.plot(B["tt"][wb], B["q"][wb, j], "C3", label=f"{lb} q")
    ax.plot(B["tt"][wb], B["cmd_q"][wb, j], "C3:", label=f"{lb} cmd")
    ax.axvline(0, color="k", lw=0.5)
    ax.set_title(names[j], fontsize=9)
  axs.flat[0].legend(fontsize=7)
  for ax in axs.flat[22:]:
    ax.axis("off")
  fig.suptitle("joint position [rad] (solid) and command (dotted); t = 0 at the shot")
  fig.tight_layout()
  fig.savefig(f"{a.out}_joints.png", dpi=70)

  # ---- IMU / actions / timing
  fig, axs = plt.subplots(4, 3, figsize=(16, 13), sharex=True)
  for r, key in enumerate(("rpy", "gyro", "acc")):
    for c in range(3):
      ax = axs[r, c]
      ax.plot(A["tt"][wa], A[key][wa, c], "C0", label=la)
      ax.plot(B["tt"][wb], B[key][wb, c], "C3", label=lb)
      ax.axvline(0, color="k", lw=0.5)
      ax.set_title(f"{key} {'xyz'[c] if key != 'rpy' else ['roll', 'pitch', 'yaw'][c]}", fontsize=9)
  axs[0, 0].legend()
  ax = axs[3, 0]
  ax.plot(A["tt"][wa], np.linalg.norm(A["action"][wa], axis=1), "C0", label=la)
  ax.plot(B["tt"][wb], np.linalg.norm(B["action"][wb], axis=1), "C3", label=lb)
  ax.set_title("|action|", fontsize=9)
  ax = axs[3, 1]
  for c in range(2):
    ax.plot(A["tt"][wa], A["kf_intercept"][wa, c], f"C{c}", label=f"{la} {'yz'[c]}*")
    ax.plot(B["tt"][wb], B["kf_intercept"][wb, c], f"C{c}--", label=f"{lb} {'yz'[c]}*")
  ax.set_title("KF intercept (trunk frame)", fontsize=9)
  ax.legend(fontsize=7)
  ax = axs[3, 2]
  ax.plot(A["tt"][wa], A["loop_s"][wa] * 1e3, "C0", label=la)
  ax.plot(B["tt"][wb], B["loop_s"][wb] * 1e3, "C3", label=lb)
  ax.set_title("loop compute time [ms]", fontsize=9)
  fig.tight_layout()
  fig.savefig(f"{a.out}_imu.png", dpi=70)
  print(f"plots: {a.out}_joints.png {a.out}_imu.png")


if __name__ == "__main__":
  main()
