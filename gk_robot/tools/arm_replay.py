"""Open-loop replay of a real save log in MuJoCo: how late do the real arms arrive?

A closed-loop real log cannot be compared to a closed-loop sim episode (different shots,
different reactions). Instead this feeds the real log's own ``cmd_q`` / ``cmd_kp`` / ``cmd_kd``
to the sim, starting from the real joint pose, and compares the joint response to the real one
under the *same* commands.

  report  per-joint travel and how many policy ticks the real joints lag the replay
  fit     grid search over (command latency, arm armature, arm friction loss)

  python -m gk_robot.tools.arm_replay report
  python -m gk_robot.tools.arm_replay fit --steps 20

Result (2026-12-13, logs v_save / v_save_n0 / s_r_low / s_r_high of 2026-12-11): the legs lag
the nominal sim by ~1 tick (20 ms, system latency), the arms by 40-100 ms. Best fit: 1 tick +
arm armature 0.01 (model 0.001) + arm friction loss 0.2 N m, arm rms 0.117 -> 0.043 rad.
``MujocoBackend.calibrate_arms`` and ``run_sim --calib`` apply exactly that.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

from ..sim_backend import ARM_IDX, MujocoBackend

REAL = Path(__file__).resolve().parents[1] / "logs" / "real"
LOGS = ("v_save", "v_save_n0", "s_r_low", "s_r_high")
# Hip pitch/roll, knee, both sides: the control group ("the legs do not have this problem").
LEG_IDX = (10, 11, 13, 16, 17, 19)
STATE_SAVE = 1


def load(tag: str):
  d = np.load(REAL / f"{tag}.npz")
  names = json.loads((REAL / f"{tag}.json").read_text())["joint_names"]
  fire = int(np.where(d["state"] == STATE_SAVE)[0][0])
  return d, names, fire


def replay(tag: str, steps: int, armature=None, friction=None, delay=0):
  """Return (sim q, real q) over `steps` policy ticks from the first save tick."""
  d, _, f = load(tag)
  be = MujocoBackend()
  be.calibrate_arms(armature=armature, frictionloss=friction, cmd_delay=delay)
  be.reset_stand(d["q"][f])
  sim = [be.sensors()["q"]]
  for k in range(steps):
    i = f + k
    be.command(d["cmd_q"][i], d["cmd_kp"][i], d["cmd_kd"][i])
    be.step()
    sim.append(be.sensors()["q"])
  return np.array(sim), d["q"][f:f + steps + 1]


def lag_ticks(real: np.ndarray, sim: np.ndarray, j: int, max_lag: int) -> int:
  """Ticks by which `real` must be shifted back to best match `sim` (= how late it is)."""
  return min(range(max_lag + 1), key=lambda k: np.mean((real[k:, j] - sim[:len(sim) - k, j]) ** 2))


def cmd_from_log(tag: str, steps: int):
  d, _, f = load(tag)
  return d["cmd_q"][f:f + steps]


def report(steps: int, max_lag: int) -> None:
  print(f"Open-loop replay of the real commands, {steps} ticks ({steps * 0.02:.2f} s) from the "
        f"first save tick. Nominal sim (no calibration).\n")
  for tag in LOGS:
    sim, real = replay(tag, steps)
    _, names, _ = load(tag)
    cmd = cmd_from_log(tag, steps)
    print(f"== {tag}")
    print(f"   {'joint':22s} {'lag ms':>7s}  travel real / replay / cmd (rad)")
    for label, idx in (("arms", ARM_IDX), ("legs (control)", LEG_IDX)):
      print(f"   -- {label}")
      for j in idx:
        lag = lag_ticks(real, sim, j, max_lag) * 20
        print(f"   {names[j]:22s} {lag:7d}  {np.ptp(real[:, j]):.2f} / {np.ptp(sim[:, j]):.2f}"
              f" / {np.ptp(cmd[:, j]):.2f}")
    print()
  print("Lag is quantised to 20 ms ticks and these are single closed-loop dives: read the "
        "arm-vs-leg difference, not the individual numbers.")


def fit(steps: int, top: int) -> None:
  delays = (0, 1, 2, 3)
  armatures = (0.001, 0.005, 0.01, 0.02, 0.03, 0.06)
  frictions = (0.0, 0.1, 0.2, 0.35, 0.5, 1.0)
  rows = []
  for delay, arm, fr in itertools.product(delays, armatures, frictions):
    errs = []
    for tag in LOGS:
      sim, real = replay(tag, steps, armature=arm, friction=fr, delay=delay)
      errs.append(np.sqrt(np.mean((sim[:, ARM_IDX] - real[:, ARM_IDX]) ** 2)))
    rows.append((float(np.mean(errs)), delay, arm, fr))
  rows.sort()
  base = next(r for r in rows if r[1:] == (0, 0.001, 0.0))
  print(f"Arm rms error over {len(LOGS)} logs x {steps} ticks, best {top} of {len(rows)}:\n")
  print(f"   {'rms rad':>8s}  {'latency':>7s}  {'armature':>8s}  {'friction':>8s}")
  for r in rows[:top]:
    print(f"   {r[0]:8.3f}  {r[1]:5d} tk  {r[2]:8.3f}  {r[3]:8.2f}")
  print(f"\n   {base[0]:8.3f}  {base[1]:5d} tk  {base[2]:8.3f}  {base[3]:8.2f}   <- nominal sim")
  print("\nLatency and armature partly trade off against each other; what is robust is that the "
        "arms need both more inertia and more loss than the model has.")


def main() -> int:
  ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  ap.add_argument("mode", choices=["report", "fit"])
  ap.add_argument("--steps", type=int, default=20, help="policy ticks after the save starts")
  ap.add_argument("--max-lag", type=int, default=9, help="search window for the lag (report)")
  ap.add_argument("--top", type=int, default=8, help="rows to print (fit)")
  a = ap.parse_args()
  if a.mode == "report":
    report(a.steps, a.max_lag)
  else:
    fit(a.steps, a.top)
  return 0


if __name__ == "__main__":
  sys.exit(main())
