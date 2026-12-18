"""Score goalkeeper ONNX policies in the nominal and the calibrated sim, side by side.

The calibrated sim (``run_sim --calib``, fitted in ``tools/arm_replay.py``) is the one that
reproduces the real arm lag. A policy that loses save rate from nominal -> calibrated is
sensitive to the latency the real robot has.

  python -m gk_robot.tools.save_dr_eval --episodes 200 \
      --policy oneshot2=gk_robot/assets/goalkeeper_oneshot2.onnx \
      --policy save_dr=gk_robot/assets/goalkeeper.onnx

Each (policy, config, seed) runs the same shots, so the columns are comparable.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ..core import WIDE_SHOT_CFG, OnnxPolicy, Rng, random_shot, sample_effective
from ..program import VENDOR_STAND_ARMS
from ..run_sim import run_episode
from ..sim_backend import MujocoBackend

# label -> (calibrate_arms kwargs, arm gain scale sent by the deploy loop)
CONFIGS = {
  "nominal": (None, (1.0, 1.0)),
  "calib": (dict(armature=0.01, frictionloss=0.2, cmd_delay=1), (1.0, 1.0)),
  "calib+kp2.5": (dict(armature=0.01, frictionloss=0.2, cmd_delay=1), (2.5, 1.6)),
}


def score(policy_path: Path, cfg_name: str, episodes: int, seed: int, shots: str = "effective", eps: list | None = None,
          stand_arms=None) -> dict:
  calib, gain = CONFIGS[cfg_name]
  be = MujocoBackend()
  if calib:
    be.calibrate_arms(**calib)
  policy = OnnxPolicy(policy_path)
  rng = Rng(seed * 7919 + 13)
  stats: dict[str, int] = {}
  for i in range(episodes):
    if shots == "wide":  # whole SaveDRWide training distribution
      shot = random_shot(rng, cfg=WIDE_SHOT_CFG)
    else:  # oneshot2's effective save region, old shot ranges
      eff = sample_effective(rng)
      shot = random_shot(rng, target_y=eff["y"], target_z=eff["z"])
    r = run_episode(be, policy, shot, gk_seed=seed * 1000 + i, anchor="truth", ball_mode="physics",
                    noise=True, z_stand=0.52, arm_gain_scale=gain, stand_arms=stand_arms)
    stats[r["outcome"]] = stats.get(r["outcome"], 0) + 1
    if eps is not None:
      eps.append(dict(flight=shot["flight"], y=shot["target_y"], z=shot["target_z"], outcome=r["outcome"]))
  return stats


def main() -> int:
  ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  ap.add_argument("--policy", action="append", required=True, metavar="NAME=PATH")
  ap.add_argument("--episodes", type=int, default=200)
  ap.add_argument("--seeds", default="11,23")
  ap.add_argument("--configs", default=",".join(CONFIGS))
  ap.add_argument("--shots", choices=["effective", "wide"], default="effective",
                  help="effective = oneshot2 save region (default); wide = SaveDRWide training distribution")
  ap.add_argument("--stand-arms", choices=["pvt", "hold"], default="pvt",
                  help="hold = arms in the vendor-stand pose while waiting (run.py --stand-arms hold)")
  ap.add_argument("--out", type=Path)
  a = ap.parse_args()
  pols = [p.split("=", 1) for p in a.policy]
  seeds = [int(s) for s in a.seeds.split(",")]
  cfgs = a.configs.split(",")
  for c in cfgs:
    if c not in CONFIGS:
      ap.error(f"unknown config {c!r}; have {list(CONFIGS)}")

  rows, eps = {}, {}
  for name, path in pols:
    for c in cfgs:
      for s in seeds:
        eps[(name, c, s)] = []
        st = score(Path(path), c, a.episodes, s, a.shots, eps[(name, c, s)],
                   stand_arms=VENDOR_STAND_ARMS if a.stand_arms == "hold" else None)
        rows[(name, c, s)] = st
        print(f"{name:12s} {c:12s} seed {s:3d}  {json.dumps(st)}", flush=True)

  print(f"\ngoals conceded out of {a.episodes} shots (lower is better)")
  print(f"{'policy':12s} " + "  ".join(f"{c:>14s}" for c in cfgs))
  for name, _ in pols:
    cells = []
    for c in cfgs:
      cells.append(" / ".join(str(rows[(name, c, s)].get("goal", 0)) for s in seeds))
    print(f"{name:12s} " + "  ".join(f"{x:>14s}" for x in cells))
  print(f"(seeds {seeds}, same shots per column)")
  if a.out:
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(
      {"episodes": a.episodes, "seeds": seeds, "shots": a.shots,
       "rows": [{"policy": k[0], "config": k[1], "seed": k[2], **v, "eps": eps[k]} for k, v in rows.items()]}, indent=1))
  return 0


if __name__ == "__main__":
  sys.exit(main())
