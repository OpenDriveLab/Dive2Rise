"""Reference rollouts of the goalkeeper in the real training env (CPU), for checking the JS port.

Noise is switched off (torch.randn / randn_like -> 0: ball measurement noise, IMU bias + noise;
actor corruption disabled) so that the JS controller, fed the same states, must reproduce the
observation exactly. Each case: reset, idle phase of ``--idle`` s (robot pinned, as in training),
then a fixed shot; the trained policy acts until ``--steps``.

Output (json): per step qpos, qvel, actor obs (780), action, KF intercept / sigma, save flags.

  python web_demo/tools/gk_reference.py --out web_demo/test/gk_reference.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

CASES = [  # start (x, y, z), target y, z, end_x, flight
  {"start": [4.0, 0.3, 0.6], "target_y": -0.64, "target_z": 0.31, "end_x": -0.4, "flight": 0.93},
  {"start": [3.5, -0.5, 0.8], "target_y": 0.61, "target_z": 0.31, "end_x": -0.3, "flight": 0.86},
  {"start": [4.5, 0.0, 0.5], "target_y": -1.06, "target_z": 1.10, "end_x": -0.5, "flight": 1.18},
  {"start": [3.2, 1.0, 0.9], "target_y": 0.9, "target_z": 0.9, "end_x": -0.2, "flight": 0.75},
]


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--out", type=Path, required=True)
  ap.add_argument("--idle", type=float, default=0.5)
  ap.add_argument("--steps", type=int, default=110)
  a = ap.parse_args()

  zeros_like = lambda x, *args, **kw: torch.zeros_like(x)  # noqa: E731
  orig_randn, orig_randn_like = torch.randn, torch.randn_like

  def zeros_randn(*size, **kw):
    return torch.zeros(*size, **{k: v for k, v in kw.items() if k in ("device", "dtype")})

  import k1_goalkeeper_mjlab.k1  # noqa: F401
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.tasks.registry import load_env_cfg

  from export_policies import GK_CKPT, GoalkeeperOnnx

  cfg = load_env_cfg("Mjlab-Goalkeeper-Save-K1", play=True)
  cfg.scene.num_envs = 1
  cfg.observations["actor"].enable_corruption = False
  cfg.events = {}  # no DR / pushes
  cfg.episode_length_s = 1e6
  cfg.terminations = {k: v for k, v in cfg.terminations.items() if k == "time_out"}
  shot = cfg.commands["shot"]
  shot.launch_delay_prob = 1.0
  shot.launch_delay_range_s = (a.idle, a.idle)
  env = ManagerBasedRlEnv(cfg, device="cpu")
  cmd = env.command_manager.get_term("shot")
  policy = GoalkeeperOnnx(torch.load(GK_CKPT, map_location="cpu", weights_only=False)["actor_state_dict"]).eval()
  d = env.sim.data
  out = []
  torch.randn_like = zeros_like
  torch.randn = zeros_randn
  try:
    for case in CASES:
      obs, _ = env.reset()
      ids = torch.tensor([0])
      t = lambda v: torch.tensor([float(v)])  # noqa: E731
      cmd._launch(ids, 1, env.scene.env_origins[ids], t(case["start"][0]), t(case["start"][1]),
                  t(case["start"][2]), t(case["target_y"]), t(case["target_z"]), t(case["end_x"]),
                  t(case["flight"]))
      rec = []
      for step in range(a.steps):
        o = obs["actor"]
        with torch.no_grad():
          act = policy(o)
        rec.append({
          "qpos": d.qpos[0].tolist(), "qvel": d.qvel[0].tolist(), "obs": o[0].tolist(), "action": act[0].tolist(),
          "launched": bool(cmd.launched[0]), "kf_intercept": cmd.kf_intercept[0].tolist(),
          "kf_sigma": cmd.kf_sigma[0].tolist(), "kf_mu": cmd.kf_mu[0].tolist(), "block": bool(cmd.block_flag[0]),
          "save_step": int(cmd.save_step[0]), "episode_step": int(cmd.episode_step[0]),
          "imu_p": cmd.imu_p[0].tolist(), "success": bool(cmd.success_flag[0]),
        })
        obs, *_ = env.step(act)
      print(case, "launched at", next(i for i, r in enumerate(rec) if r["launched"]),
            "success", rec[-1]["success"], "save_step", rec[-1]["save_step"])
      out.append({"case": case, "steps": rec})
  finally:
    torch.randn_like = orig_randn_like
    torch.randn = orig_randn
  a.out.write_text(json.dumps(out))
  print("wrote", a.out)


if __name__ == "__main__":
  main()
