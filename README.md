# From Dive to Rise: Motion-Driven Humanoid Goalkeeping with Diving Saves and Whole-Body Recovery

**Dive2Rise**: a Booster K1 humanoid goalkeeper that dives for a hand-thrown ball, gets back up, and is ready
for the next shot.

- **Save**: an RL policy driven by a LiDAR ball tracker (no camera in the loop).
- **Get-up**: a sensor-only policy that tracks human get-up motions from any lying pose.
- **Back in goal**: on the robot, a hand-over to the vendor walking controller; in the browser demo, a
  motion-matching walk tracker.

This repository contains the training code, trained checkpoints and ONNX exports, the on-robot program, the LiDAR
ball chain with robot-marker localisation, and an interactive browser demo that runs the same policies.

```
JT128 LiDAR ─▶ LiDAR PC: ball node (raw ball centre, field frame) ─UDP─▶ K1 robot: release detection → Kalman filter
                     └─▶ web page: digital twin, calibration                 → save policy (50 Hz) → get-up → walk mode
```

## Results

| | |
|---|---|
| save rate, real robot | **> 70 %** |
| save rate, simulation (deployment program, arm lag calibrated to the real robot, 200 shots) | **99.5 %** |
| throw to dive | **< 0.2 s** |
| get-up, simulation (random drops / prone / supine / save + get-up) | 97/100 · 30/30 · 30/30 · 60/60 |

## Repository

| folder | what |
|---|---|
| [`k1_goalkeeper_mjlab/`](k1_goalkeeper_mjlab/README.md) | save-policy training (mjlab): `Mjlab-Goalkeeper-Save-K1` → `Mjlab-Goalkeeper-SaveDR-K1`, checkpoints |
| [`supermimic_k1/`](supermimic_k1/README.md) | get-up and walk training with SuperMimic: teacher, DAgger student, walk tracker |
| [`retarget_v2/`](retarget_v2/README.md) | human motion → K1 retargeting; how to obtain and rebuild the motion datasets |
| [`gk_robot/`](gk_robot/README.md) | on-robot program (ROS 2 + Booster SDK) with a MuJoCo backend and a fake robot for testing |
| [`web_demo/`](web_demo/README.md) | browser demo (MuJoCo WASM, no GPU); LiDAR tools in [`web_demo/tools/jt128/`](web_demo/tools/jt128/README.md) |
| [`docs/`](docs) | [LiDAR placement, calibration, markers](docs/lidar_setup.md) · [field test runbook](docs/field_test.md) · [arm-lag study](docs/arm_lag.md) |
| [`booster_assets/robots/K1/`](booster_assets/robots/K1) | K1 model (Booster Robotics, Apache-2.0) |

## Quick start

**Browser demo** (Node ≥ 18):

```bash
cd web_demo
npm install && npm run vendor
npm run serve            # http://localhost:8000/   (?auto=1 continuous shots, ?live=1 live ball input)
```

The walk-back needs `walk_db`, built from LAFAN1 (non-commercial licence) and therefore not included; without it
the robot is moved back to its spot after getting up. See [web_demo/README.md](web_demo/README.md#building-the-walk-database-lafan1).

**Robot program in simulation** (Python ≥ 3.10, `numpy mujoco onnxruntime`):

```bash
python -m gk_robot.run --backend sim --task save_getup --y -0.8 --z 0.4 --out /tmp/sim_sg
python -m gk_robot.fake_robot --scenario lying -- --backend real --live --task getup --out /tmp/fake_getup
```

**Real robot**: read [`gk_robot/README.md`](gk_robot/README.md) (safety) and the [field test runbook](docs/field_test.md).

```bash
gk_robot/upload_robot.sh                                                          # laptop → robot
python3 -m gk_robot.run --backend real --shadow --out logs/shadow                 # on the robot, no motion
python3 -m gk_robot.run --backend real --live --ball live --task save_getup --out logs/live_sg   # safety rope!
```

**LiDAR**: [docs/lidar_setup.md](docs/lidar_setup.md).

**Training** (one RTX 4090 / 5090, 4096 envs):

| stage | task / script | time |
|---|---|---|
| save, from scratch | `Mjlab-Goalkeeper-Save-K1`, 13 000 iterations | ~10 h |
| save, actuation DR | `Mjlab-Goalkeeper-SaveDR-K1`, 2 000 iterations from `oneshot2_12999` | ~2.5 h |
| get-up teacher | `SuperMimic-GenCoord-K1` on 6 BONES-SEED clips | ~2 h |
| get-up student | `supermimic_k1/distill_getup.py` (DAgger) | ~6 h |
| walk tracker (demo) | `SuperMimic-GenCoord-K1` on LAFAN1 walking | ~5 h |

Data: [retarget_v2/README.md](retarget_v2/README.md). Commands: [k1_goalkeeper_mjlab/README.md](k1_goalkeeper_mjlab/README.md)
and [supermimic_k1/README.md](supermimic_k1/README.md). ONNX export: `web_demo/tools/export_policies.py`.

## Limitations

- **Waiting stance.** Before the shot, the robot holds its pose with a PD controller. On soft ground, it sometimes
  tipped forward.
- **Lying on the side.** The human clips start face down or face up. Getting up from the side is the weakest case
  and can take a second try.

## Citation

```bibtex
@article{dive2rise2026,
  title   = {From Dive to Rise: Motion-Driven Humanoid Goalkeeping
             with Diving Saves and Whole-Body Recovery},
  author  = {Zhou, Shihe and Zhong, Yichao and Mai, Haoguang and Zhang, Zhiqiang
             and Li, Hongyang and Yang, Zhenjie},
  year    = {2026}
}
```

## License

Apache-2.0 for this project's code (see [LICENSE](LICENSE)). Third-party models, data-derived files and the
scene keep their own terms, see [NOTICE](NOTICE).
