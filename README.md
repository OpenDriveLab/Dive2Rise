<div align="center">

# From Dive to Rise

### Motion-Driven Humanoid Goalkeeping with Diving Saves and Whole-Body Recovery

Shihe Zhou<sup>1*</sup> · Yichao Zhong<sup>2*</sup> · Haoguang Mai<sup>2</sup> · Zhiqiang Zhang<sup>3</sup> · Hongyang Li<sup>2</sup> · Zhenjie Yang<sup>2†</sup>

<sup>1</sup> Tsinghua University &nbsp;·&nbsp; <sup>2</sup> The University of Hong Kong &nbsp;·&nbsp; <sup>3</sup> Booster Robotics<br>
<sup>*</sup> Equal contribution &nbsp;·&nbsp; <sup>†</sup> Corresponding author

[![arXiv](https://img.shields.io/badge/arXiv-2612.35238-b31b1b?style=flat-square)](https://arxiv.org/abs/2612.35238)
[![Project Page](https://img.shields.io/badge/Project-Page-1a1a19?style=flat-square)](https://opendrivelab.com/Dive2Rise)
[![Interactive Demo](https://img.shields.io/badge/Interactive-Demo-2a78d6?style=flat-square)](https://opendrivelab.github.io/Dive2Rise/demo/index.html)
[![License](https://img.shields.io/badge/License-Apache--2.0-3d8a3d?style=flat-square)](LICENSE)

<img src="docs/media/teaser.gif" width="100%" alt="The real Booster K1 saving shots to both sides, high and low, in real time">

<sub>Real Booster K1, real time. The ball is thrown by hand and tracked only by a LiDAR behind the goal; all policies run on the robot.</sub>

</div>

**Dive2Rise** is a goalkeeper for the Booster K1 humanoid: it dives for a hand-thrown ball, gets back up, and is
ready for the next shot, without motion capture and without a camera in the loop.

- **Save**: an RL policy that sees only the IMU, its joints and the ball crossing predicted from a LiDAR behind the goal.
- **Get up**: a sensor-only policy that tracks human get-up motions from whatever pose the dive ended in.
- **Back in goal**: on the robot, a hand-over to the vendor walking controller; in the browser demo, a
  motion-matching walk tracker.

This repository contains the training code, trained checkpoints and ONNX exports, the on-robot program, the LiDAR
ball chain with robot-marker localisation, and an interactive browser demo that runs the same policies.

<p align="center">
  <img src="docs/media/dive_to_rise.jpg" width="100%" alt="Stroboscopic composite of a real save, followed by six frames of the get-up">
  <br><sub>One live shot. <b>Left:</b> stroboscopic composite of the dive from a fixed camera. <b>Right:</b> the same robot getting up (time since it started to move).</sub>
</p>

## Results

| Metric | Result |
|---|---|
| Save rate, real robot, live hand throws | **> 70 %** |
| Throw to dive, real robot | **< 0.2 s** |
| Ball prediction, 25 real throws (median) | release found **100 ms** into free flight, **0.6 s** before the ball arrives; crossing error **4.5 cm** 0.2 s before the save plane |
| Save, simulation (deployment program, arm lag calibrated to the real robot, 400 shots) | **1 goal** conceded, 96.0 % saved |
| Get-up, simulation (random drops · prone · supine · save + get-up) | 97/100 · 30/30 · 30/30 · 60/60 |
| Get-up from 6 lying poses recorded on the real robot, foot friction 0.8–1.5 | **18/18** (reference-free policy: 6/18) |

<p align="center">
  <img src="docs/media/real_saves.jpg" width="100%" alt="Four stroboscopic composites of real saves">
  <br><sub>Real saves, each a stroboscopic composite of one throw: to both sides, for high, low and far balls.</sub>
</p>

<p align="center">
  <img src="docs/media/real_vs_sim.jpg" width="100%" alt="The same throw on the real robot and in simulation">
  <br><sub>The same throw on the real robot (top) and in simulation (bottom), where the logged LiDAR data are fed to the same program and policies. Time since the save fired.</sub>
</p>

<details>
<summary><b>Simulation: where the shots go in</b></summary>
<br>
<p align="center">
  <img src="docs/media/save_results.png" width="100%" alt="Save results in simulation on the goal face">
</p>

<b>Top:</b> deployment-path simulation with the calibrated arm lag, 1000 random shots per policy, (a) without and
(b) with actuator randomization; green = saved, red = goal. <b>Bottom:</b> the same shots in the nominal simulator,
(d) without and (e) with the jump stage of the curriculum. (c) and (f): save rate against the lateral target and the
ball height.
</details>

## How it works

<p align="center">
  <img src="docs/media/method_overview.png" width="100%" alt="System overview">
</p>

- **Ball prediction.** A Hesai JT128 behind the goal sees the ball from the thrower's hand to the save plane. A
  ballistic χ² test finds the moment the ball leaves the hand; only then does a Kalman filter start predicting
  where and when the ball crosses the save plane, 10 cm in front of the robot. The same LiDAR localises the robot
  from three reflective markers.
- **Save policy.** PPO in [mjlab](https://github.com/mujocolab/mjlab), 4096 environments, with an adversarial
  motion prior from 49 human clips (goalkeeper dives, side steps, crouches). Falling is allowed. Training learns to
  jump on high balls first and then covers the whole goal.
- **Arm-lag fine-tune.** Replaying real commands in MuJoCo showed that the real arms reach their targets 40–100 ms
  late. Fine-tuning with randomized action delay, arm inertia, arm friction and PD gains brings the goals conceded
  in the calibrated simulator from 21–25 down to 0–1 per 200 shots. Details: [docs/arm_lag.md](docs/arm_lag.md).
- **Get-up policy.** A [SuperMimic](https://github.com/HybridRobotics/supermimic) teacher tracks six human get-up
  clips from BONES-SEED with privileged state. It is distilled with DAgger into a student that uses only the IMU,
  joints and past actions, trained from falls produced by the save policy (including real ones). Motion matching
  picks the clip and frame closest to the robot's pose after the dive.

<p align="center">
  <img src="docs/media/getup.jpg" width="100%" alt="Get-up teacher in simulation and the real robot getting up from its side">
  <br><sub><b>Left:</b> the teacher on the six human clips (columns, time top to bottom; green = reference). <b>Right:</b> the deployed student on the real robot, getting up from lying on its side.</sub>
</p>

## Repository

| Folder | Contents |
|---|---|
| [`k1_goalkeeper_mjlab/`](k1_goalkeeper_mjlab/README.md) | save-policy training (mjlab): `Mjlab-Goalkeeper-Save-K1` → `Mjlab-Goalkeeper-SaveDR-K1`, checkpoints |
| [`supermimic_k1/`](supermimic_k1/README.md) | get-up and walk training with SuperMimic: teacher, DAgger student, walk tracker |
| [`retarget_v2/`](retarget_v2/README.md) | human motion → K1 retargeting; how to obtain and rebuild the motion datasets |
| [`gk_robot/`](gk_robot/README.md) | on-robot program (ROS 2 + Booster SDK) with a MuJoCo backend and a fake robot for testing |
| [`web_demo/`](web_demo/README.md) | browser demo (MuJoCo WASM, no GPU); LiDAR tools in [`web_demo/tools/jt128/`](web_demo/tools/jt128/README.md) |
| [`docs/`](docs) | [LiDAR placement, calibration, markers](docs/lidar_setup.md) · [field test runbook](docs/field_test.md) · [arm-lag study](docs/arm_lag.md) |
| [`booster_assets/robots/K1/`](booster_assets/robots/K1) | K1 model (Booster Robotics, Apache-2.0) |

```
JT128 LiDAR ─▶ LiDAR PC: ball node (raw ball centre, field frame) ─UDP─▶ K1 robot: release detection → Kalman filter
                     └─▶ web page: digital twin, calibration                 → save policy (50 Hz) → get-up → walk mode
```

## Quick start

**Browser demo** (Node ≥ 18): a Unitree G1 running [RoboNaldo](https://opendrivelab.com/RoboNaldo/) kicks, our K1 saves; choose the target
and the distance. `k1.html` is the goalkeeper alone. The hosted version is on the [project page](https://opendrivelab.com/Dive2Rise).

```bash
cd web_demo
npm install && npm run vendor
npm run serve            # http://localhost:8000/   (?auto=1 continuous kicks, ?live=1 live ball input)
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

## Training

One RTX 4090 / 5090, 4096 environments:

| Stage | Task / script | Time |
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
- **Ball and field.** The ball must be retro-reflective and in view of the fixed LiDAR. The real save rate was
  measured on hand throws in one indoor test area.

## Citation

```bibtex
@article{dive2rise2026,
  title   = {From Dive to Rise: Motion-Driven Humanoid Goalkeeping
             with Diving Saves and Whole-Body Recovery},
  author  = {Zhou, Shihe and Zhong, Yichao and Mai, Haoguang and Zhang, Zhiqiang
             and Li, Hongyang and Yang, Zhenjie},
  journal = {arXiv preprint arXiv:2612.35238},
  year    = {2026}
}
```

## Acknowledgements

This project builds on [mjlab](https://github.com/mujocolab/mjlab), [MuJoCo](https://github.com/google-deepmind/mujoco),
[SuperMimic](https://github.com/HybridRobotics/supermimic), [rsl_rl](https://github.com/leggedrobotics/rsl_rl),
[GMR](https://github.com/YanjieZe/GMR), the BONES-SEED, FAPESP, 100STYLE and LAFAN1 motion data, and the
[Booster K1](https://www.booster.tech/) robot model. See [NOTICE](NOTICE) for their licences.

## License

Apache-2.0 for this project's code (see [LICENSE](LICENSE)). Third-party models, data-derived files and the
scene keep their own terms, see [NOTICE](NOTICE).
