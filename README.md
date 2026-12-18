# From Dive to Rise: Motion-Driven Humanoid Goalkeeping with Diving Saves and Whole-Body Recovery

**Dive2Rise**: a humanoid that dives, gets up and is back in goal.

Code, trained policies and field setup for a **Booster K1** humanoid goalkeeper:

1. **Save**: an RL policy that dives for a hand-thrown ball, driven by a LiDAR ball tracker. The robot has no
   camera in the loop.
2. **Get-up**: a sensor-only policy that tracks human get-up motions from any lying pose.
3. **Back in goal**: on the real robot the program hands over to the vendor's walking controller. In the browser
   demo a motion-matching walk tracker walks the robot back to its spot.

Everything needed to go from training to a real robot on a pitch is included: training tasks (mjlab /
MuJoCo Warp), trained checkpoints and ONNX exports, the on-robot program (Python, ROS 2), the LiDAR ball node,
calibration and robot-marker localisation, analysis tools, and an interactive **browser demo** (MuJoCo WASM,
no GPU) that runs the same policies on a simulated pitch.

```
JT128 LiDAR ─▶ LiDAR PC: ball node (reflectivity → raw ball centre, field frame) ─UDP─▶ K1 robot
                     │                                                                    gk_robot: release detection
                     └─▶ web page: digital twin, calibration, monitoring                  → Kalman filter → intercept
                                                                                          → save policy (50 Hz, ONNX)
                                                                                          → get-up policy → walk mode
```

## Contents

| folder | what |
|---|---|
| [`k1_goalkeeper_mjlab/`](k1_goalkeeper_mjlab/README.md) | **save-policy training**: mjlab tasks `Mjlab-Goalkeeper-Save-K1` (from scratch, built-in schedule) and `Mjlab-Goalkeeper-SaveDR-K1` (actuation-DR fine-tune), region mixture-of-experts actor, KF ball observation, AMP style prior; checkpoints; static fallback get-up task |
| [`supermimic_k1/`](supermimic_k1/README.md) | **get-up and walk training** with the official SuperMimic code: K1 task, motion conversion, get-up teacher (`bones6_official_55k`), DAgger distillation into a sensor-only student, walk tracker for the demo |
| [`retarget_v2/`](retarget_v2/README.md) | human motion → K1 retargeting, and how to obtain and rebuild the motion datasets (not redistributed) |
| [`gk_robot/`](gk_robot/README.md) | **the on-robot program**: save / get-up / save + get-up, real backend (ROS 2 `/low_state`, `joint_ctrl`, Booster SDK) and MuJoCo backend, live LiDAR ball, marker pose, fake robot for testing the real code path, log analysis |
| [`web_demo/`](web_demo/README.md) | **interactive browser demo**: save → get up → walk back on the HKU pitch, simulated shots or live LiDAR ball, simulated hand throws, field calibration UI |
| [`web_demo/tools/jt128/`](web_demo/tools/jt128/README.md) | LiDAR chain: ROS 2 ball node, robot marker tracker, marker tool, launch scripts |
| [`booster_assets/robots/K1/`](booster_assets/robots/K1) | K1 MJCF / URDF / meshes (Booster Robotics, Apache-2.0) |
| [`docs/`](docs) | [field setup: LiDAR placement, calibration, markers, data flow](docs/lidar_setup.md) · [field test runbook](docs/field_test.md) · [sim-to-real arm lag study](docs/arm_lag.md) |

## Results

### Save

Main policy: `k1_goalkeeper_mjlab/checkpoints/save_dr_14500` → `gk_robot/assets/goalkeeper.onnx`.
Fallback: `oneshot2_12999` → `goalkeeper_oneshot2.onnx` (same observations, actions and gains).

| evaluation | oneshot2 | **SaveDR it14500** |
|---|---|---|
| deployment program in sim, arms calibrated to the real robot's lag: goals conceded / 200 shots, seeds 11 / 23 | 21 / 25 | **0 / 1** |
| training-env grid save rate, fast / medium / slow shots | 0.79 / 0.87 / 0.84 | 0.78 / 0.86 / 0.82 |
| browser demo, 40 random shots in the effective region | 39/40 saved, 0 goals (oneshot2) | – |

The effective save region (from the grid evaluation) is z 0.25–0.9 m at |y| ≤ 1.3 m, plus z 0.9–1.1 m at
|y| ≤ 0.7 m. Higher far-corner shots are mostly not saved.

**On the real robot** the save policy, LiDAR tracking, marker pose and get-up have run end to end
(e.g. `gk_robot/logs/real/pose_save22`: live LiDAR ball → save → fall → get-up → hand-over to walking). In our
field tests more than 70 % of live shots were saved. That number was counted by hand from video and is not in
the logs. Why the first real policy looked "too small" and how the fine-tune fixed it:
[docs/arm_lag.md](docs/arm_lag.md).

### Get-up

Deployed policy: `gk_robot/assets/getup_track.onnx`, a DAgger student that uses only IMU, joints and its previous
action. It was distilled from a SuperMimic teacher that tracks 6 human get-up clips and needs privileged trunk
height and velocity. At run time, motion matching on gravity direction + joints picks the clip and frame. The
reference is re-aligned to the robot's yaw every step.

| | result |
|---|---|
| teacher, 6 clips, deterministic, 100 rollouts each | 0 failures, body position error 2.5 cm |
| robot program in sim: random drops / prone / supine / save + get-up | 97/100 · 30/30 · 30/30 · 60/60 |
| from 6 real lying poses, sim at foot friction 0.8 / 1.2 / 1.5 (+1-step delay) | 6/6 · 6/6 · 6/6 (18/18) |
| parity of the robot program vs the training code (obs / goal / action) | ≤ 2e-6 / ≤ 1e-4 / ≤ 2.5e-5 |
| real robot | stands up from prone and supine; some attempts lose the reference and retry (up to 3 attempts) |

### Browser demo (headless, sensor noise on, full training shot distribution, measured with oneshot2)

2 × 40 shots: 34–35/40 saved, 0–2 goals; get-up 79/79 falls recovered (one needed 4 attempts); walk-back stops
at median 5–6 cm, max ~10 cm, ≤ 5°; ~16 s per cycle.

## What has been verified, and how

| piece | verified in sim | verified against the training code | verified on the real robot |
|---|---|---|---|
| save policy + KF + IMU anchor (robot program and JS) | ✓ closed loop | ✓ obs ≤ 1e-5, ONNX vs torch ≤ 3e-6 | ✓ |
| arm-lag calibration of the sim | ✓ | – | fitted from 4 real saves |
| release detection + KF (Python vs JS) | ✓ synthetic throws | identical labels, KF ≤ 4e-15 | ✓ real throws, error ≤ 5 cm 0.2 s before the plane |
| get-up track student | ✓ | ✓ (see above) | ✓ |
| static get-up (fallback) | ✓ 100/100 | ✓ | stands, but gets stuck straddled on high-friction ground |
| marker localisation | ✓ synthetic 300/300 | – | ✓ used for the real save + get-up runs |
| real-robot code path (modes, damping, ROS dropouts) | ✓ with `gk_robot/fake_robot.py` | – | ✓ |
| training from a clean checkout | ✗ not re-run | the release's task configs were checked to be identical to the ones that produced the checkpoints | – |

The training runs were done once, on a single RTX 4090 / 5090. The checkpoints here are exactly those runs. The
recipes are documented step by step, but nobody has re-trained from this repository. Expect seed-to-seed
variation.

## Quick start

### 1. Browser demo (no GPU, no robot)

```bash
cd web_demo
npm install && npm run vendor
npm run serve            # http://localhost:8000/   (?auto=1 continuous shots, ?live=1 live ball input)
npm test                 # the same JS loop headless in Node, prints save / get-up / walk statistics
```

The walk-back stage needs `walk_db`, which is built from LAFAN1 (non-commercial licence) and therefore not
included. Without it the robot is moved back to its spot kinematically after getting up. To build it, see
[web_demo/README.md](web_demo/README.md#building-the-walk-database-lafan1).

Click the goal map to shoot at a point, or use the *simulated throw* panel (live mode) to throw like a person
would. The pipeline is the same one the LiDAR feeds, including release detection.

### 2. Robot program in simulation

Python ≥ 3.10 with `numpy mujoco onnxruntime` (+ `torch` for some tools):

```bash
python -m gk_robot.run --backend sim --out /tmp/sim_save --video                      # one save
python -m gk_robot.run --backend sim --task getup --fall prone --out /tmp/sim_getup   # get-up
python -m gk_robot.run --backend sim --task save_getup --y -0.8 --z 0.4 --out /tmp/sim_sg
python -m gk_robot.fake_robot --scenario lying -- --backend real --live --task getup --out /tmp/fake_getup
```

The last command runs the **real-robot backend unchanged** against a fake robot (fake `rclpy`,
`booster_interface`, SDK; the actuators hold the commands with PD), including the vendor's damping, prepare and
custom modes.

### 3. Real robot

Read [`gk_robot/README.md`](gk_robot/README.md) (safety!), then the [field test runbook](docs/field_test.md).
Short version:

```bash
gk_robot/upload_robot.sh                                    # laptop → robot (K1_ROBOT_HOST, optional jump host)
# on the robot
python3 -m gk_robot.run --backend real --shadow --out logs/shadow                 # no motion, Enter = virtual ball
python3 -m gk_robot.run --backend real --live   --out logs/save --y -0.5 --z 0.5   # moves! safety rope
python3 -m gk_robot.run --backend real --live --ball live --task save_getup --out logs/live_sg   # LiDAR ball
```

The program always ends in damping: 1 s of kp = 0, then `kDamping`, on normal exit, Ctrl-C, errors and
`/low_state` dropouts alike. After get-up it hands over to the vendor walking mode instead (`--after-up walk`).

### 4. LiDAR

Placement, network, calibration and markers: [docs/lidar_setup.md](docs/lidar_setup.md). Software:
[web_demo/tools/jt128/README.md](web_demo/tools/jt128/README.md).

### 5. Training

| stage | task / script | from | GPU time (4090/5090, 4096 envs) |
|---|---|---|---|
| save, from scratch | `Mjlab-Goalkeeper-Save-K1`, 13 000 iterations | – | ~10 h |
| save, actuation DR | `Mjlab-Goalkeeper-SaveDR-K1`, 2 000 iterations (best snapshot at +1 500) | `oneshot2_12999` | ~2.5 h |
| get-up teacher | `SuperMimic-GenCoord-K1` on 6 BONES-SEED clips, 60k env steps | – | ~2 h |
| get-up student | `supermimic_k1/distill_getup.py` (DAgger, wide DR, fall starts) | teacher | ~6 h |
| walk tracker (demo) | `SuperMimic-GenCoord-K1` on LAFAN1 walking, 100k env steps | – | ~5 h |

Data first: [retarget_v2/README.md](retarget_v2/README.md). Then [k1_goalkeeper_mjlab/README.md](k1_goalkeeper_mjlab/README.md)
(save) and [supermimic_k1/README.md](supermimic_k1/README.md) (get-up, walk). Export to ONNX with
`web_demo/tools/export_policies.py` (writes `web_demo/public/assets/`; copy the save ONNX into `gk_robot/assets/` for the robot).

## Install

| use | what you need |
|---|---|
| browser demo | Node ≥ 18 |
| robot program in sim, analysis tools | Python ≥ 3.10, `numpy mujoco onnxruntime matplotlib`; `imageio` (+ `imageio-ffmpeg`) for `--video`; `torch` for the export / parity tools |
| on the robot | the K1's stock Ubuntu 22.04 + ROS 2 Humble + Booster ROS 2 interface and SDK python binding; `onnxruntime` (installed by `upload_robot.sh` if missing) |
| LiDAR PC | Ubuntu 22.04, ROS 2 Humble, `ros-humble-rmw-cyclonedds-cpp`, Hesai ROS 2 driver, Node ≥ 18, `numpy` |
| training | NVIDIA GPU, the mjlab fork `mjlab_research` + official `supermimic` (see [supermimic_k1/README.md](supermimic_k1/README.md)); this repo's `k1_goalkeeper_mjlab` installed on top |

## Design notes

- **Policy observations are deployable by construction.** The save policy sees IMU (gyro, gravity), joints, last
  action and a **Kalman-filtered ball estimate expressed as a save-plane intercept** (y*, z*, t*, σ), with
  10 frames of history. It does not see the true ball state, and the KF runs the same in training, on the robot
  and in the page. The trunk position comes from IMU dead reckoning from a known start anchor.
- **Region mixture-of-experts actor.** Two experts (left/right) chosen from the predicted intercept. This
  avoids one network averaging the left and right dives.
- **Release detection instead of a smarter filter.** A hand throw accelerates the ball at tens of m/s². The
  detector waits until the recent points fit a free ballistic arc (χ² test with known gravity) and starts the KF
  from that fit. The cost is ~90 ms of latency at 20 Hz. The benefit is ~6 cm intercept error instead of metres.
- **Waiting pose.** In training the robot is pinned in the ready pose until the shot. On the real robot it waits
  in a straight-leg PD stand (`STAND_PVT`, vendor prepare gains) and switches to the policy at release. In sim this
  costs almost nothing in save rate (224 vs 227 saves / 240).
- **Get-up by tracking human motion, not free RL.** Our free-RL get-ups worked in sim but relied on the feet
  sliding (friction 0.8) and got stuck straddled on the real floor. The tracking student follows human-like
  references and stands at friction 0.8–1.5.

## Known issues and limits

- **Waiting stance on the real robot.** The robot occasionally tipped forward while waiting in the PD stand on
  soft ground (pure PD over a short foot). Not caused by the policy. An ankle-balance add-on is not included.
- **Fore/aft placement.** The policy has no "distance to save plane" input. Standing 15 cm off the home spot along
  x can't be compensated. Use the markers with `--pose require`, or place the robot carefully.
- **Get-up.** Side-lying starts are weak (the clips are prone or supine). On the real robot some attempts lose the
  reference and retry. Clip 06's right arm uses a flipped but equivalent pose (a retargeting artefact).
- **Walk-back** in the demo needs the LAFAN1-derived `walk_db` that you build yourself (not shipped). It stops within 5–10 cm (motion matching, not precise placement). On the real robot the
  program hands over to the vendor walking mode; walking back to the goal is not automated.
- **AMP motion library** for the save policy's style reward is not redistributable as-is. The training recipe
  needs you to rebuild it (`retarget_v2`). The GVHMR part came from goalkeeping videos that are not provided.
- The bundled LiDAR ball extractor (`web_demo/tools/jt128/perception`) is the in-house version this repo was
  developed with. The detection parameters (reflectivity ≥ 120, radius 0.115 m, cluster tolerance 0.08 m) assume a
  ball wrapped in retro-reflective material.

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
scene keep their own terms. See [NOTICE](NOTICE).
