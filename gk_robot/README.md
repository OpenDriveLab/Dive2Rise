# gk_robot: the on-robot program (save / get-up / save + get-up)

`gk_robot` runs the trained policies on a Booster K1. One Python program (`program.py` + `core.py` +
`getup.py` / `getup_track.py`) drives two interchangeable backends:

- `sim_backend.py`: MuJoCo, same compiled scene (`assets/k1_scene.mjb`) and PD law as the training env and the web demo;
- `booster_backend.py`: the real robot over ROS 2 (`/low_state` in, `joint_ctrl` LowCmd out) plus the Booster SDK
  (`B1LocoClient.ChangeMode` / `GetMode`).

Sim and robot share the same code path, so you can check every claim below in sim first. `fake_robot.py`
runs the real-backend code path on a PC without a robot.

Everything runs at 50 Hz on the robot CPU (ONNX Runtime, no GPU). Policies shipped in `assets/`:

| file | what | source |
|---|---|---|
| `goalkeeper.onnx` | save policy, default (`--save dr`) = `save_dr_14500`: oneshot2 fine-tuned with actuator domain randomisation, robust to the real arm lag | `k1_goalkeeper_mjlab/checkpoints/save_dr_14500/model_14500.pt` |
| `goalkeeper_oneshot2.onnx` | save policy, backup (`--save oneshot2`); same observation, action and gains | `k1_goalkeeper_mjlab/checkpoints/oneshot2_12999/model_12999.pt` |
| `getup_track.onnx` + `getup_ref.npz` | get-up, default (`--getup track`): sensor-only DAgger student of the SuperMimic teacher that tracks 6 BONES get-up clips, plus the reference clips | teacher `supermimic_k1/checkpoints/bones6_official_55k/`, student from `supermimic_k1/distill_getup.py` (only the ONNX is shipped) |
| `getup_static.onnx` | get-up, backup (`--getup static`): reference-free quasi-static get-up `Mjlab-Getup-K1-Static-NoHands` | `k1_goalkeeper_mjlab/checkpoints/getup_static_nohands_10248/model_10248.pt` (`python -m gk_robot.export_getup`) |
| `k1_scene.mjb`, `meta.json` | compiled MuJoCo scene of the goalkeeper training env + joint / actuator layout, default pose, gains | same files as in `web_demo/public/assets` |

Run all commands below from the repository root. The Python environment needs `numpy`, `onnxruntime` and `mujoco`,
plus `imageio` for videos, `matplotlib` for plots, and `torch` only for `export_getup` and the parity tools. The robot
itself needs only `numpy` + `onnxruntime` + the Booster ROS 2 interface / SDK (see [Robot setup](#robot-setup)).

## Tasks and state machines

`run.py --task` selects one of three flows:

| `--task` | flow | end |
|---|---|---|
| `save` | `stand` (STAND_PVT wait) → shot → `save` → robot down: `damp`; robot upright: `hold` (blend back to STAND_PVT) | 0.3 s after the save ends (real), 1 s (sim) |
| `getup` | robot lying on the floor → `settle` (joint damping ≥ 1 s until still, IMU check) → `getup` → stood up | see "After the get-up" |
| `save_getup` | `save`; if the robot is down afterwards → `settle` → `getup` → stood up | same as `getup` |

States (`program.py`):

- `stand`: STAND_PVT = joint PD with the vendor `prepare_state` gains (stiff legs). By default the arms stay in the
  vendor-stand pose (`--stand-arms hold`). `pvt` uses the STAND_PVT arms instead; with those, the real robot tipped
  forward. The save policy observes every tick here, so its 10-frame history is already filled when the ball comes.
- `save`: from the shot on, training gains, save policy at 50 Hz. The save lasts until the ball reaches the plane +
  `--post` s (max `--max-save` s).
- `hold`: save ended upright → blend to STAND_PVT over 1 s.
- `damp`: kp = 0, joint damping only (robot down after a save without get-up, fell while waiting, or get-up gave up).
- `settle`: get-up phase 1 (training: 50 steps of damping after a drop). Target = current q (pure joint damping) for
  at least 1 s, then until still (at most 2 s more). At the end, the program compares the gravity direction from the
  IMU attitude (rpy) with the one from the accelerometer. A difference > 0.3 means no get-up (→ `damp`). This catches a
  bad attitude solution near pitch ±90°, when the robot lies on its front.
- `getup`: the get-up policy (below). At most 3 attempts in total (1 in `--shadow`), then → `damp`.

### After the get-up (`--after-up`)

- `walk` (default for `getup` / `save_getup`): as soon as the robot counts as up, the program leaves custom mode for the
  vendor locomotion (`kPrepare` → `kWalking`, `Move(0, 0, 0)`). It then logs the IMU for `--after-up-log` s (default 5)
  and exits **with the robot standing in kWalking**. Stop it with the remote or `ChangeMode(kDamping)`. With the track
  get-up, "up" is decided before the clip ends: reference trunk height ≥ `--handoff-z` (0.45 m), tilt < 18° and
  |gyro| < `--handoff-gyro` (0.5 rad/s), all held for `--up-still` s (0.2). In 46 sim drops this switched a median
  3.7 s before the clip end, with the trunk at 0.50–0.55 m and both feet down. It never switched during a failing
  attempt. If the hand-off fails, the run goes to damping.
- `damp` (default for `save`): the save task ends 0.3 s after the save, then damping. For the get-up tasks with
  `--after-up damp`: blend into STAND_PVT, hold `--final-hold` s (default 3), then damping.

### Safety

- Every other way a `--live` run ends goes through the same shutdown: normal end without hand-off, Ctrl-C,
  SIGTERM / SIGHUP (`kill`, a dropped ssh session), an exception, or `/low_state` stale for 100 ms. The program
  sends a damping command (kp = 0) for 1 s, then calls `ChangeMode(kDamping)`, then exits. The two steps are
  independent, so the robot still ends in kDamping if `/low_state` has died. Damping comes first; logging and the
  end-of-run clock probe run only afterwards.
- A stop request (Ctrl-C / SIGTERM) during the hand-off to the vendor walking mode aborts the hand-off and goes to
  damping; an exception inside the hand-off does the same.
- If someone switches the robot to a vendor mode with the remote during the run, the program leaves it in that mode.
- **Damping means the robot collapses. Always use a safety rope**, slack enough for the robot to lie flat in get-up
  tests. Keep 1 m around the robot clear, and run every new configuration in `--shadow` mode first.
- `--task getup` enters custom mode holding pure damping (kp = 0), so nothing jumps at the switch. If the firmware
  refuses kDamping → kCustom while the robot is lying down, `enter_custom` raises after 5 attempts. During the
  attempts it only streams the hold command (damping gains when lying), and if the mode can't be read and custom was
  never confirmed, the stop path does not switch the robot to kDamping. If no `joint_ctrl` subscriber appears within
  10 s it raises before sending anything.
- Before the first command, the real backend waits until `/low_state` has run for 3 s without a gap > 50 ms. The
  stream can stall for up to ~0.3 s right after a new DDS participant joins.

## Save policy and ball

- `core.py` is a line-by-line port of `web_demo/public/js/goalkeeper.js`: ball KF, IMU dead reckoning, intercept, the
  78-dim × 10-frame observation history, and the same random number generator.
- `program.py` matches the web director with `armed: 'pvt', pose: 'stand', hist: 'live'`: the robot waits in STAND_PVT,
  and at the shot the program switches to the training gains and hands control to the save policy.
- `--ball virtual` (default): an analytic ball (drag-free projectile) with the training measurement noise (`--noise 1`).
  Shots use the field frame: robot home = origin, +x towards the shooter, y < 0 = the robot's right. Give the crossing
  point on the save plane with `--y --z` and the flight time with `--flight` (s); defaults y = −0.5, z = 0.5, 0.85 s.
  Set the start with `--start-x/-y/-z`. In sim the shot fires after `--wait` s; on the robot, press Enter or pass
  `--auto-fire S`.
- The IMU anchor is home + the standing trunk height `--z-stand` (0.55 m; 0.550 measured in sim). Yaw 0 = the heading
  at start.
- `--ball live`: the real ball from the LiDAR (next section).

## Get-up policies

### track (default, `getup_track.py`)

- Sensor-only DAgger student of `bones6_official_55k`. The teacher needs the true trunk height and velocity, so it
  cannot run on the robot. Student training: `supermimic_k1/distill_getup.py` (wide DR, pushes, 1-step delay on actions
  and joint observations, IMU bias; 40% of starts from a bank of post-save falls, 10% random drops).
- Input 1220 = history 720 + goal 500:
  - history: 10 frames × 72 (gravity, gyro, q − default, dq, last action). The order differs from the static policy.
  - goal: reference joint position / velocity at t, t+5, …, t+45 (440), plus the reference trunk orientation relative
    to the robot for the same frames as rot6d (60).

  The reference heading is re-aligned to the robot's ZYX yaw every step, so neither IMU yaw drift nor the robot's
  position on the field enters the input.
- Reference: `assets/getup_ref.npz` (the training MotionLoader output; same data as `web_demo/public/assets/getup_db.bin`).
- Start: motion matching, same as the training `fall_starts.Matcher`.
  - Candidates: reference frames with trunk z < 0.25 m and > 50 frames left in the clip.
  - Cost: 3·|g_b − g_ref|² + |q − q_ref|²/22. There is no height term: the robot cannot measure its height, and
    training did not use it either.
  - Matching happens once, at the end of settle. The student starts with a fresh history and last action = 0, as in
    training. The reference then advances 1 frame per step and stops at the clip's last frame.
- Action: training `JointPositionAction`, target = default + action_scale·a, one fixed target per 20 ms, training kp/kd.
  `--getup-cmd` has no effect on track.
- Failure: |g_z − g_z_ref| > 0.8 for more than 10 consecutive steps, which is training's anchor-orientation termination. The height
  termination cannot be evaluated on the robot. On failure: settle again and re-match.
- Stood up (with `--after-up damp`): reference finished + gravity z < −0.95 + still for 0.5 s. There is no leg-pose
  test because the clips end up to 0.42 rad off the default pose.
- Sim physics: the SuperMimic env uses pyramidal cone / impratio 1, the goalkeeper env elliptic / 10. During settle and
  getup, `prog.physics` returns the SuperMimic options, and the sim backend switches every step.
- Inference: 0.19 ms/step on a laptop CPU (static: 0.025 ms).

### static (`--getup static`, `getup.py`)

- `Mjlab-Getup-K1-Static-NoHands` model_10248, exported with `python -m gk_robot.export_getup` (ONNX vs torch ≤ 6e-6).
  Quasi-static: it only rises once the COM is ≥ 3 cm inside the feet, at ≤ 0.25 m/s.
- Observation (72, one frame, no normaliser): gyro, IMU gravity, q − default, dq, last action.
- Action: in training the joint target is `current q + 0.15·a`, re-evaluated at every 5 ms physics sub-step. Over the
  20 ms step that is a constant torque `kp·0.15·a − kd·dq`, not a fixed position target. `--getup-cmd`:
  - `rel` (default): a 200 Hz thread re-sends `q + 0.15·a` using the newest `/low_state` q. This is the training law.
  - `tau`: kp = 0, feed-forward `tau = kp·0.15·a`. Mathematically identical, but relies on the drivers' tau field;
    never run on the robot.
  - `pos`: `q + 0.15·a`, sent once per 50 Hz step and held.
- Stood up: gravity z < −0.95, every leg joint within 0.35 rad of the stand pose, gyro < 0.5, |dq| < 1.0, held for
  0.5 s. An attempt longer than 12 s, or a fall during the STAND_PVT hold, counts as failed.
- Known issue on the real robot: the policy rises with its feet sliding apart. On a high-friction floor it gets stuck
  in a wide straddle; `tools/real_init_track.py` reproduces this in sim at μ ≥ 1.2. That is why track is the default.

## Live LiDAR ball (`--ball live`)

```
LiDAR PC: web_demo/tools/jt128/jt128_web_ball_node.py --robot-udp <robot-ip>:9872   raw ball centres (field frame, LiDAR stamp)
  └─ UDP ─▶ robot: live_link.py (:9872) ─▶ balllink.py BallTrack (release detection + KF)
              └─ release while the program waits in STAND_PVT ─▶ core.fire_external ─▶ save policy
```

- `balllink.py` is a line-by-line port of the web demo's `balllink.js`:
  - release detection: least-squares ballistic fit with known gravity + χ² test;
  - a time-stamped KF;
  - an NIS gate that re-segments the track after a bounce or deflection.

  `core.fire_external` / `_update_external_tracker` mirror the functions of the same name in `goalkeeper.js`.
- Clock (same as the page's `BallFeed`): the first message after each pause (> 1 s without data) sets the offset
  "robot clock − LiDAR clock", which then stays fixed. `--ball-latency S` makes every point S seconds older (default 0,
  as on the page). `--ball-sigma` (default 0.03 m) is the measurement noise used by the release test and the KF.
- The web page keeps working: the ball node sends the same messages to the page (:9870) and to the robot.
- Latency fields. Each ball message carries:
  - `tw`: LiDAR PC send time (wall clock);
  - `pr`: ball node processing time (ms);
  - `ag`: LiDAR PC receive time − LiDAR capture stamp (ms); meaningful only if the LiDAR clock is synced to the LiDAR PC.

  At start and end, the robot measures its clock offset to the LiDAR PC with UDP round trips to `udp_echo.py` (:9873)
  on `--clock-host`. The default `192.168.10.101` is the LiDAR PC's address on the robot network; `''` turns the probe
  off. With the offset, the one-way LiDAR PC → robot latency can be computed. The robot also logs when each message
  arrived and which tick used it.
- `--listen-port` (default 9872) receives both ball and `robot_pose` messages.

### Robot pose from LiDAR markers (optional)

- With `--robot-pose`, the ball node also matches 3 reflective markers against a template saved on the web page and
  sends `robot_pose` messages (`web_demo/tools/jt128/robot_pose.py`). Synthetic test with a ball and clutter nearby:
  300/300 correct, median position error 0.3 cm, heading error 0.7°. Marker placement (recommended trunk points, and the
  head + shoulders set we used on the real robot): `docs/lidar_setup.md` §6. The get-up does not need the pose.
- `--pose use`: the program takes the marker pose once, after it has been steady for `--pose-lock-s` (2 s, spread <
  `--pose-lock-xy` 2 cm / `--pose-lock-yaw` 2°), then freezes it; it anchors the IMU and the heading. Poses more than
  `--pose-max-dyaw` (60°) from the home yaw are rejected as flipped fits.
- `--pose require`: as `use`, and additionally no shot unless the robot stands within `--pose-tol` (0.10 m) /
  `--pose-yaw-tol` (8°) of home.
- `--home X Y YAW_DEG`: where the robot stands in the LiDAR field frame, tape-measured, for a robot the LiDAR cannot
  see. With `--pose use|require`, the markers override it once seen, and `--pose-tol` is checked against it.
- The save plane follows the robot: plane = start x + 0.1 m (`core.plane_x`; in training the robot is at 0 and the
  plane at 0.1). The release gates (`balllink.anchor_track`), the IMU anchor and the sim goal line move with it. In
  sim, moving robot and throws together by 0.5 m, 1.0 m or (0.5, 0.3) m gives the same 17/20 saves as at the origin.
- If the robot stands further forward but the thrower does not move, the ball crosses the plane earlier and higher:
  17/20 at the origin, 15/20 at 0.3 m forward, 10/20 at 0.6 m forward. Avoid standing forward.
- Telling the program the pose vs not (`run_live_sim --offset ... --pose known|none`, saves out of 40 throws):

  | robot offset | pose known | pose not known |
  |---|---|---|
  | 15 cm sideways | 34 | 27 |
  | 10° heading | 32 | 29 |
  | 15 cm forward / back | 25 | 25 |

  The forward/back offset cannot be compensated because the policy does not observe its distance to the plane; only
  the `--pose require` check helps there.
- Log json: `home_used`, `plane_x`, `pose_used`, every received point (`live_meas`) and every release / re-segment
  event (`live_events`). These can be replayed.

## Arm-lag calibration (sim only)

`tools/arm_replay.py` replays the real save logs open-loop in MuJoCo. The real arms arrive 40–100 ms later than in
sim; the legs ~20 ms (one control tick). Best fit: 1 tick command delay + arm armature 0.01 (model: 0.001) + arm
friction loss 0.2 N·m, which cuts the arm rms error from 0.117 to 0.043 rad. `MujocoBackend.calibrate_arms` applies it:

- `run_sim --calib`, optionally with `--arm-armature`, `--arm-friction`, `--cmd-delay` (ticks), and the deploy-side
  arm gain scales `--arm-kp-scale` / `--arm-kd-scale`;
- `tools/save_dr_eval.py` scores policies side by side in the nominal and the calibrated sim.

| policy | misses, nominal sim (seed 11 / 23) | misses, calibrated sim (seed 11 / 23) |
|---|---|---|
| oneshot2 | 5 / 1 | 21 / 25 |
| save_dr_14500 (default) | 3 / 2 | **0 / 1** |

200 shots in the effective save region per seed. Caveat: the fitted arm parameters lie inside save_dr's training
randomisation, so for save_dr this test is in-distribution and optimistic. Result files: `results/save_dr_wide/res_*.json`.

## Robot setup

The robot needs:

- Python 3 with `numpy` and `onnxruntime` (`upload_robot.sh` installs onnxruntime if it is missing);
- the Booster ROS 2 interface (`rclpy`, `booster_interface`);
- a Booster SDK Python binding with `GetMode` / `GetStatus` (SDK 1.7.1). On our K1 the default binding in `/usr/local`
  lacks them; the one in `/opt/booster/python3/site-packages` has them.

Upload from a PC that can reach the robot over ssh:

```bash
gk_robot/upload_robot.sh          # code + all policies -> ~/gk_robot_deploy on the robot, md5 check, self-test on both sides
gk_robot/upload_robot.sh pull     # robot logs -> gk_robot/logs/real/
```

Environment variables (details in the script header):

- `K1_ROBOT_HOST` (default `booster@192.168.10.102`)
- `K1_DEST` (default `gk_robot_deploy`)
- `K1_JUMP_HOST`, e.g. `user@lidar-pc`, to hop through a machine on the robot network
- `PY`, `PIP_INDEX`

On the robot (`ssh $K1_ROBOT_HOST`):

```bash
source /opt/booster/BoosterRos2Interface/install/setup.bash
export PYTHONPATH=/opt/booster/python3/site-packages:$PYTHONPATH   # SDK with GetMode/GetStatus; append, don't overwrite (rclpy)
cd ~/gk_robot_deploy
python3 -m gk_robot.sdk_probe         # read-only: which SDK binding, robot mode. Run this once first.
```

## Running on the robot: shadow → live

`--shadow` reads the sensors, runs the whole program and logs it, but publishes nothing and never changes the mode.
`--live` enters custom mode and **moves the robot**. Run every step in shadow first.

```bash
# ---- save (robot standing in the vendor stand, kPrepare)
python3 -m gk_robot.run --backend real --shadow --out logs/real_shadow                    # Enter = shot, nothing moves
python3 -m gk_robot.run --backend real --live --out logs/real_save --y -0.5 --z 0.5       # ramp into STAND_PVT, Enter = shot. Safety rope!

# ---- get-up: robot lying on the floor in vendor damping (prone, supine or on its side), 1 m clear around it
python3 -m gk_robot.run --backend real --shadow --task getup --out logs/real_getup_shadow  # logs the policy output + IMU check
python3 -m gk_robot.run --backend real --live --task getup --out logs/real_getup          # rope slack enough to lie flat

# ---- save + get-up
python3 -m gk_robot.run --backend real --live --task save_getup --out logs/real_save_getup --y -0.5 --z 0.5

# ---- live LiDAR ball (start the ball node on the LiDAR PC with --robot-udp <robot-ip>:9872, see web_demo/tools/jt128)
python3 -m gk_robot.run --backend real --shadow --ball live --out logs/real_live_shadow       # throw, see what it would do
python3 -m gk_robot.run --backend real --shadow --ball live --repeat --out logs/real_live_rep # keep recording throws until Ctrl-C
python3 -m gk_robot.run --backend real --live --ball live --out logs/real_live_save
python3 -m gk_robot.run --backend real --live --ball live --task save_getup --pose use --out logs/real_live_sg
```

Other options:

- `--save dr|oneshot2`, `--getup track|static`, `--getup-cmd rel|tau|pos` (static only), `--after-up walk|damp`,
  `--final-hold S`
- `--ramp S`: time to ramp from the current joints into STAND_PVT (default 2)
- `--wait S`: minimum STAND_PVT time before a shot
- `--noise 0|1`, `--max-s S`
- `--net IP`: SDK network interface address (default 127.0.0.1)

Ctrl-C at any time → damping → kDamping.

## Simulation

```bash
# save, one shot + video (default shot y=-0.5 z=0.5)
MUJOCO_GL=egl python -m gk_robot.run --backend sim --out gk_robot/logs/sim_save --video
MUJOCO_GL=egl python -m gk_robot.run --backend sim --y -1.0 --z 0.6 --out gk_robot/logs/sim_save_far --video
# get-up from a random / prone / supine drop, or from the first tick (IMU rpy + joints) of a real log
MUJOCO_GL=egl python -m gk_robot.run --backend sim --task getup --fall prone --out gk_robot/logs/sim_getup --video
python -m gk_robot.run --backend sim --task getup --init-from gk_robot/logs/real/getup_layup --out gk_robot/logs/sim_getup_match
# save + get-up
MUJOCO_GL=egl python -m gk_robot.run --backend sim --task save_getup --y -0.8 --z 0.4 --out gk_robot/logs/sim_save_getup --video
# batches
python -m gk_robot.run_sim --episodes 40 --seed 3 --out /tmp/save.json            # save rate, judged like the web page
python -m gk_robot.run_sim --episodes 40 --calib --out /tmp/save_calib.json       # ... in the arm-lag-calibrated sim
python -m gk_robot.run_getup_sim --task getup --episodes 100 [--getup static --cmd rel] [--fall prone]
python -m gk_robot.run_getup_sim --task save_getup --episodes 60
python -m gk_robot.tools.save_dr_eval --episodes 200 \
    --policy oneshot2=gk_robot/assets/goalkeeper_oneshot2.onnx --policy save_dr=gk_robot/assets/goalkeeper.onnx [--shots wide]
# live ball in sim: synthetic hand throws (node) -> BallTrack -> program -> sim save
node gk_robot/tools/throws_dump.mjs /tmp/throws20.json 40 20 1         # <out> <n> <rate Hz> <seed>
python -m gk_robot.run_live_sim /tmp/throws20.json [--offset 0.15 -0.1 8 --pose known|none]
node gk_robot/tools/throws_grid.mjs /tmp/grid 8 20                     # grid over release distance x flight time
# real-backend code path without a robot (fake rclpy / booster_interface / SDK, MuJoCo robot in real time)
python -m gk_robot.fake_robot --scenario lying -- --backend real --live --task getup --out /tmp/fake_getup
python -m gk_robot.fake_robot --scenario standing -- --backend real --live --task save_getup --auto-fire 4 --out /tmp/fake_sg
# ... with the live ball: fake robot in one terminal, the synthetic LiDAR sender in another
python -m gk_robot.fake_robot --scenario standing -- --backend real --live --ball live --clock-host '' --out /tmp/fake_live
python -m gk_robot.send_live /tmp/throws20.json --index 3 --no-pose
```

`fake_robot.py` also takes `--drop-state-at S` (stop `/low_state`) and `--remote-prepare-at S` (simulate the remote
taking over) to test the stop paths. `--video` needs `MUJOCO_GL=egl` (or another offscreen GL) and `imageio`.

## Logs

Every run writes `<out>.npz` + `<out>.json`. The npz has one row per 50 Hz tick:

- `t`, `state` (index into `stand / save / hold / damp / settle / getup`), `mono`, `loop_s` (loop time)
- IMU `rpy`, `gyro`, `acc`; joints `q`, `dq`, `tau`; real only: `state_age` (`/low_state` age)
- commands `cmd_q`, `cmd_kp`, `cmd_kd`, `cmd_rel`, `cmd_tau`
- save policy observation frame `frame` (78) and `action`; get-up `getup_obs` (72), `getup_action`, `getup_ref` (reference frame)
- KF `kf_intercept`, `kf_sigma`, `kf_plane`, `kf_ready`; `track_phase`, `pose_est`
- sim only: `root_pos`, `root_quat`, `ball`

The json has:

- the arguments, `status`, the shot and its solution;
- `getup_attempts` and `getup_log` (per attempt: result `up / timeout / lost_ref / imu_check`, time, IMU check values,
  motion-matching clip / frame / cost);
- `rel_stats` (200 Hz thread: sends, and skips because `/low_state` was stale), `after_up`;
- for the live ball: `live_meas`, `live_events`, `live_link` stats, `clock`, `pose_used`, `home_used`, `plane_x`.

## Analysis tools

```bash
# sim vs real: plots of all 22 joints (measured + command), IMU / action / KF / loop time, and RMS per time window
python -m gk_robot.run --backend sim --noise 0 --y -0.8 --z 0.3 --out gk_robot/logs/sim_s_r_low
python -m gk_robot.compare_logs gk_robot/logs/sim_s_r_low gk_robot/logs/real/s_r_low --out gk_robot/logs/cmp_s_r_low
# get-up: start the sim from the real log's first tick, then compare aligned at the get-up start
python -m gk_robot.run --backend sim --task getup --init-from gk_robot/logs/real/getup_layup --out gk_robot/logs/sim_getup_match
python -m gk_robot.compare_logs gk_robot/logs/sim_getup_match gk_robot/logs/real/getup_layup --out gk_robot/logs/cmp_getup
MUJOCO_GL=egl python -m gk_robot.tools.replay_compare gk_robot/logs/real/getup_layup gk_robot/logs/sim_getup_match \
    --labels real sim --out gk_robot/logs/cmp_getup.mp4     # side-by-side kinematic replay video
# live ball: LiDAR rate, latency per stage (median / p90 / max), per throw release delay and KF intercept error
python -m gk_robot.analyze_live gk_robot/logs/real/real_live_save4 --png gk_robot/logs/real_live_save4.png
# real ball recordings (web page "Record" jsonl, ball node logs, or run.py live logs) -> throws file for run_live_sim
python -m gk_robot.recording_to_throws gk_robot/logs/real/real_live_save4.json -o /tmp/real_throws.json
# arm lag: open-loop replay of the shipped real save logs
python -m gk_robot.tools.arm_replay report        # per-joint travel and lag in ticks
python -m gk_robot.tools.arm_replay fit           # grid search delay x arm armature x arm friction
# track get-up from the real lying states (end of settle in logs/real/*getup*) at several foot frictions
python -m gk_robot.tools.real_init_track [--mu 0.8,1.2,1.5] [--getup track|static] [--delay]
# bank of post-save lying states (sim + real logs) for the get-up student's start distribution
python -m gk_robot.tools.dump_save_falls --shots 2000 --workers 8 --out /tmp/save_falls.npz \
    --real gk_robot/logs/real/{v_save,v_save_n0,s_r_high,s_r_low,getup_layup,getup_laydown2}
```

`compare_logs` writes `<out>_joints.png`, `<out>_imu.png` and `<out>.txt`. The time windows are standing, save 0–1 s
and 1–2 s for save logs, and settle, get-up 0–1 / 1–2 / 2–3 s for get-up logs.

Parity checks against the training code (these need the training packages; see the top-level docs):

```bash
python -m gk_robot.check_getup_track_parity --dump <parity.npz>   # dump made by supermimic_k1/dump_getup_parity.py on a GPU (not shipped, ~145 MB)
python -m gk_robot.check_getup_parity --envs 32 --steps 400       # static get-up vs the mjlab env (needs k1_goalkeeper_mjlab + torch)
node gk_robot/tools/balllink_dump.mjs /tmp/balllink_js.json 40 && python -m gk_robot.check_balllink_parity /tmp/balllink_js.json
```

## Example real-robot logs (`logs/real/`)

| log | what |
|---|---|
| `v_save`, `v_save_n0`, `s_r_low`, `s_r_high` | live saves with a virtual ball (y/z = −0.5/0.5 with and without noise, −0.8/0.3, −0.3/0.8), from an older program version; input of the arm-lag study |
| `getup_laydown2` | live track get-up from prone (stood up after 8.1 s; matched `bones_02`, cost 0.17) |
| `getup_layup` | live track get-up from supine (stood up after 6.7 s; matched `bones_03`, cost 0.10) |
| `getup_shadow_prone` | shadow track get-up from prone (the robot does not move, so it loses the reference: `lost_ref`) |
| `real_live_save4` | live save with the real LiDAR ball |
| `pose_save22` | live save + get-up with the real LiDAR ball, marker pose locked, hand-off to kWalking after the get-up (4.4 s) |

## Verification

Everything here ran on a laptop CPU, except the sections marked **real**.

### Real robot vs sim, virtual ball (real, 2026-12-11)

Same shot and parameters in sim and on the robot, `--noise 0`, aligned at the shot (the ball crosses the plane at
≈ 0.85 s). Columns:

- joint diff: RMS over the 22 joints (rad);
- attitude: max roll / pitch difference (rad);
- tracking: RMS(command − measured), sim / real.

| shot (log) | joint diff 0–0.5 s | joint diff 0–1 s | attitude 0–1 s | tracking 0–1 s | joint diff 1–2 s |
|---|---|---|---|---|---|
| y −0.5 z 0.5 (`v_save_n0`) | 0.12 | 0.14 | 0.25 | 0.30 / 0.34 | 0.35 |
| y −0.3 z 0.8 (`s_r_high`) | 0.09 | 0.12 | 0.34 | 0.27 / 0.29 | 0.44 |
| y −0.8 z 0.3 (`s_r_low`) | 0.17 | 0.29 | 0.22 | 0.57 / 0.63 | 0.61 |

Until the ball crosses the plane, the real save matches sim in direction, body pose and legs; most of the difference is
in the arms (hence the arm-lag study). After ~1 s both robots are on the ground, and contact makes them diverge. With
noise on, sim and real fire at different ticks and draw different random numbers, so compare with `--noise 0`. Real
loop timing: max 26–27 ms (median 19.9 ms); `/low_state` age max 1.3–8 ms.

### Real get-ups (real, 2026-12-14 and 2026-12-16)

The track get-up stood up on the first attempt from prone (`getup_laydown2`, 8.1 s) and from supine (`getup_layup`,
6.7 s). In `pose_save22` the robot saved a real LiDAR ball, got up and was handed off to kWalking. The static policy got
stuck in a straddle on the real floor (2026-12-11, logs not shipped); `tools/real_init_track.py` reproduces that in sim
at μ ≥ 1.2.

### Track get-up vs the training env (`check_getup_track_parity.py`)

Reference data: on a GPU, `supermimic_k1/dump_getup_parity.py` runs the training code (`GetupTeacher.act_goal` +
student .pt, play config, no noise / delay, DR fixed to the MJB nominal values) from 64 post-save fall starts.

| item | result |
|---|---|
| matched frame | 64/64 identical |
| observation gravity / gyro / q / dq / action | ≤ 2e-6 / 2e-6 / 0 / 0 / 0 |
| goal | p99 1.6e-6, max 1e-4 |
| ONNX vs .pt | ≤ 3.4e-6 |
| actions, whole chain replayed step by step | max 2.5e-5 |
| one physics step (fixed target, SuperMimic solver) | joints p50 1.5e-7, p90 3.5e-5 rad, max 0.12 (contact events) |
| closed-loop success | 62/64, training env 62/64 (one different episode each) |

A quirk of the training code: after `fall_starts.place`, `env.get_observations()` still returns the observation of the
pre-placement reset state. So in training and eval, the student's first history (all 10 frames) and goal are wrong;
they are flushed after 10 steps. The comparison skips t = 0. This program uses the correct first frame.

### Track get-up, program closed loop in sim (`run_getup_sim.py`)

Success = the program reports "stood up" and, at the end of the final hold, the true trunk height is ≥ 0.50 m with
tilt < 15°.

| scenario | success | first attempt | time to up p50 / max |
|---|---|---|---|
| training-style random drops × 100 | **97/100** | 78 | 7.2–7.8 / 9.1 s |
| prone × 30 / supine × 30 | 30/30 / 30/30 | 30 / 30 | 8.7 / 6.2 s |
| save + get-up × 60 | **60/60** | 59 | 6.4–7.1 / 9.1 s |

In the 3 random-drop failures, all 3 attempts lost the reference mid-rise (clip progress 0.35–0.67). Static scores
100/100 here and is faster, but track follows a human-like reference and does not rely on the feet sliding.

The student in its own training env: post-save starts at μ = 1: 97.3%; wide DR: 89.1%; wide DR + delay: 82.1%; random
drops: 81.4%. Starts lying on the side almost always fail.

From real lying states (`tools/real_init_track.py`, end of settle in 6 real get-up logs of 2026-12-11, IMU attitude +
joints):

- matching cost on real sensors: 0.12–0.88 (sim random drops: median 1.35);
- track at μ = 0.8 / 1.2 / 1.5: 6/6 each, all on the first attempt; also 18/18 with every command one step late;
- static at μ ≥ 1.2: 0/6, stuck in a straddle (hip roll 0.8–1.6).

The release ships 3 other real get-up logs (2026-12-14). On those, the default run of `tools/real_init_track.py`
gives matching costs 0.10 / 0.17 / 0.24 and track stands up 3/3 at every μ (0.8 / 1.2 / 1.5), all on the first
attempt. `results/real_init_*.json` holds the 2026-12-11 run.

### Static get-up (2026-12-11)

`check_getup_parity.py`: 32 × 400 steps in the mjlab training env (play config, no noise, no DR), from random drops.
Every state is put into this program's MuJoCo backend and read back through robot-like sensors (IMU rpy → gravity,
gyro, encoders):

| item | result |
|---|---|
| observation vs mjlab | gyro ≤ 4e-6, gravity ≤ 1.7e-4 (float near pitch ±90°), q / dq / action identical |
| one control step from the same state, `rel` | joints p50 1.7e-7, p90 8e-7 rad; max 0.037 (contact events, mujoco_warp vs C MuJoCo) |
| same, `pos` | joints p50 2.6e-5, p90 2.6e-3 rad (the fixed target differs from training) |
| mjlab's own success | 32/32 |

Program closed loop (`run_getup_sim.py --getup static`):

| scenario | command | success | first attempt | time to up p50 / max |
|---|---|---|---|---|
| random drops × 100 | rel | **100/100** | 97 | 2.6 / 11.6 s |
| prone × 30 | rel | 30/30 | 30 | 2.3 s |
| supine × 30 | rel | 30/30 | 30 | 2.6 s |
| random × 20 | tau | 20/20 | 19 | 2.5 / 3.7 s |
| random × 50 | pos | 50/50 | 47 | 2.7 / 6.1 s |
| save + get-up × 60 (effective region) | rel | **60/60** | 60 | 2.5 / 2.8 s |

Of those 60 shots: 56 saves, 2 goals, 2 wide; all 60 ended on the ground. Peak torque: random drops reach the motor
limit (ratio 1.0); prone / supine peak at 0.67 / 0.72.

### Real-backend code path (`fake_robot.py`)

| case | result |
|---|---|
| `--live --task getup` | custom mode (confirmed by GetMode) → settle → match → stood up (2.9 s) → hand-off kPrepare → kWalking, robot left standing (trunk 0.55 m, tilt 0.4°) |
| `--live --task save_getup --auto-fire 4` | ramp → shot → save, falls → get-up (4.6 s) → hand-off to kWalking |
| `--live --task getup --after-up damp` | settle → match `bones_03` +92 → stood up in 4.78 s → STAND_PVT → damping → kDamping |
| `--live --task save --auto-fire 4` | ramp → shot → save → damping → kDamping |
| `--shadow --task getup` | no command at all (n_cmd = 0), full log |
| Ctrl-C during the get-up | damping → kDamping, log status `ctrl-c` |
| `/low_state` drops during the get-up (`--drop-state-at 3`) | `/low_state stale (108 ms)` error → damping → kDamping |
| sim started from the fake robot's log (`--init-from`) | same time to stand, joint RMS diff ≈ 0.01 rad |

Not verified on the robot: the `tau` command mode, and starts lying on the side.

### Live ball

| check | result |
|---|---|
| `check_balllink_parity.py`: Python vs JS on the same 160 synthetic hand throws (10/15/20/30 Hz, 7640 points) | phases, events and per-point labels identical; KF mean, covariance, intercept ≤ 4e-15 |
| `run_live_sim.py`: throws into the effective region → BallTrack → program (STAND_PVT wait) → sim save, 40 throws | 20 Hz: 36 saves, 3 goals, 1 wide; 10 Hz: 32 / 7 / 1. Median release detection delay 89 ms (20 Hz) / 240 ms (10 Hz) |
| `fake_robot` + `send_live.py` (UDP, clock mapping, custom mode) | 45–47 points received → save starts ~110 ms after release; with `save_getup` it gets up afterwards |
| `analyze_live` on fake data (`send_live --synced`) | LiDAR PC → robot 0.15 ms (same host); wait for the control tick median 9.6 ms; release detection 100 ms; KF intercept error 31 cm at the start of the save, 7 cm 0.4 s before the plane, 1 cm 0.2 s before |

The web page's `test:live` scores 22 saves + 4 body blocks out of 30 at 20 Hz, but it waits pinned in place. This
program waits standing in STAND_PVT with a different shot distribution, so the numbers are not directly comparable.

## Files

| file | role |
|---|---|
| `run.py` | entry point: one run, sim or real, with logging |
| `program.py` | backend-agnostic state machine (`SaveProgram`), STAND_PVT, program config |
| `core.py` | save-policy core (port of `goalkeeper.js`): observation, KF, virtual ball, shot sampling |
| `getup.py`, `getup_track.py` | static and track get-up cores |
| `sim_backend.py`, `booster_backend.py`, `fake_robot.py` | MuJoCo backend, real backend, fake robot for the real code path |
| `balllink.py`, `live_link.py`, `send_live.py` | release detection + KF, UDP receiver + clock probe, synthetic LiDAR sender |
| `estimator.py` | trunk height from forward kinematics (port of `web_demo/public/js/estimator.js`; used by `tools/dump_save_falls.py`) |
| `run_sim.py`, `run_getup_sim.py`, `run_live_sim.py` | batch evaluation in sim |
| `compare_logs.py`, `analyze_live.py`, `recording_to_throws.py`, `tools/` | analysis |
| `check_*_parity.py`, `tools/*.mjs` | parity with the training code / web demo, synthetic throws |
| `export_getup.py`, `sdk_probe.py`, `upload_robot.sh` | export, SDK probe, deployment |
| `results/` | small result files behind the tables above (get-up batches, parity summaries, live-ball runs, save_dr scores) |
