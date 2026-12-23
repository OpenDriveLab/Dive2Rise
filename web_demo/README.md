# Web demo: G1 kicks, K1 saves (MuJoCo WASM)

| page | what |
|---|---|
| `/` (`index.html`) | a Unitree G1 running the [RoboNaldo](https://opendrivelab.com/RoboNaldo/) free-kick policy shoots at our K1, which saves, gets up and walks back |
| `/k1.html` | K1 only: balls are launched at it directly; also live LiDAR input (`?live=1`) and the estimator experiment (`?est=`) |

The big button at the top of the panel switches between them. `/?live=1` and `/?est=…` redirect to `k1.html`.

The whole loop runs in the browser: physics is the official MuJoCo 4.0.1 WASM build, the policies run in
onnxruntime-web. No GPU and no Python backend are needed.

```bash
cd web_demo
npm install          # @mujoco/mujoco 4.0.1, onnxruntime-web, three
npm run vendor       # copy the runtime files into public/vendor (the page is fully static)
npm run serve        # http://localhost:8000/  (K1 only: /k1.html)
npm test             # the full loop headless in Node (same JS as the page), prints statistics
```

Open the page via `localhost` (a secure context): `serve.mjs` sends COOP/COEP headers so the page is
cross-origin isolated and onnxruntime-web can use wasm threads. Over plain `http://<other-host>:8000` the page
still works, but single-threaded (the top of the event log shows the thread count).

Everything in `public/assets/` is shipped pre-built (MuJoCo scene, four ONNX policies: save, save fallback, get-up, walk; the get-up
motion-matching database, the pitch model) **except the walk database `walk_db.bin` / `walk_db.json`**. It is
built from LAFAN1, whose licence (CC BY-NC-ND 4.0) does not allow us to redistribute it. Without it the demo
still runs save → get-up, and after getting up the robot is moved back to its spot kinematically (the log
says `walk_db not installed`). To get the real walk-back, build it yourself
(see [Building the walk database](#building-the-walk-database-lafan1)).

### Building the walk database (LAFAN1)

1. Download LAFAN1 and build the walk clips into `supermimic_k1/motions/{lafan_walk,lafan_walk_mirror,lafan_walk_stand}`
   as described in [`retarget_v2/README.md`](../retarget_v2/README.md) §3 (LAFAN1 walk clips).
2. From the repository root (CPU is enough, same Python env as in
   [Regenerating the assets](#regenerating-the-assets); it also needs `supermimic_k1/motions/bones6`, §2 there):
   ```bash
   python web_demo/tools/export_motions.py    # writes public/assets/getup_db.* and walk_db.*
   ```
We checked that this reproduces our `walk_db.bin` and `getup_db.bin` byte for byte from the clips the
`retarget_v2` steps produce, and that the headless loop then walks back (3/3, stopping 4–7 cm from the spot).
The walk policy itself is shipped as `walk.onnx`; its training checkpoint is not (retrain with
`supermimic_k1/run_lafan_walk_official.sh` if you need it).

### G1 vs K1

- Click anywhere in the goal picture to choose where G1 shoots; the slider sets the distance from the ball to K1
  (5.4 m = penalty spot, up to 12 m). G1's policy decides the kick itself, so the page picks, from 1000 simulated kicks
  (`assets/g1_bank.json`), the start state whose ball goes closest to the click, moving the ball spot up to 1 m
  sideways. The kick is then simulated live by the policy, not replayed.
- Both robots share one MuJoCo world; friction and ball contact are set per contact pair, so each robot keeps the
  parameters it was trained with. The goalkeeper is the same as on `k1.html`.
- 100 random shots inside K1's best region per row (seeds 11-14, 25 each), no get-up or walk-back:

  | ball | distance | saved | kept out by the body | goals | wide |
  |---|---|---|---|---|---|
  | air | 5.4 m | 85 | 4 | 3 | 8 |
  | air | 6 m | 90 | 1 | 5 | 4 |
  | air | 8 m | 97 | 2 | 1 | 0 |
  | air | 10 m | 91 | 2 | 6 | 1 |
  | low | 5.4 m | 71 | 14 | 15 | 0 |
  | low | 8 m | 45 | 28 | 12 | 15 |
  | low | 10 m | 17 | 47 | 22 | 14 |

- Low balls touch the ground before the goal. On this page the goalkeeper's Kalman filter has a ground-bounce model
  (`BOUNCE` in `goalkeeper.js`, fitted on the kick library) in its prediction step and in the predicted crossing.
  The policy itself only trained on airborne balls and dives over low ones, so for a ball that bounces first it gets
  the crossing 0.2 m lower than predicted (`ground_dz`). With the free-flight filter of training
  (`node test/duel.mjs --kind ground --gk '{"bounce":null}'`), the same low kicks give 24 / 50 / 50 goals at
  5.4 / 8 / 10 m; airborne kicks do not change. `k1.html` keeps the training filter.
- URL: `?auto=1`, `?dist=8`, `?kind=air|ground|any` (default any: random kicks are half airborne, half low), `?speed=`, `?cam=duel|kicker|keeper|save`, `?simple=1` (reduced panel).
- Check: `node test/duel.mjs --dist 8 --shots 20`. Rebuild the assets with a RoboNaldo_Deploy checkout:
  `ROBONALDO_DIR=<checkout> python tools/g1/build_g1.py`, then `tools/g1/build_duel_scene.py`, then
  `node tools/g1/build_bank.mjs`; `node test/g1_parity.mjs` compares the port with the official class.

### K1 only (`k1.html`)

| URL parameter | effect |
|---|---|
| `?auto=1` | fire shots automatically |
| `?speed=2` | simulation speed factor |
| `?cam=broadcast\|shooter\|goal\|side\|follow\|wide` | initial camera |
| `?live=1` | ball source = live external detector (LiDAR), see [Live ball input](#live-ball-input-lidar--digital-twin--save) |
| `?est=fk_kin_imu` | get-up without privileged height / velocity, see [the experiment](#experiment-get-up-without-privileged-height--velocity) |

Keys: Space = shoot, R = random shot, A = auto fire, P = pause, F = push, Backspace = reset, T = simulated hand
throw (live mode). `lite.html` is a light page for the field (no 3D, no MuJoCo, no ONNX), see
[Light page](#light-page-litehtml).

## The three policies

| phase | checkpoint | how it is used |
|---|---|---|
| save | `k1_goalkeeper_mjlab/checkpoints/save_dr_14500/model_14500.pt` (`Mjlab-Goalkeeper-SaveDR-K1`) → `goalkeeper.onnx`. Backup: `checkpoints/oneshot2_12999/model_12999.pt` (`Mjlab-Goalkeeper-Save-K1`) → `goalkeeper_oneshot2.onnx`; the page only loads `goalkeeper.onnx` | RegionMoE actor. Observation 78-D × 10-frame history; the ball Kalman filter and the IMU-propagated anchor are ported to JS |
| get-up | `supermimic_k1/checkpoints/bones6_official_55k` (official SuperMimic, 6 BONES get-up clips) → `getup.onnx` | **motion matching**: find the frame of the 6 get-up clips closest to the current lying pose, play the clip from there, and let the tracker follow it |
| walk back | `lafan_walk_official_100k` (checkpoint not shipped) → `walk.onnx` | **no distillation**: `GoalController` (pose error → velocity command) → omnidirectional motion matching (JS port of `mm_k1.OmniRef`) → walk tracker |

All three use the same robot: mass, inertia, geometry, PD gains, DC-motor limits, action scale and default pose
are identical (`tools/build_scene.py` checks each of them). Only the solver options differ: the save task uses an
elliptic cone with impratio 10, SuperMimic a pyramidal cone with impratio 1. The page switches both whenever it
switches policy, so every policy runs with the physics it was trained with.

`public/assets/policies.json` records which checkpoint each ONNX file came from. The loop statistics below were
measured with oneshot2 (the main save policy at the time); SaveDR replaced it after scoring better in the robot
program's simulator with the measured arm lag (`docs/arm_lag.md`).

## State machine (`public/js/director.js`)

```
armed ──shot──▶ save ──landed, at rest──▶ getup ──standing──▶ walk ──home──▶ arming ──▶ armed
                  │ (did not fall) ──────────────────────────▶ walk
                getup failed ──▶ recover (re-match once at rest, at most 4 attempts)
                fall while walking ──▶ getup
```

- **armed**: the robot is pinned in the ready pose exactly like the idle phase of training
  (`launch_hold_robot`): every control step runs one physics step with the policy action, then the pose is
  restored; gyro and gravity observations are taken from the state *after* that step. This way the policy's
  10-frame history at the shot matches the training distribution. Why not hold the ready pose with PD alone: it
  falls forward in about 2 s. Letting the policy balance without a ball also fails, because training never
  contained that situation.
- **save**: the shot is fired inside the command update, with the same timing as `JumpSaveCommand._fire`.
  Outcome: success by the training criterion is "ball stopped or deflected, and within 0.38 m of the trunk or a
  hand". Otherwise the later ball path decides between goal, wide, or kept out by another body part.
- **getup**: the motion-matching cost is a weighted difference of the gravity direction in the trunk frame, the
  trunk height and the joint angles, minimised over frames with ≥ 2 s left in the clip and trunk height < 0.40 m.
  The reference is aligned in heading only: the rotation about the vertical axis that best aligns reference and
  robot orientation (Euler yaw is unreliable when lying). If height or orientation leave the reference by more
  than the tracker's training termination thresholds (0.25 m / 0.8), the attempt counts as failed and is
  re-matched.
- **walk**: target = origin, facing +x. `GoalController` uses the defaults of `goal_controller.py` and updates
  the command every 0.1 s. Motion-matching parameters as used when training/evaluating the walk tracker
  (`w_traj=3, switch_margin=2`). Home is reached when the distance is < 12 cm and the heading error < 5.7° for 1 s.
- **arming**: at the spot where walking stopped, the pose is blended kinematically from standing to the ready
  crouch over 1.2 s, then the state becomes armed. Position and heading stay where walking stopped (no sliding
  to the origin).

**What is not pure physics**: only the pinning while armed (as in training), the arming pose blend, and
the net. The goal frame is real collision geometry in both `.mjb` files (ball and robots hit it). The net is three
flat panels that stop the ball in every physics step (`public/js/net.js`); it does not act on the robots. Frame and net
come from `GOAL` in `public/js/field.js`: rebuild both scenes after changing it.

## Verification

- `node test/net.mjs [--scene duel_scene]`: 400 balls at 4–16 m/s at the frame and net from the front, the sides, behind and
  above; fails if one gets through the net.
- `node test/gk_replay.mjs`: feeds states recorded in the Python training env (CPU, noise off; fixture
  `test/gk_reference.json` from `tools/gk_reference.py`) step by step into the JS save controller and compares
  every observation term: max error ≤ 1e-5 (8e-6), including the KF-predicted intercept and σ and the IMU anchor;
  `goalkeeper.onnx` vs the torch actions ≤ 4e-6. The idle-phase gyro / gravity terms cannot be checked by replay
  (see armed above); the director reproduces them live.
- `tools/export_policies.py`: the exported ONNX files are compared with the original torch modules
  (`RegionMoEActorIntercept`, official `MultiEncoderAE` + `_assemble_goal`) on random inputs, error ≤ 4e-6.
- `node test/smoke.mjs`: loads the scene and runs one ONNX inference.
- `npm test` (`test/headless.mjs [--shots N] [--seed S] [--full] [--est MODE] [--trace out.json]`): the full loop
  in Node, same code as the page. Shots drawn from the final training distribution (`--full`), sensor noise on,
  2 × 40 shots (oneshot2):

| | seed 3 | seed 11 |
|---|---|---|
| saves (training criterion) | 35/40 | 34/40 (plus 2 kept out by the body, 2 wide) |
| goals conceded | 0 | 2 |
| get-ups | 40/40 (43 attempts, one needed 4) | 39/39 (39 falls, all first try) |
| walk-back error | median 5.2 cm, max 10 cm; heading ≤ 5° | median 5.7 cm, max 10.3 cm; heading ≤ 4.7° |
| cycle time | median 15.6 s | median 16.0 s |

The full training distribution has targets up to z = 1.30 m. The **effective save region** from the oneshot2 grid
evaluation is z 0.25–0.9 m at |y| ≤ 1.3 m, plus z 0.9–1.1 m at |y| ≤ 0.7 m. 40 random shots inside it (seed 21):
39/40 saves, 0 goals, 1 wide; all 40 get-ups succeeded (43 attempts).

On both pages the whole goal can be aimed at; random shots cover the full training distribution (`k1.html?range=effective`
limits them to the effective region, `EFFECTIVE` in `public/js/field.js`). `npm test` shoots into the effective region
unless given `-- --full`.

Node runs at roughly 7–12× real time on one CPU thread; in the browser a control step (policy + physics) takes
about 2–5 ms.

## Files

| path | content |
|---|---|
| `public/js/sim.js` | MuJoCo wrapper: mjlab `DcMotorActuator` PD + torque–speed limits on every physics substep; 4 substeps per control step, one `mj_forward` at the end, same order as mjlab's `env.step` |
| `public/js/goalkeeper.js` | shot solver, KF, IMU anchor, 78×10 observation (term-major, newest frame last within each term) |
| `public/js/tracker.js` | SuperMimic inputs: rep_state (54-D) + 10-frame reference window |
| `public/js/getup.js` / `walk.js` | get-up motion matching / omnidirectional motion matching + GoalController |
| `public/js/estimator.js` | optional height / velocity estimator for the get-up (see below) |
| `public/js/director.js` | state machine |
| `public/js/balllink.js` | live ball input: release detection, Kalman filter, intercept (shared with `lite.html`) |
| `public/js/calib.js` | LiDAR calibration panel and trajectory recording (live mode) |
| `public/js/render.js`, `main.js` | three.js rendering (reference ghost, KF prediction), UI. The scene is the HKU pitch (`hku_field.glb`, daylight): our 2.8 m PVC goal stands on the goal line at the +x end (the full-size goal there is removed); baked textures are drawn unlit, only the turf is lit and receives shadows. Without `hku_field.glb` a plain green pitch is drawn |
| `public/js/lite.js`, `lite.html` | light page for the field |
| `tools/serve.mjs` | static server (COOP/COEP, gzip) + UDP/HTTP ball relay (SSE) + calibration forwarding + recordings |
| `tools/build_scene.py` | exports `k1_scene.mjb` + `meta.json` from the training env and checks it item by item against the SuperMimic env |
| `tools/export_policies.py` | the ONNX exports + equivalence checks; checks all checkpoints before writing and skips trackers whose checkpoint is missing (the walk checkpoint is not shipped) |
| `tools/pack_walk_db.py` | packs `walk_db` into `walk.onnx` as constant outputs (`walkdb_*`); the page then reads the DB from the model and needs no `walk_db.*` files. LAFAN1-derived: only for non-commercial hosting |
| `tools/export_motions.py` | `getup_db` (bones6) and `walk_db` (lafan_walk + mirrored + standing clips); motion-matching features computed with the original `MMDB` |
| `tools/gk_reference.py` | Python reference rollouts for `gk_replay.mjs` |
| `tools/build_hku_glb.py` | how `hku_field.glb` was built from the HKU pitch scene (field frame x = 29.4 − x_hku, y = −y_hku; instanced trees, JPEG textures, ~33 MB). The raw scene is **not** distributed, only the compiled GLB |
| `tools/ball_client.py`, `tools/send_throw.mjs` | test senders for the live ball interface |
| `tools/jt128/` | JT128 LiDAR → ball centre ROS 2 node, marker tool, run scripts: see [`tools/jt128/README.md`](tools/jt128/README.md) |

## Regenerating the assets

Only needed when a checkpoint changes. CPU is enough. Python env: Python 3.13, CPU torch, `mjlab_research` and
`supermimic` installed editable, `k1_goalkeeper_mjlab` installed with `--no-deps` (or
`k1_goalkeeper_mjlab/src` on `PYTHONPATH`). From the repository root:

```bash
python web_demo/tools/build_scene.py && python web_demo/tools/export_policies.py   # add --gk-only for the save policy alone
python web_demo/tools/export_motions.py            # needs the rebuilt clips (retarget_v2), writes getup_db + walk_db
python web_demo/tools/gk_reference.py --out web_demo/test/gk_reference.json && (cd web_demo && node test/gk_replay.mjs)
```

`export_policies.py` writes into `web_demo/public/assets/` only; copy `goalkeeper*.onnx` (and `k1_scene.mjb`)
to `gk_robot/assets/` yourself when the robot should use a new export. `build_scene.py` and `gk_reference.py` construct the save training env, whose AMP style reward loads the
retargeted reference clips; these are not shipped (build them with `retarget_v2`, or set `K1_MOTION_ROOT`).
`export_motions.py` likewise needs the retargeted get-up / walk clips. The shipped `getup_db.bin` (+ `.json`)
is the runtime get-up database; `walk_db` you build yourself (above).

## Known limits

- Shipped assets are about 140 MB (scene 49 MB, ONNX policies 61 MB, pitch model 32 MB). A self-built
  `walk_db` adds 62 MB: 240k frames with fp32 features, so the search matches Python exactly.
- Walk-back accuracy is limited by motion matching (clip stitching, not exact step control), so the robot
  usually stops within 5–10 cm. Finer placement would need a distilled student or a dedicated placement policy.
- The bones6 get-up clips only cover prone and supine starts. After a fall onto the side, motion matching picks
  the closest frame and the tracker rolls over by itself, occasionally after a retry. Clip 06 has a flipped
  right-arm pose from retargeting, so joint-level tracking of that clip is worse.
- The get-up tracker uses privileged state (trunk height, linear velocity); see the next section. The on-robot
  program (`gk_robot`) uses a sensor-only student instead.

## Experiment: get-up without privileged height / velocity

`public/js/estimator.js`. The bones6 tracker's `rep_state` contains the trunk height z and linear velocity v,
which the real robot does not measure. The estimator uses only what the robot has:

- **z_fk**: forward kinematics from joint angles + IMU orientation; take the lowest point of all collision
  geometries, assuming flat ground at height 0.
- **v**: assume the body-fixed point of the geometry touching the ground does not move (no slip), which gives a
  kinematic velocity; fuse it with integrated accelerometer readings in a complementary filter. Accelerometer
  noise and bias as in the save training (bias 0.05 m/s², noise 0.05 m/s²).

The estimates replace z / v in the tracker input, the motion-matching cost, the failure check and the upright
check. Usage: `npm test -- --est fk_kin_imu` (`--gain` sets the IMU gain), page `?est=fk_kin_imu`. Without the
parameter nothing changes.

2 seeds (3, 11) × 40 shots per mode:

| mode | get-ups / falls | attempts | failed attempts | gave up | z error p95 | v error p95 |
|---|---|---|---|---|---|---|
| truth | 76/76 | 79 | 3 | 0 | – | – |
| fk (z estimated, v true) | 77/78 | 82 | 5 | 1 | 1 mm | – |
| fk_v0 (v = 0) | 32/77 | 270 | 238 | 45 | 2 mm | 1.4 m/s |
| fk_kin (kinematic v only) | 77/78 | 117 | 40 | 1 | 2 mm | 0.5–0.6 m/s |
| fk_kin_imu, gain 0.2 | 76/77 | 98 | 22 | 1 | 2 mm | 0.34 m/s |
| fk_kin_imu, gain 0.08 | 77/78 | 102 | 25 | 1 | 2 mm | 0.37–0.44 m/s |
| **fk_kin_imu, gain 0.03 (default)** | **77/77** | **83** | **6** | **0** | 1 mm | 0.21–0.26 m/s |

Forward kinematics is enough for z at almost no cost. The tracker does need linear velocity (with v = 0 more
than half of the attempts fail). Pure kinematic velocity is corrupted by slipping; adding the IMU and trusting it
more (τ ≈ 0.7 s) gets results close to ground truth.

Not modelled: high-frequency content and saturation of the accelerometer at impact (the acceleration here is the
difference of 50 Hz true velocities), gyro / attitude / encoder noise, uneven or soft turf, the dynamics
sim-to-real gap.

## Live ball input (LiDAR → digital twin → save)

> The real JT128 LiDAR chain (hardware, frames, calibration, start-up, troubleshooting) is in
> [`tools/jt128/README.md`](tools/jt128/README.md).

Set "Ball source" to "Live" (or open `?live=1`): the ball is no longer generated by the page but comes from an
external detector. The detector sends one ball centre per frame to `serve.mjs`; the page shows the measurements,
detects the release, runs its Kalman filter on post-release points only, shows the KF prediction and intercept,
and fires the save while the robot is armed.

### Interface

```bash
npm run serve                        # HTTP :8000 + UDP :9870 (node tools/serve.mjs --port P --udp U --ctl C)
python3 tools/ball_client.py --demo  # without a LiDAR: one hand throw from Python (hold → push → release)
npm run throw -- --n 3 --rate 20     # same from Node: synthetic hand throws (noise, dropouts, drag, bounce)
```

- Transport: UDP to `:9870`, or `POST /ball`. The server pushes every message to all open pages over SSE
  (`GET /ball/stream`); `GET /ball/status` returns `{"clients": pages, "relayed": count}`.
- Message: `{"t": capture time (s, any monotonic clock), "p": [x, y, z]}`. Several messages may be sent as a JSON
  array or as JSON lines. `{"type": "reset"}` optionally starts a new throw by hand. Messages with a `"type"`
  field (calibration replies, `robot_pose`) are relayed unchanged.
- Frame: the **field frame**. Origin = robot home spot on the ground, +x from the goal towards the thrower, +z up,
  y to the left of a robot facing +x, metres. The page's goal line is at x = −0.6, the save plane at x = 0.1.
  Apply the LiDAR extrinsics on the sender side; `ball_client.BallSender(T_field_lidar=...)` can do it.
- Send **in-hand points too**; release detection is done by the page. Use the capture timestamp for `t`, not the
  send time: latency jitter would become velocity error.
- Clock: the first message of each throw (more than 1 s after the previous one) fixes the offset "sender clock →
  sim clock", which then stays constant. So batches of messages, or a page running slower than real time, never
  compress the time between measurements.

Optional extra fields sent by `jt128_web_ball_node.py` (used by the calibration panel and `lite.html`): `b`
(position in the levelled LiDAR frame), `n` (cluster points), `tw` (sender wall clock at send), `pr` (processing
ms), `ag` (receive − capture ms).

### Dropping the in-hand acceleration phase (`public/js/balllink.js`)

The KF model is "constant velocity + gravity" with `q_vel` = 1e-4 per step, as in the save training. In the hand
the ball accelerates at tens of m/s²; fed into the KF from the first movement, the velocity estimate stays biased
for the whole flight.

- **search**: for every new point, take the last ≥ 0.12 s (and ≥ 4 points), fit a ballistic trajectory with
  **known gravity** by least squares (p0, v0), and compute χ² with the measurement σ. Release is declared when
  the window is free flight (χ² ≤ dof + 3√(2·dof)), the speed towards the goal is > 1.5 m/s, the ball is > 1 m from
  the robot and reaches the save plane within 2.5 s. The window is then extended backwards while χ² and the
  oldest residual stay ≤ 3σ, and the oldest point is dropped as a guard (the last frame before release is the
  one most likely to be contaminated). The KF is initialised from the fit (mean = fit, covariance = LS covariance
  × 4). All earlier points are marked "in hand" and never reach the KF.
- **flight**: timestamped predict/correct, any frame rate, out-of-order points are dropped. Points with NIS
  (3 dof) > 16.3 are skipped; 2 consecutive outliers mean the trajectory changed (bounce, early release
  detection, touched) and search restarts from the first bad point.
- The save policy gets this KF's state: predicted to the current time at every 50 Hz control step and converted
  to the intercept (y*, z*, t*) and σ exactly as in training (`GoalkeeperController.fireExternal /
  _updateExternalTracker`). The simulated-shot code path is unchanged; `gk_replay` still matches to ≤ 1e-5.
- Twin ball: during the in-hand phase the simulated ball follows the measurements kinematically; after release it
  follows the KF state until it is < 0.8 m from the trunk, then physics takes over and contact decides the save.
- Display: orange dots = in hand (dropped); red dots = flight measurements fed to the KF; blue ball / line /
  ellipse = KF estimate, predicted arc, intercept ±1σ; grey dashed line = baseline KF fed from the first
  movement towards the goal, to show how far off it is without dropping the hand phase.

### Simulated hand throw panel

Works in live mode without a LiDAR. The "Simulated hand throw" panel sets:

- **release point**: distance, lateral offset, height;
- **power**: release speed, 3–14 m/s;
- **yaw, elevation**: arrow keys ←→↑↓, Shift = 5° steps;
- **hand push** duration and **LiDAR rate**.

Before the throw the 3D view shows the **yellow dashed predicted trajectory** (with drag and ground bounce), the
release point and where the ball crosses the save plane; the target board shows a yellow cross. The panel states
the verdict: on target in the effective region, on target outside it, over the crossbar, wide of the post,
bounces first, or not enough power.

- **Tap T**: throw with the current power. **Hold T** (or hold the Throw button): power ramps 3 → 14 m/s over
  1.1 s, release to throw.
- **Click the target board**: yaw and elevation are solved for that point with the current power and release
  point; power is raised if needed.
- **Random**: random release point and power, aimed at a random point of the effective region.

After release the page generates the same data stream a LiDAR would: holding → back swing → hand push → flight,
with noise and dropouts, sampled at the selected rate. It goes through the same release detection → KF → save
path, so what you see here is what you get with a LiDAR of that noise and frame rate.

### Verification (synthetic hand throws: hold 0.4–0.8 s → back swing 0.35 s → hand push 0.15–0.25 s → flight with drag; σ = 3 cm, 3 % dropouts)

`npm run test:ball` (`test/ball_track.mjs [--n 300] [--rate 20] [--sigma 0.03] [--seed 1]`, detector only,
300 throws per rate):

| LiDAR rate | releases found | detection delay p50 / p90 | time left p10 | intercept error 0.4 s before the plane p50 / p90 | baseline (hand phase not dropped) p50 / p90 |
|---|---|---|---|---|---|
| 10 Hz | 300/300 | 247 / 305 ms | 0.49 s | 8.0 / 15.6 cm | 7.7 / 93 cm |
| 15 Hz | 300/300 | 137 / 203 ms | 0.64 s | 7.7 / 14.1 cm | 114 / 425 cm |
| 20 Hz | 300/300 | 92 / 140 ms | 0.69 s | 6.4 / 13.0 cm | 219 / 516 cm |
| 30 Hz | 300/300 | 66 / 98 ms | 0.73 s | 5.4 / 10.4 cm | 169 / 435 cm |

- With 3 cm noise the last 1–3 frames before release (about 40–70 ms) are statistically indistinguishable from
  free flight, and more of them slip in at higher rates. This is an information limit, not a threshold problem.
  The hand is already close to release speed then, so it only costs the few centimetres above; the large errors
  come from the earlier acceleration, which is dropped.
- The baseline looks fine at 10 Hz only by accident: its speed threshold for "started moving" fires late at
  10 Hz and happens to miss most of the acceleration.

`npm run test:live` (`test/live.mjs [--throws N] [--seed S] [--rate R] [--sigma S] [--out x.json]`, full closed
loop with the same director / policies / physics, throws into the effective region, 30 throws each, oneshot2):

| | 20 Hz (seed 1) | 10 Hz (seed 2) |
|---|---|---|
| saves (training criterion) + kept out by the body | 22 + 4 | 22 + 4 |
| goals | 1 | 2 |
| wide | 3 | 2 |
| get-up / walk back | 30/31 attempts, 30 walks | 29/29, 30 walks |

Not directly comparable with the 39/40 of simulated shots in the effective region: hand throws are released at
1.0–1.6 m with a different speed distribution than the training launcher, and the policy sees the ball one
detection delay later than in training (where the KF starts with a prior at launch). The two effects have not
been separated.

Caveats:

- The noise σ, rate and latency are parameters here; false detections (hands, heads) are not simulated.
- The detector σ defaults to 3 cm and can be changed on the page; it should match the LiDAR centroid noise. Too
  small and normal flight is taken for a trajectory change; too large and more in-hand frames slip into the KF.
- Like training, the KF does not model drag and absorbs it through `q_vel`. Slow lobs (flight > 1.1 s) are
  affected by drag; measurements pull the estimate back, but early predictions are low.

### LiDAR calibration panel and recordings (live mode)

`?live=1` also shows the 📐 Calibration panel (floor → goal or virtual goal → home spot → home check → robot
markers). It talks to `jt128_web_ball_node.py` through `serve.mjs` (`POST /calib/cmd` → UDP 127.0.0.1:9871);
the steps are documented in [`tools/jt128/README.md`](tools/jt128/README.md#5-calibration-panel).

"⏺ Track recording" writes every relayed ball message to `web_demo/recordings/*.jsonl` on the server (line 1 =
header, then the messages with the server receive time `rt`, plus the page's log lines as events). Recordings can
be downloaded or replayed in the page.

### Light page (`lite.html`)

`http://<host>:8000/lite.html`: no 3D, MuJoCo or ONNX; top view, shooter's view of the goal, predicted
intercept ±1σ, latencies (processing / capture → LiDAR PC / LiDAR PC → page / frame interval) and a per-throw
prediction error table (at save trigger, 0.4 s and 0.2 s before the plane). Release detection and KF are the same
`balllink.js` as the main page. It can record to `web_demo/recordings/`. It needs no cross-origin isolation, so it
can be opened from any machine; the "LiDAR PC → page" latency is only shown when the page runs on the LiDAR PC
(same clock).

## Deployment experiment: STAND_PVT while waiting, switch to the save policy at release

The real robot cannot be pinned in the ready pose like in training. This experiment waits with the STAND_PVT
stance of the vendor deployment package instead: pure joint PD, gains and targets from `K1_CFG.prepare_state`
(legs kp 180–350, `STAND_PVT` in `director.js`), and switches to the training gains and the save policy at
release.

`node test/headless.mjs --armed pvt --pvt-pose stand|ready --pvt-hist live|fill --wait 2` (default
`armed: 'pin'`, the page is unchanged). `test/pvt_episodes.mjs` runs the same per episode with per-shot logs.

- `pose`: `stand` = straight-leg stance of prepare_state; `ready` = the save ready crouch as the STAND_PVT target.
- `hist`: `live` = observations are recorded while standing, with the action term set to "PD target expressed as
  an action"; `fill` = history cleared at release and filled with the first frame.

Effective region, standing 2 s before the shot (oneshot2):

| waiting mode | shots | saves | kept out by body | goals | wide | fell while waiting |
|---|---|---|---|---|---|---|
| pinned (training, baseline) | 240 | 227 | 9 | **1** | 3 | – |
| STAND_PVT straight + live | 240 | 224 | 6 | **7** | 3 | 0 |
| STAND_PVT straight + fill | 80 | 68 | 4 | 6 | 2 | 0 |
| STAND_PVT crouch + live | 80 | 64 | 10 | 4 | 2 | 0 |
| STAND_PVT crouch + fill | 80 | 64 | 7 | 5 | 4 | 0 |

- Every configuration stands still while waiting (gravity z = −1.000, angular velocity ≤ 0.08 rad/s at release);
  the switch itself never causes a fall.
- Best is "straight + live": saves by the training criterion are almost the baseline (224 vs 227 / 240), but 7
  goals vs 1 (in the seeds with per-shot logs, all 3 goals of this configuration were at y < −0.6).
- A crouched STAND_PVT target is worse, and so is clearing the history at release.
- Simulation only (MuJoCo); on the robot, STAND_PVT is PD inside the motor drivers, with a different rate and
  latency than the 200 Hz simulated PD here.
