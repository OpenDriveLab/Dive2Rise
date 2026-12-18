# JT128 LiDAR → ball centre → web digital twin / robot: the full chain

This directory turns a Hesai JT128 point cloud into raw ball centres in the field frame and sends them to the web
demo (`?live=1`, `lite.html`) and to the robot program (`gk_robot/run.py --ball live`). It also contains the
robot marker tool (LiDAR-based robot pose). The page-side algorithms (release detection, Kalman filter, save /
get-up / walk) are described in [`web_demo/README.md`](../../README.md); this file covers only the LiDAR side.

## 1. Overview

```
JT128 (192.168.1.201, UDP 2368, PTC 9347)
  └─ hesai_ros_driver ──/lidar_points (PointCloud2, frame hesai_lidar)──▶
     jt128_web_ball_node.py   only LidarBallExtractor.extract() of ./perception (reflectivity + clustering
       │                      + centre); no tracker / KF / throw logic of that package
       └─ raw ball centre → field frame → UDP JSON {"t","p",...}
            ├─▶ 127.0.0.1:9870  tools/serve.mjs (:8000) ──SSE /ball/stream──▶ browser ?live=1 / lite.html
            │      balllink.js: release detection (known-gravity χ² fit) → own KF → intercept → save policy (ONNX)
            └─▶ robot:9872 (--robot-udp)  gk_robot/run.py --ball live: same release detection + KF on the robot
```

## 2. Hardware and network

| item | value |
|---|---|
| LiDAR | Hesai JT128, default address `192.168.1.201`, point data UDP 2368, PTC (control) TCP 9347 |
| LiDAR PC | any x86 Ubuntu 22.04 machine with ROS 2 Humble, no GPU needed. Two network interfaces: **one on the LiDAR subnet** (e.g. `192.168.1.100/24`) and **one on the robot subnet** (e.g. `192.168.10.101/24`; `gk_robot/run.py --clock-host` defaults to that address). Two USB Ethernet adapters work. The address belongs to the adapter, not the USB port: if both sides stop answering ping, the cables are swapped (the LiDAR adapter receives ~10 MB/s) |
| robot | Booster K1, default `192.168.10.102` (vendor subnet) |
| software on the LiDAR PC | ROS 2 Humble, `ros-humble-rmw-cyclonedds-cpp`, `python3-numpy`, Node.js ≥ 18 (tested with 24; `run_live.sh` sources `~/.nvm/nvm.sh` if present; a distro Node.js 12 is too old), the Hesai ROS 2 driver (next section), and a copy of `web_demo/` with `npm install && npm run vendor` done |

Mounting (as the code assumes by default): the LiDAR sits on the goal line behind the robot, about 1.8 m above the
ground, **lying on its side**, so its own +Z axis (the spin axis) points horizontally towards the thrower and its
+Y axis points up (see the frames below). The robot stands 0.5–0.6 m in front of it, its back to the LiDAR. Tilt
and the exact height are measured by the floor fit (calibration step ①), the heading by the goal / home steps.

### Building the Hesai driver

Use Hesai's public ROS 2 driver, [HesaiLidar_ROS_2.0](https://github.com/HesaiTechnology/HesaiLidar_ROS_2.0)
(package `hesai_ros_driver`, executable `hesai_ros_driver_node`), in its own colcon workspace:

```bash
source /opt/ros/humble/setup.bash
mkdir -p ~/jt128_ws/src && cd ~/jt128_ws/src
git clone --recurse-submodules https://github.com/HesaiTechnology/HesaiLidar_ROS_2.0.git
cd ~/jt128_ws && colcon build --symlink-install
export K1_JT128_WS=~/jt128_ws      # run_live.sh sources $K1_JT128_WS/install/setup.bash
```

`run_live.sh` starts the driver with `--ros-args -p config_path:=jt128_ros2_20hz.yaml` (this directory). That
config: LiDAR `192.168.1.201`, UDP 2368, PTC 9347, `speed: 1200` (1200 RPM = **20 Hz**, applied over PTC when the
driver starts), `use_timestamp_type: 0` (LiDAR timestamps), frame `hesai_lidar`, topic `/lidar_points`, no
in-driver transform. The angle correction is requested from the LiDAR over PTC (`correction_file_path: ""`); set
`K1_JT128_CORRECTION=/path/to/angle_correction.csv` to use a local file instead. If your driver version does not
take the `config_path` parameter, copy the settings into the driver's own `config/config.yaml`.

Check the rate after start: the node log shows `cloud 20.0 Hz` (if it shows 10 Hz, the spin rate was not applied;
set it to 1200 RPM with Hesai's tools, e.g. the LiDAR's web page or a PTC client). At 10 Hz the page's release
detection is about 2.5× slower (p50 247 ms vs 92 ms) and intercept errors are larger (`web_demo/README.md`).

## 3. Files in this directory

| file | purpose |
|---|---|
| `run_live.sh` | start / stop everything: driver + ball node + web server + clock-probe echo. `--no-driver` skips the driver, `stop` stops all, other arguments go to the ball node |
| `jt128_web_ball_node.py` | ROS 2 node: `/lidar_points` → `LidarBallExtractor.extract()` → field frame → UDP. Also the calibration control port, optional robot marker tracking (`--robot-pose`), `--calib` (print resting-ball means), `--replay x.jsonl` (no ROS) |
| `perception/` | bundled ball extractor (`lidar_ball_extractor_node.py` + the `ball_tracker` / `ball_state` modules it imports). The node only uses `LidarBallExtractor`, `parse_args` and `pointcloud2_to_xyz_intensity`. `--perception-dir <dir>` (or `JT128_PERCEPTION_DIR`) loads an external copy of the extractor instead (a directory containing `tasks/goalkeeper/onboard_perception/`, the layout the extractor was developed in) |
| `jt128_ros2_20hz.yaml` | Hesai driver config (20 Hz) |
| `robot_pose.py` | robot pose from 3 retro-reflective markers (numpy only), shared by the ball node and the marker tool |
| `marker_tool.py` + `marker_tool.html` + `run_marker_tool.sh` | standalone marker tool (:8091): point cloud + markers in 3D, template setup, verification of the LiDAR robot pose, see §7 |
| `udp_echo.py` | clock probe responder (:9873) for the robot's clock-offset estimate (`gk_robot/run.py --clock-host`) |
| `fake_jt128_cloud.py` | test source without a LiDAR: publishes fake `PointCloud2` with a bright ball (hold → back swing → hand push → flight with drag) + dull ground / posts, writes the truth to `--truth` |
| `live_e2e_pw.mjs` | headless Chromium opens the live page and prints its log (end-to-end check) |

## 4. Frames

| name | definition |
|---|---|
| lidar | the JT128's own frame (`hesai_lidar`) |
| Trunk (b) | the extractor's output frame. Origin = the LiDAR (`lidar_to_body_xyz = 0`); nominal rotation `R = R_z(π/2)·R_x(π/2)` (`lidar_to_body_rpy = (π/2, 0, π/2)`): X_b = Z_lidar (towards the thrower), Y_b = X_lidar (left), Z_b = Y_lidar (up). After the floor fit, `level_rpy` replaces the nominal rpy so that the floor normal is exactly +z_b (heading unchanged). The floor is at z_b = −lidar_height |
| field (f) | the page's / robot's frame: origin = robot home spot on the ground, +x towards the thrower, +z up, y to the robot's left when it faces +x. Page goal line at x_f = −0.6, save plane at x_f = 0.1 |

```
b = R(level_rpy) · (s ⊙ p_lidar)          R(r,p,y) = Rz(y)·Ry(p)·Rx(r),  s = lidar_axis_sign (default 1 1 1)
f = Rz(−yaw) · (b − [home_x_b, home_y_b, −lidar_height])
```

- Without a calibration file: `level_rpy = (π/2, 0, π/2)` (or `JT128_LIDAR_TO_BODY_RPY`), `yaw = 0`,
  `home_x_b = 0.56`, `home_y_b = 0`, `lidar_height = 1.79` (`--home-x-b/--home-y-b/--lidar-height`, or env
  `K1_HOME_X_B / K1_HOME_Y_B / K1_LIDAR_HEIGHT`). With `home_x_b = 0.56` the page's goal line (x_f = −0.6) falls at
  x_b ≈ −0.04, i.e. on the LiDAR, as in the default mounting. These defaults were never measured precisely:
  **calibrate on site** (next section).
- The calibration file (default `~/.config/k1_jt128/calib.json`, `--calib-file` / `K1_CALIB_FILE`, `''` = none)
  is loaded at start and overrides the command-line values and `JT128_LIDAR_TO_BODY_RPY`. Every save appends a
  copy to `calib.json.history.jsonl`, so a bad calibration can be rolled back by hand.
- Each ball message also carries `b` (levelled Trunk position), so the page averages captures in b; they stay
  valid when home / yaw change. Only a new floor fit invalidates them.
- The centre estimate is biased along the viewing ray (mean of the visible surface points pushed out along the
  ray by `center_offset = 0.10` m): on fake clouds about +3 cm in x. The home check's snap (step ④) absorbs this
  bias at the home spot exactly, and only there.

## 5. Calibration panel

On the main page with `?live=1`, panel "📐 Calibration" (not on `lite.html`). The page sends commands through
`serve.mjs` (`POST /calib/cmd`) to the node's control port (UDP 127.0.0.1:9871); results apply immediately and are
saved to `calib.json`, no restart needed. While the panel is open, the page widens the extractor's workspace to
x_b ≥ −1.5 m (so a ball at posts behind the LiDAR plane is seen); the node reverts to x_b ≥ 0 within 120 s after
the panel closes. The 3D view shows the calibration layer (orange = measured goal,
green = virtual goal, cyan = home spot, white pole = LiDAR, pink = markers / robot).

1. **① Floor**: "Fit floor" accumulates 10 frames (~1 s; keep people off the floor in front of the LiDAR) and
   fits a plane (RANSAC + SVD on points below the LiDAR) → LiDAR height, pitch, roll, residual; "Apply floor" saves
   `level_rpy` + `lidar_height`. Redo only when the LiDAR has moved. Applying invalidates earlier captures.
2. **② Goal**, one of:
   - **Virtual goal** (default): type or nudge the goal-line centre relative to the LiDAR (forward / left, m, in the
     levelled frame) and its heading (°); size = training goal (2.8 m wide, 1.4 m high). Use this when the LiDAR is
     mounted on the goal and cannot see a ball near the goal line well: move the virtual goal forward so the home
     spot lands where the LiDAR sees the ball well. "From current calibration" derives the goal from the saved
     origin / heading; "From measured posts" uses the two post captures below.
   - **Measured posts**: ball on the floor against the inside of the left / right post, on the goal line, 2 s capture
     each; optionally the crossbar (ball held with its top touching the underside).
   Each capture needs ≥ 10 detections in 2 s; jitter is reported.
3. **③ Home spot**: position = goal centre + d along the goal normal (default d = 0.6 m = training; the page's goal
   line is at x = −0.6) or a ball on the home spot; heading = goal normal, or home → a second ball on the centre
   line ≥ 1 m ahead. **Apply and save** writes `home_x_b`, `home_y_b`, `yaw` and the goal.
4. **④ Home check**: the cyan ring is the home spot (white ring = tolerance). Press "Start home check" and put the
   ball on it; the page says how far off it is and which way to move it (forward = towards the thrower). It passes
   only when the ball stays inside the tolerance (default 3 cm) **for 2 s continuously**, with ≥ 70 % of frames
   detected, no gap > 0.3 s, σ ≤ 1.5 cm and the ball centre at ball-radius height (±4 cm). With "snap" (default on)
   the origin moves to the measured ball position, and the virtual goal moves with it. The result is stored as
   `home_check` in `calib.json`. If the ball is not seen, the LiDAR cannot see the home spot: move the virtual goal
   forward, apply, check again.
5. Remove the ball and **put the robot where the ball was**: midpoint between the feet on that spot, toes towards
   the thrower, standing square; then start the robot program (it takes its heading at start as 0°).
6. **⑤ Robot markers** (only needed for LiDAR robot localisation, §7): with the ball removed, "Measure markers
   (2 s)" accumulates 40 frames of bright points (reflectivity ≥ 100) within 0.8 m of home, clusters them, and lists
   candidates (usable: size < 10 cm, hit rate ≥ 15 %). With the robot exactly on home, "Save as template" stores the
   3 markers as `markers_body`; later measurements give the robot's offset from home (2-D Kabsch fit).
   "Set as home spot" makes the robot's current stance the home spot.

Command-line fallback: `run_live.sh --calib` prints, once per second, the mean Trunk position of a resting ball and
the `--home-x-b / --home-y-b / --lidar-height` that put it at (0, 0, ball radius). An existing `calib.json` always
wins over these flags.

## 6. What the ball node does (and does not)

Does:

- Per frame: `pointcloud2_to_xyz_intensity()` → `LidarBallExtractor.extract()` with these settings (environment
  variable overrides in brackets, see `_extractor_argv()`): reflectivity ≥ 120 (`JT128_REFLECTIVITY_THRESHOLD`),
  ball radius 0.115 m (`JT128_BALL_RADIUS`), cluster tolerance 0.08 m (`JT128_CLUSTER_TOLERANCE`), ≥ 2 bright points
  (`JT128_MIN_BRIGHT_POINTS`), cluster extent ≤ 0.35 m (`JT128_MAX_CLUSTER_EXTENT`), centre offset 0.10 m
  (`JT128_CENTER_OFFSET`), range 0.1–8 m (`JT128_MIN_RANGE`, `JT128_MAX_RANGE`), workspace in the Trunk frame
  x_b ∈ [0, 6] m, |y_b| ≤ 2 m, z_b ∈ [−3, 3] m (`JT128_WORKSPACE_*`). **The ball is only detected in front of the
  LiDAR plane, within 6 m, and within 2 m sideways.** Unknown command-line arguments are passed to the extractor's
  own `parse_args()` (e.g. `--reflectivity-threshold 100`, `--workspace-x-max 7`).
- Timestamps: the point cloud `header.stamp` (driver `use_timestamp_type: 0` = LiDAR time). The page aligns clocks
  on the first message of each throw, so any sender clock works, as long as it is the capture time.
- Several bright clusters: soft gate towards the linear extrapolation of the last two raw centres (ranking only;
  unused after 0.2 s without a detection).
- With `--robot-pose`: points within `--marker-mask-r` (0.12 m) of the fitted robot markers are removed before the
  ball search (markers are bright, ball-sized blobs that would otherwise capture the gate).

Does not (on purpose):

- No `BallTrackKalman`, `ThrowTrajectoryEstimator` or intercept prediction of the perception package. The release
  detection downstream is a known-gravity χ² fit on **raw, uncorrelated** measurements; filtered points break the
  χ², and a filter fed the in-hand phase biases the velocity.
- Frames without a detection are not sent (no coasting predictions).

Messages:

| to | content |
|---|---|
| page (`--udp-host:--udp-port`, default 127.0.0.1:9870) and every robot (`--robot-udp`) | `{"t": capture time (s), "p": [x_f, y_f, z_f], "b": [x_b, y_b, z_b], "n": cluster points, "tw": LiDAR-PC wall clock at send (s), "pr": processing ms (callback → send), "ag": LiDAR-PC callback time − capture stamp (ms; meaningful only if the LiDAR clock is synced to the LiDAR PC, otherwise a large constant)}` |
| page only | calibration replies `{"type": "calib" \| "floor" \| "markers" \| "progress" \| "calib_error", "id", ...}` |
| page and robots (`--robot-pose`) | `{"type": "robot_pose", "t", "x", "y", "yaw", "rms", "rms_z", "candidates"}` (field frame, yaw 0 = facing the thrower) |

`--log x.jsonl` (set by `run_live.sh`) appends every sent detection with `p_b`, `conf`, `n`, `method`.

Control port (UDP 127.0.0.1:`--ctl-port`, default 9871; replies go to the page port): `{"cmd": "get"}`,
`{"cmd": "set", "calib": {...partial...}}` (apply + save), `{"cmd": "floor", "frames": 10}`,
`{"cmd": "markers", "frames": 40, "center_f": [x, y], "radius": 0.8, "thr": 100}`,
`{"cmd": "workspace", "x_min": -1.5, "ttl": 120}`.

Node options:

| option | default | meaning |
|---|---|---|
| `--udp-host`, `--udp-port` | 127.0.0.1, 9870 | page relay (`serve.mjs`) |
| `--robot-udp` | `$K1_ROBOT_UDP` or none | `host:port[,host:port]`, e.g. `192.168.10.102:9872` |
| `--ctl-port` | 9871 | calibration control port (127.0.0.1) |
| `--calib-file` | `$K1_CALIB_FILE` or `~/.config/k1_jt128/calib.json` | calibration; `''` = none |
| `--home-x-b`, `--home-y-b`, `--lidar-height` | 0.56, 0, 1.79 (env `K1_HOME_X_B`, `K1_HOME_Y_B`, `K1_LIDAR_HEIGHT`) | used only without a calibration file |
| `--qos` | reliable | point cloud subscription reliability |
| `--calib` | off | print resting-ball means every second |
| `--robot-pose` | off | track the robot markers and send `robot_pose` |
| `--pose-thr` | `$K1_POSE_THR` or 100 | marker reflectivity threshold |
| `--pose-center X Y` | 0 0 | first search centre for the markers (field) |
| `--pose-radius` | 1.0 m | marker search radius around the last pose / centre |
| `--pose-yaw-max` | 60° | only fits with the robot facing the thrower within this are sent (no 180° flips) |
| `--marker-mask-r` | 0.12 m | marker points hidden from the ball search |
| `--perception-dir` | `$JT128_PERCEPTION_DIR` or bundled | external extractor checkout |
| `--log` | none | JSONL log of sent detections |
| `--replay x.jsonl` | – | replay a recorded `ball_state` JSONL of the original perception pipeline (no ROS) |

## 7. Robot markers and the marker tool

LiDAR robot localisation is optional (`--robot-pose`, off by default). The robot program takes the median over
about 1 s of `robot_pose` messages while standing.

**Marker placement** (recommended): 3 retro-reflective markers on rigid trunk points (not the arms; the head only if its joints are held, see below), visible from
the LiDAR (in the default mounting the LiDAR is behind and above the robot), forming a clearly scalene triangle
(all three sides different, so the assignment is unambiguous), spacing ≥ 15 cm, each marker < 10 cm. The tracker
accepts clusters smaller than 10 cm seen in ≥ 30 % of the last 6 frames, at marker height (template z ± 15 cm, so
a ball on the floor is not taken), and a fit with xy rms ≤ 3 cm, every marker within 4.5 cm, z rms ≤ 5 cm.
A good trunk-only choice is both shoulder tops + a 5–10 cm rod on the middle of the back. On our real robot we used
head top + both shoulder tops, recorded in the waiting pose (this works because the head joints are held there
while waiting); template coordinates and the reasoning are in
[`docs/lidar_setup.md` §6](../../../docs/lidar_setup.md#6-robot-markers-optional-localisation).

**Marker tool** (`run_marker_tool.sh`, same ROS settings as `run_live.sh`; open `http://<lidar-pc>:8091`). It
subscribes to `/lidar_points` itself and can run next to the ball node, so the driver must be running
(`run_live.sh` or the driver alone). Without a LiDAR: `run_marker_tool.sh --fake` (synthetic cloud; robot position,
marker misplacement and ball position adjustable on the page; calibration file `/tmp/k1_marker_tool_fake_calib.json`).
It uses the same calibration file and the same `RobotPoseTracker` as the ball node, so the pose shown is the pose
the robot receives. Options: `--port 8091`, `--thr 100` (= `--pose-thr`), `--ball-thr 120`, `--radius 1.0`,
`--center X Y`, `--calib-file`, `--ctl-port 9871`, `--out-dir ~/k1_marker_verify`.

Page:

- **3D point cloud**: orange = reflectivity ≥ threshold; marker candidates green = usable, red = rejected with the
  reason (too big / low hit rate / wrong height); cyan = fitted template and robot heading; white = selected
  verification target; yellow = ball. Bottom left: top view of 1.2 m around the robot (5 cm grid).
- **Pick → fit rigid body** (main method): click bright points (3D view, top view or candidate table) and assign
  them as T (trunk marker = robot position), L (left shoulder), R (right shoulder). Picked points follow the robot
  (15 cm gate). With the robot standing still, "Fit rigid body" averages 1 s: origin = T (plus an optional body
  offset) projected to the floor, x forward = perpendicular to the L→R line; a swapped L/R is corrected
  automatically. Then every frame fits this rigid three-point body to the picked points. A table compares the
  automatic fit (the ball node's algorithm), the picked rigid body, and the geometric pose (T + shoulder line).
- **Template**, other ways; then "Write to calibration" (through the ball node's control port if it runs, else
  directly into `calib.json`):
  - a) robot on the home spot facing +x: store the current stance. Any placement error is baked into the template.
  - b) symmetric pair: two trunk markers mirror-symmetric left / right + d (how far the feet centre is in front of
    the pair's midpoint). Heading and origin follow from geometry, not from placement. 1 cm misplacement at 25 cm
    spacing ≈ 2° heading.
  - c) type body coordinates (x forward, y left, z up, origin = floor point between the feet).
- **Spacing check**: the three pairwise distances measured by the LiDAR vs tape measure; should agree to ≤ 1 cm.
- **Verification protocol**: (1) tape the field +x axis on the floor using the ball helper (the yellow ball
  candidate, 1 s mean): put the ball where the readout is (0, 0) and (2, 0) and mark both; (2) tape the target
  poses along that axis (defaults: origin, 20 cm forward / back / left / right, ±10°, ±20°; editable); (3) put the
  robot on a target, select it, press "Capture" (2 s): mean, σ and error; **pass = position ≤ 2.5 cm and heading
  ≤ 2°**. Results are appended to `~/k1_marker_verify/results.jsonl` and can be exported as CSV.
- Every accepted pose is logged to `~/k1_marker_verify/pose_<time>.jsonl` (LiDAR stamp + wall clock) for offline
  comparison with the robot's IMU yaw.

## 8. Running

On the LiDAR PC (copy `web_demo/` there, `npm install && npm run vendor`):

```bash
export K1_JT128_WS=~/jt128_ws                     # Hesai driver workspace
web_demo/tools/jt128/run_live.sh                  # driver + ball node + web server (:8000) + echo (:9873)
web_demo/tools/jt128/run_live.sh --robot-udp 192.168.10.102:9872   # also send to the robot
web_demo/tools/jt128/run_live.sh --no-driver      # driver started elsewhere / fake clouds / rosbag
web_demo/tools/jt128/run_live.sh stop
tail -f /tmp/k1_live/ball_node.log                # 1 line/s: cloud Hz, ball Hz, processing time, last position or reject reason
curl -s localhost:8000/ball/status                # {"clients": open pages, "relayed": messages relayed}
```

Logs: `/tmp/k1_live/{driver,ball_node,serve,echo}.log` (`K1_LIVE_LOG` changes the directory), detections
`/tmp/k1_live/ball_<time>.jsonl`. Other environment variables of `run_live.sh`: `K1_JT128_CONFIG` (driver config),
`K1_JT128_CORRECTION`, `K1_PERCEPTION_DIR`, `K1_ROS_LOCALHOST_ONLY` (default 0), `RMW_IMPLEMENTATION` (default
`rmw_cyclonedds_cpp`), `K1_ECHO_PORT` (9873); the ball node's own variables (`K1_ROBOT_UDP`, `K1_HOME_*`,
`K1_CALIB_FILE`, `JT128_*`) pass through.

Open the page **on the LiDAR PC** at `http://localhost:8000/?live=1`, or from another machine through an SSH
tunnel: `ssh -fN -L 18000:localhost:8000 user@lidar-pc`, then `http://localhost:18000/?live=1`. Do not open
`http://<lidar-pc-ip>:8000/` for the main page: plain http on a non-localhost address is not a secure context, so
`crossOriginIsolated` is false and onnxruntime cannot use wasm threads. `lite.html` does not need this and can be
opened directly.

Ports: 8000 HTTP (page), 9870 UDP (page ball input), 9871 UDP 127.0.0.1 (calibration control), 9872 UDP (robot
ball / pose input), 9873 UDP (clock probe echo), 8091 HTTP (marker tool).

Robot side: `gk_robot/run.py --ball live` listens on 9872 and does its own release detection, KF and save (see
`gk_robot/README.md`). If the robot receives nothing, check the `live_link.ball` counters in its JSON log. The robot
estimates the LiDAR-PC ↔ robot clock offset with the echo on 9873 (`--clock-host`), which makes `tw` usable as a
one-way latency.

## 9. Verification

| check | result |
|---|---|
| `npm test` on the LiDAR PC (headless loop) | 5 shots, 5 saves, 4 falls all recovered at the first attempt, all walked home; 11× real time |
| fake cloud → ball node (frame round trip) | 82/82 frames detected; error mean x +3.2 / y +0.3 / z −0.7 cm, std ≈ 1 cm |
| fake cloud → node → serve → headless Chromium page (CycloneDDS) | release detected (20 in-hand points dropped, 150 ms after the first flight point), **saved**, one get-up, walked home to 2.6 cm |
| real LiDAR driver | 230,400 points per frame; node processing p50 10–11 ms, max ~20 ms |
| LiDAR PC → robot UDP (bring-up test, 200 messages at 20 Hz) | 0 lost, round trip p50 1.9 ms / max 3.1 ms (the robot's start/end clock probes in later runs measured ~0.5 ms) |

## 10. Troubleshooting

| symptom | cause / fix |
|---|---|
| page shows 0 messages received, `/ball/status` `relayed` = 0 | check `ball_node.log`: no status line every second = no point clouds (DDS, see the next rows); status lines but `ball 0.0 Hz` = no ball in view or wrong threshold (reject reason in brackets, e.g. `too_few_bright_candidates`) |
| two ROS processes do not see each other's topics | **`ROS_LOCALHOST_ONLY` differs.** `source /opt/ros/humble/setup.bash` sets it to 0; a terminal with `export ROS_LOCALHOST_ONLY=1` will not see the nodes of `run_live.sh`, which sets `${K1_ROS_LOCALHOST_ONLY:-0}` explicitly. In other terminals keep the default and `export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp` |
| `sequence size exceeds remaining buffer` | FastDDS (Humble's default RMW) occasionally fails to deserialise large clouds. Use CycloneDDS (`run_live.sh` default) |
| `ros2 topic hz /lidar_points` shows 5–7 Hz or nothing | the CLI's Python is slow on big clouds, and the daemon may have been started under another RMW: `ros2 daemon stop`, retry with the same RMW. Trust the `cloud xx Hz` in `ball_node.log` |
| `serve: DIED` (`EADDRINUSE :8000`) | an old server is still running. `run_live.sh stop` (INT → TERM → KILL by pid file, then checks the port and reports the process holding it) |
| `pkill -f serve.mjs` over SSH kills the SSH session | `-f` matches the SSH command line itself. Use `run_live.sh stop` |
| `node -v` over non-interactive SSH is old | nvm is loaded only in interactive shells: `bash -ilc "..."` or `source ~/.nvm/nvm.sh` (`run_live.sh` does) |
| driver does not start / no clouds | `driver.log`; the LiDAR interface must be on 192.168.1.x; `ping 192.168.1.201`; nothing else may hold UDP 2368 (another driver instance); `K1_JT128_WS` set? |
| cloud at 10 Hz | spin rate not 1200 RPM, see §2 |
| page inference slow | check "ORT wasm threads" in the page's first log line; 1 means the page is not cross-origin isolated (open it via localhost, §8) |
| false detections | hands, reflective clothing, reflective tape on posts pass the reflectivity threshold. Check `n` / `conf` in the JSONL log; raise `JT128_REFLECTIVITY_THRESHOLD` or shrink the workspace (`JT128_WORKSPACE_*`). Robot markers: use `--robot-pose` (masks them) |

## 11. Tests without a LiDAR

```bash
# on a ROS machine: node + server without the driver, then fake clouds
web_demo/tools/jt128/run_live.sh --no-driver
source /opt/ros/humble/setup.bash && export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
python3 web_demo/tools/jt128/fake_jt128_cloud.py --throws 3 --gap 25 --truth /tmp/fake_truth.jsonl
# compare p in /tmp/k1_live/ball_*.jsonl with p in /tmp/fake_truth.jsonl (align on t)

# UDP → page only (no ROS)
python3 web_demo/tools/ball_client.py --demo
python3 web_demo/tools/jt128/jt128_web_ball_node.py --replay <ball_state.jsonl>   # recorded ball_state logs hold filtered positions: for plumbing only

# marker tool without ROS
python3 web_demo/tools/jt128/marker_tool.py --fake     # http://localhost:8091
```

Without ROS at all, the extractor can be exercised directly in Python: `from perception import
lidar_ball_extractor_node as lbe` (from this directory) needs only numpy.

Headless page test: `live_e2e_pw.mjs <url> <seconds>` (needs `playwright-core` + `chromium-headless-shell`; run it
from a directory where `playwright-core` resolves, e.g. copy it to a scratch dir with `npm i playwright-core`).
It opens `?live=1`, prints the page log every 2 s and saves a screenshot at the end. The headless browser runs
slower than real time, so leave ≥ 25 s between fake throws; otherwise the next ball arrives while the robot is
still walking back and is only tracked, not saved.
