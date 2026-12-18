# Field setup: LiDAR placement, robot markers, and the deployment chain

This page covers the physical setup on the pitch: where the LiDAR goes, how the field frame is calibrated,
how the robot is marked so the LiDAR can localise it, and how data flows from the sensor to the robot.
For the software details of each piece, see:

- LiDAR node, calibration internals, marker tool: [`web_demo/tools/jt128/README.md`](../web_demo/tools/jt128/README.md)
- robot program: [`gk_robot/README.md`](../gk_robot/README.md)
- browser page (live mode, ball protocol, release detection): [`web_demo/README.md`](../web_demo/README.md)
- step-by-step test day: [`docs/field_test.md`](field_test.md)

## 1. Hardware

| item | what we used | notes |
|---|---|---|
| robot | Booster K1 (22 DoF), stock firmware, ROS 2 Humble on board | program runs on the robot's own CPU (Jetson, ONNX on CPU) |
| LiDAR | Hesai JT128, 20 Hz (1200 RPM) | 10 Hz works but release detection is ~150 ms slower |
| LiDAR PC | any x86 Ubuntu 22.04 + ROS 2 Humble, no GPU needed | runs the Hesai driver, the ball node, the web server; **two Ethernet ports** (or USB NICs) |
| ball | size-5 football (radius 0.115 m) covered with **retro-reflective** material | detection is by reflectivity (≥ 120 by default); an ordinary ball is not seen |
| markers | 3 retro-reflective marker balls (< 10 cm) | only for robot localisation, optional |
| goal | 2.8 m × 1.4 m (training size) – a real goal is optional | the page can use a *virtual* goal |
| safety | gantry + safety rope, soft mats | every stop goes to damping and the robot collapses; only a successful get-up hands over to the vendor walking mode instead |

## 2. Network

```
            Ethernet                       Ethernet
JT128 ─────────────────── LiDAR PC ───────────────────── K1 robot
192.168.1.201             NIC A 192.168.1.100/24         192.168.10.102
                          NIC B 192.168.10.101/24
                              │
                              └── LAN / Wi-Fi ── your laptop (ssh, browser through an ssh tunnel)
```

| port | direction | content |
|---|---|---|
| UDP 2368 | LiDAR → PC | raw point cloud (Hesai driver → `/lidar_points`) |
| UDP 9870 | ball node → web server | ball centres for the page (`{"t","p"}` JSON) |
| TCP 8000 | web server ↔ browser | page + SSE stream `/ball/stream`, status `/ball/status` |
| UDP 9871 | page → ball node (localhost) | calibration commands |
| UDP 9872 | ball node → robot | the **same** ball centres (+ `robot_pose` messages if enabled) |
| UDP 9873 | robot ↔ PC | `udp_echo.py`, used by the robot to measure the clock offset (`--clock-host`) |
| TCP 8091 | marker tool ↔ browser | optional marker template / verification tool |

The IP addresses above are the vendor defaults (Hesai LiDAR, Booster robot subnet). The IP is bound to a NIC,
not to a USB port: if both sides fail to ping, the cables are probably swapped. The NIC with ~10 MB/s of
incoming traffic is the LiDAR one.

Open the page **on the LiDAR PC itself** (`http://localhost:8000/?live=1`) or through an ssh tunnel
(`ssh -fN -L 18000:localhost:8000 $K1_LIDAR_HOST`, then `http://localhost:18000/?live=1`). A plain
`http://<pc-ip>:8000` from another machine is not a secure context, so onnxruntime-web falls back to one thread.
The light page `lite.html` (no 3D, no physics) works from any address.

## 3. Coordinate frames

| frame | definition |
|---|---|
| lidar | the JT128's own frame (`hesai_lidar`). The sensor is mounted **on its side**, +Z_lidar pointing at the thrower |
| body *b* | origin at the LiDAR; X_b = Z_lidar (towards the thrower), Y_b = X_lidar (left), Z_b = Y_lidar (up), then levelled with the floor fit (`level_rpy`) |
| field *f* | origin = **home spot on the floor** (midpoint between the robot's feet), +x towards the thrower, +y to the robot's left, +z up, metres |

Conversion (`jt128_web_ball_node.py: FieldFrame`, `web_demo/public/js/calib.js`):

```
b = R(level_rpy) · (s ⊙ p_lidar)          R(r, p, y) = Rz(y)·Ry(p)·Rx(r),  s = lidar_axis_sign (default 1 1 1)
f = Rz(−yaw) · (b − [home_x_b, home_y_b, −lidar_height])
```

`level_rpy` is the whole LiDAR-to-body rotation: nominally (π/2, 0, π/2) for the side mount below, replaced by the
floor fit (step 1 of the calibration), which also absorbs small tilts.

Everything downstream (page, robot program, logs) is in the field frame. In that frame the training geometry is:
goal line at x = −0.6 m, robot trunk at x = 0, **save plane at x = +0.1 m**, goal 2.8 m wide and 1.4 m high,
y < 0 is the robot's right.

## 4. Where to put the LiDAR

The setup we used, and the constraints behind it:

```
          thrower (3–4 m from the robot, throws by hand)
                 ●
                 │  +x
                 │
     ┌───────────┼───────────┐   save plane  x = +0.10
     │           ▲ robot     │   home spot   x =  0     (robot faces +x)
     │           │           │
     └───────────┼───────────┘   goal line   x = −0.60
                 ■ LiDAR on a stand behind the goal line, ~1.8 m high,
                   lying on its side, looking at the thrower
```

- **Behind and above the robot, on the goal axis.** Our LiDAR sits at the goal line, about 0.56 m behind the
  home spot and ~1.79 m above the floor. It sees the whole flight from the thrower's hand to the save plane,
  and the robot's head and shoulders from above for the markers.
- **Mount it on its side** so that +Z_lidar points at the thrower (the nominal `level_rpy = (π/2, 0, π/2)`
  assumes this). Small tilts are removed by the floor fit. For a different mounting, set the nominal rotation /
  axis signs with `JT128_LIDAR_TO_BODY_RPY` / `JT128_LIDAR_AXIS_SIGN` (see the jt128 README), then redo the floor fit.
- **The ball must be visible between the hand and the save plane.** The node's workspace is x_b ∈ [0, 6] m,
  |y_b| ≤ 2 m. The thrower stands 3–4 m in front of the robot.
- **Near the sensor the ball can be hard to see** (dense points / blind zone right in front of a post-mounted
  sensor). If a ball resting on the home spot is not detected reliably, move the home spot forward with the
  virtual goal (calibration step 2) rather than moving the robot to an unobservable spot.
- **Keep reflective clutter out of the workspace**: hi-vis vests, reflective strips on goalposts, shoes with
  reflective trims all pass the reflectivity threshold. Check the cluster size `n` in `ball_node.log`, tune
  `JT128_REFLECTIVITY_THRESHOLD` or the workspace if needed.
- **Re-do the floor fit whenever the LiDAR is touched.** Everything else in the calibration is relative to it.

On the LiDAR PC, `run_live.sh` needs `K1_JT128_WS` (colcon install of the Hesai ROS 2 driver); optional
overrides are `K1_JT128_CONFIG`, `K1_JT128_CORRECTION`, `K1_HOME_X_B / K1_HOME_Y_B / K1_LIDAR_HEIGHT`,
`K1_ROBOT_UDP`, `K1_POSE_THR`, `JT128_REFLECTIVITY_THRESHOLD` (full list in the jt128 README).

## 5. Calibrating the field frame (once per setup)

Done on the page `?live=1`, calibration panel (📐). The result is saved to
`~/.config/k1_jt128/calib.json` on the LiDAR PC (each save is appended to `calib.json.history.jsonl`, so
you can roll back). The node reloads it immediately, no restart needed.

1. **Floor**: fit the floor plane → LiDAR height and tilt (`level_rpy`). Only redo when the LiDAR moved.
2. **Goal**, one of:
   - *virtual goal* (default): type / nudge the goal-line centre (forward / left of the LiDAR, metres) and its
     heading; goal size = training size (2.8 × 1.4 m). Use this when the LiDAR is on the goal and cannot see well
     right in front of itself – shift the virtual goal forward until the home spot is somewhere the LiDAR sees
     clearly.
   - *measured posts*: hold the ball against the inside of the left and right posts, on the goal line, 2 s each
     (crossbar optional).
3. **Home spot**: goal centre + 0.6 m along the goal normal (training geometry), heading = goal normal →
   **Apply and save**.
4. **Home check**: the cyan ring in the 3D view is the home spot (white ring = tolerance). Start the check and put
   the ball on it; the page tells you how far and in which direction to move it. It passes when the ball stays
   inside the tolerance (default 3 cm) for **2 s continuously**, ≥ 70 % of frames detected, no gap > 0.3 s,
   σ ≤ 1.5 cm, and the ball centre is ~one radius above the floor. With *snap* enabled (default) the origin is
   moved to the measured ball position (and the virtual goal moves with it), which also absorbs the detector's
   directional bias (~3 cm along x) at that spot. Enter the measured σ in the page's "measurement σ" field.
5. Take the ball away and **put the robot on that spot**: midpoint between the feet on the spot, toes towards
   the thrower, standing square. The robot program takes its heading at start-up as yaw 0 (unless the marker pose
   is used, see below).

Command-line fallback: `run_live.sh --calib` prints the mean position of a resting ball and suggested
`--home-x-b / --home-y-b / --lidar-height`; but whenever `calib.json` exists it wins.

## 6. Robot markers (optional localisation)

Without markers, the robot program assumes it stands exactly on the home spot facing +x. In our tests a
misplaced robot was the main unknown when real saves were missed, so we added LiDAR localisation with three
retro-reflective markers.

**What it does.** With `--robot-pose` the ball node matches the three markers against a saved template every
frame and sends `{"type": "robot_pose", ...}` messages to the page and the robot. The robot side takes the median
over ~1 s and locks the pose once it has been steady for 2 s (`--pose-lock-s`, `--pose-lock-xy`,
`--pose-lock-yaw`; a flipped / mirrored fit is never accepted). Then:

- `--pose use`: the measured start pose is used as the IMU anchor and heading, and the **save plane moves with the
  robot** (plane = start x + 0.1 m; the release-detection gates move too).
- `--pose require`: additionally refuses to fire when the robot is more than `--pose-tol` (0.10 m) /
  `--pose-yaw-tol` (8°) away from the home spot.
- `--home X Y YAW_DEG` is the manual alternative (tape-measured pose) when the LiDAR can't see the robot.

Sim results (`gk_robot/run_live_sim.py --offset`): with the pose known vs unknown, a 15 cm lateral offset gives
34 vs 27 saves / 40, a 10° heading error 32 vs 29. A 15 cm fore/aft error can't be compensated (25 vs 25:
the policy has no "distance to the save plane" input), so only the placement check helps there. Standing further
forward than the home spot also costs saves (0.3 m: 15/20, 0.6 m: 10/20, home: 17/20) because the ball crosses
earlier and higher.

**Where to put the markers.**

- Rigid points that are **visible from the LiDAR** (behind and above the robot in our setup) **while the robot
  stands waiting**. Localisation is only needed before the shot; get-up uses proprioception only.
- No arms (they move while standing). Trunk is best.
- The three distances must be **clearly different** (no symmetric triangle), each ≥ 15 cm apart, marker size
  < 10 cm, rigidly fixed.
- What we used on the real robot: **top of the head + top of the left shoulder + top of the right shoulder**.
  Template (body frame: x forward, y left, z up, origin = floor point between the feet), metres:
  head (−0.008, 0.001, 0.997), left shoulder (0.035, 0.068, 0.837), right shoulder (0.031, −0.074, 0.833).
  This works because the head joints are held at their stand pose while waiting. The template only matches the
  posture it was recorded in (our standing pose `STAND_PVT`), so record it in that posture.
  An alternative that avoids the head: both shoulder tops + a 5–10 cm rod in the middle of the back.
- One of our shoulder markers returned only ~90 reflectivity, so we ran the node with `--pose-thr 60`
  (default 100). Check the marker candidates in the marker tool before lowering it further.

**Recording the template.** Either on the page (calibration step ⑤: robot on the home spot in its standing
pose → "Measure markers" → "Save as template") or with the marker tool (`run_marker_tool.sh`, port 8091), which
also supports a geometric template (two symmetric markers + offset) and typed body coordinates. The marker tool
has a verification protocol: lay out target poses with the ball (origin, ±20 cm, ±10°, ±20°), place the
robot on each, capture 2 s; pass = ≤ 2.5 cm and ≤ 2°. Compare the LiDAR inter-marker distances with a tape
measure too (≤ 1 cm).

On synthetic data (ball and clutter nearby) the tracker identified the markers 300/300 times with a median
position error of 0.3 cm and 0.7° heading.

## 7. Deployment chain (data flow)

```
JT128 ──UDP 2368──▶ Hesai ROS 2 driver ──/lidar_points──▶ jt128_web_ball_node.py
                                                         (reflectivity + clustering → raw ball centre,
                                                          → field frame; optional marker pose)
     ┌───────────────────────────────────────────────────┴───────────────────────┐
     ▼ UDP 9870                                                                    ▼ UDP 9872
 serve.mjs :8000 ──SSE──▶ page ?live=1 / lite.html                      robot: gk_robot/run.py --ball live
                          (digital twin, monitoring, calibration)          live_link.py → balllink.py
                                                                           release detection (χ² ballistic fit)
                                                                           → Kalman filter → intercept (y*, z*, t*)
                                                                           → save policy ONNX (50 Hz)
                                                                           → [fell] settle → get-up policy
                                                                           → hand-over to vendor walking mode
```

Design choices that matter in practice:

- The node sends **raw, uncorrelated ball centres with the LiDAR capture time**, no filtering and no
  coasting. Release detection fits a known-gravity ballistic arc to the most recent ≥ 0.12 s and tests χ²; points
  before the release (ball in the hand, accelerating at tens of m/s²) are dropped. A Kalman filter fed from the
  first hand movement is biased by metres.
- The robot runs its own copy of the release detector and the KF (`gk_robot/balllink.py`, a line-by-line port of
  `web_demo/public/js/balllink.js`; parity ≤ 4e-15). The page is only a monitor, the robot does not depend on it.
- Clock: the first message after a pause (> 1 s) fixes the robot-clock − LiDAR-clock offset for the whole throw,
  so batched or delayed packets don't compress time. `--ball-latency` can subtract a fixed pipeline delay
  (default 0).
- Every message also carries latency fields: `tw` (PC send wall time), `pr` (node processing ms), `ag` (receive
  time − capture stamp, meaningful only if the LiDAR clock is synced). The robot measures the PC↔robot clock offset
  against `udp_echo.py` at start and end, and `python -m gk_robot.analyze_live <log>` splits the latency into
  processing / network / waiting-for-the-control-tick and computes per-throw release-detection delay and KF
  intercept error.

Measured on the real setup: the network hop PC → robot ≈ 1 ms (round trip p50 ~0.5 ms in the robot's clock probes;
1.9 ms p50 / 3.1 ms max in the initial 200-packet bring-up test), waiting for the 50 Hz control
tick ≤ 20 ms, node processing ~10 ms per frame; release detected ~90–150 ms after the ball leaves the hand at
20 Hz; KF intercept error ≤ 5 cm 0.2 s before the plane on the throws we analysed.
