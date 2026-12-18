# Field test runbook: LiDAR + robot + PC

What to run at each stage, which number to look at, and where to look when something goes wrong.
Physical setup (LiDAR placement, calibration, markers, network): [`lidar_setup.md`](lidar_setup.md).

```
JT128 ──▶ LiDAR PC (ROS 2 driver + jt128_web_ball_node.py) ──UDP :9870──▶ serve.mjs :8000 ──▶ page ?live=1 / lite.html
                         └──UDP :9872 (--robot-udp)──▶ robot: gk_robot/run.py --ball live
           udp_echo.py :9873 ◀── clock probe ── robot
```

| machine | role |
|---|---|
| LiDAR PC (`$K1_LIDAR_HOST`) | LiDAR driver, ball node, web server, clock echo |
| robot (`booster@192.168.10.102`, reachable from the LiDAR PC's robot NIC) | `~/gk_robot_deploy` |
| your laptop | deploy, analysis, sim comparison |

Throughout, `python` means an environment with the requirements in the top-level README (CPU is enough).

## 0. Before leaving (laptop)

1. Deploy the web demo + LiDAR tools to the LiDAR PC:
   ```bash
   rsync -az --exclude node_modules --exclude 'test/*.json' --exclude 'test/*.log' --exclude __pycache__ \
     --exclude recordings web_demo/ $K1_LIDAR_HOST:~/k1_web_demo/
   ssh $K1_LIDAR_HOST 'bash -ilc "cd ~/k1_web_demo && npm install && npm run vendor"'
   ```
2. Deploy the robot program: `gk_robot/upload_robot.sh` (see the header of the script for `K1_ROBOT_HOST` and
   the optional jump host; the robot is usually only reachable through the LiDAR PC). It uploads the code and the
   ONNX files, installs `onnxruntime` if missing, and runs a policy self-test on both ends.
3. Pack: the reflective ball, safety rope and gantry, soft mats, three marker balls (optional stage).

## Stage 0: start-up and calibration (LiDAR PC)

| step | command / action | pass criterion |
|---|---|---|
| LiDAR at 20 Hz | set 1200 RPM (Hesai web UI / PTC tool) | consecutive frames 0.05 s apart in `driver.log` |
| start the chain | `~/k1_web_demo/tools/jt128/run_live.sh --robot-udp 192.168.10.102:9872` | driver / ball_node / serve / echo all `running` |
| node status | `tail -f /tmp/k1_live/ball_node.log` | `cloud 20.0 Hz`; `ball 20 Hz` with a ball in view |
| open the page | on the PC: `http://localhost:8000/?live=1` | "SSE connected" at the top |
| calibration ①–③ | 📐 panel: floor fit → goal (virtual by default) → home spot → apply and save | LiDAR height matches a tape measure; goal and home spot look right in 3D |
| home check ④ | put the ball in the cyan ring until it holds 2 s | ✅; enter the measured σ in the main page and in `lite.html` |
| place the robot | remove the ball, feet midpoint on that spot, toes towards the thrower | – |

Marker template (step ⑤) is part of the optional localisation stage below.

## Stage 1: ball only – check the save rate against real throws

1. Open `http://localhost:8000/lite.html`, note `stage1`, press record.
2. Throw 20–30 balls: **from 3–4 m, medium force, slightly upwards (≈ 0.8 s flight), arriving 0.25–0.9 m high and
   within 1.3 m to either side, no bounce**. The thrower must not wear reflective clothing.
3. For every throw: release detected (counter +1); detection delay ≈ 90–150 ms at 20 Hz; error table column
   "0.4 s before" < 10 cm; frame interval ≈ 50 ms.
4. Stop recording, then on the laptop:
   ```bash
   scp $K1_LIDAR_HOST:~/k1_web_demo/recordings/*stage1*.jsonl web_demo/recordings/
   python -m gk_robot.recording_to_throws web_demo/recordings/*stage1*.jsonl -o /tmp/stage1.json
   python -m gk_robot.run_live_sim /tmp/stage1.json --out gk_robot/results/stage1_sim.json
   ```
   This gives the save rate of **the robot program (waiting in STAND_PVT) in simulation against these real
   throws**. Look at `effective_and_flight_ge_0_6s`; the synthetic-throw baseline is 36/40 at 20 Hz.

**Pass**: nearly every release detected; save rate in the effective region close to the baseline. If it is clearly
lower, check the error table and the per-throw speed / crossing point printed by `recording_to_throws`: too fast,
too high, or a measurement problem.

## Stage 1b: robot with a virtual ball, get-up (sim-to-real)

On the robot first:
```bash
source /opt/booster/BoosterRos2Interface/install/setup.bash
export PYTHONPATH=/opt/booster/python3/site-packages:$PYTHONPATH   # SDK binding with GetMode/GetStatus
cd ~/gk_robot_deploy
```

| # | command | what to check |
|---|---|---|
| a | `python3 -m gk_robot.sdk_probe` | the current mode can be read |
| b | `python3 -m gk_robot.run --backend real --shadow --repeat --out logs/s1b_shadow`, Enter fires, Ctrl-C ends | `loop_s` median ≈ 20 ms, max < ~30 ms (our robot: 19.9 / 26–27 ms); `/low_state` age |
| c | rope attached: `python3 -m gk_robot.run --backend real --live --out logs/s1b_save --y -0.5 --z 0.5` | custom mode → stands → dives → damping → kDamping |
| d | robot lying face down (vendor damping mode): `python3 -m gk_robot.run --backend real --shadow --task getup --out logs/s1b_getup_shadow_prone`; repeat face up | `getup_log[0].imu.err` < 0.1; terminal prints `get-up match: clip bones_0x frame +n cost c` with c < 1 |
| e | rope slack enough to lie flat: `python3 -m gk_robot.run --backend real --live --task getup --out logs/s1b_getup` | custom with zero stiffness → settle → match → follows the clip up (6–9 s) → hand-over |
| f | `python3 -m gk_robot.run --backend real --live --task save_getup --out logs/s1b_sg --y -0.5 --z 0.5` | dive → fall → get up → stand |

Compare with sim (laptop, after `gk_robot/upload_robot.sh pull`):
```bash
python -m gk_robot.run --backend sim --y -0.5 --z 0.5 --out gk_robot/logs/sim_s1b_save
python -m gk_robot.compare_logs gk_robot/logs/sim_s1b_save gk_robot/logs/real/s1b_save --out gk_robot/logs/cmp_s1b_save
python -m gk_robot.run --backend sim --task getup --init-from gk_robot/logs/real/s1b_getup --out gk_robot/logs/sim_s1b_getup
python -m gk_robot.compare_logs gk_robot/logs/sim_s1b_getup gk_robot/logs/real/s1b_getup --out gk_robot/logs/cmp_s1b_getup
```
Look at the per-window joint / IMU differences in `cmp_*.txt` and at `*_joints.png` for joints that don't follow
their command.

### Get-up (track policy, default)

`--task getup` / `save_getup` use `--getup track`: the sensor-only DAgger student that tracks the 6 get-up
clips. Sequence: custom mode (kp = 0) → settle ≥ 1 s until still → IMU check → motion matching picks clip and
start frame → follows the clip (6–9 s; slower than the static policy's 2.5 s, expected) → hand-over.

Checked offline from 6 real lying poses before going live:

| | μ 0.8 | μ 1.2 | μ 1.5 | μ 0.8–1.5 + 1-step actuation delay |
|---|---|---|---|---|
| track | 6/6 | 6/6 | 6/6 | 18/18 |
| static (got stuck on the real robot) | 6/6 | 0/6 straddle stuck | 0/6 | – |

Offline get-up check after every shadow / live run:
```bash
gk_robot/upload_robot.sh pull
python -m gk_robot.tools.real_init_track --logs 'gk_robot/logs/real/s1b_getup*.npz' --delay
python -m gk_robot.run --backend sim --task getup --init-from gk_robot/logs/real/s1b_getup --out gk_robot/logs/sim_s1b_getup --video
```
Before going live: shadow match cost < 1 and the offline check stands at all three μ.

During live get-up:
- Keep your hands off the rope while it rises; it first pulls the legs into the clip's pose, then pushes up.
- `lost the reference` = gravity direction off the reference by > 0.8 for more than 10 consecutive steps (fell back): re-settle,
  re-match, up to 3 attempts, then damping. `timeout` (12 s without standing) retries the same way.
- Hand-over (`--after-up walk`, default): once the reference trunk height ≥ 0.45 m (`--handoff-z`), tilt < 18°
  and |gyro| < 0.5 rad/s (`--handoff-gyro`) for 0.2 s (`--up-still`), the program switches to the vendor
  locomotion (`kPrepare` → `kWalking` → `Move(0,0,0)`) without waiting for the clip to finish (in sim: 3.7 s
  earlier on median, trunk 0.50–0.55 m, both feet down). It logs IMU for 5 s and exits, **leaving the robot
  standing in kWalking** – stop it with the remote or kDamping. If the switch fails it goes to damping.
  `--after-up damp` restores the old behaviour.
- Remote take-over: at exit (incl. Ctrl-C) the program reads the mode first; if the remote already switched the
  robot out of custom mode it sends nothing.

## Stage 2: robot vs real ball (LiDAR + robot + PC)

| # | command (on the robot) | what to check |
|---|---|---|
| a | `python3 -m gk_robot.run --backend real --shadow --ball live --repeat --out logs/s2_shadow`, throw 10–20 balls | `clock probe ... RTT` at start; `FIRE (... detected xx ms ...)` for every throw |
| b | laptop: `gk_robot/upload_robot.sh pull`, then `python -m gk_robot.analyze_live gk_robot/logs/real/s2_shadow --png gk_robot/logs/s2_shadow.png` | `latency_ms`: node processing, PC→robot (≈ 1 ms), wait for tick (≤ 20 ms); `summary`: releases = fires, `track_err_cm.at_0_4s` median < 10 cm |
| c | rope attached, one throw per run: `python3 -m gk_robot.run --backend real --live --ball live --out logs/s2_live_01` | direction and height of the dive. If it dives late, try `--ball-latency 0.03` |

## Stage 3: real ball + get-up

`python3 -m gk_robot.run --backend real --live --ball live --task save_getup --out logs/s3_01`. Same checks as 2c
and 1b-f.

## Optional stage: robot localisation with markers

1. Fix 3 reflective markers (see [`lidar_setup.md` §6](lidar_setup.md#6-robot-markers-optional-localisation)).
2. Robot standing on the home spot in its waiting pose → calibration step ⑤ "Measure markers" → "Save as template"
   (or the marker tool).
3. Restart the chain with `--robot-pose`: `run_live.sh --robot-udp 192.168.10.102:9872 --robot-pose`
   (add `--pose-thr 60` if a marker is weak). `ball_node.log` prints `robot pose x= y= yaw=` once a second.
4. On the robot add `--pose use` (anchor + save plane follow the robot) or `--pose require` (refuse to fire when
   off the home spot by > 10 cm / 8°).

The configuration of our real saves with get-up (log `gk_robot/logs/real/pose_save22`):
```bash
python3 -m gk_robot.run --backend real --live --ball live --task save_getup --pose use \
    --clock-host 192.168.10.101 --out logs/pose_save22
```

## Troubleshooting

| symptom | check |
|---|---|
| robot log `live_link.ball` = 0 / never fires | `run_live.sh` started with `--robot-udp`? `sudo tcpdump -i any udp port 9872` on the robot; firewall; cable in the PC's robot NIC |
| `clock probe: no reply` | echo running in `run_live.sh`? port 9873. Only affects the latency statistics |
| `ball released but not ready` | the robot hasn't stood for `--wait` (3 s) yet, or the previous throw isn't finished |
| release not detected / late | LiDAR at 20 Hz? ball too fast (flight < 0.6 s) or bounced; σ set too small, so normal flight is classified as a trajectory break |
| false detections (people, clothing) | cluster size `n` in `ball_node.log`; `JT128_REFLECTIVITY_THRESHOLD`; no reflective clothing |
| control loop overruns (`loop_s` regularly > 30 ms) | robot CPU load (`top`); the `rel` sender thread; try `--getup-cmd pos` for comparison |
| can't enter custom mode while lying | firmware restriction: try via prepare mode or help the robot to sitting; the program exits before sending anything |
| track get-up keeps saying `lost the reference` | run the offline get-up check; look at `getup_ref` and `getup_action`. If sim stands from the same pose and the robot doesn't: delay or torque saturation (`tau`, `state_age`) |
| legs slip / straddle while rising | should not happen with track (stands at μ 1.5); compare with `--getup static` |
| `IMU check failed` before get-up | attitude estimate disagrees with the accelerometer while lying; inspect the log |
| page sluggish | use `lite.html`; check its "PC → page" latency |
| robot tips forward while waiting in STAND_PVT | known marginal case on soft ground (see the top-level README, "Known issues") |
| anything | **Ctrl-C** = 1 s damping, then kDamping. `kill` / a dropped ssh session (SIGTERM / SIGHUP) and a `/low_state` dropout take the same path |

Logs: robot `~/gk_robot_deploy/logs/` (`upload_robot.sh pull` copies them to `gk_robot/logs/real/`); LiDAR PC
`/tmp/k1_live/` (`ball_*.jsonl`, every detected ball centre) and `~/k1_web_demo/recordings/` (page recordings).
