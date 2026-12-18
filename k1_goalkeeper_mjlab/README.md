# k1_goalkeeper_mjlab: dive-save and fallback get-up training for the Booster K1

This package holds the [mjlab](https://github.com/HybridRobotics/mjlab_research) tasks that
trained the goalkeeper's **dive-save policy**, plus the reference-free **fallback get-up**.
The main get-up (a SuperMimic teacher distilled into a sensor-only student) and the walk tracker
used by the browser demo are in [`../supermimic_k1`](../supermimic_k1/README.md).

```text
k1_goalkeeper_mjlab/
├─ src/k1_goalkeeper_mjlab/
│  ├─ k1/          robot cfg (K1_22dof.xml, actuators, ready pose), save env cfg, recipe lineage
│  │               (arms.py), Save-K1 schedule (save_task.py), actuation DR (save_dr_task.py), PPO cfg
│  ├─ mdp/         shot command (ballistic ball, idle wait, curricula), Kalman ball tracker,
│  │               observations, rewards, terminations, metrics, delayed-action term
│  ├─ amp/         AMP style reward (discriminator inside the reward term) + motion library loader
│  ├─ rl/          region mixture-of-experts actor (left / right expert, routed by the KF intercept)
│  ├─ getup/       reference-free get-up tasks (free -> slow -> quasi-static no-hands)
│  └─ cli.py       k1-train / k1-play / k1-list-envs (registers the tasks, then runs mjlab's scripts)
├─ scripts/
│  ├─ run_save.sh             stage 1: Save-K1 from scratch + grid eval
│  ├─ run_save_dr.sh          stage 2: SaveDR fine-tune + grid eval of every snapshot
│  ├─ point_grid_compare.py   save-rate grid (fixed (y, z) targets x flight-time bands)
│  ├─ getup_free_eval.py      get-up success rate from random drops / prone / supine
│  ├─ check_setup.py          offline checks of model, task shape and shot physics (no GPU)
│  └─ check_standing.py       zero-action standing check of the actuator gains / spawn
└─ checkpoints/               released policies, each with params/{env,agent}.yaml
```

## Tasks

| task id | what | released checkpoint |
|---|---|---|
| `Mjlab-Goalkeeper-Save-K1` | dive save, trained from scratch with a built-in 4-stage schedule (`k1/save_task.py`) | `checkpoints/oneshot2_12999/model_12999.pt` ("oneshot2"; warm start of SaveDR, fallback) |
| `Mjlab-Goalkeeper-SaveDR-K1` | the Save-K1 end point (final weights, final ball distribution, no schedule) + actuation domain randomisation (`k1/save_dr_task.py`) | **`checkpoints/save_dr_14500/model_14500.pt`** (main save policy) |
| `Mjlab-Getup-K1` | reference-free get-up from random falls (upright + height rewards) | (first stage of the chain, not shipped) |
| `Mjlab-Getup-K1-Slow` | same, with a rise-speed limit and a smaller action scale | (second stage, not shipped) |
| `Mjlab-Getup-K1-Static-NoHands` | slow + centre of mass over the feet before rising + hand/forearm floor-contact cost (`getup/static.py`) | `checkpoints/getup_static_nohands_10248/model_10248.pt` (fallback get-up) |

`checkpoints/*/params/env.yaml` and `agent.yaml` are the configs the runs were launched with.
The registered configs of this release reproduce them, except for values given on the command
line (number of envs, seed, iterations, run name, logger, resume) and one mjlab field added
later (`graph_conditional: null`).

### Save policy interface (deploy contract)

* **Rates:** physics 200 Hz (5 ms), policy 50 Hz (decimation 4).
* **Actions (22):** joint position targets for all 22 joints (head, arms, legs; MJCF order),
  `q_target = q_ready + scale_j * a_j`, per-actuator scales from `k1/constants.py`
  (`action_scale()`), PD gains from the actuator table in the same file. No action filter.
* **Actor observation (78 per frame, 10-frame history = 780, oldest first):**

  | term | dim | notes |
  |---|---|---|
  | base angular velocity | 3 | trunk frame (IMU gyro) |
  | projected gravity | 3 | trunk frame (IMU) |
  | joint position − ready pose | 22 | |
  | joint velocity | 22 | |
  | last action | 22 | |
  | `kf_sigma` | 3 | std of the predicted save-plane intercept (y, z, t) |
  | `kf_intercept` | 3 | Kalman-filter prediction of where (y, z) and when (t) the ball crosses the save plane, in the IMU-anchored frame |

  The actor never sees the ball position itself: a Kalman filter on noisy ball detections (with
  an IMU-dead-reckoned anchor frame) produces the intercept, as the robot program does on the
  real LiDAR ball track. Before the ball is launched the ball terms read zero and the robot is
  held in the ready pose (the "idle" phase, as on the real robot).
* **Actor:** `RegionMoEActorIntercept` (`rl/moe.py`): two MLP experts (512-256-128, ELU),
  left / right, selected by the newest intercept. The critic sees the true ball position and
  velocity (single frame).
* The tracker, IMU-anchor model and observation noise are the same in training and play; play
  only switches the observation corruption off.

### Episode

The ball is thrown from 3–5 m in front of the goal line through a target on the save plane
(|y| ≤ 1.35 m, z 0.25–1.30 m, flight time 0.65–1.5 s with half of the shots in the fast band
0.65–0.85 s), usually after a 0.3–2 s idle wait. A save is a ball stopped or deflected in front
of the line (`stop_ball`). Reward groups: the save; dive / hand reach / hand span with
lateral-need scaling; jump height (gated to balls above head height); landing safety (knee
flexion, impact speed, support force); phase-weighted smoothness; ready pose; foot-lift excess;
hand acceleration; and an AMP style term against human goalkeeper and footwork clips. The full
term list with weights is in `checkpoints/*/params/env.yaml`; how the recipe was assembled is in
`k1/arms.py`.

## Install

Python ≥ 3.11 (3.13 tested), Linux, NVIDIA GPU for training (CPU works for building envs,
short rollouts and export).

```bash
# 1. mjlab: the HybridRobotics research fork (package name "mjlab", 1.6.0; tested at commit 379c55e).
#    It pins mujoco / mujoco-warp 4.0.x, warp-lang, torch and rsl-rl-lib 5.5.2.
git clone https://github.com/HybridRobotics/mjlab_research.git
pip install -e mjlab_research            # or: uv pip install -e mjlab_research

# 2. this package (from the repository root)
pip install -e k1_goalkeeper_mjlab
k1-list-envs | grep -E "Goalkeeper|Getup"
python k1_goalkeeper_mjlab/scripts/check_setup.py
```

The same Python environment runs `../supermimic_k1` once
[SuperMimic](https://github.com/HybridRobotics/supermimic) is installed into it (that needs
Python 3.13). Instead of installing this package, `PYTHONPATH=k1_goalkeeper_mjlab/src` works
too (the training scripts do that). The robot model is read from
`booster_assets/robots/K1/K1_22dof.xml` (override: `K1_MJCF=...`).

## Motion data for the AMP style reward

The save tasks' AMP style reward needs four retargeted reference libraries. They are **not
shipped** (they derive from third-party datasets). Build them with
[`../retarget_v2`](../retarget_v2/README.md#getting-the-data):

| library | directory | source |
|---|---|---|
| `v2fapesp` | `fapesp/` | FAPESP penalty-dive 3D reconstructions (23 clips) |
| `v2gvhmr` | `gvhmr/` | GVHMR reconstructions of goalkeeper dives from video (6 clips) |
| `v2style` | `100style/` | 100STYLE side-stepping / idling (19 clips) |
| `v2lafan` | `lafan1/` | LAFAN1 cross-over steps (1 clip) |

The loader (`amp/motion_lib.py`) reads `<repo>/retarget_v2/out/<directory>/*.npz`; set
`K1_MOTION_ROOT=/path/to/libraries` to read them from elsewhere. A missing library fails at env
construction with a message pointing here. Only **training** needs them: evaluation and export
remove the style term first (`k1.env_cfg.without_amp`, used by `scripts/point_grid_compare.py`);
rewards do not change the policy's inputs or outputs.

If you cannot obtain one of the libraries (for example the GVHMR video clips), remove it from
`V2_LOCO` / `STEP_CLIPS` in `k1/arms.py`. That changes the recipe, so results will differ.

## Training the save policy

Two stages, about 10 h + 2.5 h on one RTX 4090 / 5090 at 4096 envs. Run from
`k1_goalkeeper_mjlab/` (set `PY=/path/to/python` if `python` is not the right one). Checkpoints
and TensorBoard logs go to `logs/rsl_rl/k1_jump_save/<timestamp>_<run>/` (W&B is kept offline).

**Stage 1: `Mjlab-Goalkeeper-Save-K1` from scratch ("oneshot2", 13000 iterations, seed 42).**

```bash
bash scripts/run_save.sh
# = python -m k1_goalkeeper_mjlab.cli train Mjlab-Goalkeeper-Save-K1 \
#     --env.scene.num-envs 4096 --agent.seed 42 --agent.run-name oneshot2_HF
#   followed by the save-rate grid next to the released oneshot2 (logs/oneshot2_HF/grid/grid.md)
```

The schedule (`k1/save_task.py`) runs on the env step counter:

| iterations | stage |
|---|---|
| 0 → 9000 | dive and jump on high balls only (0.88–1.03 m band, raised to 1.05–1.20 m on the save rate; jump rewards on every shot); lateral range 0.90 → 1.35 m on the save rate |
| 4000 → 6000 | smoothness, ready-pose and arm penalties ramp 25 % → 50 % → 100 % |
| 7000 → 8000 | AMP style 25 % → 100 %, pre-dive shift reward; hand-acceleration cost from 8000 |
| 9000 → 13000 | all heights 0.25–1.30 m, jump rewards only for balls above head height, foot-lift cost |

Do not `--agent.resume` this task: the schedule would restart at stage 1. Continue a finished
run with stage 2 instead.

**Stage 2: `Mjlab-Goalkeeper-SaveDR-K1`, warm start from oneshot2 (2000 iterations, 12999 → 14999).**

```bash
bash scripts/run_save_dr.sh                     # warm start = checkpoints/oneshot2_12999/model_12999.pt
WARM=logs/rsl_rl/k1_jump_save/<stamp>_oneshot2_HF/model_12999.pt bash scripts/run_save_dr.sh   # your stage 1
```

The script copies the warm start into a run directory and calls
`cli train Mjlab-Goalkeeper-SaveDR-K1 --env.scene.num-envs 4096 --agent.seed 42
--agent.max-iterations 2000 --agent.resume True --agent.load-run 00_warm_oneshot2
--agent.load-checkpoint model_12999.pt`. Snapshots are saved every 250 iterations and all of
them are scored on the save-rate grid (`logs/save_dr/snapshots/grid.md`). The released policy
is snapshot 14500, chosen by the arm-calibrated evaluation below.

Why stage 2: replaying the real robot's command logs open-loop in MuJoCo showed the legs about
20 ms (one policy tick) and the arms 40–100 ms behind the simulation. Best fit: one tick of
command delay, arm armature 0.01 (model 0.001) and arm friction loss 0.2 N·m. oneshot2 was
trained without delay or randomisation and concedes about 4–5× more goals in that calibrated
simulation. SaveDR randomises per episode an action delay of 0–2 policy ticks, and per env the
arm armature (0.001–0.025), the arm friction loss (0–0.35 N·m) and all PD gains (±15 %). The
observation layout, action scaling and robot-side gains are unchanged, so deployment does not
change. The AMP discriminator is not stored in checkpoints and restarts at every warm start.

## Fallback get-up (optional)

Reference-free get-up, a K1 port of the get-up task of
[booster-mjlab](https://github.com/66Leslie/booster-mjlab) (Apache-2.0): random fallen
states (60 %) or standing (40 %), upright / height / posture rewards with curriculum-ramped
regularisers. The released policy came from a three-step chain (4096 envs, seed 42,
`--agent.logger tensorboard`; checkpoints in `logs/rsl_rl/k1_getup/`):

```bash
cd k1_goalkeeper_mjlab
TRAIN="python -m k1_goalkeeper_mjlab.cli train"
COMMON="--env.scene.num-envs 4096 --agent.seed 42 --agent.logger tensorboard"
$TRAIN Mjlab-Getup-K1 $COMMON --agent.max-iterations 6000 --agent.run-name free_v1
$TRAIN Mjlab-Getup-K1-Slow $COMMON --agent.max-iterations 4000 --agent.run-name slow_v2 \
  --agent.resume True --agent.load-run <stamp>_free_v1 --agent.load-checkpoint model_4250.pt
$TRAIN Mjlab-Getup-K1-Static-NoHands $COMMON --agent.max-iterations 2000 --agent.run-name static_nohands_v3 \
  --agent.resume True --agent.load-run <stamp>_slow_v2 --agent.load-checkpoint model_8249.pt
python scripts/getup_free_eval.py --checkpoint checkpoints/getup_static_nohands_10248/model_10248.pt \
  --mode random prone supine --static-stats
```

(free_v1 was continued from its `model_4250.pt` snapshot, not its last one.) The static policy
keeps the centre of mass at least 3 cm inside the feet before rising, but its hands still touch
the floor before the rise. It relies on the feet sliding at the training friction (μ = 0.8)
and got stuck straddled on a high-friction floor on the real robot. The robot program therefore
uses the SuperMimic-based student by default and keeps this policy as a fallback.

## Evaluation

**Save-rate grid (nominal simulation, play cfg, no DR).** Every policy plays identical shots
aimed at a 5 × 5 grid (y = −1.3 … 1.3 m, z = 0.30 … 1.30 m), 8 shots per point, in three
flight-time bands, each after a 1 s idle wait:

```bash
MUJOCO_GL=egl python scripts/point_grid_compare.py --out logs/grid --no-video \
  --ys=-1.3,-0.7,0,0.7,1.3 --zs 0.30,0.60,0.90,1.10,1.30 --reps 8 \
  --policy "save_dr:Mjlab-Goalkeeper-SaveDR-K1:checkpoints/save_dr_14500/model_14500.pt" \
  --policy "oneshot2:Mjlab-Goalkeeper-Save-K1:checkpoints/oneshot2_12999/model_12999.pt"
# --device cpu without a GPU (slow); drop --no-video for side-by-side videos (needs imageio-ffmpeg, pillow)
```

**Goals conceded in the arm-calibrated simulation (deployment code path).** Export the
checkpoint to ONNX and run it through the robot program's MuJoCo backend, nominal and with the
fitted arm lag (`gk_robot`, needs `onnxruntime`):

```bash
# from the repository root
python web_demo/tools/export_policies.py --gk-only \
  --gk-ckpt k1_goalkeeper_mjlab/checkpoints/save_dr_14500/model_14500.pt --gk-out /tmp/save_dr.onnx
python -m gk_robot.tools.save_dr_eval --episodes 200 \
  --policy oneshot2=gk_robot/assets/goalkeeper_oneshot2.onnx --policy save_dr=/tmp/save_dr.onnx
```

`export_policies.py` re-implements the MoE actor in plain torch and checks it against
`RegionMoEActorIntercept` and against the exported ONNX (input `obs` [1, 780], output `action`
[1, 22]). The released `gk_robot/assets/goalkeeper.onnx` is this export of `model_14500`.

## Results

Goals conceded out of 200 shots in the robot program's simulation (shots in the policy's
effective save region; seeds 11 / 23):

| policy | nominal sim | arm-calibrated sim |
|---|---|---|
| oneshot2 (`model_12999`) | 5 / 1 | 21 / 25 |
| **SaveDR (`model_14500`)** | 3 / 2 | **0 / 1** |
| SaveDR, last snapshot (`model_14998`) | – | 1 / 1 |

On a wider shot distribution (500 shots per seed; start x 2.5–6 m, |y| ≤ 1.8 m, z 0.2–1.4 m; flight 0.55–1.8 s;
target |y| ≤ 1.5 m, z 0.15–1.45 m; `gk_robot/tools/save_dr_eval.py --shots wide`): oneshot2 concedes 53 / 51 nominal and 118 / 119 calibrated, SaveDR 47 / 44
and 46 / 41. The fitted arm parameters lie inside SaveDR's training randomisation range, so
the calibrated test is in-distribution for SaveDR and therefore optimistic.

Save-rate grid (nominal sim, training env without DR; mean over the 25 points / median foot rise in m /
median hand acceleration in m/s²), both policies evaluated in the same run:

| policy | fast 0.65–0.85 s | medium 0.9–1.1 s | slow 1.1–1.4 s |
|---|---|---|---|
| oneshot2 (`model_12999`) | 0.79 / 0.25 / 13.7 | 0.87 / 0.22 / 9.7 | 0.84 / 0.21 / 8.4 |
| SaveDR (`model_14500`) | 0.78 / 0.28 / 13.5 | 0.86 / 0.25 / 11.3 | 0.82 / 0.25 / 10.4 |

(oneshot2's own earlier grid run gave 0.79 / 0.86 / 0.84: run-to-run noise of about 1 point.)

oneshot2 per ball height (all bands): 0.98 / 0.99 / 0.93 at z = 0.30 / 0.60 / 0.90 m, 0.80 at
1.10 m, 0.45 at 1.30 m. Its weak spot is high balls in the far corners (|y| = 1.3 m,
z ≥ 1.1 m). On this nominal grid SaveDR matches oneshot2 on fast balls, is 1–5 points lower in
the middle band, and lifts its feet higher.

Limitations: one seed per stage; 8 shots per grid point; the arm-lag model was fitted on four
real saves at 20 ms resolution.

## Licence and credits

Apache-2.0 (see the repository root). The get-up task (`getup/`) is ported from
[66Leslie/booster-mjlab](https://github.com/66Leslie/booster-mjlab) (Apache-2.0). Built on
[mjlab](https://github.com/mujocolab/mjlab) through the
[HybridRobotics/mjlab_research](https://github.com/HybridRobotics/mjlab_research) fork
(Apache-2.0) and [rsl_rl](https://github.com/leggedrobotics/rsl_rl).
