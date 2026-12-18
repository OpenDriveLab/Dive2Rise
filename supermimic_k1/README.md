# supermimic_k1: get-up (teacher + deployable student) and walk tracker for the Booster K1

The official [SuperMimic](https://github.com/HybridRobotics/supermimic) code is used
**unmodified**. This directory only adds the K1 task, data converters, wrappers, and the DAgger
distillation that turns the privileged get-up tracker into a sensor-only policy for the robot.

| what | released artefact | trained by |
|---|---|---|
| get-up teacher: one SuperMimic policy tracking 6 BONES-SEED get-up clips (privileged state) | `checkpoints/bones6_official_55k/` | `run_bones6_official.sh` |
| get-up student: sensor-only MLP distilled from the teacher (the robot's default get-up) | `../gk_robot/assets/getup_track.onnx` (ONNX only) | `run_getup_overnight.sh` (`distill_getup.py`) |
| walk tracker for the browser demo's walk-back (teacher, no distillation) | not shipped (LAFAN1-trained; the demo uses its export `web_demo/public/assets/walk.onnx`) | `run_lafan_walk_official.sh` |
| save-fall start bank for the student (our own sim + real data) | `motions/fall_banks/save_falls_4000.npz` | `../gk_robot/tools/dump_save_falls.py` |

## Install

SuperMimic and its mjlab fork are **not vendored**; install them next to this repository.
SuperMimic needs Python 3.13 and an NVIDIA GPU for training.

```bash
# upstream instructions (https://github.com/HybridRobotics/supermimic): clone both repos as siblings
git clone https://github.com/HybridRobotics/supermimic.git
git clone https://github.com/HybridRobotics/mjlab_research.git
cd supermimic && uv sync && cd ..        # creates supermimic/.venv with mjlab_research installed editable
# tested at supermimic 5fb9229 / mjlab_research 379c55e

PY=$PWD/supermimic/.venv/bin/python      # use this python for everything below
uv pip install --python $PY -e <this repo>/k1_goalkeeper_mjlab --no-deps   # optional: save tasks in the same env
```

`k1_task.py` loads the K1 robot config straight from
`../k1_goalkeeper_mjlab/src/k1_goalkeeper_mjlab/k1/{constants,robot_cfg}.py` (no install of that
package needed) and the model from `../booster_assets/robots/K1/K1_22dof.xml`. All scripts are run
from `supermimic_k1/` or with the path `supermimic_k1/<script>` from the repository root. W&B: keep
`WANDB_MODE=offline` (the scripts set it); the official `play.py` needs an online W&B run, so use
`eval_official.py` / `render_official.py` for local checkpoints.

## Files

| file | what |
|---|---|
| `k1_task.py` | registers `SuperMimic-GenCoord-K1` (used) and `SuperMimic-MaxCoord-K1`: mjlab_research's `make_tracking_env_cfg` + the K1 robot, then the official `gencoord_env_cfg` / `maxcoord_env_cfg` edits unchanged. K1 choices: 14 tracked bodies, Trunk anchor, K1 action scale, foot geoms for friction DR, larger contact buffers (lying on the floor), critic velocities from the root state (K1 has a gyro but no velocimeter), actor gyro = `robot/angular-velocity`. |
| `train.py`, `play.py` | the official scripts with the K1 tasks registered first |
| `convert_motion.py` | our mjlab tracking npz (`body_*` arrays, from `retarget_v2`) → mjlab_research format (`root_*` + joints; bodies recomputed by FK) |
| `eval_official.py` | deterministic per-clip evaluation: every env starts at frame 0 of a clip, no noise; failed = trunk height (0.25 m) or orientation (0.8) termination before the clip ends |
| `render_official.py` | videos: policy (solid) + reference (green ghost), one mp4 per clip and a grid |
| `run_bones6_official.sh`, `eval_loop.sh` | get-up teacher training (keeps a copy of every save) and scoring of every snapshot |
| `distill_getup.py`, `distill_common.py`, `fall_starts.py` | DAgger distillation of the get-up student (teacher wrapper, history buffer, fall-start generation and motion matching) |
| `run_getup_overnight.sh` | student training with the released settings + evaluation of the snapshots |
| `dump_getup_parity.py` | reference rollouts of a student in the training env, for `gk_robot/check_getup_track_parity.py` |
| `run_lafan_walk_official.sh` | walk tracker training |
| `make_mirror_clips.py`, `make_stand_clips.py` | left/right mirrored walk clips and stand-still clips (motion-matching database of the demo) |
| `mm_k1.py`, `goal_controller.py` | motion matching over the walk clips and the pose → velocity-command controller; ported to JavaScript in `web_demo/public/js/walk.js` (`web_demo/tools/export_motions.py` exports the database) |

## Data

The motion clips are **not shipped** (they derive from BONES-SEED and LAFAN1). Rebuild them with
`retarget_v2` as described in [`../retarget_v2/README.md`](../retarget_v2/README.md#getting-the-data);
the result is bit-identical to the clips the released checkpoints were trained on. Expected layout:

```text
supermimic_k1/motions/
├─ bones6/                 6 get-up clips  bones_0{1..6}_<clip>_50hz.npz   (teacher, student, eval, web demo)
├─ lafan_walk/             119 x 20 s walk segments  walk<k>_subject<s>_t<sss>.npz  (walk tracker)
├─ lafan_walk_mirror/      119 mirrored segments  mirror_*.npz              (web demo motion matching)
├─ lafan_walk_stand/       12 stand-still clips  stand_*.npz                (web demo motion matching)
└─ fall_banks/save_falls_4000.npz   shipped
```

From the repository root, after `retarget_v2` produced `retarget_v2/out/getup/bones` and
`retarget_v2/out/lafan_walk_seg`:

```bash
python supermimic_k1/convert_motion.py supermimic_k1/motions/bones6 retarget_v2/out/getup/bones/bones_0*_50hz.npz
python supermimic_k1/convert_motion.py supermimic_k1/motions/lafan_walk retarget_v2/out/lafan_walk_seg/*.npz
python supermimic_k1/make_mirror_clips.py supermimic_k1/motions/lafan_walk supermimic_k1/motions/lafan_walk_mirror
python supermimic_k1/make_stand_clips.py      # lafan_walk -> lafan_walk_stand
```

Every script takes `--motion-file "<glob>"` (default `motions/bones6/*.npz`), so the clips can live
elsewhere. Always pass it to `train.py`: without it the official script downloads its default
LAFAN motion from the W&B registry.

## 1. Get-up teacher (`bones6_official_55k`)

```bash
cd supermimic_k1
PY=/path/to/supermimic/.venv/bin/python bash run_bones6_official.sh
# = WANDB_MODE=offline python train.py SuperMimic-GenCoord-K1 --runner.max-iterations 60000 \
#     --runner.save-interval 5000 --runner.log-interval 250 --runner.run-name bones6_official \
#     --motion-file "$PWD/motions/bones6/*.npz"
bash eval_loop.sh                                   # optional, in parallel: scores every snapshot
python eval_official.py --ckpt-dir checkpoints/bones6_official_55k
MUJOCO_GL=egl python render_official.py --ckpt-dir checkpoints/bones6_official_55k --out-dir videos/bones6
```

Official defaults except the number of iterations. One official "iteration" is one env step
(4096 envs); world-model and policy updates run at 0.4 per step with the default batch sizes.
About 0.18 s per step on an RTX 4090 plus ~3 min of `torch.compile` at the first update:
60k steps take ~1 h 50 min. The runner overwrites `actor.pt` / `world_model.pt` / `critic.pt` at
every save, so the script copies each save into `logs/SuperMimic-GenCoord-K1/<stamp>/snap_<mtime>/`.
The released checkpoint is the 55k-step snapshot.

Result (`eval_official.py`, 100 rollouts per clip from frame 0, no noise):

| env steps | failed | body position error | anchor position error |
|---|---|---|---|
| 5k (~20 min) | 0.17 % | 3.5 cm | 6.2 cm |
| 10k | 0 | 3.0 cm | 5.5 cm |
| 25k | 0 | 2.6 cm | 4.0 cm |
| 55k (released) | 0 | 2.5 cm | 4.2 cm |

All 6 clips have 0 failures; final trunk-height error < 4 mm. Known data defect: in clip 06 the
right arm uses a flipped but equivalent pose (shoulder pitch ≈ −3.15, roll ≈ −1.09) from the GMR
retarget, so its joint-level errors are large (`error_joint_pos` ≈ 5.0 vs ≈ 0.3 for the others)
while the tracked positions are fine.

The teacher's actor reads privileged state (trunk height and velocity, `rep_state`), so it
cannot run on the robot; that is what the student is for.

## 2. Get-up student (`getup_dagger_wide_v1`, deployed as `gk_robot/assets/getup_track.onnx`)

```bash
cd supermimic_k1
PY=/path/to/supermimic/.venv/bin/python bash run_getup_overnight.sh getup_dagger_wide_v1 24000
```

which runs

```bash
python distill_getup.py --mode train --run-name getup_dagger_wide_v1 --iters 24000 --save-every 2000 \
  --dr wide --friction 0.3,1.6 --p-start 0.5 --p-bank 0.4 --p-randfall 0.1 \
  --bank motions/fall_banks/save_falls_4000.npz \
  --act-noise 0.1 --delay-prob 0.5 --obs-delay-prob 0.5 --imu-bias --buffer-iters 12
```

and then evaluates snapshots (clip starts, save-fall starts, random drops; nominal / wide DR /
with latency) into `logs/distill/getup_dagger_wide_v1/summary.txt`. ~6 h training + ~1 h
evaluation on one RTX 5090. Output: `student_*.pt` and `student_final.onnx`.

* **Student input (1220):** 10-frame history of the robot-readable observation (projected
  gravity, gyro, joint positions, joint velocities, last action; 72 per frame, with the official
  proprioceptive noise) + the official deployable actor goal (reference joint positions /
  velocities window and reference anchor orientation relative to the robot, 500), with the
  reference heading re-aligned to the robot's yaw every step. No trunk height, linear velocity
  or root position. **Output:** 22 joint position actions.
* **DAgger:** β-mixed teacher driving early, then student only; the teacher labels every
  visited state.
* **Starts:** 50 % first 0.2 s of a clip (lying), 40 % save-fall states from the bank (the robot
  after a dive, motion-matched to the closest lying clip frame, `fall_starts.py`), 10 % random
  drops; plus pose / velocity / joint noise.
* **Robustness:** wide DR (foot friction 0.3–1.6, link masses ±15 %, trunk payload 0–1.5 kg,
  PD gains ±20 %, effort limits 75–105 %, joint friction, encoder bias), action noise, 1-step
  action delay and 1-step-old joint observations in half of the envs, per-episode IMU bias.
* **Deployment:** the robot program (`gk_robot/getup_track.py`) motion-matches the lying robot
  (IMU gravity + joints) to a clip frame and then feeds the student exactly this input; parity
  against the training code path is checked with `dump_getup_parity.py` →
  `gk_robot/check_getup_track_parity.py`.

Result of the released `student_final` (success rate): clip starts 100 % (nominal μ = 1.0) /
90.8 % (wide DR + latency); save-fall starts 97.3 % at μ = 1.0 (teacher 97.5 %), 89.1 % with
wide DR (teacher 91.7 %), 82.1 % with wide DR + latency; random drops with wide DR 81.4 %.
Side-lying starts remain weak (0–18 %, n = 11). Training plateaus after ~2k iterations.

## 3. Walk tracker for the demo (`lafan_walk_official_100k`)

```bash
cd supermimic_k1
PY=/path/to/supermimic/.venv/bin/python bash run_lafan_walk_official.sh
python eval_official.py --ckpt-dir <your walk run dir> --motion-file "motions/lafan_walk/*.npz"
# export to the demo: web_demo/tools/export_policies.py (its "walk" entry points at checkpoints/lafan_walk_official_100k/actor.pt)
```

`SuperMimic-GenCoord-K1` on the 119 LAFAN1 walk segments, official defaults except 100k env
steps. The browser demo drives it with motion matching over `lafan_walk` + `lafan_walk_mirror` +
`lafan_walk_stand` (`mm_k1.py`) and the goal controller (`goal_controller.py`), without
distillation; it walks back to the goal and stops at a median of 5–6 cm from the target.

## Licence and credits

Apache-2.0 (see the repository root). Uses [SuperMimic](https://github.com/HybridRobotics/supermimic)
and [mjlab_research](https://github.com/HybridRobotics/mjlab_research) (both Apache-2.0), unmodified.
The motion data derive from BONES-SEED and LAFAN1; see their licences in
[`../retarget_v2/README.md`](../retarget_v2/README.md#getting-the-data).
