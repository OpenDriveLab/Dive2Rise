# Sim-to-real: the real arms arrive late

**Symptom.** On the real robot the dive looked smaller than in simulation, mainly in the arms.

**Finding.** The amplitude is the same. The arms just arrive **late**: for the same command sequence the real
arms lag the simulated ones by **40–100 ms**, while the legs lag by only ~20 ms. The ball takes ~0.75 s from
release to the save plane, so arriving 0.1 s late means the hand is not yet extended when the ball passes,
which looks like a smaller dive.

The fix that went on the robot: fine-tune the save policy with actuation domain randomisation
(`Mjlab-Goalkeeper-SaveDR-K1`). The deployment contract (observations, actions, PD gains) is unchanged.

## 1. Measuring it

Closed-loop logs can't be compared directly, because every save is different. Instead we run an
**open-loop replay**: start MuJoCo from the real robot's initial joint state, feed it the exact `cmd_q` /
`cmd_kp` / `cmd_kd` sequence the real robot received, and compare the joint responses to the same commands.

```bash
python -m gk_robot.tools.arm_replay report   # per-joint lag and travel
python -m gk_robot.tools.arm_replay fit      # fit command delay, arm armature, arm friction loss
```

Data: `gk_robot/logs/real/{v_save,v_save_n0,s_r_low,s_r_high}` (four real saves).

- Legs (the control group) lag ~1 control tick = 20 ms. This is the command latency shared by the whole body.
- Arms lag 40–100 ms. The extra part comes from the arm actuators themselves.
- Best fit: **1-tick command delay + arm armature 0.01 (model: 0.001) + arm friction loss 0.2 N·m**.
  This brings the arm RMS error from 0.117 to 0.043 rad. Delay and armature can partly substitute for each other
  (no delay with armature 0.03 fits almost as well), but "the arms are slower than the legs" holds either way.

Caveat: the lag is quantised to 20 ms ticks and comes from only four closed-loop saves. Compare arms with legs;
don't over-read single numbers.

## 2. Reproducing it in simulation

`MujocoBackend.calibrate_arms(armature, frictionloss, cmd_delay)`. The command-line flag is `--calib`.

```bash
# nominal vs calibrated sim on the same shots, plus stiffer arm gains on the deployment side
python -m gk_robot.tools.save_dr_eval --episodes 200 \
    --policy oneshot2=web_demo/public/assets/goalkeeper_oneshot2.onnx
```

Goals conceded out of 200 shots inside the effective save region (lower is better), seeds 11 / 23:

| configuration | goals (seed 11 / 23) |
|---|---|
| nominal sim | 5 / 1 |
| + 1-tick command delay only | 16 / – |
| calibrated (delay + arm armature + friction) | **21 / 25** |
| calibrated + arm kp×2, kd×1.41 | 8 / 16 |
| calibrated + arm kp×2.5, kd×1.6 | – / 13 |
| nominal + arm kp×2, kd×1.41 (side-effect check) | – / 4 |

Stiffer arm gains recover about half of the loss. The other half comes from the whole-body one-tick delay,
which arm gains can't compensate.

## 3. Why the original policy was sensitive

The policy trained by `Mjlab-Goalkeeper-Save-K1` ("oneshot2") was trained with `delay_max_lag: 0` on every
actuator and **no domain randomisation at all** (only reset events). See
`k1_goalkeeper_mjlab/checkpoints/oneshot2_12999/params/env.yaml`.

## 4. The fine-tune

Task `Mjlab-Goalkeeper-SaveDR-K1` (`k1_goalkeeper_mjlab/src/k1_goalkeeper_mjlab/k1/save_dr_task.py`).

The environment is the end point of oneshot2's schedule: full ball distribution (z 0.25–1.30 m,
|y| ≤ 1.35 m), jump target 0.08 m, no curriculum. On top of that it adds:

- per-episode action delay of 0–2 control ticks (`FilteredJointPositionAction` with alpha = 1, so it is **not**
  a filter and the deployment side doesn't change),
- per-env arm armature 0.001–0.025 and arm friction loss 0–0.35 N·m (the fitted values sit in the middle),
- per-env whole-body PD gains ±15 %.

Observation layout and action size are identical to oneshot2, so `model_12999.pt` warm-starts it directly.
The AMP discriminator is not stored in the checkpoint and restarts from scratch, the same as in every
warm-started stage of the original training.

Do not `--agent.resume` `Mjlab-Goalkeeper-Save-K1` itself: its built-in schedule would restart from stage 1.
SaveDR exists so that there is a curriculum-free task at oneshot2's end point.

Commands: see [`k1_goalkeeper_mjlab/README.md`](../k1_goalkeeper_mjlab/README.md).

Two acceptance criteria:
1. In the calibrated sim (`save_dr_eval`) it must concede clearly fewer goals than oneshot2's 21 / 25.
2. Its save rate on the nominal-sim grid (training env, no DR) must not regress.

## 5. Results

Two runs of 2000 iterations each (actuation DR alone, and DR + stiffer arms; the stiff-arm task is not part of
this release). 200 shots in the calibrated sim,
goals conceded (seed 11 / 23):

| policy | arm gains | goals |
|---|---|---|
| oneshot2 | stock | 21 / 25 |
| **SaveDR it14500** | stock | **0 / 1** |
| SaveDR it14998 | stock | 1 / 1 |
| SaveDR + stiff arms it13750 | kp×2.5, kd×1.6 | 2 / 4 |
| SaveDR + stiff arms it14998 | kp×2.5, kd×1.6 | 7 / 4 |

On the nominal-sim grid, both runs match oneshot2 on fast shots, are 1–5 points lower in the medium-speed band,
and lift the feet higher. Randomisation alone was enough. The stiff-arm variant brought no extra benefit and
would require changing the robot-side gains, so it was dropped.

**SaveDR it14500 is the deployed policy** (`k1_goalkeeper_mjlab/checkpoints/save_dr_14500/`,
`gk_robot/assets/goalkeeper.onnx`). oneshot2 is kept as the fallback (`python -m gk_robot.run ... --save oneshot2`).

Caveat: the fitted arm parameters lie in the middle of the training randomisation range, so this test is
in-distribution for SaveDR and the result is optimistic.

| evaluation | oneshot2 | SaveDR it14500 |
|---|---|---|
| calibrated sim, goals / 200 shots, seed 11 / 23 | 21 / 25 | **0 / 1** |
| nominal-sim grid save rate (fast / medium / slow shots) | 0.79 / 0.87 / 0.84 | 0.78 / 0.86 / 0.82 |
| median foot lift | ~0.22 m | ~0.25–0.28 m |

### A wider ball distribution did not help

We also fine-tuned SaveDR it14500 for another 3000 iterations on a wider shot distribution (start x 2.5–6 m,
|y| ≤ 1.8 m, z 0.2–1.4 m; flight 0.55–1.8 s; target |y| ≤ 1.5 m, z 0.15–1.45 m). On the training grid it gained
~5 points in the medium/slow band. In the deployment-path simulation (`save_dr_eval --shots wide`, 2 × 500 shots,
nominal and calibrated) it tied with SaveDR it14500 within noise (calibrated: 46 / 41 goals for it14500,
46–59 for the candidates), with no flight-time or height band clearly better. It was not deployed and the task
is not part of this release.
