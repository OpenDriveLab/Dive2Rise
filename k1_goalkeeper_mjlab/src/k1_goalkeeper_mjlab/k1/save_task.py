"""One-shot training of the final dive-save recipe: ``Mjlab-Goalkeeper-Save-K1``.

The mainline reached its recipe (round 13 ``HF``, see ``k1/arms.py``) through ~13 warm-started
rounds. This task trains the same recipe from scratch in one run: the env is exactly the HF
arm (KF observations, deploy contract unchanged) plus a built-in schedule that switches the
terms on in the order the mainline discovered they had to come:

  stage 1  (0 -> 9000 it)    learn to dive *and jump*: high balls only, as the mainline had
                             for rounds 0-12: z band 0.88-1.03 m sliding up to 1.05-1.20 m
                             (25% replay of the bottom slice), jump rewards paid on every
                             shot (no height gate). Task rewards, idle wait phase, lateral
                             need, slow + fast balls, |y| curriculum 0.90 -> 1.35 m, all
                             gated on save rate inside the command.
  stage 2  (4000 -> 6000 it) tidy the motion: phase-weighted whole-body smoothness, ready
                             pose and need-scaled arm penalties ramp 25% -> 50% -> 100%.
                             (Heavy penalties from the start kill far shots: PINAH/PINAX.)
  stage 3  (7000 -> 9000 it) look human: AMP style 25% -> 100% (a D facing a random policy
                             wins outright and gives no signal: round 8), pre-dive shift,
                             hand-acceleration cost.
  stage 4  (9000 it ->)      all heights (round 13): z 0.25-1.30 m, no replay, jump rewards
                             gated to balls above head height, foot-lift-excess cost.
  then train on at the final weights until ``ITERATIONS``.

A first version sampled 0.25-1.30 m with the gate on from iteration 0: low balls were most
of the data, the gated jump reward almost never paid, and the policy learned a crouching dive
that never jumps (grid z=1.30: 5% saved vs 42% for the round-13 policy). The mainline learned
to jump in ~15k iterations of high balls and saw the full height range only in its last 1000
(round 13). This task (v2, "oneshot2") reached 0.79 / 0.86 / 0.84 grid save rate in the three
flight-time bands after 13000 iterations (4096 envs, seed 42).

Final weights are read from the recipe, so the endpoint is the HF env by construction; the
schedule only stores fractions. Zero-weight reward terms are skipped by the reward manager, so
the AMP discriminator does not train before stage 3.

The schedule runs on ``env.common_step_counter``, which restarts at 0 on ``--agent.resume``:
resuming this task replays the schedule from stage 1 weights. Continue a finished run with
``Mjlab-Goalkeeper-SaveDR-K1`` instead (same env at final weights, plus actuation DR).
"""

from __future__ import annotations

import torch
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.rl import RslRlOnPolicyRunnerCfg

from . import arms
from .env_cfg import make_jump_save_env_cfg
from .rl_cfg import jump_save_kf_ppo_runner_cfg

SAVE_TASK_ID = "Mjlab-Goalkeeper-Save-K1"
RECIPE = arms.HF
ITERATIONS = 13000
# Stage 4: switch from the mainline's high-ball curriculum to the round-13 ball heights.
WIDEN_IT = 9000

_SMOOTH_TERMS = (
  "smooth_joint_vel", "smooth_joint_acc", "smooth_action_rate", "smooth_torque", "smooth_power",
  "ready_pose", "arm_joint_acc", "arm_action_rate",
)
# reward term -> ((iteration, fraction of the recipe weight), ...). Unlisted terms run at the
# recipe weight from iteration 0.
SCHEDULE: dict[str, tuple[tuple[int, float], ...]] = {
  **{t: ((0, 0.0), (4000, 0.25), (5000, 0.5), (6000, 1.0)) for t in _SMOOTH_TERMS},
  "amp_style": ((0, 0.0), (7000, 0.25), (7500, 0.5), (8000, 1.0)),
  "pre_dive_shift": ((0, 0.0), (7000, 1.0)),
  "hand_acc": ((0, 0.0), (8000, 1.0)),
  "foot_lift": ((0, 0.0), (WIDEN_IT, 1.0)),
}
# Jump rewards whose round-13 height gate is held off until WIDEN_IT.
GATED_JUMP_TERMS = ("jump_height", "jump_height_bonus")

# Final ball distribution = round 13 (real balls top out at 1.3 m); |y| starts at the command
# default 0.90 m and widens to LATERAL_CAP on the save-rate gate.
HEIGHT_BAND = (0.25, 1.30)
LATERAL_CAP = 1.35
# Stages 1-3: the mainline's height curriculum (``ShotCommandCfg`` defaults, e1_fixed..r12).
EARLY_HEIGHT_BAND = (0.88, 1.03)
EARLY_BAND_MAX = 1.20
EARLY_REPLAY = 0.25


def widen_shots(
  env, env_ids, command_name: str, step: int,
  height_band: tuple[float, float], band_max: float, replay_fraction: float,
) -> dict[str, torch.Tensor]:
  """At env step ``step``, replace the high-ball curriculum by the final height range."""

  del env_ids
  cmd = env.command_manager.get_term(command_name)
  if env.common_step_counter >= step and cmd.cfg.band_max != band_max:
    cmd.cfg.height_band = tuple(height_band)
    cmd.cfg.band_max = float(band_max)
    cmd.cfg.replay_fraction = float(replay_fraction)
    cmd.band_bottom, cmd.band_top = (float(v) for v in height_band)
    # The height curriculum raised the jump target; the final env starts it fresh (as HF did).
    cmd.target_gain = float(cmd.cfg.target_gain_start)
    print(f"[INFO] save schedule: z band -> {tuple(height_band)}, replay {replay_fraction}")
  return {
    "band_bottom": torch.tensor(cmd.band_bottom), "band_top": torch.tensor(cmd.band_top),
    "target_gain": torch.tensor(cmd.target_gain),
  }


def save_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  cfg = jump_save_kf_ppo_runner_cfg()
  cfg.max_iterations = ITERATIONS
  cfg.save_interval = 250
  return cfg


def make_save_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = make_jump_save_env_cfg(play, kf_obs=True, smooth=RECIPE)
  shot = cfg.commands["shot"]
  shot.height_band = HEIGHT_BAND
  shot.band_max = HEIGHT_BAND[1]
  shot.replay_fraction = 0.0
  shot.lateral_cap = LATERAL_CAP
  if play:
    # Play / eval: final distribution and final weights, no schedule.
    shot.max_abs_y = LATERAL_CAP
    return cfg

  steps_per_iter = int(save_ppo_runner_cfg().num_steps_per_env)
  for name, stages in SCHEDULE.items():
    term = cfg.rewards[name]  # KeyError here = the recipe lost a scheduled term
    final = float(term.weight)
    assert final != 0.0, f"{name}: recipe weight is 0, nothing to schedule"
    assert stages[0][0] == 0 and all(a[0] < b[0] for a, b in zip(stages, stages[1:])), name
    term.weight = final * stages[0][1]
    cfg.curriculum[f"schedule_{name}"] = CurriculumTermCfg(
      func=envs_mdp.reward_curriculum,
      params={
        "reward_name": name,
        "stages": [{"step": it * steps_per_iter, "weight": final * frac} for it, frac in stages],
      },
    )

  # Stages 1-3 on high balls with ungated jump rewards; stage 4 restores the recipe values.
  cfg.curriculum["schedule_shot_heights"] = CurriculumTermCfg(
    func=widen_shots,
    params={
      "command_name": "shot", "step": WIDEN_IT * steps_per_iter,
      "height_band": HEIGHT_BAND, "band_max": HEIGHT_BAND[1], "replay_fraction": 0.0,
    },
  )
  shot.height_band = EARLY_HEIGHT_BAND
  shot.band_max = EARLY_BAND_MAX
  shot.replay_fraction = EARLY_REPLAY
  for name in GATED_JUMP_TERMS:
    term = cfg.rewards[name]
    final_gate = term.params["height_gate"]
    assert final_gate is not None, f"{name}: recipe has no height gate to schedule"
    term.params["height_gate"] = None
    cfg.curriculum[f"schedule_{name}_gate"] = CurriculumTermCfg(
      func=envs_mdp.reward_curriculum,
      params={
        "reward_name": name,
        "stages": [
          {"step": 0, "params": {"height_gate": None}},
          {"step": WIDEN_IT * steps_per_iter, "params": {"height_gate": final_gate}},
        ],
      },
    )
  return cfg
