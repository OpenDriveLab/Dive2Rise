"""How the final save recipe ``HF`` was built, written as a lineage: each step = parent + delta.

The recipe was found over 13 rounds of warm-started training (each round continued from the
previous round's checkpoint). Only the final step, ``HF``, is used by the released tasks
(``Mjlab-Goalkeeper-Save-K1`` trains it from scratch with a schedule, ``k1/save_task.py``);
the intermediate steps are kept because they document what each group of terms is for.
Switch semantics: ``SmoothCfg`` in ``k1/env_cfg.py``.
"""

from __future__ import annotations

from dataclasses import replace

from .env_cfg import SmoothCfg

# --- shared parameter bundles -------------------------------------------------------------

# Round 9 "soft" discriminator: round 8 showed a 2-frame LSGAN D wins outright (acc ~0.99,
# flat style reward) and cannot see arm flapping. Small, noisy, slow D with a sigmoid reward
# that is never flat, 6 frames x stride 2 (0.2 s window).
AMP_SOFT = (
  ("reward_kind", "sigmoid"), ("noise_std", 0.2), ("hidden", (256, 256)), ("lr", 3.0e-5),
  ("num_frames", 6), ("frame_stride", 2),
)
# AMP reference clips (round 10, retarget_v2 libraries: dives + locomotion). Libraries are
# equalised, then weighted by lib_weights.
V2_LOCO = (
  ("clips", ("v2fapesp/*", "v2gvhmr/*", "v2style/*", "v2lafan/*")),
  ("lib_weights", (("v2fapesp", 0.4), ("v2gvhmr", 0.3), ("v2style", 0.25), ("v2lafan", 0.05))),
)
# Round 11: step-and-dive / sidestep clips up-weighted in the AMP reference.
STEP_CLIPS = (("clip_weights", (("v2gvhmr/step_and_*", 3.0), ("v2style/*_SW", 2.0))),)
# Slow balls (round 10): flight 0.65-1.5 s (was 0.65-0.85), t* observation clamp fixed at 1.5 s.
SLOW = (0.65, 1.5)

# --- mainline -----------------------------------------------------------------------------
# Each line: what the round added on top of its parent.

CTRL = SmoothCfg()  # nothing on, same smoothness metrics (fair control)
# Rounds 1-3: phase-weighted smoothness penalties (P) + idle wait phase (I, the key one:
# deploy ARMED hold) + lateral-need-scaled dive rewards (N).
PIN = replace(CTRL, penalties=True, idle=True, need=True)
# Rounds 4-6: arm-only dive-phase acc / action-rate penalties, heavy, scaled by lateral need
# (1 near -> 0.2 far) so far shots keep their arm swing.
PINAH = replace(PIN, arm_extra=True, w_arm_acc=-1.0e-5, w_arm_action_rate=-1.5)
PINAHN = replace(PINAH, arm_need_scale=(0.5, 0.6, 0.2))
# Round 9: AMP style reward, weight 20, soft discriminator.
AMPW20 = replace(PINAHN, amp_weight=20.0, amp_params=AMP_SOFT)
# Round 10: retarget_v2 library incl. locomotion (L) + slow balls (S).
AMPV2LS = replace(AMPW20, amp_params=AMP_SOFT + V2_LOCO, flight_time_range=SLOW, t_star_cap=SLOW[1])
# Round 11: >=50% fast shots (F), step window + pre-dive shift reward w 10 (S, h), step clips (A).
AMPV2LSFSAH = replace(
  AMPV2LS, amp_params=AMP_SOFT + V2_LOCO + STEP_CLIPS, flight_fast_frac=0.5,
  step_free=(0.6, 0.5), w_pre_dive_shift=10.0,
)
# Round 12: hand acceleration around the trunk (end-effector shake), no deploy change.
EEA = replace(AMPV2LSFSAH, w_hand_acc=-3.0e-3)
# Round 13 (ball heights 0.25-1.30 m, set on the command line): jump rewards gated to balls
# above head height (H), + cost on feet lifted beyond what the ball needs (F).
H = replace(EEA, jump_height_gate=(0.8, 1.0))
HF = replace(H, w_foot_lift=-50.0)

MAINLINE: dict[str, SmoothCfg] = {
  "Ctrl": CTRL,
  "PIN": PIN,
  "PINAH": PINAH,
  "PINAHn": PINAHN,
  "AMPw20": AMPW20,
  "AMPv2LS": AMPV2LS,
  "AMPv2LSFSAh": AMPV2LSFSAH,
  "EEa": EEA,
  "H": H,
  "HF": HF,
}
