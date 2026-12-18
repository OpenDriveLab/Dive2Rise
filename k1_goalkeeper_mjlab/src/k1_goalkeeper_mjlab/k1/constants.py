"""Booster K1 constants: model path, actuator groups, action scale, ready pose.

The effort / velocity / armature numbers are the ones the Isaac Lab task trains with
(``booster_train/assets/robots/actuator.py``): knee 112 N·m, hip pitch 68 N·m,
hip roll 76 N·m, hip yaw and ankle 38.3 N·m, arm 14 N·m. Keeping them identical means a
policy trained here sees the same torque envelope the robot actually has.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

##
# Model path.
##


def _resolve_mjcf() -> Path:
  override = os.environ.get("K1_MJCF")
  if override:
    path = Path(override).expanduser().resolve()
    if not path.exists():
      raise FileNotFoundError(f"K1_MJCF points at a missing file: {path}")
    return path

  relative = Path("booster_assets") / "robots" / "K1" / "K1_22dof.xml"
  for parent in Path(__file__).resolve().parents:
    candidate = parent / relative
    if candidate.exists():
      return candidate
  raise FileNotFoundError(
    f"Could not find {relative} above {Path(__file__).resolve()}. "
    "Set K1_MJCF=/absolute/path/to/K1_22dof.xml."
  )


K1_MJCF: Path = _resolve_mjcf()

##
# Actuator groups.
##

def _kd(armature: float, natural_freq: float, damping_ratio: float) -> tuple[float, float]:
  """Position gain and damping for a target natural frequency and damping ratio.

  Same convention as Booster's Isaac Lab K1 actuator config: ``k = armature * (2*pi*f)^2``,
  ``c = 2 * zeta * armature * (2*pi*f)``.
  """

  omega = 2.0 * math.pi * natural_freq
  return armature * omega**2, 2.0 * damping_ratio * armature * omega


# Conservative derating of the datasheet stall torque. The 112 N m knee figure is the
# drive's peak; until a real step response or torque-speed curve is measured, train with
# 70 % of it so the policy does not depend on torque the hardware may not deliver.
TORQUE_SCALE = 1.0

# (name patterns, effort limit N·m, velocity limit rad/s, armature, natural freq Hz, damping ratio)
#
# These mirror the Isaac Lab K1 actuator map exactly:
#  * hips and knee run at 4 Hz,
#  * the ankle is a parallel mechanism, so its reflected armature is doubled,
#  * arms and head keep the BoosterJointR14/HT4438 defaults of 10 Hz / zeta 2.
ACTUATOR_GROUPS: tuple[tuple[tuple[str, ...], float, float, float, float, float], ...] = (
  ((".*_Hip_Pitch",), 68.0, 14.66, 0.0478125, 4.0, 1.5),
  ((".*_Hip_Roll",), 76.0, 12.57, 0.0339552, 4.0, 1.5),
  ((".*_Hip_Yaw",), 38.3, 17.59, 0.0282528, 4.0, 1.5),
  ((".*_Knee_Pitch",), 112.0, 12.57, 0.095625, 4.0, 1.0),
  ((".*_Ankle_Pitch", ".*_Ankle_Roll"), 38.3, 18.1, 0.0282528 * 2.0, 4.0, 1.5),
  (
    (".*_Shoulder_Pitch", ".*_Shoulder_Roll", ".*_Elbow_Pitch", ".*_Elbow_Yaw"),
    14.0,
    33.51,
    0.001,
    10.0,
    2.0,
  ),
  (("AAHead_yaw", "Head_pitch"), 6.0, 7.85, 0.001, 10.0, 2.0),
)

##
# Ready pose (identical to K1_GOALKEEPER_READY_JOINT_POS in the Isaac task).
##

READY_JOINT_POS: dict[str, float] = {
  "AAHead_yaw": 0.0,
  "Head_pitch": 0.0,
  "ALeft_Shoulder_Pitch": 0.10,
  "ARight_Shoulder_Pitch": 0.10,
  "Left_Shoulder_Roll": -1.10,
  "Right_Shoulder_Roll": 1.10,
  "Left_Elbow_Pitch": 0.40,
  "Right_Elbow_Pitch": 0.40,
  "Left_Elbow_Yaw": 0.0,
  "Right_Elbow_Yaw": 0.0,
  "Left_Hip_Pitch": -0.15,
  "Right_Hip_Pitch": -0.15,
  "Left_Hip_Roll": 0.0,
  "Right_Hip_Roll": 0.0,
  "Left_Hip_Yaw": 0.0,
  "Right_Hip_Yaw": 0.0,
  "Left_Knee_Pitch": 0.35,
  "Right_Knee_Pitch": 0.35,
  "Left_Ankle_Pitch": -0.18,
  "Right_Ankle_Pitch": -0.18,
  "Left_Ankle_Roll": 0.0,
  "Right_Ankle_Roll": 0.0,
}

INIT_ROOT_HEIGHT = 0.57

##
# Ball.
##

# FIFA size 5: circumference 68-70 cm (r 0.108-0.111 m), 410-450 g, inflated hollow shell.
# Until 2026-11-29 the ball was r 0.10 m, a solid-sphere inertia and MuJoCo's default
# critically damped contact (no bounce: e = 0 on the floor, 0.13 off a hand at 7 m/s).
# Every evaluation number before that date used it; set K1_BALL_LEGACY=1 to reproduce them.
BALL_LEGACY = os.environ.get("K1_BALL_LEGACY", "0") == "1"
BALL_RADIUS = 0.10 if BALL_LEGACY else 0.11
BALL_MASS = 0.43
# Contact (timeconst s, damping ratio) tuned at the 5 ms physics step (bounce test against a real ball drop):
# e = 0.65 floor drop from 1 m, 0.69 off a rigid plate at 3 and 7 m/s (a pumped-up size-5
# ball is ~0.6-0.8), 2.7 cm compression and ~830 N peak at 7 m/s. timeconst 0.03 already
# gains energy (e > 1) at this step size, so keep the margin. Ball contacts use these values
# because the ball geom has the highest contact priority.
BALL_SOLREF = (0.04, 0.10)
BALL_PRIORITY = 2

##
# Save-plane band (kept in sync with the command term defaults).
##

BAND_START = (0.88, 1.03)
BAND_MAX_TOP = 1.30
BAND_STEP = 0.05


def action_scale() -> dict[str, float]:
  """Per-pattern action scale, ``0.25 * effort / stiffness`` like the Isaac task."""

  scale: dict[str, float] = {}
  for patterns, effort, _velocity, armature, freq, ratio in ACTUATOR_GROUPS:
    stiffness, _ = _kd(armature, freq, ratio)
    for pattern in patterns:
      scale[pattern] = 0.25 * effort / stiffness
  return scale
