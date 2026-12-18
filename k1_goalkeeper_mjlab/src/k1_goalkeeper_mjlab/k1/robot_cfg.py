"""mjlab entity configurations: the K1 robot (from the existing MJCF) and the ball."""

from __future__ import annotations

import mujoco

from mjlab.actuator import BuiltinPositionActuatorCfg, DcMotorActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

from .constants import (
  ACTUATOR_GROUPS,
  TORQUE_SCALE,
  BALL_LEGACY,
  BALL_MASS,
  BALL_PRIORITY,
  BALL_RADIUS,
  BALL_SOLREF,
  INIT_ROOT_HEIGHT,
  K1_MJCF,
  READY_JOINT_POS,
  _kd,
)

# Suffixes used by the spec preprocessor so that mjlab's CollisionCfg can address the
# geoms by name (the shipped K1 MJCF has unnamed geoms).
COLLISION_SUFFIX = "_collision_"
VISUAL_SUFFIX = "_visual_"


def get_k1_spec() -> mujoco.MjSpec:
  """Load K1_22dof.xml and make it mjlab-ready.

  Three normalisations are applied, because the shipped model was authored for the
  MuJoCo deploy path and not for an RL framework:

  1. drop the explicit ``<motor>`` actuators (mjlab builds position actuators itself),
  2. drop the ``ground`` plane (the scene terrain provides the floor),
  3. name every unnamed geom as ``<body>_collision_<i>`` / ``<body>_visual_<i>`` so that
     ``CollisionCfg`` can match them.
  """

  spec = mujoco.MjSpec.from_file(str(K1_MJCF))

  for actuator in list(spec.actuators):
    spec.delete(actuator)

  for geom in list(spec.worldbody.geoms):
    if geom.name == "ground":
      spec.delete(geom)

  for body in spec.bodies:
    for index, geom in enumerate(body.geoms):
      if geom.name:
        continue
      collidable = int(geom.contype) > 0 and int(geom.conaffinity) > 0
      suffix = COLLISION_SUFFIX if collidable else VISUAL_SUFFIX
      geom.name = f"{body.name}{suffix}{index}"

  return spec


# Nominal bus voltage only sets the K/R split; the datasheet form is
# (nominal_voltage, stall_torque, no_load_speed), so any consistent voltage reproduces
# the same stall torque and no-load speed.
def _actuators():
  """Position servos behind a DC-motor torque-speed curve.

  ``DcMotorActuatorCfg`` is the right model here: full ``saturation_effort`` at zero
  speed, falling linearly to zero at ``velocity_limit``. It is the same curve the Isaac
  Lab task used, and it needs only the datasheet pair (stall torque, no-load speed) that
  we actually have.

  Two wrong attempts for the record:
  * ``BuiltinPositionActuatorCfg`` alone is a constant torque box (knee delivers 112 N m
    at any speed) and let the simulated robot jump 35 cm.
  * ``BuiltinDcMotorActuatorCfg`` is the full electrical model; in POSITION mode it closes
    an internal voltage loop and made every joint so slow the robot could not stand up.
  """

  actuators = []
  for patterns, effort, velocity, armature, freq, ratio in ACTUATOR_GROUPS:
    stiffness, damping = _kd(armature, freq, ratio)
    actuators.append(
      DcMotorActuatorCfg(
        target_names_expr=patterns,
        stiffness=stiffness,
        damping=damping,
        effort_limit=effort * TORQUE_SCALE,
        saturation_effort=effort * TORQUE_SCALE,
        velocity_limit=velocity,
        armature=armature,
      )
    )
  return tuple(actuators)


K1_ARTICULATION = EntityArticulationInfoCfg(
  actuators=_actuators(),
  soft_joint_pos_limit_factor=0.9,
)

# Self-collision on so a dive cannot fold the torso into the thighs; feet get higher
# friction than the rest of the body.
K1_COLLISION = CollisionCfg(
  geom_names_expr=(rf".*{COLLISION_SUFFIX}.*",),
  contype=1,
  conaffinity=1,
  condim={
    r".*foot_link.*_collision_.*": 3,
    r".*_collision_.*": 1,
  },
  priority={
    r".*foot_link.*_collision_.*": 1,
    r".*_collision_.*": 0,
  },
  friction={
    r".*foot_link.*_collision_.*": (0.8, 0.02, 0.01),
    r".*_collision_.*": (0.5, 0.02, 0.01),
  },
)

K1_INIT_STATE = EntityCfg.InitialStateCfg(
  pos=(0.0, 0.0, INIT_ROOT_HEIGHT),
  joint_pos=dict(READY_JOINT_POS),
  joint_vel={".*": 0.0},
)


def get_k1_entity_cfg() -> EntityCfg:
  """A fresh K1 entity config (fresh object so callers cannot mutate a shared one)."""

  return EntityCfg(
    init_state=K1_INIT_STATE,
    collisions=(K1_COLLISION,),
    spec_fn=get_k1_spec,
    articulation=K1_ARTICULATION,
    # Keep the actuator order equal to the joint order so the action vector and the
    # ready-pose dict stay aligned.
    sort_actuators=True,
  )


def get_ball_spec() -> mujoco.MjSpec:
  """A free size-5 ball: 0.11 m, 0.43 kg, hollow-shell inertia, e ~ 0.67 (see constants)."""

  spec = mujoco.MjSpec()
  body = spec.worldbody.add_body(name="ball")
  body.add_freejoint(name="ball_freejoint")
  geom = body.add_geom(
    name="ball_geom",
    type=mujoco.mjtGeom.mjGEOM_SPHERE,
    size=(BALL_RADIUS,),
    mass=BALL_MASS,
    contype=1,
    conaffinity=1,
    condim=3,
    friction=(0.5, 0.02, 0.01),
    rgba=(0.95, 0.95, 0.95, 1.0),
  )
  if not BALL_LEGACY:
    geom.typeinertia = mujoco.mjtGeomInertia.mjINERTIA_SHELL
    geom.solref = BALL_SOLREF
    geom.priority = BALL_PRIORITY
  return spec


def get_ball_entity_cfg() -> EntityCfg:
  """Ball entity. The command term places it on every reset."""

  return EntityCfg(
    init_state=EntityCfg.InitialStateCfg(pos=(3.5, 0.0, 0.9)),
    spec_fn=get_ball_spec,
  )
