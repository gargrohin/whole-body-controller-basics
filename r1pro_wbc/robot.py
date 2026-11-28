"""R1 Pro robot config for mjlab (Stage 1: fixed base, torso + both arms actuated).

Everything about the robot's motors lives here: which joints are driven, torque limits,
armature, PD gains, the default pose and the action scale.
"""

from __future__ import annotations

import functools
import math

import mujoco
import numpy as np

from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

from r1pro_wbc import mjcf

TORSO_JOINTS = tuple(f"torso_joint{i}" for i in range(1, 5))
ARM_JOINTS = {s: tuple(f"{s}_arm_joint{i}" for i in range(1, 8)) for s in ("left", "right")}
ACTUATED_JOINTS = (*TORSO_JOINTS, *ARM_JOINTS["left"], *ARM_JOINTS["right"])  # 18 joints

# Torque limits from the URDF <limit effort>, N*m.
EFFORT_LIMIT = {
  **{j: 100.0 for j in TORSO_JOINTS},
  **{
    f"{s}_arm_joint{i}": e
    for s in ("left", "right")
    for i, e in zip(range(1, 8), (55.0, 55.0, 25.0, 25.0, 18.0, 18.0, 18.0))
  },
}

# Joint speed limits from the URDF <limit velocity>, rad/s.
VELOCITY_LIMIT = {
  **{j: 2.5 for j in TORSO_JOINTS},
  **{
    f"{s}_arm_joint{i}": v
    for s in ("left", "right")
    for i, v in zip(range(1, 8), (7.1209, 7.1209, 8.3776, 8.3776, 10.472, 10.472, 10.472))
  },
}

# Rotor inertia felt at each joint (kg*m^2). The R1 Pro's real value is unknown; this is a
# stand-in of the same size as the G1's 7520 motors (THEORY.md 2.1, 2.4). It keeps the light
# wrist links from making the joint-space dynamics too fast for the 5 ms physics step.
ARMATURE = 0.01

# Stiffness kp, N*m/rad. Arms: the Taku controller's values (THEORY.md 5.5).
# Torso joints 1-3: 2000, lower than Taku's 4000-8000 because the R1 Pro torso motors are
# limited to 100 N*m (THEORY.md 2.3: with kp=4000 an error of 0.025 rad already saturates the
# motor; with 2000 it takes 0.05 rad). Checked on CPU (tests/test_model_cpu.py and BUILD_NOTES):
# with kp=1000 the torso collapsed on bank poses that need 60-80 N*m against gravity (the sag
# moves the chest forward, gravity's torque grows, the motor saturates); with kp=2000 and
# targets limited to 60 N*m of gravity torque (targets.py) every tested pose is held within
# about 0.04 rad.
KP = {
  **{j: 2000.0 for j in TORSO_JOINTS[:3]},
  "torso_joint4": 400.0,  # yaw: carries no gravity load
  **{
    f"{s}_arm_joint{i}": kp
    for s in ("left", "right")
    for i, kp in zip(range(1, 8), (400.0, 400.0, 400.0, 250.0, 60.0, 60.0, 60.0))
  },
}

# Damping ratio for kv = 2 * zeta * sqrt(kp * I), with I the joint's own inertia (diagonal of
# the mass matrix, armature included) at the default pose. zeta = 1 is critical damping: the
# fastest return without overshoot for a single joint (THEORY.md 2.3). Taku's shoulder gains
# match this rule on the R1 Pro's own shoulder inertia (THEORY.md 2.4).
DAMPING_RATIO = 1.0

# Default pose: torso upright, arms hanging slightly forward and out, elbows bent ~57 degrees,
# hands in front of the robot at about 1 m height. Not at a joint limit, no contacts.
DEFAULT_JOINT_POS = {
  **{j: 0.0 for j in TORSO_JOINTS},
  "left_arm_joint1": -0.3,
  "right_arm_joint1": -0.3,
  "left_arm_joint2": 0.15,  # left arm out (+), right arm out (-): the axes are mirrored
  "right_arm_joint2": -0.15,
  "left_arm_joint4": -1.0,
  "right_arm_joint4": -1.0,
}

# Action scale: q_target = q_default + scale * action (THEORY.md 4.2). Round 2: chosen so that
# every target in the training bank needs |action| <= ~3 (and 95% of them <= ~2.5) to command
# its joint angles: scale = (largest |q - q_default| over the bank) / 3, rounded up to 0.05, and
# never below Taku's values (0.3 torso, 0.5 arms, THEORY.md 5.5). With Taku's scales the torso
# joints 2-3 and the arm joints 3 and 5 needed |action| up to 4-6.
ACTION_SCALE = {
  "torso_joint1": 0.35,
  "torso_joint2": 0.6,
  "torso_joint3": 0.45,
  "torso_joint4": 0.3,
  r"(left|right)_arm_joint1": 0.65,
  r"(left|right)_arm_joint2": 0.5,
  r"(left|right)_arm_joint3": 0.7,
  r"(left|right)_arm_joint4": 0.5,
  r"(left|right)_arm_joint5": 0.7,
  r"(left|right)_arm_joint6": 0.5,
  r"(left|right)_arm_joint7": 0.5,
}

# Joint limits are softened to 90% of their range for the joint-limit penalty.
SOFT_JOINT_LIMIT_FACTOR = 0.9


def default_qpos(m: mujoco.MjModel) -> np.ndarray:
  q = np.zeros(m.nq)
  for j, v in DEFAULT_JOINT_POS.items():
    q[m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)]] = v
  return q


def compile_cpu_model() -> mujoco.MjModel:
  """The robot alone on CPU, with armature set (no actuators). For gain and test math."""
  spec = mjcf.get_spec()
  for j in ACTUATED_JOINTS:
    spec.joint(j).armature = ARMATURE
  return spec.compile()


@functools.cache
def joint_inertia_at_default() -> dict[str, float]:
  m = compile_cpu_model()
  d = mujoco.MjData(m)
  d.qpos[:] = default_qpos(m)
  mujoco.mj_forward(m, d)
  M = np.zeros((m.nv, m.nv))
  mujoco.mj_fullM(m, d, M)
  out = {}
  for j in ACTUATED_JOINTS:
    dof = m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)]
    out[j] = float(M[dof, dof])
  return out


@functools.cache
def damping_gains() -> dict[str, float]:
  inertia = joint_inertia_at_default()
  return {j: 2 * DAMPING_RATIO * math.sqrt(KP[j] * inertia[j]) for j in ACTUATED_JOINTS}


def actuator_cfgs() -> tuple[BuiltinPositionActuatorCfg, ...]:
  """One MuJoCo <position> actuator per joint (kv differs per joint)."""
  kv = damping_gains()
  return tuple(
    BuiltinPositionActuatorCfg(
      target_names_expr=(j,),
      stiffness=float(KP[j]),
      damping=float(kv[j]),
      effort_limit=float(EFFORT_LIMIT[j]),
      armature=ARMATURE,
    )
    for j in ACTUATED_JOINTS
  )


def _spec_inflated(inflate: float):
  """The training MJCF with every robot collision shape grown by `inflate` m (capsule radius,
  box half-sizes). Used in training only (round 5): contacts, the self-collision penalty and the
  episode end then happen `inflate` m before the real shapes would touch, so the policy keeps
  that much clearance. Evaluation uses the real shapes.
  """

  def spec_fn():
    spec = mjcf.get_spec()
    for g in spec.geoms:
      if g.name.endswith("_collision"):
        if g.type == mujoco.mjtGeom.mjGEOM_CAPSULE:
          g.size[0] += inflate
        elif g.type == mujoco.mjtGeom.mjGEOM_BOX:
          g.size = [x + inflate for x in g.size]
    # Upper arm and forearm sit 2-5 cm apart across the elbow in every pose; grown by 1.5 cm
    # each they would always touch. Within the joint limits they never meet (0 contacts in 3000
    # random configurations, tests/test_model_cpu.py), so the pair is excluded.
    for side in ("left", "right"):
      spec.add_exclude(bodyname1=f"{side}_arm_link3", bodyname2=f"{side}_arm_link5")
    return spec

  return spec_fn


def get_r1pro_robot_cfg(collision_inflate: float = 0.0, mobile_base: bool = False) -> EntityCfg:
  """collision_inflate: grow the collision shapes (round 5). mobile_base: add planar x, y, yaw
  joints on base_link with velocity actuators (Stage 2, see mobile.py)."""
  spec_fn = _spec_inflated(collision_inflate) if collision_inflate > 0 else mjcf.get_spec
  actuators = actuator_cfgs()
  if mobile_base:
    from r1pro_wbc import mobile

    base_spec_fn = spec_fn
    spec_fn = lambda: mobile.add_base_joints(base_spec_fn())  # noqa: E731
    actuators = actuators + mobile.base_actuator_cfgs()
  return EntityCfg(
    init_state=EntityCfg.InitialStateCfg(
      joint_pos=dict(DEFAULT_JOINT_POS), joint_vel={".*": 0.0}
    ),
    spec_fn=spec_fn,
    articulation=EntityArticulationInfoCfg(
      actuators=actuators,
      soft_joint_pos_limit_factor=SOFT_JOINT_LIMIT_FACTOR,
    ),
  )
