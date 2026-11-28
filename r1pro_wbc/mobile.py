"""Stage 2: the R1 Pro with a moving base (planar x, y, yaw), hand targets only.

The base is modeled as three joints on base_link (slide x, slide y, hinge yaw, in the world
frame) driven by MuJoCo velocity actuators. The policy outputs a twist (forward speed, sideways
speed, turning rate) in the base frame, like Taku (THEORY.md 5.5): twist = clip(a, -1, 1) x
BASE_TWIST_LIMITS. A first-order lag (time constant BASE_LAG_S) turns it into the velocity the
base is driven at; no wheel dynamics. The real R1 Pro's base speed limits and response are
unknown: BASE_TWIST_LIMITS and BASE_LAG_S are placeholders (Taku's twist scale).

The controller gets hand targets only (no base or footprint command): a UMI policy supplies
hand poses only. Targets are stored in the world frame; the policy sees them in the base frame.
A share of the targets (far_fraction) needs driving: such a target is a bank pose (reachable
by the fixed-base robot) placed relative to a "virtual base pose" that is displaced from the
current base pose by up to FAR_DISTANCE m in a direction within +-FAR_BEARING of straight ahead,
and turned by up to +-FAR_TURN. So every target is reachable by construction: drive to the
virtual base pose, then take the bank configuration.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import mujoco
import torch

from mjlab.actuator import BuiltinVelocityActuatorCfg
from mjlab.envs.mdp.actions.actions import BaseAction, BaseActionCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import (
  combine_frame_transforms,
  quat_apply_inverse,
  quat_from_euler_xyz,
  subtract_frame_transforms,
)

from r1pro_wbc import robot
from r1pro_wbc.hand_pose_command import HandPoseCommand, HandPoseCommandCfg, rot6d

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

BASE_JOINTS = ("base_x", "base_y", "base_yaw")
# Placeholders (Taku's twist scale); the real R1 Pro limits are unknown.
BASE_TWIST_LIMITS = (0.6, 0.6, 1.0)  # forward m/s, sideways m/s, yaw rad/s
BASE_LAG_S = 0.2  # first-order lag from commanded to actual base velocity (s)
# Dead band on the commanded twist (Stage 2 round 3): planar speed below the first value (m/s)
# and turning rate below the second (rad/s) are set to zero, as real base controllers do.
BASE_DEADBAND = (0.05, 0.1)  # run S
BASE_DEADBAND_WIDE = (0.08, 0.15)  # run T
# Velocity actuators that hold the base at the lagged velocity (the robot weighs ~90 kg).
BASE_KV = (5000.0, 5000.0, 800.0)  # N*s/m, N*s/m, N*m*s/rad
BASE_FORCE_LIMIT = (1500.0, 1500.0, 500.0)  # N, N, N*m

# Far targets: virtual base pose displaced from the current one.
FAR_DISTANCE = (0.3, 0.8)  # m
FAR_BEARING = math.radians(60.0)
FAR_TURN = math.radians(60.0)


def add_base_joints(spec: mujoco.MjSpec) -> mujoco.MjSpec:
  """Planar joints on base_link: slide x, slide y (world axes), then yaw."""
  base = spec.body("base_link")
  base.add_joint(name="base_x", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=(1, 0, 0))
  base.add_joint(name="base_y", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=(0, 1, 0))
  base.add_joint(name="base_yaw", type=mujoco.mjtJoint.mjJNT_HINGE, axis=(0, 0, 1))
  return spec


def base_actuator_cfgs() -> tuple[BuiltinVelocityActuatorCfg, ...]:
  return tuple(
    BuiltinVelocityActuatorCfg(target_names_expr=(j,), damping=kv, effort_limit=f)
    for j, kv, f in zip(BASE_JOINTS, BASE_KV, BASE_FORCE_LIMIT)
  )


# -- action: base twist with a first-order lag -------------------------------------------


class BaseTwistAction(BaseAction):
  """3 actions -> base twist (base frame) -> lagged -> world-frame joint velocity targets."""

  cfg: BaseTwistActionCfg

  def __init__(self, cfg: BaseTwistActionCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg=cfg, env=env)
    self._limits = torch.tensor(BASE_TWIST_LIMITS, device=self.device)
    self._a = 1.0 - math.exp(-env.step_dt / BASE_LAG_S)
    self.twist = torch.zeros(self.num_envs, 3, device=self.device)  # lagged, base frame
    self._yaw_id = self._entity.find_joints(("base_yaw",))[0][0]

  def process_actions(self, actions: torch.Tensor):
    self._raw_actions[:] = actions
    cmd = actions.clamp(-1.0, 1.0) * self._limits
    v_band, w_band = self.cfg.deadband
    if v_band > 0:
      slow = cmd[:, :2].norm(dim=-1, keepdim=True) < v_band
      cmd[:, :2] = torch.where(slow, torch.zeros_like(cmd[:, :2]), cmd[:, :2])
    if w_band > 0:
      cmd[:, 2] = torch.where(cmd[:, 2].abs() < w_band, torch.zeros_like(cmd[:, 2]), cmd[:, 2])
    self.twist += self._a * (cmd - self.twist)
    self._processed_actions = self.twist.clone()

  def apply_actions(self) -> None:
    yaw = self._entity.data.joint_pos[:, self._yaw_id]
    c, s = torch.cos(yaw), torch.sin(yaw)
    vx, vy, w = self.twist.unbind(-1)
    v = torch.stack([c * vx - s * vy, s * vx + c * vy, w], dim=-1)
    self._entity.set_joint_velocity_target(v, joint_ids=self._target_ids)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    super().reset(env_ids)
    self.twist[env_ids] = 0.0


@dataclass(kw_only=True)
class BaseTwistActionCfg(BaseActionCfg):
  actuator_names: tuple[str, ...] = BASE_JOINTS
  scale: float = 1.0
  deadband: tuple[float, float] = (0.0, 0.0)
  """Commanded planar speed (m/s) and turning rate (rad/s) below these become zero."""

  def build(self, env: ManagerBasedRlEnv) -> BaseTwistAction:
    return BaseTwistAction(self, env)


# -- command: hand targets in the world ----------------------------------------------------


class MobileHandPoseCommand(HandPoseCommand):
  """Hand targets stored (and filtered) in the world frame; observed in the base frame."""

  cfg: MobileHandPoseCommandCfg

  def __init__(self, cfg: MobileHandPoseCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self.base_joint_ids, _ = self.robot.find_joints(BASE_JOINTS, preserve_order=True)
    self.is_far = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

  def _base_pose_w(self) -> tuple[torch.Tensor, torch.Tensor]:
    """base_link's pose from the base joint angles (env origin + x, y; yaw). Read from the
    joints, not from the body pose: at a reset the joints are written immediately, while body
    poses are only recomputed at the next forward pass, so a target drawn during the reset
    would otherwise be placed relative to where the base was before the reset."""
    q = self.robot.data.joint_pos[:, self.base_joint_ids]
    pos = self._env.scene.env_origins.clone()
    pos[:, 0] += q[:, 0]
    pos[:, 1] += q[:, 1]
    zero = torch.zeros_like(q[:, 2])
    return pos, quat_from_euler_xyz(zero, zero, q[:, 2])

  def _hand_pose_cmd(self) -> tuple[torch.Tensor, torch.Tensor]:
    d = self.robot.data
    return d.site_pos_w[:, self.site_ids], d.site_quat_w[:, self.site_ids]

  def _to_base(self, pos_w, quat_w):
    bp, bq = self._base_pose_w()
    return subtract_frame_transforms(
      bp[:, None].expand_as(pos_w), bq[:, None].expand_as(quat_w), pos_w, quat_w
    )

  @property
  def command(self) -> torch.Tensor:
    pos_b, quat_b = self._to_base(self.ref_pos_b, self.ref_quat_b)
    return torch.cat([pos_b, rot6d(quat_b)], dim=-1).reshape(self.num_envs, 18)

  def ref_velocity_obs(self) -> torch.Tensor:
    _, bq = self._base_pose_w()
    bq2 = bq[:, None].expand(-1, 2, -1).reshape(-1, 4)
    lin = quat_apply_inverse(bq2, self.ref_lin_vel_b.reshape(-1, 3)).reshape(-1, 6)
    ang = quat_apply_inverse(bq2, self.ref_ang_vel_b.reshape(-1, 3)).reshape(-1, 6)
    return torch.cat([lin, ang], dim=-1)

  def _target_from_bank(self, env_ids: torch.Tensor, idx: torch.Tensor):
    """World-frame targets: bank pose relative to the current base pose, or (far) relative to
    a displaced and turned virtual base pose."""
    n = len(env_ids)
    bp, bq = self._base_pose_w()
    bp, bq = bp[env_ids], bq[env_ids]
    far = torch.rand(n, device=self.device) < self.cfg.far_fraction
    self.is_far[env_ids] = far
    dist = torch.empty(n, device=self.device).uniform_(*FAR_DISTANCE) * far
    bearing = torch.empty(n, device=self.device).uniform_(-FAR_BEARING, FAR_BEARING)
    turn = torch.empty(n, device=self.device).uniform_(-FAR_TURN, FAR_TURN) * far
    offset = torch.stack([dist * torch.cos(bearing), dist * torch.sin(bearing),
                          torch.zeros_like(dist)], -1)
    zero = torch.zeros_like(turn)
    vq = quat_from_euler_xyz(zero, zero, turn)
    vp, vq = combine_frame_transforms(bp, bq, offset, vq)  # virtual base pose, world
    p_b, q_b = self.bank_pos[idx], self.bank_quat[idx]
    vp2, vq2 = vp[:, None].expand_as(p_b), vq[:, None].expand_as(q_b)
    return combine_frame_transforms(vp2, vq2, p_b, q_b)


@dataclass(kw_only=True)
class MobileHandPoseCommandCfg(HandPoseCommandCfg):
  far_fraction: float = 0.5
  """Share of targets that need the base to move (the rest: Stage 1 workspace)."""

  def build(self, env: ManagerBasedRlEnv) -> MobileHandPoseCommand:
    return MobileHandPoseCommand(self, env)


# -- observations, rewards, metrics --------------------------------------------------------


def _base_vel_b(env: ManagerBasedRlEnv) -> torch.Tensor:
  asset = env.scene["robot"]
  ids, _ = asset.find_joints(BASE_JOINTS, preserve_order=True)
  qd = asset.data.joint_vel[:, ids]
  yaw = asset.data.joint_pos[:, ids[2]]
  c, s = torch.cos(yaw), torch.sin(yaw)
  vx = c * qd[:, 0] + s * qd[:, 1]
  vy = -s * qd[:, 0] + c * qd[:, 1]
  return torch.stack([vx, vy, qd[:, 2]], dim=-1)


def base_velocity(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Base velocity in the base frame: forward, sideways (m/s), yaw rate (rad/s)."""
  return _base_vel_b(env)


def base_speed(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Base speed over the floor (m/s), for logging."""
  return _base_vel_b(env)[:, :2].norm(dim=-1)


def base_lin_vel_l2(env: ManagerBasedRlEnv) -> torch.Tensor:
  return _base_vel_b(env)[:, :2].square().sum(-1)


def base_ang_vel_l2(env: ManagerBasedRlEnv) -> torch.Tensor:
  return _base_vel_b(env)[:, 2].square()


def base_lin_speed(env: ManagerBasedRlEnv) -> torch.Tensor:
  """|v| of the base over the floor (m/s): an L1-type penalty, so slow drifts cost too."""
  return _base_vel_b(env)[:, :2].norm(dim=-1)


def base_ang_speed(env: ManagerBasedRlEnv) -> torch.Tensor:
  """|yaw rate| (rad/s)."""
  return _base_vel_b(env)[:, 2].abs()


def near_target_flag(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """1 when the current targets are reachable without driving (Stage 1 targets), else 0.
  Known by construction; given to the critic only."""
  cmd = env.command_manager.get_term(command_name)
  return (~cmd.is_far).float()[:, None]


def near_target_base_motion(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """Base motion while the current targets need no driving: |v| + 0.5 m x |yaw rate|."""
  cmd = env.command_manager.get_term(command_name)
  v = _base_vel_b(env)
  return (~cmd.is_far).float() * (v[:, :2].norm(dim=-1) + 0.5 * v[:, 2].abs())


BASE_ASSET = SceneEntityCfg("robot", joint_names=BASE_JOINTS)
ARM_TORSO_ASSET = SceneEntityCfg("robot", joint_names=robot.ACTUATED_JOINTS,
                                 actuator_names=list(robot.ACTUATED_JOINTS))
