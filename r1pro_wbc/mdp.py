"""Observation, reward and metric functions for the hand-pose task.

All of them read the hand-pose command term, which knows the target and the robot's current
end-effector poses in the base frame.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.managers.scene_entity_config import SceneEntityCfg

from r1pro_wbc import robot

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

  from r1pro_wbc.hand_pose_command import HandPoseCommand


def _cmd(env: ManagerBasedRlEnv, command_name: str) -> HandPoseCommand:
  return env.command_manager.get_term(command_name)  # type: ignore[return-value]


# -- observations ----------------------------------------------------------------------


def hand_pose_b(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """Current hand poses, base frame, same layout as the command (pos 3 + rot6d 6, x2)."""
  return _cmd(env, command_name).hand_pose_obs()


def actuator_torque_fraction(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
  """Motor torque divided by its limit, for the 18 torso and arm motors in
  robot.ACTUATED_JOINTS order (their actuators come first; the Stage 2 base actuators are
  appended after them) (critic only)."""
  force = env.scene[asset_cfg.name].data.actuator_force[:, : len(robot.ACTUATED_JOINTS)]
  limit = torch.tensor(
    [robot.EFFORT_LIMIT[j] for j in robot.ACTUATED_JOINTS], device=force.device
  )
  return force / limit


def ref_velocity(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """Reference linear and angular velocity of both hands (12), base frame."""
  return _cmd(env, command_name).ref_velocity_obs()


# -- rewards ---------------------------------------------------------------------------


def joint_speed_over_limit_sq(
  env: ManagerBasedRlEnv, fraction: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
  """Sum over joints of (|qdot| - fraction * URDF speed limit)^2 where positive, (rad/s)^2."""
  asset = env.scene[asset_cfg.name]
  ids, _ = asset.find_joints(robot.ACTUATED_JOINTS, preserve_order=True)
  lim = torch.tensor([robot.VELOCITY_LIMIT[j] for j in robot.ACTUATED_JOINTS],
                     device=env.device)
  excess = (asset.data.joint_vel[:, ids].abs() - fraction * lim).clamp(min=0.0)
  return excess.square().sum(-1)


def hand_position_exp(env: ManagerBasedRlEnv, command_name: str, std: float) -> torch.Tensor:
  """mean over both hands of exp(-|p - p_ref|^2 / std^2)."""
  pos_err, _ = _cmd(env, command_name).errors()
  return torch.exp(-pos_err.square() / std**2).mean(-1)


def hand_orientation_exp(
  env: ManagerBasedRlEnv, command_name: str, std: float
) -> torch.Tensor:
  """mean over both hands of exp(-angle^2 / std^2), angle = rotation from hand to ref."""
  _, ori_err = _cmd(env, command_name).errors()
  return torch.exp(-ori_err.square() / std**2).mean(-1)


# -- metrics (logged as episode means) -------------------------------------------------


def hand_position_error_cm(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  pos_err, _ = _cmd(env, command_name).errors()
  return 100.0 * pos_err.mean(-1)


def hand_orientation_error_deg(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  _, ori_err = _cmd(env, command_name).errors()
  return torch.rad2deg(ori_err.mean(-1))

