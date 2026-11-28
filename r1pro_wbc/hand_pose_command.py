"""Hand-pose command: target poses for both grippers, in the base frame.

Targets come from the FK target bank (targets.py). A new target pair is drawn every few
seconds (resampling_time_range) without resetting the robot.

Two copies of the command are kept:
- target_*: what was sampled (the goal);
- ref_*: what the policy sees and is rewarded against.
Today ref = target. A Taku-style reference filter (THEORY.md 5.6) would move ref toward
target a little every control step in _update_command, and the reference velocity would
become one more observation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.managers import CommandTerm, CommandTermCfg
from mjlab.utils.lab_api.math import (
  combine_frame_transforms,
  matrix_from_quat,
  quat_error_magnitude,
  subtract_frame_transforms,
)

from r1pro_wbc import mjcf, targets

if TYPE_CHECKING:
  from mjlab.entity import Entity
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.viewer.debug_visualizer import DebugVisualizer

SIDES = ("left", "right")


def rot6d(quat: torch.Tensor) -> torch.Tensor:
  """First two columns of the rotation matrix, column after column (THEORY.md 5.3)."""
  R = matrix_from_quat(quat)
  return R[..., :, :2].transpose(-1, -2).reshape(*quat.shape[:-1], 6)


class HandPoseCommand(CommandTerm):
  cfg: HandPoseCommandCfg

  def __init__(self, cfg: HandPoseCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self.robot: Entity = env.scene[cfg.entity_name]
    site_ids, _ = self.robot.find_sites(
      tuple(mjcf.EE_SITES[s] for s in SIDES), preserve_order=True
    )
    self.site_ids = torch.tensor(site_ids, device=self.device, dtype=torch.long)

    bank = targets.load_bank(cfg.bank)
    self.bank_pos = torch.tensor(bank["pos"], device=self.device)  # (N, 2, 3)
    self.bank_quat = torch.tensor(bank["quat"], device=self.device)  # (N, 2, 4)

    n = self.num_envs
    self.target_pos_b = torch.zeros(n, 2, 3, device=self.device)
    self.target_quat_b = torch.zeros(n, 2, 4, device=self.device)
    self.target_quat_b[..., 0] = 1.0
    self.ref_pos_b = self.target_pos_b.clone()
    self.ref_quat_b = self.target_quat_b.clone()

    self.metrics["hand_pos_error_cm"] = torch.zeros(n, device=self.device)
    self.metrics["hand_ori_error_deg"] = torch.zeros(n, device=self.device)

  # -- poses ---------------------------------------------------------------------------

  def _base_pose_w(self) -> tuple[torch.Tensor, torch.Tensor]:
    d = self.robot.data
    return d.root_link_pos_w, d.root_link_quat_w

  def hand_pose_b(self) -> tuple[torch.Tensor, torch.Tensor]:
    """Current end-effector poses in the base frame: (E, 2, 3) and (E, 2, 4)."""
    d = self.robot.data
    pos_w = d.site_pos_w[:, self.site_ids]
    quat_w = d.site_quat_w[:, self.site_ids]
    bp, bq = self._base_pose_w()
    bp = bp[:, None].expand_as(pos_w)
    bq = bq[:, None].expand_as(quat_w)
    return subtract_frame_transforms(bp, bq, pos_w, quat_w)

  def errors(self) -> tuple[torch.Tensor, torch.Tensor]:
    """Position error (m) and orientation error (rad) per hand, against ref: (E, 2) each."""
    pos, quat = self.hand_pose_b()
    pos_err = torch.norm(pos - self.ref_pos_b, dim=-1)
    ori_err = quat_error_magnitude(quat, self.ref_quat_b)
    return pos_err, ori_err

  @property
  def command(self) -> torch.Tensor:
    """(E, 18): [left pos 3, left rot6d 6, right pos 3, right rot6d 6], base frame."""
    r6 = rot6d(self.ref_quat_b)
    return torch.cat([self.ref_pos_b, r6], dim=-1).reshape(self.num_envs, 18)

  def hand_pose_obs(self) -> torch.Tensor:
    """(E, 18): the robot's current hand poses in the same layout as `command`."""
    pos, quat = self.hand_pose_b()
    return torch.cat([pos, rot6d(quat)], dim=-1).reshape(self.num_envs, 18)

  # -- CommandTerm hooks ---------------------------------------------------------------

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    n_bank = self.bank_pos.shape[0]
    if self.cfg.sequential:
      # Fixed order for evaluation: env i's k-th target is bank entry i * targets_per_env + k.
      idx = (env_ids * self.cfg.targets_per_env + self.command_counter[env_ids]) % n_bank
    else:
      idx = torch.randint(0, n_bank, (len(env_ids),), device=self.device)
    self.target_pos_b[env_ids] = self.bank_pos[idx]
    self.target_quat_b[env_ids] = self.bank_quat[idx]
    self.ref_pos_b[env_ids] = self.target_pos_b[env_ids]
    self.ref_quat_b[env_ids] = self.target_quat_b[env_ids]

  def _update_command(self, env_ids: torch.Tensor | None) -> None:
    # No reference filter yet: ref follows the target exactly (set in _resample_command).
    del env_ids

  def _update_metrics(self) -> None:
    pos_err, ori_err = self.errors()
    self.metrics["hand_pos_error_cm"] = 100.0 * pos_err.mean(-1)
    self.metrics["hand_ori_error_deg"] = torch.rad2deg(ori_err.mean(-1))

  def _debug_vis_impl(self, visualizer: DebugVisualizer) -> None:
    bp, bq = self._base_pose_w()
    for batch in visualizer.get_env_indices(self.num_envs):
      for k in range(2):
        p, q = combine_frame_transforms(
          bp[batch : batch + 1], bq[batch : batch + 1],
          self.ref_pos_b[batch : batch + 1, k], self.ref_quat_b[batch : batch + 1, k],
        )
        R = matrix_from_quat(q)[0].cpu().numpy()
        visualizer.add_frame(
          position=p[0].cpu().numpy(), rotation_matrix=R, scale=0.12,
          label=f"hand_target_{SIDES[k]}_{batch}",
        )


@dataclass(kw_only=True)
class HandPoseCommandCfg(CommandTermCfg):
  entity_name: str = "robot"
  bank: str = "train"
  """Which target bank to draw from: "train" or "eval" (held-out, see targets.py)."""
  sequential: bool = False
  """Draw bank entries in a fixed order instead of at random (for evaluation)."""
  targets_per_env: int = 1000
  """With sequential: how many consecutive bank entries each environment owns."""

  def build(self, env: ManagerBasedRlEnv) -> HandPoseCommand:
    return HandPoseCommand(self, env)
