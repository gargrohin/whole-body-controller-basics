"""Hand-pose command: target poses for both grippers, in the base frame.

Targets come from the FK target bank (targets.py). Two ways to move the targets:
- "jump" (training, hold test): a new target pair every few seconds (resampling_time_range),
  without resetting the robot;
- "trajectory" (moving test): smooth minimum-jerk paths from one bank pose to the next.

Two copies of the command are kept:
- target_*: the raw target (the goal);
- ref_*: what the policy sees and is rewarded against.
With `filter=False`, ref = target. With `filter=True`, a Taku-style reference filter
(THEORY.md 5.6) moves ref toward target every control step: small per-step target changes pass
straight through, larger ones are approached with time constant tau and a speed cap. The
reference velocity (linear and angular, per hand) is then an observation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.managers import CommandTerm, CommandTermCfg
from mjlab.utils.lab_api.math import (
  axis_angle_from_quat,
  combine_frame_transforms,
  matrix_from_quat,
  quat_error_magnitude,
  quat_from_angle_axis,
  quat_inv,
  quat_mul,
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


def _qmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
  return quat_mul(a.contiguous(), b.contiguous())


def _rotvec(q: torch.Tensor) -> torch.Tensor:
  """Rotation vector (axis * angle) of quaternions (..., 4)."""
  return axis_angle_from_quat(q.reshape(-1, 4)).reshape(*q.shape[:-1], 3)


def _quat_from_rotvec(v: torch.Tensor) -> torch.Tensor:
  angle = torch.norm(v, dim=-1)
  q = quat_from_angle_axis(angle.reshape(-1), v.reshape(-1, 3))
  return q.reshape(*v.shape[:-1], 4)


def _min_jerk(s: torch.Tensor) -> torch.Tensor:
  """Minimum-jerk profile 10s^3 - 15s^4 + 6s^5 (0 -> 1, zero speed and acceleration at both
  ends; peak speed 1.875 x the average)."""
  return s**3 * (10 - 15 * s + 6 * s**2)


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
    # Reference filter state.
    self.prev_target_pos_b = self.target_pos_b.clone()
    self.prev_target_quat_b = self.target_quat_b.clone()
    self.ref_lin_vel_b = torch.zeros(n, 2, 3, device=self.device)
    self.ref_ang_vel_b = torch.zeros(n, 2, 3, device=self.device)
    self._needs_init = torch.ones(n, dtype=torch.bool, device=self.device)
    # Trajectory mode state: current segment from start to end, elapsed time, duration, index.
    self.seg_start_pos = self.target_pos_b.clone()
    self.seg_start_quat = self.target_quat_b.clone()
    self.seg_end_pos = self.target_pos_b.clone()
    self.seg_end_quat = self.target_quat_b.clone()
    self.seg_t = torch.zeros(n, device=self.device)
    self.seg_T = torch.ones(n, device=self.device)
    self.seg_k = torch.full((n,), -1, dtype=torch.long, device=self.device)

    self.metrics["hand_pos_error_cm"] = torch.zeros(n, device=self.device)
    self.metrics["hand_ori_error_deg"] = torch.zeros(n, device=self.device)
    self.metrics["hand_pos_error_to_target_cm"] = torch.zeros(n, device=self.device)
    self.metrics["hand_ori_error_to_target_deg"] = torch.zeros(n, device=self.device)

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

  def _hand_pose_cmd(self) -> tuple[torch.Tensor, torch.Tensor]:
    """Hand poses in the frame the targets are stored in (the base frame here; the world
    frame for the mobile base, see mobile.py)."""
    return self.hand_pose_b()

  def _target_from_bank(self, env_ids: torch.Tensor, idx: torch.Tensor):
    """Target poses for bank entries idx, in the frame the targets are stored in."""
    return self.bank_pos[idx], self.bank_quat[idx]

  def errors(self, to_target: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """Position error (m) and orientation error (rad) per hand: (E, 2) each. Against the
    reference (what the policy is rewarded for), or against the raw target."""
    pos, quat = self._hand_pose_cmd()
    p = self.target_pos_b if to_target else self.ref_pos_b
    q = self.target_quat_b if to_target else self.ref_quat_b
    pos_err = torch.norm(pos - p, dim=-1)
    ori_err = quat_error_magnitude(quat.reshape(-1, 4), q.reshape(-1, 4)).reshape(-1, 2)
    return pos_err, ori_err

  def ref_velocity_obs(self) -> torch.Tensor:
    """(E, 12): reference linear velocity of both hands (6) and angular velocity (6), base
    frame. Zero without the filter."""
    n = self.num_envs
    return torch.cat([self.ref_lin_vel_b.reshape(n, 6), self.ref_ang_vel_b.reshape(n, 6)], -1)

  @property
  def moving(self) -> torch.Tensor:
    """Trajectory mode: True once the first (holding) segment is over."""
    return self.seg_k >= 1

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
    self.target_pos_b[env_ids], self.target_quat_b[env_ids] = self._target_from_bank(env_ids, idx)
    if self.cfg.mode == "trajectory":
      self.seg_k[env_ids] = -1  # (re)start the trajectory from this pose in _update_command
    if not self.cfg.filter:
      self.ref_pos_b[env_ids] = self.target_pos_b[env_ids]
      self.ref_quat_b[env_ids] = self.target_quat_b[env_ids]

  def reset(self, env_ids: torch.Tensor | slice | None) -> dict[str, float]:
    # After a reset the filter restarts from the robot's current hand pose (_update_command
    # runs after the reset state has been written and kinematics recomputed).
    self._needs_init[env_ids] = True
    return super().reset(env_ids)

  def _update_command(self, env_ids: torch.Tensor | None) -> None:
    ids = (
      torch.arange(self.num_envs, device=self.device) if env_ids is None else env_ids
    )
    if len(ids) == 0:
      return
    dt = self._env.step_dt
    if self.cfg.mode == "trajectory":
      self._advance_trajectory(ids, dt)
    if not self.cfg.filter:
      self.ref_pos_b[ids] = self.target_pos_b[ids]
      self.ref_quat_b[ids] = self.target_quat_b[ids]
      return
    init = ids[self._needs_init[ids]]
    if len(init) > 0:
      pos, quat = self._hand_pose_cmd()
      self.ref_pos_b[init] = pos[init]
      self.ref_quat_b[init] = quat[init]
      self.prev_target_pos_b[init] = self.target_pos_b[init]
      self.prev_target_quat_b[init] = self.target_quat_b[init]
      self._needs_init[init] = False
    self._filter_step(ids, dt)

  def _filter_step(self, ids: torch.Tensor, dt: float) -> None:
    """One step of the reference filter (THEORY.md 5.6; same logic as the Taku demo)."""
    c = self.cfg
    a = 1.0 - math.exp(-dt / c.filter_tau)
    tp, tq = self.target_pos_b[ids], self.target_quat_b[ids]
    rp, rq = self.ref_pos_b[ids].clone(), self.ref_quat_b[ids].clone()
    old_p, old_q = rp.clone(), rq.clone()
    # Position: pass small target changes straight through, then approach the target.
    d = tp - self.prev_target_pos_b[ids]
    small = (torch.norm(d, dim=-1, keepdim=True) < c.pass_pos).float()
    rp = rp + small * d
    e = tp - rp
    en = torch.norm(e, dim=-1, keepdim=True)
    step = torch.minimum(en * a, torch.full_like(en, c.filter_vmax * dt))
    rp = rp + e / en.clamp(min=1e-9) * step
    # Orientation: same, with rotations composed on the left (base-frame rotation vectors).
    dq = _qmul(tq, quat_inv(self.prev_target_quat_b[ids]))
    small_r = torch.norm(_rotvec(dq), dim=-1) < c.pass_rot
    rq = torch.where(small_r[..., None], _qmul(dq, rq), rq)
    ev = _rotvec(_qmul(tq, quat_inv(rq)))
    th = torch.norm(ev, dim=-1, keepdim=True)
    st = torch.minimum(th * a, torch.full_like(th, c.filter_wmax * dt))
    rq = _qmul(_quat_from_rotvec(ev / th.clamp(min=1e-9) * st), rq)
    rq = rq / torch.norm(rq, dim=-1, keepdim=True)
    self.ref_pos_b[ids], self.ref_quat_b[ids] = rp, rq
    self.ref_lin_vel_b[ids] = (rp - old_p) / dt
    self.ref_ang_vel_b[ids] = _rotvec(_qmul(rq, quat_inv(old_q))) / dt
    self.prev_target_pos_b[ids] = tp
    self.prev_target_quat_b[ids] = tq

  def _advance_trajectory(self, ids: torch.Tensor, dt: float) -> None:
    """Moving test: hold bank pose k=0 for traj_first_hold_s, then minimum-jerk paths from
    pose k-1 to pose k (bank entries env * targets_per_env + k), one after the other."""
    c = self.cfg
    n_bank = self.bank_pos.shape[0]
    new = ids[self.seg_k[ids] < 0]
    if len(new) > 0:
      self.seg_start_pos[new] = self.target_pos_b[new]
      self.seg_start_quat[new] = self.target_quat_b[new]
      self.seg_end_pos[new] = self.target_pos_b[new]
      self.seg_end_quat[new] = self.target_quat_b[new]
      self.seg_t[new] = 0.0
      self.seg_T[new] = c.traj_first_hold_s
      self.seg_k[new] = 0
    self.seg_t[ids] += dt
    done = ids[self.seg_t[ids] >= self.seg_T[ids]]
    if len(done) > 0:
      self.seg_k[done] += 1
      idx = (done * c.targets_per_env + self.seg_k[done]) % n_bank
      self.seg_start_pos[done] = self.seg_end_pos[done]
      self.seg_start_quat[done] = self.seg_end_quat[done]
      self.seg_end_pos[done], self.seg_end_quat[done] = self._target_from_bank(done, idx)
      dist = torch.norm(self.seg_end_pos[done] - self.seg_start_pos[done], dim=-1).amax(-1)
      dq = _qmul(self.seg_end_quat[done], quat_inv(self.seg_start_quat[done]))
      ang = torch.norm(_rotvec(dq), dim=-1).amax(-1)
      T = torch.maximum(1.875 * dist / c.traj_peak_speed, 1.875 * ang / c.traj_peak_ang_speed)
      self.seg_T[done] = T.clamp(c.traj_min_s, c.traj_max_s)
      self.seg_t[done] = 0.0
    m = _min_jerk((self.seg_t[ids] / self.seg_T[ids]).clamp(0.0, 1.0))[:, None, None]
    p0, p1 = self.seg_start_pos[ids], self.seg_end_pos[ids]
    q0, q1 = self.seg_start_quat[ids], self.seg_end_quat[ids]
    self.target_pos_b[ids] = p0 + (p1 - p0) * m
    v = _rotvec(_qmul(q1, quat_inv(q0)))
    self.target_quat_b[ids] = _qmul(_quat_from_rotvec(v * m), q0)

  def _update_metrics(self) -> None:
    pos_err, ori_err = self.errors()
    self.metrics["hand_pos_error_cm"] = 100.0 * pos_err.mean(-1)
    self.metrics["hand_ori_error_deg"] = torch.rad2deg(ori_err.mean(-1))
    pos_err, ori_err = self.errors(to_target=True)
    self.metrics["hand_pos_error_to_target_cm"] = 100.0 * pos_err.mean(-1)
    self.metrics["hand_ori_error_to_target_deg"] = torch.rad2deg(ori_err.mean(-1))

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
  mode: str = "jump"
  """"jump": new target every resampling period; "trajectory": smooth paths (evaluation)."""
  # Reference filter (THEORY.md 5.6). Values: see BUILD_NOTES.md, Round 3.
  filter: bool = False
  filter_tau: float = 0.2  # s, time constant of the approach
  filter_vmax: float = 1.0  # m/s, speed cap of the reference position
  filter_wmax: float = 2.5  # rad/s, speed cap of the reference orientation
  pass_pos: float = 0.025  # m, per-step target changes below this pass straight through
  pass_rot: float = 0.1  # rad, same for orientation
  # Trajectory mode (moving test).
  traj_peak_speed: float = 0.5  # m/s, peak hand speed of a min-jerk segment (if T allows)
  traj_peak_ang_speed: float = 1.0  # rad/s, same for the hand rotation
  traj_min_s: float = 1.0
  traj_max_s: float = 3.0
  traj_first_hold_s: float = 2.0

  def build(self, env: ManagerBasedRlEnv) -> HandPoseCommand:
    return HandPoseCommand(self, env)
