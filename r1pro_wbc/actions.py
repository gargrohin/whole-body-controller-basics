"""Joint position action with a gentle start after each reset and an optional rate limit.

- Start ramp: for the first `ramp_s` seconds of an episode the joint targets are blended from
  the joint angles at reset to what the policy asks for: q* = q_reset + alpha * (q*_policy -
  q_reset). alpha rises from 0 to 1, linearly (round 4) or along the S-shaped curve
  3s^2 - 2s^3 (round 5, zero slope at both ends). Without it, the first policy step after a
  reset can ask for a large jump from the reset pose (round 3: torso at up to 4.7 rad/s for
  ~0.1 s, URDF limit 2.5).
- Rate limit (round 5): the change of each joint target per control step is clamped to
  rate_limit_fraction x URDF speed limit x control step, a safety layer like the speed limits
  of the real robot's joint drivers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.envs.mdp.actions.actions import JointPositionAction

from r1pro_wbc import robot

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


class RampedJointPositionAction(JointPositionAction):
  cfg: RampedJointPositionActionCfg

  def __init__(self, cfg: RampedJointPositionActionCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg=cfg, env=env)
    self._ramp_steps = max(1, round(cfg.ramp_s / env.step_dt))
    n = env.num_envs
    self._steps = torch.full((n,), self._ramp_steps, dtype=torch.long, device=env.device)
    self._q_reset = torch.zeros(n, len(self._target_ids), device=env.device)
    self._prev_target = torch.zeros_like(self._q_reset)
    self._max_step = None
    if cfg.rate_limit_fraction is not None:
      vlim = torch.tensor([robot.VELOCITY_LIMIT[j] for j in self._target_names],
                          device=env.device)
      self._max_step = cfg.rate_limit_fraction * vlim * env.step_dt

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    super().reset(env_ids)
    if env_ids is None:
      env_ids = slice(None)
    # Called after the reset events have written the new joint state.
    self._steps[env_ids] = 0
    self._q_reset[env_ids] = self._entity.data.joint_pos[env_ids][:, self._target_ids]
    self._prev_target[env_ids] = self._q_reset[env_ids]

  def process_actions(self, actions: torch.Tensor):
    super().process_actions(actions)
    alpha = ((self._steps + 1).float() / self._ramp_steps).clamp(max=1.0)[:, None]
    if self.cfg.ramp_shape == "smooth":
      alpha = alpha * alpha * (3.0 - 2.0 * alpha)
    q = self._q_reset + alpha * (self._processed_actions - self._q_reset)
    if self._max_step is not None:
      q = self._prev_target + (q - self._prev_target).clamp(-self._max_step, self._max_step)
    self._processed_actions = q
    self._prev_target = q.clone()
    self._steps += 1


@dataclass(kw_only=True)
class RampedJointPositionActionCfg(JointPositionActionCfg):
  ramp_s: float = 0.3
  ramp_shape: str = "linear"  # "linear" (round 4) or "smooth" (3s^2 - 2s^3, round 5)
  rate_limit_fraction: float | None = None  # e.g. 0.9 x URDF speed limit (round 5)

  def build(self, env: ManagerBasedRlEnv) -> RampedJointPositionAction:
    return RampedJointPositionAction(self, env)
