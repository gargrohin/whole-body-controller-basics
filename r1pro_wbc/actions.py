"""Joint position action with a gentle start after each reset.

For the first `ramp_s` seconds of an episode the joint targets are blended from the joint
angles at reset to what the policy asks for: q* = q_reset + alpha * (q*_policy - q_reset), with
alpha going linearly from 1/N to 1 over N = ramp_s / control step steps. Without it, the first
policy step after a reset can ask for a large jump from the reset pose, and in round 3 the torso
then moved at up to 4.7 rad/s for ~0.1 s (URDF limit 2.5).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.envs.mdp.actions.actions import JointPositionAction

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

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    super().reset(env_ids)
    if env_ids is None:
      env_ids = slice(None)
    # Called after the reset events have written the new joint state.
    self._steps[env_ids] = 0
    self._q_reset[env_ids] = self._entity.data.joint_pos[env_ids][:, self._target_ids]

  def process_actions(self, actions: torch.Tensor):
    super().process_actions(actions)
    alpha = ((self._steps + 1).float() / self._ramp_steps).clamp(max=1.0)[:, None]
    self._processed_actions = self._q_reset + alpha * (self._processed_actions - self._q_reset)
    self._steps += 1


@dataclass(kw_only=True)
class RampedJointPositionActionCfg(JointPositionActionCfg):
  ramp_s: float = 0.3

  def build(self, env: ManagerBasedRlEnv) -> RampedJointPositionAction:
    return RampedJointPositionAction(self, env)
