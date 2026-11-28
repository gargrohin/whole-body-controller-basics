"""GPU check of the reference filter and the trajectory mode (zero actions, a few envs).

Jump mode (R1Pro-HandPose-FixedBase-R3): after each target jump the reference must move at
most filter_vmax (m/s) and filter_wmax (rad/s), and reach the target within a few seconds.
Trajectory mode: the targets move smoothly (peak ~0.5 m/s), so every per-step change passes
straight through and the reference equals the target.

usage: CUDA_VISIBLE_DEVICES=0 mjlab/.venv/bin/python tests/filter_check.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch  # noqa: E402

from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.tasks.registry import load_env_cfg  # noqa: E402

import r1pro_wbc  # noqa: E402,F401


def run(mode: str, steps: int):
  cfg = load_env_cfg("R1Pro-HandPose-FixedBase-R3", play=True)
  cfg.scene.num_envs = 16
  c = cfg.commands["hand_pose"]
  c.bank, c.sequential, c.debug_vis = "eval", True, False
  if mode == "trajectory":
    c.mode, c.targets_per_env, c.resampling_time_range = "trajectory", 6, (1e9, 1e9)
  else:
    c.targets_per_env, c.resampling_time_range = 6, (3.0, 3.0)
  env = ManagerBasedRlEnv(cfg, device="cuda:0")
  env.reset()
  cmd = env.command_manager.get_term("hand_pose")
  vmax = wmax = gap_end = 0.0
  gaps = []
  for t in range(steps):
    env.step(torch.zeros(16, env.action_manager.total_action_dim, device=env.device))
    if t > 0:  # skip the first step after reset (the reference starts at the hand)
      vmax = max(vmax, cmd.ref_lin_vel_b.norm(dim=-1).max().item())
      wmax = max(wmax, cmd.ref_ang_vel_b.norm(dim=-1).max().item())
    gap = (cmd.ref_pos_b - cmd.target_pos_b).norm(dim=-1).max().item()
    gaps.append(gap)
    if mode == "jump" and t % 300 == 298:  # just before each target change
      gap_end = max(gap_end, gap)
  env.close()
  return vmax, wmax, gap_end, max(gaps[250:])


v, w, g_end, _ = run("jump", 1200)
print(f"jump mode: peak reference speed {v:.3f} m/s (cap {1.0}), {w:.3f} rad/s (cap {2.5}); "
      f"largest reference-to-target gap 2.98 s after a jump: {100 * g_end:.3f} cm")
v, w, _, g_move = run("trajectory", 1000)
print(f"trajectory mode: peak reference speed {v:.3f} m/s, {w:.3f} rad/s; "
      f"largest reference-to-target gap while moving: {1000 * g_move:.4f} mm (pass-through)")
