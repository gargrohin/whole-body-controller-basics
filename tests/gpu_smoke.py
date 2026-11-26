"""GPU smoke test: build the training env, run random actions, measure throughput.

Checks: observation and action sizes, no NaNs, self-collision and contact counts under random
actions, hand errors, and environment steps per second (the PPO update is not included).

usage (from r1pro-wbc/, on a claimed GPU):
  CUDA_VISIBLE_DEVICES=3 mjlab/.venv/bin/python tests/gpu_smoke.py --num-envs 4096 --steps 500
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch  # noqa: E402

from mjlab.envs import ManagerBasedRlEnv  # noqa: E402

import r1pro_wbc  # noqa: E402,F401
from mjlab.tasks.registry import load_env_cfg  # noqa: E402


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--num-envs", type=int, default=4096)
  ap.add_argument("--steps", type=int, default=500)
  ap.add_argument("--action-std", type=float, default=1.0)
  args = ap.parse_args()

  cfg = load_env_cfg(r1pro_wbc.TASK_HAND_POSE_FIXED_BASE)
  cfg.scene.num_envs = args.num_envs
  t0 = time.time()
  env = ManagerBasedRlEnv(cfg, device="cuda:0")
  print(f"env built in {time.time() - t0:.1f} s")
  obs, _ = env.reset()
  for k, v in obs.items():
    print(f"obs[{k}]: {tuple(v.shape)}")
  na = env.action_manager.total_action_dim
  print(f"action dim {na}, step dt {env.step_dt} s, episode {env.max_episode_length} steps")

  def run(n, std):
    nan = 0
    rew = torch.zeros(args.num_envs, device=env.device)
    sc = torch.zeros(args.num_envs, device=env.device)
    pos_err = []
    for _ in range(n):
      a = std * torch.randn(args.num_envs, na, device=env.device)
      obs, r, term, trunc, extras = env.step(a)
      nan += int(sum(torch.isnan(v).any().item() for v in obs.values()))
      rew += r
      sc += env.reward_manager._step_reward[:, list(env.reward_manager.active_terms).index(
        "self_collision")] != 0
      pos_err.append(env.command_manager.get_term("hand_pose").metrics["hand_pos_error_cm"])
    return nan, rew, sc, torch.stack(pos_err)

  # Warm-up (kernel compilation, CUDA graph capture).
  run(20, args.action_std)
  torch.cuda.synchronize()
  t = time.time()
  nan, rew, sc, pos_err = run(args.steps, args.action_std)
  torch.cuda.synchronize()
  dt = time.time() - t
  sps = args.steps * args.num_envs / dt
  print(f"{args.steps} steps x {args.num_envs} envs in {dt:.2f} s: {sps:,.0f} env steps/s "
        f"= {sps * cfg.decimation:,.0f} physics steps/s")
  print(f"NaN observations: {nan}")
  print(f"mean return over the window: {rew.mean().item():.3f}")
  print(f"fraction of steps with a self-collision (random actions, std {args.action_std}): "
        f"{(sc / args.steps).mean().item():.3f}")
  print(f"hand position error (cm): mean {pos_err.mean().item():.1f}")
  env.close()


if __name__ == "__main__":
  main()
