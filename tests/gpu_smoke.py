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
import r1pro_wbc.robot  # noqa: E402
from r1pro_wbc import targets  # noqa: E402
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

  # Frame check: put every robot at a bank configuration and command that bank target. The
  # hand error must then be ~0, which checks joint order, the base frame and the site.
  cmd = env.command_manager.get_term("hand_pose")
  robot = env.scene["robot"]
  bank = targets.load_bank()
  idx = torch.arange(args.num_envs) % len(bank["joint_pos"])
  jids, _ = robot.find_joints(r1pro_wbc.robot.ACTUATED_JOINTS, preserve_order=True)
  q = torch.zeros(args.num_envs, len(robot.joint_names), device=env.device)
  q[:, jids] = torch.tensor(bank["joint_pos"][idx], device=env.device)
  robot.write_joint_state_to_sim(q, torch.zeros_like(q))
  env.sim.forward()
  cmd.ref_pos_b[:] = torch.tensor(bank["pos"][idx], device=env.device)
  cmd.ref_quat_b[:] = torch.tensor(bank["quat"][idx], device=env.device)
  pe, oe = cmd.errors()
  print(f"frame check: robot at bank config, target = its FK: max error {pe.max().item() * 1000:.3f} mm, "
        f"{torch.rad2deg(oe.max()).item():.4f} deg")
  obs, _ = env.reset()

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
