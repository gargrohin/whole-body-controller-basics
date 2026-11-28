"""Held-out evaluation of a checkpoint on a fixed set of targets that are not in the training bank.

Each environment gets `--targets-per-env` targets in a fixed order from the "eval" bank (built
with a different seed than the training bank, see targets.py), each held for `--hold-s` seconds.
Errors are measured over the last `--window-s` seconds before each target change, when the hand
has had time to settle. No observation noise, no reset noise, deterministic policy (the mean).

Reports, over all (target, hand) pairs: mean / median / 90th percentile of the position error
(cm) and orientation error (deg); the share of control steps with a robot-robot contact above
10 N (whole run) and how many targets saw one; and smoothness: mean squared change of the raw
action per step, mean absolute change of the joint targets per step (rad), the share of steps
where any joint moves faster than its URDF velocity limit, and the mean joint speed during the
settle windows (the hands should be still there; a large value means the body is still moving).

Stage 1 pass mark: mean position error < 3 cm, mean orientation error < 10 deg, no
self-collisions.

usage (from r1pro-wbc/, on a claimed GPU):
  CUDA_VISIBLE_DEVICES=3 mjlab/.venv/bin/python scripts/evaluate.py --checkpoint <model.pt> \
    --out outputs/r1pro_wbc/eval/<name>.json [--task R1Pro-HandPose-FixedBase-Precise]
"""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg  # noqa: E402

import r1pro_wbc  # noqa: E402
import r1pro_wbc.robot  # noqa: E402

PASS_POS_CM, PASS_ORI_DEG = 3.0, 10.0


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--checkpoint", default=None, help="model_*.pt; zero actions if omitted")
  ap.add_argument("--task", default=r1pro_wbc.TASK_HAND_POSE_FIXED_BASE)
  ap.add_argument("--num-envs", type=int, default=500)
  ap.add_argument("--targets-per-env", type=int, default=4)
  ap.add_argument("--hold-s", type=float, default=3.0)
  ap.add_argument("--window-s", type=float, default=1.0)
  ap.add_argument("--seed", type=int, default=0)
  ap.add_argument("--out", required=True)
  args = ap.parse_args()

  cfg = load_env_cfg(args.task, play=True)
  cfg.scene.num_envs = args.num_envs
  cfg.seed = args.seed
  cmd_cfg = cfg.commands["hand_pose"]
  cmd_cfg.bank = "eval"
  cmd_cfg.sequential = True
  cmd_cfg.targets_per_env = args.targets_per_env
  cmd_cfg.resampling_time_range = (args.hold_s, args.hold_s)
  cmd_cfg.debug_vis = False
  env = ManagerBasedRlEnv(cfg, device="cuda:0")
  wrapped = RslRlVecEnvWrapper(env)
  if args.checkpoint:
    runner = MjlabOnPolicyRunner(wrapped, asdict(load_rl_cfg(args.task)), device="cuda:0")
    runner.load(args.checkpoint, load_cfg={"actor": True}, strict=True, map_location="cuda:0")
    policy = runner.get_inference_policy(device="cuda:0")
  else:
    policy = None

  cmd = env.command_manager.get_term("hand_pose")
  act_term = env.action_manager.get_term("joint_pos")
  sc_col = list(env.reward_manager.active_terms).index("self_collision")
  n_env, na = args.num_envs, env.action_manager.total_action_dim
  steps_per_target = round(args.hold_s / env.step_dt)
  window = round(args.window_s / env.step_dt)
  # Per (env, target index): sums of errors over the settle window, per hand.
  pos_sum = torch.zeros(n_env, args.targets_per_env, 2, device=env.device)
  ori_sum = torch.zeros_like(pos_sum)
  count = torch.zeros(n_env, args.targets_per_env, device=env.device)
  # Per (env, target index): any self-collision while this target was active, and in its window.
  sc_any = torch.zeros(n_env, args.targets_per_env, dtype=torch.bool, device=env.device)
  sc_win = torch.zeros_like(sc_any)
  # Joint speeds: URDF velocity limits (rad/s), torso 2.5, arm joints 1-2 7.12, 3-4 8.38, 5-7 10.47.
  vlim = torch.tensor([2.5] * 4 + [7.12, 7.12, 8.38, 8.38, 10.47, 10.47, 10.47] * 2,
                      device=env.device)
  robot = env.scene["robot"]
  jids, _ = robot.find_joints(r1pro_wbc.robot.ACTUATED_JOINTS, preserve_order=True)
  over_steps, win_speed, win_n = 0.0, 0.0, 0
  since = torch.zeros(n_env, dtype=torch.long, device=env.device)
  last_counter = cmd.command_counter.clone()
  sc_steps, da2, dq, n_steps = 0.0, 0.0, 0.0, 0
  prev_a = torch.zeros(n_env, na, device=env.device)
  prev_qt = None

  obs = wrapped.get_observations()
  for _ in range(steps_per_target * args.targets_per_env):
    with torch.no_grad():
      a = policy(obs) if policy else torch.zeros(n_env, na, device=env.device)
    obs, _, _, _ = wrapped.step(a)
    changed = cmd.command_counter != last_counter
    last_counter = cmd.command_counter.clone()
    since = torch.where(changed, torch.zeros_like(since), since + 1)
    # Errors against the target that was active during this step: skip the step on which the
    # target changed (the new target was set after the physics step).
    k = cmd.command_counter - 1
    use = (~changed) & (since >= steps_per_target - window) & (k < args.targets_per_env)
    pe, oe = cmd.errors()
    if use.any():
      e, kk = use.nonzero().flatten(), k[use]
      pos_sum[e, kk] += pe[e]
      ori_sum[e, kk] += oe[e]
      count[e, kk] += 1
    qd = robot.data.joint_vel[:, jids].abs()
    over_steps += (qd > vlim).any(-1).float().mean().item()
    if use.any():
      win_speed += qd[use].mean().item() * int(use.sum())
      win_n += int(use.sum())
    hit = env.reward_manager._step_reward[:, sc_col] != 0
    sc_steps += hit.float().mean().item()
    kc = k.clamp(0, args.targets_per_env - 1)
    rows = torch.arange(n_env, device=env.device)
    sc_any[rows, kc] |= hit & (k < args.targets_per_env)
    sc_win[rows, kc] |= hit & use
    da2 += (a - prev_a).square().sum(-1).mean().item()
    qt = act_term._processed_actions.clone()  # joint targets q* (rad)
    if prev_qt is not None:
      dq += (qt - prev_qt).abs().mean().item()
    prev_a, prev_qt = a.clone(), qt
    n_steps += 1

  ok = count > 0
  pos = (100 * pos_sum / count.clamp(min=1)[..., None])[ok].flatten().cpu().numpy()
  ori = np.degrees((ori_sum / count.clamp(min=1)[..., None])[ok].flatten().cpu().numpy())
  res = dict(
    checkpoint=args.checkpoint,
    task=args.task,
    targets=int(ok.sum().item()),
    hold_s=args.hold_s,
    window_s=args.window_s,
    pos_cm=dict(mean=float(pos.mean()), median=float(np.median(pos)),
                p90=float(np.percentile(pos, 90))),
    ori_deg=dict(mean=float(ori.mean()), median=float(np.median(ori)),
                 p90=float(np.percentile(ori, 90))),
    self_collision_step_fraction=sc_steps / n_steps,
    self_collision_targets=int(sc_any.sum().item()),
    self_collision_targets_in_settle_window=int(sc_win.sum().item()),
    action_change_sq_mean=da2 / n_steps,
    steps_over_urdf_velocity_limit=over_steps / n_steps,
    settled_joint_speed_mean=win_speed / max(win_n, 1),
    joint_target_change_rad_mean=dq / max(n_steps - 1, 1),
  )
  res["passes_stage1"] = bool(res["pos_cm"]["mean"] < PASS_POS_CM
                              and res["ori_deg"]["mean"] < PASS_ORI_DEG
                              and res["self_collision_step_fraction"] == 0.0)
  Path(args.out).parent.mkdir(parents=True, exist_ok=True)
  Path(args.out).write_text(json.dumps(res, indent=2))
  print(json.dumps(res, indent=2), flush=True)
  env.close()


if __name__ == "__main__":
  main()
