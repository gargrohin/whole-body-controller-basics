"""Held-out evaluation of a checkpoint on targets that are not in the training bank.

Two tests, both on the "eval" bank (built with a different seed than the training bank, see
targets.py), deterministic policy (the mean), no observation noise, no reset noise:

1. hold: each environment gets `--targets-per-env` targets in a fixed order, each held for
   `--hold-s` seconds (the target jumps). Errors are averaged over the last `--window-s`
   seconds before each change, when the hand has had time to settle (and, with the reference
   filter, the reference has converged to the target).
2. move: each environment holds bank pose 0 for 2 s, then follows `--move-segments` smooth
   minimum-jerk paths from one bank pose to the next. Duration: long enough for a peak hand
   speed of 0.5 m/s and a peak rotation speed of 1 rad/s (1.875 x distance / peak speed),
   clipped to 1-3 s; long moves clipped at 3 s go faster (up to ~0.6 m/s, ~2 rad/s). Errors are measured at every
   control step while moving.

Errors are reported against the reference the policy tracks ("ref") and against the raw target
("target"); without the filter they are the same. For each test: mean / median / 90th
percentile of position error (cm) and orientation error (deg); robot-robot contacts above 10 N
(share of control steps, and in the hold test how many targets saw one, and how many inside the
settle window); share of control steps with any joint faster than its URDF velocity limit;
action smoothness (mean squared change of the raw action per step, mean absolute change of the
joint targets per step); in the hold test, the mean joint speed (all joints and torso only)
during the settle windows, where the body should be still.

Stage 1 pass mark (round 4): in both tests, mean error to the target < 3 cm and < 10 deg, no
self-collisions and no steps above the URDF speed limits (plus smooth motion in the video).

usage (from r1pro-wbc/, on a claimed GPU):
  CUDA_VISIBLE_DEVICES=3 mjlab/.venv/bin/python scripts/evaluate.py --task <task> \
    --checkpoint <model.pt> --out outputs/r1pro_wbc/eval/<name>.json [--tests hold,move]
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


def stats(x: np.ndarray) -> dict:
  return dict(mean=float(x.mean()), median=float(np.median(x)), p90=float(np.percentile(x, 90)))


def make_env(args, test: str):
  cfg = load_env_cfg(args.task, play=True)
  cfg.scene.num_envs = args.num_envs
  cfg.seed = args.seed
  c = cfg.commands["hand_pose"]
  c.bank, c.sequential, c.debug_vis = "eval", True, False
  if args.far is not None:
    c.far_fraction = 1.0 if args.far == "far" else 0.0
  if test == "hold":
    c.targets_per_env = args.targets_per_env
    c.resampling_time_range = (args.hold_s, args.hold_s)
  else:
    c.mode = "trajectory"
    c.targets_per_env = args.move_segments + 1
    c.resampling_time_range = (1e9, 1e9)
  env = ManagerBasedRlEnv(cfg, device="cuda:0")
  wrapped = RslRlVecEnvWrapper(env)
  if args.checkpoint:
    runner = MjlabOnPolicyRunner(wrapped, asdict(load_rl_cfg(args.task)), device="cuda:0")
    runner.load(args.checkpoint, load_cfg={"actor": True}, strict=True, map_location="cuda:0")
    policy = runner.get_inference_policy(device="cuda:0")
  else:
    policy = None
  return env, wrapped, policy


def run_test(args, test: str) -> dict:
  env, wrapped, policy = make_env(args, test)
  cmd = env.command_manager.get_term("hand_pose")
  act_term = env.action_manager.get_term("joint_pos")
  sc_col = list(env.reward_manager.active_terms).index("self_collision")
  robot = env.scene["robot"]
  jids, _ = robot.find_joints(r1pro_wbc.robot.ACTUATED_JOINTS, preserve_order=True)
  vlim = torch.tensor([r1pro_wbc.robot.VELOCITY_LIMIT[j]
                       for j in r1pro_wbc.robot.ACTUATED_JOINTS], device=env.device)
  n_env, na, dev = args.num_envs, env.action_manager.total_action_dim, env.device
  rows = torch.arange(n_env, device=dev)
  K = args.targets_per_env
  if test == "hold":
    n_steps_total = round(args.hold_s / env.step_dt) * K
  else:
    n_steps_total = round((2.0 + 3.0 * args.move_segments) / env.step_dt)
  steps_per_target = round(args.hold_s / env.step_dt)
  window = round(args.window_s / env.step_dt)

  # Hold test: per (env, target, hand) sums over the settle window.
  acc = {k: torch.zeros(n_env, K, 2, device=dev) for k in ("p", "o", "pt", "ot")}
  count = torch.zeros(n_env, K, device=dev)
  sc_any = torch.zeros(n_env, K, dtype=torch.bool, device=dev)
  sc_win = torch.zeros_like(sc_any)
  # Move test: per-step samples while moving.
  move = {k: [] for k in ("p", "o", "pt", "ot")}
  since = torch.zeros(n_env, dtype=torch.long, device=dev)
  last_counter = cmd.command_counter.clone()
  # Stage 2: base path length per target (m) and time to reach each target (s).
  mobile_base = "base_twist" in env.action_manager.active_terms
  base_path = torch.zeros(n_env, K, device=dev)
  reach_t = torch.full((n_env, K), float("nan"), device=dev)
  over_joint = torch.zeros(len(jids), device=dev)  # over-limit steps per joint
  over_with_contact = 0.0  # over-limit env-steps that also have a self-contact
  over_after_reset = 0.0  # over-limit env-steps within 0.5 s of an episode start
  sums = dict(sc=0.0, over=0.0, da2=0.0, dq=0.0, n=0, speed=0.0, tspeed=0.0, n_win=0,
              n_meas=0, sc_meas=0.0, over_meas=0.0)
  prev_a = torch.zeros(n_env, na, device=dev)
  prev_qt, prev_tp, peak_target_speed = None, None, 0.0

  obs = wrapped.get_observations()
  for _ in range(n_steps_total):
    with torch.no_grad():
      a = policy(obs) if policy else torch.zeros(n_env, na, device=dev)
    obs, _, _, _ = wrapped.step(a)
    pe, oe = cmd.errors()
    pte, ote = cmd.errors(to_target=True)
    qd = robot.data.joint_vel[:, jids].abs()
    over = (qd > vlim).any(-1)
    hit = env.reward_manager._step_reward[:, sc_col] != 0
    over_joint += (qd > vlim).float().sum(0)
    over_with_contact += (over & hit).float().sum().item()
    over_after_reset += (over & (env.episode_length_buf < round(0.5 / env.step_dt))).float().sum().item()
    if test == "hold":
      changed = cmd.command_counter != last_counter
      last_counter = cmd.command_counter.clone()
      since = torch.where(changed, torch.zeros_like(since), since + 1)
      # The new target is set after the physics step: skip the step on which it changed.
      k = cmd.command_counter - 1
      use = (~changed) & (since >= steps_per_target - window) & (k < K)
      meas = k < K
      if use.any():
        e, kk = use.nonzero().flatten(), k[use]
        for key, val in (("p", pe), ("o", oe), ("pt", pte), ("ot", ote)):
          acc[key][e, kk] += val[e]
        count[e, kk] += 1
        sums["speed"] += qd[use].mean().item() * int(use.sum())
        sums["tspeed"] += qd[use][:, :4].mean().item() * int(use.sum())
        sums["n_win"] += int(use.sum())
      kc = k.clamp(0, K - 1)
      if mobile_base:
        from r1pro_wbc import mobile

        base_path[rows, kc] += mobile.base_speed(env) * env.step_dt * meas
      reached = (pte.max(-1).values < PASS_POS_CM / 100) & (ote.max(-1).values
                                                            < np.radians(PASS_ORI_DEG))
      new = reached & meas & (~changed) & torch.isnan(reach_t[rows, kc])
      reach_t[rows[new], kc[new]] = since[new].float() * env.step_dt
      sc_any[rows, kc] |= hit & meas
      sc_win[rows, kc] |= hit & use
    else:
      meas = cmd.moving & (cmd.seg_k <= args.move_segments)
      if meas.any():
        for key, val in (("p", pe), ("o", oe), ("pt", pte), ("ot", ote)):
          move[key].append(val[meas].flatten().cpu())
      if prev_tp is not None:
        v = torch.norm(cmd.target_pos_b - prev_tp, dim=-1) / env.step_dt
        peak_target_speed = max(peak_target_speed, float(v[meas].max()) if meas.any() else 0.0)
      prev_tp = cmd.target_pos_b.clone()
    sums["sc"] += hit.float().mean().item()
    sums["over"] += over.float().mean().item()
    sums["sc_meas"] += (hit & meas).float().sum().item()
    sums["over_meas"] += (over & meas).float().sum().item()
    sums["n_meas"] += int(meas.sum())
    sums["da2"] += (a - prev_a).square().sum(-1).mean().item()
    qt = act_term._processed_actions.clone()  # joint targets q* (rad)
    if prev_qt is not None:
      sums["dq"] += (qt - prev_qt).abs().mean().item()
    prev_a, prev_qt = a.clone(), qt
    sums["n"] += 1

  n = sums["n"]
  res: dict = dict(
    self_collision_step_fraction=sums["sc"] / n,
    steps_over_urdf_velocity_limit=sums["over"] / n,
    action_change_sq_mean=sums["da2"] / n,
    joint_target_change_rad_mean=sums["dq"] / max(n - 1, 1),
    measured_steps=sums["n_meas"],
    self_collision_measured_step_fraction=sums["sc_meas"] / max(sums["n_meas"], 1),
    over_limit_measured_step_fraction=sums["over_meas"] / max(sums["n_meas"], 1),
    over_limit_env_steps=int(sums["over"] * n_env),
    over_limit_env_steps_with_contact=int(over_with_contact),
    over_limit_env_steps_within_0p5s_of_reset=int(over_after_reset),
    over_limit_steps_per_joint={j: int(v) for j, v in zip(r1pro_wbc.robot.ACTUATED_JOINTS,
                                                          over_joint.tolist()) if v > 0},
  )
  if test == "hold":
    ok = count > 0
    mean = {k: (v / count.clamp(min=1)[..., None])[ok].flatten().cpu().numpy()
            for k, v in acc.items()}
    res.update(
      targets=int(ok.sum().item()), hold_s=args.hold_s, window_s=args.window_s,
      pos_cm=stats(100 * mean["p"]), ori_deg=stats(np.degrees(mean["o"])),
      pos_cm_to_target=stats(100 * mean["pt"]), ori_deg_to_target=stats(np.degrees(mean["ot"])),
      self_collision_targets=int(sc_any.sum().item()),
      self_collision_targets_in_settle_window=int(sc_win.sum().item()),
      settled_joint_speed_mean=sums["speed"] / max(sums["n_win"], 1),
      settled_torso_speed_mean=sums["tspeed"] / max(sums["n_win"], 1),
    )
    rt = reach_t[ok].cpu().numpy()
    got = ~np.isnan(rt)
    res["reached_fraction"] = float(got.mean())
    res["time_to_reach_s"] = stats(rt[got]) if got.any() else None
    if mobile_base:
      res["base_path_per_target_m"] = stats(base_path[ok].cpu().numpy())
  else:
    cat = {k: torch.cat(v).numpy() for k, v in move.items()}
    res.update(
      segments_per_env=args.move_segments, peak_target_speed_m_s=peak_target_speed,
      pos_cm=stats(100 * cat["p"]), ori_deg=stats(np.degrees(cat["o"])),
      pos_cm_to_target=stats(100 * cat["pt"]), ori_deg_to_target=stats(np.degrees(cat["ot"])),
    )
  env.close()
  return res


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--checkpoint", default=None, help="model_*.pt; zero actions if omitted")
  ap.add_argument("--task", default=r1pro_wbc.TASK_HAND_POSE_FIXED_BASE)
  ap.add_argument("--tests", default="hold,move")
  ap.add_argument("--num-envs", type=int, default=500)
  ap.add_argument("--targets-per-env", type=int, default=4)
  ap.add_argument("--hold-s", type=float, default=3.0)
  ap.add_argument("--window-s", type=float, default=1.0)
  ap.add_argument("--move-segments", type=int, default=4)
  ap.add_argument("--seed", type=int, default=0)
  ap.add_argument("--far", default=None, choices=["near", "far"],
                  help="Stage 2: only targets that need no driving (near) or that do (far)")
  ap.add_argument("--out", required=True)
  args = ap.parse_args()

  res: dict = dict(checkpoint=args.checkpoint, task=args.task)
  for test in args.tests.split(","):
    res[test] = run_test(args, test)
    print(test, json.dumps(res[test], indent=2), flush=True)
  # Pass mark: in every test run, mean error to the target < 3 cm and < 10 deg, no self-collision
  # steps, no steps above the URDF speed limits.
  tests = [t for t in ("hold", "move") if t in res]
  res["passes_stage1"] = bool(tests) and all(
    res[t]["pos_cm_to_target"]["mean"] < PASS_POS_CM
    and res[t]["ori_deg_to_target"]["mean"] < PASS_ORI_DEG
    and res[t]["self_collision_step_fraction"] == 0.0
    and res[t]["steps_over_urdf_velocity_limit"] == 0.0
    for t in tests
  )
  Path(args.out).parent.mkdir(parents=True, exist_ok=True)
  Path(args.out).write_text(json.dumps(res, indent=2))
  print("passes_stage1:", res.get("passes_stage1"), flush=True)


if __name__ == "__main__":
  main()
