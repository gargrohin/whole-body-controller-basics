"""Record a headless video of one environment: the default pose (zero actions) or a trained
policy. Runs the env on the GPU, saves the joint trajectory and targets (<out>.npz), then
renders them with scripts/render_trajectory.py in a separate process (EGL rendering inside
the MuJoCo Warp process aborted on this machine). Target frames are drawn as axes.

usage (from r1pro-wbc/, on a claimed GPU):
  MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=3 mjlab/.venv/bin/python scripts/record_video.py \
    --out outputs/r1pro_wbc/videos/default_pose.mp4 --seconds 8
  ... --checkpoint logs/rsl_rl/r1pro_hand_pose_fixed_base/<run>/model_300.pt --out ...
"""

import argparse
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import subprocess  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg  # noqa: E402

import r1pro_wbc  # noqa: E402
import r1pro_wbc.robot  # noqa: E402


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--checkpoint", default=None, help="model_*.pt; zero actions if omitted")
  ap.add_argument("--out", required=True)
  ap.add_argument("--seconds", type=float, default=10.0)
  ap.add_argument("--seed", type=int, default=0)
  ap.add_argument("--task", default=r1pro_wbc.TASK_HAND_POSE_FIXED_BASE)
  ap.add_argument("--hold-s", type=float, default=None,
                  help="hold each target this long (default: the task's 2.5-4 s)")
  ap.add_argument("--eval-targets", action="store_true", help="use the held-out target bank")
  ap.add_argument("--far", default=None, choices=["near", "far"],
                  help="Stage 2: only near or only far targets")
  ap.add_argument("--move", action="store_true",
                  help="moving targets (min-jerk paths between held-out poses, as in evaluate.py)")
  args = ap.parse_args()

  task = args.task
  cfg = load_env_cfg(task, play=True)
  if args.eval_targets:
    cfg.commands["hand_pose"].bank = "eval"
  if args.hold_s:
    cfg.commands["hand_pose"].resampling_time_range = (args.hold_s, args.hold_s)
  if args.far is not None:
    cfg.commands["hand_pose"].far_fraction = 1.0 if args.far == "far" else 0.0
  if args.move:
    c = cfg.commands["hand_pose"]
    c.bank, c.sequential, c.mode = "eval", True, "trajectory"
    c.targets_per_env, c.resampling_time_range = 100, (1e9, 1e9)
  cfg.scene.num_envs = 1
  cfg.seed = args.seed
  env = ManagerBasedRlEnv(cfg, device="cuda:0")
  wrapped = RslRlVecEnvWrapper(env)

  if args.checkpoint:
    runner = MjlabOnPolicyRunner(wrapped, asdict(load_rl_cfg(task)), device="cuda:0")
    runner.load(args.checkpoint, load_cfg={"actor": True}, strict=True, map_location="cuda:0")
    policy = runner.get_inference_policy(device="cuda:0")
  else:
    policy = None

  obs = wrapped.get_observations()
  cmd = env.command_manager.get_term("hand_pose")
  robot = env.scene["robot"]
  jids, _ = robot.find_joints(r1pro_wbc.robot.ACTUATED_JOINTS, preserve_order=True)
  qs, tp, tq, errs, base = [], [], [], [], []
  mobile_base = "base_twist" in env.action_manager.active_terms
  if mobile_base:
    bids, _ = robot.find_joints(("base_x", "base_y", "base_yaw"), preserve_order=True)
  for _ in range(int(args.seconds / env.step_dt)):
    with torch.no_grad():
      act = policy(obs) if policy else torch.zeros(1, env.action_manager.total_action_dim,
                                                   device="cuda:0")
    obs, _, _, _ = wrapped.step(act)
    qs.append(robot.data.joint_pos[0, jids].cpu().numpy())
    if mobile_base:
      base.append(robot.data.joint_pos[0, bids].cpu().numpy())
    tp.append(cmd.ref_pos_b[0].cpu().numpy())
    tq.append(cmd.ref_quat_b[0].cpu().numpy())
    errs.append(cmd.metrics["hand_pos_error_cm"].item())
  out = Path(args.out)
  out.parent.mkdir(parents=True, exist_ok=True)
  traj = out.with_suffix(".npz")
  extra = {"base_pos": np.array(base)} if mobile_base else {}
  # Stage 2 stores targets in the world frame (env origin = world origin with one env).
  np.savez(traj, joint_pos=np.array(qs), target_pos=np.array(tp), target_quat=np.array(tq),
           hand_pos_error_cm=np.array(errs), fps=round(1 / env.step_dt), **extra)
  e = np.array(errs)
  print(f"saved {traj}; hand position error: mean {e.mean():.1f} cm, "
        f"median {np.median(e):.1f} cm, min {e.min():.1f} cm", flush=True)
  env.close()
  render = Path(__file__).resolve().parent / "render_trajectory.py"
  subprocess.run([sys.executable, str(render), str(traj), str(out)], check=True)


if __name__ == "__main__":
  main()
