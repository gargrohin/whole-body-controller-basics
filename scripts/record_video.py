"""Record a headless video of one environment: the default pose (zero actions) or a trained
policy. Target frames are drawn as axes (red x, green y, blue z) at each commanded hand pose.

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

import mediapy  # noqa: E402
import torch  # noqa: E402

from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg  # noqa: E402

import r1pro_wbc  # noqa: E402


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--checkpoint", default=None, help="model_*.pt; zero actions if omitted")
  ap.add_argument("--out", required=True)
  ap.add_argument("--seconds", type=float, default=10.0)
  ap.add_argument("--seed", type=int, default=0)
  args = ap.parse_args()

  task = r1pro_wbc.TASK_HAND_POSE_FIXED_BASE
  cfg = load_env_cfg(task, play=True)
  cfg.scene.num_envs = 1
  cfg.seed = args.seed
  cfg.viewer.width, cfg.viewer.height = 640, 480
  env = ManagerBasedRlEnv(cfg, device="cuda:0", render_mode="rgb_array")
  wrapped = RslRlVecEnvWrapper(env)

  if args.checkpoint:
    runner = MjlabOnPolicyRunner(wrapped, asdict(load_rl_cfg(task)), device="cuda:0")
    runner.load(args.checkpoint, load_cfg={"actor": True}, strict=True, map_location="cuda:0")
    policy = runner.get_inference_policy(device="cuda:0")
  else:
    policy = None

  obs = wrapped.get_observations()
  cmd = env.command_manager.get_term("hand_pose")
  frames, errs = [], []
  for _ in range(int(args.seconds / env.step_dt)):
    with torch.no_grad():
      act = policy(obs) if policy else torch.zeros(1, env.action_manager.total_action_dim,
                                                   device="cuda:0")
    obs, _, _, _ = wrapped.step(act)
    frames.append(env.render())
    errs.append(cmd.metrics["hand_pos_error_cm"].item())
  Path(args.out).parent.mkdir(parents=True, exist_ok=True)
  mediapy.write_video(args.out, frames, fps=round(1 / env.step_dt))
  print(f"wrote {args.out} ({len(frames)} frames); hand position error: "
        f"mean {sum(errs) / len(errs):.1f} cm, last 1 s {sum(errs[-100:]) / 100:.1f} cm")
  env.close()


if __name__ == "__main__":
  main()
