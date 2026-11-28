"""Make a warm-start checkpoint for the round-4 tasks from a round-2/3 checkpoint without the
reference-velocity observation (run H starts from round-2 D's final checkpoint).

The round-4 policy sees 12 more inputs than round-2 D: the reference velocity (linear and
angular, both hands), placed right after the last action. In the critic they come before the
torque fractions. This script:
- inserts 12 zero columns into the first layer of actor and critic at that position, so the
  network computes exactly what D computed, whatever the new inputs are;
- gives the observation normalizer of the new inputs a mean and variance measured in the
  round-4 environment (zero actions, 1024 envs, 12 s). The normalizer's sample count is D's
  (billions of samples), so its statistics then barely move during fine-tuning: the old inputs
  keep D's scaling, and the new ones start with a sensible one;
- pads the Adam optimizer moments of those first layers with zeros (fresh moments for the new
  weights) and keeps the rest of D's optimizer state, including the adapted learning rate;
- resets the iteration counter to 0.

usage (from r1pro-wbc/, on a claimed GPU):
  CUDA_VISIBLE_DEVICES=0 mjlab/.venv/bin/python scripts/warm_start.py <source model.pt> \
    logs/rsl_rl/r1pro_hand_pose_fixed_base/warmstart_from_r2D/model_0.pt
then train with --agent.resume True --agent.load-run warmstart_from_r2D
  --agent.load-checkpoint model_0.pt
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch  # noqa: E402

from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.tasks.registry import load_env_cfg  # noqa: E402

import r1pro_wbc  # noqa: E402,F401

TASK = "R1Pro-HandPose-FixedBase-R4"
N_NEW = 12
ACTOR_AT = 90  # command 18 + hand pose 18 + joint pos 18 + joint vel 18 + last action 18
CRITIC_AT = 90  # same, then the new inputs, then the 18 torque fractions


def ref_vel_stats() -> tuple[torch.Tensor, torch.Tensor]:
  cfg = load_env_cfg(TASK)
  cfg.scene.num_envs = 1024
  env = ManagerBasedRlEnv(cfg, device="cuda:0")
  env.reset()
  cmd = env.command_manager.get_term("hand_pose")
  xs = []
  for _ in range(1200):
    env.step(torch.zeros(1024, env.action_manager.total_action_dim, device=env.device))
    xs.append(cmd.ref_velocity_obs().clone())
  x = torch.cat(xs).cpu()
  env.close()
  return x.mean(0), x.var(0)


def insert_cols(t: torch.Tensor, at: int, values: torch.Tensor) -> torch.Tensor:
  return torch.cat([t[..., :at], values.to(t.dtype), t[..., at:]], dim=-1)


def main():
  src, dst = sys.argv[1], Path(sys.argv[2])
  mean, var = ref_vel_stats()
  print("reference velocity, mean:", mean.numpy().round(3), "\nvariance:", var.numpy().round(3))
  ck = torch.load(src, map_location="cpu", weights_only=False)
  old_shapes = {}
  for key, at in (("actor_state_dict", ACTOR_AT), ("critic_state_dict", CRITIC_AT)):
    sd = ck[key]
    w = sd["mlp.0.weight"]
    old_shapes[tuple(w.shape)] = at
    sd["mlp.0.weight"] = insert_cols(w, at, torch.zeros(w.shape[0], N_NEW))
    sd["obs_normalizer._mean"] = insert_cols(sd["obs_normalizer._mean"], at, mean[None])
    sd["obs_normalizer._var"] = insert_cols(sd["obs_normalizer._var"], at, var[None])
    sd["obs_normalizer._std"] = insert_cols(sd["obs_normalizer._std"], at, var.sqrt()[None])
  padded = 0
  for state in ck["optimizer_state_dict"]["state"].values():
    for name in ("exp_avg", "exp_avg_sq"):
      t = state.get(name)
      if t is not None and tuple(t.shape) in old_shapes:
        at = old_shapes[tuple(t.shape)]
        state[name] = insert_cols(t, at, torch.zeros(t.shape[0], N_NEW))
        padded += 1
  assert padded == 4, f"expected to pad 4 optimizer moments, padded {padded}"
  ck["iter"] = 0
  ck["infos"] = {"env_state": {"common_step_counter": 0}, "warm_start_from": src}
  dst.parent.mkdir(parents=True, exist_ok=True)
  torch.save(ck, dst)
  print(f"wrote {dst}")


if __name__ == "__main__":
  main()
