"""PPO config: mjlab's G1 tracking settings (THEORY.md 4.7), logging to wandb project r1pro-wbc."""

from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


def r1pro_hand_pose_ppo_cfg(
  min_std: float | None = None, gamma: float = 0.99
) -> RslRlOnPolicyRunnerCfg:
  """min_std: floor on the actor's action noise (round 4, run J). gamma: discount (Stage 2
  round 2, run R: 0.995)."""
  dist = {"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "scalar"}
  if min_std is not None:
    dist["std_range"] = (min_std, 1e6)
  return RslRlOnPolicyRunnerCfg(
    actor=RslRlModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=True,
      distribution_cfg=dist,
    ),
    critic=RslRlModelCfg(hidden_dims=(512, 256, 128), activation="elu", obs_normalization=True),
    algorithm=RslRlPpoAlgorithmCfg(
      value_loss_coef=1.0,
      use_clipped_value_loss=True,
      clip_param=0.2,
      entropy_coef=0.005,
      num_learning_epochs=5,
      num_mini_batches=4,
      learning_rate=1.0e-3,
      schedule="adaptive",
      gamma=gamma,
      lam=0.95,
      desired_kl=0.01,
      max_grad_norm=1.0,
    ),
    experiment_name="r1pro_hand_pose_fixed_base",
    logger="wandb",
    wandb_project="r1pro-wbc",
    save_interval=250,
    num_steps_per_env=24,
    max_iterations=10_000,
  )
