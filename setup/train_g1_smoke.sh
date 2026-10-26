#!/usr/bin/env bash
# Train mjlab's G1 velocity example to check the RL stack end to end.
# usage: GPU=1 setup/train_g1_smoke.sh [iterations, default 1500]
# --no-sync: a plain `uv run` re-syncs without the cu130 extra and swaps out CUDA torch.
set -euo pipefail
cd "$(dirname "$0")/../mjlab"
ITERS="${1:-1500}"

CUDA_VISIBLE_DEVICES="${GPU:-1}" MUJOCO_GL=egl uv run --no-sync train \
  Mjlab-Velocity-Flat-Unitree-G1 \
  --env.scene.num-envs 4096 \
  --agent.max-iterations "$ITERS" \
  --agent.logger tensorboard \
  --agent.run-name "smoke_g1_$ITERS" \
  --video False
