"""Run mjlab's train script with our tasks registered.

mjlab finds external tasks through the "mjlab.tasks" entry point of an installed package. To
avoid installing anything into mjlab's environment, this launcher imports r1pro_wbc (which
registers the tasks) and then calls mjlab's own train entry point.

usage (from r1pro-wbc/):
  CUDA_VISIBLE_DEVICES=3 mjlab/.venv/bin/python scripts/train.py R1Pro-HandPose-FixedBase \
    --env.scene.num-envs 4096 --agent.max-iterations 300 --agent.run-name smoke
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import r1pro_wbc  # noqa: E402,F401  (registers the tasks)
from mjlab.scripts.train import main  # noqa: E402

if __name__ == "__main__":
  main()
