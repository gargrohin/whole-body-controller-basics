"""R1 Pro whole-body controller: robot model, tasks and MDP terms for mjlab.

Importing this package registers the tasks with mjlab's registry.
"""

from mjlab.tasks.registry import register_mjlab_task

from r1pro_wbc.env_cfg import r1pro_hand_pose_env_cfg
from r1pro_wbc.rl_cfg import r1pro_hand_pose_ppo_cfg

TASK_HAND_POSE_FIXED_BASE = "R1Pro-HandPose-FixedBase"
TASK_HAND_POSE_FIXED_BASE_PRECISE = "R1Pro-HandPose-FixedBase-Precise"

register_mjlab_task(
  task_id=TASK_HAND_POSE_FIXED_BASE,
  env_cfg=r1pro_hand_pose_env_cfg(),
  play_env_cfg=r1pro_hand_pose_env_cfg(play=True),
  rl_cfg=r1pro_hand_pose_ppo_cfg(),
)

register_mjlab_task(
  task_id=TASK_HAND_POSE_FIXED_BASE_PRECISE,
  env_cfg=r1pro_hand_pose_env_cfg(precise=True),
  play_env_cfg=r1pro_hand_pose_env_cfg(play=True, precise=True),
  rl_cfg=r1pro_hand_pose_ppo_cfg(),
)
