"""R1 Pro whole-body controller: robot model, tasks and MDP terms for mjlab.

Importing this package registers the tasks with mjlab's registry.
"""

from mjlab.tasks.registry import register_mjlab_task

from r1pro_wbc.env_cfg import r1pro_hand_pose_env_cfg, r1pro_mobile_env_cfg
from r1pro_wbc.rl_cfg import r1pro_hand_pose_ppo_cfg

TASK_HAND_POSE_FIXED_BASE = "R1Pro-HandPose-FixedBase"
TASK_HAND_POSE_FIXED_BASE_PRECISE = "R1Pro-HandPose-FixedBase-Precise"
# Round 3 (runs E, F, G): precise kernels + joint-speed/torso regularizers + stronger
# self-collision penalty; E adds the reference filter, F also ends episodes on self-contact,
# G has no filter.
ROUND3_TASKS = {
  "R1Pro-HandPose-FixedBase-R3": dict(ref_filter=True),
  "R1Pro-HandPose-FixedBase-R3-CollisionEnd": dict(ref_filter=True, collision_termination=True),
  "R1Pro-HandPose-FixedBase-R3-NoFilter": dict(ref_filter=False),
}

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

for _task, _kw in ROUND3_TASKS.items():
  register_mjlab_task(
    task_id=_task,
    env_cfg=r1pro_hand_pose_env_cfg(precise=True, round3=True, **_kw),
    play_env_cfg=r1pro_hand_pose_env_cfg(play=True, precise=True, round3=True, **_kw),
    rl_cfg=r1pro_hand_pose_ppo_cfg(),
  )

# Round 4 (runs H, I, J): F's settings (filter, speed/torso terms, -50 self-collision penalty
# and episode end on contact) plus a 0.3 s gentle start after reset. H: warm start from round-2
# D (scripts/warm_start.py). I: speed/velocity penalties ramped in. J: action noise floor 0.2.
_R4 = dict(ref_filter=True, collision_termination=True, start_ramp_s=0.3)
ROUND4_TASKS = {
  "R1Pro-HandPose-FixedBase-R4": (dict(_R4), None),
  "R1Pro-HandPose-FixedBase-R4-Curriculum": (dict(_R4, penalty_curriculum=True), None),
  "R1Pro-HandPose-FixedBase-R4-StdFloor": (dict(_R4), 0.2),
}
for _task, (_kw, _min_std) in ROUND4_TASKS.items():
  register_mjlab_task(
    task_id=_task,
    env_cfg=r1pro_hand_pose_env_cfg(precise=True, round3=True, **_kw),
    play_env_cfg=r1pro_hand_pose_env_cfg(play=True, precise=True, round3=True, **_kw),
    rl_cfg=r1pro_hand_pose_ppo_cfg(min_std=_min_std),
  )

# Round 5 (closing Stage 1): run I's task plus the S-shaped 1 s start ramp, the joint-target
# rate limit and collision shapes grown by 1.5 cm in training; fine-tuned from I's final
# checkpoint. "-Eval": the same with the real collision shapes, for evaluation.
register_mjlab_task(
  task_id="R1Pro-HandPose-FixedBase-R5",
  env_cfg=r1pro_hand_pose_env_cfg(
    precise=True, round3=True, ref_filter=True, collision_termination=True,
    penalty_curriculum=True, round5=True),
  play_env_cfg=r1pro_hand_pose_env_cfg(
    play=True, precise=True, round3=True, ref_filter=True, collision_termination=True,
    penalty_curriculum=True, round5=True),
  rl_cfg=r1pro_hand_pose_ppo_cfg(),
)
register_mjlab_task(
  task_id="R1Pro-HandPose-FixedBase-R5-Eval",
  env_cfg=r1pro_hand_pose_env_cfg(
    precise=True, round3=True, ref_filter=True, collision_termination=True,
    penalty_curriculum=True, round5=True, real_collision_shapes=True),
  play_env_cfg=r1pro_hand_pose_env_cfg(
    play=True, precise=True, round3=True, ref_filter=True, collision_termination=True,
    penalty_curriculum=True, round5=True, real_collision_shapes=True),
  rl_cfg=r1pro_hand_pose_ppo_cfg(),
)

# Stage 2 (moving base, hand targets only). "-LowBasePenalty": base speed penalty 4x smaller.
# "-Eval" variants: real collision shapes.
MOBILE_TASKS = {
  "R1Pro-HandPose-MobileBase": dict(),
  "R1Pro-HandPose-MobileBase-LowBasePenalty": dict(base_lin_vel_weight=-0.25),
}
for _task, _kw in MOBILE_TASKS.items():
  for _suffix, _real in (("", False), ("-Eval", True)):
    register_mjlab_task(
      task_id=_task + _suffix,
      env_cfg=r1pro_mobile_env_cfg(real_collision_shapes=_real, **_kw),
      play_env_cfg=r1pro_mobile_env_cfg(play=True, real_collision_shapes=_real, **_kw),
      rl_cfg=r1pro_hand_pose_ppo_cfg(),
    )

# Stage 2 round 2: stop the base drifting on near targets. P: L1 base-speed penalty. Q: penalty
# on base motion while the targets need no driving (flag to the critic only). R: P + gamma 0.995.
MOBILE_ROUND2_TASKS = {
  "R1Pro-HandPose-MobileBase-L1": (dict(base_l1=True), 0.99),
  "R1Pro-HandPose-MobileBase-NearPenalty": (dict(near_penalty=True), 0.99),
  "R1Pro-HandPose-MobileBase-L1-Gamma995": (dict(base_l1=True), 0.995),
}
for _task, (_kw, _gamma) in MOBILE_ROUND2_TASKS.items():
  for _suffix, _real in (("", False), ("-Eval", True)):
    register_mjlab_task(
      task_id=_task + _suffix,
      env_cfg=r1pro_mobile_env_cfg(real_collision_shapes=_real, **_kw),
      play_env_cfg=r1pro_mobile_env_cfg(play=True, real_collision_shapes=_real, **_kw),
      rl_cfg=r1pro_hand_pose_ppo_cfg(gamma=_gamma),
    )

# Stage 2 round 3: Q's setup plus a dead band on the base twist (part of the base model, so in
# training and evaluation tasks). S: 0.05 m/s, 0.1 rad/s. T: 0.08 m/s, 0.15 rad/s.
from r1pro_wbc import mobile as _mobile  # noqa: E402

MOBILE_ROUND3_TASKS = {
  "R1Pro-HandPose-MobileBase-NearPenalty-Deadband": _mobile.BASE_DEADBAND,
  "R1Pro-HandPose-MobileBase-NearPenalty-WideDeadband": _mobile.BASE_DEADBAND_WIDE,
}
for _task, _band in MOBILE_ROUND3_TASKS.items():
  for _suffix, _real in (("", False), ("-Eval", True)):
    register_mjlab_task(
      task_id=_task + _suffix,
      env_cfg=r1pro_mobile_env_cfg(real_collision_shapes=_real, near_penalty=True,
                                   base_deadband=_band),
      play_env_cfg=r1pro_mobile_env_cfg(play=True, real_collision_shapes=_real,
                                        near_penalty=True, base_deadband=_band),
      rl_cfg=r1pro_hand_pose_ppo_cfg(),
    )
