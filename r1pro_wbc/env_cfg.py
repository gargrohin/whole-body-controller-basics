"""Environment config: R1 Pro, fixed base, track target poses of both grippers.

Physics 200 Hz (dt 0.005 s), policy 100 Hz (decimation 2), like the Taku controller.
"""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.tasks.manipulation import mdp as manipulation_mdp
from mjlab.tasks.velocity import mdp as velocity_mdp
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab.viewer import ViewerConfig

from r1pro_wbc import mdp, robot
from r1pro_wbc.actions import RampedJointPositionActionCfg
from r1pro_wbc.hand_pose_command import HandPoseCommandCfg

PHYSICS_DT = 0.005
DECIMATION = 2
EPISODE_LENGTH_S = 12.0
# A new target pair every 2.5-4 s, without resetting the robot.
RESAMPLE_TIME_S = (2.5, 4.0)

# Reward terms in one place: name -> (weight, std or None). The tracking terms are
# exp(-error^2 / std^2) kernels (THEORY.md 4.5): the coarse one gives a signal from far away,
# the fine one pushes toward precision. The coarse widths are set by how far targets start:
# a fresh target is on average ~1.1 m and ~125 degrees away from the hand, and a kernel only
# gives a usable gradient for errors up to about 1.5 std (a first try with 0.3 m / 0.4 rad
# gave exp(-14) at the start and the hand errors did not improve in 290 iterations).
REWARD_WEIGHTS = {
  "hand_pos_coarse": (1.0, 1.0),  # m
  "hand_pos_fine": (1.0, 0.10),  # m
  "hand_ori_coarse": (0.5, 1.5),  # rad
  "hand_ori_fine": (0.5, 0.40),  # rad
  "action_rate": (-0.05, None),  # sum over joints of (a_t - a_{t-1})^2
  "joint_limits": (-10.0, None),  # rad beyond the soft limits (90% of range)
  "self_collision": (-5.0, None),  # physics steps with a robot-robot contact force > 10 N
  "torque": (-1e-5, None),  # sum of squared motor torques, N^2*m^2
}

# Extra terms for the "-Precise" variant (round 2, run D): a tighter position kernel and a
# tighter orientation kernel on top of the ones above, to push toward cm / few-degree accuracy.
PRECISE_EXTRA_REWARDS = {
  "hand_pos_precise": (1.0, 0.03),  # m
  "hand_ori_precise": (0.5, 0.15),  # rad
}

# Round 3 terms (runs E, F, G), on top of the precise recipe: joint speed and torso
# regularizers, and a stronger self-collision penalty (replaces REWARD_WEIGHTS' -5).
ROUND3_REWARDS = {
  # (|qdot| - 0.9 x URDF limit)^2 summed over joints, where positive. The tracking terms earn
  # at most 4.5 per step (before the dt factor): 1 rad/s over the soft limit costs 0.5,
  # 3 rad/s over costs as much as perfect tracking earns, 10 rad/s over costs 11 times more.
  "joint_speed_over_limit": -0.5,
  "joint_vel": -1e-3,  # sum of qdot^2 over all 18 joints
  "torso_vel": -0.05,  # sum of qdot^2 over the 4 torso joints (against the torso sway)
  "self_collision": -50.0,
}
SPEED_LIMIT_FRACTION = 0.9

# Round 5 (closing Stage 1): fixes for the last speed-limit and self-contact events.
ROUND5 = {
  "ramp_s": 1.0,  # S-shaped start ramp after reset (s)
  "rate_limit_fraction": 0.9,  # joint-target change per step <= 0.9 x URDF speed x dt
  "collision_inflate": 0.015,  # m, collision shapes grown in training (clearance margin)
}

# Round 4, run I: iterations over which the speed and velocity penalties ramp from 0 to full.
PENALTY_RAMP_ITERATIONS = (2000, 4000)
STEPS_PER_ITERATION = 24  # rl_cfg num_steps_per_env

COMMAND = "hand_pose"


def r1pro_hand_pose_env_cfg(
  play: bool = False,
  precise: bool = False,
  round3: bool = False,
  ref_filter: bool = False,
  collision_termination: bool = False,
  start_ramp_s: float = 0.0,
  penalty_curriculum: bool = False,
  round5: bool = False,
  real_collision_shapes: bool = False,
  rate_limit: bool = True,
) -> ManagerBasedRlEnvCfg:
  """precise: the extra fine kernels (round 2, run D). round3: joint-speed and torso
  regularizers, stronger self-collision penalty, and the reference velocity observation.
  ref_filter: Taku-style reference filter on the targets. collision_termination: a
  robot-robot contact above 10 N ends the episode. start_ramp_s: blend the joint targets from
  the reset pose over this time (round 4). penalty_curriculum: the round-3 speed and velocity
  penalties start at 0 and ramp in (PENALTY_RAMP_ITERATIONS, round 4). round5: S-shaped 1 s
  start ramp, joint-target rate limit, and collision shapes grown by 1.5 cm (ROUND5).
  real_collision_shapes: round 5 without the grown shapes (for evaluation). rate_limit: with
  round5, whether the joint-target rate limit is on (Stage 2 trains without it and applies it
  only at evaluation/deployment, see BUILD_NOTES Round 5)."""
  cmd = {"command_name": COMMAND}

  actor_terms = {
    "command": ObservationTermCfg(func=envs_mdp.generated_commands, params=cmd),
    "hand_pose": ObservationTermCfg(func=mdp.hand_pose_b, params=cmd),
    "joint_pos": ObservationTermCfg(
      func=envs_mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01)
    ),
    "joint_vel": ObservationTermCfg(
      func=envs_mdp.joint_vel_rel, noise=Unoise(n_min=-0.5, n_max=0.5)
    ),
    "actions": ObservationTermCfg(func=envs_mdp.last_action),
  }
  if round3:
    actor_terms["ref_vel"] = ObservationTermCfg(func=mdp.ref_velocity, params=cmd)
  # Critic: the same without noise, plus the motor torques (as a fraction of their limit).
  critic_terms = {
    **{k: ObservationTermCfg(func=v.func, params=v.params) for k, v in actor_terms.items()},
    "torque": ObservationTermCfg(func=mdp.actuator_torque_fraction),
  }
  observations = {
    "actor": ObservationGroupCfg(actor_terms, enable_corruption=not play),
    "critic": ObservationGroupCfg(critic_terms, enable_corruption=False),
  }

  action_kw = dict(
    entity_name="robot",
    actuator_names=robot.ACTUATED_JOINTS,
    scale=robot.ACTION_SCALE,
    use_default_offset=True,
  )
  if round5:
    actions = {
      "joint_pos": RampedJointPositionActionCfg(
        **action_kw, ramp_s=ROUND5["ramp_s"], ramp_shape="smooth",
        rate_limit_fraction=ROUND5["rate_limit_fraction"] if rate_limit else None,
      )
    }
  elif start_ramp_s > 0:
    actions = {"joint_pos": RampedJointPositionActionCfg(**action_kw, ramp_s=start_ramp_s)}
  else:
    actions = {"joint_pos": JointPositionActionCfg(**action_kw)}

  commands = {
    COMMAND: HandPoseCommandCfg(
      entity_name="robot", resampling_time_range=RESAMPLE_TIME_S, debug_vis=True,
      filter=ref_filter,
    )
  }

  events = {
    # Places each fixed-base robot at its environment origin.
    "reset_base": EventTermCfg(
      func=envs_mdp.reset_root_state_uniform,
      mode="reset",
      params={"pose_range": {}, "velocity_range": {}},
    ),
    "reset_joints": EventTermCfg(
      func=envs_mdp.reset_joints_by_offset,
      mode="reset",
      params={
        "position_range": (-0.1, 0.1),
        "velocity_range": (0.0, 0.0),
        "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
      },
    ),
  }

  w = REWARD_WEIGHTS
  rewards = {
    "hand_pos_coarse": RewardTermCfg(
      func=mdp.hand_position_exp, weight=w["hand_pos_coarse"][0],
      params={**cmd, "std": w["hand_pos_coarse"][1]},
    ),
    "hand_pos_fine": RewardTermCfg(
      func=mdp.hand_position_exp, weight=w["hand_pos_fine"][0],
      params={**cmd, "std": w["hand_pos_fine"][1]},
    ),
    "hand_ori_coarse": RewardTermCfg(
      func=mdp.hand_orientation_exp, weight=w["hand_ori_coarse"][0],
      params={**cmd, "std": w["hand_ori_coarse"][1]},
    ),
    "hand_ori_fine": RewardTermCfg(
      func=mdp.hand_orientation_exp, weight=w["hand_ori_fine"][0],
      params={**cmd, "std": w["hand_ori_fine"][1]},
    ),
    "action_rate": RewardTermCfg(func=envs_mdp.action_rate_l2, weight=w["action_rate"][0]),
    "joint_limits": RewardTermCfg(
      func=envs_mdp.joint_pos_limits, weight=w["joint_limits"][0],
      params={"asset_cfg": SceneEntityCfg("robot", joint_names=(".*",))},
    ),
    "self_collision": RewardTermCfg(
      func=velocity_mdp.self_collision_cost, weight=w["self_collision"][0],
      params={"sensor_name": "self_collision", "force_threshold": 10.0},
    ),
    "torque": RewardTermCfg(func=envs_mdp.joint_torques_l2, weight=w["torque"][0]),
  }
  if precise:
    for name, (weight, std) in PRECISE_EXTRA_REWARDS.items():
      func = mdp.hand_position_exp if "pos" in name else mdp.hand_orientation_exp
      rewards[name] = RewardTermCfg(func=func, weight=weight, params={**cmd, "std": std})
  if round3:
    r3 = ROUND3_REWARDS
    rewards["joint_speed_over_limit"] = RewardTermCfg(
      func=mdp.joint_speed_over_limit_sq, weight=r3["joint_speed_over_limit"],
      params={"fraction": SPEED_LIMIT_FRACTION},
    )
    rewards["joint_vel"] = RewardTermCfg(func=envs_mdp.joint_vel_l2, weight=r3["joint_vel"])
    rewards["torso_vel"] = RewardTermCfg(
      func=envs_mdp.joint_vel_l2, weight=r3["torso_vel"],
      params={"asset_cfg": SceneEntityCfg("robot", joint_names=robot.TORSO_JOINTS)},
    )
    rewards["self_collision"].weight = r3["self_collision"]

  curriculum = {}
  if penalty_curriculum:
    # Weight 0 until iteration a, then linear to the full weight at iteration b, in steps of
    # 100 iterations. The curriculum counts environment steps: iteration x steps per iteration.
    a, b = PENALTY_RAMP_ITERATIONS
    its = list(range(a, b + 1, 100))
    for name in ("joint_speed_over_limit", "joint_vel", "torso_vel"):
      w = ROUND3_REWARDS[name]
      stages = [{"step": 0, "weight": 0.0}] + [
        {"step": it * STEPS_PER_ITERATION, "weight": w * (it - a) / (b - a)} for it in its
      ]
      curriculum[f"ramp_{name}"] = CurriculumTermCfg(
        func=envs_mdp.reward_curriculum, params={"reward_name": name, "stages": stages}
      )

  # Contacts between any two robot geoms (the collision shapes only allow the pairs chosen
  # in mjcf.py). history_length = decimation, so contacts in either physics step count.
  self_collision = ContactSensorCfg(
    name="self_collision",
    primary=ContactMatch(mode="subtree", pattern="base_link", entity="robot"),
    secondary=ContactMatch(mode="subtree", pattern="base_link", entity="robot"),
    fields=("found", "force"),
    reduce="none",
    num_slots=1,
    history_length=DECIMATION,
  )

  sensors = [self_collision]

  terminations = {
    "time_out": TerminationTermCfg(func=envs_mdp.time_out, time_out=True),
  }
  if collision_termination:
    terminations["self_collision"] = TerminationTermCfg(
      func=manipulation_mdp.illegal_contact,
      params={"sensor_name": "self_collision", "force_threshold": 10.0},
    )

  metrics = {
    "hand_pos_error_cm": MetricsTermCfg(func=mdp.hand_position_error_cm, params=cmd),
    "hand_ori_error_deg": MetricsTermCfg(func=mdp.hand_orientation_error_deg, params=cmd),
  }

  cfg = ManagerBasedRlEnvCfg(
    scene=SceneCfg(
      terrain=TerrainEntityCfg(terrain_type="plane"),
      entities={"robot": robot.get_r1pro_robot_cfg(
        collision_inflate=ROUND5["collision_inflate"]
        if round5 and not real_collision_shapes else 0.0)},
      sensors=tuple(sensors),
      num_envs=1,
      env_spacing=2.0,
    ),
    observations=observations,
    actions=actions,
    commands=commands,
    events=events,
    rewards=rewards,
    terminations=terminations,
    metrics=metrics,
    curriculum=curriculum,
    viewer=ViewerConfig(
      origin_type=ViewerConfig.OriginType.ASSET_BODY,
      entity_name="robot",
      body_name="torso_link4",
      distance=2.6,
      elevation=-15.0,
      azimuth=140.0,
    ),
    sim=SimulationCfg(
      nconmax=32,
      njmax=160,
      mujoco=MujocoCfg(timestep=PHYSICS_DT, iterations=10, ls_iterations=20),
    ),
    decimation=DECIMATION,
    episode_length_s=EPISODE_LENGTH_S,
  )

  if play:
    cfg.episode_length_s = int(1e9)
    cfg.events["reset_joints"].params["position_range"] = (0.0, 0.0)
  return cfg


# -- Stage 2: moving base ----------------------------------------------------------------

# Base terms (Stage 2). The tracking terms earn at most ~6 per step (before dt): driving at
# 0.5 m/s costs 0.25 x |weight|, so the base moves when it buys tracking reward, e.g. when a
# target is out of the arms' reach.
MOBILE_REWARDS = {
  "base_lin_vel": -1.0,  # (vx^2 + vy^2), (m/s)^2
  "base_ang_vel": -0.5,  # yaw rate^2, (rad/s)^2
  "base_acc": -0.01,  # sum of squared base joint accelerations
}
# Stage 2 round 2 (stop the base drifting on near targets).
# The fine position kernels lose about 0.115 of reward per step when both hands are 1 cm off
# (exp(-1/9) for sigma 0.03 m, weight 1, plus exp(-0.01) for sigma 0.1 m). An L1 weight of 2.3
# per m/s makes a 0.05 m/s drift cost the same; 1.0 per rad/s for turning.
MOBILE_ROUND2 = {
  "base_lin_speed": -2.3,  # |v| (m/s), runs P and R
  "base_ang_speed": -1.0,  # |yaw rate| (rad/s), runs P and R
  "near_target_base_motion": -5.0,  # (|v| + 0.5 |w|) while the targets need no driving, run Q
}
MOBILE_EPISODE_LENGTH_S = 20.0
MOBILE_RESAMPLE_TIME_S = (4.0, 6.0)  # far targets need time to drive


def r1pro_mobile_env_cfg(
  play: bool = False,
  base_lin_vel_weight: float = MOBILE_REWARDS["base_lin_vel"],
  real_collision_shapes: bool = False,
  base_l1: bool = False,
  near_penalty: bool = False,
  base_deadband: tuple[float, float] = (0.0, 0.0),
) -> ManagerBasedRlEnvCfg:
  """Stage 2: the round-5 Stage 1 setup (filter, speed terms, self-collision penalty and
  termination, start ramp, rate limit, grown collision shapes) plus a planar base driven by a
  3-number twist action, hand targets only (see mobile.py). Round 2: base_l1 adds the L1
  base-speed penalty (run P, R); near_penalty adds a penalty on base motion while the targets
  need no driving, with that flag as a critic-only observation (run Q)."""
  from r1pro_wbc import mobile

  cfg = r1pro_hand_pose_env_cfg(
    play=play, precise=True, round3=True, ref_filter=True, collision_termination=True,
    round5=True, real_collision_shapes=real_collision_shapes,
    # The rate limit is a deployment safety layer here, not part of training (round 5:
    # training with it made the policy chatter against the limits).
    rate_limit=real_collision_shapes,
  )
  cfg.scene.entities = {"robot": robot.get_r1pro_robot_cfg(
    collision_inflate=0.0 if real_collision_shapes else ROUND5["collision_inflate"],
    mobile_base=True)}
  cfg.actions["base_twist"] = mobile.BaseTwistActionCfg(entity_name="robot",
                                                        deadband=base_deadband)

  old = cfg.commands[COMMAND]
  cfg.commands[COMMAND] = mobile.MobileHandPoseCommandCfg(
    entity_name="robot", resampling_time_range=MOBILE_RESAMPLE_TIME_S, debug_vis=False,
    filter=True, far_fraction=0.5,
  )
  del old
  if play:
    cfg.commands[COMMAND].resampling_time_range = MOBILE_RESAMPLE_TIME_S

  arm = mobile.ARM_TORSO_ASSET
  cmd = {"command_name": COMMAND}
  for group in ("actor", "critic"):
    terms = cfg.observations[group].terms
    terms["joint_pos"].params = {"asset_cfg": arm}
    terms["joint_vel"].params = {"asset_cfg": arm}
    new = {k: v for k, v in terms.items() if k != "torque"}
    new["base_vel"] = ObservationTermCfg(func=mobile.base_velocity)
    if "torque" in terms:
      new["torque"] = terms["torque"]
    cfg.observations[group].terms = new

  cfg.rewards["joint_limits"].params = {"asset_cfg": arm}
  cfg.rewards["torque"].params = {"asset_cfg": arm}
  cfg.rewards["joint_vel"].params = {"asset_cfg": arm}
  cfg.rewards["base_lin_vel"] = RewardTermCfg(func=mobile.base_lin_vel_l2,
                                              weight=base_lin_vel_weight)
  cfg.rewards["base_ang_vel"] = RewardTermCfg(func=mobile.base_ang_vel_l2,
                                              weight=MOBILE_REWARDS["base_ang_vel"])
  cfg.rewards["base_acc"] = RewardTermCfg(func=envs_mdp.joint_acc_l2,
                                          weight=MOBILE_REWARDS["base_acc"],
                                          params={"asset_cfg": mobile.BASE_ASSET})

  if base_l1:
    cfg.rewards["base_lin_speed"] = RewardTermCfg(
      func=mobile.base_lin_speed, weight=MOBILE_ROUND2["base_lin_speed"])
    cfg.rewards["base_ang_speed"] = RewardTermCfg(
      func=mobile.base_ang_speed, weight=MOBILE_ROUND2["base_ang_speed"])
  if near_penalty:
    cfg.rewards["near_target_base_motion"] = RewardTermCfg(
      func=mobile.near_target_base_motion, weight=MOBILE_ROUND2["near_target_base_motion"],
      params=cmd)
    cfg.observations["critic"].terms["near_target"] = ObservationTermCfg(
      func=mobile.near_target_flag, params=cmd)

  cfg.events["reset_joints"].params["asset_cfg"] = arm
  # The base goes back to the environment origin, facing +x, at every reset.
  cfg.events["reset_base_joints"] = EventTermCfg(
    func=envs_mdp.reset_joints_by_offset, mode="reset",
    params={"position_range": (0.0, 0.0), "velocity_range": (0.0, 0.0),
            "asset_cfg": mobile.BASE_ASSET},
  )
  cfg.metrics["base_speed"] = MetricsTermCfg(func=mobile.base_speed)
  if not play:
    cfg.episode_length_s = MOBILE_EPISODE_LENGTH_S
  cfg.scene.env_spacing = 6.0
  return cfg
