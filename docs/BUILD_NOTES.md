# Build notes: Stage 1 (fixed base, torso + arms)

What was built for the first, barebones R1 Pro whole-body controller, and why. One short paragraph per decision,
with a pointer to the `docs/THEORY.md` section that explains the idea. Paths are relative to `r1pro-wbc/`.

## Files

| File | What |
|---|---|
| `r1pro_wbc/mjcf.py` | Builds the training MJCF from the URDF (collision shapes, contact groups, removed joints, hand sites) |
| `r1pro_wbc/robot.py` | Motors: driven joints, torque limits, armature, gains, default pose, action scale; the mjlab robot config |
| `r1pro_wbc/targets.py` | The bank of reachable hand-pose targets (forward kinematics of random joint configurations) |
| `r1pro_wbc/hand_pose_command.py` | The command term: draws targets from the bank, computes hand poses and errors in the base frame |
| `r1pro_wbc/mdp.py` | Observation, reward and metric functions |
| `r1pro_wbc/env_cfg.py` | The environment: observations, actions, rewards (weights in `REWARD_WEIGHTS`), events, sim settings |
| `r1pro_wbc/rl_cfg.py` | PPO settings |
| `r1pro_wbc/__init__.py` | Registers the task `R1Pro-HandPose-FixedBase` |
| `scripts/train.py` | Runs mjlab's `train` with our task registered |
| `scripts/record_video.py` | Runs one env on the GPU (zero actions or a checkpoint), saves the joint trajectory, then renders it |
| `scripts/render_trajectory.py` | Renders a saved trajectory with plain MuJoCo (separate process, no CUDA) |
| `tests/test_model_cpu.py` | CPU checks of the model and the target bank |
| `tests/gpu_smoke.py` | GPU env construction, random actions, throughput |

Generated files go to `outputs/r1pro_wbc/` (git-ignored): the MJCF, the target bank, logs, videos. Training logs go to
`logs/rsl_rl/r1pro_hand_pose_fixed_base/`.

## How to run

All commands from `r1pro-wbc/`. They call the mjlab venv's python directly (same as `uv run --no-sync` inside
`mjlab/`, which must never re-sync). Claim a GPU first:
`/mnt/efs/rohingarg/cri/devbox_gpu.sh run "<who>: <purpose>" <gpu> <command>`.

```bash
# 1. Build the MJCF and the target bank (CPU; both are also built on first use)
mjlab/.venv/bin/python -m r1pro_wbc.mjcf
mjlab/.venv/bin/python -m r1pro_wbc.targets          # ~4 min on one core

# 2. CPU checks
mjlab/.venv/bin/python tests/test_model_cpu.py

# 3. GPU: env + random actions + throughput
CUDA_VISIBLE_DEVICES=3 mjlab/.venv/bin/python tests/gpu_smoke.py --num-envs 4096 --steps 500

# 4. Training (wandb project r1pro-wbc; add --agent.logger tensorboard to log locally instead)
CUDA_VISIBLE_DEVICES=3 MUJOCO_GL=egl mjlab/.venv/bin/python scripts/train.py R1Pro-HandPose-FixedBase \
  --env.scene.num-envs 4096 --agent.max-iterations 1000 --agent.run-name <name>

# 5. Video (zero actions = default pose, or a checkpoint)
MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=3 mjlab/.venv/bin/python scripts/record_video.py \
  --out outputs/r1pro_wbc/videos/default_pose.mp4 --seconds 8
MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=3 mjlab/.venv/bin/python scripts/record_video.py \
  --checkpoint logs/rsl_rl/r1pro_hand_pose_fixed_base/<run>/model_<N>.pt --out outputs/r1pro_wbc/videos/policy.mp4
```

Cold imports on /mnt/efs take 1–2 minutes before anything prints.

**Why videos are rendered in a second process.** Rendering through EGL inside the process that runs MuJoCo Warp
(mjlab's `render_mode="rgb_array"`) aborted in `mjr_readPixels` on this machine, with or without
`MUJOCO_EGL_DEVICE_ID`. So `record_video.py` saves joint angles and targets per control step, and
`render_trajectory.py` replays them in a plain MuJoCo process. mjlab's own `--video` training option probably hits
the same crash; not tried.

**How the task is found.** mjlab's `train` script imports `mjlab.tasks` and any installed package that declares a
`mjlab.tasks` entry point (`mjlab/src/mjlab/__init__.py:46-60`). Installing our package into mjlab's venv would work
too; instead `scripts/train.py` imports `r1pro_wbc` (which calls `register_mjlab_task`) and then calls mjlab's own
`train` main function. Nothing in `mjlab/` is edited and nothing is installed.

## Decisions

### The training model (`r1pro_wbc/mjcf.py`)

**Simple collision shapes instead of meshes.** The URDF has 43 mesh collision shapes (~400k vertices) that overlap
at q = 0 (35 contacts). Each link now gets one capsule or box, fitted to its mesh in the link's own frame: a capsule
when the link is long and round (the two short sides of its bounding box within 25% of each other, the long side at
least twice as long), otherwise the bounding box. The capsule radius is the 95th percentile of the vertices' distance
from the axis, so a bolt sticking out doesn't inflate it. Result: 34 shapes (5 capsules: torso_link1, both upper
arms, both forearms; 29 boxes). The meshes stay as visual-only geoms (group 2, no contacts) for videos.
Why: contacts between meshes are slow, and the GPU needs a small contact model (THEORY.md 3.3, 3.4).

**Which bodies may touch.** Four groups: base (chassis, steering motors, lidar), torso (torso links, head, the two
arm mounts), left arm, right arm. Each group has its own contact bit, and lists every other group as a partner, so
shapes inside one group never touch each other, and every pair of groups can: arm against arm, arm against torso,
arm against base, torso against base. The floor touches everything; the base shapes sit above it. Same-arm contacts
(e.g. gripper against upper arm) are not modeled in Stage 1. On top of that, 9 neighbor pairs that overlap where they
are bolted together are excluded: base_link–torso_link1, and arm links 1–2 against the chest and the arm mount.
Result: zero contacts at q = 0 and at the default pose (THEORY.md 3.3).

**The parent-world quirk.** MuJoCo skips contacts between a body and its parent, but not when the parent is welded
to the world (THEORY.md 3.3). In the standalone MJCF base_link is welded to the world, so that rule does not protect
base_link–torso_link1. In mjlab the fixed robot hangs from a mocap body, so the rule would apply, but we don't rely on
either: that pair is excluded explicitly.

**Removed joints.** Stage 1 has a fixed base, so the 3 steering and 3 wheel joints are removed (the chassis is one
rigid body). The URDF's finger limits are 0/0 and the real travel is not in the URDF, so the 4 finger joints are
removed too: the grippers are rigid, closed. That leaves 18 joints, all driven. For Stage 3 the plan is to add planar
x, y, yaw joints on base_link; the base frame used everywhere below is then still base_link's frame.

**Near-massless IMU bodies.** They have no joint, so their mass is simply added to the parent body; they cause no
trouble and are left as they are (no collision shape).

**End-effector point.** A site `left_ee_site` / `right_ee_site` on each gripper link at (0, 0, −0.10) m in the
link's frame, with the link's orientation. The fingers point along the link's −z axis and their tips end at
z = −0.108 m, so the point sits between the closed finger pads, 8 mm short of the tips.

### Motors (`r1pro_wbc/robot.py`)

**Position actuators with implicit damping.** Each of the 18 joints gets a MuJoCo `<position>` actuator (mjlab's
`BuiltinPositionActuatorCfg`), force-limited to the URDF effort (torso 100, arm 55/55/25/25/18/18/18 N·m), with
mjlab's default `implicitfast` integrator. An explicit PD loop computed in Python blows up on this model (THEORY.md
2.4).

**Armature 0.01 kg·m².** The R1 Pro's rotor inertia is unknown; 0.01 is a stand-in of the size of the G1's motors
(one constant, `ARMATURE`). It is a candidate for domain randomization later (THEORY.md 2.1, 2.4, 6.2).

**Stiffness kp.** Arms: Taku's values, shoulder joints 1–3: 400, elbow: 250, wrist joints 5–7: 60 N·m/rad
(THEORY.md 5.5). Torso joints 1–3: 2000, torso yaw: 400. The torso value was chosen by a CPU test: hold the bank
targets that need the most torso torque against gravity, with the robot starting at the target. With kp = 1000 the
torso collapsed on most of the 40 hardest poses (median error 0.82 rad): the sag moves the chest forward, gravity's
torque grows, the motor saturates at 100 N·m and the torso falls. With kp = 2000 and targets limited to 60 N·m of
gravity torque, every tested pose held (max error 38 mrad); with kp = 4000 even 80 N·m poses held, but kp = 4000
saturates the motor at only 0.025 rad of error (THEORY.md 2.3), so a target change of a few degrees already runs the
motor at its limit. kp = 2000 is the middle: saturation at 0.05 rad, gravity sag at most ~0.03 rad.

| gravity limit on targets | kp 1000 | kp 2000 | kp 4000 |
|---|---|---|---|
| 80 N·m | median 819 mrad, 31/40 fell | median 45, 13/40 fell | median 21, max 23 |
| 60 N·m | median 74, 3/40 fell | median 33, max 38 | median 16, max 25 |
| 50 N·m | median 59, max 92 | median 27, max 33 | median 13, max 22 |

(torso joint error after 3 s of holding, 40 hardest of 3000 targets; "fell" = error above 0.2 rad.)

**Damping kv.** kv = 2·ζ·√(kp·I) with ζ = 1 (critical damping) and I the joint's own inertia, the diagonal of the
mass matrix at the default pose, armature included (THEORY.md 2.3). Not mjlab's G1 rule kp = armature·ω²: that rule
derives the gains from the motor's armature, which we don't know, and with the 0.01 stand-in it would give
kp ≈ 39 N·m/rad, far too weak to hold the arms up. The ζ = 1 rule reproduces Taku's shoulder kv (36.5) closely:
ours is 31.8 on the R1 Pro shoulder (THEORY.md 2.4). Resulting kv: torso 467/302/159/50, shoulder 31.8/29.6/13.1,
elbow 12.0, wrist 1.6–2.1 N·m·s/rad.

**Default pose.** Torso upright (all 0); each arm: shoulder pitch −0.3 rad (forward), shoulder roll ±0.15 rad
(outward), elbow −1.0 rad; hands in front of the robot at about 1 m height. Not at a joint limit, no contacts, and the
reset noise of ±0.1 rad per joint never starts a robot in contact (1000 random resets checked).

**Action.** q* = q_default + s·a with s = 0.3 rad for the torso and 0.5 rad for the arms (Taku's scales; THEORY.md
4.2, 5.5).

### Targets (`r1pro_wbc/targets.py`, `r1pro_wbc/hand_pose_command.py`)

**Reachable by construction.** A target pair is the pose of both end-effector points at one random configuration
of all 18 joints, drawn uniformly inside the soft joint limits (the middle 90% of each range). It is kept only if
no collision shapes touch (floor included), gravity needs at most 60% of each motor's limit to hold it, the chest is
tilted less than 60° from vertical, and both hands are at least 10 cm above the floor. 100,000 such pairs are computed
once on the CPU and cached (4.8% of random configurations pass, mostly rejected for contacts or gravity torque). No IK
is needed: each stored target is the FK of its stored joint angles, which the CPU test re-checks (THEORY.md 1.3,
4.4).

**Resampling.** A new pair every 2.5–4 s, drawn at random from the bank, without resetting the robot. There is no
smoothing filter: the target jumps. The command term keeps the sampled goal (`target_*`) and the pose the policy sees
and is rewarded against (`ref_*`) as two copies; today they are equal. A Taku-style filter (THEORY.md 5.6) would move
`ref_*` toward `target_*` each control step in `_update_command`, and its velocity would become one more observation.

**Base frame.** Targets and hand poses are expressed in base_link's frame. With the base fixed, that is the world
frame shifted to the robot. When the planar base is added it is Taku's base yaw frame, since base_link stays level
(THEORY.md 5.2).

### Observations, rewards, episodes (`r1pro_wbc/env_cfg.py`)

**Actor inputs (90 numbers):** the command (both target poses as position + rot6d, 18), the current hand poses in
the same form (18), joint positions relative to the default pose (18), joint velocities (18), the last action (18).
Uniform noise on joint positions (±0.01 rad) and velocities (±0.5 rad/s), as in mjlab's G1 tracking task. The hand
poses get no noise of their own: on the robot they are computed from the measured joint angles (THEORY.md 4.3, 5.3).

**Critic inputs (108):** the same without noise, plus each motor's torque divided by its limit (simulator-only, tells
the critic how close the motors are to saturating; THEORY.md 4.3).

**Rewards** (weights in `REWARD_WEIGHTS`; mjlab multiplies each by the control step 0.01 s; THEORY.md 4.5):

| Term | Weight | Form |
|---|---|---|
| hand position, coarse | 1.0 | mean over hands of exp(−e²/1.0²), e in m |
| hand position, fine | 1.0 | exp(−e²/0.10²) |
| hand orientation, coarse | 0.5 | exp(−θ²/1.5²), θ = rotation angle from hand to target, rad |
| hand orientation, fine | 0.5 | exp(−θ²/0.40²) |
| action rate | −0.05 | Σ (a_t − a_{t−1})² |
| joint limits | −10 | rad beyond the soft limits |
| self-collision | −5 | physics steps (of 2 per control step) with a robot–robot contact force above 10 N |
| torque | −1e−5 | Σ τ² (N·m)² |

**Why the kernels are this wide.** A freshly drawn target is on average about 1.1 m and 125° away from the hand (the
bank spans the whole space around the robot, and a random rotation is 126° from another on average). A kernel
exp(−e²/σ²) has its steepest slope at e = σ/√2 and is nearly flat beyond about 2σ. The first try used σ = 0.3 m and
0.4 rad (mjlab's G1 tracking values, made for errors that start small): at 1.1 m the reward is exp(−13), and in a
290-iteration smoke run the hand errors did not go down at all. With σ = 1.0 m / 1.5 rad for the coarse terms they
did (results below). The fine terms (0.10 m, 0.40 rad) still reward precision once the hand is close.

**Episodes.** 12 s (1200 control steps), ending only by time-out; the robot cannot fall with a fixed base, and
self-collision is penalized rather than ended, so a policy that touches itself still gets to learn its way out.

**Timing.** Physics step 0.005 s, decimation 2, so the policy runs at 100 Hz like Taku (THEORY.md 3.2). With
γ = 0.99 that is an effective horizon of 1 s of robot time (THEORY.md 4.7).

**Logged metrics.** `Metrics/hand_pos_error_cm` and `Metrics/hand_ori_error_deg`: mean over both hands and over the
episode.

### PPO (`r1pro_wbc/rl_cfg.py`)

mjlab's G1 tracking settings unchanged: actor and critic 512-256-128 ELU with observation normalization, 24 steps
per environment per iteration, 5 epochs × 4 minibatches, adaptive learning rate (KL target 0.01), γ 0.99, λ 0.95
(THEORY.md 4.7). Logged to wandb (project `r1pro-wbc`; this machine is logged in to the company wandb server).

## Test results (2026-11-26)

**CPU** (`tests/test_model_cpu.py`, log `outputs/r1pro_wbc/test_model_cpu.log`; all checks pass):
- Model: 18 joints, 18 actuators, 46 bodies; 35 collision geoms (29 boxes, 5 capsules, the floor), no meshes.
- Contacts: 0 at q = 0 (the URDF had 35), 0 at the default pose, 0 in 1000 resets with ±0.1 rad noise.
- Holding the default pose for 5 s: largest joint error 19 mrad (left shoulder joint 1: gravity sag, as in THEORY.md
  2.3), peak torque 24% of the limit (torso joint 1), robot at rest afterwards (|q̇| < 1e−12 rad/s).
- Holding the 20 bank targets (of 3000) that need the most torso torque (60 N·m): torso error 30–37 mrad, peak
  torque 63–84% of the limit, none saturated.
- Target bank: 100,000 targets from 2,062,133 random configurations (4.8%; rejected: 1.08 M for contacts, 0.89 M
  for gravity torque, 57 for chest tilt). Stored targets equal FK of their stored joints (max difference 2e−7 m);
  500 re-checked targets all pass the filters.
- Workspace (base frame, left hand; the right hand mirrors it): x −1.31 to 1.14 m, y −1.04 to 1.07 m, z 0.26 to
  2.33 m; middle 90%: x −0.91 to 0.75, y −0.74 to 0.85, z 0.70 to 1.99 m. Only 46% of hand targets are in front of
  the base origin (x > 0): with the torso yaw joint's ±2.7 rad soft range, many targets are behind the robot.
- Most frequent contacts in random configurations: base_link–torso_link2 (28%: the torso folding into the base),
  then the floor. No pair touches in nearly every configuration, so no neighbor pair is missing an exclusion.
- CPU speed: 69,500 physics steps/s on one core (8,271 with the URDF's meshes, THEORY.md 3.4).

**GPU** (`tests/gpu_smoke.py`, H100, logs in `outputs/r1pro_wbc/logs/`):
- Frame check: robots placed at bank configurations and commanded that bank target show a hand error of 0.008 mm
  and 0.0000°, so joint order, base frame and end-effector site agree between the bank and the environment.
- Observations: actor 90, critic 108; action 18; 1200 control steps per episode; no NaNs.
- Throughput with random actions: 273,000 env steps/s = 546,000 physics steps/s at 4096 envs (62,000 at 1024).
  Building the env takes ~2 minutes (cold imports on /mnt/efs, kernel compilation).
- During training: 0.49 s collecting + 0.11 s PPO update = 0.61 s per iteration at 4096 envs × 24 steps.
- Random actions (std 1) make the robot touch itself (robot–robot contact > 10 N) in 16% of control steps with the
  final gains (42% in an earlier test with torso kp = 1000, where the torso swings further).

**Smoke training** (500 iterations × 4096 envs, about 5 minutes; run `2026-11-26_22-17-49_smoke_stage1_500`,
wandb `r1pro-wbc`):

| iteration | 0 | 50 | 125 | 250 | 375 | 499 |
|---|---|---|---|---|---|---|
| mean episode return (Train/mean_reward) | −0.24 | −25.4 | −1.68 | 2.08 | 4.15 | 5.22 |
| hand position error, episode mean (cm) | 107 | 155 | 111 | 98 | 91 | 86 |
| hand orientation error, episode mean (deg) | 127 | 126 | 117 | 100 | 81 | 84 |
| action std | 1.00 | 0.65 | 0.37 | 0.28 | 0.25 | 0.24 |

The early dip is the policy learning to stop flailing (action-rate and self-collision penalties dominate at first);
after that both hand errors go down steadily. The errors are episode means, so they include the time right after each
target jump; they are still large. This is a check that the pipeline learns, not a usable controller: Taku trained
about 12,500 iterations.

A first run with the narrow kernels (0.3 m, 0.4 rad), stopped at iteration 290: hand error 107 → 121 cm,
orientation 127 → 122°, i.e. no tracking learned.

**Videos** (`outputs/r1pro_wbc/videos/`, 640×480, 100 fps; target hand poses drawn as small axes, the
end-effector points as red dots):
- `default_pose.mp4`: zero actions for 8 s. The robot holds its default pose while targets jump around it; hand
  error 126 cm on average (that is just the distance to the random targets).
- `smoke_policy_500.mp4`: the 500-iteration policy for 15 s. The arms and torso move toward each new target and
  settle, but stay far from it: hand error mean 64 cm, median 57 cm, best 44 cm. Several targets are overhead or
  behind the robot.

## Open questions

- **Target workspace.** The bank samples the full soft joint ranges, so targets surround the robot (54% behind the
  base origin) and reach 2.3 m high. For UMI-style use most targets would be in front, at table height. Narrowing the
  torso-yaw and shoulder sampling ranges would make Stage 1 easier and closer to the use case; it is a choice for the
  user.
- **Action scale vs target range.** With s = 0.3 rad for the torso, a torso yaw target of 2.7 rad needs an action of
  9. Taku's scales may assume a smaller torso range.
- **The real robot's interface and gains** (THEORY.md open question): what joint controller and gains the R1 Pro
  runs, the real armature, and the gripper travel. The torso kp = 2000 is a simulation choice.
- **Solver warnings.** MuJoCo Warp often hits its 10-iteration / 20-line-search limit during training (most likely
  in the heavy torso-into-base contacts). Not investigated; raising the limits costs speed.
- **Metrics.** The logged errors average over the whole episode, including the transit after each jump; an error
  measured just before each resample would show steady-state tracking better.

---

# Round 2 (2026-11-28): UMI-style targets, longer runs

Decisions from the main agent (delegated by the user): narrower targets in front of the robot, the same-arm collision
gap closed, a held-out evaluation with a pass mark, and four 2–3 hour runs in parallel.

## Changes

**Target box** (`r1pro_wbc/targets.py`). Both hands must now lie in a box in the base frame: x 0.2 to 0.9 m (in
front of the base origin), |y| ≤ 0.6 m, z 0.6 to 1.4 m (table to chest height), and each hand at most 0.15 m past
the robot's center line (left hand y ≥ −0.15, right hand y ≤ 0.15). The old filters stay (no contacts, gravity
torque ≤ 60% of each limit, chest tilt ≤ 60°). Uniform samples over the full joint ranges almost never put both
hands in the box (0.1% of the round-1 bank did), so the sampled ranges are also narrowed, first where the round-1
statistics showed it matters: torso joint 1 [−0.6, 1.0], joint 2 [−1.7, 1.0], joint 3 [−1.3, 1.2], torso yaw
[−0.8, 0.8], shoulder pitch [−2.2, 0.6] (no arm-over-the-top poses), shoulder roll 0 to ±1.6 rad (outward). The
other joints keep their full soft range. 0.18% of samples pass (54.7 M samples for 100k targets; 77 s on 32 CPU
processes). Rejected: 54.2 M outside the box, 0.35 M gravity torque, 70k contact, 555 chest tilt.

Resulting workspace (left hand; the right mirrors it): x 0.20 to 0.90, y −0.15 to 0.60, z 0.60 to 1.40 m; middle
90%: x 0.22 to 0.71, y −0.01 to 0.58, z 0.72 to 1.37 m. Few targets reach x = 0.9 (arm's reach).

**Held-out targets.** A second bank, `eval` (20k targets, seed 12345, same filters), is used only by
`scripts/evaluate.py`. The two banks are independent random draws from continuous ranges, so no target repeats.

**Action scales** (`r1pro_wbc/robot.py`). With Taku's scales (0.3 torso, 0.5 arms) the new targets needed
|action| up to 5.7 (torso joint 2) and 4.2 (arm joints 3, 5). New rule: scale = (largest |q − q_default| over the
bank) / 3, rounded up to 0.05, never below Taku's value. Every training target then needs |a| ≤ ~3, and 95% need
≤ ~2.5:

| joint | torso 1 | torso 2 | torso 3 | torso yaw | arm 1 | arm 2 | arm 3 | arm 4 | arm 5 | arm 6 | arm 7 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| scale (rad) | 0.35 | 0.6 | 0.45 | 0.3 | 0.65 | 0.5 | 0.7 | 0.5 | 0.7 | 0.5 | 0.5 |

**Same-arm collisions** (`r1pro_wbc/mjcf.py`). Each arm is now two contact groups: upper arm (links 1–4) and lower
arm (links 5–7, gripper, fingers, camera). The forearm and gripper can now hit their own upper arm and shoulder.
Neighbors within a group still never touch, and link 4–link 5 (the elbow joint) is skipped by MuJoCo's parent rule.
In practice the elbow bends at most 118°, so these contacts are rare: 0 in 3000 random configurations, 32 in 2000
with both elbows fully bent.

**Precise variant** (task `R1Pro-HandPose-FixedBase-Precise`, run D): two extra kernels on top of the four tracking
terms, position σ = 0.03 m (weight 1.0) and orientation σ = 0.15 rad (weight 0.5) (`PRECISE_EXTRA_REWARDS` in
`env_cfg.py`).

**Held-out evaluation** (`scripts/evaluate.py`). 500 environments × 4 targets each = 2000 targets from the `eval`
bank, in a fixed order, each held 3 s; errors are averaged over the last 1 s before each change, per hand. No
observation noise, no reset noise, deterministic policy. Reports mean / median / 90th percentile of position (cm)
and orientation (deg) error over the 4000 (target, hand) pairs, the share of control steps with a robot–robot
contact above 10 N, the mean squared change of the raw action per step, and the mean absolute change of the joint
targets per step. Stage 1 pass mark: mean < 3 cm, mean < 10°, no self-collisions (plus smooth motion in the
video). Zero actions (the robot holding its default pose) score 32 cm / 90° (test on 200 targets).

## CPU checks (round 2, `outputs/r1pro_wbc/test_model_cpu_round2.log`: all pass)

- 0 contacts at q = 0, at the default pose, and in 1000 resets with ±0.1 rad noise.
- Default pose held 5 s: largest error 19 mrad, peak torque 24%.
- The 20 bank targets (of 3000) needing the most torso torque (60 N·m): all held, torso error ≤ 37 mrad, peak
  torque ≤ 82%.
- 500 re-checked bank targets match FK and pass every filter; 100% of hand targets in front of the base origin.
- 67,900 CPU physics steps/s.

## Runs (round 2)

All from commit `e79dfac`, launched 2026-11-28 with `outputs/r1pro_wbc/logs/round2/runs.sh <run> <gpu> full`
(local, git-ignored), which runs
`devbox_gpu.sh run ... mjlab/.venv/bin/python scripts/train.py <task> --env.scene.num-envs N --agent.seed S
--agent.max-iterations I --agent.run-name NAME` with `CUDA_DEVICE_ORDER=PCI_BUS_ID MUJOCO_GL=egl`. Each config was
first dry-run for 5 iterations on its GPU (no errors; 0.57–0.64 s per iteration). Logs: wandb project `r1pro-wbc`,
`logs/rsl_rl/r1pro_hand_pose_fixed_base/<date>_<name>/`, stdout in `outputs/r1pro_wbc/logs/round2/<name>.log`.

| run | name | task | envs | iterations | seed | GPU | start (ET) | difference from A |
|---|---|---|---|---|---|---|---|---|
| A | r2A_base_4096env_15k_seed42 | R1Pro-HandPose-FixedBase | 4096 | 15,000 | 42 | 0 | 11-28 00:44 | — |
| B | r2B_base_4096env_15k_seed1 | R1Pro-HandPose-FixedBase | 4096 | 15,000 | 1 | 1 | 11-28 00:43 | seed |
| C | r2C_base_8192env_10k_seed42 | R1Pro-HandPose-FixedBase | 8192 | 10,000 | 42 | 2 | 11-28 00:43 | 2× envs, 2/3 iterations |
| D | r2D_precise_4096env_15k_seed42 | R1Pro-HandPose-FixedBase-Precise | 4096 | 15,000 | 42 | 3 | 11-28 00:43 | + 0.03 m, 0.15 rad kernels |

Expected: ~2.5 h for A, B, D (0.6 s per iteration) and ~1.8 h for C; ~9.3 GPU-hours in total.
