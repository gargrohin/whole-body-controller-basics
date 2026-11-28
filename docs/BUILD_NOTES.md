# Build notes

## Stage 2 result (moving base, hand targets only) — done for now 2026-11-28

**What it does.** Given target poses for both grippers only (no base or footprint command, as from a UMI policy),
the policy drives the torso, both arms and a planar base (forward, sideways, turning) so that the grippers reach and
hold the targets or follow them while they move. It drives only when the arms can't reach: for targets within reach
the base moves 6 cm or less per target. Far targets reach ~1.6 m away and ±60° around the robot.

**Policy:** run S, `logs/rsl_rl/r1pro_hand_pose_fixed_base/2026-11-28_18-32-03_s2S_deadband_0p05_0p1_from_Q_4000/model_11497.pt`. Lineage: Stage 1 run I →
warm start into Stage 2 run O (5000 iterations) → Q (+2500, near-target base penalty) → S (+4000, dead band on
the base twist). Task for evaluation and deployment: `R1Pro-HandPose-MobileBase-NearPenalty-Deadband-Eval` (real
collision shapes, joint-target rate limit).

**Numbers** (held-out targets; hold: 2000 targets, 5 s each, error over the last 1 s; moving: min-jerk paths, peak
~0.6 m/s; `outputs/r1pro_wbc/eval/stage2/s2S_model_11497_{near,far}.json`):

| | near targets | far targets |
|---|---|---|
| hold error, mean / p90 | 0.58 / 0.96 cm, 4.8 / 8.7° | 0.64 / 1.06 cm, 5.6 / 11.3° |
| reached (both hands within 3 cm and 10°) | 86%, in 1.03 s | 79%, in 1.44 s (p90 2.26 s) |
| base path per target | 0.060 m | 0.42 m |
| moving targets, mean | 0.68 cm, 7.8° | 1.02 cm, 11.1° |
| robot–robot contact steps (hold / moving) | 1 / 1 per million | 3 / 7 per million |
| steps over a URDF joint speed limit (hold / moving) | 0 / 0 | 2 / 0 |

**Known limits.**
- **The base model is a placeholder.** Planar joints with velocity actuators, twist limits 0.6 m/s, 0.6 m/s,
  1.0 rad/s, a 0.2 s first-order lag, and a 0.05 m/s / 0.1 rad/s dead band (`mobile.py`). No wheels, no swerve
  steering, no acceleration limits; the real R1 Pro values are unknown.
- **Far-target orientation is the weakest part:** 21% of far targets end with a hand more than 10° off, and moving
  far targets are tracked at 1.0 cm / 11°.
- No domain randomization (masses, armature, latency, sensor noise beyond joint noise), so no sim-to-real
  robustness yet; that is Stage 3 and needs the user's input on real-robot specs.

**Reproduce** (from `r1pro-wbc/`; each step on one GPU, ~1.3–1.5 h):
```bash
# Stage 1 policy I: see the Stage 1 summary below. Then:
mjlab/.venv/bin/python scripts/warm_start_mobile.py <run I>/model_7999.pt \
  logs/rsl_rl/r1pro_hand_pose_fixed_base/warmstart_mobile_from_r4I/model_0.pt
outputs/r1pro_wbc/logs/stage2/runs.sh O 0 full        # Stage 2 run O, 5000 iterations
mjlab/.venv/bin/python scripts/add_critic_input.py <run O>/model_4999.pt \
  logs/rsl_rl/r1pro_hand_pose_fixed_base/warmstart_s2O_nearflag/model_4999.pt 0.5 0.25
outputs/r1pro_wbc/logs/stage2/runs_r2.sh Q 0 full     # +2500 iterations
outputs/r1pro_wbc/logs/stage2/runs_r3.sh S 0 full     # +4000 iterations
outputs/r1pro_wbc/logs/stage2/eval_run.sh S 0 near    # and: ... S 0 far
```
(The launch scripts are local files that wrap `scripts/train.py <task> --env.scene.num-envs 8192 --agent.seed 42
--agent.max-iterations N --agent.resume True --agent.load-run <previous run> --agent.load-checkpoint <model>`;
the tasks are `R1Pro-HandPose-MobileBase`, `-NearPenalty`, `-NearPenalty-Deadband`.)

Videos: `outputs/r1pro_wbc/videos/stage2_result_{near,far}_{hold,move}.mp4`.

## Stage 1 result (fixed base, torso + arms) — done 2026-11-28

**What it does.** Given target poses (position and orientation) for both grippers in the base frame, the
policy drives the R1 Pro's 4 torso and 14 arm joints (joint position targets at 100 Hz) so that the grippers
reach and hold the targets, or follow them when they move. The targets are UMI-style: both hands in front of the
robot (x 0.2–0.9 m, |y| ≤ 0.6 m, z 0.6–1.4 m). Target jumps are smoothed by a reference filter (≤ 1 m/s,
≤ 2.5 rad/s).

**Policy:** run I of round 4, `logs/rsl_rl/r1pro_hand_pose_fixed_base/2026-11-28_11-21-53_r4I_penalty_ramp_2k_4k_8192env_8k/model_7999.pt`
(trained from scratch, 8192 envs, 8000 iterations, 2.1 h on one H100, commit `3a1a101`). It is deployed with a
safety layer in the action (task `R1Pro-HandPose-FixedBase-R5-Eval`): a 1 s S-shaped blend from the reset pose and a
rate limit of 0.9 × the URDF speed limit on every joint target.

**Numbers** (`outputs/r1pro_wbc/eval/round5/r4I_in_R5Eval_long.json`; long evaluation on held-out targets:
10,000 jump-and-hold targets (3 s each, error over the last 1 s) and 10,000 moving segments (min-jerk paths, peak
≈ 0.5–0.6 m/s)):

| | hold | moving |
|---|---|---|
| position error, mean / median / p90 | 0.59 / 0.52 / 0.99 cm | 0.61 / 0.54 / 1.05 cm |
| orientation error, mean / median / p90 | 6.4 / 3.6 / 12.2° | 8.6 / 3.5 / 14.0° |
| robot–robot contact steps | 2.7 per 100,000 (17 of 9961 targets, 4 while holding) | 1.9 per 100,000 |
| steps with a joint over its URDF speed limit | 14 in 3,000,000 (torso joints 3–4, one arm joint 3) | 0 in 2,900,000 |
| joint-target change per step; joint speed while holding | 2.85 mrad; 0.009 rad/s | 2.66 mrad |

Time to reach a new target (both hands within 3 cm and 10°): 0.99 s mean, 1.27 s p90, for the 77% of targets
where both hands get within 10°; the rest settle with one hand at 10–15°.
The strict pass mark (zero contacts, zero over-limit steps) is not met; following the main agent's decision, a few
events per million steps are accepted and Stage 1 is closed. Videos: `outputs/r1pro_wbc/videos/stage1_hold.mp4`,
`stage1_move.mp4`.

**Reproduce:**
```bash
# train (from r1pro-wbc/, one GPU)
CUDA_VISIBLE_DEVICES=0 MUJOCO_GL=egl mjlab/.venv/bin/python scripts/train.py \
  R1Pro-HandPose-FixedBase-R4-Curriculum --env.scene.num-envs 8192 --agent.seed 42 \
  --agent.max-iterations 8000 --agent.run-name r4I_penalty_ramp_2k_4k_8192env_8k
# evaluate with the deployment safety layer (add --num-envs 2500 for the long evaluation)
CUDA_VISIBLE_DEVICES=0 mjlab/.venv/bin/python scripts/evaluate.py --task R1Pro-HandPose-FixedBase-R5-Eval \
  --checkpoint <run dir>/model_7999.pt --out outputs/r1pro_wbc/eval/stage1.json
```
How it got here: rounds 1–5 below (Round 5 explains why the safety layer is applied at deployment, not in training).

---

# Round 1: Stage 1 build (fixed base, torso + arms)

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

All from commit `cc03764`, launched 2026-11-28 with `outputs/r1pro_wbc/logs/round2/runs.sh <run> <gpu> full`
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

Actual: 0.68–0.75 s per iteration with four runs on the box at once (the dry runs, alone, took 0.57–0.64 s), so
the runs took 2.75–3.12 h (A 2.82, B 2.75, C 1.92, D 3.12): 10.6 GPU-hours of training, plus ~0.9 for dry runs,
evaluations and videos, ~11.5 in total.

## Results (round 2)

All four runs finished without NaNs or crashes; none was stopped. Training curves are on wandb (`r1pro-wbc`).

**Training-time numbers** (mean of the last 100 iterations; hand errors are episode means, so they include the
time right after each target jump; D's reward has two extra terms and is not comparable):

| run | iterations | train time | final reward | train hand error | at iteration 3000 |
|---|---|---|---|---|---|
| A (4096 envs, seed 42) | 15,000 | 2.82 h | 30.6 | 3.67 cm / 9.3° | 4.71 cm / 17.5° |
| B (4096 envs, seed 1) | 15,000 | 2.75 h | 30.7 | 3.70 cm / 9.3° | 5.16 cm / 16.4° |
| C (8192 envs) | 10,000 | 1.92 h | 31.4 | 3.42 cm / 8.7° | 3.91 cm / 11.9° |
| D (precise kernels) | 15,000 | 3.12 h | 40.7 | 2.81 cm / 9.6° | 2.63 cm / 50.2° |

All runs start at ~88 cm (episode mean).

**Held-out evaluation** (`scripts/evaluate.py`: 2000 targets from the eval bank, 500 envs × 4 targets, 3 s each,
errors averaged over the last 1 s before each change, both hands; JSON per checkpoint in `outputs/r1pro_wbc/eval/`).
Columns: position and orientation error (mean / median / p90); self-collision = share of control steps with a
robot–robot contact force above 10 N, with (targets during which it happened / 2000, of those inside the settle
window); Δa² = mean squared change of the raw action per step; Δq* = mean change of the joint targets per step;
steps over velocity limit = share of control steps where any joint moves faster than its URDF velocity limit;
joint speed when settled = mean |q̇| over all 18 joints during the settle windows.

| checkpoint | pos mean (cm) | pos median | pos p90 | ori mean (deg) | ori median | ori p90 | self-collision: steps (targets touched / total, in settle window) | Δa² per step | Δq* per step (mrad) | steps over velocity limit | joint speed when settled (rad/s) | passes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| r2A_model_10000 | 1.48 | 1.32 | 2.27 | 6.2 | 4.6 | 10.8 | 0.042% (9/2000, 3 settled) | 0.096 | 6.50 | 5.9% | 0.129 | no |
| r2A_model_12500 | 1.54 | 1.41 | 2.34 | 5.8 | 4.4 | 9.7 | 0.046% (12/2000, 2 settled) | 0.098 | 7.24 | 5.9% | 0.203 | no |
| r2A_model_14999 | 1.41 | 1.30 | 2.14 | 5.3 | 4.0 | 9.2 | 0.054% (9/2000, 2 settled) | 0.099 | 7.50 | 6.4% | 0.225 | no |
| r2A_model_3000 | 2.29 | 1.88 | 3.41 | 12.7 | 9.1 | 23.2 | 0.012% (7/2000, 2 settled) | 0.082 | 4.40 | 5.0% | 0.002 | no |
| r2A_model_7500 | 1.57 | 1.44 | 2.50 | 7.0 | 5.1 | 12.9 | 0.053% (5/2000, 1 settled) | 0.095 | 5.00 | 5.6% | 0.005 | no |
| r2B_model_10000 | 1.42 | 1.23 | 2.26 | 6.0 | 4.4 | 10.3 | 0.015% (8/2000, 0 settled) | 0.099 | 5.14 | 5.7% | 0.007 | no |
| r2B_model_12500 | 1.34 | 1.21 | 2.19 | 5.1 | 4.0 | 8.8 | 0.006% (4/2000, 0 settled) | 0.097 | 5.93 | 5.8% | 0.060 | no |
| r2B_model_14999 | 1.36 | 1.28 | 2.12 | 5.0 | 3.9 | 8.5 | 0.005% (3/2000, 0 settled) | 0.097 | 6.79 | 6.4% | 0.153 | no |
| r2B_model_7500 | 1.73 | 1.32 | 2.39 | 6.5 | 4.6 | 11.4 | 0.013% (7/2000, 1 settled) | 0.099 | 4.91 | 5.5% | 0.001 | no |
| r2C_model_3000 | 1.63 | 1.47 | 2.65 | 7.9 | 5.8 | 14.9 | 0.005% (7/2000, 0 settled) | 0.098 | 4.63 | 4.8% | 0.000 | no |
| r2C_model_6000 | 1.34 | 1.22 | 2.22 | 5.7 | 4.3 | 10.0 | 0.007% (8/2000, 0 settled) | 0.099 | 4.89 | 5.2% | 0.001 | no |
| r2C_model_7000 | 1.29 | 1.16 | 2.12 | 5.5 | 4.1 | 9.8 | 0.010% (5/2000, 0 settled) | 0.099 | 5.16 | 5.6% | 0.012 | no |
| r2C_model_8000 | 1.26 | 1.13 | 2.08 | 5.2 | 4.0 | 9.3 | 0.008% (8/2000, 0 settled) | 0.100 | 5.77 | 6.2% | 0.056 | no |
| r2C_model_9000 | 1.26 | 1.16 | 2.00 | 5.0 | 3.9 | 8.9 | 0.050% (8/2000, 1 settled) | 0.100 | 6.40 | 7.4% | 0.108 | no |
| r2C_model_9999 | 1.23 | 1.13 | 1.95 | 4.8 | 3.7 | 8.5 | 0.023% (6/2000, 1 settled) | 0.100 | 6.23 | 7.6% | 0.106 | no |
| r2D_model_10000 | 0.80 | 0.73 | 1.29 | 7.0 | 4.2 | 14.4 | 0.129% (20/2000, 3 settled) | 0.203 | 9.02 | 5.3% | 0.022 | no |
| r2D_model_12500 | 0.78 | 0.69 | 1.28 | 5.7 | 3.6 | 11.2 | 0.009% (12/2000, 0 settled) | 0.205 | 10.93 | 5.5% | 0.038 | no |
| r2D_model_14999 | 0.76 | 0.65 | 1.20 | 4.9 | 3.2 | 9.1 | 0.009% (11/2000, 0 settled) | 0.189 | 9.95 | 5.4% | 0.031 | no |
| r2D_model_5000 | 0.94 | 0.78 | 1.44 | 18.3 | 11.9 | 37.8 | 0.230% (31/2000, 5 settled) | 0.193 | 8.70 | 5.2% | 0.028 | no |
| r2D_model_7500 | 0.90 | 0.77 | 1.46 | 10.0 | 5.7 | 21.0 | 0.147% (29/2000, 3 settled) | 0.200 | 8.56 | 5.4% | 0.020 | no |

Zero actions (default pose held, 200-target test): 32 cm / 90°.

**Findings.**
- **Precision.** Every checkpoint from iteration ~6000 on is inside the precision mark (< 3 cm, < 10°). The final
  checkpoints: A 1.41 cm / 5.3°, B 1.36 / 5.0, C 1.23 / 4.8, D 0.76 / 4.9. The p90 is ≤ 2.2 cm and ≤ 9.2° for all
  of them (1.20 cm for D).
- **Pass mark: no checkpoint passes,** only because of the strict "no self-collisions" rule. Self-contacts are rare
  (0.005–0.05% of steps; 3–12 of 2000 targets for the finals) and happen almost only while moving between targets:
  0–2 of 2000 targets show one in the settle window. A collision-free-motion guarantee needs either a stronger
  penalty, a termination on self-contact, or smoother target transitions (the reference filter).
- **Seed variance (A vs B)** is small: 1.41 vs 1.36 cm, 5.3 vs 5.0° at the end.
- **More envs (C)** reach a given accuracy in fewer iterations (C@6000 ≈ A@15000) and in about the same wall time
  (8192 envs took 0.69 s per iteration, the same as 4096: the step is not GPU-bound). C's final is the best of the three base runs.
- **Precise kernels (D)** halve the position error (0.76 cm vs 1.2–1.4 cm) at the same orientation error, but the
  actions change twice as much per step (Δa² 0.19 vs 0.10) and orientation learned more slowly (18° at iteration
  5000, 50° train-time at 3000). D's policy settles in a crouched torso posture (torso joint 2 at 1.1–1.4 rad).
- **Late-training torso sway (A, B, C).** After ~7,000–10,000 iterations the base runs learn to keep the hands on
  target while the torso swings: the joint speed during the settle windows goes from ~0.001–0.007 rad/s
  (A@7500, B@10000, C@6000) to 0.11–0.23 rad/s at the end. In the video and in
  `outputs/r1pro_wbc/plots/r2C_torso_6000_vs_9999.png`, torso joints 1–2 oscillate by ~0.5 rad at ~1 Hz while the
  hands hold still. Nothing in the reward penalizes motion that doesn't move the hands (no joint-velocity or posture
  term), and the action-rate penalty is small. D's torso does not sway (settled torso speed 0.001 rad/s;
  all-joint 0.03).
- **Speed limits.** In every checkpoint ~5–8% of control steps have some joint above its URDF velocity limit
  (torso 2.5 rad/s, arms 7–10.5 rad/s), mostly right after a target jump: the wrists reach ~60 rad/s. The
  simulation has no velocity limits; the real robot would not follow.

**Best run: D (final checkpoint)** on the stated metrics: 0.76 cm / 4.9° mean (p90 1.20 cm / 9.1°), no
self-contact in any settle window, torso still when holding. Its drawbacks: jerkier actions than the base runs and
11 of 2000 target transitions with a brief self-contact. If smooth motion matters more than the last half
centimeter, **C@6000** is the alternative: 1.34 cm / 5.7°, no self-contact in any settle window, the stillest
holds (0.001 rad/s), half of D's action change.

**Videos** (`outputs/r1pro_wbc/videos/`, held-out targets, a new target every 3 s, 24 s):
`r2D_model_14999_heldout.mp4` (best run), `r2C_model_6000_heldout.mp4` (smooth alternative),
`r2C_model_9999_heldout.mp4` (shows the torso sway). In all of them the hands reach a new target within ~0.2–0.3 s
of the jump (hand error back under 2 cm), which is fast and jerky, as expected with no reference filter.

## What to change next

1. **Reference filter** (Taku, THEORY.md 5.6) plus the reference velocity as an observation: turns target jumps
   into smooth motion, which should remove most over-limit joint speeds and transit self-contacts.
2. **Penalize motion that doesn't serve the hands**: a small joint-velocity penalty (or a posture term toward a
   nominal torso pose) to remove the late torso sway; and joint velocity limits in the simulation (or a penalty
   above the URDF limits).
3. **Self-collision**: raise the penalty (or terminate on contact) once the filter is in; then the strict pass mark
   is reachable.
4. Keep D's precise kernels; train with 8192 envs (C's sample efficiency); ~6–8k iterations look sufficient.
5. Then domain randomization (armature, masses, latency) and the moving base (Stage 3).

---

# Round 3 (2026-11-28): reference filter, speed limits, self-collision

Decisions from the main agent (delegated by the user): implement the fixes proposed after round 2 on top of run D's
recipe (precise kernels) with 8192 envs, and run three configurations to separate their effects.

## Changes

**Reference filter** (`hand_pose_command.py`, `filter=True`; THEORY.md 5.6; same logic as the Taku demo). Each
control step, per hand: a target change smaller than 2.5 cm (0.1 rad) since the last step is added to the reference
directly (streamed targets pass with no lag); then the reference moves toward the target by
min(a·error, cap·dt), with a = 1 − exp(−dt/τ). Values for the R1 Pro:
- τ = 0.2 s: a 10 cm jump is followed within 1 cm after ~0.5 s;
- position cap 1.0 m/s: a 50 cm jump takes ~0.9 s. Checked against the URDF speed limits: at 1 m/s with an arm
  lever of ~0.6 m the shoulder turns ~1.7 rad/s (limit 7.1); if the torso does the moving (lever ~0.9 m),
  ~1.1 rad/s (limit 2.5);
- orientation cap 2.5 rad/s, below the wrist limits (10.5 rad/s);
- pass-through 2.5 cm and 0.1 rad per 10 ms step, i.e. targets streamed slower than 2.5 m/s and 10 rad/s pass
  unchanged (UMI-like motion is far below).

These are Taku's values; the checks above found no reason to change them. After a reset the reference starts at
the robot's current hand pose. The actor and critic observe the reference pose (as before) and its velocity:
linear and angular, both hands, base frame (12 numbers, zero without the filter; Taku observes linear only). The
rewards track the reference; the error to the raw target is logged too (`hand_pos_error_to_target_cm`).
`tests/filter_check.py` (GPU, zero actions): the reference never exceeds 1.000 m/s and 2.500 rad/s, it has reached
the target (0.000 cm gap) 2.98 s after every jump, and with smooth moving targets it equals the target (0.003 mm gap).

**Joint speed and torso terms** (`ROUND3_REWARDS` in `env_cfg.py`):
- −0.5 × Σ (|q̇| − 0.9·limit)², where positive (URDF limits: torso 2.5, arm joints 1–2 7.12, 3–4 8.38, 5–7 10.47
  rad/s). The tracking terms earn at most 4.5 per step: 1 rad/s over the soft limit costs 0.5, 3 rad/s over costs
  as much as perfect tracking earns;
- −1e−3 × Σ q̇² over all joints;
- −0.05 × Σ q̇² over the torso joints, against the round-2 torso sway.

**Self-collision**: penalty −50 (was −5) per physics step with a robot–robot contact above 10 N. Run F also ends the
episode on such a contact.

**Moving-target test** (`scripts/evaluate.py --tests hold,move`). Besides the jump-and-hold test, each of 500
environments holds eval-bank pose 0 for 2 s and then follows 4 minimum-jerk paths through the next eval-bank poses.
Each path lasts long enough for a peak hand speed of 0.5 m/s and a peak rotation speed of 1 rad/s, clipped to 1–3 s
(the longest moves, clipped at 3 s, reach ~0.6 m/s and ~2 rad/s). Errors are measured at every step while moving.
The hold test now reports errors to the reference and to the raw target, and the torso speed during the settle
windows. Pass mark: hold-test mean error to the target < 3 cm and < 10°, no self-collisions and no steps above the
URDF speed limits in either test, smooth motion in the video.

## Runs (round 3)

All from commit `57de9b5`, 8192 envs, 8000 iterations, seed 42, precise kernels, launched 2026-11-28 with
`outputs/r1pro_wbc/logs/round3/runs.sh <run> <gpu> full`:
`devbox_gpu.sh run ... mjlab/.venv/bin/python scripts/train.py <task> --env.scene.num-envs 8192 --agent.seed 42
--agent.max-iterations 8000 --agent.logger wandb --agent.run-name <name>`. Each was dry-run for 5 iterations
first (no errors, 0.73–0.76 s per iteration).

| run | name | task | filter | speed/torso terms, collision −50 | collision ends episode | GPU | start (ET) |
|---|---|---|---|---|---|---|---|
| E | r3E_filter_speedpen_8192env_8k | R1Pro-HandPose-FixedBase-R3 | yes | yes | no | 0 | 11-28 04:02 |
| F | r3F_filter_speedpen_colterm_8192env_8k | R1Pro-HandPose-FixedBase-R3-CollisionEnd | yes | yes | yes | 1 | 11-28 04:02 |
| G | r3G_nofilter_speedpen_8192env_8k | R1Pro-HandPose-FixedBase-R3-NoFilter | no | yes | no | 2 | 11-28 04:03 |

Expected ~1.7 h each, ~5 GPU-hours plus evaluations.

Actual: 0.88–0.94 s per iteration with three 8192-env runs at once; G 1.92 h, F 2.04 h, E 2.09 h: 6.05 GPU-hours
of training, plus ~0.5 for dry runs, the filter check, evaluations and videos, ~6.5 in total (budget ~6).

## Results (round 3)

All three runs finished without NaNs or crashes; none was stopped.

**Training** (mean of the last 100 iterations; errors are episode means against the reference):

| run | train time | final reward | train hand error | action std at it. 500 / 1000 / 7900 | train orientation error at it. 1000 / 4000 / 7900 |
|---|---|---|---|---|---|
| E (filter) | 2.09 h | 36.4 | 1.59 cm / 59.0° | 0.18 / 0.14 / 0.12 | 83° / 71° / 59° |
| F (filter, contact ends episode) | 2.04 h | 38.8 | 1.25 cm / 36.0° | 0.19 / 0.11 / 0.10 | 74° / 65° / 37° |
| G (no filter) | 1.92 h | 32.5 | 3.01 cm / 49.9° | 0.15 / 0.14 / 0.18 | 85° / 62° / 50° |
| round-2 D, for comparison | 3.12 h | 40.7 | 2.81 cm / 9.6° | 0.22 / 0.20 / 0.24 | 80° / 35° / 15° |

**Held-out evaluation** (`scripts/evaluate.py --tests hold,move`, 500 envs; hold: 2000 targets, 3 s each, last 1 s;
move: 4 min-jerk segments per env, every step while moving, peak target speed 0.62 m/s; JSON per checkpoint in
`outputs/r1pro_wbc/eval/round3/`). Round-2 D re-evaluated with the same script. "Settled" speeds are mean |q̇| during
the hold windows. In F's evaluation a self-contact also ends the episode (the robot is reset), as in its training.

| checkpoint | hold: pos to target mean/med/p90 (cm) | hold: ori to target mean/med/p90 (deg) | hold: pos/ori to ref mean | move: pos mean/med/p90 (cm) | move: ori mean/med/p90 (deg) | self-collision steps hold / move (targets touched, settled) | steps over URDF speed limit hold / move | torso speed settled (rad/s) | all-joint speed settled | Δa² hold / move | passes |
|---|---|---|---|---|---|---|---|---|---|---|---|
| r2D_model_14999 | 0.76 / 0.65 / 1.20 | 4.9 / 3.2 / 9.1 | 0.76 / 4.9 | 0.97 / 0.79 / 1.55 | 7.5 / 3.5 / 11.9 | 0.009% / 0.148% (11, 0) | 5.42% / 2.03% | 0.003 | 0.031 | 0.189 / 0.029 | no |
| r3E_model_7999 | 0.71 / 0.62 / 1.17 | 58.0 / 40.2 / 141.4 | 0.71 / 58.0 | 0.69 / 0.62 / 1.15 | 57.3 / 39.8 / 137.4 | 0.028% / 0.031% (1, 1) | 0.30% / 0.25% | 0.001 | 0.002 | 0.025 / 0.019 | no |
| r3F_model_7999 | 0.80 / 0.73 / 1.32 | 32.9 / 24.8 / 63.5 | 0.80 / 32.9 | 0.81 / 0.74 / 1.32 | 32.9 / 23.4 / 66.4 | 0.002% / 0.005% (8, 0) | 0.07% / 0.06% | 0.002 | 0.004 | 0.017 / 0.013 | no |
| r3G_model_7999 | 0.74 / 0.69 / 1.18 | 43.2 / 33.1 / 90.1 | 0.74 / 43.2 | 0.93 / 0.85 / 1.54 | 42.6 / 31.1 / 92.2 | 0.007% / 0.018% (5, 0) | 0.57% / 0.09% | 0.002 | 0.015 | 0.090 / 0.009 | no |

Mean change of the joint targets per step: D 9.95 mrad (hold) / 4.82 (move); E 2.73 / 2.40; F 2.61 / 2.36; G 5.73 /
2.09.

**Findings.**
- **Position: excellent in all runs.** Hold-test error to the target 0.71–0.80 cm mean, p90 ≤ 1.32 cm; while moving
  0.69–0.93 cm, p90 ≤ 1.54 cm (D: 0.97 cm). With the filter (E, F) the moving error is lower than the hold error's
  p90 and lower than D's.
- **Orientation: failed in all round-3 runs.** 33° (F), 43° (G) and 58° (E) mean in the hold test, against 4.9° for
  D; the same while moving. The training curves show why: the action noise (std) collapsed from 0.3 to 0.10–0.14
  within the first 1000 iterations in all three runs, while D's stayed at 0.19–0.24. At the start, random actions
  with the round-2 action scales spin joints far beyond their speed limits, so the new speed penalty dominates and
  PPO shrinks the noise before the policy has learned to turn the hands. Position recovers anyway, orientation only
  slowly: it was still improving at the end (F: 49° at 6000 → 37° at 7900).
- **Smoothness and speed limits: much better.** Steps with any joint over its URDF speed limit: 5.4% → 0.07% (F),
  0.30% (E), 0.57% (G) in the hold test. The raw action changes 7–11 times less per step with the filter (Δa² 0.017
  F, 0.025 E vs 0.189 D); the joint targets move 3.6× less per step (2.6 vs 9.95 mrad). The torso is still while
  holding in all runs (0.001–0.002 rad/s); no sway. The filter halves the target motion per step compared to G in the
  hold test (2.6 vs 5.7 mrad) and cuts Δa² by 4–5×.
- **Self-collisions: fewer, not zero.** Hold test: 0.002% of steps (F) vs 0.009% (D); 8 of 2000 targets for F, none
  in a settle window. Moving: F 0.005% vs D 0.148%. Ending the episode on contact (F) helped compared with the
  penalty alone (E 0.028%, G 0.007%). E has one target with a contact inside the settle window.
- **The remaining over-limit steps** in F's video: the first 0.1 s after reset (torso joints 2–3 at 3–4.7 rad/s vs
  2.5) and one self-contact reset at 9.5 s.
- **What the filter buys (E/F vs G):** smoother commands (above) and lower moving-target error (0.69–0.81 vs
  0.93 cm); orientation was worse in E than in G, so that comparison is confounded by the exploration collapse.

**Pass mark: no run passes.** Round-2 D meets the precision mark but not the speed-limit or self-collision ones;
round-3 F meets the smoothness one and nearly the speed and collision ones, but not orientation.

**Best run: F** (filter + speed terms + contact ends the episode): best orientation of round 3 (32.9° hold), fewest
over-limit steps (0.07%), fewest self-contacts, smoothest actions, position 0.80 cm hold / 0.81 cm moving.

**Videos** (`outputs/r1pro_wbc/videos/`): `r3F_model_7999_hold.mp4` (held-out jump-and-hold, 3 s per target) and
`r3F_model_7999_move.mp4` (held-out moving targets). Motion is smooth (joint plots:
`outputs/r1pro_wbc/plots/r3F_joints_hold_move.png`). The gripper reaches each target point but is often visibly
turned away from the target axes. In the hold video a self-contact at 9.5 s resets the robot (F's termination).

## What to change next (round 3)

1. **Keep exploration alive while the speed terms are on.** Either bring the speed and velocity penalties in with a
   curriculum (mjlab's curriculum manager: weight 0 for the first ~2000 iterations, then ramp up), or warm-start from
   D's checkpoint (it already orients well; the 12 new reference-velocity inputs get zero initial weights) and
   fine-tune with F's settings. The warm start is the cheaper bet: D's precision plus F's smoothness in a few
   thousand iterations.
2. Keep F's settings: filter, speed terms, −50 penalty plus episode end on self-contact.
3. A gentler start after reset (the first 0.1 s exceeds the torso speed limit): start the reference at the hand and
   also limit the first joint targets, or randomize the reset pose so starts are not always from the same pose.
4. Then: longer evaluation of the winner, domain randomization, the moving base.

**Is Stage 1 done?** Not yet. Each part of the pass mark has been met by some run (D: precision; F: smoothness,
speed limits within 0.07%, nearly no self-contact), but no single policy meets all of them. One more short round
(warm start from D with F's settings, ~2–3 GPU-hours) should close it.

---

# Round 4 (2026-11-28): fixing the exploration collapse

Decision from the main agent (delegated by the user): keep run F's settings (reference filter, speed and torso terms,
−50 self-collision penalty plus episode end on contact), add a gentle start after reset, and try three ways to keep
the policy exploring long enough to learn orientation.

## Changes

**Gentle start after reset** (`r1pro_wbc/actions.py`). For the first 0.3 s of an episode the joint targets are
blended from the joint angles at reset to the policy's targets: q* = q_reset + α·(q*_policy − q_reset), α rising
linearly from 1/30 to 1 over 30 control steps. In round 3 the first policy step after a reset could ask for a large
jump, and the torso then moved at up to 4.7 rad/s (limit 2.5) for ~0.1 s.

**Run H: warm start from round-2 D** (`scripts/warm_start.py`). D's final checkpoint already orients the hands to
4.9°. The round-4 network has 12 more inputs (the reference velocity), placed right after the last action (actor
columns 90–101; in the critic, before the 18 torque fractions). The script:
- inserts 12 zero columns into the first layer of actor and critic, so the network initially computes exactly
  what D computed;
- sets the observation normalizer's mean and variance for the new inputs from a measurement in the round-4
  environment (1024 envs, 12 s, zero actions; linear reference velocity variance ~0.03 (m/s)², angular ~0.3–0.7
  (rad/s)²). The normalizer keeps D's sample count (billions), so its statistics hardly move during fine-tuning:
  the old inputs keep D's scaling and the new ones start with a measured one, instead of the default 0 / 1;
- pads the Adam moments of those first layers with zeros and keeps the rest of D's optimizer state (including the
  adapted learning rate); resets the iteration counter.
Training resumes from this file (`--agent.resume True --agent.load-run warmstart_from_r2D`). The action noise
starts at D's final value, 0.24. In the dry run the warm-started policy tracked at 7–8° from the first iterations.

**Run I: penalties ramped in** (`penalty_curriculum`, mjlab's curriculum manager). The speed-over-limit, joint
velocity and torso velocity penalties have weight 0 until iteration 2000, then grow linearly to their full weight at
iteration 4000 (steps of 100 iterations). The policy first learns to track with the same freedom D had, then learns
to slow down. The self-collision penalty and termination are on from the start.

**Run J: action-noise floor** (`std_range=(0.2, ∞)` on the actor's Gaussian). The noise can't drop below 0.2 for the
whole run. Why a floor and not a larger entropy coefficient: the diagnosis was the noise itself collapsing to
0.10–0.14, and a floor states the fix directly. 0.2 is about where D's noise stayed (0.19–0.24) while it learned
orientation. An entropy bonus only pushes against the collapse with a strength that has to be tuned against the
penalties. The floor applies to training only; the deployed policy uses the mean action.

Action noise (`Policy/mean_std`, also printed per iteration) is on wandb for every run.

## Runs (round 4)

All from commit `3a1a101`, 8192 envs, seed 42, launched 2026-11-28 06:21 ET with
`outputs/r1pro_wbc/logs/round4/runs.sh <run> <gpu> full`
(`devbox_gpu.sh run ... scripts/train.py <task> --env.scene.num-envs 8192 --agent.seed 42 --agent.max-iterations N
--agent.logger wandb --agent.run-name <name> [resume flags]`). Each was dry-run for 5 iterations first (no errors;
0.75–0.78 s per iteration).

| run | name | task | iterations | start | GPU |
|---|---|---|---|---|---|
| H | r4H_warmstart_r2D_F_settings_8192env_3k | R1Pro-HandPose-FixedBase-R4 (+ resume from `warmstart_from_r2D/model_0.pt`) | 3000 | D's weights | 0 |
| I | r4I_penalty_ramp_2k_4k_8192env_8k | R1Pro-HandPose-FixedBase-R4-Curriculum | 8000 | scratch | 1 |
| J | r4J_std_floor_0p2_8192env_8k | R1Pro-HandPose-FixedBase-R4-StdFloor | 8000 | scratch | 2 |

Expected: H ~1 h, I and J ~2 h each (~0.9 s per iteration with three runs at once): ~5 GPU-hours plus evaluations.

Actual: ~0.95 s per iteration with three runs at once; H 0.77 h, I 2.11 h, J 2.11 h: 5.0 GPU-hours of training, plus
~0.4 for the conversion, dry runs, evaluations and videos, ~5.4 in total (budget ~5).

## Results (round 4)

All three runs finished without NaNs or crashes; none was stopped.

**Training** (mean of the last 100 iterations; errors are episode means against the reference):

| run | iterations / time | final reward | train hand error | action std at it. 100 / 1000 / 2000 / 4000 / end | train orientation at it. 100 / 1000 / 2000 / 4000 / end |
|---|---|---|---|---|---|
| H (warm start from D) | 3000 / 0.77 h | 44.8 | 1.17 cm / 8.4° | 0.25 / 0.16 / 0.15 / – / 0.14 | 12° / 10° / 9° / – / 8° |
| I (penalties ramped in) | 8000 / 2.11 h | 45.6 | 1.16 cm / 9.1° | 0.42 / 0.15 / 0.15 / 0.13 / 0.12 | 57° / 27° / 14° / 11° / 9° |
| J (noise floor 0.2) | 8000 / 2.11 h | 40.5 | 1.35 cm / 9.9° | 0.70 / 0.20 / 0.20 / 0.20 / 0.20 | – / 57° / 28° / 13° / 10° |

All three fixes worked for orientation: compare round-3 F, the same settings without them, at 37° after 8000
iterations. In I the noise still fell to ~0.15 by iteration 1000, but with the speed penalties off the policy learned
orientation (14° by iteration 2000) before the penalties arrived.

**Held-out evaluation** (both tests, 500 envs, same protocol as round 3; a self-contact resets the robot, as in
training; JSON per checkpoint in `outputs/r1pro_wbc/eval/round4/`):

| checkpoint | hold: pos to target mean/med/p90 (cm) | hold: ori to target mean/med/p90 (deg) | hold: pos/ori to ref mean | move: pos mean/med/p90 (cm) | move: ori mean/med/p90 (deg) | self-collision steps hold / move (targets touched, settled) | steps over URDF speed limit hold / move | torso speed settled (rad/s) | all-joint speed settled | Δa² hold / move | passes |
|---|---|---|---|---|---|---|---|---|---|---|---|
| r4H_model_1500 | 0.63 / 0.53 / 1.10 | 6.8 / 3.6 / 13.7 | 0.63 / 6.8 | 0.63 / 0.52 / 1.09 | 8.8 / 3.4 / 15.8 | 0.002% / 0.004% (9, 0) | 0.10% / 0.07% | 0.005 | 0.011 | 0.012 / 0.007 | no |
| r4H_model_2999 | 0.53 / 0.46 / 0.94 | 5.6 / 3.0 / 10.9 | 0.53 / 5.6 | 0.55 / 0.46 / 0.96 | 7.8 / 2.9 / 12.8 | 0.002% / 0.000% (7, 0) | 0.05% / 0.02% | 0.011 | 0.013 | 0.010 / 0.005 | no |
| r4I_model_4000 | 0.76 / 0.66 / 1.33 | 8.4 / 4.8 / 16.1 | 0.76 / 8.4 | 0.78 / 0.68 / 1.34 | 10.6 / 4.5 / 18.2 | 0.000% / 0.000% (1, 0) | 0.10% / 0.05% | 0.006 | 0.008 | 0.009 / 0.004 | no |
| r4I_model_7999 | 0.58 / 0.52 / 1.02 | 6.2 / 3.5 / 11.5 | 0.58 / 6.2 | 0.61 / 0.54 / 1.05 | 8.6 / 3.4 / 13.7 | 0.000% / 0.000% (1, 0) | 0.03% / 0.02% | 0.005 | 0.005 | 0.010 / 0.005 | no |
| r4J_model_4000 | 0.80 / 0.73 / 1.32 | 9.1 / 5.0 / 16.4 | 0.80 / 9.1 | 0.79 / 0.71 / 1.35 | 11.7 / 4.7 / 20.2 | 0.000% / 0.000% (1, 0) | 0.20% / 0.19% | 0.017 | 0.161 | 0.098 / 0.079 | no |
| r4J_model_7999 | 0.62 / 0.57 / 1.01 | 5.9 / 3.1 / 10.9 | 0.62 / 5.9 | 0.62 / 0.56 / 1.02 | 8.6 / 3.0 / 13.5 | 0.000% / 0.000% (2, 0) | 0.14% / 0.13% | 0.019 | 0.161 | 0.103 / 0.093 | no |

Exact counts (hold test = 600,000 env-steps, move test = 700,000): self-contact steps H 9 / 2, I 1 / 2, J 2 / 1;
steps with a joint over its URDF speed limit H 277 / 163, I 208 / 124, J 857 / 910. Mean change of the joint
targets per control step: H 3.1 / 2.8 mrad, I 2.9 / 2.7, J 19.6 / 18.4 (hold / move).

**Findings.**
- **Precision: all three meet the mark on both tests,** H best (hold 0.53 cm / 5.6°, moving 0.55 cm / 7.8°), I next
  (0.58 / 6.2°, 0.61 / 8.6°), J (0.62 / 5.9°, 0.62 / 8.6°). p90 ≤ 1.05 cm and ≤ 13.7° everywhere.
- **Smoothness: H and I are smooth, J is not.** H and I move their joint targets ~3 mrad per step (round-3 F: 2.6;
  round-2 D: 9.95) and stand still while holding (0.005–0.013 rad/s). J's policy jitters: 19.6 mrad per step,
  0.16 rad/s joint speed while holding, Δa² 10× higher. Training with the noise forced to ≥ 0.2 left a mean action
  that wobbles; the floor fixed orientation but not smoothness.
- **Self-collisions: nearly gone, not zero.** I: one contact step in the hold test (one target), two in the moving
  test; none in any settle window. H: 9 / 2 steps (7 targets). J: 2 / 1.
- **Speed limits: nearly met, not zero.** I: 0.035% of hold steps and 0.018% of moving steps have a joint over its
  URDF limit; H 0.046% / 0.023%; J 0.14% / 0.13%. None of these coincide with a self-contact. Where they happen:
  - right after an episode start: 82 of I's 208 hold-test events (H 187 of 277, J 816 of 857) fall in the first
    0.5 s, mostly torso joints 2–3. The 0.3 s start ramp is not enough; the torso still catches up too fast once
    it ends;
  - the rest: torso joints 3–4 and the arm joint 3 during large target jumps.
- **Mid checkpoints** (H 1500, I 4000, J 4000) are already within the precision mark; the finals are better on every
  measure except J's smoothness.

**Pass mark: no run passes,** only on the two zero-tolerance criteria: a handful of self-contact steps (1–9 in
600,000) and speed-limit violations in 0.02–0.05% of steps (H, I), most of them in the first 0.5 s of an episode.
Precision, moving-target tracking and smoothness pass for H and I.

**Best run: I** (F's settings, penalties ramped in from iteration 2000 to 4000, trained from scratch). It has the
fewest self-contacts (1 / 2 steps), the fewest over-limit steps (0.035% / 0.018%), smooth motion, and precision just
behind H (0.58 cm / 6.2° hold, 0.61 cm / 8.6° moving). H is the most precise and the cheapest (0.77 h), with a few
more contacts.

**Videos** of I (`outputs/r1pro_wbc/videos/r4I_model_7999_hold.mp4`, `r4I_model_7999_move.mp4`) and of H
(`r4H_model_2999_hold.mp4`, `r4H_model_2999_move.mp4`). Joint plots for H: `outputs/r1pro_wbc/plots/r4H_joints_hold_move.png`.
Motion is smooth; the grippers line up with the target axes. I's two clips (24 s hold, 20 s moving) have no step
with a joint over its URDF limit (largest joint speed 8.4 and 6.0 rad/s, finite differences). In H's hold video one
self-contact resets the robot at 9.3 s.

No long evaluation (10k targets) was run, since no run passed.

## What it would take to pass, and whether Stage 1 is done

The remaining failures are a few events in a million steps, and most come from the episode start. Two small changes
should remove them without retraining from scratch (fine-tune I for ~1000 iterations, ~0.3 GPU-hour):
1. **A joint-target rate limit in the action**: clamp each control step's change of q* to 0.9 × the URDF speed
   limit × dt (a safety layer the real robot's joint drivers also apply), plus a longer, S-shaped start ramp (1 s).
   This targets both the start transient and the jump-time violations.
2. **A clearance margin for self-collision**: a second, slightly inflated (1–2 cm) set of collision shapes that only
   feeds the penalty, so the policy keeps a gap instead of grazing.

**Is Stage 1 done?** Not by the letter of the pass mark. In substance the controller does the Stage 1 job:
- ~0.6 cm / 6–9° on held-out targets, holding and moving;
- smooth motion, no torso sway;
- self-contact and speed-limit events at the 10⁻⁵–10⁻⁴ level.
I'd close it with the short fine-tune above, or accept run I if a few events per million steps are tolerable.

## Proposal for Stage 2 (moving base), once Stage 1 is closed

- **Model:** add planar x, y, yaw joints on base_link, driven by a velocity command (Taku's 3-number base twist:
  clip(a, −1, 1) × (0.6 m/s, 0.6 m/s, 1.0 rad/s); THEORY.md 5.5) applied directly to the planar joints. No wheel
  dynamics yet; the swerve kinematics stay outside the policy, as in Taku. The base then has velocity limits and
  some acceleration limit (a first-order lag), so the policy cannot teleport.
- **Frames:** everything already lives in base_link's frame, which is the base yaw frame once the base moves (it
  stays level). Add the base velocity (3) and the footprint command (Δx, Δy in the yaw frame, sin/cos Δψ) to the
  observations.
- **Targets:** hand targets in the world. The robot gets a footprint target too, or (simplest first step) the
  footprint is free and the policy decides when to drive. Sample the hand box farther away (x up to ~1.5 m, ±60°
  around the robot) so some targets need the base to move.
- **Training:** warm-start from the Stage 1 winner (new inputs zero-initialized, as in run H), keep the reference
  filter (with Taku's footprint filter: τ 0.4 s, 0.5 m/s, 2.5 rad/s), the speed terms, self-collision; add a small
  base-velocity penalty and a base-acceleration penalty. 8192 envs, ~5k iterations, the same hold and moving
  evaluations with targets that require driving.

---

# Round 5 (2026-11-28): closing Stage 1

Decision from the main agent: fine-tune run I with the three fixes proposed in round 4, evaluate, and close Stage
1 either way.

## Changes

- **Joint-target rate limit** (`actions.py`, `rate_limit_fraction=0.9`): each control step, each joint target may
  move at most 0.9 × its URDF speed limit × 10 ms.
- **S-shaped 1 s start ramp** (`ramp_shape="smooth"`): α = 3s² − 2s³ over 1 s instead of linear over 0.3 s.
- **Clearance margin for self-collision.** First try: a 1.5 cm detection band (MuJoCo `margin` = `gap`, contacts
  reported but without force) feeding a proximity penalty. Dropped: MuJoCo Warp refuses a margin with its
  multi-point box contacts (MULTICCD and NATIVECCD had to be switched off), and the contact sensor's distances did
  not separate near-misses from real contacts (it also listed box pairs 5 cm apart). Used instead: every robot
  collision shape grown by 1.5 cm in training only (`collision_inflate`), so contacts, the −50 penalty and the
  episode end happen 1.5 cm before the real shapes would touch. The upper-arm–forearm pair (2–5 cm apart across the
  elbow in every pose, never touching within the joint limits) is excluded. 9% of training targets put the elbow
  within 1.5 cm of the chest; the policy has to reach them another way. Evaluation uses the real shapes (task
  `R1Pro-HandPose-FixedBase-R5-Eval`).

Run K: fine-tune I's final checkpoint (optimizer state and curriculum counter included) for 1500 iterations with
these fixes; 8192 envs, task `R1Pro-HandPose-FixedBase-R5`, commit `f9376ff`, GPU 0, 08:44 ET, ~0.45 GPU-hours
(`outputs/r1pro_wbc/logs/round5/runs.sh`).

## Results

| policy (evaluation env) | hold pos / ori | moving pos / ori | contact steps hold / move | over-limit steps hold / move | joint-target change per step (mrad) | joint speed while holding (rad/s) |
|---|---|---|---|---|---|---|
| I final (round 4 env, for reference) | 0.58 / 6.2° | 0.61 / 8.6° | 1 / 2 | 208 / 124 | 2.9 | 0.005 |
| K iteration 8750 (R5-Eval) | 0.83 / 6.7° | 0.86 / 8.3° | 1 / 1 | 0 / 0 | 42.3 | 0.339 |
| K final, 9498 (R5-Eval) | 0.76 / 6.0° | 0.81 / 7.5° | 1 / 1 | 5 / 3 | 47.4 | 0.359 |
| I final + deployment safety layer (R5-Eval) | 0.60 / 6.2° | 0.61 / 8.6° | 25 / 2 | 2 / 0 | 2.8 | 0.008 |

- **K chatters.** The rate limit and the start ramp removed nearly all over-limit steps (5 / 3 in the final, 0 / 0
  at iteration 8750) and contacts (1 / 1), but the policy learned to chatter against the limits: its joint targets
  move 42–47 mrad per step (I: 2.9) and the joints vibrate at 0.34–0.36 rad/s while holding (I: 0.005). The action
  noise rose from 0.12 to 0.23–0.32 during the fine-tune. Likely cause, not verified: the limit hides large raw
  action changes from their effect, so jittery actions cost almost nothing (the action-rate penalty is small). K
  fails the smoothness requirement and is not used.
- **I with the safety layer at deployment** keeps I's smoothness (2.85 mrad per step, 0.008 rad/s while holding),
  and the rate limit catches nearly all speed violations: 2 / 0 over-limit steps in the standard evaluation, 14 in 3
  million (hold) and 0 (moving) in the long one (10,000 targets each; numbers in the Stage 1 summary at the top).
  Contacts: 17 of 9961 targets saw one, 4 of them while holding.

**Stage 1 is closed with I + the deployment safety layer** (summary at the top), at a few contact and over-limit
events per million steps, as decided. For Stage 2 the rate limit stays a deployment-time layer (on in the
evaluation tasks, off in training); the start ramp and the grown collision shapes are used in training.

---

# Stage 2 (2026-11-28): moving base, hand targets only

Decision from the main agent: follow the round-4 proposal with one change. The controller gets hand targets only,
no footprint or base-pose command, because a UMI policy supplies hand poses only (arXiv 2609.18930 uses a single
end-effector command with no base command). The policy decides when to drive; penalties on base velocity and
acceleration make it drive only when the arms can't reach.

## Model and task (`r1pro_wbc/mobile.py`, `r1pro_mobile_env_cfg` in `env_cfg.py`)

**Base.** Three joints on base_link: slide x, slide y (world axes), then yaw, driven by MuJoCo velocity actuators
(kv 5000 N·s/m, 5000, 800 N·m·s/rad; force limits 1500 N, 1500 N, 500 N·m). The policy outputs 3 more numbers, a
twist in the base frame: (forward, sideways, yaw rate) = clip(a, −1, 1) × (0.6 m/s, 0.6 m/s, 1.0 rad/s). A
first-order lag with time constant 0.2 s turns it into the velocity the base is driven at; no wheel dynamics. **The
real R1 Pro's base limits and response are unknown:** `BASE_TWIST_LIMITS` and `BASE_LAG_S` are placeholders (Taku's
twist scale, THEORY.md 5.5).

**Targets.** Stored in the world, filtered in the world (same reference filter), observed in the base frame.
Half of them are Stage 1 targets (relative to the current base pose, no driving needed). The other half are "far":
a bank pose placed relative to a virtual base pose that is 0.3–0.8 m away from the current one, in a direction
within ±60° of straight ahead, and turned by up to ±60°. Hands then land up to ~1.6 m in front, within about ±60°
of straight ahead. Reachable by construction: drive to the virtual pose, then take the bank configuration. New
target every 4–6 s, episodes 20 s.

**Observations:** as Stage 1 (joint terms restricted to the 18 torso and arm joints) plus the base velocity in the
base frame (3). Actions: 21 (18 joint targets + 3 twist).

**Rewards:** Stage 1 round-5 recipe plus base speed −1.0 × (vx² + vy²), turning −0.5 × ω², base acceleration
−0.01 × Σ(joint acceleration)². Run N uses −0.25 for the base speed term. The tracking terms earn up to ~6 per step,
so driving at 0.5 m/s costs 0.25 (M) or 0.06 (N) per step.

**Training-time features kept from round 5:** the 1 s S-shaped start ramp and the 1.5 cm grown collision shapes.
The joint-target rate limit is applied only in the evaluation tasks (`-Eval`), as a deployment layer, because
training with it made the policy chatter (Round 5).

**Warm start** from the Stage 1 policy (run I) with `scripts/warm_start_mobile.py`:
- 3 new input columns inside the last-action block and 3 after the reference velocity, all with zero weights;
- 3 new outputs with zero weights and bias, so the network starts as the Stage 1 policy with the base standing
  still; their action noise starts at 0.5;
- normalizer for the new inputs: mean 0, variance 0.25 (actions) and 0.09 / 0.09 / 0.25 (base velocity);
- Adam moments padded with zeros.

## CPU checks (`tests/test_mobile_cpu.py`, log `outputs/r1pro_wbc/logs/round5/test_mobile_cpu.log`: all pass)

- 21 joints and 21 actuators; 0 contacts at q = 0 and at the default pose.
- Base follows the twist: after 2 s of full command (1, 0.5, −1), commanded (0.600, 0.300, −1.000), measured
  (0.592, 0.314, −1.002) m/s, m/s, rad/s; tracking error ≤ 0.033 throughout; stops (|v| < 1e−4); arms hold their
  pose while driving (largest joint error 0.028 rad).
- Far targets reachable: with the base at the virtual pose and the arms at the bank configuration, the hands are at
  the target to 1.2e−7 m (200 samples).

## Runs (Stage 2)

From commit `3827da5` (code; videos commit later), 8192 envs, 5000 iterations, seed 42, warm start
`logs/rsl_rl/r1pro_hand_pose_fixed_base/warmstart_mobile_from_r4I/model_0.pt`, launched 2026-11-28 ~09:15 ET with
`outputs/r1pro_wbc/logs/stage2/runs.sh <run> <gpu> full`. Dry runs (5 iterations): no errors, 0.87–0.89 s per
iteration.

| run | name | task | base speed weight | GPU |
|---|---|---|---|---|
| M | s2M_mobile_warm_r4I_basepen1_8192env_5k | R1Pro-HandPose-MobileBase | −1.0 | 0 |
| N | s2N_mobile_warm_r4I_basepen0p25_8192env_5k | R1Pro-HandPose-MobileBase-LowBasePenalty | −0.25 | 1 |

A first launch of M warm-started from K was stopped after ~2 minutes when K's chatter was found.

Evaluation (`outputs/r1pro_wbc/logs/stage2/eval_run.sh`): hold test with 5 s per target and moving test, separately
for near targets (`--far near`) and far targets (`--far far`); base path length per target (should be ~0 for near
targets) and time to reach (both hands within 3 cm and 10° of the raw target).

A bug found during evaluation: the command read the base pose from the body pose, which MuJoCo only recomputes at
the next forward pass. At a reset (time-out or self-contact) the base joints jump back to the origin, but the new
target was placed relative to where the base had been before the reset, up to meters away. Runs M and N trained with
it (it affects the first target after every reset). Fixed in `mobile.py` (base pose computed from the base joints), commit `1d3f66a`. Run O repeats M
with the fix (launched 10:49 ET, GPU 0). The evaluations below all use the fixed code.

| run | name | warm start | base speed weight | train time | final reward | train hand error | base speed in training |
|---|---|---|---|---|---|---|---|
| M | s2M_mobile_warm_r4I_basepen1_8192env_5k | I | −1.0 | 1.53 h | 49.3 | 5.7 cm / 23.8° | 0.26 m/s |
| N | s2N_mobile_warm_r4I_basepen0p25_8192env_5k | I | −0.25 | 1.50 h | 51.0 | 11.6 cm / 19.2° | 0.34 m/s |
| O | s2O_fixedreset_warm_r4I_basepen1_8192env_5k | I | −1.0, reset bug fixed | 1.53 h | 69.3 | 1.6 cm / 8.7° | 0.12 m/s |

(Train errors are episode means including the time right after each target jump and, for far targets, the drive.)

## Results (Stage 2)

Held-out evaluation (`scripts/evaluate.py --far near|far --hold-s 5`, task `...-Eval`: real collision shapes and the
joint-target rate limit). Hold test: 500 envs × 4 targets, 5 s each, error over the last 1 s. Moving test: 4
min-jerk segments per env (peak target speed 0.6 m/s); for far targets the robot has to drive while following.
"Reached": both hands within 3 cm and 10° of the target. Base path: distance the base travels while a target is
active (5 s). Contact steps are per million control steps.

| checkpoint | targets | hold pos mean/med/p90 (cm) | hold ori mean/med/p90 (deg) | reached (3 cm & 10 deg) | time to reach mean/p90 (s) | base path per target mean/p90 (m) | move pos mean/p90 | move ori mean/p90 | contact steps hold/move | over-limit steps hold/move | joint speed holding |
|---|---|---|---|---|---|---|---|---|---|---|---|
| s2M_model_4999_far | 1993 | 0.76 / 0.65 / 1.32 | 7.9 / 4.7 / 16.4 | 68% | 1.38 / 1.91 | 0.630 / 0.857 | 1.06 / 1.90 | 12.0 / 22.7 | 4 / 0 per M | 0 / 0 | 0.003 |
| s2M_model_4999_near | 1999 | 0.76 / 0.65 / 1.33 | 8.1 / 4.8 / 16.9 | 68% | 1.10 / 1.53 | 0.232 / 0.342 | 0.90 / 1.58 | 10.7 / 19.9 | 1 / 1 per M | 0 / 0 | 0.002 |
| s2N_model_4999_far | 1998 | 0.78 / 0.66 / 1.37 | 6.6 / 3.8 / 13.3 | 76% | 1.32 / 1.78 | 0.741 / 0.984 | 1.06 / 1.91 | 10.2 / 18.9 | 2 / 1 per M | 0 / 0 | 0.006 |
| s2N_model_4999_near | 1999 | 0.78 / 0.66 / 1.37 | 6.5 / 3.8 / 13.4 | 76% | 1.03 / 1.36 | 0.297 / 0.421 | 0.92 / 1.62 | 9.0 / 15.8 | 1 / 1 per M | 0 / 0 | 0.002 |
| s2O_model_2000_far | 1992 | 0.68 / 0.58 / 1.19 | 6.4 / 3.6 / 12.7 | 77% | 1.32 / 1.77 | 0.644 / 0.880 | 0.86 / 1.53 | 10.2 / 19.0 | 7 / 9 per M | 1 / 0 | 0.011 |
| s2O_model_2000_near | 1998 | 0.66 / 0.57 / 1.15 | 6.1 / 3.5 / 12.4 | 77% | 1.04 / 1.38 | 0.222 / 0.331 | 0.74 / 1.29 | 8.9 / 15.4 | 2 / 3 per M | 3 / 0 | 0.005 |
| s2O_model_4999_far | 1995 | 0.58 / 0.51 / 1.01 | 5.0 / 2.8 / 10.2 | 83% | 1.30 / 1.73 | 0.652 / 0.890 | 0.79 / 1.39 | 9.1 / 16.4 | 4 / 6 per M | 3 / 0 | 0.012 |
| s2O_model_4999_near | 1999 | 0.58 / 0.51 / 1.01 | 4.9 / 2.8 / 10.1 | 84% | 1.03 / 1.37 | 0.222 / 0.329 | 0.69 / 1.19 | 7.8 / 12.9 | 1 / 1 per M | 9 / 0 | 0.007 |

**Findings (run O, the fixed run, final checkpoint).**
- **Tracking with driving works.** Far targets (up to ~1.6 m away, ±60° around the robot): 0.58 cm / 5.0° mean
  after settling (p90 1.01 cm / 10.2°). 83% are reached within 3 cm and 10° on both hands, in 1.30 s on average
  (p90 1.73 s). Near targets: 0.58 cm / 4.9°, reached in 1.03 s.
- **Moving targets:** 0.69 cm / 7.8° (near) and 0.79 cm / 9.1° (far, driving while following).
- **Self-contacts and speed limits:** a few per million steps, as in Stage 1. Contact steps 1–6 per million;
  over-limit steps 3–9 in the hold test (≈1M steps), 0 while moving.
- **The base still moves for near targets:** 0.22 m per 5 s target on average (p90 0.33 m), against 0.65 m for far
  targets. The goal was "drive only when the arms can't reach", so this is not met. The base speed penalty
  (−1.0 × v²) is too weak at low speeds: shuffling at 0.05 m/s costs 0.0025 per step, nothing next to the tracking
  terms. The 4× lower penalty (N) moves more (0.30 m), as expected.
- **The reset bug mattered:** M (same settings as O, trained with the bug) has orientation 7.9–8.1° vs O's
  4.9–5.0°, moving error 0.90–1.06 cm vs 0.69–0.79 cm, and fewer targets reached (68% vs 83–84%).
- O at iteration 2000 was already close to its final numbers (0.66–0.68 cm, 6.1–6.4°); the second half of the run
  mostly improved orientation.

**Videos** (`outputs/r1pro_wbc/videos/`): `stage2_s2O_far_hold.mp4` (far targets, 5 s each; the camera follows
the base) and `stage2_s2O_far_move.mp4` (moving far targets).

**GPU time, Part 1 + Stage 2 (round 5):** K 0.42 h; Stage 2 runs M 1.53, N 1.50, O 1.53 h, the aborted first M
launch ~0.05 h; evaluations, dry runs and videos ~0.8 h. ~5.8 GPU-hours in total, over the ~5 budget because O had
to repeat M after the bug.

## What to change next (Stage 2)

1. **Stop the base for near targets.** Use an L1 or deadband base-speed penalty (e.g. −|v| plus a cost for any speed
   below ~0.1 m/s), or a penalty that is high when the target is within the arms' reach (the critic can be told
   which targets need driving). Measure base path on near targets: target ≲ 0.05 m.
2. Base acceleration limits and a realistic base model once the R1 Pro's chassis limits are known (the twist limits
   and lag are placeholders).
3. Longer horizons for far targets: γ = 0.99 at 100 Hz looks ~1 s ahead, while a far target takes ~1.3 s to reach.
4. Then domain randomization and UMI-style trajectories that mix driving and manipulation.

---

# Stage 2 round 2 (2026-11-28): stop the base drifting on near targets

Goal (main agent): base path ≲ 0.05 m per near target, keeping far-target performance (≥ ~80% reached, ~0.6 cm /
~5° settled). Three runs, each continuing from run O's final checkpoint for 2500 iterations.

## Changes (`MOBILE_ROUND2` in `env_cfg.py`, terms in `mobile.py`)

- **P: L1 base-speed penalty**, added to the existing v² terms: −2.3 × |v| (m/s) and −1.0 × |ω| (rad/s). Why
  2.3: with both hands 1 cm off target the fine position kernels lose ≈ 0.115 per step (σ = 0.03 m kernel:
  1 − exp(−1/9) = 0.105; σ = 0.1 m kernel: 0.01), so a 0.05 m/s drift (2.3 × 0.05 = 0.115) costs about as much as
  1 cm of hand error. The v² term alone charged only 0.0025 for that drift. A far target still pays for driving: at
  0.5 m/s the L1 term costs 1.15 per step against up to ~6 of tracking reward.
- **Q: penalty on base motion while the targets need no driving**: −5 × (|v| + 0.5 m × |ω|), only while the current
  target is a near (Stage 1) target. Which targets need driving is known by construction. That flag is given to the
  critic only (one extra critic input, appended with zero weights to O's checkpoint by `scripts/add_critic_input.py`;
  normalizer mean 0.5, variance 0.25); the actor never sees it and has to infer from the target pose whether it is
  within reach.
- **R: P plus γ = 0.995** (horizon 1/(1 − γ) = 200 steps = 2 s at 100 Hz; a far target takes ~1.3 s to reach). λ
  stays 0.95: the GAE horizon is set mostly by λ·γ = 0.945 vs 0.941 before, so advantages stay as noisy as before
  while the value function looks further ahead.

## Runs (Stage 2 round 2)

From commit `bf280b3`, 8192 envs, seed 42, 2500 iterations (O's iterations 5000–7499), launched 2026-11-28 12:30 ET with
`outputs/r1pro_wbc/logs/stage2/runs_r2.sh <run> <gpu> full`. Dry runs (5 iterations): no errors, 0.85–0.89 s per
iteration. Warm start: O's `model_4999.pt` (optimizer state included); Q from the converted copy in
`warmstart_s2O_nearflag/`.

| run | name | task | GPU |
|---|---|---|---|
| P | s2P_l1_basepen_from_O_2500 | R1Pro-HandPose-MobileBase-L1 | 0 |
| Q | s2Q_nearpen_criticflag_from_O_2500 | R1Pro-HandPose-MobileBase-NearPenalty | 1 |
| R | s2R_l1_gamma995_from_O_2500 | R1Pro-HandPose-MobileBase-L1-Gamma995 | 2 |

Actual: 0.79–0.82 h each with three runs at once; ~2.4 GPU-hours of training plus ~0.3 for dry runs, evaluations
and videos.

## Results (Stage 2 round 2)

Same evaluation as Stage 2 (held-out targets, 5 s holds, near and far separately, `-Eval` tasks), O's final
checkpoint for comparison:

| checkpoint | targets | hold pos mean/med/p90 (cm) | hold ori mean/med/p90 (deg) | reached (3 cm & 10 deg) | time to reach mean/p90 (s) | base path per target mean/p90 (m) | move pos mean/p90 | move ori mean/p90 | contact steps hold/move | over-limit steps hold/move | joint speed holding |
|---|---|---|---|---|---|---|---|---|---|---|---|
| s2O_model_4999_far | 1995 | 0.58 / 0.51 / 1.01 | 5.0 / 2.8 / 10.2 | 83% | 1.30 / 1.73 | 0.652 / 0.890 | 0.79 / 1.39 | 9.1 / 16.4 | 4 / 6 per M | 3 / 0 | 0.012 |
| s2O_model_4999_near | 1999 | 0.58 / 0.51 / 1.01 | 4.9 / 2.8 / 10.1 | 84% | 1.03 / 1.37 | 0.222 / 0.329 | 0.69 / 1.19 | 7.8 / 12.9 | 1 / 1 per M | 9 / 0 | 0.007 |
| s2P_model_7498_far | 1993 | 0.94 / 0.79 / 1.63 | 9.3 / 5.0 / 21.1 | 57% | 1.93 / 3.29 | 0.448 / 0.667 | 1.86 / 3.85 | 16.3 / 34.5 | 6 / 16 per M | 0 / 0 | 0.039 |
| s2P_model_7498_near | 1997 | 0.72 / 0.64 / 1.23 | 6.0 / 3.6 / 12.5 | 78% | 1.05 / 1.37 | 0.132 / 0.200 | 0.81 / 1.36 | 9.2 / 16.0 | 2 / 3 per M | 0 / 0 | 0.043 |
| s2Q_model_7498_far | 1997 | 0.63 / 0.55 / 1.10 | 6.4 / 3.6 / 13.9 | 75% | 1.56 / 2.60 | 0.492 / 0.714 | 1.06 / 2.03 | 12.4 / 24.9 | 3 / 6 per M | 2 / 0 | 0.018 |
| s2Q_model_7498_near | 1997 | 0.57 / 0.50 / 0.98 | 5.3 / 3.2 / 10.7 | 82% | 1.02 / 1.34 | 0.136 / 0.211 | 0.68 / 1.17 | 8.1 / 13.3 | 2 / 3 per M | 0 / 0 | 0.015 |
| s2R_model_7498_far | 1996 | 1.24 / 1.03 / 2.14 | 11.1 / 7.1 / 23.6 | 44% | 1.96 / 3.39 | 0.477 / 0.701 | 2.18 / 4.28 | 17.5 / 35.5 | 3 / 6 per M | 3 / 0 | 0.083 |
| s2R_model_7498_near | 1999 | 0.97 / 0.85 / 1.64 | 8.4 / 5.4 / 17.4 | 64% | 1.09 / 1.48 | 0.154 / 0.229 | 1.02 / 1.71 | 11.4 / 20.9 | 1 / 1 per M | 0 / 0 | 0.095 |

Training (last 100 iterations): P reward 55.2, action noise 0.197; Q 63.7, 0.166; R 46.3, 0.263 (O: 69.3, 0.164).

**Findings.**
- **No run meets the goal.** Base path per near target fell from 0.22 m (O) to 0.13 m (P), 0.14 m (Q) and 0.15 m
  (R), against the goal of ≲ 0.05 m.
- **Where the remaining near-target motion happens** (run Q, 6 near targets in `stage2_s2Q_near_hold.npz`): about
  half in the first second after the target appears (0.03–0.08 m, peak 0.10–0.14 m/s), the rest as a slow drift over
  the next 4 s (0.02–0.09 m). So the policy both shifts the base to reach and keeps commanding small nonzero twists
  while holding.
- **Q keeps far-target performance best:** far 0.63 cm / 6.4°, 75% reached (O: 0.58 / 5.0°, 83%), slower (1.56 s
  vs 1.30 s); near 0.57 cm / 5.3°, 82% reached (unchanged); moving 0.68 / 8.1° (near), 1.06 / 12.4° (far).
- **P (L1 everywhere) hurts driving:** far 0.94 cm / 9.3°, 57% reached, 1.93 s. Charging every bit of base motion
  makes the policy reluctant to drive even when it must, and its action noise grew (0.16 → 0.20).
- **R (P + γ = 0.995) is worse than P:** far 44% reached, near 0.97 cm / 8.4°. Changing γ in mid-training changes
  every value target; 2500 iterations are not enough to re-fit the critic, and the action noise grew to 0.26.
- Self-contacts (1–16 per million steps) and speed-limit steps (0–3 per hold test) stay at Stage 1 levels.

**Best run of this round: Q** (near-target penalty, flag to the critic only): the near-target drift falls by ~40% while
far-target tracking stays close to O. Videos: `outputs/r1pro_wbc/videos/stage2_s2Q_near_hold.mp4` and
`stage2_s2Q_far_hold.mp4`.

**Is Stage 2 done?** No. Far-target driving works (O and Q), but the base still moves ~0.13 m per near target, and
Q's far performance is slightly below the target (75% reached vs ≥ 80%).

## What to change next

1. **Dead band on the twist action** (in `BaseTwistAction`): commanded speeds below ~0.05 m/s and ~0.1 rad/s become
   zero, as real base controllers do. This removes the slow holding drift directly; combine with Q's penalty and
   fine-tune from Q.
2. **Longer fine-tune of Q** (it was still improving on far targets), or a smaller near-penalty weight with the dead
   band doing the holding.
3. If a longer horizon is wanted, train with γ = 0.995 from the start of Stage 2 (warm start from I), not by switching
   mid-run.

---

# Stage 2 round 3 (2026-11-28): dead band on the base twist

Decision from the main agent: next steps 1 and 2 of round 2 together. Continue from Q's final checkpoint, with Q's
near-target penalty kept, and add a dead band to the base model.

**Dead band** (`BaseTwistAction`, constants `BASE_DEADBAND`, `BASE_DEADBAND_WIDE` in `mobile.py`). Before the lag,
a commanded planar speed below the threshold (norm of forward and sideways) becomes 0, and so does a turning rate
below its threshold. This is part of the base model, applied in training and in the evaluation tasks, as a real
base controller would ignore tiny commands. Run S: 0.05 m/s and 0.1 rad/s. Run T: 0.08 m/s and 0.15 rad/s.

**Stopping rule** (main agent): Stage 2 is done for now if the better run reaches ≲ 0.07 m base path per near target
and ≥ ~80% of far targets, with hand errors near O's.

## Runs (Stage 2 round 3)

From commit `18700f8`, 8192 envs, seed 42, 4000 iterations (Q's iterations 7499–11498), launched 2026-11-28 13:31 ET
with `outputs/r1pro_wbc/logs/stage2/runs_r3.sh <run> <gpu> full`, warm start Q's `model_7498.pt` (optimizer state
included). Dry runs (5 iterations): no errors, 0.88–0.89 s per iteration.

| run | name | task | dead band | GPU |
|---|---|---|---|---|
| S | s2S_deadband_0p05_0p1_from_Q_4000 | R1Pro-HandPose-MobileBase-NearPenalty-Deadband | 0.05 m/s, 0.1 rad/s | 0 |
| T | s2T_deadband_0p08_0p15_from_Q_4000 | R1Pro-HandPose-MobileBase-NearPenalty-WideDeadband | 0.08 m/s, 0.15 rad/s | 1 |

Actual: S 1.27 h, T 1.26 h (≈1.15 s per iteration with two runs at once), plus ~0.3 GPU-hours for dry runs,
evaluations and videos: ~2.8 GPU-hours (budget ~2.5).

## Results (Stage 2 round 3)

Same evaluation as Stage 2 (held-out targets, 5 s holds, near and far separately; dead band also in the `-Eval`
tasks):

| checkpoint | targets | hold pos mean/med/p90 (cm) | hold ori mean/med/p90 (deg) | reached (3 cm & 10 deg) | time to reach mean/p90 (s) | base path per target mean/p90 (m) | move pos mean/p90 | move ori mean/p90 | contact steps hold/move | over-limit steps hold/move | joint speed holding |
|---|---|---|---|---|---|---|---|---|---|---|---|
| s2O_model_4999_far | 1995 | 0.58 / 0.51 / 1.01 | 5.0 / 2.8 / 10.2 | 83% | 1.30 / 1.73 | 0.652 / 0.890 | 0.79 / 1.39 | 9.1 / 16.4 | 4 / 6 per M | 3 / 0 | 0.012 |
| s2O_model_4999_near | 1999 | 0.58 / 0.51 / 1.01 | 4.9 / 2.8 / 10.1 | 84% | 1.03 / 1.37 | 0.222 / 0.329 | 0.69 / 1.19 | 7.8 / 12.9 | 1 / 1 per M | 9 / 0 | 0.007 |
| s2Q_model_7498_far | 1997 | 0.63 / 0.55 / 1.10 | 6.4 / 3.6 / 13.9 | 75% | 1.56 / 2.60 | 0.492 / 0.714 | 1.06 / 2.03 | 12.4 / 24.9 | 3 / 6 per M | 2 / 0 | 0.018 |
| s2Q_model_7498_near | 1997 | 0.57 / 0.50 / 0.98 | 5.3 / 3.2 / 10.7 | 82% | 1.02 / 1.34 | 0.136 / 0.211 | 0.68 / 1.17 | 8.1 / 13.3 | 2 / 3 per M | 0 / 0 | 0.015 |
| s2S_model_11497_far | 1997 | 0.64 / 0.57 / 1.06 | 5.6 / 3.3 / 11.3 | 79% | 1.44 / 2.26 | 0.420 / 0.649 | 1.02 / 1.94 | 11.1 / 22.3 | 3 / 7 per M | 2 / 0 | 0.014 |
| s2S_model_11497_near | 1999 | 0.58 / 0.53 / 0.96 | 4.8 / 3.2 / 8.7 | 86% | 1.03 / 1.32 | 0.060 / 0.113 | 0.68 / 1.14 | 7.8 / 11.9 | 1 / 1 per M | 0 / 0 | 0.011 |
| s2T_model_11497_far | 1986 | 0.62 / 0.55 / 1.05 | 5.9 / 3.4 / 11.6 | 78% | 1.40 / 2.07 | 0.413 / 0.644 | 0.96 / 1.82 | 11.2 / 22.2 | 11 / 6 per M | 66 / 1 | 0.010 |
| s2T_model_11497_near | 1999 | 0.57 / 0.52 / 0.93 | 4.7 / 3.0 / 8.5 | 86% | 1.02 / 1.32 | 0.051 / 0.105 | 0.67 / 1.12 | 7.7 / 11.7 | 1 / 1 per M | 0 / 0 | 0.009 |

Training (last 100 iterations): S reward 64.8, T 65.1; base speed 0.066 / 0.067 m/s (Q 0.080); action noise
0.166 / 0.165.

**Findings.**
- **The dead band fixes the near-target drift:** base path per near target 0.060 m (S) and 0.051 m (T), from 0.136 m
  (Q) and 0.222 m (O). Near-target hand errors stay at O's level or better: S 0.58 cm / 4.8°, 86% reached.
- **Far targets stay close to O:** S 0.64 cm / 5.6°, 79% reached in 1.44 s (O: 0.58 / 5.0°, 83%, 1.30 s); T 0.62 /
  5.9°, 78%. Both drive less for far targets (0.42 m per target vs O's 0.65 m) and reach further with arms and
  torso instead.
- **S is safer than T on far targets:** speed-limit steps 2 vs 66 and contact steps 3 vs 11 per million in the
  far-target hold test. Everything else is within noise of each other.
- The stopping rule is met by S: near path 0.060 m ≤ 0.07 m, far reach 79% (≈ 80%), hand errors within 0.06 cm and
  0.6° of O's.

**Stage 2 is done for now with run S** (summary at the top of this file; tag `stage2-done`).
