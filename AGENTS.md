# AGENTS.md

Context, decisions and status for agents (and people) working in this repo. Keep it current.

## Goal
Train a whole-body controller (WBC) for the Galaxea R1 Pro with PPO in mjlab, so the robot
can track arbitrary end-effector poses (e.g. gripper poses output by a UMI policy). The
design follows Dyna Robotics' Taku RL whole-body controller (the "X Post", confirmed with
the user on 2026-10-26).

## Working agreement
- 2026-11-24: the user made this agent the main agent for the task. **Theory first:** no implementation and
  no GPU work until the user says the theory lessons are done.
- Teaching follows `/mnt/efs/rohingarg/cri/HOW_TO_TEACH_ME.md`: all theory goes in `docs/THEORY.md`, one lesson at
  a time; follow-ups edit that doc (chat gets a 2–5 line note of what changed). Lesson code in `docs/lessons/`
  (CPU only). The user knows RL and PPO; not robotics or simulation.
- Commit regularly so changes are easy to revert.
- Run long jobs in the background, log to files, and report back.
- `docs/theory_tutor_prompt.md` (older) is a prompt for a separate tutor chat; `docs/THEORY.md` replaces it as the
  main teaching material.

## Layout
| Path | What |
|---|---|
| `setup/` | Install, environment checks, first URDF load, G1 smoke run (see README.md) |
| `docs/` | `THEORY.md` (lessons), `papers.md` (paper notes), `lessons/` (lesson code) |
| `mjlab/` | Clone of github.com/mujocolab/mjlab (git-ignored). **Don't edit it.** |
| `galaxea_urdf/` | Clone of github.com/userguide-galaxea/URDF (git-ignored). R1 Pro: `R1Pro/urdf_r1pro_g1z_2026/urdf/r1pro_2026.urdf` |
| `outputs/` | Generated renders and MJCF (git-ignored) |
| `scratch/` | Throwaway work and downloaded references (git-ignored) |

Our own code will live in a package in this repo (e.g. `r1pro_wbc/`: robot asset, task
config, MDP terms), registered as a task with mjlab.

## How to run
- In `mjlab/`, always use `uv run --no-sync ...`. A plain `uv run` re-syncs without the
  `cu130` extra and replaces the CUDA torch build.
- Headless rendering: `MUJOCO_GL=egl`.
- Training example:
  `CUDA_VISIBLE_DEVICES=<gpu> MUJOCO_GL=egl uv run --no-sync train <Task> --env.scene.num-envs 4096 --agent.max-iterations N --agent.logger tensorboard --agent.run-name NAME --video False`.
  Logs go to `mjlab/logs/rsl_rl/<experiment>/`.
- Environment: torch 2.14+cu130, mujoco 3.16, mujoco_warp, warp 1.18, rsl-rl-lib 5.5.1.

## Machine gotchas (shared 8× H100 box)
- Run `nvidia-smi` before using a GPU and set `CUDA_DEVICE_ORDER=PCI_BUS_ID`. GPU 6 belongs
  to the user's RoboTwin agent, and other GPUs are often used by other people. Never kill
  anyone else's processes; ask the user.
- Don't touch `/mnt/efs/rohingarg/cri/robotwin-posttrain/` (a separate assignment run by a
  separate agent).
- /mnt/efs is slow: cold imports take ~1 min, installs take tens of minutes. It can throw a
  one-off `Input/output error`; retry before assuming corruption. `/mnt/nvme` is fast local
  disk.
- Install packages with `uv pip install`. If pip's CodeArtifact token returns a 401, ask the
  user to refresh it.
- The HF token is in `~/.cache/huggingface/token`; pass it as `HF_TOKEN` if needed. Never
  print `env` unfiltered.

## Reference design: Taku (HF Space `VectorW/dyna-taku-parody`)
- It's a browser MuJoCo demo, not training code. `js/wbc.js` says it's a line-for-line port of
  Taku's `mdp.py`; `model/wbc/policy.json` holds the network metadata.
- It's marked "INTERNAL USE ONLY (Dyna-derived model and data)": use it as a design reference
  only. Downloaded copies stay in `scratch/` and are never committed; don't reuse its
  assets or data.
- `docs/THEORY.md` Lesson 5, `docs/lessons/lesson5_taku.py` and the build code quote numbers from these files
  (gains, layout, filter values). The user decided on 2026-11-28 that this stays public: the Taku material comes from
  a public HF Space, so quoting it in this public repo is fine. Don't scrub it.
- The downloaded files themselves (`scratch/taku_ref/`) stay uncommitted.

## Remote
- GitHub: `gargrohin/whole-body-controller-basics` (**public**), remote `origin` =
  `git@github-personal:gargrohin/whole-body-controller-basics.git`. First push 2026-11-28 (main + tag `stage1-done`).
- Commits use the gargrohin noreply identity (set in this repo's git config) and have NO "Co-Authored-By: Claude"
  line (user, 2026-11-28; history rewritten). Never commit secrets, tokens, S3
  paths or company-internal names; checkpoints, videos and logs stay git-ignored.
- Policy: MLP 172 → 512 → 256 → 128 → 21 with ELU, an observation normalizer, 100 Hz
  control, about 12.5k iterations.
- Observations: references, reference velocities, the robot's matching body poses, joint
  positions and velocities, base velocities, gravity, and the last action. All are in the
  base yaw frame.
- Commands: chest pose, hand poses, elbow positions, base footprint (x, y, yaw).
- Actions: 18 joint targets (4 torso at scale 0.3, 14 arm at 0.5) plus a 3-number base
  twist.
- The reward function isn't public.

## R1 Pro facts (2026 URDF, first MuJoCo load)
- 28 DoF and 92.8 kg:
  - chassis: 6 (3 swerve modules, each a steer joint plus a continuous wheel joint);
  - torso: 4 (`torso_joint1-3` pitch, `torso_joint4` yaw);
  - arms: 2 × 7;
  - grippers: 4 prismatic fingers.
- Problems to fix in the training MJCF:
  - 43 full-mesh collision geoms (~400k vertices), too slow for MuJoCo Warp;
  - gripper finger limits are 0/0;
  - two IMU bodies are nearly massless.
- Loading needs the `package://` paths rewritten plus an injected `<compiler meshdir=...
  balanceinertia="true"/>` (see `setup/load_r1pro_urdf.py`).

## Real robot: what the public docs say (checked 2026-11-28)
Galaxea's user guide (userguide-galaxea.github.io/Product_User_Guide/) has pages for the **R1**, not the R1 Pro.
The R1 Pro pages return 404. Everything below is from the R1 pages and may differ on the R1 Pro (7-DoF arms instead
of the R1's 6, different arm model). Third-party spec sites (humanoid.guide, aiwiki.ai) list the R1 Pro at 26 DoF
(6 chassis, 4 torso, 2×7 arm), 1.5 m/s chassis speed, 3.5 kg rated / 5 kg max per arm, 96 kg.
- **Arms, low level:** `/motion_control/control_arm_left|right`, message `hdas_msg::motor_control` with per-joint
  `p_des`, `v_des`, `kp`, `kd`, `t_ff` (feedforward torque) and `mode`. So the robot accepts joint position targets
  with our own stiffness/damping gains, which matches our action design (joint targets + PD). Not documented: the
  control rate, kp/kd units or ranges, what `mode` does, arm joint ranges and torque limits (the URDF has them).
  Higher-level paths: `/motion_target/target_joint_state_arm_*` (JointState, through a joint-tracker node) and an
  end-effector pose topic marked "coming soon".
- **Torso:** `/motion_control/control_torso`, same message type (4 joints); also a JointState target topic with
  speed limit 1.5 per joint (units not stated). Motor torque rated 108 N·m, max 304 N·m.
- **Chassis:** velocity commands `/motion_target/target_speed_chassis` (Twist: vx, vy, wz), limits ±1.5 m/s (x, y),
  ±3 rad/s; acceleration limits settable via `/motion_target/chassis_acc_limit`, max 2.5 m/s² (x), 1.0 m/s² (y),
  3 rad/s². Our Stage 2 placeholders (0.6 m/s, 1 rad/s, 0.2 s lag, no acceleration limit) are more conservative;
  Stage 3 should add acceleration limits.
- **Gripper (R1's G1):** stroke 0–100 mm, 100 N; `/motion_control/position_control_gripper_*` (Float32, mm).
- **Feedback:** `/hdas/feedback_arm_*` (position, velocity, effort), `/hdas/feedback_torso`, `/hdas/feedback_chassis`
  (wheel angles and speeds), IMUs on chassis and torso; no odometry topic documented; rates not documented.
- **Software:** Ubuntu 20.04, ROS Noetic, SDK at github.com/userguide-galaxea/R1_SDK; the R1 docs also have an Isaac
  Lab simulation tutorial (not read).
- **Still unknown, needed for Stage 3:** whether the user's team has an R1 Pro; R1 Pro-specific docs/SDK; control
  rate; motor armature; R1 Pro gripper travel.

## Plan
Agreed in principle; each step still gets approved individually.
1. A training MJCF: simplified collision geoms, position actuators, fixed gripper limits,
   and the base as planar x/y/yaw joints driven by a twist command.
2. The mjlab task:
   - an FK-based reachable target sampler;
   - Taku-style commands and observations;
   - tracking rewards plus regularizers;
   - terminations and domain randomization.
3. Train in stages: arms with a fixed base → add the torso → add the base. 4096 envs on one
   GPU.
4. Evaluate on held-out poses, then UMI-style trajectories, with videos.

## Status
- 2026-10-23:
  - mjlab verified on the H100s: the G1 velocity task trained 1500 iterations × 4096 envs in
    ~24 min (~0.8 s/iteration).
  - The R1 Pro URDF loads in MuJoCo.
- 2026-10-26:
  - The user confirmed the reference design is Dyna's Taku controller.
  - Added the tutor prompt and this file; first commit.
  - Next: study `wbc.js` and `policy.json` and walk the user through them, then step 1.
- 2026-11-24:
  - User handed the task over (main agent), theory first. Wrote `docs/THEORY.md` (lesson plan, reading list,
    Lesson 1: joints, poses, FK, IK, with numbers from `docs/lessons/lesson1_kinematics.py`).
  - Paper notes for the 7 assigned papers in `docs/papers.md`. X post not fetchable (HTTP 402).
  - Next: the user reads Lesson 1; answer follow-ups in the doc; then Lesson 2 (motors and PD control).
- 2026-11-25:
  - User asked for all lessons at once (reads offline, asks follow-ups as they go). Wrote Lessons 2–7 in
    `docs/THEORY.md`, with scripts `docs/lessons/lesson2_pd.py`, `lesson3_sim.py`, `lesson5_taku.py` (CPU).
  - Findings that matter for the build (all in the lessons):
    - explicit PD blows up on this model (light wrist links, strongly coupled torso joints 1–3); use MuJoCo
      position actuators + implicitfast (mjlab default) and add armature (R1 Pro value unknown; 0.01 kg·m² stand-in);
    - torso kp=4000 with the URDF's 100 N·m limit saturates easily;
    - the URDF's mesh collision geoms overlap at q=0 (35 contacts, up to 12.5 cm), 8.3k vs 77k CPU steps/s with
      contacts on/off;
    - open question: what the real R1 Pro low-level interface accepts (joint position targets with our gains at
      100 Hz? base twist?) — check Galaxea's SDK before fixing the action space.
  - Next: answer the user's follow-ups by editing THEORY.md.
- 2026-11-26 (build agent, Stage 1 barebones; details in the Build section and `docs/BUILD_NOTES.md`):
  - Built the fixed-base training model, the task `R1Pro-HandPose-FixedBase`, CPU and GPU tests, and ran two short
    smoke trainings on GPU 3 (~35 min GPU in total, including env tests, a video-crash debug and videos).
  - CPU tests all pass: 0 contacts at q=0 and default pose; default pose held (max error 19 mrad); the 20 hardest
    bank targets held (torso error <= 37 mrad, peak torque <= 84%); 69.5k CPU steps/s (was 8.3k with meshes).
  - GPU: 273k env steps/s (546k physics steps/s) at 4096 envs with random actions; ~0.61 s per PPO iteration.
  - Smoke training, 500 iterations x 4096 envs: mean reward -0.24 -> 5.2; episode-mean hand error 107 -> 86 cm and
    127 -> 84 deg. Learning, far from good; the first run with narrow reward kernels did not learn (see notes).
  - Videos in `outputs/r1pro_wbc/videos/` (default pose; 500-iteration policy: hand error mean 64 cm).
  - Open questions for the user: target workspace (bank covers all around the robot, 54% behind the base origin),
    torso gains vs the real robot's interface, real armature/gripper travel, longer training budget.
- 2026-11-28 (build agent, Stage 1 round 2; details in `docs/BUILD_NOTES.md` "Round 2"):
  - Targets now UMI-style (both hands in x 0.2-0.9, |y|<=0.6, z 0.6-1.4 m, base frame), narrowed sampling ranges,
    0.18% kept; held-out `eval` bank; per-joint action scales (|a| <= ~3 for every target); arms split into
    upper/lower contact groups (same-arm collisions); `scripts/evaluate.py` (pass mark: < 3 cm, < 10 deg, no
    self-collisions). CPU checks all pass.
  - Runs A-D launched 00:43-00:44 ET on GPUs 0-3 from commit cc03764 (run cards in BUILD_NOTES); all finished
    03:30-03:51 ET, no crashes. ~11.5 GPU-hours in total (iterations 0.68-0.75 s with 4 runs at once).
  - Held-out (2000 targets, settled): A 1.41 cm/5.3 deg, B 1.36/5.0, C 1.23/4.8, D 0.76/4.9 (p90 <= 2.2 cm,
    <= 9.2 deg). All meet the precision mark; none passes the strict "no self-collisions" (rare contacts while moving
    between targets, 0-2 of 2000 in the settle window). Best: D final; smooth alternative: C@6000.
  - Found: late-training torso sway in A/B/C (after ~7-10k iterations, torso oscillates ~0.5 rad at ~1 Hz while the
    hands hold; settled joint speed 0.001 -> 0.1-0.2 rad/s); ~5-8% of steps exceed URDF joint velocity limits
    (wrists up to ~60 rad/s right after target jumps; no velocity limits in sim).
  - Next: reference filter, joint-velocity/posture penalty, stronger self-collision penalty, then DR and the base.
- 2026-11-28 (build agent, Stage 1 round 3; `docs/BUILD_NOTES.md` "Round 3"):
  - Added the Taku-style reference filter (tau 0.2 s, caps 1.0 m/s and 2.5 rad/s, pass-through 2.5 cm / 0.1 rad),
    joint-speed (above 90% of URDF limits), joint and torso velocity penalties, self-collision -50, a moving-target
    test in `scripts/evaluate.py`. Runs E (filter), F (filter + contact ends episode), G (no filter): 8192 envs,
    8000 iterations each, from commit 57de9b5, ~6.5 GPU-hours in total.
  - Held-out: position 0.7-0.8 cm (hold and moving, better than round-2 D); smooth (over-limit steps 5.4% -> 0.07%
    for F, action change 7-11x lower, no torso sway); self-contacts fewer (F 0.002% of steps). But orientation
    failed: 33-58 deg (D: 4.9). Cause: action noise collapsed to 0.10-0.14 in the first 1000 iterations under the
    new speed penalty (D kept 0.2).
  - No run passes yet. Best of round 3: F. Next: warm-start from D's checkpoint with F's settings (or ramp the speed
    penalties in with a curriculum).
- 2026-11-28 (build agent, Stage 1 round 4; `docs/BUILD_NOTES.md` "Round 4"):
  - F's settings + a 0.3 s start ramp, three fixes for the exploration collapse: H warm start from round-2 D
    (`scripts/warm_start.py`, 3000 it), I speed/velocity penalties ramped in from iteration 2000 to 4000, J action
    noise floor 0.2 (8000 it each). Commit 3a1a101; ~5.4 GPU-hours.
  - Orientation fixed in all three. Held-out, hold / moving: H 0.53 cm 5.6 deg / 0.55 cm 7.8 deg; I 0.58 / 6.2 and
    0.61 / 8.6; J 0.62 / 5.9 and 0.62 / 8.6. H and I smooth; J jitters (joint targets 19.6 mrad/step vs ~3).
  - No run passes the strict mark: self-contact steps I 1 / 2 (H 9 / 2) of 600k / 700k; over-limit steps I 0.035% /
    0.018% (H 0.046% / 0.023%), many in the first 0.5 s of an episode. Best: I.
  - Next: joint-target rate limit (0.9 x URDF speed x dt) + 1 s start ramp + inflated shapes for the self-collision
    penalty, fine-tune I ~1000 it; then Stage 2 (proposal in BUILD_NOTES).
- 2026-11-28 (build agent, round 5 / Stage 2; `docs/BUILD_NOTES.md` top summary, "Round 5", "Stage 2"):
  - Stage 1 closed (tag stage1-done): run I deployed with a safety layer (1 s S-shaped start ramp + joint-target rate
    limit at 0.9 x URDF speed). Long eval (10k targets each): hold 0.59 cm / 6.4 deg, moving 0.61 cm / 8.6 deg; a
    few contact / over-limit events per million steps (accepted). Fine-tuning with the rate limit (run K) made the
    policy chatter (joint targets 42-47 mrad/step vs 2.9), so the rate limit is a deployment layer only.
  - Stage 2 (moving base, hand targets only, twist action with placeholder limits 0.6/0.6 m/s, 1 rad/s, lag 0.2 s):
    runs M, N had a reset bug (target placed relative to the pre-reset base pose); O = M with the fix. O final, far
    targets (up to ~1.6 m, +-60 deg): 0.58 cm / 5.0 deg, reached in 1.30 s (83%); near: 0.58 cm / 4.9 deg; moving
    0.69-0.79 cm / 7.8-9.1 deg. Open: the base still drifts ~0.22 m per 5 s on near targets (penalty too weak at
    low speed). ~5.8 GPU-hours for round 5 + Stage 2.
  - Commit hashes in BUILD_NOTES were updated after the coordinator's history rewrite (no Co-Authored-By lines).
- 2026-11-28 (build agent, Stage 2 round 2; `docs/BUILD_NOTES.md` "Stage 2 round 2"):
  - From O, 2500 it each: P L1 base-speed penalty, Q penalty on base motion while targets need no driving (flag to
    the critic only), R = P + gamma 0.995. ~2.7 GPU-hours.
  - Base path per near target: O 0.22 m -> P 0.13, Q 0.14, R 0.15 (goal <= 0.05: not met). Far targets: Q 0.63 cm /
    6.4 deg, 75% reached (O 0.58 / 5.0, 83%); P and R degrade far targets (57%, 44% reached). Best: Q.
  - Near drift = ~half while reaching (first 1 s), half slow drift while holding. Next: dead band on the base twist
    action + Q's penalty, fine-tune from Q. Stage 2 not done.
- 2026-11-28 (build agent, Stage 2 round 3): dead band on the base twist (S: 0.05 m/s / 0.1 rad/s, T: 0.08 /
  0.15), from Q, 4000 it each, ~2.8 GPU-hours. S: near targets 0.58 cm / 4.8 deg, base path 0.060 m per target
  (goal <= 0.07); far 0.64 cm / 5.6 deg, 79% reached in 1.44 s. Stage 2 done for now (tag stage2-done), summary at
  the top of BUILD_NOTES. Stage 3 (domain randomization, real base limits) waits for the user's input.

## Build
Stage 1 (fixed base, torso + arms). Full write-up for the reader: `docs/BUILD_NOTES.md`.

- Package `r1pro_wbc/`: `mjcf.py` (URDF -> training MJCF), `robot.py` (motors, gains, default pose),
  `targets.py` (FK target bank), `hand_pose_command.py`, `mdp.py`, `env_cfg.py` (reward weights in
  `REWARD_WEIGHTS`), `rl_cfg.py`, `__init__.py` (registers `R1Pro-HandPose-FixedBase`).
- `scripts/train.py` imports `r1pro_wbc` then calls mjlab's `train` (no install into mjlab's venv; the alternative is
  a `mjlab.tasks` entry point). `scripts/record_video.py` for headless videos. Tests in `tests/`.
- Run from `r1pro-wbc/` with `mjlab/.venv/bin/python` (equivalent to `uv run --no-sync` in `mjlab/`). Training logs:
  `logs/rsl_rl/r1pro_hand_pose_fixed_base/`; wandb project `r1pro-wbc` on the company wandb server (this machine is
  logged in). Generated MJCF, target bank, test logs and videos: `outputs/r1pro_wbc/`.
- Stage 2: `r1pro_wbc/mobile.py` (base joints, twist action, world-frame hand targets), tasks
  `R1Pro-HandPose-MobileBase(-LowBasePenalty)(-Eval)`, `scripts/warm_start_mobile.py`, `tests/test_mobile_cpu.py`.
- Model: 18 joints (chassis and finger joints removed), 34 primitive collision shapes in 6 contact groups
  (base/torso/left upper/left lower/right upper/right lower; round 2), 9 excluded neighbor pairs, end-effector sites 0.10 m along -z of the gripper links.
- Motors: position actuators, URDF torque limits, armature 0.01 (stand-in), kp arms 400/400/400/250/60/60/60 (Taku),
  torso 2000/2000/2000/400, kv = 2*sqrt(kp*I) with I the joint inertia at the default pose.
- Gotchas found:
  - tyro (mjlab's CLI) rejects int values in float config fields: gains must be floats.
  - rsl_rl 5.5 with the wandb logger prints no per-iteration text; read the tfevents file in the run dir or wandb.
  - MuJoCo Warp prints many "iterations/linesearch limit reached" warnings during training (solver 10/20 iterations,
    as in mjlab's G1 tasks); not investigated yet.
  - With a self-collision termination active in the play/eval config (run F), a contact resets the robot during
    evaluation and videos too.
  - zsh: an unmatched glob in a test (`[ -e dir/*/x ]`, `ls a*/b`) prints "no matches found" instead of failing
    quietly; resolve the directory first.
  - In mjlab the fixed base hangs from a mocap body, so base_link's weld body is the mocap body, not the world.
  - EGL rendering inside the MuJoCo Warp process (mjlab `render_mode="rgb_array"`) aborts in mjr_readPixels;
    `scripts/record_video.py` saves the trajectory and renders it in a separate plain-MuJoCo process.
