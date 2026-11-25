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
- `docs/THEORY.md` Lesson 5 and `docs/lessons/lesson5_taku.py` quote numbers from these files (gains, layout).
  This repo has no remote; if it is ever pushed anywhere, remove or rewrite Lesson 5 first.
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
