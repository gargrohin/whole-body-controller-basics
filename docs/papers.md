# Notes on the 7 papers (reference)

Summaries made 2026-11-24 by reading agents from the arXiv abstract and HTML pages. Parts of the long papers came from a
tool-generated summary of truncated HTML, so check numbers against the paper before relying on them. Terms used here
are explained in `docs/THEORY.md` as the lessons reach them; read this file after Lesson 5.

Also: the X post (x.com/VectorWang2/status/2109844687720697994) could not be fetched (HTTP 402). The HF Space README has
no training details; `scratch/taku_ref/` holds its controller code and network metadata.

| arXiv | Title (short) | Group | Kind | Relevance to us |
|---|---|---|---|---|
| 2609.18930 | Holistic Whole-Body Loco-Manipulation, Bipedal Mobile Manipulator | ZJU-UIUC, LimX | PPO controller whose only command is one 6-DoF gripper pose | **Highest.** Same interface as ours |
| 2611.05372 | PolicyIK | NYU Abu Dhabi | PPO policy for single-arm IK at mm accuracy | High for the arm part |
| 2511.07820 | SONIC | NVIDIA | Scaled PPO motion tracking for a humanoid (G1), up to 128 GPUs | Reward shapes, scaling, sampling of hard targets |
| 2610.28948 | COWBOY | CMU | Hand-designed whole-body controller (geometric fabrics) + RL experts + distillation | Same input/output interface on a wheeled base, but not learned |
| 2610.28480 | SuperMimic | Berkeley | Tracking policy trained through a learned differentiable world model | Only the abstract was readable |
| 2604.12509 | WHOLE-MoMa | TU Darmstadt | Offline RL on data from a hand-tuned controller (TIAGo++) | Low; offline, not PPO |
| 2610.08381 | From Legs to Wheels | Gachon Univ. | Human-motion retargeting to a wheeled humanoid (kinematic, no RL) | Low; ideas for smoothing commands |

## 2609.18930: Holistic whole-body loco-manipulation (LimX TRON 1 biped + 6-DoF arm, Isaac Lab)
- Command: one gripper target pose in the robot's base frame: position (3) + rotation as its first two matrix columns (6) = 9 numbers. No base-velocity or gait command.
- Actor input (58): base angular velocity, gravity direction, joint positions and velocities, previous action, current EE pose (9), a progress reference (1), EE command (9), plus base-velocity estimate and a 64-d latent from a Transformer+GRU history encoder.
- Action: 14 joint position offsets, q_des = q_default + s ⊙ a, s = 0.6 legs, 0.3 / 0.2 arm. Policy 50 Hz, motor loop 500 Hz.
- Rewards: position tracking 6.0, coarse and fine orientation 6.0 each, reference tracking 10.0, best-so-far progress 15.0, safety 2.0; penalties on torque, power, action change, foot slip, joint limits; −100 on unsafe termination. Tracking rewards are gated by a phase variable (far target: move the body; near: track precisely).
- PPO with a critic that sees extra simulator state; 8,192 envs, 20,000 iterations, ~28 h on one RTX 5090.
- Result (sim): 88.3% success, mean error 2.85 cm / 3.19°; without the history latent 69.9%.

## 2611.05372: PolicyIK (7-DoF OpenArm, Isaac Sim)
- Targets sampled by FK of 200k random joint configs, filtered for collisions; goal changes every 4 s without reset.
- Action: an increment added to an accumulated joint target, clipped to limits; the observation includes (target − measured joints), so holding a pose needs no constant action.
- Reward mixes coarse and fine error kernels 1 − tanh(x/σ), a bonus for beating the best error so far, a dwell bonus.
- PPO, 4,096 envs, 13,000 iterations, 2×256 MLP. Median error 0.25 mm / 0.04° in sim; 93.5% within 1 mm and 0.2°.

## 2511.07820: SONIC (Unitree G1, Isaac Lab)
- Tracks whole-body reference motions (about 611 h of motion data), not EE-only targets.
- Reward weights: root position/orientation 0.5 each, body link position/orientation/velocities 1.0 each, EE position 2.0; penalties on action change, joint limits, contacts.
- Samples motion segments where the policy fails more often (1 s bins).
- Randomization: friction, restitution, center-of-mass offset, pushes.
- Up to 128 GPUs, 42M-parameter model. 99%+ success; 25.7 mm mean joint position error on the real robot.

## 2610.28948: COWBOY (TidyBot++ base, Franka arm, LEAP hand, Isaac Gym)
- Hand-designed vectorized controller: an SE(3) gripper target and a gaze point go in; base velocity and joint targets come out. The base term switches off once the target is within the arm's reach.
- RL grasping experts act through this controller, then are distilled into one point-cloud student. 92.4% sim grasp, 91% real.

## 2610.28480: SuperMimic (Unitree G1)
- Abstract only: trains a learned, differentiable model of the simulator jointly with a tracking policy. Claims 1000× fewer GPU-hours than a 128-GPU baseline.

## 2604.12509: WHOLE-MoMa (TIAGo++, Isaac Sim)
- Generates demos with a hand-tuned whole-body controller under randomized parameters, then improves them with offline RL into a diffusion policy. Door / drawer / cupboard: 98 / 80 / 78% in sim.

## 2610.08381: From Legs to Wheels (ROBOTIS AI Worker)
- Kinematic retargeting of human video to base + lift + arms; no learned controller. Smooths and rate-limits base commands before sending.
