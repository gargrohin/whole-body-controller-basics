# Sidebar: physics details behind Lessons 2 and 3 (optional)

This is the detailed version of Lessons 2 and 3 that used to be in `THEORY.md`. You don't need it for the project or
for the papers; the main doc has the plain version. It is here for when we build or debug the simulation model.

---

# Detail for Lesson 2: how a joint is driven to an angle

Code: `docs/lessons/lesson2_pd.py`. All numbers below are printed by it. Setup used throughout this lesson:

- the R1 Pro with its chassis fixed in place;
- contacts switched off, so only joints, gravity and motors matter (contacts are Lesson 3);
- physics step 0.005 s, as in mjlab's G1 tasks.

## Symbols and terms

| Symbol / term | Meaning |
|---|---|
| τ | torque: the turning force a motor applies at a joint, in newton-meters (N·m) |
| τ_max | the motor's torque limit (URDF `effort`) |
| q* | target angle for a joint (what we ask for) |
| q, q̇ | the joint's actual angle (rad) and angular velocity (rad/s) |
| e = q* − q | angle error |
| kp | stiffness gain (N·m per rad): torque per unit angle error |
| kv | damping gain (N·m per rad/s): torque per unit speed (also written kd) |
| PD rule | τ = kp·e − kv·q̇, clipped to ±τ_max ("proportional + derivative") |
| I | inertia (kg·m²): how hard it is to spin something about an axis; the rotational version of mass |
| M(q) | the mass matrix (28×28 for the R1 Pro): the inertia of all joints together, including how they push on each other (Lesson 3) |
| τ_g | the torque gravity exerts at a joint at the current pose |
| ω_n | natural frequency √(kp/I), in rad/s |
| ζ | damping ratio kv / (2√(kp·I)) |
| armature | extra inertia from the motor's spinning rotor, as felt at the joint through the gearbox |
| dt | physics time step: the simulator advances time in steps of dt seconds |

## 2.1 What a joint motor does

Each joint has an electric motor behind a gearbox. The motor produces a torque τ at the joint, and it cannot exceed
its limit τ_max. From the URDF:

| Joints | τ_max (N·m) |
|---|---|
| torso joints 1–4 | 100 |
| arm joints 1–2 (shoulder) | 55 |
| arm joints 3–4 | 25 |
| arm joints 5–7 (wrist) | 18 |

**Armature.** A gearbox with ratio N makes the joint turn once while the rotor turns N times. A rotor with inertia
I_rotor then feels like N²·I_rotor at the joint. MuJoCo calls this added inertia "armature". mjlab computes it from
motor data sheets (`mjlab/src/mjlab/utils/actuator.py:25-34`). For the G1's 7520-14 motor, its numbers give
0.489e-4·(4.5·(1 + 48/22))² + 0.098e-4·(1 + 48/22)² + 0.533e-4 = 0.0102 kg·m²
(`mjlab/src/mjlab/asset_zoo/robots/unitree_g1/g1_constants.py:48-61`). The R1 Pro URDF gives no motor data, so its
armature is unknown. This lesson uses 0.01 kg·m² on every torso and arm joint as a stand-in.

## 2.2 The PD rule: from a target angle to a torque

A robot controller usually does not output torques directly. It outputs target angles q*, and a fast inner loop
turns each target into a torque with the **PD rule**:

τ = clip( kp·(q* − q) − kv·q̇,  −τ_max, +τ_max ).

- The kp term pulls the joint toward the target, like a spring.
- The kv term resists motion, like a shock absorber. Its target velocity is 0.

**The name.** PD = **proportional–derivative**. The first term is proportional to the error e = q* − q. The second
uses the error's derivative (its rate of change): when the target is held still, de/dt = −q̇, so kv·(de/dt) = −kv·q̇.
A **PID** controller adds a third, **integral** term (proportional to the error summed over time), which removes
steady sag. The controllers in this project use PD only.

Code:
- mjlab's own PD function: `mjlab/src/mjlab/actuator/pd_actuator.py:21-32`, clip at `:68`;
- our explicit version: `docs/lessons/lesson2_pd.py:83`;
- MuJoCo's built-in version: force = kp·ctrl − kp·q − kv·q̇, with ctrl = q*. Our script writes these three numbers
  in `lesson2_pd.py:42-46`, and the Taku demo writes the same three numbers in `scratch/taku_ref/wbc.js:249-252`.

## 2.3 One joint: gravity sag, frequency and damping

Take one joint with inertia I and ignore the others. Newton's law for rotation, with gravity's torque τ_g:

I·q̈ = kp·(q* − q) − kv·q̇ + τ_g.

**Sag.** When the joint comes to rest (q̈ = q̇ = 0): kp·(q* − q) = −τ_g, so q = q* + τ_g/kp. The joint stops short of
the target by |τ_g|/kp. A PD controller with no gravity correction always sags; the only remedies are a larger kp or
asking for a target beyond the one you want.

**Example (computed).** Left shoulder joint 1 at q* = −1.2 rad, where the arm points forward and up (gripper at
(0.603, 0.251, 1.186) m):

- I = 0.7926 kg·m² (the diagonal entry of M for this joint, including armature);
- gravity torque |τ_g| = 15.44 N·m.

| kp | predicted sag = 15.44 / kp | measured sag | ω_n = √(kp/I) |
|---|---|---|---|
| 400 | 38.61 mrad (2.2°) | 37.73 mrad | 22.5 rad/s |
| 100 | 154.45 mrad (8.8°) | 143.08 mrad | 11.2 rad/s |

The measured values are a bit smaller. A likely reason, not checked: the other arm joints also sag a little, which
changes the pose and therefore the gravity torque.

**Frequency and damping.** Write the error as e = q* − q and drop gravity. The equation becomes
I·ë + kv·ė + kp·e = 0. This is a mass on a spring with a damper, and it has two numbers:

- ω_n = √(kp/I): how fast it moves (rad/s);
- ζ = kv / (2√(kp·I)): how much it is damped.

ζ < 1 oscillates and overshoots; ζ = 1 ("critically damped") is the fastest response without overshoot; ζ > 1 is
slower. To get a chosen ζ, set kv = 2ζ√(kp·I) (`lesson2_pd.py:60-61`).

**Step response (computed).** The joint starts at rest at −1.1 rad, and the target jumps to −1.2 rad (0.1 rad). t90 is
the time to cover 90% of the way to where the joint settles.

| Gains | kv | t90 | overshoot | sag | peak torque |
|---|---|---|---|---|---|
| kp 400, ζ = 1 | 35.61 | 0.175 s | 0.0% | 37.73 mrad | 40.0 N·m |
| kp 400, ζ = 0.2 | 7.12 | 0.070 s | 39.1% | 37.73 mrad | 40.0 N·m |
| kp 400, ζ = 2 | 71.22 | 0.390 s | 0.0% | 37.73 mrad | 40.0 N·m |
| kp 100, ζ = 1 | 17.81 | 0.285 s | 0.0% | 143.08 mrad | 15.6 N·m |

The peak torque is at the first step: kp × 0.1 rad = 40 N·m for kp = 400.

**A big jump saturates the motor (computed).** If the target jumps 1.2 rad (from 0 to −1.2) with kp = 400, the PD rule
asks for 400 × 1.2 = 480 N·m. The motor gives at most 55 N·m, so it sits at its limit for 3.5% of the 600 steps
(21 steps = 0.105 s). While saturated, the joint moves slower than the PD rule intends. This is one reason the Taku
controller smooths large jumps in its targets (Lesson 5).

## 2.4 Stability: why the simulator's time step matters

A simulator updates velocities in steps of dt. If the PD torque is computed from the current velocity and then
applied for a whole step (the **explicit** way), the damping update for one joint is

q̇_next = q̇ − dt·(kv/I)·q̇ = (1 − dt·kv/I)·q̇.

If dt·kv/I > 2, the factor (1 − dt·kv/I) is below −1. Each step flips the velocity's sign and makes it larger, and
the simulation blows up. With coupled joints, kv/I is replaced by the largest value c_max solving
diag(kv)·x = c·M·x (the joints' combined motion modes). Likewise √(kp/I) is replaced by ω_max from
diag(kp)·x = ω²·M·x.

The **implicit** way uses the next velocity in the damping term: q̇_next = q̇ − dt·(kv/I)·q̇_next, so
q̇_next = q̇ / (1 + dt·kv/I). The factor is below 1 for any dt, so damping can never blow up. mjlab uses MuJoCo's
"implicitfast" integrator, which treats damping this way (`mjlab/src/mjlab/sim/sim.py:103`).

**Computed on the R1 Pro** (hold one pose for 3 s with ζ = 1 on every joint):

| Armature | smallest joint inertia | ω_max·dt | c_max·dt | explicit PD | MuJoCo actuator, implicitfast |
|---|---|---|---|---|---|
| 0 | 0.0011 kg·m² (`left_arm_joint5`) | 4.76 | 34.04 | blew up (error 1336 rad) | held (largest error 0.038 rad = the shoulder's sag) |
| 0.01 | 0.0111 kg·m² | 1.23 | 28.71 | blew up | held (0.038 rad) |

Two things cause the large c_max:
- Some wrist links are very light in the URDF.
- Torso joints 1–3 can move together in a way that barely moves any mass. They are strongly coupled in M: the diagonal
  entries for joints 1–3 are 28.06, 12.01 and 3.63 kg·m², and the off-diagonal entry for joints 1–2 is 17.97.

Explicit damping sized for each joint alone is far too strong for that combined motion. In this test the implicit
integrator held even without armature. I haven't derived the exact stability limit for the implicit case, so treat
"implicit damping + some armature" as the safe setup.

**Choosing gains in practice.**
- mjlab's G1 sets kp = armature·ω² and kv = 2·ζ·armature·ω with ω = 2π·10 rad/s and ζ = 2
  (`g1_constants.py:112-123`).
- The Taku file lists its gains directly (Lesson 5). For its shoulder, kp = 400 and kv = 36.53. If kv = 2√(kp·I)
  (ζ = 1), the implied inertia is (36.53/2)²/400 = 0.834 kg·m², close to the R1 Pro shoulder's own inertia, 0.78 kg·m².
  This suggests ζ = 1 on the link inertia; it is not confirmed.

**What this means for the controller we train.** The network outputs targets q*, and the PD rule (running every
physics step) turns them into torques. Three consequences:
- Gravity sag is part of the environment; the network can learn to aim slightly beyond the hand pose it wants.
- Big target jumps saturate the motors.
- The gains kp and kv are design choices we must make for the R1 Pro.

---

# Detail for Lesson 3: what a physics simulator computes

Code: `docs/lessons/lesson3_sim.py`. Simulator: MuJoCo 3.16 (CPU) for the checks. mjlab runs the same physics on the
GPU through MuJoCo Warp.

## Symbols and terms

| Symbol / term | Meaning |
|---|---|
| state | everything needed to continue the simulation: positions q and velocities v (= q̇ for our 1-dof joints) |
| nq, nv | number of position numbers and of velocity numbers |
| M(q) | mass matrix, nv × nv |
| c(q, v) | "bias" torques: gravity plus the torques that appear because the joints are moving (centrifugal and Coriolis effects) |
| τ | torques from actuators, passive elements (joint springs, damping) and applied external forces |
| f_c | contact forces and joint-limit forces, found by the simulator's constraint solver |
| J_c | contact Jacobian: maps joint velocities to the velocities at the contact points (same idea as the J in Lesson 1.4) |
| physics step | one advance of time by dt |
| decimation | number of physics steps per control step (one network decision) |
| collision geom | a shape attached to a link, used only to detect contacts |

## 3.1 The equation the simulator solves

For a robot made of rigid links, Newton's laws for all joints together read

M(q)·v̇ + c(q, v) = τ + J_cᵀ·f_c.

- **M(q)** generalizes I from Lesson 2 to many joints. Entry M_ij says how much torque joint i needs when joint j
  accelerates. It depends on q because the arm's mass distribution changes as it moves.
- **c(q, v)** is gravity plus motion effects. At rest (v = 0) it is only gravity; Lesson 2's τ_g is −c at v = 0.
- **τ** is what the motors and springs do.
- **J_cᵀ·f_c** are forces from contacts and joint limits.

Each step, the simulator:
1. computes M, c, and the contacts at the current q;
2. solves for the accelerations v̇ together with the contact forces f_c;
3. moves time forward by dt.

**Check (computed).** At a random state, I verified with MuJoCo's own numbers that M·v̇ + c equals the sum of all
torques: the largest mismatch is 5.04e-13 (`lesson3_sim.py:33-34`). For this model:

- nq = nv = 28 (the 28 joints of Lesson 1; the chassis is fixed to the world);
- M is 28 × 28, symmetric, with smallest eigenvalue 2.18e-4 > 0. Positive eigenvalues mean every motion has positive
  kinetic energy.

## 3.2 Moving time forward

The simplest update is (semi-implicit) **Euler**:

v_next = v + dt·v̇,   q_next = q + dt·v_next.

I checked one MuJoCo step against this formula by hand: both differences are exactly 0 (`lesson3_sim.py:44-46`).
"implicitfast" is the same update except that velocity-dependent forces such as PD damping use v_next (Lesson 2.4).

**Two clocks.** Physics needs small steps; the network does not need to decide that often. mjlab's G1 tasks use:

- dt = 0.005 s (200 Hz physics);
- decimation = 4, so the network acts every 4 × 0.005 = 0.02 s (50 Hz);
- between decisions, the same targets q* are held while the PD rule runs at every physics step.

Code: `mjlab/src/mjlab/tasks/tracking/tracking_env_cfg.py:305-311` (settings) and
`mjlab/src/mjlab/envs/manager_based_rl_env.py:437-441` (the loop of 4 physics steps per network step).

The Taku controller acts every 0.01 s (100 Hz, `control_dt` in its `policy.json`). Its physics step is not in the
file.

## 3.3 Contacts

**Detection.** Contacts are found between collision geoms. The simulator checks pairs of shapes and, for each
touching or overlapping pair, records:
- a contact point;
- a direction (the contact normal);
- the penetration depth.

**Forces.** The solver then finds forces f_c that:
- push the shapes apart along the normal, never pull them together;
- keep friction within the friction cone: |friction force| ≤ μ·|normal force|, where μ is the friction coefficient.

MuJoCo's contacts are "soft": they allow a small penetration and solve an optimization problem for f_c, iterated a
fixed number of times. mjlab's G1 tracking task uses 10 solver iterations (`tracking_env_cfg.py:307-308`).

**Cost.** Checking mesh shapes against each other is expensive. Simple shapes (spheres, capsules, boxes) are far
cheaper.

**The R1 Pro URDF (computed).**
- All 43 collision geoms are meshes, with 398,622 vertices in total.
- At q = 0, with the robot alone, there are 35 contact points between 11 pairs of bodies. The deepest are
  `base_link`↔`torso_link1` (124.9 mm overlap) and `base_link`↔the steering motors (up to 71.6 mm)
  (`lesson3_sim.py:50-65`).
- MuJoCo normally skips contacts between a body and its parent. A likely reason these pairs are not skipped, not
  checked further: `base_link` is welded to the world in this test model, and the parent rule does not apply to the
  world.

Either way, the training model needs simple collision shapes, and an explicit choice of which body pairs may collide.

## 3.4 Speed, and why thousands of robots run on one GPU

**One CPU core (computed, `lesson3_sim.py:68-84`).**

| Setting | physics steps per second |
|---|---|
| R1 Pro, mesh contacts on | 8,271 |
| R1 Pro, contacts off | 77,143 |

**What PPO needs.** One PPO iteration in mjlab's G1 setup collects 4096 robots × 24 network steps
(`mjlab/src/mjlab/tasks/tracking/config/g1/rl_cfg.py:44`). Each network step is 4 physics steps, so
4096 × 24 × 4 = 393,216 physics steps. On one CPU core with mesh contacts that would take 393,216 / 8,271 = 47.5 s,
per iteration, and training takes thousands of iterations.

**The GPU.** MuJoCo Warp runs the same computation for thousands of robot copies in parallel. They are independent
worlds, so each copy is one lane of parallel work.

Measured on our H100 (2026-10-23, `smoke_g1_1500.log`): mjlab's G1 velocity task with 4096 robots ran at:

- 0.85 s per iteration: 0.74 s collecting data, 0.11 s on the PPO update;
- 110,782 network steps per second, i.e. 443,128 physics steps per second.

This is a different robot with simpler collision shapes, so it is not a direct comparison. It shows the scale:
roughly 50× one CPU core's R1 Pro rate.

**Consequence for us.** The training model of the R1 Pro must have:
- simple collision shapes;
- a limited set of colliding pairs;
- armature;
- position actuators.

That is the first build step.
