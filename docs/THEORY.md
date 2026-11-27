# Theory for the R1 Pro whole-body controller

One doc for all the theory. Follow-up questions get answered by editing this doc in place.

- Paths below are relative to `r1pro-wbc/` (= `/mnt/efs/rohingarg/cri/r1pro-wbc/`).
- Lesson code lives in `docs/lessons/`. Run it with `mjlab/.venv/bin/python docs/lessons/<file>.py` (CPU only).
- Notes on the 7 papers you were given: `docs/papers.md` (reference; not needed for the lessons).

## The goal, in plain words

UMI is a handheld gripper that a person carries around while doing a task. It records only where the gripper is and
how it is turned, many times per second. A neural network trained on those recordings therefore outputs gripper
positions and orientations, and it knows nothing about any robot's joints.

To run that network on the R1 Pro, something must turn "put the left gripper here, turned like this" into a command for
every motor on the robot, including the wheeled base and the torso. That something is the **whole-body controller**.
We plan to train it with PPO in a physics simulator.

## The big picture in 12 ideas (read this first)

No math here. Each idea points to the section with the details, for when you need them.

1. **Two layers.** A manipulation policy (trained on UMI demos) says where the hands should be. The whole-body
   controller turns that into commands for every motor. (Goal above, 7.2)
2. **A robot is a chain of joints.** Its configuration is the list of joint angles. Computing where the hand is from
   the angles is easy, with exactly one answer: multiply one transform per joint. (1.1–1.3)
3. **Going backwards is the hard part.** For a hand target there may be no joint solution, a few, or infinitely many.
   The R1 Pro has more joints than a hand pose needs, so there are many ways to reach a pose, and something has to
   pick one. (1.4)
4. **Geometry isn't enough.** It ignores time, torque limits, gravity and collisions. That's why we need a
   controller and not only an IK solver. (1.5)
5. **Motors follow a spring-and-damper rule (PD).** The network outputs target angles; the PD rule turns them into
   torques; the physics produces the actual speeds. Gravity makes joints sag a bit, and big jumps max out the
   motors. (Lesson 2, 4.2)
6. **A simulator advances time in tiny steps:** forces → accelerations → new positions and speeds. Contacts are the
   expensive part, so training models use simple collision shapes. (Lesson 3)
7. **GPUs run thousands of copies of the robot at once,** so PPO gets millions of samples in minutes. (3.4)
8. **The RL setup.**
   - Input: the targets and the robot's state.
   - Output: joint targets.
   - Reward: high when the hands are close to their targets, minus penalties for jerky motion and for hitting
     limits.
   - The critic may see extra simulator-only information. (Lesson 4)
9. **The training targets decide what it can do.** The controller only works for commands like the ones it saw in
   training, so how targets are sampled is the key design choice. (4.4)
10. **Taku is this recipe on a similar robot.** It adds chest and elbow targets, and a filter that turns big target
    jumps into smooth, feasible motion. Its reward is not public, so designing ours is the research part. (Lesson 5)
11. **The simulator is wrong in many small ways.** So we randomize those things, add sensor noise, and give the
    policy its recent history. We test in a second simulator before the real robot. (Lesson 6)
12. **The same recipe trains walking robots (locomotion).** Deformable objects, in-context learning and pre-trained
    robot models live mostly in the policy layer above. The controller is what lets one such policy run on
    different bodies. (Lesson 7)

**On a first pass, skip:**
- the formulas in 1.3;
- the tables in 5.3–5.6.

The physics details behind Lessons 2 and 3 are in a separate optional file, `docs/SIDEBAR_physics_details.md`.

They matter when building, not for following the papers. **For the ML side, Lessons 4 and 5 matter most.** After
them, read Rudin et al. 2021, then 2609.18930 (reading list below).

## Lesson plan

All seven lessons are written below. Each lesson only uses terms defined in earlier ones. Short on time: the 12 ideas
above, then Lessons 4 and 5.

| # | Topic | Script |
|---|---|---|
| 1 | How a robot body is described: joints, positions and orientations of parts, computing the hand's position from the joint angles, and the reverse | `lesson1_kinematics.py` |
| 2 | How a joint is actually moved: motors, torque, and the feedback rule that turns a target angle into a motor torque | (details: `SIDEBAR_physics_details.md`, `lesson2_pd.py`) |
| 3 | What a physics simulator computes each step, and why we run thousands of copies at once on a GPU | (details: `SIDEBAR_physics_details.md`, `lesson3_sim.py`) |
| 4 | Whole-body control as an RL problem: what the network sees, what it outputs, what it is rewarded for, when an episode ends | (mjlab code) |
| 5 | The Taku controller from the X post, piece by piece | `lesson5_taku.py` |
| 6 | Moving from simulator to the real robot | (mjlab code) |
| 7 | How the 7 papers fit together; then the startup's topics (locomotion, deformable objects, in-context learning, pre- and post-training robot models) | |

Code paths: our lesson scripts are in `docs/lessons/`; mjlab's code is under `mjlab/src/mjlab/`; the Taku reference
code is `scratch/taku_ref/wbc.js` (downloaded from the HF Space, local only).

## Reading list (optional, alongside the lessons)

You don't need these to follow the lessons. Read them for a second explanation or for more depth. All arXiv IDs were
checked against arXiv on 2026-11-25.

| When | What | Why |
|---|---|---|
| With Lessons 1–2 | K. Lynch and F. Park, *Modern Robotics* (2017), free PDF and videos at modernrobotics.org. Ch. 2 (configuration space), Ch. 3 (rotations and rigid-body motions), Ch. 4 (forward kinematics), Ch. 6 (inverse kinematics), Ch. 8 (dynamics), Ch. 11 (robot control) | The standard textbook for this material, with clear math |
| After Lesson 3 | K. Zakka et al., "mjlab: A Lightweight Framework for GPU-Accelerated Robot Learning", arXiv 2601.22074 (2026) | The framework we will train in |
| **After Lesson 4: the first paper** | N. Rudin et al., "Learning to Walk in Minutes Using Massively Parallel Deep Reinforcement Learning", CoRL 2021, arXiv 2109.11978 | The source of the recipe we use: PPO with thousands of simulated robots on one GPU. Our trainer (rsl_rl) comes from this work |
| After Lesson 5 | arXiv 2609.18930, "Learning Holistic Whole-Body Loco-Manipulation with a Bipedal Mobile Manipulator" (one of your 7) | Closest of the 7 to our task: the controller's only command is one gripper target, and it is trained with PPO. It has full tables of inputs and reward terms |
| After Lesson 5 | arXiv 2611.05372, "PolicyIK" (one of your 7) | The same idea for a single arm, tuned for millimeter accuracy |
| After Lesson 6 | A. Kumar et al., "RMA: Rapid Motor Adaptation for Legged Robots", arXiv 2107.04034 (2021) | The clearest example of a controller that adapts from its recent history |
| After Lesson 7 | C. Chi et al., "Universal Manipulation Interface", arXiv 2402.10329 (2024); C. Chi et al., "Diffusion Policy", arXiv 2303.04137 (2023); K. Black et al., "π0", arXiv 2410.24164 (2024) | Where the gripper-pose commands come from, and what a pre-trained robot model looks like |
| After Lesson 7 | The rest of your 7, in the order of `docs/papers.md` | |

---

# Lesson 1: describing a robot body

Code: `docs/lessons/lesson1_kinematics.py`. All numbers in this lesson are printed by that script.

## Symbols and terms

| Symbol / term | Meaning |
|---|---|
| link | a rigid part of the robot (a piece that does not bend) |
| joint | a connection between two links that allows one kind of motion |
| revolute joint | rotates about one fixed axis; its value is an angle in radians |
| continuous joint | a revolute joint with no angle limits (used for wheels) |
| prismatic joint | slides along one axis; its value is a distance in meters |
| fixed joint | glues two links together; no motion |
| URDF | a text file listing every link and joint of a robot: for each joint its parent link, child link, offset, axis and limits |
| n | number of movable joints |
| q ∈ ℝⁿ | the **configuration**: the list of all joint values at one moment |
| frame | an origin point plus three perpendicular unit axes (x, y, z) attached to something |
| p ∈ ℝ³ | a position: where a frame's origin is, in meters, measured along another frame's axes |
| R ∈ ℝ³ˣ³ | a rotation matrix: its columns are one frame's x, y, z axes written in another frame's coordinates |
| T ∈ ℝ⁴ˣ⁴ | a transform: R and p packed into one matrix (defined in 1.2) |
| pose | position + orientation of a frame, i.e. (R, p), i.e. T |
| end effector (EE) | the part at the end of an arm that does the work; here, the gripper |
| f(q) | forward kinematics: the EE pose computed from the joint values (1.3) |
| IK | inverse kinematics: finding joint values q that put the EE at a given pose (1.4) |

## 1.1 Links, joints, and the configuration q

A robot is a set of links connected by joints. The URDF for the R1 Pro
(`galaxea_urdf/R1Pro/urdf_r1pro_g1z_2026/urdf/r1pro_2026.urdf`) lists 42 joints:

- 21 revolute
- 3 continuous
- 4 prismatic
- 14 fixed

So the number of movable joints is n = 21 + 3 + 4 = 28 (code: `lesson1_kinematics.py:22`). They split as:

| Group | Joints | Count | Notes |
|---|---|---|---|
| Base (chassis) | `steer_motor_joint1-3` (revolute), `wheel_motor_joint1-3` (continuous) | 6 | three wheel modules; each module turns its wheel to a heading (steer) and spins it (wheel) |
| Torso | `torso_joint1-3` (axis y: lean forward/back), `torso_joint4` (axis z: turn left/right) | 4 | |
| Arms | `left_arm_joint1-7`, `right_arm_joint1-7` | 14 | 7 per arm |
| Grippers | two `*_finger_joint*` per hand (prismatic) | 4 | their limits are 0 to 0 in the URDF, an error we will fix in the sim model |

The configuration q ∈ ℝ²⁸ is these 28 numbers. Example: the left arm part of q in our example below is
q_arm = (−0.8, 0.6, 0.3, −1.2, 0.4, 0.3, 0.2) rad.

## 1.2 The pose of a rigid body

Attach a frame to a link. Its **pose relative to another frame A** has two parts:

- position p ∈ ℝ³: where the link's frame origin is, measured along A's axes (meters);
- rotation R ∈ ℝ³ˣ³: column 1 is the link's x axis written in A's coordinates, column 2 its y axis, column 3 its z
  axis.

Because the columns are perpendicular unit vectors, RᵀR = I. With det R = 1 (no mirror images), these are exactly the
rotation matrices. R has 9 numbers but RᵀR = I imposes 6 equations, so a rotation has 3 degrees of freedom. A pose
therefore has 3 + 3 = 6.

**Transform.** Pack R and p into one 4×4 matrix:

```
T = | R   p |      (R: 3×3, p: 3×1, bottom row: 0 0 0 1)
    | 0   1 |
```

A point with coordinates x in frame B has coordinates R x + p in frame A. Writing the point as [x; 1], that is
T_AB [x; 1]. Chaining works by matrix multiplication: if T_AB is B's pose in A and T_BC is C's pose in B, then

T_AC = T_AB · T_BC,

because R_AB (R_BC x + p_BC) + p_AB = (R_AB R_BC) x + (R_AB p_BC + p_AB), which is exactly the product.

**How far apart two orientations are.** For rotations R_a and R_b, the rotation that takes one to the other is
R_aᵀ R_b, and its angle is

θ = arccos( (trace(R_aᵀ R_b) − 1) / 2 ).

We use this whenever we say "the orientation is off by X degrees" (code: `lesson1_kinematics.py:96`).

**Example (computed).** With every joint at 0, the left gripper's pose in the `base_link` frame (a frame fixed to the
chassis) is

- p = (−0.0794, 0.2510, 0.7196) m;
- R = I to 4 decimals (the off-diagonal entries are ±0.0007).

In this URDF x points forward, y to the robot's left, and z up. So the gripper frame sits 7.9 cm behind, 25.1 cm to
the left of, and 72.0 cm above the `base_link` origin, with its axes parallel to the chassis axes.

## 1.3 Forward kinematics: from q to the hand's pose

**Forward kinematics (FK)** is the function f that maps the joint values to the EE pose: T_base,ee = f(q).

Walk from the gripper link to `base_link` through parent links (code: `lesson1_kinematics.py:50`). For the left
gripper the path has 13 joints: the 4 torso joints, 7 arm joints, and 2 fixed joints (`left_arm_base_joint`,
`left_gripper_joint`). Number them k = 1…13 from the base outward. Each joint contributes two transforms:

1. A **fixed offset** T_origin,k from the parent link's frame to the joint's frame, read from the URDF's
   `<origin xyz="…" rpy="…">`: rotation R_rpy(r, p, y) = R_z(y) R_y(p) R_x(r), position xyz.
   Here r, p, y are three angles in radians: **roll** r (turn about the x axis), **pitch** p (about y) and **yaw** y
   (about z). The rotation is: roll first, then pitch, then yaw, each about the parent frame's fixed axes.
2. The **joint's own motion** T_motion,k(q_k):
   - revolute: rotation by angle q_k about the joint axis a_k (a unit vector from `<axis>`), no translation;
   - prismatic: no rotation, translation a_k · q_k;
   - fixed: the identity matrix.

The rotation about a unit axis a by angle q is (Rodrigues' formula)

Rot(a, q) = I + sin(q) K + (1 − cos(q)) K²,   where K = [[0, −a_z, a_y], [a_z, 0, −a_x], [−a_y, a_x, 0]].

Then

f(q) = Π_{k=1}^{13} T_origin,k · T_motion,k(q_k)

(product in order k = 1, 2, …, 13). Code: `lesson1_kinematics.py:60-70`.

**Check (computed).** I implemented this product by hand from the URDF text and compared it with MuJoCo's own FK:

| q (torso = 0) | p by hand (m) | difference from MuJoCo |
|---|---|---|
| all zeros | (−0.0794, 0.2510, 0.7196) | 1.4e-17 m, 0° |
| q_arm = (−0.8, 0.6, 0.3, −1.2, 0.4, 0.3, 0.2) | (0.4151, 0.6371, 1.4500) | 3.0e-16 m, 0° |

So FK is 13 matrix products. It is cheap and always has exactly one answer.

**Why "whole-body".** The torso joints sit in the same chain as the arm joints, so bending the torso moves the hand.
The base matters too. On flat ground its pose in the room is 3 numbers: x, y and heading ψ. The wheel joints do not set
these directly; rolling the wheels changes them over time. The gripper's pose in the room is

T_world,ee = T_world,base(x, y, ψ) · f(q),

so it depends on 3 (base) + 4 (torso) + 7 (arm) = 14 numbers.

## 1.4 Inverse kinematics: from a target pose to q

**Inverse kinematics (IK):** given a target pose T* = (R*, p*), find q with f(q) = T*. Write f(q) = (R(q), p(q)).
The number of unknowns is the number of joints in the chain.

**Where the 6 equations come from.** Matching a pose means matching its position and its orientation.

- **Position: 3 equations.** The hand's x, y and z must equal the target's.
- **Orientation: 3 equations.** A rotation matrix has 9 entries, but they are tied together (its columns are
  perpendicular unit vectors, Lesson 1.2), so a rotation has only 3 free numbers. Think of them as: which way the
  gripper points (2 angles) and how far it is rolled around that direction (1 angle). Matching those 3 is enough.

So with n joints, IK is 6 equations in n unknowns. Four different things can happen.

**(a) Several separate solutions (n = m).** Take a flat 2-joint arm: link lengths L1, L2 and joint angles θ1, θ2, with the
target being a point (x, y). That is 2 equations and 2 unknowns. I took the lengths from the R1 Pro left arm:

- L1 = 0.3130 m (shoulder joint 2 to elbow joint 4);
- L2 = 0.2656 m (elbow joint 4 to wrist joint 6).

(code: `lesson1_kinematics.py:121-122`)

The hand is at (L1 cos θ1 + L2 cos(θ1+θ2), L1 sin θ1 + L2 sin(θ1+θ2)). The law of cosines gives
x² + y² = L1² + L2² + 2 L1 L2 cos θ2, so

cos θ2 = (x² + y² − L1² − L2²) / (2 L1 L2),   θ1 = atan2(y, x) − atan2(L2 sin θ2, L1 + L2 cos θ2).

For the target (0.30, 0.25): cos θ2 = −0.0964, so θ2 = ±1.6673 rad. The two solutions are:

| | θ1 (rad) | θ2 (rad) | FK check |
|---|---|---|---|
| elbow one way | −0.0491 | +1.6673 | (0.3000, 0.2500) |
| elbow the other way | 1.4385 | −1.6673 | (0.3000, 0.2500) |

(code: `lesson1_kinematics.py:127-134`)

**(b) No solution (out of reach).** If the target is farther than L1 + L2 = 0.5786 m, then cos θ2 > 1. For example, a target at
0.6786 m gives cos θ2 = 1.7561. Joint limits can also rule out solutions that the geometry allows.

**(c) Infinitely many solutions (n > m: redundancy).** The R1 Pro arm has 7 joints for 6 equations. One unknown is left over,
so the solutions form a one-parameter family. Physically, the elbow can swing around the line from shoulder to wrist
while the gripper stays put.

Example (computed, torso fixed at 0):

| | joint 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| q_a | −0.8000 | 0.6000 | 0.3000 | −1.2000 | 0.4000 | 0.3000 | 0.2000 |
| q_b | −0.8904 | 0.4305 | 0.5708 | −1.2000 | 0.0360 | 0.3488 | −0.0313 |

- Gripper pose difference between q_a and q_b: 0.000 mm and 0.0000°.
- The elbow (joint 4's position) moved 5.9 cm.
- Joint 4 itself came out unchanged (−1.2000). A likely reason, not checked: the elbow angle alone sets the
  shoulder-to-wrist distance, and the gripper pose fixes that distance.

How q_b was found (code: `lesson1_kinematics.py:140-156`). The search starts at q_a with joint 3 moved by +1 rad, then
repeats 500 times:

1. Compute the pose error e ∈ ℝ⁶: 3 numbers for position (target minus current) and 3 for orientation (the axis of
   the remaining rotation, scaled by its angle).
2. Compute the **Jacobian** J ∈ ℝ⁶ˣ⁷, where J_ij is how much pose number i changes per unit change of joint j at the
   current q. It is the linear approximation of f near q.
3. Step Δq = Jᵀ (J Jᵀ + λI)⁻¹ e with λ = 10⁻⁴. If f were exactly linear, this would be the smallest step that removes
   the error; λ keeps the step bounded when J is close to singular. Then clip q to the joint limits.

Because the search started elsewhere, it settled on a different member of the family.

**(d) Fewer joints than equations: usually no solution.** With fewer than 6 joints, the hand can reach only a limited
set of poses. A target chosen without regard to the arm is almost never one of them, so usually there is no solution.
There is one only when the target happens to be a pose this arm can make.

Example: the flat 2-joint arm from (a) can put its hand at a given point in only two ways (elbow one way or the other).
So at that point the hand can face only two directions. Ask for the point plus any other direction, and there is no
solution.

This is why following a full gripper pose (what a UMI policy outputs) needs at least 6 joints.

**The counting rule** (unknowns = joints, equations = 6 for a full pose):

| | what usually happens |
|---|---|
| fewer joints than equations | no solution, except for special targets |
| as many joints as equations | a few separate solutions, or none |
| more joints than equations | a whole family of solutions, or none |

"Usually", because a target can still be out of reach or beyond joint limits, whatever the count.

## 1.5 What kinematics leaves out

FK and IK are geometry at a single instant. They say nothing about:

- **Speed.** Joints have velocity limits: in the URDF, arm joint 1 is 7.12 rad/s and the torso joints are 2.5 rad/s.
- **Force.** Motors have torque limits: arm joint 1 is 55 N·m, torso joints 100 N·m, wrist joints 18 N·m.
- **Gravity and balance.** A 92.8 kg robot leaning its torso far forward can tip over.
- **Collisions.** An IK solution can pass the hand through the torso.
- **Getting there.** Nothing says how to move smoothly from the current q to a solution.

A classical controller solves IK at every control step and adds hand-written rules for each of these. The approach
we will build instead trains a neural network. Its **inputs** are the target poses and the current robot state; its
**outputs** are joint commands (a target angle for each joint, Lesson 2). It is rewarded for tracking the target while
the simulator enforces speed, force, gravity and collisions.

The network never outputs speeds or accelerations. Those come out of the physics, as Lessons 2 and 3 show, and
Lesson 4.2 explains why that is enough. Lesson 2 covers the first piece: how a joint is driven to an angle.

---

# Lesson 2: how a joint is driven to an angle

The detailed version, with formulas and measurements, is in `docs/SIDEBAR_physics_details.md`. You don't need it.

## 2.1 The motor and the PD rule

Each joint has an electric motor. It produces a **torque** (a turning force), up to a limit. A shoulder motor on the
R1 Pro is stronger than a wrist motor.

Nobody tells the motor a torque directly. You give it a **target angle**, and a simple rule, run very fast, decides
the torque:

torque = kp · (target − angle) − kv · (speed)

Picture a spring and a shock absorber attached to the joint:
- **kp (stiffness):** the spring. The farther the joint is from the target, the harder it gets pulled back.
- **kv (damping):** the shock absorber. The faster the joint moves, the more it gets slowed down, so it doesn't
  overshoot and wobble.

This is called a **PD rule** (proportional–derivative): one term is proportional to the error, the other uses how
fast the error changes. A PID rule adds a third term that slowly cancels any steady error; we don't use it.

## 2.2 What this means in practice

- **Gravity makes joints sag.** A spring holding up a weight stretches a little; same here. An arm held out ends up a
  bit below its target. Stiffer kp means less sag.
- **Too little damping wobbles; too much is sluggish.** There is a sweet spot in between.
- **Big jumps hit the motor's limit.** If the target suddenly moves far away, the rule asks for more torque than the
  motor has, and the joint moves slower than intended.
- **kp and kv are choices we make,** per joint, when building the robot model.

One thing the simulator has to get right: with stiff springs, a careless simulation can numerically blow up (the
numbers grow until they're nonsense). mjlab's default settings avoid this, and we add a small amount of motor
inertia to the model. The sidebar shows the details.

**The connection to the network:** the network outputs target angles, and this rule turns them into torques. That's
why the network never outputs speeds or forces (Lesson 4.2).

---

# Lesson 3: what a physics simulator does

The detailed version is in `docs/SIDEBAR_physics_details.md`. You don't need it.

## 3.1 One tick of the simulator

The simulator moves time forward in tiny steps (5 milliseconds in our setup). At every step it:

1. adds up every force on the robot: motor torques, gravity, and contacts (parts touching each other or the floor);
2. works out how each joint speeds up or slows down because of those forces (Newton's laws);
3. moves everything forward a little, and repeats.

That's the whole job. MuJoCo does all of it for us.

## 3.2 Two clocks

The physics ticks every 5 ms. The network doesn't need to decide that often: it picks new target angles every 2
ticks (10 ms, i.e. 100 times per second). In between, the motors keep pushing toward the last targets.

## 3.3 Contacts are the slow part

Checking which shapes touch is the most expensive part of each step. The robot's original model uses detailed 3D
meshes for this, which is slow, and they even overlapped each other at rest. So for training we replace them with
simple boxes and capsules. The builder did this: no overlaps, and about 8× faster.

## 3.4 Why a GPU

PPO needs millions of samples. A GPU runs thousands of copies of the robot side by side, each in its own world, so
one training iteration (4096 robots × a few dozen steps) takes well under a second instead of close to a minute on
one CPU core.

---

# Lesson 4: whole-body control as an RL problem

You know PPO. This lesson is about the robot-specific parts: what goes in, what comes out, what is rewarded, and how
mjlab runs it. Code pointers are to mjlab's G1 motion-tracking task (`mjlab/src/mjlab/tasks/tracking/`): there the
robot copies a recorded human motion, which is the mjlab task closest to ours.

## Symbols and terms

| Symbol / term | Meaning |
|---|---|
| o_t | observation: the numbers the network sees at control step t |
| a_t | action: the network's output at step t (one number per controlled joint, plus any base command) |
| r_t | reward at step t |
| π_θ(a \| o) | the policy (actor network with weights θ) |
| V_φ(·) | the value network (critic) |
| command | the task given to the controller: here, the target poses to reach |
| q_default | a fixed "home" configuration that actions are measured from |
| s | action scale: radians of target change per unit of action |
| episode | one run from reset to termination or time-out |
| termination | the episode ends because something went wrong (fell, lost track) |
| time-out | the episode ends because its time ran out |
| N, K | number of parallel robots (environments), and network steps per robot per PPO iteration |

In the G1 task, the **root** is the robot's main body (the pelvis), the one every other link hangs from; the
**reference** is the recorded motion at the current time.

## 4.1 One environment step, as mjlab runs it

`mjlab/src/mjlab/envs/manager_based_rl_env.py:386-491`, for all N robots at once:

1. Take the network's action a_t and turn it into joint targets q* (`:435`, details in 4.2).
2. Run 4 physics steps (decimation); at each one, the PD rule turns q* into torques (`:437-441`).
3. Check terminations and time-outs (`:452-454`).
4. Compute the reward (`:456`).
5. Reset the robots whose episode ended (`:468-472`).
6. Update the commands, e.g. pick new targets when a timer runs out (`:486`).
7. Compute the next observation o_{t+1} (`:491`).

The code is split into "managers", one per item: action, observation, reward, termination, command and event
(`mjlab/src/mjlab/managers/`). A task is a configuration that lists the terms each manager uses.

## 4.2 The action: target angles around a home pose

The network outputs a_t ∈ ℝᵏ. The joint targets are

q* = q_default + s ⊙ a_t

(⊙ = entry by entry; `mjlab/src/mjlab/envs/mdp/actions/actions.py:157`, with q_default as the offset at `:219`).

- With s = 0.5 rad (the Taku arms), a = 1 asks for 0.5 rad from home.
- The network's outputs then stay near the range [−1, 1], which suits networks.
- mjlab's G1 sets s = 0.25 × (torque limit) / kp per joint (`g1_constants.py:288`): a = 1 then means "a quarter of the motor's
  torque limit, if the joint were at home".

During training the actor is a Gaussian: a_t ~ N(μ_θ(o_t), σ²). σ is one learned number per action dimension,
starting at 1.0 (`mjlab/src/mjlab/tasks/tracking/config/g1/rl_cfg.py:17-21`). At deployment, the mean μ_θ(o_t) is
used.

**Speed and acceleration are not outputs.** Each control step, the network outputs only the targets q*. Everything
else follows from the loop the network sits in:

1. Between two decisions, the PD rule runs at every physics step: torque = kp·(target − angle) − kv·(speed) (Lesson 2).
2. The simulator turns those torques into accelerations, the accelerations into speeds, and the speeds into new
   joint angles (Lesson 3).

So the network controls motion indirectly. A target far from the current angle gives a large torque and a fast
start; a target close to it gives a gentle one. The speed is the result of the sequence of targets over time.

A target q* is not a prediction of where the joint will be at the next step. It is where the PD rule pulls the joint
toward. For example, to hold an arm out against gravity, the trained network sets the target slightly above the
angle it wants, to make up for the sag from Lesson 2.2.

**How it learns this.** In training, the environment contains exactly this loop: targets → PD → physics → new state.
The reward depends only on what actually happened to the hands. PPO therefore shapes the network to output whichever
targets make the hands follow the commands. It has what it needs in its inputs: the joints' current speeds (4.3) and,
in Taku's design, how fast the targets themselves are moving (Lesson 5). Penalties such as the action-change term
(4.5) keep the targets from jumping around.

One consequence: the network learns the specific loop it was trained in, with its gains, torque limits and delays.
If the real robot's loop differs, the learned targets are wrong for it. That is why Lesson 6 is about matching the
two.

## 4.3 The observation

Typical contents (the G1 tracking actor, `tracking_env_cfg.py:47-80`):

| Term | What | Why |
|---|---|---|
| command | the targets | the task |
| joint positions | q − q_default | where the body is |
| joint velocities | q̇ | where it is going |
| base linear and angular velocity | in the base's own frame | how the base moves |
| gravity direction | the world's "down" vector written in the base frame: R_baseᵀ·(0, 0, −1) | which way the base is tilted |
| last action | a_{t−1} | the network can't remember on its own; this tells it what it asked for last |

**Normalization.** Each input is standardized: (o − mean) / (std + ε). The mean and std are running statistics
collected during training (`obs_normalization=True`, `rl_cfg.py:16`) and frozen into the exported policy. The Taku
file stores them with ε = 0.01.

**Noise.** During training, the actor's inputs get uniform random noise (`tracking_env_cfg.py:54-77`). For example,
joint positions get ±0.01 rad, joint velocities ±0.5 rad/s, base angular velocity ±0.2 rad/s. Real sensors are
noisy, and a network trained on perfect numbers can rely on details that don't exist on the robot (Lesson 6).

**Asymmetric actor-critic.** The critic gets more than the actor: noise-free values plus extra simulator-only
quantities such as body positions (`tracking_env_cfg.py:82-118`). This is allowed because the critic is used only
during training. A better value estimate gives better advantages, and the actor still uses only what the real robot
can measure.

## 4.4 Commands: what the controller is asked to do

The command is sampled by the environment and is part of the observation. It is the main design decision for a
tracking controller, because the controller only learns to handle the commands it saw in training.

- The G1 tracking task's commands come from recorded human motions.
- PolicyIK (2611.05372) samples hand targets by FK of random joint configurations, so every target is reachable,
  and changes the target every 4 s without resetting the arm.
- Our plan: targets made by FK of random whole-body configurations, so they are reachable by construction, plus
  smooth trajectories between them, so the controller learns to follow moving targets.

## 4.5 The reward

Each step's reward is a weighted sum of terms, times the control step dt (`mjlab/src/mjlab/managers/reward_manager.py:39`):

r_t = dt · Σ_i w_i · r_i(s_t, a_t).

**Tracking terms** use an exponential kernel of the error (`mjlab/src/mjlab/tasks/tracking/mdp/rewards.py:26-33`):

r = exp(−‖e‖² / σ²),

so r = 1 at zero error and decays with error. σ decides which errors the term "sees" (computed):

| error ‖e‖ | σ = 0.3 m | σ = 0.05 m |
|---|---|---|
| 5 cm | 0.9726 | 0.3679 |
| 1 cm | 0.9989 | 0.9608 |

- With σ = 0.3 m the reward barely changes between 1 cm and 5 cm: no push toward precision, but a usable signal from
  far away.
- With σ = 0.05 m it is the reverse.

So papers often use two kernels per quantity, one coarse and one fine (e.g. PolicyIK, and the "coarse" and "fine"
orientation terms of 2609.18930).

**Penalty terms** have negative weights. In the G1 tracking task (`tracking_env_cfg.py:209-249`):
- action change ‖a_t − a_{t−1}‖², weight −0.1, for smooth motion;
- being at joint limits, weight −10;
- self-collisions, weight −10.

The G1 tracking rewards, for comparison:
- body root position and orientation (w = 0.5 each; σ = 0.3 m and 0.4 rad);
- body link positions and orientations (w = 1.0 each);
- link velocities (w = 1.0).

The Taku reward is not public; ours has to be designed.

## 4.6 Episodes: termination and time-out

- **Episode length.** G1 tracking episodes last 10 s = 10 / (0.005 × 4) = 500 network steps
  (`tracking_env_cfg.py:312`; formula at `manager_based_rl_env.py:111`).
- **Termination** (`tracking_env_cfg.py:257-275`, functions in `tasks/tracking/mdp/terminations.py`). The episode
  ends early if any of these hold:
  - the robot's root height differs from the reference's by more than 0.25 m;
  - its tilt differs too much: the vertical component of the gravity direction in the root frame (1 = upright,
    0 = lying on its side) differs from the reference's by more than 0.8;
  - an end effector's height differs by more than 0.25 m.
- **Why end early.** A run that has gone badly would otherwise fill the batch with useless states.
- **Time-outs are different.** The robot did nothing wrong; the clock ran out. So the return should not be cut to
  zero there. rsl_rl adds γ·V(s_t) to the last reward of a timed-out episode, as an estimate of the reward that
  would have followed (`mjlab/.venv/lib/python3.13/site-packages/rsl_rl/algorithms/ppo.py:154-156`).

## 4.7 PPO settings and what they mean in robot time

mjlab's G1 tracking settings (`rl_cfg.py:12-45`):

- N = 4096 robots, K = 24 steps each: 98,304 transitions per iteration;
- 5 epochs over the batch, 4 minibatches of 98,304 / 4 = 24,576;
- actor and critic: MLPs 512 → 256 → 128 with ELU activations (the same shape as the Taku network);
- clip 0.2, entropy coefficient 0.005, learning rate 1e-3 adapted to a KL target of 0.01, λ = 0.95;
- γ = 0.99. At 50 Hz the effective horizon 1/(1 − γ) = 100 steps is 2 s of robot time. A controller that should plan
  further ahead needs a larger γ, and a 100 Hz controller with the same γ looks only 1 s ahead.

**Curriculum** means changing the task difficulty during training, for example widening the target range as the
policy improves. mjlab has a curriculum manager (`mjlab/src/mjlab/managers/curriculum_manager.py`); the velocity
task uses one (`mjlab/src/mjlab/tasks/velocity/mdp/curriculums.py`).

---

# Lesson 5: the Taku controller, piece by piece

Sources:
- the HF Space `VectorW/dyna-taku-parody`. Its README says it is a personal (fan) project, released with Dyna
  Robotics' permission, not an official Dyna product;
- its controller code `scratch/taku_ref/wbc.js`, which says it is a line-for-line port of Taku's training code;
- the network metadata `scratch/taku_ref/policy.json`. Its `source` field is
  `logs/rsl_rl/taku_wbc/2026-10-12_11-17-33_v5/model_12498.pt`: trained with rsl_rl, iteration 12,498.

The X post itself could not be fetched. Numbers in this lesson are printed by `docs/lessons/lesson5_taku.py`.

## Symbols and terms

| Symbol / term | Meaning |
|---|---|
| footprint | the desired pose of the base on the floor: (x, y, ψ), ψ = heading (yaw) angle |
| twist | a base velocity command (v_x, v_y, ω_z): forward speed, sideways speed, turning rate |
| swerve module | a wheel unit that can both steer (turn the wheel's heading) and roll |
| p_tgt, p_ref | a target point as commanded, and its smoothed version that the network sees |
| quaternion | 4 numbers (w, x, y, z) with unit length that store a rotation (5.3) |
| rot6d | a rotation stored as the first two columns of its rotation matrix (5.3) |
| base yaw frame | a frame at the base position whose x axis points along the base's heading, with z vertical (5.2) |

## 5.1 The robot, as the controller sees it

Taku is Dyna's wheeled humanoid. Its joints (from `policy.json`), next to the R1 Pro's (Lesson 1):

| Part | Taku | R1 Pro |
|---|---|---|
| Base | 4 swerve modules: 4 steering joints + 4 wheel joints | 3 swerve modules: 3 + 3 |
| Torso | 4: `folding_low`, `folding_high`, `waist_pitch` (bend), `waist_yaw` (turn) | 4: `torso_joint1-3` (bend), `torso_joint4` (turn) |
| Head | 3 joints (observed, not controlled by this network) | none (the head is fixed) |
| Arms | 2 × 7 | 2 × 7 |

The bodies are close enough that the design carries over almost directly.

## 5.2 The command: five points, three orientations, one footprint

The code calls the command set "URR" (the files don't say what it stands for). It contains:

| Key | Position (3) | Orientation | Where on the robot it is measured |
|---|---|---|---|
| `chest` | yes | yes | 0.143 m above the origin of `torso_waist_pitch_link` |
| `ee_l`, `ee_r` | yes | yes | sites `left_/right_ee_fk_target_frame` (the hand points) |
| `elbow_l`, `elbow_r` | yes | no | fixed offsets from the elbow links |
| footprint | (x, y, ψ) of the base | | `agv_base` |

Why chest and elbows as well as hands? Lesson 1.4 counted 9 free numbers left after fixing both hands' poses. The chest
pose and elbow positions pin most of them down, so a recorded human motion fixes the whole posture.

Where commands come from in the demo (`wbc.js:102-154`):
- **Clips:** recorded motions, shifted and rotated to start at the robot's current base pose (`wbc.js:113-130`).
- **Teleoperation:** you drag the hands; the footprint integrates a twist; the elbow targets are set to wherever the
  robot's elbows currently are (`wbc.js:142`). The elbow error is then always zero, so the network is free to place
  the elbows. The code comment calls this "no elbow preference".

The second case is our case: a UMI policy gives hand poses only.

**Base yaw frame.** Every position goes into the observation relative to the base, rotated by −ψ
(`wbc.js:193`):

p_b = ( R_z(−ψ)·(p_xy − base_xy),  p_z ).

The height p_z is kept as world height. Then the controller's inputs don't depend on where the robot is in the room
or which way it faces, only on where the targets are relative to it.

## 5.3 Two ways to store a rotation

**Quaternion.** A rotation by angle θ about unit axis u is q = (cos(θ/2), u·sin(θ/2)): 4 numbers, unit length.
q and −q give the same rotation, so the code flips signs to keep w ≥ 0 when it compares rotations
(`wbc.js:177, 181`). MuJoCo stores body orientations as quaternions. The heading is
ψ = atan2(2(wz + xy), 1 − 2(y² + z²)) (`wbc.js:24`).

**rot6d.** The first two columns of the rotation matrix R (Lesson 1.2): 6 numbers. The third column is their cross
product, so nothing is lost. Networks get rot6d rather than quaternions because it changes continuously with the
rotation. A quaternion jumps between q and −q, and angles jump at ±180°. The code takes R_z(−ψ)·R (the rotation in
the base yaw frame) and writes its first two columns (`wbc.js:194-198`).

Headings get the same care: the footprint heading error Δψ goes in as (sin Δψ, cos Δψ) (`wbc.js:201`), which has no
jump at ±π.

## 5.4 The 172 inputs

From `policy.json` and `wbc.js:189-223` (sums checked in `lesson5_taku.py:15-22`):

| Term | Size | Contents |
|---|---|---|
| `urr_ref` | 37 | footprint: (Δx, Δy) in the base yaw frame + (sin Δψ, cos Δψ) = 4; 5 points × 3 = 15; 3 orientations × 6 (rot6d) = 18 |
| `urr_ref_vel` | 18 | footprint velocity 3 + 5 point velocities × 3 = 15 (no angular velocities) |
| `urr_robot` | 33 | the same 5 points and 3 orientations, measured on the robot now: 15 + 18 |
| `joint_pos` | 25 | q − q_default for 4 steering + 4 torso + 3 head + 14 arm joints |
| `joint_vel` | 29 | those 25 plus the 4 wheel speeds |
| `base_lin_vel` | 3 | base velocity in the base frame |
| `base_ang_vel` | 3 | base angular velocity |
| `gravity` | 3 | world "down" written in the base frame (`wbc.js:219`) |
| `actions` | 21 | the previous action |
| **total** | **172** | |

Note what is absent: the raw target p_tgt. The network sees only the smoothed p_ref (5.6) and the robot's own current
points, and must work out the error itself.

## 5.5 The network and the action

**Network.**
- An MLP 172 → 512 → 256 → 128 → 21 with ELU, plus the input normalizer of Lesson 4.3 (ε = 0.01).
- That is 172·512 + 512 + 512·256 + 256 + 256·128 + 128 + 128·21 + 21 = 255,509 weights and biases. The normalizer's
  mean starts at float index 255,509 in the weight file, which confirms the count (`lesson5_taku.py:25`).
- This is the same shape as mjlab's default for G1 tracking (Lesson 4.7).

**Action, 21 numbers** (`wbc.js:300-304`):
- **18 joint targets:** q* = q_default + s·a with q_default = 0, s = 0.3 for the 4 torso joints and 0.5 for the 14 arm
  joints (Lesson 4.2).
- **3 base twist numbers:** (v_x, v_y, ω_z) = clip(a, −1, 1) ⊙ (0.6 m/s, 0.6 m/s, 1.0 rad/s).
- The wheels are not controlled by the network. Code outside the network turns the twist into steering angles and
  wheel speeds. That code is in the demo's worker, which we have not read. The standard way for a module at position
  (x_i, y_i) from the base center: its velocity is (v_x − ω_z·y_i, v_y + ω_z·x_i). The steering angle is that
  vector's direction, and the wheel speed is its length divided by the wheel radius, 0.0625 m in `policy.json`.

**PD gains** (from `policy.json`):

| Joint | kp | kv |
|---|---|---|
| `folding_low` | 8000 | 1365.99 |
| `folding_high` | 8000 | 873.28 |
| `waist_pitch` | 4000 | 335.53 |
| `waist_yaw` | 4000 | 200.83 |
| shoulders (3 per arm) | 400 | 36.53 / 37.39 / 21.66 |
| elbow | 250 | 16.60 |
| wrists (3 per arm) | 60 | 2.36 / 2.52 / 2.43 |

## 5.6 The reference filter: smoothing the targets

`wbc.js:157-186` (one position: `lesson5_taku.py:29-57`). Every control step (dt = 0.01 s), for each point:

1. Let Δ = p_tgt(t) − p_tgt(t − dt), the target's change this step. If ‖Δ‖ < 0.025 m, add Δ to p_ref directly.
   Small changes pass through with no lag.
2. Let e = p_tgt − p_ref. Move p_ref toward p_tgt by min(a·‖e‖, v_max·dt), with a = 1 − exp(−dt/τ).
3. The reference velocity (p_ref(t) − p_ref(t − dt)) / dt goes into the observation (`urr_ref_vel`).

With τ = 0.2 s and v_max = 1.0 m/s: a = 1 − exp(−0.01/0.2) = 0.04877, and the cap is 1.0 × 0.01 = 0.010 m per step.

- When ‖e‖ < 0.010 / 0.04877 = 0.2050 m, the a·‖e‖ term is smaller: p_ref closes the gap exponentially with time
  constant τ = 0.2 s.
- Above that, it moves at the speed cap of 1 m/s.

Computed responses to a target that jumps once and then stays:

| Jump | after the first step | within 1 cm after | peak reference speed |
|---|---|---|---|
| 2 cm (below the 2.5 cm pass-through threshold) | 2.00 cm (passed through) | 0.01 s | 2.00 m/s |
| 10 cm | 0.49 cm | 0.47 s | 0.49 m/s |
| 50 cm | 1.00 cm | 0.90 s | 1.00 m/s |

The same logic is used for:
- orientations: pass-through below 0.1 rad, speed cap 2.5 rad/s;
- the footprint: τ = 0.4 s, 0.5 m/s, 2.5 rad/s.

**Why this design.**
- Large jumps would saturate the motors (Lesson 2.2) and ask for impossible motion. The filter turns them into
  reachable, smooth references.
- A stream of small changes, like a teleoperator or a policy streaming hand poses at a high rate, passes through
  unchanged.
- The network sees both where to be (`urr_ref`) and how fast that point is moving (`urr_ref_vel`), so it can move
  with the target instead of lagging behind it.

## 5.7 What is not public

None of the following is in the files:
- the reward;
- how commands were sampled in training;
- terminations;
- randomization;
- the physics step;
- the number of parallel robots.

Those form the training recipe, and designing them for the R1 Pro is the main research work of this task.

---

# Lesson 6: from simulator to the real robot

No script for this lesson; pointers are to mjlab settings and to papers.

## Symbols and terms

| Symbol / term | Meaning |
|---|---|
| sim-to-real gap | every way the simulator differs from the real robot |
| domain randomization | sampling simulator parameters (masses, friction, ...) differently for each robot copy, so the policy has to work for all of them |
| latency | the delay between measuring the state and the motor acting on the network's answer |
| privileged information | quantities the simulator knows exactly but the real robot cannot measure |
| teacher-student | train a "teacher" policy with privileged inputs, then train a "student" with only real inputs to copy it |
| sim-to-sim | testing a policy in a second, different simulator before hardware |

## 6.1 Where the simulator is wrong

For the R1 Pro specifically:

- **Masses and inertias** come from CAD files. Cables, covers and grippers make the real robot differ.
- **Motors.** The simulation needs the motors' own inertia, which the URDF doesn't give (we used a stand-in). Real motors also
  have friction, gear backlash, and torque limits that fall off at high speed.
- **Delays.** The real loop of reading sensors, running the network, sending targets and the motor reacting takes
  milliseconds. One control step at 100 Hz is 10 ms.
- **Sensors.** Joint encoders have offsets; the base velocity has to be estimated from wheel and inertial sensors.
- **The base.** Our plan models the base as joints that follow the twist command directly, with no wheels. The real
  base accelerates within limits and its wheels can slip. The training model needs at least a lag and acceleration
  limits on the base's response; how much detail is needed is an open design question.

## 6.2 Randomize what you can't measure

Domain randomization (introduced by Tobin et al., arXiv 1703.06907; used for legged robots by Tan et al., arXiv
1804.10332) samples uncertain parameters per robot copy, so the policy can't rely on any one exact value.

mjlab's G1 tracking task randomizes (`mjlab/src/mjlab/tasks/tracking/tracking_env_cfg.py:165-205`):

| Event | When | Range |
|---|---|---|
| push (set the base velocity) | every 1–3 s | x, y ±0.5 m/s; z ±0.2 m/s; roll, pitch ±0.52 rad/s; yaw ±0.78 rad/s (`:30-37`) |
| center-of-mass offset of the torso | at startup | x ±0.025 m, y and z ±0.05 m |
| joint encoder bias | at startup | ±0.01 rad |
| foot friction | at startup | 0.3 to 1.2 |

On top of this: the observation noise of Lesson 4.3. mjlab can also delay actuator commands by a random number of
physics steps (`mjlab/src/mjlab/actuator/actuator.py:67-82`).

The cost: a policy that must work for every sampled world is more cautious and less precise in any single one. Ranges
should cover the real uncertainty and not much more.

## 6.3 Information the real robot doesn't have

- **Asymmetric actor-critic** (Lesson 4.3) handles it for the critic.
- **Teacher-student.** Train a teacher with privileged inputs (true friction, true masses, true base velocity). Then
  train a student, which sees only real inputs plus its recent history, to output what the teacher would. Used for
  legged robots by Lee et al. (arXiv 2010.11251), and in COWBOY (2610.28948) to distill several experts into one
  student.
- **Adapting from history.** RMA (arXiv 2107.04034) trains a module that looks at the last stretch of observations and
  actions and infers a compact summary of the environment's parameters. The policy then uses that summary. 2609.18930
  does the same with a Transformer + GRU history encoder: 88.3% success with it, 69.9% without (`docs/papers.md`).

## 6.4 The path to hardware

1. **Sim-to-sim.** Train in MuJoCo Warp, then test the exported policy in plain MuJoCo with different settings, or in
   another simulator. SONIC (2511.07820) trained in Isaac Lab and compared policies in MuJoCo. Anything that breaks
   here would break on the robot.
2. **Hardware, carefully.** Low gains and slow targets first, then the full range.

**Open question for the R1 Pro:** what does its low-level interface accept? We need joint position targets with our
own kp/kv at 100 Hz for the torso and arms, plus a twist command for the base. I have not checked Galaxea's SDK; this
needs to be confirmed before the training design is frozen, because it fixes the action space.

---

# Lesson 7: the bigger picture

## 7.1 Where the 7 papers sit

Two questions sort them: what the controller is told to do, and how the controller is made.

| Paper | What it is told | How it is made |
|---|---|---|
| 2609.18930 (biped + arm) | one gripper pose | PPO (Isaac Lab), with a history encoder |
| 2611.05372 PolicyIK | one gripper pose (arm only) | PPO |
| 2610.28948 COWBOY | gripper pose + gaze point | hand-designed (geometric fabrics); RL only for grasping on top |
| 2511.07820 SONIC | a full-body reference motion | PPO at large scale (up to 128 GPUs) |
| 2610.28480 SuperMimic | a full-body reference motion | a learned simulator model used to train the policy by gradients (abstract only) |
| 2604.12509 WHOLE-MoMa | task progress (doors, drawers) | offline RL on data from a hand-tuned controller |
| 2610.08381 Legs to Wheels | human video → robot motion | kinematic retargeting (no learned controller) |

Taku and our plan sit between the first two rows and SONIC. The command is a few body points (hands, plus chest and
elbows when available), and the controller is trained by PPO.

## 7.2 Why split "what to do" from "how the body does it"

The note you were given describes a two-layer stack:

1. A manipulation policy, trained on UMI data, outputs gripper poses.
2. A whole-body controller turns those into joint commands.

Reasons this is robust:
- The upper layer never sees the robot's joints. UMI data has no joints in it, so the same data and policy can drive
  different robots.
- Balance, torque limits, joint limits and base motion are handled in the lower layer. That layer can be trained in
  simulation with unlimited data, because its task (reach this pose) is easy to state and to reward.
- Each layer can be tested on its own: the controller's tracking error in centimeters and degrees, and the policy's
  task success.

The cost: the upper layer can ask for poses that the body cannot reach quickly. The interface (rates, smoothing,
what "reachable" means) needs care. The Taku filter in Lesson 5.6 is one answer.

## 7.3 The startup's topics

I don't know the startup's stack. These are the standard meanings and how each connects to this project.

**Locomotion** is moving the base: walking for legged robots, driving for wheeled ones. For legs, RL in massively
parallel simulation is the standard method: Lee et al. 2020 (arXiv 2010.11251), Rudin et al. 2021 (arXiv
2109.11978), RMA 2021 (arXiv 2107.04034). It is the same recipe as Lessons 3–6, with a velocity command instead of
hand poses. For the R1 Pro, locomotion is the base twist inside our controller.

**Deformable object manipulation** means cloth, cables, bags, food.
- Hard because the object's state is a whole shape (thousands of numbers, often hidden by folds), and simulating it
  accurately and fast is difficult.
- So most current systems learn from real demonstrations instead of simulation. π0 (arXiv 2410.24164) shows laundry
  folding; FlingBot (arXiv 2105.03655) learns fast flinging motions to unfold cloth.
- The whole-body connection: these tasks need two hands, a large workspace (reaching across a table, bending down to
  a basket) and smooth, compliant motion. That is the job of the controller under the policy.

**In-context learning** means the model changes its behavior based on what is in its input, with no weight updates.
Two forms are relevant:
- adapting to the current conditions from recent history, inside a controller (RMA; the history encoder of
  2609.18930; Lesson 6.3);
- learning a new task from a few demonstrations given as a prompt. For example, In-Context Imitation Learning via
  Next-Token Prediction (arXiv 2408.15980) feeds demonstration trajectories into a Transformer policy, which then
  performs the task.

**Pre-training and post-training robot models.**
- Pre-training: train one large model on very diverse data (many robots and tasks, plus web images and text), giving
  a vision-language-action model (VLA). Examples: OpenVLA (arXiv 2406.09246), π0 (arXiv 2410.24164).
- Post-training: adapt it to one robot and task, by fine-tuning on that robot's demonstrations (as in your RoboTwin
  work) and by RL.
- Policies that output actions as chunks of future poses are often trained with diffusion or flow models
  (Diffusion Policy, arXiv 2303.04137).
- When such a model outputs gripper poses (as UMI-trained policies do, arXiv 2402.10329), a whole-body controller is
  what lets the same pre-trained model run on a new body. That makes our project the lowest layer of the same stack.
