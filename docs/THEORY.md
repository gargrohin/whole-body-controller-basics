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

## The build plan, in stages

We don't build the full controller in one go. Each stage adds one piece, so that when something breaks we know which
piece did it.

| Stage | What moves | What the controller is asked | Status |
|---|---|---|---|
| 1 | torso and both arms; the base is bolted in place | put both grippers at target poses near the robot | built and test-trained (the hands still end up far from the targets) |
| 2 | the base can drive too | the same, with targets anywhere around the robot | planned |
| 3 | everything | smooth, moving targets like a UMI policy streams, plus the randomization needed for the real robot (Lesson 6) | planned |

Grasping and the real robot come after these. The later stages may change as we learn from the earlier ones.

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

The physics details behind Lessons 2 and 3 are in Appendix A at the end of this doc (optional).

They matter when building, not for following the papers. **For the ML side, Lessons 4 and 5 matter most.** After
them, read Rudin et al. 2021, then 2609.18930 (reading list below).

## Lesson plan

All seven lessons are written below. Each lesson only uses terms defined in earlier ones. Short on time: the 12 ideas
above, then Lessons 4 and 5.

| # | Topic | Script |
|---|---|---|
| 1 | How a robot body is described: joints, positions and orientations of parts, computing the hand's position from the joint angles, and the reverse | `lesson1_kinematics.py` |
| 2 | How a joint is actually moved: motors, torque, and the feedback rule that turns a target angle into a motor torque | (details: Appendix A, `lesson2_pd.py`) |
| 3 | What a physics simulator computes each step, and why we run thousands of copies at once on a GPU | (details: Appendix A, `lesson3_sim.py`) |
| 4 | Whole-body control as an RL problem: what the network sees, what it outputs, what it is rewarded for, when an episode ends | (mjlab code) |
| 5 | The Taku controller from the X post, piece by piece | `lesson5_taku.py` |
| 6 | Moving from simulator to the real robot | (mjlab code) |
| 7 | How the 7 papers fit together; the startup's topics (locomotion, deformable objects, in-context learning, pre- and post-training robot models); the basics of deformable objects (7.4) | |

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
| Your 7, after the two above | arXiv 2511.07820, "SONIC" (NVIDIA) | The same idea at large scale: one big controller for many kinds of whole-body motion, trained on up to 128 GPUs. Shows where this field is heading |
| Your 7 | arXiv 2610.28948, "COWBOY" (CMU) | Same interface as ours (gripper target in, base and arm commands out) on a wheeled robot, but the controller is hand-designed, with RL used for grasping on top |
| Your 7 | arXiv 2610.28480, "SuperMimic" (Berkeley) | A faster way to train tracking controllers, using a learned model of the simulator. Our notes only cover the abstract (the full text didn't load) |
| Your 7 | arXiv 2604.12509, "WHOLE-MoMa" (TU Darmstadt) | Offline RL on data from a hand-tuned controller, for doors and drawers. Less related to our setup |
| Your 7 | arXiv 2610.08381, "From Legs to Wheels" | Turning human motion videos into motion for a wheeled robot; no learned controller. Least related; skim |
| Deformables, 1 | J. Zhu et al., "Challenges and Outlook in Robotic Manipulation of Deformable Objects", arXiv 2105.01767 (2021) | A survey: why deformables are hard and the main approaches. Read first |
| Deformables, 2 | T. Zhao et al., "Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware" (ALOHA), arXiv 2304.13705 (2023); "ALOHA Unleashed", arXiv 2410.13126 (2024) | Two-arm robots trained from real demos; the second scales this up to harder tasks |
| Deformables, 3 | Z. Fu et al., "Mobile ALOHA", arXiv 2401.02117 (2024) | The same on a mobile robot with whole-body teleoperation: close to our R1 Pro setting |
| Deformables, 4 | H. Ha and S. Song, "FlingBot", arXiv 2105.03655 (2021); A. Canberk et al., "Cloth Funnels", arXiv 2210.09347 (2022) | Cloth-specific: flinging to unfold, and bringing a garment into a standard pose before folding |
| Deformables, 5 | X. Lin et al., "SoftGym", arXiv 2011.07215 (2020); H. Lu et al., "GarmentLab", arXiv 2411.01200 (2024) | Simulators and benchmarks for deformables: what simulating them takes |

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

The detailed version, with formulas and measurements, is in Appendix A at the end of this doc. You don't need it.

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

The detailed version is in Appendix A at the end of this doc. You don't need it.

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

**Why meshes are slow.** A mesh is a surface made of many small triangles. The R1 Pro's collision meshes have about
400,000 corner points in total. To decide whether two meshes touch, and where, the simulator has to search over their
shapes for the closest pair of points. That search takes many small steps, and it gets slower the more detailed the
shapes are. It is repeated for every pair of parts that might touch, at every step, for every robot copy.

**Why simple shapes are fast.** A sphere is just a center and a radius. Two spheres touch when the distance between
their centers is less than the sum of their radii: one formula, no search. A capsule (a cylinder with rounded ends)
is a line segment plus a radius, so two capsules touch when the closest distance between their two segments is less
than the sum of their radii; there is a direct formula for that too. Boxes take a little more work but are still a
fixed, small amount of math. The cost doesn't depend on how detailed the robot's real shape is.

On a GPU this matters even more. Thousands of robot copies run the same simple formula side by side, while mesh
searches take different amounts of work from case to case, so the fast copies end up waiting for the slow ones.

**The tradeoffs.** Simple shapes only roughly match the real robot, and that has costs:

- **Too big or too small.** If a box is bigger than the real part, the policy thinks it hits things when it
  wouldn't, so it learns to stay away, and loses some of the workspace (for example, the hands can't come as close to
  each other or to the chest). If a box is smaller, the policy may learn motions that collide on the real robot. The
  usual choice is to make shapes slightly bigger, for safety.
- **Touching objects.** For grasping, the exact shape of the gripper and fingers matters: a box doesn't grip like real
  fingers. Stage 1 of our build (see "The build plan" near the top) doesn't grasp (the fingers are locked), so boxes are fine. A later stage that handles
  objects may need more accurate shapes for the gripper, even if the rest of the robot stays simple.
- **Which pairs can collide.** Skipping pairs that can never touch saves time, but skipping a pair that can touch
  means the simulator lets those parts pass through each other, and the policy may learn to use that. The builder
  noted one such gap: the gripper against its own upper arm is not checked yet.
- **Manual work.** Someone has to fit the shapes, and mistakes are silent.

**Middle grounds.** A mesh can be simplified (fewer triangles), or split into a few convex pieces, a common option
called convex decomposition. These are more accurate than boxes and cheaper than the full mesh. A model can also mix
them: simple shapes for most of the body, more detail only where it matters, such as the fingers.

The detailed meshes are still useful for looks: they stay in the model as visual-only shapes, which cost nothing in
the physics and are only used when rendering videos.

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

## 4.8 The network: why a small MLP

The controller is a small fully connected network (an MLP): three hidden layers of 512, 256 and 128 units with ELU
activations, about 220,000 parameters. The critic has the same shape. Nobody tuned this for the R1 Pro; we copied a
shape with a long track record.

**Where the choice comes from:**

| Source | Year | Network |
|---|---|---|
| legged_gym, the open-source code released with Rudin et al. (arXiv 2109.11978) | 2021 | 512 → 256 → 128, ELU (its default PPO config): the origin of this shape |
| mjlab's G1 motion-tracking task (`mjlab/src/mjlab/tasks/tracking/config/g1/rl_cfg.py:13-27`) | 2026 | the same |
| Taku, the controller from the X post (`policy.json`, Lesson 5; its training log is dated 2026-10-12) | 2026 | the same, 172 inputs → 21 outputs |
| COWBOY's grasping experts (2610.28948) | 2026 | 512 → 256 → 128 → 64 |
| PolicyIK (2611.05372) | 2026 | smaller: two layers of 256 |

So the shape comes from 2021, and the 2026 work that does the same narrow job still uses it.

**Why such a small network is normal here:**
- **The input is a short list of numbers,** around a hundred: targets, joint angles, speeds. There are no images.
  The mapping from these to joint targets is smooth and fairly simple.
- **It runs on the robot 100 times a second.** A small network takes well under a millisecond on a CPU.
- **PPO trains small networks quickly and stably,** and with thousands of simulated robots the limit is usually the
  reward and the training targets, not the network's size.

**What has changed since 2021** is not the basic MLP but what is added around it:
- **SONIC (2511.07820)** uses networks of up to 42M parameters, because it learns to copy hundreds of hours of very
  different human motions. A broader task needs a bigger network.
- **2609.18930** adds a small sequence model (a Transformer and a GRU) that reads the last few observations. It reports
  88% success with it and 70% without, because the history helps the controller infer things it can't measure
  directly (Lesson 6.3).

Whether a bigger network or a history model helps the R1 Pro is an open question we can test later. Our Stage 1
results suggest the plain MLP is enough for the fixed-base case.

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

## 7.4 Deformable objects: the basic ideas

A rigid object, like a cup, is fully described by its pose: 6 numbers. A deformable object, like a shirt, a cable or
dough, changes shape, so describing it takes the position of every point on it: thousands of numbers. Much of it is
also hidden (folds, the side facing away from the camera). That one fact causes most of the difficulty:

- **Seeing it.** You can't measure the full state, so the robot works from camera images or point clouds and has to
  guess the rest.
- **Simulating it.** A simulator has to track all those points and how they bend, stretch and touch themselves.
  Common methods model the object as particles connected by springs, or as small pieces of material. This is far
  slower and less accurate than rigid-body simulation, and the gap to reality is larger, so the "train in simulation
  with PPO" recipe from Lessons 3–6 works much less well than for a robot's own body.
- **Planning for it.** What happens after a pull depends on the whole shape, not a few numbers.

What people do about it, roughly three approaches:

1. **Learn from real demonstrations.** Collect many human demos on real hardware (teleoperation, or a UMI-style
   gripper) and train a policy to imitate them. This is how most recent cloth-folding results were made, and it is
   where pre-trained robot models come in (7.3).
2. **Simulate anyway,** with a dedicated soft-body simulator, accepting the gap, often for perception or for
   pre-training rather than the final policy.
3. **Use simpler actions that are robust to the details,** such as flinging a cloth to spread it flat before
   folding, so that the exact shape matters less.

**Where the whole-body controller fits.** Cloth and other deformables usually need two hands working far apart,
reaching across a table, bending down to a basket, and moving smoothly so the object isn't jerked. The policy decides
where the hands should go; the whole-body controller makes the body get them there.

---

# Appendix A: physics details behind Lessons 2 and 3 (optional)

You don't need this for the project or for the papers; Lessons 2 and 3 have the plain version. It is here for when we
build or debug the simulation model.

## A.1 Lesson 2 in detail: how a joint is driven to an angle

Code: `docs/lessons/lesson2_pd.py`. All numbers below are printed by it. Setup used throughout this lesson:

- the R1 Pro with its chassis fixed in place;
- contacts switched off, so only joints, gravity and motors matter (contacts are Lesson 3);
- physics step 0.005 s, as in mjlab's G1 tasks.

### Symbols and terms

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

### 2.1 What a joint motor does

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

### 2.2 The PD rule: from a target angle to a torque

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

### 2.3 One joint: gravity sag, frequency and damping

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

### 2.4 Stability: why the simulator's time step matters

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


## A.2 Lesson 3 in detail: what a physics simulator computes

Code: `docs/lessons/lesson3_sim.py`. Simulator: MuJoCo 3.16 (CPU) for the checks. mjlab runs the same physics on the
GPU through MuJoCo Warp.

### Symbols and terms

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

### 3.1 The equation the simulator solves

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

### 3.2 Moving time forward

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

### 3.3 Contacts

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

### 3.4 Speed, and why thousands of robots run on one GPU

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
