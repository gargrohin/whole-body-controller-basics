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

## Lesson plan

One lesson at a time; we move on when you say so.

| # | Topic | Status |
|---|---|---|
| 1 | How a robot body is described: joints, positions and orientations of parts, computing the hand's position from the joint angles, and the reverse | written (below) |
| 2 | How a joint is actually moved: motors, torque, and the feedback rule that turns a target angle into a motor torque | not yet |
| 3 | What a physics simulator computes each step, and why we run thousands of copies at once on a GPU | not yet |
| 4 | Whole-body control as an RL problem: what the network sees, what it outputs, what it is rewarded for, when an episode ends | not yet |
| 5 | The Taku controller from the X post, piece by piece | not yet |
| 6 | Moving from simulator to the real robot | not yet |
| 7 | How the 7 papers fit together; then the startup's topics (locomotion, deformable objects, in-context learning, pre- and post-training robot models) | not yet |

## Reading list (optional, alongside the lessons)

You don't need these to follow the lessons. Read them for a second explanation or for more depth.

| When | What | Why |
|---|---|---|
| With Lessons 1–2 | K. Lynch and F. Park, *Modern Robotics* (2017), free PDF and videos at modernrobotics.org. Ch. 2 (configuration space), Ch. 3 (rotations and rigid-body motions), Ch. 4 (forward kinematics), Ch. 6 (inverse kinematics) | The standard textbook for this material, with clear math |
| After Lesson 4 | N. Rudin et al., "Learning to Walk in Minutes Using Massively Parallel Deep Reinforcement Learning", CoRL 2021, arXiv 2109.11978 | The source of the recipe we use: PPO with thousands of simulated robots on one GPU. Our trainer (rsl_rl) and simulator framework (mjlab) come from this line of work |
| After Lesson 5 | arXiv 2609.18930, "Learning Holistic Whole-Body Loco-Manipulation with a Bipedal Mobile Manipulator" (one of your 7) | Closest of the 7 to our task: the controller's only command is one gripper target, and it is trained with PPO. It has full tables of inputs and reward terms |
| After Lesson 5 | arXiv 2611.05372, "PolicyIK" (one of your 7) | The same idea for a single arm, tuned for millimeter accuracy |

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

**Inverse kinematics (IK):** given a target pose T*, find q with f(q) = T*. Matching a pose is 6 equations (3
position, 3 orientation). The number of unknowns is the number of joints in the chain. Three different things can
happen.

**(a) Several separate solutions.** Take a flat 2-joint arm: link lengths L1, L2 and joint angles θ1, θ2, with the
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

(code: `lesson1_kinematics.py:127-133`)

**(b) No solution.** If the target is farther than L1 + L2 = 0.5786 m, then cos θ2 > 1. For example, a target at
0.6786 m gives cos θ2 = 1.7561. Joint limits can also rule out solutions that the geometry allows.

**(c) Infinitely many solutions (redundancy).** The R1 Pro arm has 7 joints for 6 equations. One unknown is left over,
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

How q_b was found (code: `lesson1_kinematics.py:139-155`). The search starts at q_a with joint 3 moved by +1 rad, then
repeats 500 times:

1. Compute the pose error e ∈ ℝ⁶: 3 numbers for position (target minus current) and 3 for orientation (the axis of
   the remaining rotation, scaled by its angle).
2. Compute the **Jacobian** J ∈ ℝ⁶ˣ⁷, where J_ij is how much pose number i changes per unit change of joint j at the
   current q. It is the linear approximation of f near q.
3. Step Δq = Jᵀ (J Jᵀ + λI)⁻¹ e with λ = 10⁻⁴. If f were exactly linear, this would be the smallest step that removes
   the error; λ keeps the step bounded when J is close to singular. Then clip q to the joint limits.

Because the search started elsewhere, it settled on a different member of the family.

**For the whole body.** With the base and torso included, one hand has 14 unknowns and 6 equations, so 8 numbers are
left free. For both hands: 3 (base) + 4 (torso) + 7 + 7 (arms) = 21 unknowns for 12 equations, leaving 9 free. Some
rule has to pick one answer among all of these, for example "keep the torso upright" or "move the base only when the
arm can't reach". This is one reason the Taku controller is also told where the chest and elbows should be (Lesson 5).

## 1.5 What kinematics leaves out

FK and IK are geometry at a single instant. They say nothing about:

- **Speed.** Joints have velocity limits: in the URDF, arm joint 1 is 7.12 rad/s and the torso joints are 2.5 rad/s.
- **Force.** Motors have torque limits: arm joint 1 is 55 N·m, torso joints 100 N·m, wrist joints 18 N·m.
- **Gravity and balance.** A 92.8 kg robot leaning its torso far forward can tip over.
- **Collisions.** An IK solution can pass the hand through the torso.
- **Getting there.** Nothing says how to move smoothly from the current q to a solution.

A classical controller solves IK at every control step and adds hand-written rules for each of these. The approach
we will build instead trains a neural network that maps (target poses, current robot state) to joint commands. The
network is rewarded for tracking the target while the simulator enforces speed, force, gravity and collisions.
Lesson 2 covers the first piece of that: how a joint is actually driven to an angle.
