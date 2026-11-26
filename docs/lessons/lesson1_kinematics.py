"""Numbers for docs/THEORY.md Lesson 1 (poses, forward kinematics, inverse kinematics). CPU only.

usage (from r1pro-wbc/): mjlab/.venv/bin/python docs/lessons/lesson1_kinematics.py
"""

import os
import re
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

np.set_printoptions(precision=4, suppress=True)
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
URDF = os.path.join(ROOT, "galaxea_urdf/R1Pro/urdf_r1pro_g1z_2026/urdf/r1pro_2026.urdf")
EE = "left_gripper_link"


# ---------------------------------------------------------------- 1. joint count
root = ET.parse(URDF).getroot()
joints = {j.get("name"): j for j in root.findall("joint")}
movable = [n for n, j in joints.items() if j.get("type") != "fixed"]
print(f"[1] movable joints: {len(movable)}")


# ---------------------------------------------------------------- 2. FK by hand from the URDF
def rot_rpy(r, p, y):  # URDF convention: R = Rz(y) Ry(p) Rx(r)
    cx, sx, cy, sy, cz, sz = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def rot_axis(axis, q):  # rotation by angle q about a unit axis (Rodrigues' formula)
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(q) * K + (1 - np.cos(q)) * K @ K


def T(R=np.eye(3), p=np.zeros(3)):
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = R, p
    return M


child_to_joint = {j.find("child").get("link"): j for j in joints.values()}
chain = []  # joints from base_link out to EE
link = EE
while link in child_to_joint:
    j = child_to_joint[link]
    chain.append(j)
    link = j.find("parent").get("link")
chain.reverse()
print(f"[2] chain base_link -> {EE}: {len(chain)} joints "
      f"({sum(j.get('type') != 'fixed' for j in chain)} movable): "
      + ", ".join(j.get("name") for j in chain))


def fk_by_hand(q):  # q: dict joint name -> angle; missing joints are 0
    M = np.eye(4)
    for j in chain:
        o = j.find("origin")
        xyz = [float(v) for v in o.get("xyz", "0 0 0").split()]
        rpy = [float(v) for v in o.get("rpy", "0 0 0").split()]
        M = M @ T(rot_rpy(*rpy), np.array(xyz))  # fixed offset parent -> joint frame
        if j.get("type") != "fixed":
            axis = [float(v) for v in j.find("axis").get("xyz").split()]
            M = M @ T(rot_axis(axis, q.get(j.get("name"), 0.0)))  # motion of the joint
    return M


# ---------------------------------------------------------------- MuJoCo model (same loading as setup/load_r1pro_urdf.py)
mesh_dir = os.path.join(os.path.dirname(os.path.dirname(URDF)), "meshes")
s = open(URDF).read().replace("package://r1pro_urdf/meshes/", "")
s = re.sub(r"(<robot\b[^>]*>)", lambda mt: mt.group(1) + f'<mujoco><compiler meshdir="{mesh_dir}" '
           'balanceinertia="true" discardvisual="true" fusestatic="false"/></mujoco>', s, count=1)
m = mujoco.MjModel.from_xml_string(s)
d = mujoco.MjData(m)
ee_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, EE)
arm = [f"left_arm_joint{i}" for i in range(1, 8)]
qadr = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in arm]
dadr = [m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in arm]
lo = np.array([m.jnt_range[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)][0] for n in arm])
hi = np.array([m.jnt_range[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)][1] for n in arm])


def fk_mujoco(q_arm):
    d.qpos[:] = 0
    d.qpos[qadr] = q_arm
    mujoco.mj_kinematics(m, d)
    mujoco.mj_comPos(m, d)  # needed by mj_jacBody below
    return T(d.xmat[ee_id].reshape(3, 3).copy(), d.xpos[ee_id].copy())


def rot_err_deg(Ra, Rb):  # angle of the rotation that takes Ra to Rb
    c = (np.trace(Ra.T @ Rb) - 1) / 2
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


for label, q_arm in [("q = 0", np.zeros(7)),
                     ("q_a", np.array([-0.8, 0.6, 0.3, -1.2, 0.4, 0.3, 0.2]))]:
    Mh = fk_by_hand(dict(zip(arm, q_arm)))
    Mm = fk_mujoco(q_arm)
    print(f"[2] {label}: q_arm = {q_arm}")
    print(f"    p (by hand) = {Mh[:3, 3]}   p (MuJoCo) = {Mm[:3, 3]}")
    print(f"    R (by hand) =\n{Mh[:3, :3]}")
    print(f"    |p diff| = {np.linalg.norm(Mh[:3, 3] - Mm[:3, 3]):.2e} m, "
          f"R diff angle = {rot_err_deg(Mh[:3, :3], Mm[:3, :3]):.2e} deg")


# ---------------------------------------------------------------- 3. arm segment lengths (for the 2-link example)
def joint_pos_world(name, q_arm=np.zeros(7)):
    d.qpos[:] = 0
    d.qpos[qadr] = q_arm
    mujoco.mj_kinematics(m, d)
    jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)
    return d.xanchor[jid].copy()


L1 = np.linalg.norm(joint_pos_world("left_arm_joint4") - joint_pos_world("left_arm_joint2"))
L2 = np.linalg.norm(joint_pos_world("left_arm_joint6") - joint_pos_world("left_arm_joint4"))
print(f"[3] shoulder(joint2)->elbow(joint4) = {L1:.4f} m, elbow(joint4)->wrist(joint6) = {L2:.4f} m")

# 2-link planar IK, closed form: target (x, y), lengths L1, L2
x, y = 0.30, 0.25
c2 = (x * x + y * y - L1 * L1 - L2 * L2) / (2 * L1 * L2)
print(f"[3] target ({x}, {y}): cos(theta2) = {c2:.4f}")
for sign in (+1, -1):
    t2 = sign * np.arccos(c2)
    t1 = np.arctan2(y, x) - np.arctan2(L2 * np.sin(t2), L1 + L2 * np.cos(t2))
    px, py = L1 * np.cos(t1) + L2 * np.cos(t1 + t2), L1 * np.sin(t1) + L2 * np.sin(t1 + t2)
    print(f"    solution: theta1 = {t1:.4f} rad, theta2 = {t2:.4f} rad -> FK gives ({px:.4f}, {py:.4f}), "
          f"hand angle theta1 + theta2 = {t1 + t2:.4f} rad")
far = L1 + L2 + 0.1
print(f"[3] target at distance {far:.4f} m: cos(theta2) = {(far**2 - L1**2 - L2**2) / (2 * L1 * L2):.4f} (> 1: no solution)")


# ---------------------------------------------------------------- 4. redundancy: two arm configs, same gripper pose
def ik(target, q0, iters=500):
    """Numerical search: repeatedly change q a little in the direction that shrinks the pose error."""
    q = q0.copy()
    jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    for _ in range(iters):
        M = fk_mujoco(q)
        e_p = target[:3, 3] - M[:3, 3]
        Re = target[:3, :3] @ M[:3, :3].T  # remaining rotation, as an axis * angle vector
        ang = np.arccos(np.clip((np.trace(Re) - 1) / 2, -1, 1))
        w = np.array([Re[2, 1] - Re[1, 2], Re[0, 2] - Re[2, 0], Re[1, 0] - Re[0, 1]])
        e_r = w * (ang / (2 * np.sin(ang))) if ang > 1e-9 else 0.5 * w
        mujoco.mj_jacBody(m, d, jp, jr, ee_id)
        J = np.vstack([jp[:, dadr], jr[:, dadr]])
        e = np.concatenate([e_p, e_r])
        dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), e)
        q = np.clip(q + dq, lo, hi)
    return q


q_a = np.array([-0.8, 0.6, 0.3, -1.2, 0.4, 0.3, 0.2])
target = fk_mujoco(q_a)
q_b = ik(target, q_a + np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]))
Mb = fk_mujoco(q_b)
print(f"[4] q_a = {q_a}\n    q_b = {q_b}\n    q_b - q_a = {q_b - q_a}")
print(f"    gripper pose difference: {np.linalg.norm(Mb[:3, 3] - target[:3, 3]) * 1000:.3f} mm, "
      f"{rot_err_deg(Mb[:3, :3], target[:3, :3]):.4f} deg")
ea = joint_pos_world("left_arm_joint4", q_a)
eb = joint_pos_world("left_arm_joint4", q_b)
print(f"    elbow (joint4) position: q_a {ea}, q_b {eb}, moved {np.linalg.norm(ea - eb) * 100:.1f} cm")
