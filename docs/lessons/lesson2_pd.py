"""Numbers for docs/THEORY.md Lesson 2 (motors and PD control). CPU only.

usage (from r1pro-wbc/docs/lessons/): ../../mjlab/.venv/bin/python lesson2_pd.py

Contacts are switched off so that only the joints, gravity and the PD rule matter (the URDF's full-mesh collision
shapes touch each other at rest; Lesson 3 covers contacts). Physics step dt = 0.005 s, as in mjlab's G1 tasks.
"""

import mujoco
import numpy as np
import scipy.linalg

import r1pro_model

DT = 0.005
torso = [f"torso_joint{i}" for i in range(1, 5)]
arms = [f"{s}_arm_joint{i}" for s in ("left", "right") for i in range(1, 8)]
names = torso + arms
LIMIT = np.array([100.0] * 4 + [55, 55, 25, 25, 18, 18, 18] * 2)  # URDF effort limits (N*m)
KP = np.array([4000.0] * 4 + [400, 400, 400, 250, 60, 60, 60] * 2)  # gains like the Taku file (torso, shoulder, elbow, wrist)
J1 = names.index("left_arm_joint1")


def build(armature):
    """Robot + one MuJoCo position actuator per torso/arm joint (gains set later by set_gains)."""
    sp = r1pro_model.spec()
    for n, lim in zip(names, LIMIT):
        sp.joint(n).armature = armature
        a = sp.add_actuator()
        a.name, a.target, a.trntype = n, n, mujoco.mjtTrn.mjTRN_JOINT
        a.set_to_position(kp=1.0)
        a.forcelimited, a.forcerange = True, [-lim, lim]  # the motor cannot exceed its torque limit
    m = sp.compile()
    m.opt.timestep = DT
    m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
    d = mujoco.MjData(m)
    qa = np.array([r1pro_model.joint(m, n)[0] for n in names])
    va = np.array([r1pro_model.joint(m, n)[1] for n in names])
    return m, d, qa, va


def set_gains(m, kp, kv):
    """Actuator force = kp*(target - q) - kv*qdot, clipped to forcerange. Same three numbers wbc.js:251 writes."""
    m.actuator_gainprm[:, 0] = kp
    m.actuator_biasprm[:, 1] = -kp
    m.actuator_biasprm[:, 2] = -kv


def mass_and_gravity(m, d, qa, va, q):
    """Mass matrix restricted to the torso/arm joints, and their gravity torques, at configuration q."""
    d.qpos[:] = 0
    d.qpos[qa] = q
    d.qvel[:] = 0
    mujoco.mj_forward(m, d)
    M = np.zeros((m.nv, m.nv))
    mujoco.mj_fullM(m, d, M)
    return M[np.ix_(va, va)], d.qfrc_bias[va].copy()  # with qvel = 0, qfrc_bias is the gravity term only


def kv_from_zeta(Ms, kp, zeta):
    return 2 * zeta * np.sqrt(kp * np.diag(Ms))  # zeta = 1 is "critically damped" for each joint on its own


def simulate(model, q_start, q_target, kp, kv, seconds=3.0, explicit=False):
    """Run PD control. explicit=True computes the PD torque in Python and applies it as an external force
    (damping handled explicitly, Euler integrator); otherwise MuJoCo's actuator + implicitfast integrator."""
    m, d, qa, va = model
    d.qpos[:] = 0
    d.qpos[qa] = q_start
    d.qvel[:] = 0
    d.ctrl[:] = q_target
    if explicit:
        m.opt.integrator = mujoco.mjtIntegrator.mjINT_EULER
        set_gains(m, 0.0, 0.0)
    else:
        m.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        set_gains(m, kp, kv)
    mujoco.mj_forward(m, d)
    qs, taus, worst = [], [], 0.0
    for _ in range(int(seconds / DT)):
        d.qfrc_applied[:] = 0
        if explicit:
            tau = np.clip(kp * (q_target - d.qpos[qa]) - kv * d.qvel[va], -LIMIT, LIMIT)
            d.qfrc_applied[va] = tau
        mujoco.mj_step(m, d)
        qs.append(d.qpos[qa[J1]])
        taus.append(tau[J1] if explicit else d.actuator_force[J1])
        worst = max(worst, np.abs(q_target - d.qpos[qa]).max())
        if not np.isfinite(worst) or worst > 1e3:
            break
    return np.array(qs), np.array(taus), worst


q_hold = np.zeros(len(names))
q_hold[J1] = -1.1
q_step = q_hold.copy()
q_step[J1] = -1.2

# ---------------------------------------------------------------- 1. stability
print(f"[1] hold q_step for 3 s, dt = {DT} s; zeta = 1 for every joint")
for armature in (0.0, 0.01):
    model = build(armature)
    Ms, _ = mass_and_gravity(*model, q_step)
    kv = kv_from_zeta(Ms, KP, 1.0)
    w_max = np.sqrt(scipy.linalg.eigh(np.diag(KP), Ms, eigvals_only=True).max())
    c_max = scipy.linalg.eigh(np.diag(kv), Ms, eigvals_only=True).max()
    print(f"    armature {armature}: smallest diagonal inertia {np.diag(Ms).min():.4f} kg*m^2 "
          f"({names[np.diag(Ms).argmin()]}); w_max*dt = {w_max * DT:.2f}; c_max*dt = {c_max * DT:.2f}")
    for explicit in (True, False):
        _, _, worst = simulate(model, q_step, q_step, KP, kv, explicit=explicit)
        label = "explicit PD (Python torque)" if explicit else "MuJoCo actuator, implicitfast"
        print(f"      {label:31s}: largest joint error = {worst:.4g} rad" + ("  (blew up)" if worst > 1 else ""))

# ---------------------------------------------------------------- 2. gravity and sag
model = build(0.01)
m, d, qa, va = model
Ms, g = mass_and_gravity(*model, q_step)
I1 = Ms[J1, J1]
ee = d.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "left_gripper_link")]
print(f"[2] left_arm_joint1 = -1.2 rad (gripper at {ee.round(3)} m): I = {I1:.4f} kg*m^2, "
      f"gravity torque = {g[J1]:+.2f} N*m")
for kp in (400.0, 100.0):
    print(f"    kp={kp:.0f}: predicted sag = |gravity torque| / kp = {abs(g[J1]) / kp * 1000:.2f} mrad; "
          f"sqrt(kp/I) = {np.sqrt(kp / I1):.1f} rad/s")


# ---------------------------------------------------------------- 3. step responses
def describe(label, q0, q1, kp1, zeta1):
    kp = KP.copy()
    kp[J1] = kp1
    kv = kv_from_zeta(Ms, kp, 1.0)
    kv[J1] = kv_from_zeta(Ms, kp, zeta1)[J1]
    qs, taus, _ = simulate(model, q0, q1, kp, kv)
    a, b = q0[J1], q1[J1]
    settled = qs[-int(0.5 / DT):].mean()  # where the joint ends up (last 0.5 s)
    frac = (qs - a) / (settled - a)  # 0 at the start angle, 1 at the settled angle
    t90 = (np.argmax(frac >= 0.9) + 1) * DT
    overshoot = max(0.0, (frac.max() - 1) * 100)
    sat = np.mean(np.abs(taus) >= LIMIT[J1] - 1e-6) * 100
    print(f"  {label:27s} kp={kp1:3.0f} kv={kv[J1]:5.2f} | t90={t90:.3f} s, overshoot={overshoot:4.1f}%, "
          f"sag={(settled - b) * 1000:+6.2f} mrad | peak torque {np.abs(taus).max():4.1f} N*m, "
          f"at the 55 N*m limit {sat:4.1f}% of steps")


print(f"[3] step of 0.1 rad (-1.1 -> -1.2) on left_arm_joint1, 3 s:")
describe("zeta 1 (critically damped)", q_hold, q_step, 400.0, 1.0)
describe("zeta 0.2 (underdamped)", q_hold, q_step, 400.0, 0.2)
describe("zeta 2 (overdamped)", q_hold, q_step, 400.0, 2.0)
describe("kp 100, zeta 1", q_hold, q_step, 100.0, 1.0)
print("[4] big jump of 1.2 rad (0 -> -1.2):")
describe("zeta 1", np.zeros(len(names)), q_step, 400.0, 1.0)
