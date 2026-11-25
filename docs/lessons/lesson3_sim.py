"""Numbers for docs/THEORY.md Lesson 3 (what a physics simulator computes). CPU only.

usage (from r1pro-wbc/docs/lessons/): ../../mjlab/.venv/bin/python lesson3_sim.py
"""

import time

import mujoco
import numpy as np

import r1pro_model

m, d = r1pro_model.load()
print(f"[1] model sizes: nq={m.nq} (positions), nv={m.nv} (velocities), nbody={m.nbody}, "
      f"ngeom={m.ngeom} (collision shapes), mesh vertices={m.nmeshvert}, timestep={m.opt.timestep} s")
geom_types = np.bincount(m.geom_type, minlength=8)
print(f"    collision shape types: mesh={geom_types[mujoco.mjtGeom.mjGEOM_MESH]}, other={m.ngeom - geom_types[mujoco.mjtGeom.mjGEOM_MESH]}")

# ---------------------------------------------------------------- 2. equation of motion check
rng = np.random.default_rng(0)
lo, hi = m.jnt_range[:, 0], m.jnt_range[:, 1]
q = np.zeros(m.nq)
for j in range(m.njnt):
    if m.jnt_limited[j] and hi[j] > lo[j]:
        q[m.jnt_qposadr[j]] = rng.uniform(lo[j], hi[j]) * 0.3
d.qpos[:] = q
d.qvel[:] = rng.normal(0, 0.5, m.nv)
d.qfrc_applied[:] = rng.normal(0, 5, m.nv)
m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
mujoco.mj_forward(m, d)
M = np.zeros((m.nv, m.nv))
mujoco.mj_fullM(m, d, M)
lhs = M @ d.qacc + d.qfrc_bias
rhs = d.qfrc_applied + d.qfrc_passive + d.qfrc_actuator + d.qfrc_constraint
print(f"[2] random state, contacts off: |M qacc + c - (applied + passive + actuator + constraint)| = "
      f"{np.abs(lhs - rhs).max():.2e} (largest entry)")
print(f"    M is {M.shape[0]}x{M.shape[1]}, symmetric: {np.allclose(M, M.T)}, smallest eigenvalue {np.linalg.eigvalsh(M).min():.2e} (> 0)")
print(f"    constraint force entries nonzero (joint limits hit at this state): {int(np.sum(np.abs(d.qfrc_constraint) > 1e-9))}")

# ---------------------------------------------------------------- 3. one Euler step by hand
m.opt.integrator = mujoco.mjtIntegrator.mjINT_EULER
q0, v0, a0 = d.qpos.copy(), d.qvel.copy(), d.qacc.copy()
mujoco.mj_step(m, d)
v_hand = v0 + m.opt.timestep * a0
q_hand = q0 + m.opt.timestep * v_hand  # valid here: every joint is 1-dof, so qpos adds like a vector
print(f"[3] one step, Euler integrator: |v_next - (v + dt*qacc)| = {np.abs(d.qvel - v_hand).max():.2e}, "
      f"|q_next - (q + dt*v_next)| = {np.abs(d.qpos - q_hand).max():.2e}")
m.opt.disableflags &= ~int(mujoco.mjtDisableBit.mjDSBL_CONTACT)

# ---------------------------------------------------------------- 4. contacts at the zero pose
d.qpos[:] = 0
d.qvel[:] = 0
d.qfrc_applied[:] = 0
mujoco.mj_forward(m, d)
pairs = {}
for i in range(d.ncon):
    c = d.contact[i]
    b1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[c.geom1])
    b2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[c.geom2])
    key = tuple(sorted((b1, b2)))
    pairs[key] = min(pairs.get(key, 0.0), c.dist)
print(f"[4] contacts at q = 0 (robot alone, no floor): {d.ncon} contact points between {len(pairs)} body pairs")
for (b1, b2), dist in sorted(pairs.items(), key=lambda kv: kv[1])[:6]:
    print(f"    {b1} <-> {b2}: deepest penetration {-dist * 1000:.1f} mm")


# ---------------------------------------------------------------- 5. speed on one CPU core
def steps_per_second(model, data, n=2000):
    data.qpos[:] = 0
    data.qvel[:] = 0
    mujoco.mj_forward(model, data)
    t = time.perf_counter()
    for _ in range(n):
        mujoco.mj_step(model, data)
    return n / (time.perf_counter() - t)


fast_on = steps_per_second(m, d)
m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
fast_off = steps_per_second(m, d)
print(f"[5] one CPU core: {fast_on:,.0f} steps/s with mesh contacts, {fast_off:,.0f} steps/s with contacts off")
per_iter = 4096 * 24 * 4
print(f"    one PPO iteration of mjlab's G1 setup = 4096 robots x 24 policy steps x 4 physics steps = {per_iter:,} physics steps"
      f" -> {per_iter / fast_on:,.1f} s on this core with contacts")
