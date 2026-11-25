"""Numbers for docs/THEORY.md Lesson 5 (the Taku controller). CPU only, numpy only.

usage (from r1pro-wbc/docs/lessons/): python3 lesson5_taku.py
Reads the downloaded reference metadata in ../../scratch/taku_ref/policy.json (kept local, never committed).
"""

import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
meta = json.load(open(os.path.join(HERE, "../../scratch/taku_ref/policy.json")))

# ---------------------------------------------------------------- 1. observation layout
print("[1] observation terms:", dict(zip(meta["obs_terms"], meta["obs_dims"])), "sum =", sum(meta["obs_dims"]))
print("    urr_ref: 4 (footprint dx, dy, sin, cos) + 5 points x 3 + 3 rotations x 6 =", 4 + 5 * 3 + 3 * 6)
print("    urr_ref_vel: 3 (footprint) + 5 points x 3 =", 3 + 5 * 3, "; urr_robot: 5 x 3 + 3 x 6 =", 5 * 3 + 3 * 6)
print(f"    joint_pos: {len(meta['joint_pos_obs'])} joints; joint_vel: {len(meta['joint_vel_obs'])} joints "
      f"(the extra {len(meta['joint_vel_obs']) - len(meta['joint_pos_obs'])}: "
      f"{[j for j in meta['joint_vel_obs'] if j not in meta['joint_pos_obs']]})")
print(f"    action: {len(meta['action_joints'])} joint targets + 3 base twist = {meta['act_dim']}")

# ---------------------------------------------------------------- 2. network size
n = sum(l["out"] * l["inp"] + l["out"] for l in meta["layers"])
print(f"[2] MLP {' -> '.join(str(l['inp']) for l in meta['layers'])} -> {meta['layers'][-1]['out']}: "
      f"{n:,} weights+biases; normalizer mean starts at float index {meta['norm']['mean']} (= {n})")

# ---------------------------------------------------------------- 3. reference filter (port of wbc.js:157-166, one point)
R = meta["ref"]
dt = meta["control_dt"]
a = 1 - np.exp(-dt / R["tau"])
print(f"[3] reference filter: dt={dt}, tau={R['tau']} s -> a = 1 - exp(-dt/tau) = {a:.5f}; "
      f"speed cap vmax*dt = {R['vmax'] * dt:.3f} m per step; jump threshold {R['jump_pos']} m per step")
print(f"    a*e < vmax*dt when e < vmax*dt/a = {R['vmax'] * dt / a:.4f} m (below this the filter is exponential)")


def follow(jump, steps=300):
    """Target jumps by `jump` meters at t=0 and then stays. Returns the reference position over time."""
    target, prev, ref = jump, 0.0, 0.0
    out = []
    for k in range(steps):
        d_target = target - prev if k == 0 else 0.0
        if abs(d_target) < R["jump_pos"]:
            ref += d_target  # small increments are passed straight through
        e = target - ref
        ref += np.sign(e) * min(abs(e) * a, R["vmax"] * dt)
        out.append(ref)
    return np.array(out)


for jump in (0.02, 0.10, 0.50):
    r = follow(jump)
    within = np.argmax(np.abs(jump - r) < 0.01) + 1 if np.any(np.abs(jump - r) < 0.01) else None
    v = np.diff(np.concatenate([[0.0], r])) / dt
    print(f"    target jump {jump:.2f} m: reference after 1 step {r[0]:.4f} m, within 1 cm after "
          f"{(within or 0) * dt:.2f} s, peak reference speed {v.max():.2f} m/s")

# ---------------------------------------------------------------- 4. action scaling and gains
sc = np.array(meta["action_scale"])
print(f"[4] action scale: torso {sorted(set(sc[:4]))}, arms {sorted(set(sc[4:]))}; twist scale {meta['twist_scale']}")
g = meta["gains"]
for j in ("folding_low_joint", "waist_yaw_joint", "right_shoulder_pitch_joint", "right_elbow_joint", "right_wrist_roll_joint"):
    kp, kv = g[j]["kp"], g[j]["kv"]
    print(f"    {j:28s} kp={kp:7.1f} kv={kv:8.2f}  kv/kp={kv / kp:.4f}  inertia implied if zeta=1: (kv/2)^2/kp = {(kv / 2) ** 2 / kp:.4f} kg*m^2")
