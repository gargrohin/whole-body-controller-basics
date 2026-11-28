"""CPU checks of the Stage 1 training model and the target sampler (no GPU).

Builds the same scene mjlab trains on (robot with actuators + ground plane), compiles it with
MuJoCo on the CPU and checks:
1. the model compiles; size of the collision model;
2. zero contacts at q = 0, at the default pose, and how often the reset noise (+-0.1 rad)
   creates one;
3. the robot holds its default pose for 5 s with its actuators (largest joint error, peak
   torque as a fraction of the limit), and the same for the bank targets that need the most
   torso torque against gravity;
4. the FK target bank: stored targets match FK of their stored joints, no contacts,
   acceptance rate, workspace extent;
5. which body pairs touch most often in random configurations (to spot neighbor pairs that
   should be excluded);
6. CPU physics speed with these shapes.

usage (from r1pro-wbc/): mjlab/.venv/bin/python tests/test_model_cpu.py
"""

import collections
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from mjlab.scene import Scene, SceneCfg  # noqa: E402
from mjlab.terrains import TerrainEntityCfg  # noqa: E402

from r1pro_wbc import env_cfg, mjcf, robot, targets  # noqa: E402

FAIL = []


def check(cond: bool, msg: str) -> None:
  print(("  ok   " if cond else "  FAIL ") + msg)
  if not cond:
    FAIL.append(msg)


def scene_model() -> mujoco.MjModel:
  cfg = SceneCfg(
    terrain=TerrainEntityCfg(terrain_type="plane"),
    entities={"robot": robot.get_r1pro_robot_cfg()},
    num_envs=1,
  )
  m = Scene(cfg, device="cpu").compile()
  m.opt.timestep = env_cfg.PHYSICS_DT
  m.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST  # what mjlab uses
  m.opt.iterations, m.opt.ls_iterations = 10, 20
  return m


def name(m, obj, i):
  return mujoco.mj_id2name(m, obj, i)


def contact_pairs(m, d):
  out = []
  for c in d.contact[: d.ncon]:
    b1 = name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[c.geom1])
    b2 = name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[c.geom2])
    out.append((tuple(sorted((b1, b2))), c.dist))
  return out


def main():
  m = scene_model()
  d = mujoco.MjData(m)
  jid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"robot/{j}")
         for j in robot.ACTUATED_JOINTS]
  qadr, dadr = m.jnt_qposadr[jid], m.jnt_dofadr[jid]
  q_def = np.array([robot.DEFAULT_JOINT_POS.get(j, 0.0) for j in robot.ACTUATED_JOINTS])
  effort = np.array([robot.EFFORT_LIMIT[j] for j in robot.ACTUATED_JOINTS])

  print("[1] model")
  ncol = int(np.sum((m.geom_contype > 0) | (m.geom_conaffinity > 0)))
  types = collections.Counter(
    {int(mujoco.mjtGeom.mjGEOM_CAPSULE): "capsule", int(mujoco.mjtGeom.mjGEOM_BOX): "box",
     int(mujoco.mjtGeom.mjGEOM_PLANE): "plane"}.get(int(m.geom_type[g]), "other")
    for g in range(m.ngeom) if m.geom_contype[g] or m.geom_conaffinity[g])
  print(f"  nq={m.nq} nu={m.nu} nbody={m.nbody} ngeom={m.ngeom} "
        f"(collision {ncol}: {dict(types)}), excluded pairs {m.nexclude}")
  check(m.nq == 18 and m.nu == 18, "18 driven joints, 18 actuators")
  check(types["other"] == 0, "no mesh collision geoms")
  base = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "robot/base_link")
  print(f"  base_link is welded to '{name(m, mujoco.mjtObj.mjOBJ_BODY, m.body_weldid[base])}' "
        "(mjlab wraps a fixed-base robot in a mocap body)")

  print("[2] contacts")
  for label, q in (("q = 0", np.zeros(18)), ("default pose", q_def)):
    d.qpos[qadr] = q
    mujoco.mj_forward(m, d)
    check(d.ncon == 0, f"{label}: {d.ncon} contacts {contact_pairs(m, d)[:3]}")
  rng = np.random.default_rng(1)
  lo, hi = targets.soft_limits(m, [f"robot/{j}" for j in robot.ACTUATED_JOINTS])
  n_hit = 0
  for _ in range(1000):
    d.qpos[qadr] = np.clip(q_def + rng.uniform(-0.1, 0.1, 18), lo, hi)
    mujoco.mj_forward(m, d)
    n_hit += d.ncon > 0
  check(n_hit == 0, f"reset noise +-0.1 rad: {n_hit}/1000 resets start in contact")

  print("[3] holding poses with the actuators (5 s, implicitfast, dt 5 ms)")

  def hold(q0, seconds=5.0):
    mujoco.mj_resetData(m, d)
    d.qpos[qadr] = q0
    d.ctrl[:] = q0  # actuators are in ACTUATED_JOINTS order
    mujoco.mj_forward(m, d)
    peak = np.zeros(18)
    for _ in range(int(seconds / m.opt.timestep)):
      mujoco.mj_step(m, d)
      peak = np.maximum(peak, np.abs(d.actuator_force) / effort)
    err = d.qpos[qadr] - q0
    return err, peak, np.abs(d.qvel).max()

  err, peak, vmax = hold(q_def)
  k = int(np.argmax(np.abs(err)))
  print(f"  default pose: largest joint error {abs(err[k]) * 1000:.2f} mrad "
        f"({robot.ACTUATED_JOINTS[k]}), peak torque {100 * peak.max():.0f}% of limit "
        f"({robot.ACTUATED_JOINTS[int(np.argmax(peak))]}), final |qvel| max {vmax:.1e} rad/s")
  check(np.abs(err).max() < 0.05 and vmax < 1e-3, "default pose held (error < 0.05 rad, at rest)")

  bank = targets.load_bank()
  # Torso gravity torque of each bank entry; hold the 20 hardest ones of 3000.
  m_t = targets._model_with_floor()
  d_t = mujoco.MjData(m_t)
  ids = targets.model_ids(m_t)
  sub = bank["joint_pos"][:3000]
  tau = np.zeros((len(sub), 18))
  for i, q in enumerate(sub):
    targets.check_config(m_t, d_t, q, ids)
    tau[i] = d_t.qfrc_bias[ids["dof"]]
  worst = np.argsort(-np.abs(tau[:, :3]).max(1))[:20]
  for i in worst:
    err, peak, vmax = hold(sub[i].astype(float))
    print(f"  bank target {i}: torso gravity torque {np.abs(tau[i, :3]).max():.0f} N*m -> "
          f"largest joint error {np.abs(err).max() * 1000:.1f} mrad "
          f"(torso {np.abs(err[:4]).max() * 1000:.1f}), peak torque {100 * peak.max():.0f}%")
    check(peak.max() < 1.0 and vmax < 1e-2, f"bank target {i} held without saturating")

  print("[4] FK target bank")
  tried = int(bank["tried"])
  n = len(bank["joint_pos"])
  print(f"  {n} targets from {tried} random configurations ({100 * n / tried:.1f}% kept)")
  bad_fk, bad_contact = 0.0, 0
  for i in rng.choice(n, 500, replace=False):
    ok, _ = targets.check_config(m_t, d_t, bank["joint_pos"][i].astype(float), ids)
    bad_contact += not ok
    for k, s in enumerate(ids["sites"]):
      bad_fk = max(bad_fk, float(np.abs(d_t.site_xpos[s] - bank["pos"][i, k]).max()))
  check(bad_fk < 1e-5, f"stored positions = FK of stored joints (max diff {bad_fk:.1e} m, 500 samples)")
  check(bad_contact == 0, f"re-checked 500 targets: {bad_contact} fail the filters")
  for k, side in enumerate(("left", "right")):
    p = bank["pos"][:, k]
    pc = np.percentile(p, [5, 95], axis=0)
    print(f"  {side} hand, base frame: x [{p[:, 0].min():.2f}, {p[:, 0].max():.2f}] "
          f"y [{p[:, 1].min():.2f}, {p[:, 1].max():.2f}] z [{p[:, 2].min():.2f}, "
          f"{p[:, 2].max():.2f}] m; 5-95%: x [{pc[0, 0]:.2f}, {pc[1, 0]:.2f}] "
          f"y [{pc[0, 1]:.2f}, {pc[1, 1]:.2f}] z [{pc[0, 2]:.2f}, {pc[1, 2]:.2f}]")
  front = np.mean(bank["pos"][:, :, 0] > 0.0)
  print(f"  hands in front of the base origin (x > 0): {100 * front:.0f}%")

  print("[5] most frequent contact pairs over 3000 random configurations (soft limits)")
  cnt = collections.Counter()
  for _ in range(3000):
    d.qpos[qadr] = rng.uniform(lo, hi)
    mujoco.mj_forward(m, d)
    for p in {c[0] for c in contact_pairs(m, d)}:
      cnt[p] += 1
  for p, c in cnt.most_common(6):
    print(f"  {p[0]} <-> {p[1]}: {100 * c / 3000:.0f}%")
  check(max(cnt.values()) / 3000 < 0.9, "no pair touches in (almost) every configuration")
  # Same-arm pairs (lower arm vs own upper arm) can only meet with the elbow strongly bent.
  same = sum(c for p, c in cnt.items() if p[0].split("/")[-1].split("_")[0]
             == p[1].split("/")[-1].split("_")[0] and "arm" in p[0] and "arm" in p[1])
  elbow = [qadr[robot.ACTUATED_JOINTS.index(f"{s}_arm_joint4")] for s in ("left", "right")]
  hits = 0
  for _ in range(2000):
    d.qpos[qadr] = rng.uniform(lo, hi)
    d.qpos[elbow] = m.jnt_range[[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT,
                                 f"robot/{s}_arm_joint4") for s in ("left", "right")], 0]
    mujoco.mj_forward(m, d)
    for (b1, b2), _ in contact_pairs(m, d):
      s1, s2 = b1.split("/")[-1], b2.split("/")[-1]
      if s1.split("_")[0] == s2.split("_")[0] and s1.split("_")[0] in ("left", "right"):
        hits += 1
        break
  print(f"  same-arm contacts (lower arm vs own upper arm): {same} in 3000 random configurations; "
        f"{hits} of 2000 with both elbows fully bent")

  print("[6] CPU speed (one core, default pose, 2000 steps)")
  mujoco.mj_resetData(m, d)
  d.qpos[qadr] = q_def
  d.ctrl[:] = q_def
  t = time.perf_counter()
  for _ in range(2000):
    mujoco.mj_step(m, d)
  print(f"  {2000 / (time.perf_counter() - t):,.0f} physics steps/s "
        "(THEORY.md 3.4: 8,271 with the URDF's mesh contacts)")

  print("\nALL OK" if not FAIL else f"\n{len(FAIL)} FAILED: {FAIL}")
  return 0 if not FAIL else 1


if __name__ == "__main__":
  sys.exit(main())
