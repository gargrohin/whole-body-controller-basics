"""CPU checks of the Stage 2 model (planar base) and of the far-target construction.

1. The mobile model compiles: 21 joints (base x, y, yaw + 18), 21 actuators; zero contacts at
   q = 0 and at the default pose.
2. The base moves as commanded: the twist -> lag -> world velocity logic of
   mobile.BaseTwistAction (re-done here in numpy) drives the velocity actuators; the measured
   base velocity in the base frame follows the lagged command, while the arms hold their pose.
3. Far targets are reachable by construction: with the base joints at the virtual base pose and
   the arms at the bank configuration, forward kinematics puts both hands exactly on the target
   that mobile.MobileHandPoseCommand computes for that bank entry and offset.

usage (from r1pro-wbc/): mjlab/.venv/bin/python tests/test_mobile_cpu.py
"""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from mjlab.scene import Scene, SceneCfg  # noqa: E402
from mjlab.terrains import TerrainEntityCfg  # noqa: E402
from mjlab.utils.lab_api.math import combine_frame_transforms, quat_from_euler_xyz  # noqa: E402

from r1pro_wbc import env_cfg, mjcf, mobile, robot, targets  # noqa: E402

FAIL = []


def check(cond, msg):
  print(("  ok   " if cond else "  FAIL ") + msg)
  if not cond:
    FAIL.append(msg)


def main():
  cfg = SceneCfg(terrain=TerrainEntityCfg(terrain_type="plane"), num_envs=1,
                 entities={"robot": robot.get_r1pro_robot_cfg(mobile_base=True)})
  m = Scene(cfg, device="cpu").compile()
  m.opt.timestep = env_cfg.PHYSICS_DT
  m.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
  d = mujoco.MjData(m)
  jid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"robot/{n}")
  qadr = np.array([m.jnt_qposadr[jid(j)] for j in robot.ACTUATED_JOINTS])
  badr = np.array([m.jnt_qposadr[jid(j)] for j in mobile.BASE_JOINTS])
  vadr = np.array([m.jnt_dofadr[jid(j)] for j in mobile.BASE_JOINTS])
  q_def = np.array([robot.DEFAULT_JOINT_POS.get(j, 0.0) for j in robot.ACTUATED_JOINTS])

  print("[1] model")
  check(m.nq == 21 and m.nu == 21, f"nq={m.nq}, nu={m.nu} (base x, y, yaw + 18)")
  for label, q in (("q = 0", np.zeros(18)), ("default pose", q_def)):
    d.qpos[:] = 0
    d.qpos[qadr] = q
    mujoco.mj_forward(m, d)
    check(d.ncon == 0, f"{label}: {d.ncon} contacts")

  print("[2] base follows the twist command (lag %.2f s, limits %s)" % (
    mobile.BASE_LAG_S, mobile.BASE_TWIST_LIMITS))
  mujoco.mj_resetData(m, d)
  d.qpos[qadr] = q_def
  step_dt = env_cfg.PHYSICS_DT * env_cfg.DECIMATION
  a_lag = 1 - math.exp(-step_dt / mobile.BASE_LAG_S)
  limits = np.array(mobile.BASE_TWIST_LIMITS)
  twist = np.zeros(3)
  # 2 s forward+left+turning at full command, then 2 s stop.
  log = []
  for t in range(400):
    a = np.array([1.0, 0.5, -1.0]) if t < 200 else np.zeros(3)
    twist += a_lag * (np.clip(a, -1, 1) * limits - twist)
    for _ in range(env_cfg.DECIMATION):
      yaw = d.qpos[badr[2]]
      c, s = math.cos(yaw), math.sin(yaw)
      d.ctrl[:18] = q_def
      d.ctrl[18:21] = [c * twist[0] - s * twist[1], s * twist[0] + c * twist[1], twist[2]]
      mujoco.mj_step(m, d)
    yaw = d.qpos[badr[2]]
    c, s = math.cos(yaw), math.sin(yaw)
    v = d.qvel[vadr]
    vb = np.array([c * v[0] + s * v[1], -s * v[0] + c * v[1], v[2]])
    log.append((twist.copy(), vb, np.abs(d.qpos[qadr] - q_def).max()))
  err = max(np.abs(tw - vb).max() for tw, vb, _ in log[20:])
  tw, vb, _ = log[199]
  print(f"  after 2 s at command (1, 0.5, -1): commanded {tw.round(3)}, measured {vb.round(3)} "
        f"(forward, sideways m/s, yaw rad/s); base moved to x={d.qpos[badr[0]]:.2f} m")
  check(err < 0.05, f"base velocity follows the lagged command within {err:.3f}")
  check(np.abs(log[-1][1]).max() < 0.01, f"base stops (|v| {np.abs(log[-1][1]).max():.4f})")
  arm = max(x[2] for x in log)
  check(arm < 0.1, f"arms hold their pose while driving (largest joint error {arm:.3f} rad)")

  print("[3] far targets are reachable by construction")
  bank = targets.load_bank("train")
  rng = np.random.default_rng(0)
  site = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, f"robot/{mjcf.EE_SITES[s]}")
          for s in ("left", "right")]
  worst = 0.0
  for _ in range(200):
    i = rng.integers(len(bank["joint_pos"]))
    dist = rng.uniform(*mobile.FAR_DISTANCE)
    bear = rng.uniform(-mobile.FAR_BEARING, mobile.FAR_BEARING)
    turn = rng.uniform(-mobile.FAR_TURN, mobile.FAR_TURN)
    # Same math as MobileHandPoseCommand._target_from_bank, base at the origin.
    vq = quat_from_euler_xyz(torch.zeros(1), torch.zeros(1), torch.tensor([turn]))
    vp = torch.tensor([[dist * math.cos(bear), dist * math.sin(bear), 0.0]])
    p_b = torch.tensor(bank["pos"][i][None])
    q_b = torch.tensor(bank["quat"][i][None])
    p_w, _ = combine_frame_transforms(vp[:, None].expand_as(p_b), vq[:, None].expand_as(q_b),
                                      p_b, q_b)
    d.qpos[:] = 0
    d.qpos[badr] = [vp[0, 0], vp[0, 1], turn]
    d.qpos[qadr] = bank["joint_pos"][i]
    mujoco.mj_forward(m, d)
    for k in range(2):
      worst = max(worst, float(np.abs(d.site_xpos[site[k]] - p_w[0, k].numpy()).max()))
  check(worst < 1e-4, f"hands at the target when the base is at the virtual pose "
        f"(max diff {worst:.1e} m, 200 samples)")
  print("\nALL OK" if not FAIL else f"\n{len(FAIL)} FAILED: {FAIL}")
  return 0 if not FAIL else 1


if __name__ == "__main__":
  sys.exit(main())
