"""A bank of reachable hand-pose targets, made by forward kinematics (FK) of random joint
configurations (THEORY.md 4.4: PolicyIK's recipe).

Each entry comes from one random configuration of the 18 driven joints, so the left and right
targets are reachable together, by construction. A configuration is kept only if:
- it is inside the soft joint limits (90% of each range), so reaching it never triggers the
  joint-limit penalty;
- no collision shapes touch, including the floor;
- gravity's torque at every driven joint is at most GRAVITY_TORQUE_FRACTION of the motor's
  limit, so the motors can hold the pose;
- the chest is tilted at most MAX_CHEST_TILT_DEG from vertical (no folded-over torsos);
- both end-effector points are at least MIN_HAND_HEIGHT above the floor.

The bank is computed once on the CPU (MuJoCo, same model as training plus a floor) and cached
under outputs/r1pro_wbc/. Poses are in the base frame (base_link): with the base fixed at the
origin, that is the world frame of the CPU model.

usage: python -m r1pro_wbc.targets   (builds the bank and prints acceptance and workspace)
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

from r1pro_wbc import mjcf, robot

BANK_SIZE = 100_000
SEED = 0
GRAVITY_TORQUE_FRACTION = 0.6  # with torso kp=2000, see robot.py
MAX_CHEST_TILT_DEG = 60.0
MIN_HAND_HEIGHT = 0.10  # m


def _settings() -> dict:
  return dict(
    size=BANK_SIZE,
    seed=SEED,
    gravity_fraction=GRAVITY_TORQUE_FRACTION,
    tilt=MAX_CHEST_TILT_DEG,
    min_hand_z=MIN_HAND_HEIGHT,
    soft=robot.SOFT_JOINT_LIMIT_FACTOR,
    armature=robot.ARMATURE,
  )


def bank_path() -> Path:
  key = json.dumps(_settings(), sort_keys=True) + mjcf.get_spec().to_xml()
  h = hashlib.sha1(key.encode()).hexdigest()[:10]
  return mjcf.OUT_DIR / f"hand_targets_{h}.npz"


def _model_with_floor() -> mujoco.MjModel:
  spec = mjcf.get_spec()
  for j in robot.ACTUATED_JOINTS:
    spec.joint(j).armature = robot.ARMATURE
  spec.worldbody.add_geom(
    name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=(5, 5, 0.1), contype=1,
    conaffinity=1,
  )
  return spec.compile()


def soft_limits(m: mujoco.MjModel, joints) -> tuple[np.ndarray, np.ndarray]:
  ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in joints]
  lo, hi = m.jnt_range[ids, 0], m.jnt_range[ids, 1]
  mid, half = (lo + hi) / 2, (hi - lo) / 2 * robot.SOFT_JOINT_LIMIT_FACTOR
  return mid - half, mid + half


def check_config(m, d, q, ids) -> tuple[bool, str]:
  """Apply the filters to one configuration q of the driven joints. d is updated."""
  d.qpos[:] = 0
  d.qpos[ids["qpos"]] = q
  d.qvel[:] = 0
  mujoco.mj_forward(m, d)
  if d.ncon > 0:
    return False, "contact"
  tau_g = d.qfrc_bias[ids["dof"]]  # torque the motors must supply to hold still
  if np.any(np.abs(tau_g) > GRAVITY_TORQUE_FRACTION * ids["effort"]):
    return False, "gravity torque"
  chest_z = d.xmat[ids["chest"]].reshape(3, 3)[:, 2]
  if chest_z[2] < np.cos(np.radians(MAX_CHEST_TILT_DEG)):
    return False, "chest tilt"
  if min(d.site_xpos[s][2] for s in ids["sites"]) < MIN_HAND_HEIGHT:
    return False, "hand height"
  return True, "ok"


def model_ids(m: mujoco.MjModel) -> dict:
  jid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in robot.ACTUATED_JOINTS]
  return dict(
    qpos=m.jnt_qposadr[jid],
    dof=m.jnt_dofadr[jid],
    effort=np.array([robot.EFFORT_LIMIT[j] for j in robot.ACTUATED_JOINTS]),
    chest=mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "torso_link4"),
    sites=[
      mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, mjcf.EE_SITES[s])
      for s in ("left", "right")
    ],
  )


def build_bank(size: int = BANK_SIZE, seed: int = SEED, verbose: bool = True) -> dict:
  m = _model_with_floor()
  d = mujoco.MjData(m)
  ids = model_ids(m)
  lo, hi = soft_limits(m, robot.ACTUATED_JOINTS)
  rng = np.random.default_rng(seed)
  qs, pos, quat = [], [], []
  reasons: dict[str, int] = {}
  tried = 0
  while len(qs) < size:
    q = rng.uniform(lo, hi)
    tried += 1
    ok, why = check_config(m, d, q, ids)
    reasons[why] = reasons.get(why, 0) + 1
    if not ok:
      continue
    qs.append(q)
    pos.append([d.site_xpos[s].copy() for s in ids["sites"]])
    qu = []
    for s in ids["sites"]:
      x = np.zeros(4)
      mujoco.mju_mat2Quat(x, d.site_xmat[s])
      qu.append(x)
    quat.append(qu)
  bank = dict(
    joint_pos=np.array(qs, np.float32),  # (N, 18), order robot.ACTUATED_JOINTS
    pos=np.array(pos, np.float32),  # (N, 2, 3), [left, right]
    quat=np.array(quat, np.float32),  # (N, 2, 4), w x y z
    tried=np.array(tried),
  )
  if verbose:
    print(f"target bank: kept {size} of {tried} random configurations "
          f"({100 * size / tried:.1f}%); rejected by: "
          + ", ".join(f"{k} {v}" for k, v in reasons.items() if k != "ok"))
  return bank


def load_bank() -> dict:
  path = bank_path()
  if not path.exists():
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **build_bank())
  return dict(np.load(path))


if __name__ == "__main__":
  b = load_bank()
  print("bank file:", bank_path())
  for k, side in enumerate(("left", "right")):
    p = b["pos"][:, k]
    print(f"{side} hand (base frame, m): min {p.min(0).round(2)}, max {p.max(0).round(2)}, "
          f"5-95% x [{np.percentile(p[:, 0], 5):.2f}, {np.percentile(p[:, 0], 95):.2f}] "
          f"y [{np.percentile(p[:, 1], 5):.2f}, {np.percentile(p[:, 1], 95):.2f}] "
          f"z [{np.percentile(p[:, 2], 5):.2f}, {np.percentile(p[:, 2], 95):.2f}]")
