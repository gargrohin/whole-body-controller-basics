"""A bank of reachable hand-pose targets, made by forward kinematics (FK) of random joint
configurations (THEORY.md 4.4: PolicyIK's recipe).

Each entry comes from one random configuration of the 18 driven joints, so the left and right
targets are reachable together, by construction. A configuration is kept only if:
- it is drawn inside SAMPLE_RANGES, which are inside the soft joint limits (90% of each range),
  so reaching it never triggers the joint-limit penalty;
- both end-effector points are inside HAND_BOX (in front of the robot, between table and chest
  height, UMI-style), each hand at most CROSS_MAX past the robot's center line;
- no collision shapes touch, including the floor;
- gravity's torque at every driven joint is at most GRAVITY_TORQUE_FRACTION of the motor's
  limit, so the motors can hold the pose;
- the chest is tilted at most MAX_CHEST_TILT_DEG from vertical (no folded-over torsos);
- both end-effector points are at least MIN_HAND_HEIGHT above the floor.

Two banks with different seeds: "train" (used in training) and "eval" (held-out targets for
scripts/evaluate.py). The bank is computed once on the CPU, in parallel worker processes (MuJoCo, same model as training plus a floor) and cached
under outputs/r1pro_wbc/. Poses are in the base frame (base_link): with the base fixed at the
origin, that is the world frame of the CPU model.

usage: python -m r1pro_wbc.targets   (builds the bank and prints acceptance and workspace)
"""

from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import re
from pathlib import Path

import mujoco
import numpy as np

from r1pro_wbc import mjcf, robot

SPLITS = {"train": dict(size=100_000, seed=0), "eval": dict(size=20_000, seed=12345)}
NUM_WORKERS = 32

# Where the hands may be, base frame (m). Round 2 (2026-11-28): UMI-style targets in front of the
# robot between table and chest height; each hand mostly on its own side.
HAND_BOX = dict(x=(0.2, 0.9), y=(-0.6, 0.6), z=(0.6, 1.4))
CROSS_MAX = 0.15  # left hand y >= -0.15, right hand y <= +0.15

# Joint ranges sampled (rad), intersected with the soft limits. Narrowed from the full ranges so
# that a useful share of samples lands in HAND_BOX: torso yaw near forward, shoulders pitched
# forward (not over the top), arms not raised far out to the side. The other joints use their
# full soft range.
SAMPLE_RANGES = {
  "torso_joint1": (-0.6, 1.0),
  "torso_joint2": (-1.7, 1.0),
  "torso_joint3": (-1.3, 1.2),
  "torso_joint4": (-0.8, 0.8),
  r"(left|right)_arm_joint1": (-2.2, 0.6),
  "left_arm_joint2": (0.0, 1.6),
  "right_arm_joint2": (-1.6, 0.0),
}
GRAVITY_TORQUE_FRACTION = 0.6  # with torso kp=2000, see robot.py
MAX_CHEST_TILT_DEG = 60.0
MIN_HAND_HEIGHT = 0.10  # m


def _settings(split: str) -> dict:
  return dict(
    **SPLITS[split],
    box=HAND_BOX,
    cross=CROSS_MAX,
    ranges=SAMPLE_RANGES,
    gravity_fraction=GRAVITY_TORQUE_FRACTION,
    tilt=MAX_CHEST_TILT_DEG,
    min_hand_z=MIN_HAND_HEIGHT,
    soft=robot.SOFT_JOINT_LIMIT_FACTOR,
    armature=robot.ARMATURE,
  )


def bank_path(split: str = "train") -> Path:
  key = json.dumps(_settings(split), sort_keys=True) + mjcf.get_spec().to_xml()
  h = hashlib.sha1(key.encode()).hexdigest()[:10]
  return mjcf.OUT_DIR / f"hand_targets_{split}_{h}.npz"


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


def sample_ranges(m: mujoco.MjModel) -> tuple[np.ndarray, np.ndarray]:
  """SAMPLE_RANGES intersected with the soft limits, in robot.ACTUATED_JOINTS order."""
  lo, hi = soft_limits(m, robot.ACTUATED_JOINTS)
  for i, j in enumerate(robot.ACTUATED_JOINTS):
    for pat, (a, b) in SAMPLE_RANGES.items():
      if re.fullmatch(pat, j):
        lo[i], hi[i] = max(lo[i], a), min(hi[i], b)
  return lo, hi


def in_hand_box(p_left: np.ndarray, p_right: np.ndarray) -> bool:
  for p in (p_left, p_right):
    for k, ax in enumerate("xyz"):
      if not HAND_BOX[ax][0] <= p[k] <= HAND_BOX[ax][1]:
        return False
  return p_left[1] >= -CROSS_MAX and p_right[1] <= CROSS_MAX


def check_config(m, d, q, ids) -> tuple[bool, str]:
  """Apply the filters to one configuration q of the driven joints. d is updated."""
  d.qpos[:] = 0
  d.qpos[ids["qpos"]] = q
  d.qvel[:] = 0
  mujoco.mj_kinematics(m, d)
  if not in_hand_box(*(d.site_xpos[s] for s in ids["sites"])):
    return False, "outside hand box"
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


def _worker(args) -> dict:
  size, seed = args
  m = _model_with_floor()
  d = mujoco.MjData(m)
  ids = model_ids(m)
  lo, hi = sample_ranges(m)
  rng = np.random.default_rng(seed)
  qs, pos, quat = [], [], []
  reasons: dict[str, int] = {}
  while len(qs) < size:
    q = rng.uniform(lo, hi)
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
  return dict(joint_pos=qs, pos=pos, quat=quat, reasons=reasons)


def build_bank(split: str = "train", verbose: bool = True) -> dict:
  size, seed = SPLITS[split]["size"], SPLITS[split]["seed"]
  per = -(-size // NUM_WORKERS)
  # Each worker gets its own seed derived from the split's seed.
  jobs = [(per, int(s)) for s in np.random.SeedSequence(seed).generate_state(NUM_WORKERS)]
  with mp.get_context("fork").Pool(NUM_WORKERS) as pool:
    parts = pool.map(_worker, jobs)
  reasons: dict[str, int] = {}
  for p in parts:
    for k, v in p["reasons"].items():
      reasons[k] = reasons.get(k, 0) + v
  cat = lambda k: np.concatenate([np.array(p[k]) for p in parts])[:size].astype(np.float32)
  tried = sum(reasons.values())
  bank = dict(
    joint_pos=cat("joint_pos"),  # (N, 18), order robot.ACTUATED_JOINTS
    pos=cat("pos"),  # (N, 2, 3), [left, right]
    quat=cat("quat"),  # (N, 2, 4), w x y z
    tried=np.array(tried),
    reasons=np.array(json.dumps(reasons)),
  )
  if verbose:
    print(f"{split} bank: kept {sum(len(p['joint_pos']) for p in parts)} of {tried} random "
          f"configurations ({100 * reasons.get('ok', 0) / tried:.2f}%); rejected by: "
          + ", ".join(f"{k} {v}" for k, v in reasons.items() if k != "ok"))
  return bank


def load_bank(split: str = "train") -> dict:
  path = bank_path(split)
  if not path.exists():
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **build_bank(split))
  return dict(np.load(path))


if __name__ == "__main__":
  m = _model_with_floor()
  lo, hi = sample_ranges(m)
  for split in SPLITS:
    b = load_bank(split)
    print(f"{split} bank file: {bank_path(split)}")
    for k, side in enumerate(("left", "right")):
      p = b["pos"][:, k]
      print(f"  {side} hand (base frame, m): min {p.min(0).round(2)}, max {p.max(0).round(2)}, "
            f"5-95% x [{np.percentile(p[:, 0], 5):.2f}, {np.percentile(p[:, 0], 95):.2f}] "
            f"y [{np.percentile(p[:, 1], 5):.2f}, {np.percentile(p[:, 1], 95):.2f}] "
            f"z [{np.percentile(p[:, 2], 5):.2f}, {np.percentile(p[:, 2], 95):.2f}]")
  q = load_bank("train")["joint_pos"]
  print("joint, sampled range, bank 5/50/95 percentiles (rad):")
  for i, j in enumerate(robot.ACTUATED_JOINTS):
    pc = np.percentile(q[:, i], [5, 50, 95])
    print(f"  {j:18s} [{lo[i]:6.2f}, {hi[i]:6.2f}]  {pc[0]:6.2f} {pc[1]:6.2f} {pc[2]:6.2f}")
