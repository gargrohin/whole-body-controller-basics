"""Build the training MJCF of the R1 Pro (Stage 1: fixed base) from the Galaxea URDF.

What this does, in order:
1. Load the URDF in MuJoCo (mesh paths made absolute, inertias balanced) and save it as MJCF.
2. Remove the joints Stage 1 does not use: the 6 chassis joints (base is fixed) and the 4
   gripper finger joints (their URDF limits are 0/0; the fingers are locked closed).
3. Turn every URDF mesh into a visual-only geom (group 2, no contacts).
4. Add one simple collision shape (capsule or box) per link, fitted to the link's mesh, with
   contact bits that decide which body groups may touch (see COLLISION_GROUPS).
5. Exclude the always-touching neighbor pairs (shoulder against chest, torso_link1 against base).
6. Add an end-effector site on each gripper.

Actuators and armature are not written here; mjlab adds them from robot.py. Meshes are
referenced by absolute path and are not copied.

usage: python -m r1pro_wbc.mjcf     (writes outputs/r1pro_wbc/r1pro_fixed_base.xml)
"""

from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
URDF = ROOT / "galaxea_urdf/R1Pro/urdf_r1pro_g1z_2026/urdf/r1pro_2026.urdf"
MESH_DIR = URDF.parent.parent / "meshes"
OUT_DIR = ROOT / "outputs/r1pro_wbc"
MJCF_PATH = OUT_DIR / "r1pro_fixed_base.xml"

# Joints removed for Stage 1 (base fixed, fingers locked closed).
REMOVED_JOINTS = (
  *(f"steer_motor_joint{i}" for i in (1, 2, 3)),
  *(f"wheel_motor_joint{i}" for i in (1, 2, 3)),
  *(f"{s}_gripper_finger_joint{i}" for s in ("left", "right") for i in (1, 2)),
)

# End-effector point: between the closed finger pads, on the gripper's approach axis.
# In left/right_gripper_link's frame the fingers point along -z and their tips end at
# z = -0.108 m, so this point sits 8 mm short of the tips. Same orientation as the link.
EE_SITE_OFFSET = (0.0, 0.0, -0.10)
EE_SITES = {"left": "left_ee_site", "right": "right_ee_site"}

# Contact groups. Two geoms touch only if (contype1 & conaffinity2) or (contype2 & conaffinity1).
# Each group has its own contype bit and lists the other groups in conaffinity, so a group never
# collides with itself, and every pair of different groups does. Each arm is split in two
# groups: the upper arm (links 1-4: shoulder, upper arm, elbow) and the lower arm (links 5-7,
# gripper, fingers, camera). So the forearm and gripper can hit their own upper arm and shoulder,
# both arms can hit each other, the torso and the base, and the torso can hit the base. Shapes
# inside one group (neighbors along the chain) never touch. The ground plane
# (contype=conaffinity=1) touches every group; the base shapes are kept above the floor so the
# fixed chassis never touches it.
_GROUP_NAMES = ("base", "torso", "left_upper", "left_lower", "right_upper", "right_lower")
_BITS = {g: 1 << i for i, g in enumerate(_GROUP_NAMES)}
COLLISION_GROUPS = {
  g: (bit, sum(b for k, b in _BITS.items() if k != g)) for g, bit in _BITS.items()
}


def _group_of(body: str) -> str | None:
  for side in ("left", "right"):
    if body.startswith(f"{side}_"):
      upper = re.match(rf"^{side}_arm_link[1-4]$", body) is not None
      return f"{side}_upper" if upper else f"{side}_lower"
  if body.startswith(("torso_link", "head_link")):
    return "torso"
  if body in ("base_link", "lidar_chassis_left_link") or body.startswith("steer_motor_link"):
    return "base"
  return None


# Bodies without a collision shape: the wheels (they touch the floor and the base is fixed),
# tiny sensors (IMUs, cameras, cable connectors) that sit inside a neighbor's shape.
NO_COLLISION_BODIES = re.compile(
  r"^(wheel_motor_link\d|imu_.*|camera_head_.*|(left|right)_gmsl_link)$"
)

# The arm base links are rigidly mounted on the chest: treat them as torso.
TORSO_ALIASES = {"left_arm_base_link": "torso", "right_arm_base_link": "torso"}

# Pairs that touch by construction (neighbors whose shapes overlap at the mounting point).
# Found by checking which pairs are in contact in almost every random configuration
# (tests/test_model_cpu.py prints them).
EXCLUDED_PAIRS = (
  ("base_link", "torso_link1"),
  *(
    (a, f"{s}_arm_link{i}")
    for s in ("left", "right")
    for a in ("torso_link4", f"{s}_arm_base_link")
    for i in (1, 2)
  ),
)


def urdf_text() -> str:
  s = URDF.read_text().replace("package://r1pro_urdf/meshes/", f"{MESH_DIR}/")
  compiler = (
    '<mujoco><compiler balanceinertia="true" discardvisual="true" '
    'fusestatic="false" strippath="false"/></mujoco>'
  )
  return re.sub(r"(<robot\b[^>]*>)", lambda mt: mt.group(1) + compiler, s, count=1)


def _body_frame_vertices(m: mujoco.MjModel, body_id: int) -> np.ndarray | None:
  """All mesh vertices of a body's geoms, in the body frame."""
  pts = []
  for g in range(m.ngeom):
    if m.geom_bodyid[g] != body_id or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
      continue
    mid = m.geom_dataid[g]
    v = m.mesh_vert[m.mesh_vertadr[mid] : m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, m.geom_quat[g])
    pts.append(v @ R.reshape(3, 3).T + m.geom_pos[g])
  return np.concatenate(pts) if pts else None


def fit_shape(v: np.ndarray) -> dict:
  """A capsule or box fitted to vertices v (body frame).

  The shape follows the body frame's axes (link meshes are drawn aligned with them).
  Capsule when the link is long and round: the two short sides of the bounding box differ by
  less than 25% and the long side is at least twice the larger short side. Otherwise the
  bounding box. Capsule radius = 95th percentile of the distance to the axis, so a few
  outlying vertices (bolts, connectors) don't inflate it.
  """
  lo, hi = v.min(0), v.max(0)
  ext = hi - lo
  k = int(np.argmax(ext))
  i, j = [a for a in range(3) if a != k]
  round_ = abs(ext[i] - ext[j]) < 0.25 * max(ext[i], ext[j])
  if round_ and ext[k] >= 2 * max(ext[i], ext[j]):
    c = (lo + hi) / 2
    r = float(np.percentile(np.hypot(v[:, i] - c[i], v[:, j] - c[j]), 95))
    a, b = c.copy(), c.copy()
    a[k], b[k] = lo[k] + r, hi[k] - r
    return {"type": "capsule", "fromto": np.concatenate([a, b]), "radius": r}
  return {"type": "box", "pos": (lo + hi) / 2, "half": ext / 2}


def build_spec() -> mujoco.MjSpec:
  """The Stage 1 training model as an MjSpec (no actuators)."""
  m_urdf = mujoco.MjModel.from_xml_string(urdf_text())
  # Save via the compiled model so the balanced inertias are written out explicitly.
  with tempfile.TemporaryDirectory() as tmp:
    path = os.path.join(tmp, "r1pro.xml")
    mujoco.mj_saveLastXML(path, m_urdf)
    spec = mujoco.MjSpec.from_file(path)
  spec.modelname = "r1pro_fixed_base"

  for name in REMOVED_JOINTS:
    spec.delete(spec.joint(name))

  for geom in spec.geoms:
    geom.group = 2
    geom.contype = 0
    geom.conaffinity = 0
    geom.density = 0.0

  for b in range(1, m_urdf.nbody):
    body = mujoco.mj_id2name(m_urdf, mujoco.mjtObj.mjOBJ_BODY, b)
    group = TORSO_ALIASES.get(body, _group_of(body))
    if group is None or NO_COLLISION_BODIES.match(body):
      continue
    v = _body_frame_vertices(m_urdf, b)
    if v is None:
      continue
    shape = fit_shape(v)
    contype, conaffinity = COLLISION_GROUPS[group]
    g = spec.body(body).add_geom(
      name=f"{body}_collision",
      group=3,
      contype=contype,
      conaffinity=conaffinity,
      condim=1,
      density=0.0,
      rgba=(0.2, 0.6, 0.2, 0.4),
    )
    if shape["type"] == "capsule":
      g.type = mujoco.mjtGeom.mjGEOM_CAPSULE
      g.fromto = shape["fromto"]
      g.size[0] = shape["radius"]
    else:
      g.type = mujoco.mjtGeom.mjGEOM_BOX
      g.pos = shape["pos"]
      g.size = shape["half"]

  for b1, b2 in EXCLUDED_PAIRS:
    spec.add_exclude(bodyname1=b1, bodyname2=b2)

  for side, site in EE_SITES.items():
    spec.body(f"{side}_gripper_link").add_site(
      name=site, pos=EE_SITE_OFFSET, size=(0.01, 0.01, 0.01), group=4,
      rgba=(1, 0, 0, 1),
    )
  return spec


def write_mjcf(path: Path = MJCF_PATH) -> Path:
  path.parent.mkdir(parents=True, exist_ok=True)
  spec = build_spec()
  spec.compile()
  path.write_text(spec.to_xml())
  return path


def get_spec() -> mujoco.MjSpec:
  """spec_fn for mjlab: load the generated MJCF (build it first if missing)."""
  if not MJCF_PATH.exists():
    write_mjcf()
  return mujoco.MjSpec.from_file(str(MJCF_PATH))


if __name__ == "__main__":
  p = write_mjcf()
  m = mujoco.MjModel.from_xml_path(str(p))
  print(f"wrote {p}: nq={m.nq} nbody={m.nbody} ngeom={m.ngeom} "
        f"collision geoms={int(np.sum(m.geom_contype > 0))} nexclude={m.nexclude}")
