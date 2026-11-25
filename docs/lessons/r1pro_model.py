"""Load the R1 Pro URDF into MuJoCo for the lesson scripts (same loading as setup/load_r1pro_urdf.py).

The URDF has no free joint, so base_link is welded to the world: the chassis cannot move in these scripts.
"""

import os
import re

import mujoco

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
URDF = os.path.join(ROOT, "galaxea_urdf/R1Pro/urdf_r1pro_g1z_2026/urdf/r1pro_2026.urdf")


def urdf_text(discard_visual=True):
    """The URDF with mesh paths fixed and a MuJoCo <compiler> block added."""
    mesh_dir = os.path.join(os.path.dirname(os.path.dirname(URDF)), "meshes")
    s = open(URDF).read().replace("package://r1pro_urdf/meshes/", "")
    compiler = (f'<mujoco><compiler meshdir="{mesh_dir}" balanceinertia="true" '
                f'discardvisual="{str(discard_visual).lower()}" fusestatic="false"/></mujoco>')
    return re.sub(r"(<robot\b[^>]*>)", lambda mt: mt.group(1) + compiler, s, count=1)


def load(discard_visual=True):
    m = mujoco.MjModel.from_xml_string(urdf_text(discard_visual))
    return m, mujoco.MjData(m)


def spec(discard_visual=True):
    """An editable MjSpec of the robot (to add actuators, armature, ...) before compiling."""
    return mujoco.MjSpec.from_string(urdf_text(discard_visual))


def joint(m, name):
    """(qpos address, dof address) of a 1-dof joint."""
    j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)
    return m.jnt_qposadr[j], m.jnt_dofadr[j]
