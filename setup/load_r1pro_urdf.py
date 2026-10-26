"""Load the R1 Pro URDF in MuJoCo, print model stats, save the compiled MJCF and
a headless render. Run with MUJOCO_GL=egl.

usage: load_r1pro_urdf.py [urdf_path] [out_dir]
"""

import os
import re
import sys

import mujoco
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
URDF = "galaxea_urdf/R1Pro/urdf_r1pro_g1z_2026/urdf/r1pro_2026.urdf"
urdf_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, URDF)
out_dir = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "outputs")
os.makedirs(out_dir, exist_ok=True)

# MuJoCo can't resolve ROS package:// paths; point it at the meshes dir instead.
mesh_dir = os.path.join(os.path.dirname(os.path.dirname(urdf_path)), "meshes")
s = open(urdf_path).read().replace("package://r1pro_urdf/meshes/", "")
compiler = (f'<mujoco><compiler meshdir="{mesh_dir}" balanceinertia="true" '
            'discardvisual="false" fusestatic="false"/></mujoco>')
s = re.sub(r"(<robot\b[^>]*>)", lambda mt: mt.group(1) + compiler, s, count=1)

m = mujoco.MjModel.from_xml_string(s)
d = mujoco.MjData(m)
print(f"loaded: nq={m.nq} nv={m.nv} nbody={m.nbody} njnt={m.njnt} "
      f"ngeom={m.ngeom} nmesh={m.nmesh}")
print(f"total mass {m.body_subtreemass[0]:.1f} kg; mesh verts total {m.nmeshvert}")
light = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i)
         for i in range(1, m.nbody) if m.body_mass[i] < 1e-3]
print("near-massless bodies:", light)
mujoco.mj_forward(m, d)
for body in ["left_arm_link7", "right_arm_link7", "torso_link4"]:
    b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, body)
    print(body, "pos", d.xpos[b].round(3))
mujoco.mj_saveLastXML(os.path.join(out_dir, "r1pro_from_urdf.xml"), m)

r = mujoco.Renderer(m, 480, 480)
cam = mujoco.MjvCamera()
cam.lookat[:] = [0, 0, 0.9]
cam.distance, cam.azimuth, cam.elevation = 2.6, 140, -15
r.update_scene(d, cam)
Image.fromarray(r.render()).save(os.path.join(out_dir, "r1pro_default.png"))
print("saved render + xml to", out_dir)
r.close()
sys.stdout.flush()
os._exit(0)  # skip PyOpenGL's EGL teardown, which raises harmless errors at exit
