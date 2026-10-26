"""Headless MuJoCo render check. Run with MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=<gpu>."""

import os
import time

import mujoco

XML = """
<mujoco><worldbody>
  <light pos="0 0 3"/>
  <geom type="plane" size="2 2 .1" rgba=".8 .8 .8 1"/>
  <body pos="0 0 .5"><freejoint/><geom type="box" size=".1 .1 .1" rgba="1 0 0 1"/></body>
</worldbody></mujoco>
"""

m = mujoco.MjModel.from_xml_string(XML)
d = mujoco.MjData(m)
r = mujoco.Renderer(m, 480, 640)
t = time.time()
for _ in range(200):
    mujoco.mj_step(m, d)
    r.update_scene(d)
    img = r.render()
red = int(((img[..., 0] > 150) & (img[..., 1] < 80)).sum())
print(f"MuJoCo EGL: {200 / (time.time() - t):.0f} fps @640x480, red box px={red}", flush=True)
r.close()
os._exit(0)  # skip PyOpenGL's EGL teardown, which raises harmless errors at exit
