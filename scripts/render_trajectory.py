"""Render a recorded trajectory (from record_video.py) to an mp4 with plain MuJoCo.

Runs in its own process without torch or CUDA: rendering through EGL inside the process that
runs MuJoCo Warp aborted in mjr_readPixels on this machine. Target hand poses are drawn as
small axes (red x, green y, blue z); the robot's end-effector points as red dots.

usage: MUJOCO_GL=egl mjlab/.venv/bin/python scripts/render_trajectory.py traj.npz out.mp4
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mediapy  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from r1pro_wbc import mjcf  # noqa: E402

ACTUATED = [f"torso_joint{i}" for i in range(1, 5)] + [
  f"{s}_arm_joint{i}" for s in ("left", "right") for i in range(1, 8)
]
AXIS_COLORS = ((1, 0, 0, 1), (0, 1, 0, 1), (0, 0, 1, 1))


def build_model(mobile_base: bool = False) -> mujoco.MjModel:
  spec = mjcf.get_spec()
  if mobile_base:
    from r1pro_wbc import mobile

    mobile.add_base_joints(spec)
  w = spec.worldbody
  w.add_light(pos=(0, 0, 3.5), dir=(0, 0, -1))
  w.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=(8, 8, 0.1), rgba=(0.85, 0.85, 0.8, 1))
  for side in ("left", "right"):
    b = w.add_body(name=f"{side}_target", mocap=True)
    for k, c in enumerate(AXIS_COLORS):
      end = [0.0, 0.0, 0.0]
      end[k] = 0.10
      b.add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[0, 0, 0, *end], size=(0.006, 0, 0),
                 rgba=c, contype=0, conaffinity=0)
  for s in mjcf.EE_SITES.values():
    spec.site(s).group = 0
  return spec.compile()


def main():
  traj, out = np.load(sys.argv[1]), sys.argv[2]
  mobile_base = "base_pos" in traj
  m = build_model(mobile_base)
  d = mujoco.MjData(m)
  qadr = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in ACTUATED]
  mocap = [m.body_mocapid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{s}_target")]
           for s in ("left", "right")]
  r = mujoco.Renderer(m, 480, 640)
  cam = mujoco.MjvCamera()
  cam.lookat[:] = (0.1, 0.0, 1.0)
  cam.distance, cam.azimuth, cam.elevation = 3.0, 150, -15
  frames = []
  for t in range(len(traj["joint_pos"])):
    d.qpos[qadr] = traj["joint_pos"][t]
    if mobile_base:
      for k, j in enumerate(("base_x", "base_y", "base_yaw")):
        d.qpos[m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)]] = traj["base_pos"][t, k]
      cam.lookat[:] = (traj["base_pos"][t, 0] + 0.1, traj["base_pos"][t, 1], 1.0)
    for k in range(2):
      d.mocap_pos[mocap[k]] = traj["target_pos"][t, k]
      d.mocap_quat[mocap[k]] = traj["target_quat"][t, k]
    mujoco.mj_forward(m, d)
    r.update_scene(d, cam)
    frames.append(r.render().copy())
  mediapy.write_video(out, frames, fps=int(traj["fps"]))
  print(f"wrote {out} ({len(frames)} frames)", flush=True)
  os._exit(0)  # skip PyOpenGL's EGL teardown, which raises harmless errors at exit


if __name__ == "__main__":
  main()
