# r1pro-wbc

Whole-body controller for the Galaxea R1 Pro, trained with PPO in mjlab.

## Setup (`setup/`)

| Script | What it does |
|---|---|
| `install.sh` | Clones mjlab and Galaxea's URDFs, installs mjlab (`uv sync --extra cu130`) |
| `gpu_check.py` | bf16 matmul throughput on one GPU |
| `mujoco_egl_check.py` | Headless MuJoCo render (`MUJOCO_GL=egl`) |
| `inspect_urdf.py` | Lists a URDF's movable joints and limits |
| `load_r1pro_urdf.py` | Loads the R1 Pro in MuJoCo, saves MJCF + render to `outputs/` |
| `train_g1_smoke.sh` | Trains mjlab's G1 velocity example to check the RL stack |

Run Python scripts in the mjlab env, e.g.
`cd mjlab && MUJOCO_GL=egl uv run --no-sync python ../setup/load_r1pro_urdf.py`.
Always pass `--no-sync` to `uv run` in mjlab, or uv drops the CUDA torch build.

## Results so far (2026-10-23, H100)

- GPUs 0-4 free; ~780 bf16 TFLOPS each after warm-up. MuJoCo EGL renders at ~260 fps.
- G1 smoke run, 1500 iterations x 4096 envs, ~24 min: episode length 12 -> 1000
  (max), falls -> 0.
- R1 Pro 2026 URDF loads: 28 DoF (6 chassis, 4 torso, 2x7 arm, 4 gripper),
  92.8 kg. 43 mesh collision geoms (~400k verts) need simplifying; gripper finger
  limits are 0/0 in the URDF.
