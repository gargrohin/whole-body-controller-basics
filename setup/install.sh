#!/usr/bin/env bash
# Clone mjlab + Galaxea's robot models and install mjlab with CUDA 13 torch
# (the driver on this machine supports CUDA 13.0).
set -euo pipefail
cd "$(dirname "$0")/.."

[ -d mjlab ] || git clone --depth 1 https://github.com/mujocolab/mjlab.git
[ -d galaxea_urdf ] || git clone --depth 1 https://github.com/userguide-galaxea/URDF.git galaxea_urdf

cd mjlab
uv sync --extra cu130
