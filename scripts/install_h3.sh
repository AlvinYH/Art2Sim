#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
github="${ART2SIM_GITHUB_BASE:-https://github.com}"
git -c "url.${github}/.insteadOf=https://github.com/" submodule update --init --depth 1 -- submodules/LightX2V
environment="${ART2SIM_H3_ENV:-.venv-h3}"
if [[ ! -x "$environment/bin/python" ]]; then
    "${ART2SIM_H3_PYTHON:-python3.12}" -m venv "$environment"
fi
python="$environment/bin/python"
"$python" -m pip install --index-url https://download.pytorch.org/whl/cu128 \
    'torch==2.11.0+cu128' 'torchvision==0.26.0+cu128' 'torchaudio==2.11.0+cu128'
"$python" -m pip install -r requirements-videogen.txt
# Kitchen rendering uses no RoboCasa RL, demonstration, or robot-training extras.
"$python" -m pip install --no-deps --force-reinstall \
    "$github/ARISE-Initiative/robosuite/archive/5ce6643f3092639d08f7b0f90ed1c6a84f50552c.tar.gz" \
    "$github/robocasa/robocasa/archive/e1e5355827e76b937255d252d053017e9a225bbd.tar.gz"
"$python" -m pip install -e ./submodules/LightX2V
MUJOCO_GL=egl "$python" - <<'PY'
import robocasa
import mujoco
import torch
from lightx2v import LightX2VPipeline
import lightx2v.models.runners.minimax_h3.minimax_h3_runner

if not torch.cuda.is_available():
    raise RuntimeError("H3 inference requires a CUDA GPU")
print("H3 and RoboCasa imports ready")
PY
printf '\nActivate with: source %s/bin/activate\n' "$environment"
