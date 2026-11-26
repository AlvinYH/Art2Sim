#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
download_models=false
if [[ "${1:-}" == "--download-models" ]]; then
    download_models=true
    shift
fi
if [[ $# != 0 ]]; then
    echo "Usage: bash scripts/install_recon.sh [--download-models]" >&2
    exit 2
fi
command -v uv >/dev/null || { echo "Install uv first (https://docs.astral.sh/uv/)." >&2; exit 1; }
command -v c++ >/dev/null || { echo "Install a C++ compiler first." >&2; exit 1; }

export CUDA_HOME="${ART2SIM_CUDA_HOME:-/usr/local/cuda-12.6}"
if [[ ! -x "$CUDA_HOME/bin/nvcc" ]] || [[ "$("$CUDA_HOME/bin/nvcc" --version)" != *"release 12.6,"* ]]; then
    echo "Set ART2SIM_CUDA_HOME to a CUDA 12.6 development toolkit." >&2
    exit 1
fi
export PATH="$CUDA_HOME/bin:$PATH"
export MAX_JOBS="${MAX_JOBS:-4}"
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-180}"

git submodule update --init --depth 1 --jobs 5 -- submodules/sam-3d-body submodules/MHR submodules/sam3 \
    submodules/Depth-Anything-3 submodules/co-tracker

environment="${ART2SIM_RECON_ENV:-.venv-recon}"
if [[ ! -x "$environment/bin/python" ]]; then
    uv venv --python 3.12 "$environment"
fi
python="$environment/bin/python"
uv pip install --python "$python" --index-url https://download.pytorch.org/whl/cu126 \
    "torch==2.8.0+cu126" "torchvision==0.23.0+cu126"
uv pip install --python "$python" -r requirements-recon.txt
uv pip install --python "$python" --no-deps -e ./submodules/sam3
# Build against this environment's PyTorch instead of reusing a wheel from a different ABI.
if ! "$python" -c 'import torch, pytorch3d._C, nvdiffrast.torch' >/dev/null 2>&1; then
    uv pip install --python "$python" --cache-dir "$environment/.cuda-build-cache" \
        --reinstall --no-build-isolation --no-deps \
        "https://github.com/facebookresearch/pytorch3d/archive/f99655c4fc6c28bd13d141219581bf3e73df60a4.tar.gz" \
        "https://github.com/NVlabs/nvdiffrast/archive/253ac4fcea7de5f396371124af597e6cc957bfae.tar.gz"
fi
PYTHONPATH="$PWD/submodules/sam-3d-body:$PWD/submodules/MHR:$PWD/submodules/MHR/tools:$PWD/submodules/MHR/tools/mhr_smpl_conversion" \
    "$python" - <<'PYTHON'
import torch
import viser
from pipeline.reconstruction.preprocess.depth.da3 import _install_da3_path

_install_da3_path()
from depth_anything_3.api import DepthAnything3
from mhr_smpl_conversion.conversion import Conversion
from sam3.model_builder import build_sam3_predictor
from sam_3d_body import SAM3DBodyEstimator
from pipeline.reconstruction.optimization.run import run_optimization_from_config
from pipeline.reconstruction.preprocess.object_init.mask_depth import initialize_mask_depth
from pipeline.reconstruction.preprocess.robocasa_scene import initialize_object

if not torch.cuda.is_available():
    raise RuntimeError("CUDA GPU is unavailable")
PYTHON

if [[ "$download_models" == true ]]; then
    "$python" - <<'PYTHON'
from pathlib import Path
from urllib.request import urlretrieve

revision = "2f16006d249acff0e79ec3429a993c086ccc54d4"
source = f"https://raw.githubusercontent.com/zhenkirito123/hoifhli_release/{revision}/"
root = Path("data/hoifhli_release")
for relative in (
    "grasp_generation/mano/contact_indices.json",
    "grasp_generation/mano/pose_distrib.pt",
    "data/smpl_all_models/MANO_SMPLX_face_ids.pkl",
    "data/smpl_all_models/MANO_SMPLX_vertex_ids.pkl",
):
    destination = root / relative
    if destination.is_file():
        continue
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".download")
    try:
        urlretrieve(source + relative, temporary)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
PYTHON
    hf="$environment/bin/hf"
    mhr_assets=ckpts/mhr/assets
    if [[ ! -s "$mhr_assets/lod1.fbx" || ! -s "$mhr_assets/compact_v6_1.model" ||
          ! -s "$mhr_assets/corrective_blendshapes_lod1.npz" || ! -s "$mhr_assets/corrective_activation.npz" ]]; then
        PYTHONPATH="$PWD/submodules/MHR" "$python" -u -m mhr.download_assets --release v1.2.1 --dest ckpts/mhr
    fi
    "$hf" download depth-anything/DA3NESTED-GIANT-LARGE config.json model.safetensors \
        --revision 8615eefb62f2db4f8d6ebaa59160086981672829 \
        --local-dir ckpts/depth_anything_3/DA3NESTED-GIANT-LARGE
    "$hf" download facebook/cotracker3 scaled_online.pth \
        --revision bf55ea50d4390e1820a267f131cd6587240fb2c5 --local-dir ckpts/cotracker3
    "$hf" download facebook/sam-3d-body-dinov3 model.ckpt model_config.yaml assets/mhr_model.pt \
        --revision 11aaa346c7204874a1cbafe3d39a979080b2c55a \
        --local-dir ckpts/sam3d_body
    "$hf" download facebook/sam3 sam3.pt \
        --revision 3c879f39826c281e95690f02c7821c4de09afae7 --local-dir ckpts/sam3
fi
printf '\nRecon environment ready. Activate with: source %s/bin/activate\n' "$environment"
