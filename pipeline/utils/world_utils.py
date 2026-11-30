"""Canonical motion/result.pt layout helpers.

Canonical layout accepted by readers:
``{smpl_params_global, T_c2w, meta}``. ``T_c2w`` is a single
``(4, 4)`` matrix; ``smpl_params_global`` lives in the strict z-up world frame.

``derive_smpl_params_incam`` reconstructs camera-frame body params lazily by
inverting ``T_c2w`` and re-solving the root via joint-consistent alignment.
That is the only supported route to camera-frame SMPL-X params for downstream
loss / baseline code.
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any, Mapping

import numpy as np
import torch

from pipeline.utils.geom_utils import (
    invert_pose_matrix,
    transform_smpl_root_pose_with_joint_alignment,
)


def _to_torch_4x4(value: Any, *, name: str) -> torch.Tensor:
    """Coerce a single 4x4 transform into a torch.float32 tensor of shape (4, 4)."""
    if torch.is_tensor(value):
        tensor = value.detach().to(dtype=torch.float32, device="cpu")
    else:
        tensor = torch.as_tensor(np.asarray(value, dtype=np.float32), dtype=torch.float32)
    if tensor.ndim == 3 and tensor.shape[0] >= 1 and tensor.shape[-2:] == (4, 4):
        tensor = tensor[0]
    if tensor.shape != (4, 4):
        raise RuntimeError(f"Unexpected {name} shape: {tuple(tensor.shape)}")
    return tensor


def load_canonical_motion(motion_result_path: str | Path) -> dict[str, Any]:
    """Load a canonical motion payload from disk.

    The returned dict contains exactly the canonical fields required by
    downstream readers: ``smpl_params_global``, ``T_c2w`` (as torch.float32
    (4, 4)), and ``meta``. Any legacy-only payload is rejected.
    """
    motion_result_path = Path(motion_result_path).resolve()
    if not motion_result_path.is_file():
        raise FileNotFoundError(f"motion result not found: {motion_result_path}")
    # Some cached torch pickles were written with NumPy 2.x module names but
    # are read in the NumPy 1.x reconstruction environment.
    if "numpy._core" not in sys.modules:
        try:
            import numpy.core as np_core
            import numpy.core._multiarray_umath as np_multiarray_umath
            import numpy.core.multiarray as np_multiarray
            import numpy.core.numeric as np_numeric
            import numpy.core.umath as np_umath

            sys.modules.setdefault("numpy._core", np_core)
            sys.modules.setdefault("numpy._core._multiarray_umath", np_multiarray_umath)
            sys.modules.setdefault("numpy._core.multiarray", np_multiarray)
            sys.modules.setdefault("numpy._core.numeric", np_numeric)
            sys.modules.setdefault("numpy._core.umath", np_umath)
        except Exception:
            pass
    motion = torch.load(str(motion_result_path), map_location="cpu", weights_only=False)
    return ensure_canonical_motion(motion)


def ensure_canonical_motion(motion: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and return a canonical motion dict.

    Raises if any required field is missing or if legacy-only fields are
    present without the canonical ``T_c2w``.
    """
    if not isinstance(motion, Mapping):
        raise RuntimeError(f"ensure_canonical_motion expects a Mapping, got {type(motion)}")
    if "T_c2w" not in motion:
        raise RuntimeError(
            "Motion payload missing canonical T_c2w. Re-run preprocess to emit the canonical "
            "fields {smpl_params_global, T_c2w, meta}."
        )
    if "smpl_params_global" not in motion:
        raise RuntimeError("Motion payload missing canonical smpl_params_global")
    if "meta" not in motion:
        raise RuntimeError("Motion payload missing canonical meta dict")

    out: dict[str, Any] = {
        "smpl_params_global": motion["smpl_params_global"],
        "T_c2w": _to_torch_4x4(motion["T_c2w"], name="T_c2w"),
        "meta": dict(motion["meta"]),
    }
    return out


def derive_smpl_params_incam(
    motion: Mapping[str, Any],
    *,
    T_c2w: np.ndarray,
    smplx_model_path: str | Path | None = None,
    device: str = "cuda",
) -> dict[str, torch.Tensor]:
    """Compute camera-frame SMPL-X params from world-frame params + camera metadata extrinsics."""
    if "smpl_params_global" not in motion:
        raise RuntimeError("derive_smpl_params_incam: smpl_params_global missing")

    smpl_global = motion["smpl_params_global"]
    T_c2w_arr = np.asarray(T_c2w, dtype=np.float32).reshape(4, 4)
    T_w2c = invert_pose_matrix(T_c2w_arr)

    orient_cam, transl_cam = transform_smpl_root_pose_with_joint_alignment(
        betas=smpl_global["betas"],
        body_pose=smpl_global["body_pose"],
        global_orient=smpl_global["global_orient"],
        transl=smpl_global["transl"],
        transform=T_w2c,
        expression=smpl_global["expression"] if "expression" in smpl_global else None,
        left_hand_pose=smpl_global["left_hand_pose"] if "left_hand_pose" in smpl_global else None,
        right_hand_pose=smpl_global["right_hand_pose"] if "right_hand_pose" in smpl_global else None,
        jaw_pose=smpl_global["jaw_pose"] if "jaw_pose" in smpl_global else None,
        leye_pose=smpl_global["leye_pose"] if "leye_pose" in smpl_global else None,
        reye_pose=smpl_global["reye_pose"] if "reye_pose" in smpl_global else None,
        smplx_model_path=smplx_model_path,
        device=device,
    )

    out: dict[str, torch.Tensor] = {}
    for key, value in smpl_global.items():
        if torch.is_tensor(value):
            out[key] = value.detach().clone()
        else:
            out[key] = torch.as_tensor(np.asarray(value), dtype=torch.float32)
    out["global_orient"] = torch.as_tensor(orient_cam, dtype=torch.float32)
    out["transl"] = torch.as_tensor(transl_cam, dtype=torch.float32)
    return out
