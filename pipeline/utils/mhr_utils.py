"""Convert camera-frame MHR vertices to world-frame SMPL-X motion."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MHR_ROOT = PROJECT_ROOT / "submodules" / "MHR"


def _install_mhr_import_paths() -> None:
    """Expose the local MHR checkout and official conversion tool."""
    if not (MHR_ROOT / "tools" / "mhr_smpl_conversion" / "conversion.py").is_file():
        raise FileNotFoundError(
            f"Expected MHR conversion code at {MHR_ROOT / 'tools' / 'mhr_smpl_conversion'}"
        )
    for path in (MHR_ROOT, MHR_ROOT / "tools", MHR_ROOT / "tools/mhr_smpl_conversion"):
        path_str = str(path)
        if path_str not in sys.path:
            sys.path.insert(0, path_str)


def _to_numpy_param(value: Any) -> np.ndarray:
    if torch.is_tensor(value):
        return value.detach().cpu().numpy().astype(np.float32)
    return np.asarray(value, dtype=np.float32)


def _param_batch(params: dict[str, Any], key: str, *, num_frames: int, dim: int) -> torch.Tensor:
    arr = _to_numpy_param(params[key])
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    arr = arr.reshape(arr.shape[0], -1)
    if arr.shape[1] < dim:
        arr = np.pad(arr, ((0, 0), (0, dim - arr.shape[1])), mode="constant")
    elif arr.shape[1] > dim:
        arr = arr[:, :dim]
    if arr.shape[0] == 1 and num_frames > 1:
        arr = np.repeat(arr, repeats=num_frames, axis=0)
    if arr.shape[0] != num_frames:
        raise RuntimeError(f"{key} has {arr.shape[0]} frames, expected {num_frames}")
    return torch.from_numpy(arr.astype(np.float32, copy=False))


def _zero_param_batch(*, num_frames: int, dim: int) -> torch.Tensor:
    return torch.zeros((num_frames, dim), dtype=torch.float32)


def _normalize_smplx_params(params: dict[str, Any], *, num_frames: int) -> dict[str, torch.Tensor]:
    """Normalize official MHR conversion output into flat SMPL-X parameter tensors."""
    return {
        "global_orient": _param_batch(params, "global_orient", num_frames=num_frames, dim=3),
        "body_pose": _param_batch(params, "body_pose", num_frames=num_frames, dim=63),
        "betas": _param_batch(params, "betas", num_frames=num_frames, dim=10),
        "transl": _param_batch(params, "transl", num_frames=num_frames, dim=3),
        "expression": _param_batch(params, "expression", num_frames=num_frames, dim=10),
        "left_hand_pose": _param_batch(params, "left_hand_pose", num_frames=num_frames, dim=45),
        "right_hand_pose": _param_batch(params, "right_hand_pose", num_frames=num_frames, dim=45),
        "jaw_pose": _param_batch(params, "jaw_pose", num_frames=num_frames, dim=3)
        if "jaw_pose" in params else _zero_param_batch(num_frames=num_frames, dim=3),
        "leye_pose": _param_batch(params, "leye_pose", num_frames=num_frames, dim=3)
        if "leye_pose" in params else _zero_param_batch(num_frames=num_frames, dim=3),
        "reye_pose": _param_batch(params, "reye_pose", num_frames=num_frames, dim=3)
        if "reye_pose" in params else _zero_param_batch(num_frames=num_frames, dim=3),
    }


def _build_mhr_to_smplx_converter(device: torch.device, batch_size: int, smplx_model_path: Path) -> tuple[Any, int]:
    """Build the official MHR converter using the matching level-of-detail rig."""
    _install_mhr_import_paths()
    import smplx
    from mhr.mhr import MHR
    from mhr.io import get_mhr_fbx_path
    from mhr_smpl_conversion.conversion import Conversion

    asset_folder = PROJECT_ROOT / "ckpts/mhr/assets"
    if not Path(get_mhr_fbx_path(asset_folder, 1)).is_file():
        raise FileNotFoundError(
            f"MHR LOD 1 assets not found: {asset_folder}. Run bash scripts/install_recon.sh --download-models."
        )
    mhr_model = MHR.from_files(folder=asset_folder, lod=1, device=device)

    try:
        current_default_tensor_type = torch.tensor([]).type()
        torch.set_default_tensor_type(torch.FloatTensor)
        smplx_model = smplx.SMPLX(
            model_path=str(smplx_model_path),
            gender="neutral",
            use_pca=False,
            flat_hand_mean=True,
        ).to(device)
    finally:
        torch.set_default_tensor_type(current_default_tensor_type)
    converter = Conversion(
        mhr_model=mhr_model,
        smpl_model=smplx_model,
        method="pytorch",
        batch_size=int(batch_size),
    )
    return converter, len(mhr_model.character.mesh.vertices)


def _expand_transform(T_c2w: np.ndarray, num_frames: int) -> np.ndarray:
    """Broadcast one camera-to-world transform to the full motion sequence."""
    transform = np.asarray(T_c2w, dtype=np.float32)
    if transform.shape == (4, 4):
        return np.repeat(transform[None], repeats=num_frames, axis=0)
    if transform.ndim == 3 and transform.shape[0] == 1:
        return np.repeat(transform, repeats=num_frames, axis=0)
    if transform.shape != (num_frames, 4, 4):
        raise RuntimeError(f"T_c2w must broadcast to (T,4,4); got {transform.shape}")
    return transform


def convert_mhr_vertices_to_world_smplx(
    pred_vertices_cam: np.ndarray,
    T_c2w: np.ndarray,
    *,
    device: str | torch.device,
    batch_size: int,
    smplx_model_path: Path,
) -> dict[str, torch.Tensor]:
    """Convert camera-frame MHR vertices into world-frame SMPL-X parameters.

    `pred_vertices_cam` is the SAM3D/MHR mesh in camera coordinates and meters.
    Official MHR conversion expects centimeters, then returns camera-frame SMPL-X;
    `T_c2w` rebases the SMPL-X root into the reconstruction world frame.
    """
    torch_device = torch.device(device) if not isinstance(device, torch.device) else device
    converter, topology_vertex_count = _build_mhr_to_smplx_converter(torch_device, batch_size, smplx_model_path)

    mhr_vertices = np.asarray(pred_vertices_cam, dtype=np.float32)
    if mhr_vertices.ndim != 3 or mhr_vertices.shape[-1] != 3:
        raise RuntimeError(f"pred_vertices_cam must have shape (T,V,3); got {mhr_vertices.shape}")
    if int(mhr_vertices.shape[1]) != topology_vertex_count:
        raise RuntimeError(
            f"MHR topology vertex count mismatch: vertices={mhr_vertices.shape[1]} topology={topology_vertex_count}"
        )

    # MHR conversion code consumes centimeter-space vertices.
    mhr_vertices_cm = torch.from_numpy(mhr_vertices * 100.0).float().to(torch_device)
    conversion_result = converter.convert_mhr2smpl(
        mhr_vertices=mhr_vertices_cm,
        single_identity=True,
        is_tracking=False,
        return_smpl_meshes=False,
        return_smpl_parameters=True,
        return_smpl_vertices=False,
        return_fitting_errors=False,
        batch_size=int(batch_size),
    )
    num_frames = int(mhr_vertices_cm.shape[0])
    smpl_params_cam = _normalize_smplx_params(conversion_result.result_parameters, num_frames=num_frames)

    from pipeline.utils.geom_utils import transform_smpl_root_pose_with_joint_alignment

    # T_c2w maps camera-frame SMPL-X root motion into the fitted world frame.
    orient, transl = transform_smpl_root_pose_with_joint_alignment(
        betas=smpl_params_cam["betas"],
        body_pose=smpl_params_cam["body_pose"],
        left_hand_pose=smpl_params_cam["left_hand_pose"],
        right_hand_pose=smpl_params_cam["right_hand_pose"],
        expression=smpl_params_cam["expression"],
        global_orient=smpl_params_cam["global_orient"],
        transl=smpl_params_cam["transl"],
        transform=_expand_transform(T_c2w, num_frames),
        smplx_model_path=smplx_model_path,
        device=torch_device,
    )
    smpl_params_global = {key: value.detach().cpu().clone() for key, value in smpl_params_cam.items()}
    smpl_params_global["global_orient"] = torch.from_numpy(orient).cpu()
    smpl_params_global["transl"] = torch.from_numpy(transl).cpu()
    return smpl_params_global
