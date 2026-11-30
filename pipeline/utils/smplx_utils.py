"""SMPL-X model construction and decoding helpers shared by pipeline stages."""

from __future__ import annotations

from typing import Tuple

import numpy as np
import smplx
import torch


def build_smplx_model(
    model_path: str,
    *,
    gender: str = "neutral",
    v_template: torch.Tensor | np.ndarray | None = None,
) -> Tuple[smplx.SMPLXLayer, np.ndarray]:
    """Build a frozen-parameter SMPL-X model matching the reconstruction convention."""
    layer_arg = {
        "create_global_orient": False,
        "create_body_pose": False,
        "create_left_hand_pose": False,
        "create_right_hand_pose": False,
        "create_jaw_pose": False,
        "create_leye_pose": False,
        "create_reye_pose": False,
        "create_betas": False,
        "create_expression": False,
        "create_transl": False,
    }

    # Original construction path kept for reference. We wrap model creation with a
    # temporary CPU default tensor type because earlier pipeline stages (for example
    # third-party helpers) may switch the global default to CUDA tensors.
    # That can make `smplx.create(...)` materialize CUDA tensors internally and
    # later fail inside NumPy concatenation with:
    # `TypeError: can't convert cuda:0 device type tensor to numpy`.
    #
    # model = smplx.create(
    #     model_path,
    #     model_type="smplx",
    #     gender="neutral",
    #     num_betas=10,
    #     num_expression_coeffs=10,
    #     use_pca=False,
    #     use_face_contour=True,
    #     flat_hand_mean=True,
    #     **layer_arg,
    # )
    current_default_tensor_type = torch.tensor([]).type()
    try:
        torch.set_default_tensor_type(torch.FloatTensor)
        model = smplx.create(
            model_path,
            model_type="smplx",
            gender=str(gender),
            num_betas=10,
            num_expression_coeffs=10,
            use_pca=False,
            use_face_contour=True,
            flat_hand_mean=True,
            v_template=v_template,
            **layer_arg,
        )
    finally:
        torch.set_default_tensor_type(current_default_tensor_type)
    return model, model.faces


def _get_module_device(module: torch.nn.Module) -> torch.device:
    """Infer the device for a torch module, falling back to CPU."""
    try:
        return next(module.parameters()).device
    except StopIteration:
        pass
    try:
        return next(module.buffers()).device
    except StopIteration:
        pass
    return torch.device("cpu")


def _get_smpl_param_batch(
    smpl_params: dict,
    key: str,
    num_frames: int,
    default_dim: int,
    device: torch.device,
) -> torch.Tensor:
    """Normalize one SMPL-X parameter field into a `(T, D)` float32 tensor."""
    if key not in smpl_params:
        return torch.zeros((num_frames, default_dim), dtype=torch.float32, device=device)
    value = smpl_params[key]
    tensor = value.detach().float().to(device=device) if isinstance(value, torch.Tensor) else torch.as_tensor(value, dtype=torch.float32, device=device)
    if tensor.ndim == 1:
        if tensor.numel() != default_dim:
            return torch.zeros((num_frames, default_dim), dtype=torch.float32, device=device)
        return tensor.reshape(1, default_dim).repeat(num_frames, 1)
    if tensor.ndim >= 2:
        tensor = tensor.reshape(tensor.shape[0], -1)
        if tensor.shape[-1] != default_dim:
            return torch.zeros((num_frames, default_dim), dtype=torch.float32, device=device)
        if tensor.shape[0] == 1 and num_frames > 1:
            return tensor.repeat(num_frames, 1)
        if tensor.shape[0] >= num_frames:
            return tensor[:num_frames]
    return torch.zeros((num_frames, default_dim), dtype=torch.float32, device=device)


def generate_human_vertices(
    smplx_model: smplx.SMPLXLayer,
    smpl_params: dict,
    frame_idx: int,
) -> np.ndarray:
    """Generate SMPL-X vertices for one frame."""
    model_device = _get_module_device(smplx_model)
    zero = torch.zeros((1, 3), dtype=torch.float32, device=model_device)
    params = {
        "global_orient": smpl_params["global_orient"][frame_idx].reshape(1, -1).to(device=model_device),
        "body_pose": smpl_params["body_pose"][frame_idx].reshape(1, -1).to(device=model_device),
        "betas": smpl_params["betas"][frame_idx].reshape(1, -1).to(device=model_device),
        "transl": smpl_params["transl"][frame_idx].reshape(1, -1).to(device=model_device),
        "expression": torch.zeros((1, 10), dtype=torch.float32, device=model_device),
        "left_hand_pose": torch.zeros((1, 45), dtype=torch.float32, device=model_device),
        "right_hand_pose": torch.zeros((1, 45), dtype=torch.float32, device=model_device),
        "jaw_pose": zero,
        "leye_pose": zero,
        "reye_pose": zero,
    }
    with torch.no_grad():
        out = smplx_model(**params)
    return out.vertices[0].cpu().numpy().astype(np.float32)


def decode_human_joints_sequence(
    smplx_model: smplx.SMPLXLayer,
    smpl_params: dict,
    num_frames: int,
) -> torch.Tensor:
    """Decode the first 22 SMPL-X joints for a full sequence."""
    model_device = _get_module_device(smplx_model)
    zero3 = torch.zeros((num_frames, 3), dtype=torch.float32, device=model_device)
    params = {
        "global_orient": _get_smpl_param_batch(smpl_params, "global_orient", num_frames, 3, model_device),
        "body_pose": _get_smpl_param_batch(smpl_params, "body_pose", num_frames, 63, model_device),
        "betas": _get_smpl_param_batch(smpl_params, "betas", num_frames, 10, model_device),
        "transl": _get_smpl_param_batch(smpl_params, "transl", num_frames, 3, model_device),
        "expression": _get_smpl_param_batch(smpl_params, "expression", num_frames, 10, model_device),
        "left_hand_pose": _get_smpl_param_batch(smpl_params, "left_hand_pose", num_frames, 45, model_device),
        "right_hand_pose": _get_smpl_param_batch(smpl_params, "right_hand_pose", num_frames, 45, model_device),
        "jaw_pose": _get_smpl_param_batch(smpl_params, "jaw_pose", num_frames, 3, model_device),
        "leye_pose": _get_smpl_param_batch(smpl_params, "leye_pose", num_frames, 3, model_device),
        "reye_pose": _get_smpl_param_batch(smpl_params, "reye_pose", num_frames, 3, model_device),
    }
    params["jaw_pose"] = params["jaw_pose"] if params["jaw_pose"].shape[-1] == 3 else zero3
    params["leye_pose"] = params["leye_pose"] if params["leye_pose"].shape[-1] == 3 else zero3
    params["reye_pose"] = params["reye_pose"] if params["reye_pose"].shape[-1] == 3 else zero3
    with torch.no_grad():
        joints = smplx_model(**params).joints.detach().to(dtype=torch.float32)
    joints22 = torch.zeros((num_frames, 22, 3), dtype=torch.float32, device=model_device)
    take = min(joints.shape[1], 22)
    joints22[:, :take] = joints[:, :take]
    return joints22


def decode_human_full_joints_sequence(
    smplx_model: smplx.SMPLXLayer,
    smpl_params: dict,
    num_frames: int,
) -> torch.Tensor:
    """Decode all SMPL-X joints for a full sequence."""
    model_device = _get_module_device(smplx_model)
    zero3 = torch.zeros((num_frames, 3), dtype=torch.float32, device=model_device)
    params = {
        "global_orient": _get_smpl_param_batch(smpl_params, "global_orient", num_frames, 3, model_device),
        "body_pose": _get_smpl_param_batch(smpl_params, "body_pose", num_frames, 63, model_device),
        "betas": _get_smpl_param_batch(smpl_params, "betas", num_frames, 10, model_device),
        "transl": _get_smpl_param_batch(smpl_params, "transl", num_frames, 3, model_device),
        "expression": _get_smpl_param_batch(smpl_params, "expression", num_frames, 10, model_device),
        "left_hand_pose": _get_smpl_param_batch(smpl_params, "left_hand_pose", num_frames, 45, model_device),
        "right_hand_pose": _get_smpl_param_batch(smpl_params, "right_hand_pose", num_frames, 45, model_device),
        "jaw_pose": _get_smpl_param_batch(smpl_params, "jaw_pose", num_frames, 3, model_device),
        "leye_pose": _get_smpl_param_batch(smpl_params, "leye_pose", num_frames, 3, model_device),
        "reye_pose": _get_smpl_param_batch(smpl_params, "reye_pose", num_frames, 3, model_device),
    }
    params["jaw_pose"] = params["jaw_pose"] if params["jaw_pose"].shape[-1] == 3 else zero3
    params["leye_pose"] = params["leye_pose"] if params["leye_pose"].shape[-1] == 3 else zero3
    params["reye_pose"] = params["reye_pose"] if params["reye_pose"].shape[-1] == 3 else zero3
    with torch.no_grad():
        return smplx_model(**params).joints.detach().to(dtype=torch.float32)


def decode_human_vertices_sequence(
    smplx_model: smplx.SMPLXLayer,
    smpl_params: dict,
    num_frames: int,
) -> torch.Tensor:
    """Decode SMPL-X vertices for a full sequence."""
    model_device = _get_module_device(smplx_model)
    zero3 = torch.zeros((num_frames, 3), dtype=torch.float32, device=model_device)
    params = {
        "global_orient": _get_smpl_param_batch(smpl_params, "global_orient", num_frames, 3, model_device),
        "body_pose": _get_smpl_param_batch(smpl_params, "body_pose", num_frames, 63, model_device),
        "betas": _get_smpl_param_batch(smpl_params, "betas", num_frames, 10, model_device),
        "transl": _get_smpl_param_batch(smpl_params, "transl", num_frames, 3, model_device),
        "expression": _get_smpl_param_batch(smpl_params, "expression", num_frames, 10, model_device),
        "left_hand_pose": _get_smpl_param_batch(smpl_params, "left_hand_pose", num_frames, 45, model_device),
        "right_hand_pose": _get_smpl_param_batch(smpl_params, "right_hand_pose", num_frames, 45, model_device),
        "jaw_pose": _get_smpl_param_batch(smpl_params, "jaw_pose", num_frames, 3, model_device),
        "leye_pose": _get_smpl_param_batch(smpl_params, "leye_pose", num_frames, 3, model_device),
        "reye_pose": _get_smpl_param_batch(smpl_params, "reye_pose", num_frames, 3, model_device),
    }
    params["jaw_pose"] = params["jaw_pose"] if params["jaw_pose"].shape[-1] == 3 else zero3
    params["leye_pose"] = params["leye_pose"] if params["leye_pose"].shape[-1] == 3 else zero3
    params["reye_pose"] = params["reye_pose"] if params["reye_pose"].shape[-1] == 3 else zero3
    with torch.no_grad():
        vertices = smplx_model(**params).vertices.detach().to(dtype=torch.float32)
    return vertices
