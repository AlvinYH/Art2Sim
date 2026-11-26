"""Reconstruction result serialization."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

import numpy as np
import torch

from pipeline.reconstruction.optimization.params import JointTimeMLP
from pipeline.reconstruction.optimization.solver.state import (
    HumanState,
    ObjectState,
    build_pose_matrices,
    enforce_rigid_pose_mode,
    expand_human_state_for_output,
    expand_state_for_output,
    make_object_state,
)
from pipeline.reconstruction.preprocess.camera.io import load_camera_meta
from pipeline.utils.geom_utils import rotation_matrix_to_axis_angle
from pipeline.utils.world_utils import derive_smpl_params_incam, load_canonical_motion

_RECON_EXPORT_REVOLUTE_CLAMP_TOLERANCE_RAD = 0.25
_RECON_EXPORT_PRISMATIC_CLAMP_TOLERANCE_M = 0.01


def prepare_result_export(
    paths: dict,
) -> tuple[dict, dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Load and transform the immutable inputs shared by all result files."""
    motion = load_canonical_motion(paths["video_dir"] / "motion" / "result.pt")
    camera = load_camera_meta(paths["video_dir"])
    T_c2w = np.asarray(camera["extrinsics"]["T_c2w"], dtype=np.float32).reshape(4, 4)
    smpl_incam = _extract_smpl(
        derive_smpl_params_incam(
            motion,
            T_c2w=T_c2w,
            smplx_model_path=paths["smplx_model_path"],
        )
    )
    smpl_global = _extract_smpl(motion["smpl_params_global"])
    return camera, smpl_incam, smpl_global


def _joint_export_clamp_threshold(joint_type: str) -> float:
    if joint_type == "hinge":
        return float(_RECON_EXPORT_REVOLUTE_CLAMP_TOLERANCE_RAD)
    if joint_type == "slider":
        return float(_RECON_EXPORT_PRISMATIC_CLAMP_TOLERANCE_M)
    raise RuntimeError(f"Unsupported joint_type for result export clamp: {joint_type!r}")


def _clamp_object_joint_values_for_export(
    joint_values: np.ndarray,
    *,
    joint_infos: list[dict],
    joint_limits: list,
) -> tuple[np.ndarray, list[dict[str, object]]]:
    values = np.asarray(joint_values, dtype=np.float32)
    if values.ndim != 2:
        raise RuntimeError(f"object.joint_values must have shape (T,J), got {values.shape}")
    if len(joint_infos) != len(joint_limits):
        raise RuntimeError(
            "joint_infos and joint_limits length mismatch: "
            f"{len(joint_infos)} != {len(joint_limits)}"
        )

    num_hinge = sum(1 for info in joint_infos if str(info["joint_type"]) == "hinge")
    num_slider = sum(1 for info in joint_infos if str(info["joint_type"]) == "slider")
    expected_dim = int(num_hinge + num_slider)
    if values.shape[1] < expected_dim:
        raise RuntimeError(
            f"object.joint_values has {values.shape[1]} columns but asset exposes {expected_dim} movable joints"
        )

    saved = values.copy()
    reports: list[dict[str, object]] = []
    hinge_idx = 0
    slider_idx = 0
    for joint_info, bounds in zip(joint_infos, joint_limits):
        joint_type = str(joint_info["joint_type"])
        if joint_type == "hinge":
            column = hinge_idx
            hinge_idx += 1
        elif joint_type == "slider":
            column = num_hinge + slider_idx
            slider_idx += 1
        else:
            continue
        if bounds is None:
            continue

        lower, upper = float(bounds[0]), float(bounds[1])
        if lower > upper:
            raise RuntimeError(
                f"Invalid joint limit for {joint_info['joint_name']}: lower={lower}, upper={upper}"
            )
        raw = saved[:, column].astype(np.float64, copy=False)
        clipped = np.clip(raw, lower, upper)
        delta = np.abs(clipped - raw)
        max_abs_delta = float(np.max(delta)) if delta.size > 0 else 0.0
        threshold = _joint_export_clamp_threshold(joint_type)
        num_clamped = int(np.count_nonzero(delta > 0.0))
        report = {
            "joint_name": str(joint_info["joint_name"]),
            "link_name": str(joint_info["link_name"]),
            "joint_type": "revolute" if joint_type == "hinge" else "prismatic",
            "lower": lower,
            "upper": upper,
            "raw_min": float(np.min(raw)) if raw.size > 0 else 0.0,
            "raw_max": float(np.max(raw)) if raw.size > 0 else 0.0,
            "saved_min": float(np.min(clipped)) if clipped.size > 0 else 0.0,
            "saved_max": float(np.max(clipped)) if clipped.size > 0 else 0.0,
            "max_abs_delta": max_abs_delta,
            "num_clamped_values": num_clamped,
            "threshold": threshold,
        }
        if max_abs_delta > threshold:
            print(
                "[Optimization] object.joint_values export clamp exceeded tolerance; "
                f"joint={joint_info['joint_name']}, type={joint_type}, "
                f"limit=[{lower}, {upper}], raw_range=[{report['raw_min']}, {report['raw_max']}], "
                f"max_abs_delta={max_abs_delta}, threshold={threshold}"
            )
        saved[:, column] = clipped.astype(np.float32, copy=False)
        reports.append(report)

    return saved.astype(np.float32, copy=False), reports


def _result_joint_metadata(joint_infos: list[dict]) -> tuple[list[str], list[str]]:
    """Return the names and types in result.pt's hinge-then-slider column order."""

    names: list[str] = []
    types: list[str] = []
    for source_type, result_type in (("hinge", "revolute"), ("slider", "prismatic")):
        for joint_info in joint_infos:
            if str(joint_info["joint_type"]) == source_type:
                names.append(str(joint_info["joint_name"]))
                types.append("continuous" if source_type == "hinge" and joint_info["no_limit"] else result_type)
    if len(names) != len(set(names)):
        raise RuntimeError(f"Reconstruction joint names must be unique: {names}")
    return names, types


def _to_numpy_float32(value) -> np.ndarray:
    """Convert torch/numpy values into float32 numpy arrays for result serialization."""
    if isinstance(value, np.ndarray):
        return value.astype(np.float32, copy=False)
    if torch.is_tensor(value):
        return value.detach().cpu().numpy().astype(np.float32, copy=False)
    return np.asarray(value, dtype=np.float32)


def _to_result_tensor(value) -> torch.Tensor:
    """Convert numpy/scalar values into CPU float tensors for result.pt."""
    if torch.is_tensor(value):
        return value.detach().cpu().float()
    return torch.from_numpy(np.asarray(value, dtype=np.float32))


def _extract_smpl(
    smpl: Mapping[str, object],
) -> dict[str, np.ndarray]:
    """Extract the required SMPL-X parameters stored in the reconstruction result."""
    return {
        key: _to_numpy_float32(smpl[key])
        for key in (
            "betas",
            "body_pose",
            "left_hand_pose",
            "right_hand_pose",
            "global_orient",
            "transl",
        )
    }


def _load_object_resume_state(
    result: Mapping[str, object],
    *,
    result_path: Path,
    init_state: ObjectState,
    num_frames: int,
    pose_mode: str,
    device: torch.device,
    joint_parameterization_cfg,
    joint_infos: list[dict],
) -> tuple[ObjectState, torch.Tensor, JointTimeMLP | None]:
    object_block = result["object"]
    object_pose_world = np.asarray(object_block["pose"], dtype=np.float32)
    object_joint_values = np.asarray(object_block["joint_values"], dtype=np.float32)
    result_names = list(object_block["joint_names"])
    expected_names, _ = _result_joint_metadata(joint_infos)
    if len(result_names) != len(set(result_names)) or set(result_names) != set(expected_names):
        raise RuntimeError(f"Resume joint names do not match the current asset: {result_path}")
    if str(joint_parameterization_cfg.mode) == "mlp" and result_names != expected_names:
        raise RuntimeError(f"Cannot reorder an MLP joint state when resuming: {result_path}")
    object_scale_arr = np.asarray(object_block["scale"], dtype=np.float32)
    object_scale = object_scale_arr.reshape(()) if object_scale_arr.size == 1 else object_scale_arr.reshape(-1)
    losses = torch.as_tensor(np.asarray(result["losses"], dtype=np.float32), dtype=torch.float32, device=device)

    if object_pose_world.ndim != 3 or object_pose_world.shape[1:] != (4, 4):
        raise RuntimeError(f"Unexpected result pose shape in {result_path}: {object_pose_world.shape}")
    if object_pose_world.shape[0] != num_frames:
        raise RuntimeError(
            f"Unexpected result pose frames in {result_path}: {object_pose_world.shape[0]}, expected {num_frames}"
        )
    if object_joint_values.ndim != 2 or object_joint_values.shape[0] != num_frames:
        raise RuntimeError(
            f"Unexpected result joint shape in {result_path}: {object_joint_values.shape}, expected ({num_frames}, J)"
        )
    if object_joint_values.shape[1] != len(result_names):
        raise RuntimeError(f"Resume joint values and names differ: {result_path}")
    object_joint_values = object_joint_values[:, [result_names.index(name) for name in expected_names]]

    num_hinge = int(init_state.hinge.shape[-1]) if init_state.hinge.ndim > 1 else int(init_state.hinge.numel())
    num_slider = int(init_state.slider.shape[-1]) if init_state.slider.ndim > 1 else int(init_state.slider.numel())
    expected_joint_dim = num_hinge + num_slider
    if object_joint_values.shape[1] != expected_joint_dim:
        raise RuntimeError(
            f"Unexpected result joint dim in {result_path}: {object_joint_values.shape[1]}, "
            f"expected {expected_joint_dim}"
        )

    if pose_mode == "fixed":
        rotation = rotation_matrix_to_axis_angle(object_pose_world[0, :3, :3].astype(np.float32))
        translation = object_pose_world[0, :3, 3].astype(np.float32)
    elif pose_mode == "free":
        rotation = np.stack(
            [
                rotation_matrix_to_axis_angle(object_pose_world[frame_idx, :3, :3].astype(np.float32))
                for frame_idx in range(num_frames)
            ],
            axis=0,
        ).astype(np.float32)
        translation = object_pose_world[:, :3, 3].astype(np.float32)
    else:
        raise RuntimeError(f"Unsupported object.rigid_pose_mode={pose_mode!r}")

    state = make_object_state(
        rotation=rotation,
        translation=translation,
        hinge=(
            object_joint_values[:, :num_hinge]
            if num_hinge > 0
            else np.zeros((num_frames, 0), dtype=np.float32)
        ),
        slider=(
            object_joint_values[:, num_hinge : num_hinge + num_slider]
            if num_slider > 0
            else np.zeros((num_frames, 0), dtype=np.float32)
        ),
        scale=object_scale,
        device=device,
    )
    joint_time_model = None
    joint_mode = str(joint_parameterization_cfg.mode)
    if joint_mode == "mlp":
        state_dict_cpu = object_block["joint_time_mlp_state"]
        mlp_cfg = joint_parameterization_cfg.mlp
        if bool(mlp_cfg.constrain_to_joint_limits):
            hinge_limits = torch.stack(
                [
                    state_dict_cpu["hinge_limit_lower"].to(device=device, dtype=torch.float32),
                    state_dict_cpu["hinge_limit_upper"].to(device=device, dtype=torch.float32),
                ],
                dim=1,
            )
            slider_limits = torch.stack(
                [
                    state_dict_cpu["slider_limit_lower"].to(device=device, dtype=torch.float32),
                    state_dict_cpu["slider_limit_upper"].to(device=device, dtype=torch.float32),
                ],
                dim=1,
            )
        else:
            hinge_limits = None
            slider_limits = None
        joint_time_model = JointTimeMLP(
            base_state=state,
            cfg=mlp_cfg,
            hinge_limits=hinge_limits,
            slider_limits=slider_limits,
        ).to(device=device)
        joint_time_model.load_state_dict(
            {
                name: tensor.to(device=device, dtype=torch.float32)
                for name, tensor in state_dict_cpu.items()
            },
            strict=True,
        )
        joint_time_model.train()
    elif joint_mode != "direct":
        raise RuntimeError(f"Unsupported joint parameterization mode: {joint_mode!r}")
    return state, losses, joint_time_model


def _load_contact_reference_window(result: Mapping[str, object]) -> dict[str, object] | None:
    if "hoi_align" not in result or "contact_reference_window" not in result["hoi_align"]:
        return None
    window = result["hoi_align"]["contact_reference_window"]
    return window


def load_optimization_resume(
    result_path: Path,
    *,
    init_state: ObjectState,
    num_frames: int,
    pose_mode: str,
    device: torch.device,
    joint_parameterization_cfg,
    joint_infos: list[dict],
) -> tuple[ObjectState, torch.Tensor, JointTimeMLP | None, dict[str, object] | None]:
    """Load the object state and HOI resume metadata from one result.pt read."""
    result_path = Path(result_path).expanduser().resolve()
    result = torch.load(str(result_path), map_location="cpu", weights_only=False)
    state, losses, joint_time_model = _load_object_resume_state(
        result,
        result_path=result_path,
        init_state=init_state,
        num_frames=num_frames,
        pose_mode=pose_mode,
        device=device,
        joint_parameterization_cfg=joint_parameterization_cfg,
        joint_infos=joint_infos,
    )
    return state, losses, joint_time_model, _load_contact_reference_window(result)


def load_human_refine_state(
    result_path: Path,
    *,
    num_frames: int,
    root_translation_mode: str,
    device: torch.device,
) -> HumanState:
    """Load the saved absolute SMPL-X refinement used by a resumed HOI stage."""
    result_path = Path(result_path).expanduser().resolve()
    result = torch.load(str(result_path), map_location="cpu", weights_only=False)
    block = result["human_refine"]

    return HumanState(
        global_orient=torch.as_tensor(block["global_orient"], dtype=torch.float32, device=device),
        transl=torch.as_tensor(block["transl"], dtype=torch.float32, device=device),
        shared_transl_residual=torch.as_tensor(
            block["shared_transl_residual"], dtype=torch.float32, device=device
        ),
        root_translation_axes=torch.as_tensor(
            block["root_translation_axes"], dtype=torch.float32, device=device
        ),
        body_pose=torch.as_tensor(block["body_pose"], dtype=torch.float32, device=device),
        left_hand_pose=torch.as_tensor(block["left_hand_pose"], dtype=torch.float32, device=device),
        right_hand_pose=torch.as_tensor(block["right_hand_pose"], dtype=torch.float32, device=device),
    ).with_root_modes(
        num_frames=num_frames,
        root_translation_mode=root_translation_mode,
        root_orientation_mode="fixed",
        device=device,
    )


def write_result_pt(
    out_path: Path,
    paths: dict,
    cfg,
    sequence: dict,
    object_ctx: dict,
    state: ObjectState,
    *,
    camera: Mapping[str, object],
    smpl_incam_base: Mapping[str, np.ndarray],
    smpl_global_base: Mapping[str, np.ndarray],
    losses: torch.Tensor | None = None,
    stage_name: str = "final",
    joint_time_model=None,
    human_params_override: Mapping[str, object] | None = None,
    human_refine_state: HumanState | None = None,
    contact_reference_window: dict[str, object] | None = None,
) -> Path:
    """Write the reconstruction result consumed by downstream world rendering."""
    state = enforce_rigid_pose_mode(state, pose_mode=str(cfg.object.rigid_pose_mode))
    K0 = np.asarray(camera["intrinsics"]["K_fullimg"], dtype=np.float32)
    if K0.shape != (3, 3):
        raise RuntimeError(f"camera/meta.json intrinsics.K_fullimg must be fixed (3,3), got {K0.shape}")
    T_c2w = np.asarray(camera["extrinsics"]["T_c2w"], dtype=np.float32).reshape(4, 4)
    T_w2c = np.asarray(camera["extrinsics"]["T_w2c"], dtype=np.float32).reshape(4, 4)
    smpl_incam = smpl_incam_base
    smpl_global = smpl_global_base
    camera_height = int(camera["image_height"])
    camera_width = int(camera["image_width"])
    if camera_width <= 0 or camera_height <= 0:
        raise RuntimeError(f"Invalid camera image size in camera/meta.json: {(camera_width, camera_height)}")

    num_frames = int(sequence["num_frames"])
    if human_params_override is not None:
        refined_smpl = _extract_smpl(human_params_override)
        smpl_incam = {
            **smpl_incam,
            "betas": refined_smpl["betas"],
            "body_pose": refined_smpl["body_pose"],
            "left_hand_pose": refined_smpl["left_hand_pose"],
            "right_hand_pose": refined_smpl["right_hand_pose"],
        }
        smpl_global = {
            **smpl_global,
            "global_orient": refined_smpl["global_orient"],
            "transl": refined_smpl["transl"],
        }
    K_result = np.repeat(K0.reshape(1, 3, 3), num_frames, axis=0)
    output_state = expand_state_for_output(state, num_frames=num_frames)
    object_pose_world = build_pose_matrices(
        output_state["rotations"].detach().cpu().numpy().astype(np.float64, copy=False),
        output_state["translations"].detach().cpu().numpy().astype(np.float64, copy=False),
    ).astype(np.float32)
    object_joint_values = np.concatenate(
        [
            output_state["hinge_values"].detach().cpu().numpy().astype(np.float64, copy=False),
            output_state["slider_values"].detach().cpu().numpy().astype(np.float64, copy=False),
        ],
        axis=1,
    ).astype(np.float32)
    object_joint_values, object_joint_clamp_report = _clamp_object_joint_values_for_export(
        object_joint_values,
        joint_infos=object_ctx["joint_infos"],
        joint_limits=object_ctx["joint_limits"],
    )
    object_joint_names, object_joint_types = _result_joint_metadata(object_ctx["joint_infos"])
    if object_joint_values.shape[1] != len(object_joint_names):
        raise RuntimeError("result.pt joint metadata does not match object.joint_values")
    object_scale = output_state["object_scale"].detach().cpu().numpy().astype(np.float32, copy=False)
    # object.pose stores object-to-world transforms (T,4,4); joint_values stores hinge then slider columns.
    result = {
        "stage": {
            "name": str(stage_name),
        },
        "camera": {
            "K": _to_result_tensor(K_result),
            "height": int(camera_height),
            "width": int(camera_width),
        },
        "world": {
            "frame": "z_up",
            "ground_offset": float(sequence["world"]["ground_offset"]),
            "human_support_surface_z": float(
                sequence["world"]["human_support_surface_z"]
            ),
            "floor_supported": sequence["world"]["floor_supported"],
            "support": {
                "geometry_type": sequence["world"]["support"]["geometry_type"],
                "plane_source": sequence["world"]["support"]["plane_source"],
                "plane_offset": sequence["world"]["support"]["plane_offset"],
            },
            "T_c2w": _to_result_tensor(T_c2w),
            "T_w2c": _to_result_tensor(T_w2c),
        },
        "object": {
            "pose": _to_result_tensor(object_pose_world),
            "joint_values": _to_result_tensor(object_joint_values),
            "joint_names": object_joint_names,
            "joint_types": object_joint_types,
            "scale": _to_result_tensor(object_scale),
            "rigid_pose_mode": str(paths["pose_mode"]),
        },
        "human": {
            # Human root is stored in world coordinates; body/hand pose tensors keep the preprocess SMPL layout.
            "betas": _to_result_tensor(smpl_incam["betas"]),
            "body_pose": _to_result_tensor(smpl_incam["body_pose"]),
            "left_hand_pose": _to_result_tensor(smpl_incam["left_hand_pose"]),
            "right_hand_pose": _to_result_tensor(smpl_incam["right_hand_pose"]),
            "root_orient": _to_result_tensor(smpl_global["global_orient"]),
            "root_transl": _to_result_tensor(smpl_global["transl"]),
        },
        "meta": {
            "fps": float(sequence["fps"]),
            "object_source_type": paths["object_source_type"],
            "object_joint_qpos_convention": "source_urdf" if str(paths["object_source_type"]).strip().lower() == "partnet" else "source_asset",
            "object_joint_clamp_report": object_joint_clamp_report,
        },
    }
    if joint_time_model is not None:
        result["object"]["joint_time_mlp_state"] = {
            name: tensor.detach().cpu()
            for name, tensor in joint_time_model.state_dict().items()
        }
    if human_refine_state is not None:
        human_refine_output = expand_human_state_for_output(human_refine_state, num_frames=num_frames)
        result["human_refine"] = {
            "global_orient": _to_result_tensor(human_refine_output.global_orient),
            "transl": _to_result_tensor(human_refine_output.transl),
            "shared_transl_residual": _to_result_tensor(human_refine_output.shared_transl_residual),
            "root_translation_axes": _to_result_tensor(human_refine_output.root_translation_axes),
            "body_pose": _to_result_tensor(human_refine_output.body_pose),
            "left_hand_pose": _to_result_tensor(human_refine_output.left_hand_pose),
            "right_hand_pose": _to_result_tensor(human_refine_output.right_hand_pose),
        }
    if contact_reference_window is not None:
        result["hoi_align"] = {
            "contact_reference_window": contact_reference_window
        }
    if losses is not None:
        result["losses"] = losses.detach().cpu().float()
    out_path = Path(out_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = out_path.with_name(f".{out_path.name}.tmp")
    try:
        torch.save(result, temp_path)
        temp_path.replace(out_path)
    finally:
        temp_path.unlink(missing_ok=True)
    return out_path
