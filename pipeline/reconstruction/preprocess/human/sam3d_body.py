#!/usr/bin/env python3
"""Estimate floor-aligned, world-frame human motion with SAM3D-Body."""

from __future__ import annotations

import json
import hashlib
import sys
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any

import os
import cv2
import numpy as np
import roma
import torch
import torch.nn.functional as F

from pipeline.reconstruction.preprocess.camera.io import load_camera_meta


PROJECT_ROOT = Path(__file__).resolve().parents[4]
SAM_REPO = PROJECT_ROOT / "submodules" / "sam-3d-body"
MHR_REPO = PROJECT_ROOT / "submodules" / "MHR"

# MHR camera-space outputs flip Y/Z relative to the floor-up world frame used by reconstruction.
MHR_AXIS_FLIP = np.array([1.0, -1.0, -1.0], dtype=np.float32)

# Heel joints in the 70-keypoint MHR layout, used to put the person on the fitted floor.
HEEL_IDXS = (17, 20)

# Joints in MHR's native 127-joint skeleton returned as pred_joint_coords.
MHR_ROOT_JOINT_IDX = 1
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}

# MHR joint smoothness weight semantics.
MHR_JOINT_W_DEFAULT = 0.1
MHR_JOINT_W_IGNORE_ROOT = 0.0
MHR_JOINT_W_STRONG_ANCHOR = 0.8
MHR_JOINT_W_LIMB_DETAIL = 0.6
MHR_JOINT_W_HAND_FOOT_DETAIL = 0.5
MHR_JOINT_W_FOOT_CONTACT = 1.0
MHR_JOINT_WEIGHT_GROUPS = (
    (MHR_JOINT_W_IGNORE_ROOT, (0, 1, 2, 3, 4)),
    (MHR_JOINT_W_STRONG_ANCHOR, (5, 6, 69)),
    (MHR_JOINT_W_LIMB_DETAIL, (7, 8, 11, 12)),
    (MHR_JOINT_W_HAND_FOOT_DETAIL, (13, 14, 41, 62)),
    (MHR_JOINT_W_FOOT_CONTACT, (9, 10)),
)

# World-frame smoothing weights for post-optimization.  The human floor height
# is established only after world reconstruction from visible sole support, so
# this optimizer must not assume a floor at world z=0.
_OPTIMIZE_HPARAMS = {
    "lambda_latent": 5.0, "lambda_v": 2.0, "lambda_a": 14.0, "lambda_w": 2.0,
    "lambda_alpha": 10.0, "lambda_phy": 2.0, "sigma_h": 0.07, "w_cam": 0.4,
    "w_hand": 1.0, "max_cam_dev": 0.08, "lr": 1.2e-3, "n_iter": 1000,
    "min_iter": 240, "stop_patience": 80, "stop_rel_improve": 5e-4,
    "optimize_global": True, "optimize_body": True, "optimize_cam": True,
    "optimize_hand": True, "contact": False,
    "lambda_j2d": 0.03, "huber_delta_j2d": 20.0,
    "sigma_j2d": 1.5, "sigma_j2d_hand": 3.0,
}

# WHAM-style mesh landmarks: left/right heel and big toe.  These are physical
# sole representatives, unlike the ankle/foot skeleton joints.
_SMPLX_SOLE_VERTEX_IDS = np.array((8846, 5770, 8635, 8463), dtype=np.int64)


def _validate_world_finalize_mode(sam3d_cfg: Any) -> str:
    mode = str(sam3d_cfg["world_finalize_mode"]).strip().lower()
    if mode not in {"optimize", "light_smooth"}:
        raise RuntimeError(
            "preprocess.motion.sam3d_body.world_finalize_mode must be one of "
            "['optimize','light_smooth'], got: "
            f"{mode!r}"
        )
    return mode


def _light_smooth_value(sam3d_cfg: Any, key: str) -> Any:
    return sam3d_cfg["light_smooth"][key]


def _smooth_tensor_sequence(values: torch.Tensor, *, blend: float, passes: int) -> torch.Tensor:
    blend = float(np.clip(blend, 0.0, 1.0))
    passes = max(int(passes), 0)
    if passes == 0 or blend <= 0.0 or int(values.shape[0]) <= 1:
        return values.detach().clone()

    smoothed = values.detach().clone()
    for _ in range(passes):
        prev = smoothed
        target = prev.clone()
        if int(prev.shape[0]) > 2:
            target[1:-1] = 0.25 * prev[:-2] + 0.5 * prev[1:-1] + 0.25 * prev[2:]
        target[0] = 0.75 * prev[0] + 0.25 * prev[1]
        target[-1] = 0.75 * prev[-1] + 0.25 * prev[-2]
        smoothed = prev + blend * (target - prev)
    return smoothed


def _smooth_rotvec_sequence(rotvec: torch.Tensor, *, blend: float, passes: int) -> torch.Tensor:
    blend = float(np.clip(blend, 0.0, 1.0))
    passes = max(int(passes), 0)
    if passes == 0 or blend <= 0.0 or int(rotvec.shape[0]) <= 1:
        return rotvec.detach().clone()
    if int(rotvec.shape[-1]) != 3:
        raise RuntimeError(f"rotvec smoothing expects last dim 3, got shape={tuple(rotvec.shape)}")

    original_shape = tuple(rotvec.shape)
    original_dtype = rotvec.dtype
    flat = rotvec.detach().clone().to(dtype=torch.float32).reshape(int(rotvec.shape[0]), -1, 3)
    quats = roma.rotvec_to_unitquat(flat)
    half = torch.tensor(0.5, dtype=torch.float32, device=quats.device)
    blend_t = torch.tensor(blend, dtype=torch.float32, device=quats.device)
    endpoint_t = torch.tensor(0.25 * blend, dtype=torch.float32, device=quats.device)

    for _ in range(passes):
        prev = quats
        target = prev.clone()
        if int(prev.shape[0]) > 2:
            target[1:-1] = roma.unitquat_slerp(prev[:-2], prev[2:], half)
        target[0] = roma.unitquat_slerp(prev[0:1], prev[1:2], endpoint_t)[0]
        target[-1] = roma.unitquat_slerp(prev[-1:], prev[-2:-1], endpoint_t)[0]
        quats = roma.unitquat_slerp(prev, target, blend_t)
    return roma.unitquat_to_rotvec(quats).reshape(original_shape).to(dtype=original_dtype)


def _smooth_smplx_rotvec_param(value: torch.Tensor, *, blend: float, passes: int) -> torch.Tensor:
    value = value.detach().clone()
    if value.numel() == 0:
        return value
    if int(value.shape[-1]) == 3:
        return _smooth_rotvec_sequence(value, blend=blend, passes=passes)
    if int(value.shape[-1]) % 3 != 0:
        raise RuntimeError(f"SMPL-X rotvec param dim must be divisible by 3, got shape={tuple(value.shape)}")
    return _smooth_rotvec_sequence(value.reshape(int(value.shape[0]), -1, 3), blend=blend, passes=passes).reshape_as(value)


def _resample_smplx_params(params, source_time, target_time):
    from scipy.spatial.transform import Rotation, Slerp

    rotation_keys = {
        "global_orient", "body_pose", "left_hand_pose", "right_hand_pose",
        "jaw_pose", "leye_pose", "reye_pose",
    }
    result = {}
    for key, value in params.items():
        array = value.detach().cpu().numpy()
        flat = array.reshape(len(source_time), -1)
        if key in rotation_keys:
            rotvec = flat.reshape(len(source_time), -1, 3)
            resampled = np.stack([
                Slerp(source_time, Rotation.from_rotvec(rotvec[:, joint]))(target_time).as_rotvec()
                for joint in range(rotvec.shape[1])
            ], axis=1).reshape(len(target_time), -1)
        else:
            resampled = np.stack([
                np.interp(target_time, source_time, flat[:, column])
                for column in range(flat.shape[1])
            ], axis=1)
        result[key] = torch.as_tensor(
            resampled.reshape((len(target_time), *array.shape[1:])), dtype=value.dtype
        )
    return result


def _light_smooth_smplx_params(
    smpl_params_global: dict[str, torch.Tensor],
    sam3d_cfg: Any,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Smooth final SMPL-X parameters after the MHR->SMPL-X conversion.

    This is intentionally separate from the optimize branch.  The light-smooth
    branch keeps pre-world MHR geometry untouched, converts it to SMPL-X, then
    applies a local temporal filter to the actual result.pt parameters.
    """
    passes = max(int(_light_smooth_value(sam3d_cfg, "passes")), 0)
    rot_blend = float(_light_smooth_value(sam3d_cfg, "rotation_blend"))
    trans_blend = float(_light_smooth_value(sam3d_cfg, "translation_blend"))
    pose_blend = float(_light_smooth_value(sam3d_cfg, "pose_blend"))
    hand_blend = float(_light_smooth_value(sam3d_cfg, "hand_blend"))
    face_blend = float(_light_smooth_value(sam3d_cfg, "face_blend"))
    expr_blend = float(_light_smooth_value(sam3d_cfg, "expression_blend"))
    betas_mode = str(_light_smooth_value(sam3d_cfg, "betas_mode")).strip().lower()

    smoothed: dict[str, torch.Tensor] = {}
    for key, value in smpl_params_global.items():
        tensor = value.detach().cpu().to(dtype=torch.float32)
        if key == "global_orient":
            smoothed[key] = _smooth_smplx_rotvec_param(tensor, blend=rot_blend, passes=passes)
        elif key == "body_pose":
            smoothed[key] = _smooth_smplx_rotvec_param(tensor, blend=pose_blend, passes=passes)
        elif key in {"left_hand_pose", "right_hand_pose"}:
            smoothed[key] = _smooth_smplx_rotvec_param(tensor, blend=hand_blend, passes=passes)
        elif key in {"jaw_pose", "leye_pose", "reye_pose"}:
            smoothed[key] = _smooth_smplx_rotvec_param(tensor, blend=face_blend, passes=passes)
        elif key == "transl":
            smoothed[key] = _smooth_tensor_sequence(tensor, blend=trans_blend, passes=passes)
        elif key == "expression":
            smoothed[key] = _smooth_tensor_sequence(tensor, blend=expr_blend, passes=passes)
        elif key == "betas":
            if betas_mode == "mean":
                smoothed[key] = tensor.mean(dim=0, keepdim=True).expand_as(tensor).clone()
            elif betas_mode in {"keep", "none"}:
                smoothed[key] = tensor.clone()
            else:
                raise RuntimeError(f"Unsupported light_smooth.betas_mode={betas_mode!r}")
        else:
            smoothed[key] = tensor.clone()

    summary = {
        "mode": "light_smooth",
        "space": "smplx_post",
        "passes": passes,
        "rotation_blend": rot_blend,
        "translation_blend": trans_blend,
        "pose_blend": pose_blend,
        "hand_blend": hand_blend,
        "face_blend": face_blend,
        "expression_blend": expr_blend,
        "betas_mode": betas_mode,
    }
    return smoothed, summary


def _apply_world_optimize_overrides(hp: dict[str, Any], sam3d_cfg: Any) -> None:
    if "world_optimize" not in sam3d_cfg:
        return
    opt_cfg = sam3d_cfg["world_optimize"]
    updated: dict[str, Any] = {}
    for key in hp.keys():
        if key in opt_cfg:
            hp[key] = opt_cfg[key]
            updated[key] = opt_cfg[key]
    if updated:
        print(f"[sam3d_body] world optimization overrides: {updated}", flush=True)


def _install_sam_repo_paths() -> None:
    """Expose the local SAM3D-Body checkout without requiring package installation."""
    for p in (SAM_REPO,):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))


def _install_mhr_repo_paths() -> None:
    for p in (MHR_REPO, MHR_REPO / "tools"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))


def _incam_result_path(video_dir: Path) -> Path:
    return Path(video_dir).resolve() / "motion" / "incam_result.pt"


def _load_mhr_faces() -> np.ndarray:
    _install_mhr_repo_paths()
    import trimesh
    from mhr_smpl_conversion.file_assets import MHR_FACE_MASK_FILE

    mesh = trimesh.load(MHR_FACE_MASK_FILE, process=False)
    if not hasattr(mesh, "faces"):
        raise RuntimeError(f"Expected MHR topology faces at {MHR_FACE_MASK_FILE}")
    return np.asarray(mesh.faces, dtype=np.int64)


def _list_images(folder: Path) -> list[Path]:
    """Load the ordered frame or mask sequence for one preprocess clip."""
    if not folder.is_dir():
        raise FileNotFoundError(f"Expected image directory: {folder}")
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def _force_mhr_head_f32(head: Any) -> Any:
    """Ensure MHR head and its body model are fully float32 before gradient optimization."""
    if hasattr(head, "float"):
        head = head.float()
    if hasattr(head, "mhr"):
        if hasattr(head.mhr, "float"):
            head.mhr = head.mhr.float()
        elif hasattr(head.mhr, "to"):
            head.mhr = head.mhr.to(dtype=torch.float32)
    return head


def _tensor_to_f32(tensor: torch.Tensor, *, device: torch.device | None = None) -> torch.Tensor:
    if not torch.is_floating_point(tensor):
        return tensor.to(device=device) if device is not None else tensor
    out = tensor.to(device=device or tensor.device, dtype=torch.float32)
    if bool(getattr(out, "is_sparse", False)):
        out = out.coalesce()
    return out


def _force_mapping_tensors_f32(mapping: dict[str, Any], *, device: torch.device) -> dict[str, Any]:
    out = {}
    for key, value in mapping.items():
        if isinstance(value, torch.Tensor):
            out[key] = _tensor_to_f32(value, device=device)
        else:
            out[key] = value
    return out


@contextmanager
def _fp32_math_context(device: torch.device):
    prev_default_dtype = torch.get_default_dtype()
    prev_autocast = torch.is_autocast_enabled(device.type) if device.type in {"cuda", "cpu"} else False
    torch.set_default_dtype(torch.float32)
    if device.type in {"cuda", "cpu"}:
        torch.set_autocast_enabled(device.type, False)
    try:
        with torch.amp.autocast(device.type, enabled=False):
            yield
    finally:
        if device.type in {"cuda", "cpu"}:
            torch.set_autocast_enabled(device.type, prev_autocast)
        torch.set_default_dtype(prev_default_dtype)


def _mhr_keypoints_from_vertices_and_joints(
    head: Any,
    verts: torch.Tensor,
    joint_coords: torch.Tensor,
) -> torch.Tensor:
    """Compute MHR keypoints in fp32 so sparse matmul backward never runs in Half."""
    verts = _tensor_to_f32(verts)
    joint_coords = _tensor_to_f32(joint_coords, device=verts.device)
    keypoint_mapping = _tensor_to_f32(head.keypoint_mapping, device=verts.device)
    model_vert_joints = torch.cat([verts, joint_coords], dim=1)
    model_keypoints = (
        keypoint_mapping
        @ model_vert_joints.permute(1, 0, 2).flatten(1, 2)
    ).reshape(-1, model_vert_joints.shape[0], 3).permute(1, 0, 2)
    if bool(getattr(head, "enable_hand_model", False)):
        model_keypoints = model_keypoints.clone()
        model_keypoints[:, :21] = 0
        model_keypoints[:, 42:] = 0
    return model_keypoints.to(dtype=torch.float32)


def _read_mask(path: Path) -> np.ndarray:
    """Read a binary mask used for SAM3D boxes or floor fitting."""
    m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise FileNotFoundError(f"Failed to read mask: {path}")
    return ((m > 127).astype(np.uint8) * 255)


def _mask_bbox(mask: np.ndarray, path: Path) -> np.ndarray:
    """Convert the human mask to the bbox expected by SAM3D-Body."""
    coords = cv2.findNonZero(mask)
    if coords is None:
        raise RuntimeError(f"Empty human mask: {path}")
    x, y, w, h = cv2.boundingRect(coords)
    return np.array([x, y, x + w, y + h], dtype=np.float32)


def _flip_mhr(points):
    """Convert MHR Y/Z-flipped coordinates to the reconstruction convention."""
    if torch.is_tensor(points):
        out = points.clone()
        out[..., 1] *= -1.0
        out[..., 2] *= -1.0
        return out
    out = np.asarray(points, dtype=np.float32).copy()
    out[..., 1] *= -1.0
    out[..., 2] *= -1.0
    return out


def _xform_torch(points: torch.Tensor, T: torch.Tensor) -> torch.Tensor:
    """Apply a 4x4 transform to 3D points while preserving tensor device and dtype."""
    T = T.reshape(4, 4).to(device=points.device, dtype=points.dtype)
    return points @ T[:3, :3].transpose(0, 1) + T[:3, 3]


def _build_estimator(config) -> Any:
    """Load the upstream SAM 3D Body model with the supplied person masks."""
    _install_sam_repo_paths()
    from sam_3d_body import SAM3DBodyEstimator
    from sam_3d_body.build_models import SAM3DBody, load_state_dict, get_config

    device = torch.device("cuda")
    checkpoint_path = PROJECT_ROOT / config["checkpoint"]
    mhr_path = PROJECT_ROOT / config["mhr_model"]
    model_cfg_path = checkpoint_path.parent / "model_config.yaml"
    for path in (checkpoint_path, mhr_path, model_cfg_path):
        if not path.is_file():
            raise FileNotFoundError(f"SAM 3D Body asset missing: {path}")
    model_cfg = get_config(str(model_cfg_path))
    model_cfg.defrost()
    model_cfg.MODEL.MHR_HEAD.MHR_MODEL_PATH = str(mhr_path)
    if getattr(model_cfg, "TRAIN", None) is not None:
        model_cfg.TRAIN.USE_FP16 = False
    model_cfg.freeze()

    model = SAM3DBody(model_cfg)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state_dict = checkpoint["state_dict"] if "state_dict" in checkpoint else checkpoint
    load_state_dict(model, state_dict, strict=False)
    model = model.to(device)
    model.eval()

    estimator = SAM3DBodyEstimator(model, model_cfg, human_detector=None, human_segmentor=None, fov_estimator=None)
    estimator.model = estimator.model.float()
    if hasattr(estimator.model, "backbone_dtype"):
        estimator.model.backbone_dtype = torch.float32
    return estimator


def _collect_one_frame(o: dict[str, Any]) -> dict[str, np.ndarray]:
    """Keep the SAM3D/MHR fields needed for world fitting and SMPL-X export."""
    rec = {
        "global_rot": o["global_rot"], "body_pose": o["body_pose_params"], "hand_pose": o["hand_pose_params"],
        "shape": o["shape_params"], "scale": o["scale_params"], "face": o["expr_params"],
        "pred_cam_t": o["pred_cam_t"], "pred_vertices": o["pred_vertices"],
        "mhr_model_params": o["mhr_model_params"], "pred_keypoints_3d": o["pred_keypoints_3d"],
        "pred_keypoints_2d": o["pred_keypoints_2d"], "pred_joint_coords": o["pred_joint_coords"],
        "pred_global_rots": o["pred_global_rots"], "pred_pose_raw": o["pred_pose_raw"], "bbox": o["bbox"],
        "lhand_bbox": o.get("lhand_bbox", np.zeros(4, dtype=np.float32)),
        "rhand_bbox": o.get("rhand_bbox", np.zeros(4, dtype=np.float32)),
    }
    return {k: np.asarray(v, dtype=np.float32) for k, v in rec.items()}


def _stack_records(records: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """Stack per-frame SAM3D outputs into time-major arrays."""
    out: dict[str, np.ndarray] = {}
    for key in records[0]:
        vals = [np.asarray(r[key]) for r in records if key in r]
        if len(vals) == len(records):
            out[key] = np.stack(vals, axis=0).astype(np.float32, copy=False)
    return out


def _run_sam3d_body_inference(
    estimator: Any,
    frame_paths: list[Path],
    mask_paths: list[Path],
    K0: np.ndarray,
    batch_size: int,
    *,
    force_mhr_inference_fp32: bool = False,
) -> dict[str, np.ndarray]:
    """Run SAM3D-Body on masked humans with the canonical camera intrinsics."""
    # Use one locked intrinsic matrix so human motion and depth share the same camera model.
    cam_int = torch.from_numpy(np.asarray(K0, dtype=np.float32)[None])
    records: list[dict[str, np.ndarray]] = []
    if force_mhr_inference_fp32:
        # MHR's TorchScript model creates sparse CUDA matrices.  Volta lacks
        # sparse fp16 addmm, so keep that model and its inputs in fp32.
        _force_mhr_head_f32(estimator.model.head_pose)
        if hasattr(estimator.model, "head_pose_hand"):
            _force_mhr_head_f32(estimator.model.head_pose_hand)
    for start in range(0, len(frame_paths), batch_size):
        end = min(start + batch_size, len(frame_paths))
        chunk_frames, chunk_masks = frame_paths[start:end], mask_paths[start:end]
        bboxes, masks = [], []
        for mp in chunk_masks:
            m = _read_mask(mp)
            masks.append(m[None, ...])
            bboxes.append(_mask_bbox(m, mp)[None, :])

        # SAM3D utilizes the segmented masks and bboxes from previous preprocessing.
        context = _fp32_math_context(estimator.device) if force_mhr_inference_fp32 else nullcontext()
        with context:
            outputs = [
                estimator.process_one_image(
                    str(frame), bboxes=bbox, masks=mask, cam_int=cam_int,
                    use_mask=True, inference_type="full",
                )
                for frame, bbox, mask in zip(chunk_frames, bboxes, masks, strict=True)
            ]
        for fp, frame_outputs in zip(chunk_frames, outputs):
            if len(frame_outputs) != 1:
                raise RuntimeError(f"Expected one SAM3D Body output for {fp}, got {len(frame_outputs)}")
            records.append(_collect_one_frame(frame_outputs[0]))
        print(f"[sam3d_body] HMR frames {start}:{end}/{len(frame_paths)}", flush=True)

    params = _stack_records(records)

    # Reconstruction uses one person identity over the whole clip, not per-frame shape drift.
    for key, dim in (("shape", 45), ("scale", 28)):
        arr = params[key]
        if arr.ndim != 2 or arr.shape[1] != dim:
            raise RuntimeError(f"{key} must have shape (T,{dim}); got {arr.shape}")
        params[key] = np.repeat(np.median(arr, axis=0, keepdims=True), repeats=arr.shape[0], axis=0).astype(np.float32)
    params["frame_paths"] = np.asarray([str(p) for p in frame_paths])
    params["mask_paths"] = np.asarray([str(p) for p in mask_paths])
    return params


def _fit_ground_plane(points: np.ndarray, human_mask: np.ndarray, ground_mask: np.ndarray,
                      n_iter: int = 2000, dist_thresh: float = 0.03, max_points: int = 120000, seed: int = 42) -> tuple[np.ndarray, dict[str, float]]:
    """Fit the frame-0 floor from MoGe points and return the camera-to-world transform."""
    if points.ndim != 3 or points.shape[-1] != 3:
        raise RuntimeError(f"MoGe points must be (H,W,3); got {points.shape}")
    H, W = points.shape[:2]
    if human_mask.shape[:2] != (H, W):
        human_mask = cv2.resize(human_mask, (W, H), interpolation=cv2.INTER_NEAREST)
    if ground_mask.shape[:2] != (H, W):
        ground_mask = cv2.resize(ground_mask, (W, H), interpolation=cv2.INTER_NEAREST)
    pts = points.reshape(-1, 3)

    # Use only visible ground pixels; the person mask is removed so feet/body points do not tilt the floor.
    keep = (ground_mask.reshape(-1) > 0) & (human_mask.reshape(-1) == 0)
    keep = keep & np.isfinite(pts).all(axis=1) & (pts[:, 2] > 0.05) & (pts[:, 2] < 20.0)
    pts = pts[keep]
    if pts.shape[0] < 100:
        raise RuntimeError(f"Not enough ground-mask points for plane fit: {pts.shape[0]}")
    rng = np.random.default_rng(seed)
    if pts.shape[0] > max_points:
        # Large masks are downsampled only for fitting speed; debug summary still reports sampled totals.
        pts = pts[rng.choice(pts.shape[0], size=max_points, replace=False)]
    best_inliers = np.zeros(pts.shape[0], dtype=bool)

    # RANSAC avoids a tilted floor when the ground mask contains object edges or depth outliers.
    for _ in range(n_iter):
        sample = pts[rng.choice(pts.shape[0], size=3, replace=False)].astype(np.float64)
        n = np.cross(sample[1] - sample[0], sample[2] - sample[0])
        norm = np.linalg.norm(n)
        if norm < 1e-8:
            continue
        n /= norm
        d = -float(n @ sample[0])
        if d < 0.0:
            n, d = -n, -d
        inliers = np.abs(pts @ n + d) < float(dist_thresh)
        if int(inliers.sum()) > int(best_inliers.sum()):
            best_inliers = inliers
    inlier_pts = pts[best_inliers].astype(np.float64)
    if inlier_pts.shape[0] < 30:
        raise RuntimeError(f"RANSAC found too few plane inliers: {inlier_pts.shape[0]}")

    # Refit the final plane on all inliers for a stable normal and offset.
    centroid = inlier_pts.mean(axis=0)
    _, _, vt = np.linalg.svd(inlier_pts - centroid, full_matrices=False)
    normal = vt[-1]
    d = -float(normal @ centroid)
    if d < 0.0:
        normal, d = -normal, -d
    normal = normal / max(np.linalg.norm(normal), 1e-8)

    # The plane normal becomes world +Z; x/y stay close to the camera axes for stable rendering.
    z_axis = normal
    x_hint = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    x_axis = x_hint - z_axis * float(x_hint @ z_axis)
    if np.linalg.norm(x_axis) < 1e-6:
        x_hint = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        x_axis = x_hint - z_axis * float(x_hint @ z_axis)
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    y_axis /= np.linalg.norm(y_axis)

    # T_c2w maps MoGe camera-frame points into a floor-up world frame with ground_z = 0.
    T_c2w = np.eye(4, dtype=np.float32)
    T_c2w[:3, :3] = np.stack([x_axis, y_axis, z_axis], axis=0).astype(np.float32)
    T_c2w[2, 3] = np.float32(d)
    residuals = np.abs(inlier_pts @ normal + d)
    summary = {
        "inlier_count": int(inlier_pts.shape[0]), "total_points": int(pts.shape[0]),
        "residual_median_m": float(np.median(residuals)),
        "normal_cam": [float(x) for x in normal], "offset_cam": float(d),
    }
    return T_c2w, summary


def _build_dense_forward(estimator: Any, params: dict[str, np.ndarray], device: torch.device):
    """Run MHR with the fixed identity estimated by SAM3D-Body."""
    torch.set_default_dtype(torch.float32)
    if device.type in {"cuda", "cpu"}:
        torch.set_autocast_enabled(device.type, False)
    head = _force_mhr_head_f32(estimator.model.head_pose)
    scale = torch.as_tensor(params["scale"], dtype=torch.float32, device=device)
    shape = torch.as_tensor(params["shape"], dtype=torch.float32, device=device)
    face = torch.as_tensor(params["face"], dtype=torch.float32, device=device)

    def forward(global_rot, global_trans, body_pose_full, hand_pose, dense):
        """Evaluate MHR sparsely for optimization or densely for export."""
        global_rot = global_rot.to(device=device, dtype=torch.float32)
        global_trans = global_trans.to(device=device, dtype=torch.float32)
        body_pose_full = body_pose_full.to(device=device, dtype=torch.float32)
        hand_pose = hand_pose.to(device=device, dtype=torch.float32)
        with _fp32_math_context(device):
            if dense:
                # Dense output is needed only when exporting vertices/joints for SMPL-X conversion or debug.
                verts, jcoords, mhr_model_params, joint_rots = head.mhr_forward(
                    global_trans=global_trans, global_rot=global_rot, body_pose_params=body_pose_full,
                    hand_pose_params=hand_pose, scale_params=scale, shape_params=shape, expr_params=face,
                    return_keypoints=False, return_joint_coords=True, return_model_params=True, return_joint_rotations=True,
                )
                j3d = _mhr_keypoints_from_vertices_and_joints(head, verts, jcoords)
                mhr_model_params = _tensor_to_f32(mhr_model_params, device=device)
                joint_rots = _tensor_to_f32(joint_rots, device=device)
                verts = _flip_mhr(_tensor_to_f32(verts, device=device))
                jcoords = _flip_mhr(_tensor_to_f32(jcoords, device=device))
            else:
                # Optimization only needs sparse joints and rotations, which makes each iteration cheaper.
                verts_raw, jcoords_raw, joint_rots = head.mhr_forward(
                    global_trans=global_trans, global_rot=global_rot, body_pose_params=body_pose_full,
                    hand_pose_params=hand_pose, scale_params=scale, shape_params=shape, expr_params=face,
                    return_keypoints=False, return_joint_coords=True, return_model_params=False, return_joint_rotations=True,
                )
                j3d = _mhr_keypoints_from_vertices_and_joints(head, verts_raw, jcoords_raw)
                joint_rots = _tensor_to_f32(joint_rots, device=device)
                verts, jcoords, mhr_model_params = None, None, None
        j3d = _flip_mhr(j3d[:, :70])
        return verts, j3d, jcoords, mhr_model_params, joint_rots

    return forward


def _materialize_dense(forward, p: dict[str, torch.Tensor], T_c2w: torch.Tensor) -> dict[str, np.ndarray]:
    """Export final human vertices and joints in both world and camera frames."""
    # The solver consumes world motion, while debug/export paths still need camera-frame projections.
    T_w2c = torch.linalg.inv(T_c2w)
    autocast_device = T_c2w.device.type
    with torch.no_grad(), _fp32_math_context(torch.device(autocast_device)):
        verts_w, j3d_w, jcoords_w, mhr_model_params, joint_rots = forward(
            p["global_rot"], p["global_trans"], p["body_pose_full"], p["hand_pose"], dense=True,
        )
        verts_c = _xform_torch(verts_w, T_w2c)
        j3d_c = _xform_torch(j3d_w, T_w2c)
        jcoords_c = _xform_torch(jcoords_w, T_w2c)
    f32 = lambda t: t.detach().cpu().numpy().astype(np.float32)
    return {
        "pred_vertices": f32(verts_w), "pred_vertices_world": f32(verts_w), "pred_vertices_cam": f32(verts_c),
        "pred_keypoints_3d_world": f32(j3d_w), "pred_keypoints_3d_cam": f32(j3d_c),
        "pred_joint_coords_world": f32(jcoords_w), "pred_joint_coords_cam": f32(jcoords_c),
        "pred_global_rots": f32(joint_rots), "mhr_model_params": f32(mhr_model_params),
    }


def _build_camera_frame_state(raw_params: dict[str, np.ndarray], device: torch.device) -> dict[str, torch.Tensor]:
    """Build MHR parameters that materialize directly in the input camera frame."""
    flip_sign = torch.as_tensor(MHR_AXIS_FLIP, dtype=torch.float32, device=device)
    return {
        "global_rot": torch.as_tensor(raw_params["global_rot"], dtype=torch.float32, device=device),
        "global_trans": torch.as_tensor(raw_params["pred_cam_t"], dtype=torch.float32, device=device) * flip_sign[None],
        "body_pose_full": torch.as_tensor(raw_params["body_pose"], dtype=torch.float32, device=device),
        "hand_pose": torch.as_tensor(raw_params["hand_pose"], dtype=torch.float32, device=device),
    }


def _materialize_camera_frame_geometry(estimator: Any, raw_params: dict[str, np.ndarray], device: torch.device) -> dict[str, np.ndarray]:
    forward = _build_dense_forward(estimator, raw_params, device)
    identity_c2w = torch.eye(4, dtype=torch.float32, device=device)
    return _materialize_dense(forward, _build_camera_frame_state(raw_params, device), identity_c2w)


def _transform_hmr_to_world(raw_params: dict[str, np.ndarray], T_c2w_init: np.ndarray, K0: np.ndarray, forward, device: torch.device) -> tuple[dict[str, torch.Tensor], np.ndarray, dict[str, Any]]:
    """Transform SAM3D/MHR motion without changing the scene world gauge."""
    T_c2w = torch.as_tensor(np.asarray(T_c2w_init, dtype=np.float32), dtype=torch.float32, device=device)
    flip_sign = torch.as_tensor(MHR_AXIS_FLIP, dtype=torch.float32, device=device)
    flip_rot = torch.diag(flip_sign)
    body_pose0 = torch.as_tensor(raw_params["body_pose"], dtype=torch.float32, device=device)
    hand_pose0 = torch.as_tensor(raw_params["hand_pose"], dtype=torch.float32, device=device)
    global_rot_cam0 = torch.as_tensor(raw_params["global_rot"], dtype=torch.float32, device=device)
    pred_cam_t0 = torch.as_tensor(raw_params["pred_cam_t"], dtype=torch.float32, device=device)
    pred_jcoords_cam0 = torch.as_tensor(raw_params["pred_joint_coords"], dtype=torch.float32, device=device)

    # T_c2w maps aligned metric camera coordinates into the selected world frame.
    # It is owned by the scene/object support-plane stage and is immutable here.
    # MHR stores global rotation as xyz Euler angles, so this conversion stays explicit.
    rot_init = roma.euler_to_rotmat("xyz", global_rot_cam0)
    global_rot0 = roma.rotmat_to_euler("xyz", flip_rot[None] @ T_c2w[:3, :3][None] @ flip_rot[None] @ rot_init)

    # Anchor world translation on pelvis (joint index 1; index 0 is a dummy origin).
    J_root_cam0 = pred_jcoords_cam0[:, MHR_ROOT_JOINT_IDX, :]
    J_root_world0 = _xform_torch(J_root_cam0 + pred_cam_t0, T_c2w)
    global_trans0 = (J_root_world0 - J_root_cam0) * flip_sign[None]

    # Diagnose the initial human/floor residual, but never absorb it into T_c2w.
    # Human-only root-z alignment after SMPL-X conversion owns this correction.
    with torch.no_grad():
        _, j3d_w_init, _, _, _ = forward(global_rot0, global_trans0, body_pose0, hand_pose0, dense=False)
    heel_z_init = j3d_w_init[:, list(HEEL_IDXS), 2].cpu().numpy()
    heel_surface_median = float(np.median(heel_z_init.min(axis=1)))
    suggested_human_root_offset = -heel_surface_median
    if abs(suggested_human_root_offset) > 1e-4:
        print(
            "[sam3d_body] initial heel/depth-plane residual: "
            f"plane_offset_hint={-suggested_human_root_offset * 100:+.1f}cm "
            "(diagnostic only; final four-point anchoring keeps T_c2w/human fixed)",
            flush=True,
        )

    pre = {
        "global_rot": global_rot0.detach(), "global_trans": global_trans0.detach(),
        "body_pose_full": body_pose0.detach(), "body_pose0_full": body_pose0.detach(),
        "hand_pose": hand_pose0.detach(), "hand_pose0": hand_pose0.detach(),
        "global_rot0": global_rot0.detach(), "global_trans0": global_trans0.detach(),
        "pred_keypoints_2d": torch.as_tensor(
            np.asarray(raw_params["pred_keypoints_2d"], dtype=np.float32),
            dtype=torch.float32, device=device,
        ),
        "K": torch.as_tensor(
            np.asarray(K0, dtype=np.float32),
            dtype=torch.float32, device=device,
        ),
        "T_c2w": T_c2w.detach(),
    }
    return pre, T_c2w.detach().cpu().numpy().astype(np.float32), {
        "world_frame_locked": True,
        "camera_world_z_offset_m": 0.0,
        "suggested_human_root_z_offset_m": float(suggested_human_root_offset),
        "heel_z_init_median_m": float(heel_surface_median),
    }


def _optimize_world(pre: dict[str, torch.Tensor], forward, hp: dict[str, Any], device: torch.device) -> tuple[dict[str, torch.Tensor], list[dict[str, float]], int]:
    """Smooth world-frame motion while keeping the feet close to the fitted floor."""
    torch.set_default_dtype(torch.float32)
    if device.type in {"cuda", "cpu"}:
        torch.set_autocast_enabled(device.type, False)
    pre = _force_mapping_tensors_f32(pre, device=device)
    body_pose0_full, hand_pose0 = pre["body_pose0_full"], pre["hand_pose0"]
    global_rot0, global_trans0 = pre["global_rot0"], pre["global_trans0"]
    T = int(global_rot0.shape[0])
    # The fitted floor is z=0 in the world frame produced above.
    ground_z = torch.zeros((), dtype=torch.float32, device=device)

    joint_w = torch.full((70,), MHR_JOINT_W_DEFAULT, dtype=torch.float32, device=device)
    for weight, joint_ids in MHR_JOINT_WEIGHT_GROUPS:
        joint_w[list(joint_ids)] = weight

    global_rot = global_rot0.clone().detach()
    global_trans = global_trans0.clone().detach()

    # MHR body_pose[:130] is the body block we refine; the tail stores fixed extra pose channels.
    body_pose_head = body_pose0_full[:, :130].clone().detach()
    hand_pose = hand_pose0.clone().detach()

    variables = []
    # Only the enabled motion blocks become optimizer variables; the rest stay fixed to the HMR estimate.
    if hp["optimize_global"]:
        global_rot = torch.nn.Parameter(global_rot); variables.append(global_rot)
    if hp["optimize_body"]:
        body_pose_head = torch.nn.Parameter(body_pose_head); variables.append(body_pose_head)
    if hp["optimize_hand"]:
        hand_pose = torch.nn.Parameter(hand_pose); variables.append(hand_pose)
    if hp["optimize_cam"]:
        global_trans = torch.nn.Parameter(global_trans); variables.append(global_trans)

    _raw_j2d = pre.get("pred_keypoints_2d")
    if _raw_j2d is not None and float(hp["lambda_j2d"]) > 0:
        # Smooth the noisy 2D keypoint targets over time before using them as a reprojection anchor.
        from scipy.ndimage import gaussian_filter1d as _gf1d
        _j2d_np = _raw_j2d.cpu().numpy().copy()           # (T, 70, 2)
        _HAND_IDXS = list(range(21, 63))                   # right hand 21-41, left hand 42-62
        _BODY_IDXS = [i for i in range(70) if i not in set(_HAND_IDXS)]
        _sb = float(hp["sigma_j2d"])
        _sh = float(hp["sigma_j2d_hand"])
        if _sb > 0:
            _j2d_np[:, _BODY_IDXS] = _gf1d(_j2d_np[:, _BODY_IDXS], sigma=_sb, axis=0)
        if _sh > 0:
            _j2d_np[:, _HAND_IDXS] = _gf1d(_j2d_np[:, _HAND_IDXS], sigma=_sh, axis=0)
        target_j2d = torch.as_tensor(_j2d_np, dtype=torch.float32, device=device)
    else:
        target_j2d = _raw_j2d

    K_mat = pre.get("K")
    T_c2w_opt = pre.get("T_c2w")

    # Reprojection loss goes from optimized world joints back to the original camera frame.
    T_w2c = torch.linalg.inv(T_c2w_opt) if T_c2w_opt is not None else None

    history: list[dict[str, float]] = []
    actual_iters = 0
    if variables and int(hp["n_iter"]) > 0:
        max_iter, min_iter = int(hp["n_iter"]), int(hp["min_iter"])
        stop_patience = int(hp["stop_patience"])
        stop_rel_improve = float(hp["stop_rel_improve"])
        best_loss, stale_iters = None, 0
        optimizer = torch.optim.Adam(variables, lr=float(hp["lr"]))
        t0 = time.time()
        eps = 1e-8

        for it in range(max_iter):
            optimizer.zero_grad(set_to_none=True)
            body_pose_full = torch.cat([body_pose_head, body_pose0_full[:, 130:]], dim=1)
            _, j3d_w, _, _, joint_rots = forward(global_rot, global_trans, body_pose_full, hand_pose, dense=False)

            # Keep the optimized motion close to the original SAM3D MHR estimate.
            L_latent = ((global_rot - global_rot0).pow(2).mean()
                        + (body_pose_head - body_pose0_full[:, :130]).pow(2).mean()
                        + float(hp["w_hand"]) * (hand_pose - hand_pose0).pow(2).mean()
                        + float(hp["w_cam"]) * (global_trans - global_trans0).pow(2).mean())

            # Reduce frame-to-frame jitter in world joints and SO(3) joint rotations.
            smooth_terms, omega = [], None
            if T > 1:
                v = j3d_w[1:] - j3d_w[:-1]
                smooth_terms.append(float(hp["lambda_v"]) * ((v.pow(2).sum(-1) + eps).sqrt() * joint_w[None]).mean())

                # Relative joint rotations are mapped through SO(3) log so rotation smoothing is angle-based.
                rot_delta = joint_rots[1:] @ joint_rots[:-1].transpose(-1, -2)
                trace = rot_delta.diagonal(dim1=-2, dim2=-1).sum(-1)
                theta = torch.acos(torch.clamp((trace - 1.0) * 0.5, -1.0 + 1e-5, 1.0 - 1e-5))
                vee = torch.stack([
                    rot_delta[..., 2, 1] - rot_delta[..., 1, 2],
                    rot_delta[..., 0, 2] - rot_delta[..., 2, 0],
                    rot_delta[..., 1, 0] - rot_delta[..., 0, 1],
                ], dim=-1) * 0.5
                omega = vee * (theta / torch.clamp(torch.sin(theta), min=1e-5))[..., None]
                smooth_terms.append(float(hp["lambda_w"]) * (omega.pow(2).sum(-1) + eps).sqrt().mean())
            if T > 2:
                acc = j3d_w[2:] - 2.0 * j3d_w[1:-1] + j3d_w[:-2]
                smooth_terms.append(float(hp["lambda_a"]) * ((acc.pow(2).sum(-1) + eps).sqrt() * joint_w[None]).mean())
                if omega is not None:
                    alpha = omega[1:] - omega[:-1]
                    smooth_terms.append(float(hp["lambda_alpha"]) * (alpha.pow(2).sum(-1) + eps).sqrt().mean())
            L_smooth = sum(smooth_terms) if smooth_terms else torch.zeros((), dtype=torch.float32, device=device)

            # Keep likely heel contacts on the world floor z=0 and discourage foot sliding.
            L_phy = torch.zeros((), dtype=torch.float32, device=device)
            if hp["contact"]:
                heel = j3d_w[:, list(HEEL_IDXS), :]
                height = heel[..., 2] - ground_z

                # Near-floor heels are treated as contacts, so sliding is penalized only when contact is likely.
                contact = torch.exp(-height.pow(2) / (2.0 * float(hp["sigma_h"]) ** 2))
                slide = (contact[:-1] * (heel[1:, :, :2] - heel[:-1, :, :2]).pow(2).sum(-1)).mean() if T > 1 else 0.0
                L_phy = slide + F.relu(-height).pow(2).mean() + (contact * height.pow(2)).mean()

            # Limit root translation drift so optimization cannot move the person far from the HMR track.
            trans_guard = torch.zeros((), dtype=torch.float32, device=device)
            if hp["optimize_cam"]:
                max_dev = float(hp["max_cam_dev"])
                trans_guard = F.relu(torch.linalg.norm(global_trans - global_trans0, dim=-1) - max_dev).pow(2).mean() * 100.0

            # Keep the world-frame motion aligned with the video after projecting back to camera frame via 2D joints.
            L_j2d = torch.zeros((), dtype=torch.float32, device=device)
            if float(hp["lambda_j2d"]) > 0 and target_j2d is not None and T_w2c is not None:
                j3d_c = _xform_torch(j3d_w, T_w2c)

                # Camera-frame z is the perspective depth used by the pinhole projection.
                z = j3d_c[..., 2:3].clamp(min=1e-5)
                j2d_pred = torch.cat([
                    j3d_c[..., 0:1] / z * K_mat[0, 0] + K_mat[0, 2],
                    j3d_c[..., 1:2] / z * K_mat[1, 1] + K_mat[1, 2],
                ], dim=-1)
                L_j2d = F.huber_loss(j2d_pred, target_j2d, delta=float(hp["huber_delta_j2d"]))

            # Final loss balances HMR fidelity, temporal smoothness, foot-floor contact, drift guard, and reprojection.
            loss = (float(hp["lambda_latent"]) * L_latent + L_smooth
                    + float(hp["lambda_phy"]) * L_phy + trans_guard
                    + float(hp["lambda_j2d"]) * L_j2d)
            loss.backward()
            optimizer.step()

            actual_iters = it + 1
            loss_value = float(loss.detach().cpu())
            if best_loss is None or loss_value < best_loss * (1.0 - stop_rel_improve):
                best_loss, stale_iters = loss_value, 0
            else:
                stale_iters += 1

            if it == 0 or actual_iters % 20 == 0 or actual_iters == max_iter:
                history.append({"iter": actual_iters, "loss": loss_value,
                                "latent": float(L_latent.detach().cpu()),
                                "smooth": float(L_smooth.detach().cpu()),
                                "physical": float(L_phy.detach().cpu())})
                print(f"[sam3d_body] optimize {actual_iters}/{max_iter} loss={loss_value:.6f} elapsed={time.time() - t0:.1f}s", flush=True)
            if actual_iters >= min_iter and stale_iters >= stop_patience:
                # Early stop after the motion has stabilized; the minimum iteration avoids stopping on noisy starts.
                print(f"[sam3d_body] early stop iter={actual_iters} best_loss={best_loss:.6f}", flush=True)
                break

    body_pose_full = torch.cat([body_pose_head, body_pose0_full[:, 130:]], dim=1)

    return {
        "global_rot": global_rot.detach(), "global_trans": global_trans.detach(),
        "body_pose_full": body_pose_full.detach(), "body_pose0_full": body_pose0_full,
        "hand_pose": hand_pose.detach(), "hand_pose0": hand_pose0,
        "global_rot0": global_rot0, "global_trans0": global_trans0,
    }, history, actual_iters


def _write_result_pt(
    out_path: Path,
    smpl_params_global: dict[str, torch.Tensor],
    T_c2w: np.ndarray,
    image_height: int,
    image_width: int,
    *,
    extra_meta: dict[str, Any],
) -> None:
    """Write the world-frame human motion file consumed by object fitting."""
    num_frames = int(smpl_params_global["global_orient"].shape[0])
    payload = {
        "smpl_params_global": {k: v.detach().cpu() for k, v in smpl_params_global.items()},
        # T_c2w is the immutable scene camera-to-world transform shared by the clip.
        "T_c2w": torch.from_numpy(np.asarray(T_c2w, dtype=np.float32)).cpu(),
        "meta": {
            "motion_model": "sam3d_body",
            "num_frames": num_frames,
            "image_height": int(image_height),
            "image_width": int(image_width),
            "ground_z": 0.0,
            **extra_meta,
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, str(out_path))


def _smplx_params_sha256(params: dict[str, torch.Tensor]) -> str:
    """Hash the immutable SMPL-X input used by ground-plane anchoring."""
    digest = hashlib.sha256()
    for key in sorted(params):
        value = params[key].detach().cpu().numpy()
        digest.update(key.encode("utf-8"))
        digest.update(np.asarray(value.shape, dtype=np.int64).tobytes())
        digest.update(np.ascontiguousarray(value, dtype=np.float32).tobytes())
    return digest.hexdigest()


def _ground_plane_alignment_config(sam3d_cfg: Any, *, fps: float):
    from pipeline.reconstruction.preprocess.human.root_z_alignment import GroundPlaneAlignmentConfig

    block = sam3d_cfg["root_z_alignment"]
    return GroundPlaneAlignmentConfig(
        fps=float(fps),
        static_speed_threshold_mps=float(block["static_speed_threshold_mps"]),
        min_support_samples=int(block.get("min_support_samples", 8)),
        min_support_run_frames=int(block.get("min_support_run_frames", 8)),
    )


def _visible_sole_points(
    points_world: np.ndarray,
    *,
    human_mask_dir: Path,
    T_c2w: np.ndarray,
    K0: np.ndarray,
) -> np.ndarray:
    """Return per-point human-mask visibility for four sole landmarks."""
    T_w2c = np.linalg.inv(np.asarray(T_c2w, dtype=np.float32)).astype(np.float32)
    K = np.asarray(K0, dtype=np.float32).reshape(3, 3)
    frames = int(points_world.shape[0])
    visible = np.zeros((frames, 4), dtype=np.bool_)
    for frame in range(frames):
        mask = _read_mask(human_mask_dir / f"{frame:05d}.png") > 0
        height, width = mask.shape
        points = points_world[frame] @ T_w2c[:3, :3].T + T_w2c[:3, 3]
        depth = points[:, 2]
        valid = depth > 1.0e-6
        u = np.rint(points[:, 0] * K[0, 0] / np.maximum(depth, 1.0e-6) + K[0, 2]).astype(np.int64)
        v = np.rint(points[:, 1] * K[1, 1] / np.maximum(depth, 1.0e-6) + K[1, 2]).astype(np.int64)
        valid &= (u >= 0) & (u < width) & (v >= 0) & (v < height)
        visible[frame, valid] = mask[v[valid], u[valid]]
    return visible


def _apply_contact_aware_root_z_alignment(
    smpl_params_global: dict[str, torch.Tensor],
    *,
    sam3d_cfg: Any,
    human_mask_dir: Path,
    T_c2w: np.ndarray,
    K0: np.ndarray,
    fps: float,
    batch_size: int,
    device: torch.device,
    diagnostics_path: Path | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Estimate human sole support without changing the motion.

    The upstream gravity transform has already made world +Z the gravity axis.
    The final plane follows visible, static sole landmarks while the human
    parameters remain unchanged.
    """

    from pipeline.reconstruction.preprocess.human.root_z_alignment import (
        solve_human_anchored_ground_plane_with_visibility_fallback,
    )
    from pipeline.utils.smplx_utils import build_smplx_model

    model_path = sam3d_cfg["smplx_model_path"]
    model, _ = build_smplx_model(str(model_path))
    model = model.to(device=device)
    num_frames = int(smpl_params_global["transl"].shape[0])
    point_chunks: list[np.ndarray] = []
    accepted = (
        "global_orient", "body_pose", "betas", "transl", "expression",
        "left_hand_pose", "right_hand_pose", "jaw_pose", "leye_pose", "reye_pose",
    )
    with torch.no_grad():
        for start in range(0, num_frames, max(int(batch_size), 1)):
            end = min(start + max(int(batch_size), 1), num_frames)
            params = {
                key: torch.as_tensor(smpl_params_global[key][start:end], dtype=torch.float32, device=device)
                for key in accepted
                if key in smpl_params_global
            }
            vertices = model(**params).vertices.detach()
            point_chunks.append(vertices[:, _SMPLX_SOLE_VERTEX_IDS].cpu().numpy().astype(np.float32))
    foot_points = np.concatenate(point_chunks, axis=0)
    point_visible = _visible_sole_points(
        foot_points,
        human_mask_dir=human_mask_dir,
        T_c2w=T_c2w,
        K0=K0,
    )
    estimate, height_source, visible_attempt = solve_human_anchored_ground_plane_with_visibility_fallback(
        foot_points,
        plane_normal=np.asarray([0.0, 0.0, 1.0], dtype=np.float32),
        plane_offset=0.0,
        config=_ground_plane_alignment_config(sam3d_cfg, fps=fps),
        point_visible=point_visible,
    )

    aligned = {key: value.detach().cpu().clone() for key, value in smpl_params_global.items()}
    summary = dict(estimate.summary)
    summary.update(
        {
            "sole_vertex_ids": _SMPLX_SOLE_VERTEX_IDS.tolist(),
            "sole_visible_frames": [int(np.sum(point_visible[:, index])) for index in range(4)],
            "height_source": height_source,
        }
    )
    if visible_attempt is not None and height_source != "visible_static_soles":
        summary["visible_static_sole_attempt"] = {
            "applied": bool(visible_attempt.applied),
            "reason": visible_attempt.summary["reason"],
            "support_samples": int(visible_attempt.summary["support_samples"]),
            "visible_points": int(visible_attempt.summary["visible_points"]),
        }
    if not estimate.applied:
        del model, foot_points, point_chunks
        if device.type == "cuda":
            torch.cuda.empty_cache()
        raise RuntimeError(
            "Cannot establish human floor height: no reliable static SMPL sole support."
        )
    if diagnostics_path is not None:
        diagnostics_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            diagnostics_path,
            plane_offset_delta_m=np.asarray(summary["plane_offset_delta_m"], dtype=np.float32),
            final_plane_offset_m=np.asarray(summary["final_plane_offset_m"], dtype=np.float32),
            foot_height_before_m=estimate.foot_height_before_m,
            foot_height_after_m=estimate.foot_height_after_m,
            contact_confidence=estimate.contact_confidence,
            contact_mask=estimate.contact_mask,
        )
    del model, foot_points, point_chunks
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return aligned, summary


def _params_to_npz(p: dict[str, torch.Tensor]) -> dict[str, np.ndarray]:
    """Convert optimized MHR tensors into arrays for debug dumps."""
    return {
        "global_rot": p["global_rot"].detach().cpu().numpy().astype(np.float32),
        "global_trans": p["global_trans"].detach().cpu().numpy().astype(np.float32),
        "body_pose": p["body_pose_full"].detach().cpu().numpy().astype(np.float32),
        "hand_pose": p["hand_pose"].detach().cpu().numpy().astype(np.float32),
    }


def _dump_debug_files(debug_dir: Path, raw_params: dict[str, np.ndarray], K0: np.ndarray, pre: dict[str, torch.Tensor], post: dict[str, torch.Tensor], dense_pre: dict[str, np.ndarray], dense_post: dict[str, np.ndarray], T_c2w_init: np.ndarray, T_c2w: np.ndarray, fit_summary: dict[str, Any], heel_stats: dict[str, float]) -> None:
    """Save inspectable SAM3D/MHR files before and after world-frame optimization."""
    debug_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(debug_dir / "pre_smooth_mhr.npz",
                        global_rot=raw_params["global_rot"], body_pose=raw_params["body_pose"],
                        hand_pose=raw_params["hand_pose"], shape=raw_params["shape"],
                        scale=raw_params["scale"], face=raw_params["face"],
                        pred_cam_t=raw_params["pred_cam_t"],
                        pred_joint_coords=raw_params["pred_joint_coords"], K=np.asarray(K0, dtype=np.float32))
    np.savez_compressed(debug_dir / "pre_world_mhr.npz",
                        **_params_to_npz(pre), T_c2w=np.asarray(T_c2w, dtype=np.float32), **dense_pre)
    np.savez_compressed(debug_dir / "post_world_mhr.npz",
                        **_params_to_npz(post), T_c2w=np.asarray(T_c2w, dtype=np.float32), **dense_post)
    np.savez_compressed(debug_dir / "world_frame.npz",
                        T_c2w=np.asarray(T_c2w, dtype=np.float32),
                        T_c2w_init=np.asarray(T_c2w_init, dtype=np.float32),
                        ground_z=np.asarray(0.0, dtype=np.float32))
    (debug_dir / "world_frame.json").write_text(json.dumps({
        "T_c2w": np.asarray(T_c2w, dtype=np.float32).tolist(),
        "T_c2w_init": np.asarray(T_c2w_init, dtype=np.float32).tolist(),
        "ground_z": 0.0, "fit_summary": fit_summary, "heel_stats": heel_stats,
    }, indent=2), encoding="utf-8")


def _clone_mhr_state(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {
        key: value.detach().clone() if torch.is_tensor(value) else value
        for key, value in state.items()
    }


def _finalize_world_state_to_smplx_result(
    *,
    video_dir: Path,
    motion_dir: Path,
    config,
    gravity_transform_source: str,
    raw_params: dict[str, np.ndarray],
    K0: np.ndarray,
    pre: dict[str, torch.Tensor] | None,
    forward,
    incam_vertices_cam: np.ndarray | None,
    T_c2w_init: np.ndarray,
    T_c2w: np.ndarray,
    T_w2c: np.ndarray,
    fit_summary: dict[str, Any],
    heel_stats: dict[str, float],
    image_height: int,
    image_width: int,
    device: torch.device,
) -> Path:
    """Finalize SAM3D/MHR world state and write the SMPL-X result.

    The two finalize modes are intentionally separate:
    - optimize: optimize MHR world-state variables, then convert that MHR mesh to SMPL-X.
    - light_smooth: convert pre-optimization MHR mesh to SMPL-X first, then smooth SMPL-X params.
    """
    preprocess_cfg = config["reconstruction"]["preprocess"]
    sam3d_cfg = preprocess_cfg["motion"]["sam3d_body"]
    preprocess_meta = json.loads((video_dir / "meta.json").read_text(encoding="utf-8"))
    motion_fps = float(preprocess_meta["fps"])
    if not np.isfinite(motion_fps) or motion_fps <= 0.0:
        raise RuntimeError(f"Invalid preprocess fps in {video_dir / 'meta.json'}: {motion_fps}")
    world_finalize_mode = _validate_world_finalize_mode(sam3d_cfg)
    T_c2w_np = np.asarray(T_c2w, dtype=np.float32)
    T_c2w_torch = torch.as_tensor(T_c2w_np, dtype=torch.float32, device=device)

    from pipeline.utils.mhr_utils import convert_mhr_vertices_to_world_smplx

    dense_pre: dict[str, np.ndarray] | None = None
    if world_finalize_mode == "light_smooth":
        if incam_vertices_cam is not None:
            # Camera-space inference already materialized the exact MHR mesh.
            # Reuse it instead of loading the whole SAM3D network a second time.
            dense_pre = {
                "pred_vertices_cam": np.asarray(incam_vertices_cam, dtype=np.float32)
            }
            post = None
            dense_post = dense_pre
        else:
            if pre is None or forward is None:
                raise RuntimeError("light_smooth requires incam vertices or an MHR forward model")
            post = _clone_mhr_state(pre)
            dense_pre = _materialize_dense(forward, pre, T_c2w_torch)
            dense_post = dense_pre
        smpl_params_raw = convert_mhr_vertices_to_world_smplx(
            pred_vertices_cam=dense_pre["pred_vertices_cam"],
            T_c2w=T_c2w_np,
            device=device,
            batch_size=sam3d_cfg["smplx_batch_size"],
            smplx_model_path=Path(sam3d_cfg["smplx_model_path"]),
        )
        num_frames = smpl_params_raw["transl"].shape[0]
        if motion_fps < 10.0 and num_frames > 1:
            source_time = np.arange(num_frames, dtype=np.float64) / motion_fps
            smooth_time = np.arange(int(np.floor(source_time[-1] * 30.0)) + 1, dtype=np.float64) / 30.0
            if smooth_time[-1] < source_time[-1] - 1.0e-10:
                smooth_time = np.append(smooth_time, source_time[-1])
            else:
                smooth_time[-1] = source_time[-1]
            upsampled = _resample_smplx_params(smpl_params_raw, source_time, smooth_time)
            smoothed, smooth_summary = _light_smooth_smplx_params(upsampled, sam3d_cfg)
            smpl_params_global = _resample_smplx_params(smoothed, smooth_time, source_time)
        else:
            smpl_params_global, smooth_summary = _light_smooth_smplx_params(smpl_params_raw, sam3d_cfg)
        history = [{"iter": 0, **smooth_summary}]
        print(f"[sam3d_body] light smooth done {smooth_summary}", flush=True)
    else:
        if pre is None or forward is None:
            raise RuntimeError("optimize world finalize requires an MHR forward model")
        hp = dict(_OPTIMIZE_HPARAMS)
        _apply_world_optimize_overrides(hp, sam3d_cfg)
        # The human floor height is solved after SMPL-X conversion, so every
        # gravity source must keep this provisional z=0 contact term disabled.
        hp["contact"] = False
        hp["lambda_phy"] = 0.0
        post, history, actual_iters = _optimize_world(pre, forward, hp, device)
        print(f"[sam3d_body] optimize done iters={actual_iters} history_len={len(history)}", flush=True)

        dense_post = _materialize_dense(forward, post, T_c2w_torch)
        smpl_params_global = convert_mhr_vertices_to_world_smplx(
            pred_vertices_cam=dense_post["pred_vertices_cam"],
            T_c2w=T_c2w_np,
            device=device,
            batch_size=sam3d_cfg["smplx_batch_size"],
            smplx_model_path=Path(sam3d_cfg["smplx_model_path"]),
        )

    from pipeline.reconstruction.preprocess.camera.io import (
        ground_plane_sha256,
        load_camera_meta,
        write_camera_human_anchored_ground_plane,
    )
    from pipeline.reconstruction.preprocess.ground_plane import Plane

    if gravity_transform_source == "robocasa":
        from pipeline.reconstruction.preprocess.ground_plane import load_ground_plane

        final_plane_world = load_ground_plane(video_dir).transformed(T_c2w_np)
        plane_summary = {"source": "robocasa", "final_plane_offset_m": float(final_plane_world.offset)}
    else:
        smpl_params_global, plane_summary = _apply_contact_aware_root_z_alignment(
            smpl_params_global,
            sam3d_cfg=sam3d_cfg,
            human_mask_dir=video_dir / "masks/human",
            T_c2w=T_c2w_np,
            K0=K0,
            fps=motion_fps,
            batch_size=int(sam3d_cfg["smplx_batch_size"]),
            device=device,
            diagnostics_path=motion_dir / "ground_plane_alignment.npz",
        )
        final_plane_world = Plane(
            normal=np.asarray([0.0, 0.0, 1.0], dtype=np.float32),
            offset=float(plane_summary["final_plane_offset_m"]),
        )
        final_plane_camera = final_plane_world.transformed(T_w2c)
        if float(final_plane_world.normal[2]) <= 0.0:
            raise RuntimeError("final human-anchored ground plane must face world up")
        alignment_meta = {
            **plane_summary,
            "motion_smplx_params_sha256": _smplx_params_sha256(smpl_params_global),
            "human_parameters_unchanged": True,
            "camera_world_transform_sha256": hashlib.sha256(
                np.ascontiguousarray(T_c2w_np, dtype=np.float32).tobytes()
            ).hexdigest(),
        }
        write_camera_human_anchored_ground_plane(
            video_dir,
            normal=final_plane_camera.normal,
            offset=final_plane_camera.offset,
            alignment=alignment_meta,
        )
    final_plane_hash = ground_plane_sha256(
        load_camera_meta(video_dir)["scene"]["ground_plane"]
    )
    plane_summary["final_ground_plane_sha256"] = final_plane_hash
    support_surface_z = float(final_plane_world.offset)
    (motion_dir / "ground_plane_alignment.json").write_text(
        json.dumps(plane_summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    extra_meta = {
        "gravity_transform_source": str(gravity_transform_source),
        "camera_world_transform_locked": True,
        "ground_plane_alignment": plane_summary,
        "support_surface_z_m": support_surface_z,
        "ground_z": 0.0 if support_surface_z is None else support_surface_z,
    }
    if final_plane_hash is not None:
        extra_meta["ground_plane"] = {
            "path": "camera/meta.json.scene.ground_plane",
            "sha256": final_plane_hash,
        }
    result_path = motion_dir / "result.pt"
    _write_result_pt(
        result_path,
        smpl_params_global,
        T_c2w_np,
        image_height,
        image_width,
        extra_meta=extra_meta,
    )
    print(f"[sam3d_body] wrote {result_path}", flush=True)

    if preprocess_cfg["debug_mode"]:
        if pre is None or forward is None or post is None:
            raise RuntimeError(
                "sam3d_body debug_mode currently requires MHR materialization; "
                "disable debug_mode when using light_smooth incam vertices"
            )
        if dense_pre is None:
            dense_pre = _materialize_dense(forward, pre, T_c2w_torch)
        _dump_debug_files(
            motion_dir / "sam3d_body_debug",
            raw_params,
            K0,
            pre,
            post,
            dense_pre,
            dense_post,
            T_c2w_init,
            T_c2w_np,
            fit_summary,
            heel_stats,
        )
        (motion_dir / "sam3d_body_debug" / "loss_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        print(f"[sam3d_body] debug files at {motion_dir / 'sam3d_body_debug'}", flush=True)

    return result_path


def _load_gravity_transform(video_dir: Path) -> tuple[np.ndarray, np.ndarray, str]:
    """Load the immutable, gravity-aligned camera transform written upstream."""
    camera = load_camera_meta(video_dir)
    try:
        extrinsics = camera["extrinsics"]
        T_c2w = np.asarray(extrinsics["T_c2w"], dtype=np.float32).reshape(4, 4)
        T_w2c = np.asarray(extrinsics["T_w2c"], dtype=np.float32).reshape(4, 4)
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError(
            "SAM3D-Body world finalization requires camera/meta.json extrinsics "
            "from the upstream gravity-frame stage"
        ) from exc
    if not np.isfinite(T_c2w).all() or not np.isfinite(T_w2c).all():
        raise RuntimeError("camera/meta.json extrinsics contain non-finite values")
    if not np.allclose(T_c2w[3], [0.0, 0.0, 0.0, 1.0], atol=1.0e-6, rtol=0.0):
        raise RuntimeError("camera/meta.json T_c2w must be a homogeneous transform")
    if not np.allclose(T_w2c[3], [0.0, 0.0, 0.0, 1.0], atol=1.0e-6, rtol=0.0):
        raise RuntimeError("camera/meta.json T_w2c must be a homogeneous transform")
    if extrinsics["source"] != "robocasa" and not np.allclose(T_c2w[:3, 3], 0.0, atol=1.0e-6, rtol=0.0):
        raise RuntimeError("gravity-frame T_c2w must be translation-free")
    if extrinsics["source"] != "robocasa" and not np.allclose(T_w2c[:3, 3], 0.0, atol=1.0e-6, rtol=0.0):
        raise RuntimeError("gravity-frame T_w2c must be translation-free")
    rotation = T_c2w[:3, :3]
    if not np.allclose(rotation @ rotation.T, np.eye(3), atol=2.0e-5, rtol=0.0):
        raise RuntimeError("gravity-frame T_c2w rotation must be orthonormal")
    if not np.isclose(float(np.linalg.det(rotation)), 1.0, atol=2.0e-5, rtol=0.0):
        raise RuntimeError("gravity-frame T_c2w rotation must be proper")
    if not np.allclose(T_c2w @ T_w2c, np.eye(4), atol=2.0e-5, rtol=0.0):
        raise RuntimeError("camera/meta.json gravity transforms are not mutual inverses")
    return T_c2w, T_w2c, str(extrinsics.get("source", ""))


def _finalize_sam3d_body_from_raw_params(
    *,
    video_dir: Path,
    config,
    raw_params: dict[str, np.ndarray],
    K0: np.ndarray,
    image_height: int,
    image_width: int,
    estimator: Any | None,
    incam_vertices_cam: np.ndarray | None = None,
) -> Path:
    video_dir = Path(video_dir).expanduser().resolve()
    motion_dir = video_dir / "motion"
    motion_dir.mkdir(parents=True, exist_ok=True)
    preprocess_cfg = config["reconstruction"]["preprocess"]
    sam3d_cfg = preprocess_cfg["motion"]["sam3d_body"]
    T_c2w_init, T_w2c, gravity_transform_source = _load_gravity_transform(video_dir)
    fit_summary = {"gravity_transform_source": gravity_transform_source}
    world_finalize_mode = _validate_world_finalize_mode(sam3d_cfg)
    use_incam_mesh = world_finalize_mode == "light_smooth" and incam_vertices_cam is not None
    if use_incam_mesh:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        forward = None
        pre = None
        T_c2w = np.asarray(T_c2w_init, dtype=np.float32)
        heel_stats: dict[str, Any] = {
            "world_frame_locked": True,
            "camera_world_z_offset_m": 0.0,
            "human_support_diagnostic_stage": "smplx_ground_plane_alignment",
        }
        print(
            "[sam3d_body] light_smooth uses camera-space MHR vertices; "
            f"world finalize device={device}",
            flush=True,
        )
    else:
        if estimator is None:
            raise RuntimeError("MHR world optimization requires a SAM3D estimator")
        device = estimator.device
        forward = _build_dense_forward(estimator, raw_params, device)
        pre, T_c2w, heel_stats = _transform_hmr_to_world(
            raw_params, T_c2w_init, K0, forward, device
        )

    return _finalize_world_state_to_smplx_result(
        video_dir=video_dir,
        motion_dir=motion_dir,
        config=config,
        gravity_transform_source=gravity_transform_source,
        raw_params=raw_params,
        K0=K0,
        pre=pre,
        forward=forward,
        incam_vertices_cam=incam_vertices_cam if use_incam_mesh else None,
        T_c2w_init=T_c2w_init,
        T_c2w=T_c2w,
        T_w2c=T_w2c,
        fit_summary=fit_summary,
        heel_stats=heel_stats,
        image_height=image_height,
        image_width=image_width,
        device=device,
    )


def _load_sam3d_body_incam_result(video_dir: Path) -> dict[str, Any]:
    path = _incam_result_path(video_dir)
    if not path.is_file():
        raise FileNotFoundError(f"SAM3D-Body incam result not found: {path}")
    # Some cached torch pickles were written with NumPy 2.x module names.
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
    result = torch.load(str(path), map_location="cpu", weights_only=False)
    if str(result["motion_model"]) != "sam3d_body":
        raise RuntimeError(f"Unexpected incam motion_model={result['motion_model']!r} at {path}")
    return result


def run_sam3d_body_incam(
    video_dir: Path,
    recon_cfg,
) -> Path:
    """Run SAM3D/MHR camera-space inference before world-frame finalization."""
    video_dir = Path(video_dir).expanduser().resolve()
    motion_dir = video_dir / "motion"
    motion_dir.mkdir(parents=True, exist_ok=True)
    incam_path = _incam_result_path(video_dir)
    overwrite = bool(recon_cfg["preprocess"]["overwrite"])
    if incam_path.is_file() and not overwrite:
        return incam_path

    sam3d_cfg = recon_cfg["preprocess"]["motion"]["sam3d_body"]
    frame_paths = _list_images(video_dir / "frames")
    mask_paths = _list_images(video_dir / "masks" / "human")
    max_frames = sam3d_cfg["max_frames"]
    if max_frames > 0:
        frame_paths, mask_paths = frame_paths[:max_frames], mask_paths[:max_frames]
    if len(frame_paths) != len(mask_paths):
        raise RuntimeError(f"frames vs human-mask count mismatch: {len(frame_paths)} vs {len(mask_paths)}")

    camera = load_camera_meta(video_dir)
    K_fullimg = np.asarray(camera["intrinsics"]["K_fullimg"], dtype=np.float32)
    if K_fullimg.shape != (3, 3):
        raise RuntimeError(f"camera/meta.json intrinsics.K_fullimg must be fixed (3,3), got {K_fullimg.shape}")
    K0 = K_fullimg.reshape(3, 3)
    image_height = int(camera["image_height"])
    image_width = int(camera["image_width"])

    estimator = _build_estimator(sam3d_cfg)
    device = estimator.device
    raw_params = _run_sam3d_body_inference(
        estimator,
        frame_paths,
        mask_paths,
        K0,
        sam3d_cfg["batch_size"],
        force_mhr_inference_fp32=bool(sam3d_cfg.get("force_mhr_inference_fp32", False)),
    )
    incam_geometry = _materialize_camera_frame_geometry(estimator, raw_params, device)
    result = {
        "motion_model": "sam3d_body",
        "raw_params": raw_params,
        "image_height": int(image_height),
        "image_width": int(image_width),
        "mhr_vertices_cam": np.asarray(incam_geometry["pred_vertices_cam"], dtype=np.float32),
        "mhr_faces": _load_mhr_faces(),
        "frame_paths": np.asarray([str(p) for p in frame_paths]),
        "mask_paths": np.asarray([str(p) for p in mask_paths]),
    }
    torch.save(result, str(incam_path))
    print(f"[sam3d_body] wrote camera-space incam result {incam_path}", flush=True)
    return incam_path


def finalize_sam3d_body_world(
    video_dir: Path,
    config,
) -> Path:
    """Finalize SAM3D/MHR camera-space motion in the configured world frame."""
    video_dir = Path(video_dir).expanduser().resolve()
    motion_dir = video_dir / "motion"
    result_path = motion_dir / "result.pt"
    incam_path = _incam_result_path(video_dir)
    recon_cfg = config["reconstruction"]
    sam3d_cfg = recon_cfg["preprocess"]["motion"]["sam3d_body"]
    overwrite = bool(recon_cfg["preprocess"]["overwrite"])
    if result_path.is_file() and not overwrite:
        return result_path

    incam = _load_sam3d_body_incam_result(video_dir)
    camera = load_camera_meta(video_dir)
    K_fullimg = np.asarray(camera["intrinsics"]["K_fullimg"], dtype=np.float32)
    if K_fullimg.shape != (3, 3):
        raise RuntimeError(f"camera/meta.json intrinsics.K_fullimg must be fixed (3,3), got {K_fullimg.shape}")
    K0 = K_fullimg.reshape(3, 3)
    world_finalize_mode = _validate_world_finalize_mode(sam3d_cfg)
    estimator = None if world_finalize_mode == "light_smooth" else _build_estimator(sam3d_cfg)
    return _finalize_sam3d_body_from_raw_params(
        video_dir=video_dir,
        config=config,
        raw_params=incam["raw_params"],
        K0=K0,
        image_height=int(camera["image_height"]),
        image_width=int(camera["image_width"]),
        estimator=estimator,
        incam_vertices_cam=np.asarray(incam["mhr_vertices_cam"], dtype=np.float32),
    )


def run_sam3d_body(
    video_dir: Path,
    config,
) -> Path:
    """Run the stable two-stage SAM3D interface using an upstream gravity frame."""
    run_sam3d_body_incam(video_dir=video_dir, recon_cfg=config["reconstruction"])
    return finalize_sam3d_body_world(video_dir=video_dir, config=config)
