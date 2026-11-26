"""Object-init translation and support-geometry algorithms."""

from __future__ import annotations

from typing import Any, List, Optional

import numpy as np
import torch

from pipeline.utils.masks import mask_centroid
from pipeline.renderers.articulated import ArticulatedRenderer
from pipeline.utils.articulation_utils import render_articulated_state_numpy
from pipeline.utils.geom_utils import extract_support_region_world


def source_to_world_transform_from_z_axis(z_world_in_source: np.ndarray) -> np.ndarray:
    """Build a transform whose world +Z is the given source-frame direction."""
    z_axis = np.asarray(z_world_in_source, dtype=np.float64).reshape(3)
    z_norm = float(np.linalg.norm(z_axis))
    if z_norm < 1e-8:
        raise RuntimeError("Cannot build world frame from a degenerate z axis")
    z_axis = z_axis / z_norm

    source_x = np.asarray([1.0, 0.0, 0.0], dtype=np.float64)
    x_axis = source_x - float(source_x @ z_axis) * z_axis
    x_norm = float(np.linalg.norm(x_axis))
    if x_norm < 1e-6:
        source_y = np.asarray([0.0, 1.0, 0.0], dtype=np.float64)
        x_axis = source_y - float(source_y @ z_axis) * z_axis
        x_norm = float(np.linalg.norm(x_axis))
    if x_norm < 1e-6:
        raise RuntimeError(
            "Cannot build world frame: source axes are degenerate against z"
        )
    x_axis = x_axis / x_norm
    y_axis = np.cross(z_axis, x_axis)
    y_axis = y_axis / max(float(np.linalg.norm(y_axis)), 1e-8)

    transform = np.eye(4, dtype=np.float32)
    transform[:3, :3] = np.stack([x_axis, y_axis, z_axis], axis=0).astype(np.float32)
    return transform


def _support_link_ids(renderer: ArticulatedRenderer, tensor_asset) -> np.ndarray | None:
    """Resolve the tensor-asset links belonging to the renderer's static support parts."""
    static_link_names = {str(part.link_name) for part in renderer.static_parts}
    if not static_link_names:
        return None
    link_ids = [
        int(link_idx)
        for link_idx, link_name in enumerate(tuple(tensor_asset.link_names))
        if str(link_name) in static_link_names
    ]
    if not link_ids:
        return None
    return np.asarray(link_ids, dtype=np.int64)


def _local_vertices_for_state(
    *,
    tensor_asset,
    hinge_vals: np.ndarray,
    slider_vals: np.ndarray,
    scale: float | np.ndarray,
    device: torch.device,
) -> np.ndarray:
    """Evaluate object vertices in the asset-local frame for one articulated state."""
    with torch.no_grad():
        verts_local = tensor_asset.forward_kinematics_batch(
            rotation=torch.zeros((1, 3), dtype=torch.float32, device=device),
            translation=torch.zeros((1, 3), dtype=torch.float32, device=device),
            hinge=torch.as_tensor(
                hinge_vals, dtype=torch.float32, device=device
            ).reshape(1, -1),
            slider=torch.as_tensor(
                slider_vals, dtype=torch.float32, device=device
            ).reshape(1, -1),
            scale=torch.as_tensor(
                np.asarray(scale, dtype=np.float32).reshape(-1),
                dtype=torch.float32,
                device=device,
            ),
            apply_global_transform=False,
        )[0]
    return verts_local.detach().cpu().numpy().astype(np.float64, copy=False)


def extract_support_vertices_for_pose(
    *,
    renderer: ArticulatedRenderer,
    tensor_asset,
    pose_cam: np.ndarray,
    hinge_vals: np.ndarray,
    slider_vals: np.ndarray,
    scale: float | np.ndarray,
    object_up_dir: np.ndarray,
    device: torch.device,
    support_vertex_indices: np.ndarray | None = None,
) -> dict[str, Any]:
    """Extract the supporting vertex region and fit its plane in camera space."""
    verts_local = _local_vertices_for_state(
        tensor_asset=tensor_asset,
        hinge_vals=hinge_vals,
        slider_vals=slider_vals,
        scale=scale,
        device=device,
    )
    if support_vertex_indices is None:
        local_to_up = source_to_world_transform_from_z_axis(object_up_dir)
        verts_up = verts_local @ local_to_up[:3, :3].T
        region = extract_support_region_world(
            verts_world=verts_up,
            faces=tensor_asset.faces.detach().cpu().numpy().astype(np.int64, copy=False),
            vertex_link_ids=tensor_asset.vertex_link_ids.detach()
            .cpu()
            .numpy()
            .astype(np.int64, copy=False),
            support_link_ids=_support_link_ids(renderer, tensor_asset),
        )
        support_vertex_indices = np.asarray(region["vertex_indices"], dtype=np.int64)
        region_meta = region["meta"]
    else:
        support_vertex_indices = np.asarray(support_vertex_indices, dtype=np.int64).reshape(-1)
        region_meta = {"source": "fixed_indices"}
    if support_vertex_indices.shape[0] < 3:
        raise RuntimeError(
            f"Object-init support plane needs at least 3 support vertices, got {support_vertex_indices.shape[0]}"
        )

    pose = np.asarray(pose_cam, dtype=np.float64).reshape(4, 4)
    support_verts_local = verts_local[support_vertex_indices]
    support_verts_cam = support_verts_local @ pose[:3, :3].T + pose[:3, 3].reshape(1, 3)
    centroid = support_verts_cam.mean(axis=0)
    _, _, vt = np.linalg.svd(
        support_verts_cam - centroid.reshape(1, 3), full_matrices=False
    )
    normal = vt[-1].astype(np.float64)
    normal /= max(float(np.linalg.norm(normal)), 1e-8)

    up_hint = pose[:3, :3] @ np.asarray(object_up_dir, dtype=np.float64).reshape(3)
    up_hint /= max(float(np.linalg.norm(up_hint)), 1e-8)
    if float(np.dot(normal, up_hint)) < 0.0:
        normal = -normal

    return {
        "support_vertex_indices": support_vertex_indices,
        "support_vertices_cam": support_verts_cam,
        "normal_cam": normal.astype(np.float32),
        "centroid_cam": centroid.astype(np.float32),
        "offset_cam": float(np.dot(normal, centroid)),
        "region_meta": region_meta,
    }


def solve_unconstrained_translation(
    *,
    R_cam: np.ndarray,
    hinge_vals: np.ndarray,
    slider_vals: np.ndarray,
    scale: float,
    tensor_asset,
    mask_input: np.ndarray,
    depth_input: np.ndarray,
    K: np.ndarray,
    device: torch.device,
) -> dict:
    """Solve full-XYZ camera translation from mask centroid and mask-depth median."""
    mask_bool = np.asarray(mask_input) > 0
    target_center = mask_centroid(mask_input)
    if target_center is None:
        raise RuntimeError(
            "unconstrained translation solve requires non-empty object mask"
        )
    valid = mask_bool & np.isfinite(depth_input) & (depth_input > 1.0e-4)
    if not np.any(valid):
        raise RuntimeError(
            "unconstrained translation solve requires valid depth inside object mask"
        )

    with torch.no_grad():
        verts_art = (
            tensor_asset.forward_kinematics_batch(
                rotation=torch.zeros(1, 3, device=device, dtype=torch.float32),
                translation=torch.zeros(1, 3, device=device, dtype=torch.float32),
                hinge=torch.as_tensor(
                    hinge_vals, device=device, dtype=torch.float32
                ).unsqueeze(0),
                slider=torch.as_tensor(
                    slider_vals, device=device, dtype=torch.float32
                ).unsqueeze(0),
                scale=torch.tensor([float(scale)], device=device, dtype=torch.float32),
                apply_global_transform=False,
            )[0]
            .cpu()
            .numpy()
        )

    R_cam = np.asarray(R_cam, dtype=np.float64).reshape(3, 3)
    ref_cam_no_translation = np.mean(verts_art.astype(np.float64) @ R_cam.T, axis=0)
    depth_z = float(np.median(np.asarray(depth_input[valid], dtype=np.float32)))
    ref_z = float(depth_z)
    u_star, v_star = float(target_center[0]), float(target_center[1])
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    ref_cam_target = np.array(
        [
            (u_star - cx) * ref_z / max(fx, 1.0e-8),
            (v_star - cy) * ref_z / max(fy, 1.0e-8),
            ref_z,
        ],
        dtype=np.float64,
    )
    translation_cam = ref_cam_target - ref_cam_no_translation
    return {
        "translation_cam": translation_cam.astype(np.float32),
        "target_center": np.asarray(target_center, dtype=np.float32),
        "depth_z": float(depth_z),
        "ref_cam_no_translation": ref_cam_no_translation.astype(np.float32),
    }


def align_pose_xy_to_mask_centroid(
    renderer: ArticulatedRenderer,
    scale: float,
    hinge_vals: np.ndarray,
    slider_vals: np.ndarray,
    pose_4x4: np.ndarray,
    mask_input: np.ndarray,
    K: np.ndarray,
    device: torch.device,
    num_iters: int = 4,
) -> tuple[np.ndarray, dict]:
    target_center = mask_centroid(mask_input)
    if target_center is None:
        return pose_4x4.copy(), {"applied": False, "reason": "empty_target_mask"}

    pose = pose_4x4.copy()
    height, width = int(mask_input.shape[0]), int(mask_input.shape[1])
    fx = float(K[0, 0])
    fy = float(K[1, 1])
    best_pose = pose.copy()
    best_center = None
    best_error = float("inf")
    for _ in range(max(int(num_iters), 1)):
        # Re-render after each XY update to re-estimate the mask-center error.
        _, pred_mask, _ = render_articulated_state_numpy(
            renderer=renderer,
            scale=scale,
            hinge_vals=hinge_vals,
            slider_vals=slider_vals,
            pose_4x4=pose,
            K=K,
            height=height,
            width=width,
            device=device,
        )
        pred_center = mask_centroid(pred_mask)
        if pred_center is None:
            break
        delta = np.asarray(target_center - pred_center, dtype=np.float64)
        cur_error = float(np.linalg.norm(delta))
        if cur_error < best_error:
            best_error = cur_error
            best_center = pred_center.copy()
            best_pose = pose.copy()
        if cur_error <= 0.5:
            break
        z = float(pose[2, 3])
        step_tx = float(delta[0] * z / max(fx, 1e-8))
        step_ty = float(delta[1] * z / max(fy, 1e-8))
        candidate_poses = [pose.copy()]
        for sx in (-1.0, 1.0):
            for sy in (-1.0, 1.0):
                candidate = pose.copy()
                candidate[0, 3] += sx * step_tx
                candidate[1, 3] += sy * step_ty
                candidate_poses.append(candidate)

        improved = False
        candidate_best_pose = pose.copy()
        candidate_best_center = pred_center.copy()
        candidate_best_error = cur_error
        for candidate_pose in candidate_poses[1:]:
            _, candidate_mask, _ = render_articulated_state_numpy(
                renderer=renderer,
                scale=scale,
                hinge_vals=hinge_vals,
                slider_vals=slider_vals,
                pose_4x4=candidate_pose,
                K=K,
                height=height,
                width=width,
                device=device,
            )
            candidate_center = mask_centroid(candidate_mask)
            if candidate_center is None:
                continue
            candidate_error = float(np.linalg.norm(target_center - candidate_center))
            if candidate_error + 1e-6 < candidate_best_error:
                candidate_best_error = candidate_error
                candidate_best_center = candidate_center.copy()
                candidate_best_pose = candidate_pose.copy()
                improved = True
        pose = candidate_best_pose
        if not improved:
            break
        del candidate_best_center

    return best_pose, {
        "applied": True,
        "target_center": target_center.astype(np.float32),
        "pred_center": None if best_center is None else best_center.astype(np.float32),
        "center_error": float(best_error),
    }



def _rotation_z(angle_rad: float) -> np.ndarray:
    cos_yaw = float(np.cos(angle_rad))
    sin_yaw = float(np.sin(angle_rad))
    return np.asarray(
        [
            [cos_yaw, -sin_yaw, 0.0],
            [sin_yaw, cos_yaw, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def build_world_yaw_pose_hypotheses(
    *,
    translation_cam: np.ndarray,
    T_c2w: np.ndarray,
    T_w2c: np.ndarray,
    num_yaw_hypotheses: int,
    yaw_values_deg: Optional[np.ndarray],
    yaw_override_deg: Optional[float],
) -> List[dict]:
    """Build object pose hypotheses by rotating the object around world +Z."""

    T_c2w = np.asarray(T_c2w, dtype=np.float64).reshape(4, 4)
    T_w2c = np.asarray(T_w2c, dtype=np.float64).reshape(4, 4)
    translation_cam_h = np.ones((4,), dtype=np.float64)
    translation_cam_h[:3] = np.asarray(translation_cam, dtype=np.float64).reshape(3)
    translation_world = (T_c2w @ translation_cam_h)[:3]

    if yaw_values_deg is not None and len(yaw_values_deg) > 0:
        yaw_values = np.deg2rad(np.asarray(yaw_values_deg, dtype=np.float64))
    elif yaw_override_deg is None:
        num_yaw = max(int(num_yaw_hypotheses), 1)
        yaw_values = np.linspace(
            0.0, 2.0 * np.pi, num=num_yaw, endpoint=False, dtype=np.float64
        )
    else:
        yaw_values = np.array([np.deg2rad(float(yaw_override_deg))], dtype=np.float64)

    out: List[dict] = []
    for yaw in yaw_values:
        pose_world = np.eye(4, dtype=np.float64)
        pose_world[:3, :3] = _rotation_z(float(yaw))
        pose_world[:3, 3] = translation_world
        pose_cam = T_w2c @ pose_world
        out.append(
            {
                "pose": pose_cam.astype(np.float64),
                "pose_world": pose_world.astype(np.float64),
                "yaw_deg": float(np.rad2deg(yaw)),
                "flip": False,
                "pose_source": "world_z_yaw",
            }
        )
    return out
