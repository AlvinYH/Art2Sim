"""Shared geometry helpers for transforms, frame conversion, and lightweight alignment.

This module intentionally holds math-heavy utilities that are reused across
reconstruction, physics, and visualization:
- basic rotation / pose conversions
- AYFZ <-> world-Z-up frame conversion
- static-camera recovery from GVHMR motion output
- small geometry alignment helpers such as translation-only ICP

It should not contain renderer policy, human-specific visualization assembly,
or task-specific optimization logic.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
from scipy.spatial.transform import Rotation as sRot

from pipeline.utils.rotation import (
    axis_angle_to_rotation_matrix,
    rotation_matrix_to_axis_angle,
    rotation_matrix_to_rpy,
    rpy_to_matrix_np,
)

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_SMPLX_MODEL_PATH = (_PROJECT_ROOT / "ckpts" / "body_model" / "smplx" / "SMPLX_NEUTRAL.npz").resolve()

_ROT_AYFZ_TO_ZUP = sRot.from_euler("x", np.pi / 2.0, degrees=False)
_ROT_ZUP_TO_AYFZ = _ROT_AYFZ_TO_ZUP.inv()


def _face_vertices(vertices: torch.Tensor, faces: torch.Tensor) -> torch.Tensor:
    """Gather triangle vertices from a batched mesh tensor with shape (B,V,3)."""
    if vertices.ndim != 3 or vertices.shape[-1] != 3:
        raise RuntimeError(f"vertices must have shape (B,V,3), got {tuple(vertices.shape)}")
    if faces.ndim != 2 or faces.shape[-1] != 3:
        raise RuntimeError(f"faces must have shape (F,3), got {tuple(faces.shape)}")
    batch_size, num_vertices = vertices.shape[:2]
    faces_batch = faces.unsqueeze(0).expand(batch_size, -1, -1)
    face_offsets = (
        torch.arange(batch_size, device=vertices.device, dtype=torch.long) * num_vertices
    ).view(batch_size, 1, 1)
    flat_vertices = vertices.reshape(batch_size * num_vertices, 3)
    flat_faces = (faces_batch + face_offsets).reshape(-1, 3)
    return flat_vertices[flat_faces].reshape(batch_size, faces.shape[0], 3, 3)


def _selected_triangle_distances(points: torch.Tensor, triangles: torch.Tensor, min_area: float) -> torch.Tensor:
    """Squared distance to the face interior or its closest edge, per point."""
    a, b, c = triangles.unbind(dim=1)
    ab, ac, ap = b - a, c - a, points - a
    normal = torch.cross(ab, ac, dim=-1)
    normal_length = torch.linalg.vector_norm(normal, dim=-1)
    height = (ap * normal).sum(dim=-1) / normal_length.clamp_min(1e-8)

    # The plane projection has the same dot products along the two edges as ap.
    abab, acac, abac = ((ab * ab).sum(-1), (ac * ac).sum(-1), (ab * ac).sum(-1))
    abap, acap = (ab * ap).sum(-1), (ac * ap).sum(-1)
    denominator = abab * acac - abac.square() + 1e-8
    wb = (acac * abap - abac * acap) / denominator
    wc = (abab * acap - abac * abap) / denominator
    inside = (normal_length >= 2 * min_area) & (wb >= 0) & (wc >= 0) & (wb + wc <= 1)

    starts = torch.stack((a, a, b), dim=1)
    edges = torch.stack((ab, ac, c - b), dim=1)
    delta = points[:, None] - starts
    length_squared = edges.square().sum(dim=-1)
    fraction = (delta * edges).sum(dim=-1) / length_squared.clamp_min(1e-8)
    # PyTorch3D splits the gradient evenly across the endpoints of a collapsed edge.
    offsets = torch.where(
        (length_squared < 1e-8).unsqueeze(-1),
        0.5 * (edges - edges.detach()),
        fraction.clamp(0, 1).unsqueeze(-1) * edges,
    )
    edge_distance = (delta - offsets).square().sum(dim=-1).min(dim=1).values
    return torch.where(inside, height.square(), edge_distance)


def _pytorch3d_point_to_mesh_distance(
    *,
    points: torch.Tensor,
    triangles: torch.Tensor,
) -> torch.Tensor:
    """Return unsigned squared point-to-triangle distance for the SDF fallback path."""
    try:
        from pytorch3d import _C
        from pytorch3d.loss.point_mesh_distance import point_face_distance
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError("Install the reconstruction environment to enable the mesh penetration loss.") from exc

    batch_size, num_points = points.shape[:2]
    num_faces = triangles.shape[1]
    points_flat = points.reshape(batch_size * num_points, 3).contiguous()
    triangles_flat = triangles.reshape(batch_size * num_faces, 3, 3).contiguous()
    points_first_idx = torch.arange(batch_size, device=points.device, dtype=torch.long) * num_points
    tris_first_idx = torch.arange(batch_size, device=points.device, dtype=torch.long) * num_faces
    min_area = 5e-3
    args = (points_flat, points_first_idx, triangles_flat, tris_first_idx, num_points, min_area)
    if points.is_cuda and torch.are_deterministic_algorithms_enabled() and torch.is_grad_enabled():
        # Use PyTorch3D's face search and backpropagate through its selected
        # triangles with deterministic PyTorch indexing and arithmetic.
        with torch.no_grad():
            exact, face_indices = _C.point_face_dist_forward(*args)
        distances = _selected_triangle_distances(points_flat, triangles_flat[face_indices], min_area)
        residues = exact + (distances - distances.detach())
    else:
        residues = point_face_distance(*args)
    return residues.reshape(batch_size, num_points)


def _raycast_mesh_sign(
    *,
    points: torch.Tensor,
    vertices: torch.Tensor,
    faces: torch.Tensor,
    point_chunk_size: int = 128,
) -> torch.Tensor:
    """Return +1 outside and -1 inside using odd-even ray intersections."""
    batch_size, num_points = points.shape[:2]
    signs = torch.ones((batch_size, num_points), dtype=points.dtype, device=points.device)
    ray_dir = torch.tensor(
        [0.3577709, 0.4968266, 0.7905965],
        dtype=points.dtype,
        device=points.device,
    )
    ray_dir = ray_dir / torch.linalg.norm(ray_dir).clamp_min(1e-12)
    eps = torch.finfo(points.dtype).eps * 64.0

    for batch_idx in range(batch_size):
        tris = vertices[batch_idx].index_select(0, faces.reshape(-1)).reshape(-1, 3, 3)
        v0 = tris[:, 0]
        e1 = tris[:, 1] - v0
        e2 = tris[:, 2] - v0
        h = torch.cross(ray_dir.expand_as(e2), e2, dim=-1)
        det = (e1 * h).sum(dim=-1)
        valid_det = det.abs() > eps
        inv_det = torch.zeros_like(det)
        inv_det[valid_det] = 1.0 / det[valid_det]

        for start in range(0, num_points, point_chunk_size):
            end = min(start + point_chunk_size, num_points)
            chunk = points[batch_idx, start:end]
            s = chunk[:, None, :] - v0[None, :, :]
            u = inv_det[None, :] * (s * h[None, :, :]).sum(dim=-1)
            q = torch.cross(s, e1[None, :, :].expand_as(s), dim=-1)
            v = inv_det[None, :] * (q * ray_dir.reshape(1, 1, 3)).sum(dim=-1)
            t = inv_det[None, :] * (q * e2[None, :, :]).sum(dim=-1)
            intersects = (
                valid_det[None, :]
                & (u >= -eps)
                & (v >= -eps)
                & ((u + v) <= 1.0 + eps)
                & (t > eps)
            )
            inside = (intersects.sum(dim=1) % 2) == 1
            signs[batch_idx, start:end] = torch.where(
                inside,
                torch.full_like(signs[batch_idx, start:end], -1.0),
                signs[batch_idx, start:end],
            )
    return signs


def kaolin_signed_distance_to_mesh(
    *,
    points: torch.Tensor,
    vertices: torch.Tensor,
    faces: torch.Tensor,
) -> torch.Tensor:
    """Return signed point-to-mesh distance; negative means inside mesh."""
    if points.ndim != 3 or points.shape[-1] != 3:
        raise RuntimeError(f"points must have shape (B,N,3), got {tuple(points.shape)}")
    if vertices.ndim != 3 or vertices.shape[-1] != 3:
        raise RuntimeError(f"vertices must have shape (B,V,3), got {tuple(vertices.shape)}")
    if points.shape[0] != vertices.shape[0]:
        raise RuntimeError(
            f"Batch size mismatch between points {tuple(points.shape)} and vertices {tuple(vertices.shape)}"
        )

    triangles = _face_vertices(vertices, faces)
    try:
        from kaolin.metrics.trianglemesh import point_to_mesh_distance
        from kaolin.ops.mesh import check_sign

        residues, _, _ = point_to_mesh_distance(points.contiguous(), triangles.contiguous())
        with torch.no_grad():
            signs = (
                (check_sign(vertices.contiguous(), faces.contiguous(), points.contiguous()) < 1).float()
                * 2.0
                - 1.0
            )
    except ModuleNotFoundError as exc:
        if exc.name != "kaolin":
            raise
        residues = _pytorch3d_point_to_mesh_distance(points=points, triangles=triangles)
        with torch.no_grad():
            signs = _raycast_mesh_sign(points=points, vertices=vertices, faces=faces)

    distances = torch.sqrt(residues.clamp_min(1e-12))
    return signs * distances


def trimmed_bidirectional_chamfer_loss(
    pred_points: torch.Tensor,
    target_points: torch.Tensor,
    *,
    trim_pct: float,
) -> torch.Tensor:
    """Return trimmed bidirectional squared Chamfer distance for two point clouds."""
    if pred_points.ndim != 2 or pred_points.shape[-1] != 3:
        raise RuntimeError(f"pred_points must have shape (N,3), got {tuple(pred_points.shape)}")
    if target_points.ndim != 2 or target_points.shape[-1] != 3:
        raise RuntimeError(f"target_points must have shape (M,3), got {tuple(target_points.shape)}")
    if trim_pct < 0.0 or trim_pct >= 1.0:
        raise RuntimeError(f"trim_pct must be in [0,1), got {trim_pct}")
    if pred_points.shape[0] == 0 or target_points.shape[0] == 0:
        return torch.zeros((), dtype=pred_points.dtype, device=pred_points.device)

    from pytorch3d.ops import knn_points

    pred = pred_points.float().reshape(1, -1, 3)
    target = target_points.float().reshape(1, -1, 3)
    pred_to_target = knn_points(pred, target, K=1).dists.reshape(-1)
    target_to_pred = knn_points(target, pred, K=1).dists.reshape(-1)
    keep_pred = max(1, int(pred_to_target.numel() * (1.0 - trim_pct)))
    keep_target = max(1, int(target_to_pred.numel() * (1.0 - trim_pct)))
    pred_trimmed = pred_to_target.topk(keep_pred, largest=False).values
    target_trimmed = target_to_pred.topk(keep_target, largest=False).values
    return pred_trimmed.mean() + target_trimmed.mean()


def extract_support_region_world(
    *,
    verts_world: np.ndarray,
    faces: np.ndarray,
    vertex_link_ids: np.ndarray,
    support_link_ids: Optional[np.ndarray] = None,
) -> dict:
    """Find the bottom support patch from world-frame vertices and mesh faces."""
    verts_world = np.asarray(verts_world, dtype=np.float64).reshape(-1, 3)
    if verts_world.shape[0] == 0:
        raise RuntimeError("verts_world is empty; cannot extract support region")
    faces = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    vertex_link_ids = np.asarray(vertex_link_ids, dtype=np.int64).reshape(-1)
    if faces.shape[0] == 0:
        raise RuntimeError("faces is empty; cannot extract support region")

    if support_link_ids is not None:
        support_link_ids = np.asarray(support_link_ids, dtype=np.int64).reshape(-1)
        support_face_mask = np.isin(vertex_link_ids[faces], support_link_ids).all(axis=1)
    else:
        support_face_mask = np.ones((faces.shape[0],), dtype=bool)
    support_faces_idx = np.flatnonzero(support_face_mask).astype(np.int64, copy=False)
    if support_faces_idx.size == 0:
        raise RuntimeError("No faces remain after support-link filtering")

    tri = verts_world[faces[support_faces_idx]]
    edge_01 = tri[:, 1] - tri[:, 0]
    edge_02 = tri[:, 2] - tri[:, 0]
    normals = np.cross(edge_01, edge_02)
    double_area = np.linalg.norm(normals, axis=1)
    valid = double_area > 1e-10
    normals_unit = np.zeros_like(normals)
    normals_unit[valid] = normals[valid] / double_area[valid, None]
    face_area = 0.5 * double_area
    face_centroid_z = tri[:, :, 2].mean(axis=1)

    bbox_min = np.min(verts_world, axis=0)
    bbox_max = np.max(verts_world, axis=0)
    bbox_diag = float(np.linalg.norm(bbox_max - bbox_min))
    z_extent = float(max(bbox_max[2] - bbox_min[2], 1e-6))
    angle_cos_thresholds = [
        float(np.cos(np.deg2rad(15.0))),
        float(np.cos(np.deg2rad(25.0))),
        float(np.cos(np.deg2rad(35.0))),
        float(np.cos(np.deg2rad(45.0))),
    ]
    bottom_band_tolerances = [
        max(0.01, 0.02 * z_extent, 0.005 * bbox_diag),
        max(0.02, 0.04 * z_extent, 0.01 * bbox_diag),
        max(0.03, 0.06 * z_extent, 0.015 * bbox_diag),
    ]

    selected_local_face_ids = None
    selected_meta = None
    # Prefer connected, near-horizontal bottom components over isolated lowest vertices.
    for angle_cos in angle_cos_thresholds:
        horizontal_local_ids = np.flatnonzero(
            valid & (np.abs(normals_unit[:, 2]) >= angle_cos)
        ).astype(np.int64, copy=False)
        if horizontal_local_ids.size == 0:
            continue
        adjacency: dict[int, set[int]] = {
            int(face_id): set() for face_id in horizontal_local_ids.tolist()
        }
        edge_to_faces: dict[tuple[int, int], list[int]] = defaultdict(list)
        horizontal_support_faces = faces[support_faces_idx[horizontal_local_ids]]
        for local_idx, face in zip(horizontal_local_ids.tolist(), horizontal_support_faces.tolist()):
            for e0, e1 in ((0, 1), (1, 2), (2, 0)):
                edge_to_faces[tuple(sorted((int(face[e0]), int(face[e1]))))].append(int(local_idx))
        for neighbors in edge_to_faces.values():
            if len(neighbors) < 2:
                continue
            for face_id in neighbors:
                adjacency[int(face_id)].update(
                    int(other) for other in neighbors if int(other) != int(face_id)
                )

        components: list[list[int]] = []
        visited: set[int] = set()
        for seed in horizontal_local_ids.tolist():
            seed = int(seed)
            if seed in visited:
                continue
            stack = [seed]
            visited.add(seed)
            component: list[int] = []
            while stack:
                face_id = stack.pop()
                component.append(face_id)
                for other in adjacency[face_id]:
                    if other in visited:
                        continue
                    visited.add(other)
                    stack.append(other)
            components.append(component)
        if not components:
            continue

        comp_mean_z = np.asarray(
            [
                float(face_centroid_z[np.asarray(comp, dtype=np.int64)].mean())
                for comp in components
            ],
            dtype=np.float64,
        )
        comp_min_z = np.asarray(
            [
                float(face_centroid_z[np.asarray(comp, dtype=np.int64)].min())
                for comp in components
            ],
            dtype=np.float64,
        )
        global_bottom = float(comp_min_z.min())
        for bottom_band_tol in bottom_band_tolerances:
            keep_comp_ids = np.flatnonzero(
                comp_mean_z <= (global_bottom + bottom_band_tol)
            ).astype(np.int64, copy=False)
            if keep_comp_ids.size == 0:
                continue
            selected_local_face_ids = np.unique(
                np.concatenate(
                    [
                        np.asarray(components[int(comp_id)], dtype=np.int64)
                        for comp_id in keep_comp_ids
                    ],
                    axis=0,
                )
            )
            selected_meta = {
                "angle_threshold_deg": float(np.rad2deg(np.arccos(angle_cos))),
                "bottom_band_tolerance": float(bottom_band_tol),
                "selected_component_count": int(keep_comp_ids.size),
                "selected_face_count": int(selected_local_face_ids.shape[0]),
            }
            break
        if selected_local_face_ids is not None:
            break

    if selected_local_face_ids is None or selected_local_face_ids.size == 0:
        # Thin objects may not have horizontal bottom faces, so use a z-band fallback.
        min_z = float(np.min(verts_world[:, 2]))
        tol = max(0.01, 0.02 * z_extent, 0.005 * bbox_diag)
        vertex_indices = np.flatnonzero(verts_world[:, 2] <= (min_z + tol)).astype(
            np.int64,
            copy=False,
        )
        face_mask = np.isin(faces, vertex_indices).all(axis=1)
        face_indices = np.flatnonzero(face_mask).astype(np.int64, copy=False)
        return {
            "vertex_indices": vertex_indices,
            "face_indices": face_indices,
            "meta": {
                "mode": "vertex_band_fallback",
                "bottom_band_tolerance": float(tol),
                "selected_face_count": int(face_indices.shape[0]),
                "selected_vertex_count": int(vertex_indices.shape[0]),
            },
        }

    face_indices = support_faces_idx[selected_local_face_ids]
    region_faces = faces[face_indices]
    vertex_indices = np.unique(region_faces.reshape(-1)).astype(np.int64, copy=False)
    return {
        "vertex_indices": vertex_indices,
        "face_indices": face_indices.astype(np.int64, copy=False),
        "meta": {
            "mode": "horizontal_bottom_faces",
            "selected_vertex_count": int(vertex_indices.shape[0]),
            "selected_face_area": float(face_area[selected_local_face_ids].sum()),
            **selected_meta,
        },
    }


def axis_angle_to_matrix(axis: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """Convert a unit rotation axis and angle into a 3x3 rotation matrix."""

    axis = axis / torch.clamp(torch.linalg.norm(axis), min=1e-8)
    x, y, z = axis[0], axis[1], axis[2]
    c = torch.cos(angle)
    s = torch.sin(angle)
    one_minus_c = 1.0 - c
    return torch.stack(
        [
            torch.stack([c + x * x * one_minus_c, x * y * one_minus_c - z * s, x * z * one_minus_c + y * s]),
            torch.stack([y * x * one_minus_c + z * s, c + y * y * one_minus_c, y * z * one_minus_c - x * s]),
            torch.stack([z * x * one_minus_c - y * s, z * y * one_minus_c + x * s, c + z * z * one_minus_c]),
        ],
        dim=0,
    )


def axis_angle_vector_to_matrix(axis_angle: torch.Tensor) -> torch.Tensor:
    """Convert a rotation vector into a 3x3 rotation matrix."""

    angle = torch.linalg.norm(axis_angle)
    if angle < 1e-8:
        skew = torch.zeros(3, 3, device=axis_angle.device, dtype=axis_angle.dtype)
        skew[0, 1], skew[0, 2] = -axis_angle[2], axis_angle[1]
        skew[1, 0], skew[1, 2] = axis_angle[2], -axis_angle[0]
        skew[2, 0], skew[2, 1] = -axis_angle[1], axis_angle[0]
        return torch.eye(3, device=axis_angle.device, dtype=axis_angle.dtype) + skew
    return axis_angle_to_matrix(axis_angle / angle, angle)


def project_points_np(points_cam: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Project camera-frame 3D points to image pixels."""
    if points_cam.size == 0:
        return np.zeros((0, 2), dtype=np.float32)
    proj = np.asarray(points_cam, dtype=np.float32) @ np.asarray(K, dtype=np.float32).T
    z = np.clip(proj[:, 2:3], 1e-8, None)
    return (proj[:, :2] / z).astype(np.float32)


def ayfz_to_zup_rotation() -> np.ndarray:
    """Return the fixed rotation that maps the AYFZ convention into world Z-up."""

    return _ROT_AYFZ_TO_ZUP.as_matrix().astype(np.float32)


def zup_to_ayfz_rotation() -> np.ndarray:
    """Return the inverse fixed rotation from world Z-up back to AYFZ."""

    return _ROT_ZUP_TO_AYFZ.as_matrix().astype(np.float32)


def ayfz_to_zup_transform() -> np.ndarray:
    """Return a homogeneous transform whose rotation block is AYFZ -> world Z-up."""

    transform = np.eye(4, dtype=np.float32)
    transform[:3, :3] = ayfz_to_zup_rotation()
    return transform


def zup_to_ayfz_transform() -> np.ndarray:
    """Return a homogeneous transform whose rotation block is world Z-up -> AYFZ."""

    transform = np.eye(4, dtype=np.float32)
    transform[:3, :3] = zup_to_ayfz_rotation()
    return transform


def rotate_ayfz_to_zup_points(points: np.ndarray) -> np.ndarray:
    """Rotate point batches from AYFZ coordinates into world Z-up coordinates."""

    points = np.asarray(points, dtype=np.float32)
    return _ROT_AYFZ_TO_ZUP.apply(points.reshape(-1, 3)).reshape(points.shape).astype(np.float32)


def rotate_zup_to_ayfz_points(points: np.ndarray) -> np.ndarray:
    """Rotate point batches from world Z-up coordinates into AYFZ coordinates."""

    points = np.asarray(points, dtype=np.float32)
    return _ROT_ZUP_TO_AYFZ.apply(points.reshape(-1, 3)).reshape(points.shape).astype(np.float32)


def rotate_ayfz_to_zup_rotvec(rotvec: np.ndarray) -> np.ndarray:
    rotvec = np.asarray(rotvec, dtype=np.float32)
    rot = _ROT_AYFZ_TO_ZUP * sRot.from_rotvec(rotvec.reshape(-1, 3))
    return rot.as_rotvec().reshape(rotvec.shape).astype(np.float32)


def rotate_zup_to_ayfz_rotvec(rotvec: np.ndarray) -> np.ndarray:
    rotvec = np.asarray(rotvec, dtype=np.float32)
    rot = _ROT_ZUP_TO_AYFZ * sRot.from_rotvec(rotvec.reshape(-1, 3))
    return rot.as_rotvec().reshape(rotvec.shape).astype(np.float32)


def rotate_ayfz_to_zup_rotmat(rotmat: np.ndarray) -> np.ndarray:
    rotmat = np.asarray(rotmat, dtype=np.float32)
    rot = _ROT_AYFZ_TO_ZUP * sRot.from_matrix(rotmat.reshape(-1, 3, 3))
    return rot.as_matrix().reshape(rotmat.shape).astype(np.float32)


def rotate_zup_to_ayfz_rotmat(rotmat: np.ndarray) -> np.ndarray:
    rotmat = np.asarray(rotmat, dtype=np.float32)
    rot = _ROT_ZUP_TO_AYFZ * sRot.from_matrix(rotmat.reshape(-1, 3, 3))
    return rot.as_matrix().reshape(rotmat.shape).astype(np.float32)


def rotate_ayfz_to_zup_pose_matrices(poses: np.ndarray) -> np.ndarray:
    """Rotate full pose matrices from AYFZ into world Z-up coordinates."""

    poses = np.asarray(poses, dtype=np.float32)
    out = poses.copy()
    out[..., :3, :3] = rotate_ayfz_to_zup_rotmat(poses[..., :3, :3])
    out[..., :3, 3] = rotate_ayfz_to_zup_points(poses[..., :3, 3])
    return out


def rotate_zup_to_ayfz_pose_matrices(poses: np.ndarray) -> np.ndarray:
    """Rotate full pose matrices from world Z-up into AYFZ coordinates."""

    poses = np.asarray(poses, dtype=np.float32)
    out = poses.copy()
    out[..., :3, :3] = rotate_zup_to_ayfz_rotmat(poses[..., :3, :3])
    out[..., :3, 3] = rotate_zup_to_ayfz_points(poses[..., :3, 3])
    return out


def invert_pose_matrix(pose: np.ndarray) -> np.ndarray:
    """Invert one rigid 4x4 pose matrix under the row-major convention used here."""

    pose = np.asarray(pose, dtype=np.float32).reshape(4, 4)
    inv = np.eye(4, dtype=np.float32)
    inv[:3, :3] = pose[:3, :3].T
    inv[:3, 3] = -pose[:3, :3].T @ pose[:3, 3]
    return inv


def invert_pose_matrix_torch(pose: torch.Tensor) -> torch.Tensor:
    """Invert one rigid 4x4 pose matrix without leaving torch."""

    pose = pose.reshape(4, 4)
    inv = torch.eye(4, dtype=pose.dtype, device=pose.device)
    inv[:3, :3] = pose[:3, :3].T
    inv[:3, 3] = -(pose[:3, :3].T @ pose[:3, 3])
    return inv


def bounds_from_points(points, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """Convert a point cloud to axis-aligned min/max bounds on the target device."""

    pts = points if torch.is_tensor(points) else torch.as_tensor(points, dtype=torch.float32, device=device)
    pts = pts.to(device=device, dtype=torch.float32).reshape(-1, 3)
    return pts.min(dim=0).values, pts.max(dim=0).values


def merge_world_bounds(*bounds: Optional[Tuple[torch.Tensor, torch.Tensor]]) -> Tuple[torch.Tensor, torch.Tensor]:
    """Merge multiple axis-aligned bounds into one world-space bounding box."""

    valid_bounds = [item for item in bounds if item is not None]
    if not valid_bounds:
        raise ValueError("At least one valid world bounds tuple is required")
    mins = torch.stack([item[0] for item in valid_bounds], dim=0)
    maxs = torch.stack([item[1] for item in valid_bounds], dim=0)
    return mins.min(dim=0).values, maxs.max(dim=0).values


def _expand_transform_batch(transform: np.ndarray, num_frames: int) -> np.ndarray:
    transform = np.asarray(transform, dtype=np.float32)
    if transform.ndim == 2:
        transform = transform[None, ...]
    if transform.shape[0] == 1 and num_frames > 1:
        transform = np.repeat(transform, repeats=num_frames, axis=0)
    if transform.shape[0] != num_frames or transform.shape[-2:] != (4, 4):
        raise RuntimeError(f"Unexpected transform batch shape: {transform.shape} vs num_frames={num_frames}")
    return transform.astype(np.float32, copy=False)


def _to_numpy_array(value) -> np.ndarray:
    if torch.is_tensor(value):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _first_pose_matrix(value, *, name: str) -> np.ndarray:
    pose = _to_numpy_array(value).astype(np.float32, copy=False)
    if pose.shape == (4, 4):
        return pose
    if pose.ndim < 3 or pose.shape[-2:] != (4, 4):
        raise RuntimeError(f"Unexpected {name} shape: {pose.shape}")
    return pose.reshape(-1, 4, 4)[0].astype(np.float32, copy=False)


def _get_smpl_param_batch(
    value,
    *,
    num_frames: int,
    dim: int,
    device: torch.device,
) -> torch.Tensor:
    if value is None:
        return torch.zeros((num_frames, dim), dtype=torch.float32, device=device)
    tensor = torch.as_tensor(value, dtype=torch.float32, device=device)
    if tensor.ndim == 1:
        if tensor.numel() != dim:
            raise RuntimeError(f"Unexpected SMPL param shape: {tuple(tensor.shape)} vs dim={dim}")
        tensor = tensor.reshape(1, dim)
    else:
        tensor = tensor.reshape(tensor.shape[0], -1)
    if tensor.shape[-1] != dim:
        raise RuntimeError(f"Unexpected SMPL param shape: {tuple(tensor.shape)} vs dim={dim}")
    if tensor.shape[0] == 1 and num_frames > 1:
        tensor = tensor.expand(num_frames, -1)
    if tensor.shape[0] != num_frames:
        raise RuntimeError(f"Unexpected SMPL param batch shape: {tuple(tensor.shape)} vs num_frames={num_frames}")
    return tensor


def _fit_rigid_row_transform(
    points_src: np.ndarray,
    points_dst: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    src = np.asarray(points_src, dtype=np.float64).reshape(-1, 3)
    dst = np.asarray(points_dst, dtype=np.float64).reshape(-1, 3)
    valid = np.isfinite(src).all(axis=1) & np.isfinite(dst).all(axis=1)
    src = src[valid]
    dst = dst[valid]
    if src.shape[0] < 3:
        raise RuntimeError(f"Need at least 3 valid correspondences, got {src.shape[0]}")

    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    src_centered = src - src_mean
    dst_centered = dst - dst_mean
    covariance = src_centered.T @ dst_centered
    U, _S, Vt = np.linalg.svd(covariance, full_matrices=True)
    rot_row = Vt.T @ U.T
    if np.linalg.det(rot_row) < 0.0:
        Vt[-1, :] *= -1.0
        rot_row = Vt.T @ U.T
    trans = dst_mean - src_mean @ rot_row
    return rot_row.astype(np.float32), trans.astype(np.float32)


def transform_smpl_root_pose_with_joint_alignment(
    *,
    betas,
    body_pose,
    global_orient,
    transl,
    transform: np.ndarray | torch.Tensor,
    expression=None,
    left_hand_pose=None,
    right_hand_pose=None,
    jaw_pose=None,
    leye_pose=None,
    reye_pose=None,
    smplx_model_path: str | Path | None = None,
    device: str | torch.device | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Transport SMPL-X root pose through a rigid transform using joint-consistent alignment.

    A plain rotation/translation applied directly to `global_orient` and `transl`
    is not enough because the SMPL-X root joint is not exactly the mesh origin.
    This helper re-runs SMPL-X and solves for the translated root that keeps the
    transformed root joint aligned in the destination frame.
    """

    from pipeline.utils.smplx_utils import build_smplx_model

    resolved_smplx_model_path = (
        Path(smplx_model_path).expanduser().resolve()
        if smplx_model_path is not None
        else _DEFAULT_SMPLX_MODEL_PATH
    )
    resolved_device = torch.device(device) if device is not None else torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    global_orient_t = torch.as_tensor(global_orient, dtype=torch.float32, device=resolved_device)
    if global_orient_t.ndim == 1:
        global_orient_t = global_orient_t.reshape(1, 3)
    num_frames = int(global_orient_t.shape[0])
    transl_t = _get_smpl_param_batch(transl, num_frames=num_frames, dim=3, device=resolved_device)
    transform_t = torch.as_tensor(
        _expand_transform_batch(np.asarray(transform, dtype=np.float32), num_frames),
        dtype=torch.float32,
        device=resolved_device,
    )

    smplx_model, _ = build_smplx_model(str(resolved_smplx_model_path))
    smplx_model = smplx_model.to(device=resolved_device)
    smpl_params_src = {
        "betas": _get_smpl_param_batch(betas, num_frames=num_frames, dim=10, device=resolved_device),
        "body_pose": _get_smpl_param_batch(body_pose, num_frames=num_frames, dim=63, device=resolved_device),
        "expression": _get_smpl_param_batch(expression, num_frames=num_frames, dim=10, device=resolved_device),
        "left_hand_pose": _get_smpl_param_batch(left_hand_pose, num_frames=num_frames, dim=45, device=resolved_device),
        "right_hand_pose": _get_smpl_param_batch(right_hand_pose, num_frames=num_frames, dim=45, device=resolved_device),
        "jaw_pose": _get_smpl_param_batch(jaw_pose, num_frames=num_frames, dim=3, device=resolved_device),
        "leye_pose": _get_smpl_param_batch(leye_pose, num_frames=num_frames, dim=3, device=resolved_device),
        "reye_pose": _get_smpl_param_batch(reye_pose, num_frames=num_frames, dim=3, device=resolved_device),
        "global_orient": global_orient_t,
        "transl": transl_t,
    }

    with torch.no_grad():
        smplx_out_src = smplx_model(**smpl_params_src)
    root_src = smplx_out_src.joints[:, 0]

    from pytorch3d.transforms import axis_angle_to_matrix as pytorch3d_axis_angle_to_matrix
    from pytorch3d.transforms import matrix_to_axis_angle

    root_rot_src = pytorch3d_axis_angle_to_matrix(global_orient_t)
    root_rot_dst = torch.matmul(transform_t[:, :3, :3], root_rot_src)
    global_orient_dst = matrix_to_axis_angle(root_rot_dst)

    smpl_params_dst_zero = dict(smpl_params_src)
    smpl_params_dst_zero["global_orient"] = global_orient_dst
    smpl_params_dst_zero["transl"] = torch.zeros_like(transl_t)
    with torch.no_grad():
        smplx_out_dst_zero = smplx_model(**smpl_params_dst_zero)
    root_dst_zero = smplx_out_dst_zero.joints[:, 0]

    desired_root_dst = (
        torch.einsum("tij,tj->ti", transform_t[:, :3, :3], root_src)
        + transform_t[:, :3, 3]
    )
    transl_dst = desired_root_dst - root_dst_zero
    return (
        global_orient_dst.detach().cpu().numpy().astype(np.float32),
        transl_dst.detach().cpu().numpy().astype(np.float32),
    )


def load_camera_world_from_motion(
    motion_result_path: str | Path,
) -> tuple[np.ndarray, np.ndarray]:
    """Load static camera extrinsics (T_c2w, T_w2c) in Z-up world frame.

    Reads canonical ``T_c2w`` from ``motion/result.pt`` directly. The motion
    payload must already use the canonical layout; legacy AYFZ payloads are
    rejected.
    """

    from pipeline.utils.world_utils import load_canonical_motion

    motion = load_canonical_motion(motion_result_path)
    T_c2w = motion["T_c2w"].detach().cpu().numpy().astype(np.float32).reshape(4, 4)
    T_w2c = invert_pose_matrix(T_c2w)
    return T_c2w, T_w2c


def load_camera_world_from_video_dir(
    video_dir: str | Path,
) -> tuple[np.ndarray, np.ndarray]:
    """Load the canonical camera extrinsics for one preprocessed sequence.

    The canonical ``T_c2w`` in ``motion/result.pt`` is the complete camera-to-world
    transform. Reconstruction world space is defined so the floor is the plane
    ``z=0``.
    """

    video_dir = Path(video_dir).resolve()
    motion_result_path = video_dir / "motion" / "result.pt"
    return load_camera_world_from_motion(motion_result_path)


def world_pose_to_camera_pose(
    poses_world: np.ndarray,
    T_w2c: np.ndarray,
) -> np.ndarray:
    """Transform a batch of world-space poses into one static camera frame."""

    poses_world = np.asarray(poses_world, dtype=np.float32)
    T_w2c = np.asarray(T_w2c, dtype=np.float32).reshape(4, 4)
    return (T_w2c[None, ...] @ poses_world).astype(np.float32)


def camera_pose_to_world_pose(
    poses_cam: np.ndarray,
    T_c2w: np.ndarray,
) -> np.ndarray:
    """Transform a batch of camera-space poses into one world frame."""

    poses_cam = np.asarray(poses_cam, dtype=np.float32)
    T_c2w = np.asarray(T_c2w, dtype=np.float32).reshape(4, 4)
    return (T_c2w[None, ...] @ poses_cam).astype(np.float32)
