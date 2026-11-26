"""Visible articulated-surface binding shared by track supervision and preprocessing."""

from __future__ import annotations

import numpy as np
import nvdiffrast.torch as dr
import torch

from pipeline.utils.camera_utils import build_nvdiffrast_mvp_from_K


def compute_face_link_ids(tensor_asset) -> np.ndarray:
    """Return one link id per face, or -1 for faces spanning multiple links."""
    faces = tensor_asset.faces.detach().cpu().numpy().astype(np.int64, copy=False)
    vertex_link_ids = tensor_asset.vertex_link_ids.detach().cpu().numpy().astype(np.int64, copy=False)
    face_link_ids = vertex_link_ids[faces[:, 0]]
    same_link = (
        (vertex_link_ids[faces[:, 1]] == face_link_ids)
        & (vertex_link_ids[faces[:, 2]] == face_link_ids)
    )
    return np.where(same_link, face_link_ids, -1)


def _valid_face_indices(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    face_ids = np.arange(int(faces.shape[0]), dtype=np.int64)
    triangles = vertices[faces]
    finite = np.isfinite(triangles).all(axis=(1, 2))
    area = 0.5 * np.linalg.norm(
        np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]),
        axis=1,
    )
    return face_ids[finite & np.isfinite(area) & (area > 1e-12)]


def rasterize_visible_faces(
    *,
    vertices: np.ndarray,
    faces: np.ndarray,
    face_link_ids: np.ndarray,
    K: np.ndarray,
    image_height: int,
    image_width: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rasterize visible face ids, link ids, and barycentric coordinates."""
    if device.type != "cuda":
        raise RuntimeError("visible surface binding requires a CUDA device for nvdiffrast")

    render_face_ids = _valid_face_indices(vertices, faces)
    if render_face_ids.size == 0:
        raise RuntimeError("No valid faces found for visible surface binding")

    with torch.cuda.device(device):
        context = dr.RasterizeCudaContext()
        vertices_t = torch.as_tensor(vertices, device=device, dtype=torch.float32).contiguous()
        faces_t = torch.as_tensor(
            faces[render_face_ids],
            device=device,
            dtype=torch.int32,
        ).contiguous()
        mvp_t = torch.as_tensor(
            build_nvdiffrast_mvp_from_K(
                K,
                height=int(image_height),
                width=int(image_width),
            ),
            device=device,
            dtype=torch.float32,
        ).contiguous()
        vertices_h = torch.cat(
            [vertices_t, torch.ones((vertices_t.shape[0], 1), device=device)],
            dim=-1,
        )
        vertices_clip = (vertices_h @ mvp_t.T).unsqueeze(0).contiguous()
        rast, _ = dr.rasterize(
            context,
            vertices_clip,
            faces_t,
            resolution=[int(image_height), int(image_width)],
        )
        rast = rast[0]
        covered = rast[..., 3] > 0
        local_face_ids = rast[..., 3].long() - 1

        render_face_ids_t = torch.as_tensor(render_face_ids, device=device, dtype=torch.long)
        face_map = torch.full(
            (int(image_height), int(image_width)),
            -1,
            device=device,
            dtype=torch.long,
        )
        face_map[covered] = render_face_ids_t[local_face_ids[covered]]

        face_link_ids_t = torch.as_tensor(face_link_ids, device=device, dtype=torch.long)
        link_map = torch.full_like(face_map, -1)
        link_map[covered] = face_link_ids_t[face_map[covered]]

        barycentric = torch.zeros(
            (int(image_height), int(image_width), 3),
            device=device,
            dtype=torch.float32,
        )
        barycentric[..., :2] = rast[..., :2]
        barycentric[..., 2] = 1.0 - barycentric[..., 0] - barycentric[..., 1]
        barycentric = barycentric.clamp(0.0, 1.0)
        barycentric = barycentric / barycentric.sum(dim=-1, keepdim=True).clamp_min(1e-8)

        # nvdiffrast uses GL y-up; track coordinates use image-space y-down.
        face_map = torch.flip(face_map, dims=[0]).contiguous()
        link_map = torch.flip(link_map, dims=[0]).contiguous()
        barycentric = torch.flip(barycentric, dims=[0]).contiguous()

    return (
        face_map.detach().cpu().numpy().astype(np.int64, copy=False),
        link_map.detach().cpu().numpy().astype(np.int64, copy=False),
        barycentric.detach().cpu().numpy().astype(np.float32, copy=False),
    )


def bind_active_tracks_to_visible_faces(
    *,
    tracks_2d: np.ndarray,
    visibility: np.ndarray,
    anchor_vertices_cam: np.ndarray,
    faces: np.ndarray,
    face_link_ids: np.ndarray,
    active_link_ids: np.ndarray,
    K: np.ndarray,
    image_height: int,
    image_width: int,
    device: torch.device,
    canonical_bind_frame: int,
    visible_binding_window_radius_px: int,
    min_visible_frames: int,
    min_motion_px: float,
    motion_score_power: float,
    max_tracks: int,
) -> dict[str, np.ndarray]:
    """Bind tracks at the specified frame to visible faces of the active links."""

    active_link_ids = np.asarray(active_link_ids, dtype=np.int64).reshape(-1)
    if active_link_ids.size == 0:
        raise RuntimeError("Active-part surface binding resolved zero active links")

    face_map, link_map, barycentric_map = rasterize_visible_faces(
        vertices=anchor_vertices_cam,
        faces=faces,
        face_link_ids=face_link_ids,
        K=K,
        image_height=image_height,
        image_width=image_width,
        device=device,
    )
    active_links = set(int(link_id) for link_id in active_link_ids.tolist())

    anchor_visibility = visibility[canonical_bind_frame]
    candidate_ids = np.flatnonzero(anchor_visibility).astype(np.int64, copy=False)
    if candidate_ids.size == 0:
        raise RuntimeError("No tracks are visible at the canonical bind frame")

    candidate_xy = tracks_2d[canonical_bind_frame, candidate_ids]
    finite = np.isfinite(candidate_xy).all(axis=1)
    candidate_ids = candidate_ids[finite]
    candidate_xy = candidate_xy[finite]
    if candidate_ids.size == 0:
        raise RuntimeError("Canonical bind frame has no finite track coordinates")

    height, width = face_map.shape
    radius = max(int(visible_binding_window_radius_px), 0)
    chosen_face_ids = np.full(candidate_ids.shape, -1, dtype=np.int64)
    chosen_barycentric = np.zeros((candidate_ids.shape[0], 3), dtype=np.float32)
    chosen_pixel_distances = np.full(candidate_ids.shape, np.inf, dtype=np.float32)

    for candidate_index, xy in enumerate(candidate_xy):
        u, v = float(xy[0]), float(xy[1])
        x, y = int(round(u)), int(round(v))
        if x < 0 or y < 0 or x >= width or y >= height:
            continue

        x0, x1 = max(x - radius, 0), min(x + radius, width - 1)
        y0, y1 = max(y - radius, 0), min(y + radius, height - 1)
        links = link_map[y0 : y1 + 1, x0 : x1 + 1]
        faces_window = face_map[y0 : y1 + 1, x0 : x1 + 1]
        active = np.isin(links, list(active_links)) & (faces_window >= 0)
        if not np.any(active):
            continue

        yy, xx = np.mgrid[y0 : y1 + 1, x0 : x1 + 1]
        distance_squared = (xx.astype(np.float32) - u) ** 2 + (yy.astype(np.float32) - v) ** 2
        distance_squared = np.where(active, distance_squared, np.inf)
        local_y, local_x = np.unravel_index(
            int(np.argmin(distance_squared)),
            distance_squared.shape,
        )
        chosen_face_ids[candidate_index] = int(faces_window[local_y, local_x])
        chosen_barycentric[candidate_index] = barycentric_map[y0 + local_y, x0 + local_x]
        chosen_pixel_distances[candidate_index] = float(
            np.sqrt(distance_squared[local_y, local_x])
        )

    candidate_visibility = visibility[:, candidate_ids]
    visible_counts = candidate_visibility.sum(axis=0).astype(np.int32)
    anchor_xy = tracks_2d[canonical_bind_frame, candidate_ids][None]
    displacement = np.linalg.norm(tracks_2d[:, candidate_ids] - anchor_xy, axis=-1)
    displacement = np.where(candidate_visibility, displacement, 0.0)
    motion_score = displacement.max(axis=0).astype(np.float32, copy=False)

    valid = chosen_face_ids >= 0
    valid &= visible_counts >= int(min_visible_frames)
    valid &= motion_score >= float(min_motion_px)
    if not np.any(valid):
        raise RuntimeError(
            "Visible surface binding rejected all tracks; check the active links, "
            "binding-frame pose, and binding thresholds"
        )

    kept_ids = candidate_ids[valid]
    kept_faces = chosen_face_ids[valid]
    kept_barycentric = chosen_barycentric[valid]
    kept_distances = chosen_pixel_distances[valid]
    kept_motion = motion_score[valid]
    kept_visible_counts = visible_counts[valid]

    score = np.clip(kept_visible_counts.astype(np.float32), 1.0, None)
    if float(motion_score_power) > 0.0:
        score *= np.power(np.clip(kept_motion, 1e-6, None), float(motion_score_power))
    score /= np.clip(kept_distances + 1.0, 1.0, None)
    order = np.argsort(-score, kind="stable")
    if int(max_tracks) > 0:
        order = order[: int(max_tracks)]

    selected_score = score[order]
    weights = selected_score / np.clip(selected_score.mean(), 1e-8, None)
    return {
        "track_indices": kept_ids[order].astype(np.int64, copy=False),
        "face_indices": kept_faces[order].astype(np.int64, copy=False),
        "barycentric": kept_barycentric[order].astype(np.float32, copy=False),
        "weights": np.clip(weights, 0.25, 4.0).astype(np.float32, copy=False),
    }


def predict_vertices(
    tensor_asset,
    *,
    rotation_aa: torch.Tensor,
    translation: torch.Tensor,
    hinge: torch.Tensor,
    slider: torch.Tensor,
    scale: float | np.ndarray | torch.Tensor,
) -> torch.Tensor:
    """Evaluate an articulated object sequence for preprocessing visualization/binding."""
    num_frames = int(max(hinge.shape[0], slider.shape[0]) if hinge.ndim > 1 or slider.ndim > 1 else 1)
    return tensor_asset.forward_kinematics_batch(
        rotation=rotation_aa.reshape(1, 3).expand(num_frames, -1),
        translation=translation.reshape(1, 3).expand(num_frames, -1),
        hinge=hinge,
        slider=slider,
        scale=scale,
        apply_global_transform=True,
    )
