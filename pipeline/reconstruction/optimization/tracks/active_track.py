"""Active-part 2D and 3D track losses used by sequence optimization."""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import torch
import torch.nn.functional as F

from pipeline.reconstruction.optimization.solver.losses import LossTerms
from pipeline.reconstruction.optimization.solver.state import ObjectState
from pipeline.reconstruction.optimization.tracks.surface_binding import (
    bind_active_tracks_to_visible_faces,
    compute_face_link_ids,
    rasterize_visible_faces,
)


def _require_track2d_arrays(track_batch: dict, num_frames: int) -> tuple[np.ndarray, np.ndarray]:
    tracks_2d = np.asarray(track_batch["tracks_2d"], dtype=np.float32)
    visibility = np.asarray(track_batch["visibility"], dtype=np.bool_)
    if tracks_2d.ndim != 3 or tracks_2d.shape[-1] != 2:
        raise RuntimeError(f"tracks_2d must have shape [T,N,2], got {tracks_2d.shape}")
    if visibility.shape != tracks_2d.shape[:2]:
        raise RuntimeError(
            f"2D track visibility shape {visibility.shape} does not match tracks {tracks_2d.shape}"
        )
    if int(tracks_2d.shape[0]) != int(num_frames):
        raise RuntimeError(
            f"2D track frame count {int(tracks_2d.shape[0])} does not match sequence {num_frames}"
        )
    return tracks_2d, visibility


def _require_track3d_arrays(
    track_batch: dict,
    num_frames: int,
) -> tuple[np.ndarray, np.ndarray]:
    tracks_3d = np.asarray(track_batch["tracks_3d"], dtype=np.float32)
    visibility_3d = np.asarray(track_batch["visibility_3d"], dtype=np.bool_)
    if tracks_3d.ndim != 3 or tracks_3d.shape[-1] != 3:
        raise RuntimeError(f"tracks_3d must have shape [T,N,3], got {tracks_3d.shape}")
    if visibility_3d.shape != tracks_3d.shape[:2]:
        raise RuntimeError(
            f"3D track visibility shape {visibility_3d.shape} does not match tracks {tracks_3d.shape}"
        )
    if int(tracks_3d.shape[0]) != int(num_frames):
        raise RuntimeError(
            f"3D track frame count {int(tracks_3d.shape[0])} does not match sequence {num_frames}"
        )
    if str(track_batch["tracks_3d_frame"]) != "camera":
        raise RuntimeError(
            "active_part_track_3d supports only camera-frame tracks, "
            f"got {track_batch['tracks_3d_frame']!r}"
        )
    return tracks_3d, visibility_3d


def _selected_valid_frames(
    visibility: np.ndarray,
    track_indices: np.ndarray,
    reference_frame: int | None = None,
) -> list[int]:
    selected = visibility[:, track_indices]
    if reference_frame is not None:
        selected &= visibility[int(reference_frame), track_indices][None]
    return np.flatnonzero(selected.any(axis=1)).astype(np.int64).tolist()


def select_ref_transform_tracks(
    *,
    tracks_2d: np.ndarray,
    visibility_3d: np.ndarray,
    min_visible_frames: int,
    min_motion_px: float,
    motion_score_power: float,
    max_tracks: int,
) -> np.ndarray:
    visible_counts = visibility_3d.sum(axis=0).astype(np.int32)
    displacement = np.linalg.norm(tracks_2d - tracks_2d[0:1], axis=-1)
    displacement = np.where(visibility_3d, displacement, 0.0)
    motion_score = displacement.max(axis=0).astype(np.float32, copy=False)

    valid = visible_counts >= int(min_visible_frames)
    valid &= motion_score >= float(min_motion_px)
    candidate_ids = np.flatnonzero(valid).astype(np.int64, copy=False)
    if candidate_ids.size == 0:
        raise RuntimeError("active_part_track_3d ref_transform rejected all candidate tracks")

    score = np.clip(visible_counts[candidate_ids].astype(np.float32), 1.0, None)
    if float(motion_score_power) > 0.0:
        score *= np.power(
            np.clip(motion_score[candidate_ids], 1e-6, None),
            float(motion_score_power),
        )
    order = np.argsort(-score, kind="stable")
    if int(max_tracks) > 0:
        order = order[: int(max_tracks)]
    return candidate_ids[order].astype(np.int64, copy=False)


def fit_kabsch_rotation(
    source: np.ndarray,
    target: np.ndarray,
    *,
    trim_fraction: float,
    trim_iterations: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    if source.shape != target.shape or source.ndim != 2 or source.shape[1] != 3:
        raise RuntimeError(
            f"Kabsch inputs must have matching [N,3] shapes, got {source.shape} and "
            f"{target.shape}"
        )
    if int(source.shape[0]) < 3:
        raise RuntimeError(f"Kabsch requires at least 3 points, got {source.shape[0]}")
    if not 0.0 < float(trim_fraction) <= 1.0:
        raise RuntimeError(f"Kabsch trim_fraction must be in (0,1], got {trim_fraction}")
    if int(trim_iterations) < 0:
        raise RuntimeError(f"Kabsch trim_iterations must be non-negative, got {trim_iterations}")

    source = np.asarray(source, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    inlier_indices = np.arange(source.shape[0], dtype=np.int64)

    def fit(indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        selected_source = source[indices]
        selected_target = target[indices]
        source_center = selected_source.mean(axis=0)
        target_center = selected_target.mean(axis=0)
        covariance = (selected_source - source_center).T @ (selected_target - target_center)
        u, _, vh = np.linalg.svd(covariance)
        rotation = vh.T @ u.T
        if float(np.linalg.det(rotation)) < 0.0:
            vh[-1] *= -1.0
            rotation = vh.T @ u.T
        translation = target_center - rotation @ source_center
        return rotation, translation

    keep_count = max(3, int(np.ceil(float(trim_fraction) * source.shape[0])))
    for _ in range(int(trim_iterations)):
        rotation, translation = fit(inlier_indices)
        residual = np.linalg.norm(
            (source @ rotation.T + translation[None]) - target,
            axis=-1,
        )
        inlier_indices = np.argsort(residual, kind="stable")[:keep_count]
    rotation, translation = fit(inlier_indices)
    inlier_residual = np.linalg.norm(
        (source[inlier_indices] @ rotation.T + translation[None]) - target[inlier_indices],
        axis=-1,
    )
    return (
        rotation.astype(np.float32),
        translation.astype(np.float32),
        inlier_indices,
        float(np.sqrt(np.mean(inlier_residual**2))),
    )


def synchronize_pairwise_joint_angles(
    *,
    source_frames: np.ndarray,
    target_frames: np.ndarray,
    observed_angles: np.ndarray,
    observed_rmses: np.ndarray,
    num_frames: int,
    anchor_q: float,
    lower_q: float,
    upper_q: float,
    mode: str,
    edge_weighting: str,
    huber_delta: float,
    smooth_joint: float,
) -> tuple[np.ndarray, dict[str, float | int | str]]:
    """Synchronize source-target Kabsch angles into a CAD-constrained q path."""
    source_frames = np.asarray(source_frames, dtype=np.int64).reshape(-1)
    target_frames = np.asarray(target_frames, dtype=np.int64).reshape(-1)
    observed_angles = np.asarray(observed_angles, dtype=np.float64).reshape(-1)
    observed_rmses = np.asarray(observed_rmses, dtype=np.float64).reshape(-1)
    edge_count = int(observed_angles.shape[0])
    if edge_count == 0:
        raise RuntimeError("Pairwise joint synchronization requires at least one Kabsch edge")
    if (
        source_frames.shape != (edge_count,)
        or target_frames.shape != (edge_count,)
        or observed_rmses.shape != (edge_count,)
    ):
        raise RuntimeError("Pairwise joint synchronization edge arrays must have identical lengths")
    if num_frames < 2:
        raise RuntimeError(f"Pairwise joint synchronization requires at least 2 frames, got {num_frames}")
    if np.any(source_frames < 0) or np.any(source_frames >= num_frames):
        raise RuntimeError("Pairwise joint synchronization source frame is outside the sequence")
    if np.any(target_frames < 0) or np.any(target_frames >= num_frames):
        raise RuntimeError("Pairwise joint synchronization target frame is outside the sequence")
    if np.any(source_frames == target_frames):
        raise RuntimeError("Pairwise joint synchronization must not include self edges")
    if not np.isfinite(observed_angles).all() or not np.isfinite(observed_rmses).all():
        raise RuntimeError("Pairwise joint synchronization observations must be finite")
    if not np.isfinite([anchor_q, lower_q, upper_q]).all() or lower_q > upper_q:
        raise RuntimeError("Pairwise joint synchronization received invalid CAD joint bounds")
    if mode not in {"l2", "huber"}:
        raise RuntimeError(f"Unsupported pairwise joint synchronization mode: {mode!r}")
    if edge_weighting not in {"uniform", "inverse_rmse"}:
        raise RuntimeError(
            "Pairwise joint synchronization edge weighting must be 'uniform' or 'inverse_rmse', "
            f"got {edge_weighting!r}"
        )
    if huber_delta <= 0.0:
        raise RuntimeError(f"Pairwise joint synchronization Huber delta must be positive, got {huber_delta}")
    if smooth_joint < 0.0:
        raise RuntimeError(f"Pairwise joint synchronization smoothness must be non-negative, got {smooth_joint}")

    if edge_weighting == "uniform":
        base_weights = np.ones((edge_count,), dtype=np.float64)
    else:
        positive_rmses = observed_rmses[observed_rmses > 1.0e-6]
        if positive_rmses.size == 0:
            raise RuntimeError("Pairwise joint synchronization cannot inverse-weight zero Kabsch RMSEs")
        rmse_scale = float(np.median(positive_rmses))
        base_weights = np.clip(rmse_scale / observed_rmses.clip(1.0e-6), 0.1, 10.0)
        base_weights /= float(np.median(base_weights))

    components: list[list[int]] = []
    adjacency = [[] for _ in range(num_frames)]
    for source_frame, target_frame in zip(source_frames.tolist(), target_frames.tolist()):
        adjacency[int(source_frame)].append(int(target_frame))
        adjacency[int(target_frame)].append(int(source_frame))
    visited = np.zeros((num_frames,), dtype=np.bool_)
    for start_frame in range(num_frames):
        if visited[start_frame]:
            continue
        stack = [start_frame]
        visited[start_frame] = True
        component = []
        while stack:
            frame_index = stack.pop()
            component.append(frame_index)
            for neighbor in adjacency[frame_index]:
                if not visited[neighbor]:
                    visited[neighbor] = True
                    stack.append(neighbor)
        components.append(sorted(component))
    component_anchor_frames = [component[0] for component in components if component[0] != 0]

    def solve(edge_weights: np.ndarray) -> np.ndarray:
        smooth_rows = max(num_frames - 2, 0) if smooth_joint > 0.0 else 0
        matrix = np.zeros(
            (edge_count + smooth_rows + len(component_anchor_frames), num_frames - 1),
            dtype=np.float64,
        )
        target = np.zeros((matrix.shape[0],), dtype=np.float64)
        for edge_index, (source_frame, target_frame) in enumerate(zip(source_frames, target_frames)):
            fixed_coefficient = 0.0
            if int(target_frame) == 0:
                fixed_coefficient += 1.0
            else:
                matrix[edge_index, int(target_frame) - 1] += 1.0
            if int(source_frame) == 0:
                fixed_coefficient -= 1.0
            else:
                matrix[edge_index, int(source_frame) - 1] -= 1.0
            target[edge_index] = observed_angles[edge_index] - fixed_coefficient * anchor_q
        if smooth_rows > 0:
            for center_frame in range(1, num_frames - 1):
                row = edge_count + center_frame - 1
                fixed_coefficient = 0.0
                for frame_index, coefficient in (
                    (center_frame - 1, 1.0),
                    (center_frame, -2.0),
                    (center_frame + 1, 1.0),
                ):
                    if frame_index == 0:
                        fixed_coefficient += coefficient
                    else:
                        matrix[row, frame_index - 1] += coefficient
                target[row] = -fixed_coefficient * anchor_q
        for anchor_index, frame_index in enumerate(component_anchor_frames):
            row = edge_count + smooth_rows + anchor_index
            matrix[row, frame_index - 1] = 1.0
            target[row] = anchor_q
        weights = np.concatenate([
            edge_weights,
            np.full((smooth_rows,), smooth_joint, dtype=np.float64),
            np.ones((len(component_anchor_frames),), dtype=np.float64),
        ])
        solution, _, rank, _ = np.linalg.lstsq(
            matrix * np.sqrt(weights)[:, None],
            target * np.sqrt(weights),
            rcond=None,
        )
        if int(rank) != num_frames - 1:
            raise RuntimeError(
                "Pairwise joint synchronization graph is rank deficient after component gauges: "
                f"rank={rank}, expected={num_frames - 1}"
            )
        return np.concatenate([np.asarray([anchor_q], dtype=np.float64), solution])

    edge_weights = base_weights.copy()
    q_values = solve(edge_weights)
    if mode == "huber":
        for _ in range(4):
            residual = q_values[target_frames] - q_values[source_frames] - observed_angles
            robust_weights = np.minimum(1.0, huber_delta / np.abs(residual).clip(1.0e-8))
            q_values = solve(base_weights * robust_weights)
            edge_weights = base_weights * robust_weights

    q_values = np.clip(q_values, lower_q, upper_q)
    residual = q_values[target_frames] - q_values[source_frames] - observed_angles
    return q_values.astype(np.float32), {
        "mode": mode,
        "edge_weighting": edge_weighting,
        "edge_count": edge_count,
        "edge_residual_abs_mean": float(np.abs(residual).mean()),
        "edge_residual_rmse": float(np.sqrt(np.mean(residual**2))),
        "kabsch_rmse_median": float(np.median(observed_rmses)),
        "edge_weight_min": float(edge_weights.min()),
        "edge_weight_max": float(edge_weights.max()),
        "component_count": int(len(components)),
        "component_gauge_count": int(len(component_anchor_frames)),
        "smooth_joint": float(smooth_joint),
    }


def _reference_frames(loss_cfg, num_frames: int) -> np.ndarray:
    stride = int(loss_cfg.reference_frame_stride)
    if stride <= 0:
        raise RuntimeError("active_part_track_3d.reference_frame_stride must be positive")
    frames = list(range(0, num_frames, stride))
    if bool(loss_cfg.reference_include_last) and frames[-1] != num_frames - 1:
        frames.append(num_frames - 1)
    return np.asarray(frames, dtype=np.int64)


def _area_stratified_face_positions(face_areas: np.ndarray, sample_count: int) -> np.ndarray:
    if face_areas.ndim != 1 or not 0 < int(sample_count) <= int(face_areas.shape[0]):
        raise RuntimeError(
            f"Invalid face-area sample request: areas={face_areas.shape}, count={sample_count}"
        )
    cumulative_area = np.cumsum(face_areas, dtype=np.float64)
    area_targets = (
        (np.arange(sample_count, dtype=np.float64) + 0.5)
        * cumulative_area[-1]
        / float(sample_count)
    )
    sampled_positions = np.unique(
        np.searchsorted(cumulative_area, area_targets, side="left")
    )
    if sampled_positions.size < sample_count:
        unused = np.ones(face_areas.shape[0], dtype=np.bool_)
        unused[sampled_positions] = False
        fill_positions = np.flatnonzero(unused)
        fill_order = np.argsort(-face_areas[fill_positions], kind="stable")
        sampled_positions = np.concatenate(
            [
                sampled_positions,
                fill_positions[fill_order[: sample_count - sampled_positions.size]],
            ]
        )
    return sampled_positions


def _prepare_surface_binding(
    *,
    solver,
    state0: ObjectState,
    tracks_2d: np.ndarray,
    visibility: np.ndarray,
    active_link_ids: np.ndarray,
    sequence: dict,
    loss_cfg,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    image_frames = sequence["image_frames"]
    if not image_frames:
        raise RuntimeError("Active-part surface binding requires loaded image frames")
    image_height, image_width = image_frames[0].shape[:2]

    num_frames = int(sequence["num_frames"])
    intrinsics = np.asarray(sequence["camera"]["intrinsics"], dtype=np.float32)
    if intrinsics.shape == (3, 3):
        intrinsics = np.repeat(intrinsics[None], num_frames, axis=0)
    elif intrinsics.shape != (num_frames, 3, 3):
        raise RuntimeError(
            f"Sequence intrinsics must have shape (3,3) or {(num_frames, 3, 3)}, "
            f"got {intrinsics.shape}"
        )

    faces = solver.tensor_asset.faces.detach().cpu().numpy().astype(np.int64, copy=False)
    requested_frame = int(loss_cfg.canonical_bind_frame)
    if requested_frame < -1 or requested_frame >= num_frames:
        raise RuntimeError(
            "active_part_track_3d.canonical_bind_frame must be -1 (auto) or a valid frame index, "
            f"got {requested_frame} for {num_frames} frames"
        )
    candidate_frames = range(num_frames) if requested_frame == -1 else [requested_frame]
    last_error = "no visible tracks"
    for canonical_frame in candidate_frames:
        if not bool(visibility[canonical_frame].any()):
            last_error = "No tracks are visible at the canonical bind frame"
            continue
        with torch.no_grad():
            bind_state = solver._to_internal_state(state0).detach().select([canonical_frame])
            anchor_vertices_world = solver._verts_world_batch_from_state(bind_state)
            anchor_vertices_cam = solver._transform_world_to_camera_points(anchor_vertices_world)[0]

        anchor_vertices = anchor_vertices_cam.detach().cpu().numpy().astype(np.float32, copy=False)
        try:
            binding = bind_active_tracks_to_visible_faces(
                tracks_2d=tracks_2d,
                visibility=visibility,
                anchor_vertices_cam=anchor_vertices,
                faces=faces,
                face_link_ids=compute_face_link_ids(solver.tensor_asset),
                active_link_ids=active_link_ids,
                K=intrinsics[canonical_frame],
                image_height=int(image_height),
                image_width=int(image_width),
                device=solver.device,
                canonical_bind_frame=canonical_frame,
                visible_binding_window_radius_px=int(loss_cfg.visible_binding_window_radius_px),
                min_visible_frames=int(loss_cfg.min_visible_frames),
                min_motion_px=float(loss_cfg.min_motion_px),
                motion_score_power=float(loss_cfg.motion_score_power),
                max_tracks=int(loss_cfg.max_tracks),
            )
        except RuntimeError as exc:
            if requested_frame != -1:
                raise
            message = str(exc)
            if not (
                message.startswith("No tracks are visible at the canonical bind frame")
                or message.startswith("Canonical bind frame has no finite track coordinates")
                or message.startswith("Visible surface binding rejected all tracks")
            ):
                raise
            last_error = message
            continue
        if int(binding["track_indices"].shape[0]) < int(loss_cfg.min_bound_tracks):
            last_error = (
                "Active-part surface binding selected too few tracks: "
                f"{int(binding['track_indices'].shape[0])} < {int(loss_cfg.min_bound_tracks)}"
            )
            if requested_frame == -1:
                continue
            raise RuntimeError(last_error)
        binding["canonical_bind_frame"] = np.asarray(canonical_frame, dtype=np.int64)
        if requested_frame == -1 and canonical_frame != 0:
            print(
                "[Optimization] active-part surface binding auto-selected "
                f"canonical_frame={canonical_frame}",
                flush=True,
            )
        return faces, binding
    raise RuntimeError(
        "Active-part surface binding selected too few tracks after automatic canonical-frame selection: "
        f"{last_error}"
    )


def _prepare_track2d(
    *,
    solver,
    state0: ObjectState,
    sequence: dict,
    active_link_ids: np.ndarray,
    loss_cfg,
) -> dict:
    if float(loss_cfg.value) <= 0.0:
        raise RuntimeError("active_part_track_2d.enabled=true requires value > 0")
    if float(loss_cfg.huber_delta_px) <= 0.0:
        raise RuntimeError("active_part_track_2d.huber_delta_px must be positive")

    tracks_2d, visibility = _require_track2d_arrays(
        sequence["track"],
        int(sequence["num_frames"]),
    )
    faces, binding = _prepare_surface_binding(
        solver=solver,
        state0=state0,
        tracks_2d=tracks_2d,
        visibility=visibility,
        active_link_ids=active_link_ids,
        sequence=sequence,
        loss_cfg=loss_cfg,
    )
    track_indices = binding["track_indices"]
    print(
        "[Optimization] active_part_track_2d "
        f"tracks={tracks_2d.shape[1]} bound={track_indices.shape[0]} "
        f"active_link_ids={active_link_ids.tolist()} value={float(loss_cfg.value):.4g}"
    )

    device = solver.device
    return {
        "tracks": torch.as_tensor(tracks_2d, dtype=torch.float32, device=device),
        "visibility": torch.as_tensor(visibility, dtype=torch.bool, device=device),
        "intrinsics": torch.as_tensor(
            np.asarray(sequence["camera"]["intrinsics"], dtype=np.float32),
            dtype=torch.float32,
            device=device,
        ),
        "face_vertex_indices": torch.as_tensor(
            faces[binding["face_indices"]],
            dtype=torch.long,
            device=device,
        ),
        "barycentric": torch.as_tensor(binding["barycentric"], dtype=torch.float32, device=device),
        "track_indices": torch.as_tensor(track_indices, dtype=torch.long, device=device),
        "weights": torch.as_tensor(binding["weights"], dtype=torch.float32, device=device),
        "huber_delta_px": float(loss_cfg.huber_delta_px),
        "value": float(loss_cfg.value),
        "valid_frames": _selected_valid_frames(visibility, track_indices),
    }


def _prepare_track3d(
    *,
    solver,
    state0: ObjectState,
    sequence: dict,
    active_link_ids: np.ndarray,
    loss_cfg,
) -> dict:
    if float(loss_cfg.value) <= 0.0:
        raise RuntimeError("active_part_track_3d.enabled=true requires value > 0")

    num_frames = int(sequence["num_frames"])
    tracks_2d, visibility_2d = _require_track2d_arrays(sequence["track"], num_frames)
    tracks_3d, visibility_3d = _require_track3d_arrays(sequence["track"], num_frames)
    if tracks_3d.shape[:2] != tracks_2d.shape[:2]:
        raise RuntimeError(
            f"tracks_3d shape {tracks_3d.shape} is incompatible with tracks_2d {tracks_2d.shape}"
        )
    if not np.all(visibility_3d <= visibility_2d):
        raise RuntimeError("3D visibility must be a subset of 2D visibility")

    mode = str(loss_cfg.mode)
    device = solver.device
    if mode == "ref_transform":
        if active_link_ids.shape != (1,):
            raise RuntimeError(
                "active_part_track_3d mode='ref_transform' requires exactly one active link, "
                f"got {active_link_ids.tolist()}"
            )
        reference_q_mode = str(loss_cfg.reference_q_mode)
        if reference_q_mode not in {"optimized", "qzero"}:
            raise RuntimeError(
                "active_part_track_3d.reference_q_mode must be 'optimized' or 'qzero', "
                f"got {reference_q_mode!r}"
            )
        try:
            track_indices = select_ref_transform_tracks(
                tracks_2d=tracks_2d,
                visibility_3d=visibility_3d,
                min_visible_frames=int(loss_cfg.min_visible_frames),
                min_motion_px=float(loss_cfg.min_motion_px),
                motion_score_power=float(loss_cfg.motion_score_power),
                max_tracks=int(loss_cfg.max_tracks),
            )
            if int(track_indices.shape[0]) < int(loss_cfg.min_bound_tracks):
                raise RuntimeError(
                    "active_part_track_3d ref_transform selected too few tracks: "
                    f"{track_indices.shape[0]} < {int(loss_cfg.min_bound_tracks)}"
                )
            reference_frames = _reference_frames(loss_cfg, num_frames)
            print(
                "[Optimization] active_part_track_3d ref_transform "
                f"selected={track_indices.shape[0]} active_link_id={int(active_link_ids[0])} "
                f"refs={reference_frames.tolist()} value={float(loss_cfg.value):.4g} "
                f"reference_q_mode={reference_q_mode}"
            )
            return {
                "mode": mode,
                "tracks": torch.as_tensor(tracks_3d, dtype=torch.float32, device=device),
                "visibility": torch.as_tensor(visibility_3d, dtype=torch.bool, device=device),
                "track_indices": torch.as_tensor(track_indices, dtype=torch.long, device=device),
                "reference_frames": torch.as_tensor(reference_frames, dtype=torch.long, device=device),
                "active_link_id": int(active_link_ids[0]),
                "value": float(loss_cfg.value),
                "exclude_same_frame": bool(loss_cfg.exclude_same_reference_frame),
                "reference_q_mode": reference_q_mode,
                "visibility_weighting": str(loss_cfg["visibility_weighting"]),
                "valid_frames": _selected_valid_frames(visibility_3d, track_indices),
            }
        except RuntimeError as exc:
            print(
                "[Optimization] active_part_track_3d ref_transform disabled for this phase: "
                f"{exc}",
                flush=True,
            )
            return None

    if mode != "surface_f0":
        raise RuntimeError(f"Unsupported active_part_track_3d.mode={mode!r}")

    try:
        faces, binding = _prepare_surface_binding(
            solver=solver,
            state0=state0,
            tracks_2d=tracks_2d,
            visibility=visibility_3d,
            active_link_ids=active_link_ids,
            sequence=sequence,
            loss_cfg=loss_cfg,
        )
    except RuntimeError as exc:
        message = str(exc)
        if not (
            message.startswith("Visible surface binding rejected all tracks")
            or message.startswith("Active-part surface binding selected too few tracks")
        ):
            raise
        print(
            "[Optimization] active_part_track_3d surface_f0 disabled for this phase: "
            f"{message}",
            flush=True,
        )
        return None
    track_indices = binding["track_indices"]
    canonical_frame = int(binding["canonical_bind_frame"])
    print(
        "[Optimization] active_part_track_3d surface_f0 "
        f"tracks={tracks_3d.shape[1]} bound={track_indices.shape[0]} "
        f"active_link_ids={active_link_ids.tolist()} binding_frame={canonical_frame} "
        f"value={float(loss_cfg.value):.4g}"
    )
    return {
        "mode": mode,
        "tracks": torch.as_tensor(tracks_3d, dtype=torch.float32, device=device),
        "visibility": torch.as_tensor(visibility_3d, dtype=torch.bool, device=device),
        "face_vertex_indices": torch.as_tensor(
            faces[binding["face_indices"]],
            dtype=torch.long,
            device=device,
        ),
        "barycentric": torch.as_tensor(binding["barycentric"], dtype=torch.float32, device=device),
        "track_indices": torch.as_tensor(track_indices, dtype=torch.long, device=device),
        "canonical_bind_frame": canonical_frame,
        "value": float(loss_cfg.value),
        "visibility_weighting": str(loss_cfg.visibility_weighting),
        "valid_frames": _selected_valid_frames(
            visibility_3d,
            track_indices,
            reference_frame=canonical_frame,
        ),
    }


def _prepare_surface_track(
    *,
    solver,
    state0: ObjectState,
    sequence: dict,
    active_link_ids: np.ndarray,
    active_hinge_indices: np.ndarray,
    active_slider_indices: np.ndarray,
    loss_cfg,
) -> dict:
    if float(loss_cfg.value) <= 0.0:
        raise RuntimeError("surface_track.enabled=true requires value > 0")
    mode = str(loss_cfg.mode)
    if mode not in {
        "pixel_reprojection",
        "pixel_displacement",
        "full_3d",
        "depth_scaled_reprojection",
        "source_o2o_3d",
        "source_o2o_3d_hard_per_link",
        "source_o2o_3d_full_motion_selection",
        "source_o2o_3d_root_motion_selection",
        "source_o2o_3d_source_active_binding",
        "source_soft_surface_flow_pixel",
        "source_soft_surface_flow_pixel_with_angle",
        "source_soft_surface_flow_pixel_with_decaying_angle",
        "source_pair_rotation_angle_3d",
        "source_pair_rotation_angle_3d_robust",
        "source_pair_translation_axis_3d_robust",
        "source_o2o_3d_frame0_active_binding",
        "source_o2o_pixel",
        "reference_transform_3d",
        "reference_transform_pixel",
        "rigid_rotation_3d",
        "rigid_rotation_angle_3d",
        "robust_rigid_rotation_angle_3d",
    }:
        raise RuntimeError(f"Unsupported surface_track.mode={mode!r}")
    if str(loss_cfg.visibility_weighting) != "uniform":
        raise RuntimeError(
            "surface_track.visibility_weighting must be 'uniform', "
            f"got {loss_cfg.visibility_weighting!r}"
        )
    pixel_displacement_ratio = float(loss_cfg.pixel_displacement_ratio)
    if pixel_displacement_ratio < 0.0:
        raise RuntimeError(
            "surface_track.pixel_displacement_ratio must be non-negative, "
            f"got {pixel_displacement_ratio}"
        )
    if pixel_displacement_ratio > 0.0 and mode != "pixel_reprojection":
        raise RuntimeError(
            "surface_track.pixel_displacement_ratio is supported only with "
            "mode='pixel_reprojection'"
        )

    num_frames = int(sequence["num_frames"])
    tracks_2d, visibility_2d = _require_track2d_arrays(sequence["track"], num_frames)
    visibility_3d = np.asarray(sequence["track"]["visibility_3d"], dtype=np.bool_)
    if visibility_3d.shape != tracks_2d.shape[:2]:
        raise RuntimeError(
            f"3D track visibility shape {visibility_3d.shape} does not match tracks {tracks_2d.shape}"
        )
    if not np.all(visibility_3d <= visibility_2d):
        raise RuntimeError("3D visibility must be a subset of 2D visibility")
    canonical_frame = int(loss_cfg.canonical_bind_frame)
    if canonical_frame != 0:
        raise RuntimeError("surface_track requires canonical_bind_frame=0")

    if mode in {
        "source_soft_surface_flow_pixel_with_angle",
        "source_soft_surface_flow_pixel_with_decaying_angle",
    }:
        soft_flow_cfg = deepcopy(loss_cfg)
        soft_flow_cfg.mode = "source_soft_surface_flow_pixel"
        angle_cfg = deepcopy(loss_cfg)
        if active_hinge_indices.shape == (1,) and active_slider_indices.size == 0:
            angle_cfg.mode = "source_pair_rotation_angle_3d_robust"
        elif active_slider_indices.shape == (1,) and active_hinge_indices.size == 0:
            angle_cfg.mode = "source_pair_translation_axis_3d_robust"
        else:
            raise RuntimeError(
                "Soft surface-flow with auxiliary requires exactly one active hinge or slider, "
                f"got hinges={active_hinge_indices.tolist()} "
                f"sliders={active_slider_indices.tolist()}"
            )
        angle_cfg.value = float(loss_cfg.angle_auxiliary_value)
        angle_cfg.max_tracks = int(loss_cfg.angle_auxiliary_max_tracks)
        if "angle_auxiliary_min_bound_tracks" in loss_cfg:
            angle_cfg.min_bound_tracks = int(loss_cfg.angle_auxiliary_min_bound_tracks)
        soft_flow = _prepare_surface_track(
            solver=solver,
            state0=state0,
            sequence=sequence,
            active_link_ids=active_link_ids,
            active_hinge_indices=active_hinge_indices,
            active_slider_indices=active_slider_indices,
            loss_cfg=soft_flow_cfg,
        )
        angle = None
        try:
            angle = _prepare_surface_track(
                solver=solver,
                state0=state0,
                sequence=sequence,
                active_link_ids=active_link_ids,
                active_hinge_indices=active_hinge_indices,
                active_slider_indices=active_slider_indices,
                loss_cfg=angle_cfg,
            )
        except RuntimeError as error:
            allow_unavailable = (
                "disable_angle_auxiliary_without_active_candidates" in loss_cfg
                and bool(loss_cfg.disable_angle_auxiliary_without_active_candidates)
            )
            if not allow_unavailable or str(error) != (
                "Source-aware surface tracking rejected all candidate tracks"
            ):
                raise
            print(
                "[Optimization] angle auxiliary unavailable: "
                "zero active-link track candidates; disabling auxiliary",
                flush=True,
            )
        if angle is None:
            common_valid_frames = list(soft_flow["valid_frames"])
        else:
            common_valid_frames = sorted(
                set(soft_flow["valid_frames"]).intersection(angle["valid_frames"])
            )
            if not common_valid_frames:
                raise RuntimeError(
                    "Soft surface-flow and angle observations have no common supervised frame"
                )
        require_full_frame_coverage = (
            bool(loss_cfg.require_full_frame_coverage)
            if "require_full_frame_coverage" in loss_cfg
            else True
        )
        if (
            angle is not None
            and require_full_frame_coverage
            and soft_flow["valid_frames"] != angle["valid_frames"]
        ):
            raise RuntimeError(
                "Soft surface-flow and angle observations must supervise identical frames"
            )
        prepared = {
            "mode": mode,
            "value": float(loss_cfg.value),
            "soft_flow": soft_flow,
            "angle_auxiliary_available": angle is not None,
            "valid_frames": common_valid_frames,
        }
        if angle is not None:
            prepared["angle"] = angle
        object_init_gauge_value = float(loss_cfg.object_init_gauge_value)
        if object_init_gauge_value < 0.0:
            raise RuntimeError("Object-init q gauge weight must be non-negative")
        prepared["object_init_gauge_value"] = object_init_gauge_value
        if active_hinge_indices.shape == (1,):
            active_joint_index = int(active_hinge_indices[0])
            active_joint_type = "hinge"
            joint_values = state0.hinge
        else:
            active_joint_index = int(active_slider_indices[0])
            active_joint_type = "slider"
            joint_values = state0.slider
        if joint_values.ndim != 2 or active_joint_index >= int(joint_values.shape[1]):
            raise RuntimeError(
                f"Invalid active {active_joint_type} index {active_joint_index} for state shape "
                f"{tuple(joint_values.shape)}"
            )
        prepared["object_init_joint_type"] = active_joint_type
        prepared["object_init_joint_index"] = active_joint_index
        prepared["object_init_joint"] = joint_values[0, active_joint_index].detach()
        if object_init_gauge_value > 0.0:
            print(
                "[Optimization] surface-track object-init q gauge "
                f"value={object_init_gauge_value:.4g} "
                f"q={float(prepared['object_init_joint'].item()):.6g}"
            )
        object_init_q0_anchor_value = float(loss_cfg.object_init_q0_anchor_value)
        if object_init_q0_anchor_value < 0.0:
            raise RuntimeError("Object-init q0 anchor weight must be non-negative")
        prepared["object_init_q0_anchor_value"] = object_init_q0_anchor_value
        if object_init_q0_anchor_value > 0.0:
            print(
                "[Optimization] surface-track object-init q0 anchor "
                f"value={object_init_q0_anchor_value:.4g} "
                f"q={float(prepared['object_init_joint'].item()):.6g}"
            )
        if "sync_initialization" in loss_cfg and str(loss_cfg.sync_initialization) != "none":
            if angle is None:
                raise RuntimeError(
                    "Pairwise synchronization requires an available angle auxiliary"
                )
            sync_mode = str(loss_cfg.sync_initialization)
            if sync_mode not in {"l2", "huber"}:
                raise RuntimeError(
                    "surface_track.sync_initialization must be 'none', 'l2', or 'huber', "
                    f"got {sync_mode!r}"
                )
            if "sync_edge_weighting" not in loss_cfg:
                raise RuntimeError("surface_track.sync_edge_weighting is required with sync_initialization")
            if "sync_huber_delta" not in loss_cfg:
                raise RuntimeError("surface_track.sync_huber_delta is required with sync_initialization")
            if "sync_smooth_joint" not in loss_cfg:
                raise RuntimeError("surface_track.sync_smooth_joint is required with sync_initialization")
            active_joint_index = int(angle["active_joint_index"])
            active_joint_type = str(angle["active_joint_type"])
            typed_joint_index = -1
            joint_limit = None
            for joint_info, bounds in zip(solver.joint_infos, solver.joint_limits):
                if str(joint_info["joint_type"]) != active_joint_type:
                    continue
                typed_joint_index += 1
                if typed_joint_index == active_joint_index:
                    joint_limit = bounds
                    break
            if joint_limit is None:
                raise RuntimeError(
                    f"Missing CAD joint limit for synchronized {active_joint_type} "
                    f"index {active_joint_index}"
                )
            lower_q, upper_q = float(joint_limit[0]), float(joint_limit[1])
            sync_q, sync_diagnostics = synchronize_pairwise_joint_angles(
                source_frames=angle["pair_source_frames"].detach().cpu().numpy(),
                target_frames=angle["pair_target_frames"].detach().cpu().numpy(),
                observed_angles=angle["observed_pair_joint_deltas"].detach().cpu().numpy(),
                observed_rmses=angle["observed_pair_rmses"].detach().cpu().numpy(),
                num_frames=num_frames,
                anchor_q=float(prepared["object_init_joint"].item()),
                lower_q=lower_q,
                upper_q=upper_q,
                mode=sync_mode,
                edge_weighting=str(loss_cfg.sync_edge_weighting),
                huber_delta=float(loss_cfg.sync_huber_delta),
                smooth_joint=float(loss_cfg.sync_smooth_joint),
            )
            prepared["sync_joint_values"] = torch.as_tensor(
                sync_q,
                dtype=torch.float32,
                device=solver.device,
            )
            prepared["sync_joint_type"] = active_joint_type
            prepared["sync_joint_index"] = active_joint_index
            prepared["sync_diagnostics"] = sync_diagnostics
            print(
                "[Optimization] surface-track pairwise q synchronization "
                f"mode={sync_mode} weighting={sync_diagnostics['edge_weighting']} "
                f"edges={sync_diagnostics['edge_count']} "
                f"edge_rmse={sync_diagnostics['edge_residual_rmse']:.6g}",
                flush=True,
            )
        if mode == "source_soft_surface_flow_pixel_with_decaying_angle":
            angle_end_value = float(loss_cfg.angle_auxiliary_end_value)
            if angle_end_value < 0.0 or angle_end_value >= float(loss_cfg.angle_auxiliary_value):
                raise RuntimeError(
                    "Decaying angle auxiliary end value must be non-negative and below its start"
                )
            decay_start_ratio = float(loss_cfg.angle_auxiliary_decay_start_ratio)
            if not 0.0 <= decay_start_ratio < 1.0:
                raise RuntimeError(
                    "Decaying angle auxiliary start ratio must be in [0, 1)"
                )
            prepared["angle_auxiliary_start_value"] = float(loss_cfg.angle_auxiliary_value)
            prepared["angle_auxiliary_end_value"] = angle_end_value
            prepared["angle_auxiliary_decay_start_ratio"] = decay_start_ratio
            prepared["angle_auxiliary_current_value"] = (
                float(loss_cfg.angle_auxiliary_value) if angle is not None else 0.0
            )
        return prepared

    if mode in {
        "source_o2o_3d",
        "source_o2o_3d_hard_per_link",
        "source_o2o_3d_full_motion_selection",
        "source_o2o_3d_root_motion_selection",
        "source_o2o_3d_source_active_binding",
        "source_soft_surface_flow_pixel",
        "source_pair_rotation_angle_3d",
        "source_pair_rotation_angle_3d_robust",
        "source_pair_translation_axis_3d_robust",
        "source_o2o_3d_frame0_active_binding",
        "source_o2o_pixel",
    }:
        if active_link_ids.shape != (1,):
            raise RuntimeError(
                "surface_track mode='source_o2o_3d' requires exactly one active link, "
                f"got {active_link_ids.tolist()}"
            )
        active_joint_count = int(active_hinge_indices.size + active_slider_indices.size)
        if active_joint_count != 1:
            raise RuntimeError(
                "source-aware surface tracking requires exactly one active hinge or slider, "
                f"got hinges={active_hinge_indices.tolist()} "
                f"sliders={active_slider_indices.tolist()}"
            )
        if mode in {"source_pair_rotation_angle_3d", "source_pair_rotation_angle_3d_robust"}:
            if active_hinge_indices.shape != (1,) or active_slider_indices.size != 0:
                raise RuntimeError(f"surface_track mode={mode!r} requires exactly one active hinge")
        if mode == "source_pair_translation_axis_3d_robust":
            if active_slider_indices.shape != (1,) or active_hinge_indices.size != 0:
                raise RuntimeError(f"surface_track mode={mode!r} requires exactly one active slider")
        tracks_3d = None
        if mode != "source_soft_surface_flow_pixel":
            tracks_3d, required_visibility = _require_track3d_arrays(
                sequence["track"],
                num_frames,
            )
            if not np.array_equal(required_visibility, visibility_3d):
                raise RuntimeError(
                    "surface_track visibility changed while loading source-aware 3D observations"
                )

        source_frames = np.asarray(
            sequence["track"]["point_source_frame"],
            dtype=np.int64,
        )
        num_tracks = int(tracks_2d.shape[1])
        if source_frames.shape != (num_tracks,):
            raise RuntimeError(
                "surface_track point_source_frame must have shape "
                f"{(num_tracks,)}, got {source_frames.shape}"
            )
        if np.any(source_frames < 0) or np.any(source_frames >= num_frames):
            raise RuntimeError(
                "surface_track point_source_frame contains indices outside the sequence"
            )
        source_window_radius = int(loss_cfg.source_window_radius)
        if source_window_radius <= 0:
            raise RuntimeError("surface_track.source_window_radius must be positive")

        track_ids = np.arange(num_tracks, dtype=np.int64)
        frame_ids = np.arange(num_frames, dtype=np.int64)[:, None]
        source_points_2d = tracks_2d[source_frames, track_ids]
        source_valid = visibility_2d[source_frames, track_ids]
        source_valid &= np.isfinite(source_points_2d).all(axis=-1)
        if mode == "source_soft_surface_flow_pixel":
            source_points_3d = None
            target_valid = visibility_2d.copy()
            target_valid &= np.isfinite(tracks_2d).all(axis=-1)
        else:
            source_points_3d = tracks_3d[source_frames, track_ids]
            source_valid &= visibility_3d[source_frames, track_ids]
            source_valid &= np.isfinite(source_points_3d).all(axis=-1)
            source_valid &= source_points_3d[:, 2] > 1.0e-6
            target_valid = visibility_3d.copy()
            target_valid &= np.isfinite(tracks_3d).all(axis=-1)
            target_valid &= tracks_3d[..., 2] > 1.0e-6
        pair_valid = target_valid & source_valid[None]
        pair_valid &= np.abs(frame_ids - source_frames[None]) <= source_window_radius
        pair_valid &= frame_ids != source_frames[None]

        visible_counts = pair_valid.sum(axis=0).astype(np.int32)
        if mode == "source_o2o_3d_root_motion_selection":
            internal_state = solver._to_internal_state(state0).detach()
            root_transforms = _link_camera_transforms(
                solver=solver,
                eval_state=internal_state,
                frame_indices=list(range(num_frames)),
                active_link_id=int(active_link_ids[0]),
                zero_joints=True,
                device=solver.device,
            )
            root_local = torch.einsum(
                "tij,tnj->tni",
                torch.linalg.inv(root_transforms),
                F.pad(
                    torch.as_tensor(tracks_3d, dtype=torch.float32, device=solver.device),
                    (0, 1),
                    value=1.0,
                ),
            )[..., :3]
            root_local = root_local.detach().cpu().numpy()
            source_root_local = root_local[source_frames, track_ids]
            displacement = np.linalg.norm(
                root_local - source_root_local[None],
                axis=-1,
            )
        else:
            displacement = np.linalg.norm(
                tracks_2d - source_points_2d[None],
                axis=-1,
            )
        if mode == "source_o2o_3d_full_motion_selection":
            motion_valid = target_valid & source_valid[None]
            motion_valid &= frame_ids != source_frames[None]
            motion_horizon = "full"
        else:
            motion_valid = pair_valid
            motion_horizon = "local"
        displacement = np.where(motion_valid, displacement, 0.0)
        motion_score = displacement.max(axis=0).astype(np.float32, copy=False)
        source_active = None
        source_link_ids = None
        if mode in {
            "source_o2o_3d_hard_per_link",
            "source_o2o_3d_source_active_binding",
            "source_pair_rotation_angle_3d",
            "source_pair_rotation_angle_3d_robust",
            "source_pair_translation_axis_3d_robust",
        }:
            image_frames = sequence["image_frames"]
            if not image_frames:
                raise RuntimeError("Source-frame CAD-link binding requires loaded images")
            image_height, image_width = image_frames[0].shape[:2]
            intrinsics = np.asarray(sequence["camera"]["intrinsics"], dtype=np.float32)
            if intrinsics.shape == (3, 3):
                intrinsics = np.repeat(intrinsics[None], num_frames, axis=0)
            elif intrinsics.shape != (num_frames, 3, 3):
                raise RuntimeError(
                    "Source-frame CAD-link binding requires per-frame intrinsics"
                )
            unique_sources = np.unique(source_frames)
            with torch.no_grad():
                source_state = solver._to_internal_state(state0).detach().select(
                    unique_sources.tolist()
                )
                source_vertices_world = solver._verts_world_batch_from_state(source_state)
                source_vertices_cam = solver._transform_world_to_camera_points(
                    source_vertices_world
                ).detach().cpu().numpy()
            faces = solver.tensor_asset.faces.detach().cpu().numpy().astype(np.int64)
            face_link_ids = compute_face_link_ids(solver.tensor_asset)
            active_links = set(int(link_id) for link_id in active_link_ids.tolist())
            radius = max(int(loss_cfg.visible_binding_window_radius_px), 0)
            if mode == "source_o2o_3d_hard_per_link":
                # A CoTracker query remains attached to one rigid CAD link over
                # time.  Bind it where that query originates; different tracks
                # need not share the same source frame or the same link.
                source_link_ids = np.full(num_tracks, -1, dtype=np.int64)
            else:
                source_active = np.zeros(num_tracks, dtype=np.bool_)
            for source_position, source_frame in enumerate(unique_sources.tolist()):
                _, link_map, _ = rasterize_visible_faces(
                    vertices=source_vertices_cam[source_position],
                    faces=faces,
                    face_link_ids=face_link_ids,
                    K=intrinsics[source_frame],
                    image_height=int(image_height),
                    image_width=int(image_width),
                    device=solver.device,
                )
                source_track_ids = np.flatnonzero(source_frames == int(source_frame))
                for track_id in source_track_ids.tolist():
                    if not bool(source_valid[track_id]):
                        continue
                    u, v = source_points_2d[track_id]
                    x, y = int(round(float(u))), int(round(float(v)))
                    if x < 0 or y < 0 or x >= image_width or y >= image_height:
                        continue
                    x0, x1 = max(x - radius, 0), min(x + radius, image_width - 1)
                    y0, y1 = max(y - radius, 0), min(y + radius, image_height - 1)
                    links = link_map[y0 : y1 + 1, x0 : x1 + 1]
                    if source_link_ids is None:
                        source_active[track_id] = bool(
                            np.isin(links, list(active_links)).any()
                        )
                        continue
                    valid_links = links >= 0
                    if not np.any(valid_links):
                        continue
                    yy, xx = np.mgrid[y0 : y1 + 1, x0 : x1 + 1]
                    distance_squared = (
                        (xx.astype(np.float32) - float(u)) ** 2
                        + (yy.astype(np.float32) - float(v)) ** 2
                    )
                    distance_squared = np.where(valid_links, distance_squared, np.inf)
                    local_y, local_x = np.unravel_index(
                        int(np.argmin(distance_squared)),
                        distance_squared.shape,
                    )
                    source_link_ids[track_id] = int(links[local_y, local_x])
            motion_horizon = (
                "source_frame_hard_per_link_binding"
                if source_link_ids is not None
                else "source_frame_active_link_binding"
            )

        if mode == "source_o2o_3d_frame0_active_binding":
            _, binding = _prepare_surface_binding(
                solver=solver,
                state0=state0,
                tracks_2d=tracks_2d,
                visibility=visibility_3d,
                active_link_ids=active_link_ids,
                sequence=sequence,
                loss_cfg=loss_cfg,
            )
            track_indices = binding["track_indices"]
            motion_horizon = "frame0_active_link_binding"
        else:
            min_visible_frames = int(loss_cfg.min_visible_frames)
            if (
                "cap_min_visible_frames_at_source_target_pairs" in loss_cfg
                and bool(loss_cfg.cap_min_visible_frames_at_source_target_pairs)
            ):
                if num_frames <= 1:
                    raise RuntimeError(
                        "Source-aware surface tracking requires at least two frames"
                    )
                min_visible_frames = min(min_visible_frames, num_frames - 1)
            valid = visible_counts >= min_visible_frames
            valid &= motion_score >= float(loss_cfg.min_motion_px)
            if source_active is not None:
                valid &= source_active
            if source_link_ids is not None:
                valid &= source_link_ids >= 0
            candidate_ids = np.flatnonzero(valid).astype(np.int64, copy=False)
            if candidate_ids.size == 0:
                raise RuntimeError("Source-aware surface tracking rejected all candidate tracks")

            score = np.clip(visible_counts[candidate_ids].astype(np.float32), 1.0, None)
            if float(loss_cfg.motion_score_power) > 0.0:
                score *= np.power(
                    np.clip(motion_score[candidate_ids], 1.0e-6, None),
                    float(loss_cfg.motion_score_power),
                )
            max_tracks = int(loss_cfg.max_tracks)
            candidate_sources = source_frames[candidate_ids]
            unique_candidate_sources = np.unique(candidate_sources)
            if max_tracks > 0:
                quota = int(np.ceil(max_tracks / unique_candidate_sources.size))
                balanced = []
                for source_frame in unique_candidate_sources.tolist():
                    positions = np.flatnonzero(candidate_sources == int(source_frame))
                    order = np.argsort(-score[positions], kind="stable")
                    balanced.extend(positions[order[:quota]].tolist())
                balanced = np.asarray(balanced, dtype=np.int64)
                order = np.argsort(-score[balanced], kind="stable")[:max_tracks]
                selected_positions = balanced[order]
            else:
                selected_positions = np.argsort(-score, kind="stable")
            track_indices = candidate_ids[selected_positions]
        if int(track_indices.shape[0]) < int(loss_cfg.min_bound_tracks):
            raise RuntimeError(
                "Source-aware surface tracking selected too few tracks: "
                f"{track_indices.shape[0]} < {int(loss_cfg.min_bound_tracks)}"
            )

        selected_sources = source_frames[track_indices]
        require_all_source_frames = (
            bool(loss_cfg.require_all_source_frames)
            if "require_all_source_frames" in loss_cfg
            else True
        )
        if (
            mode != "source_o2o_3d_frame0_active_binding"
            and require_all_source_frames
            and not np.array_equal(np.unique(selected_sources), unique_candidate_sources)
        ):
            raise RuntimeError(
                "Source-balanced track selection did not retain every CoTracker source frame"
            )
        selected_pair_valid = pair_valid[:, track_indices]
        valid_frames = np.flatnonzero(selected_pair_valid.any(axis=1)).astype(np.int64)
        require_full_frame_coverage = (
            bool(loss_cfg.require_full_frame_coverage)
            if "require_full_frame_coverage" in loss_cfg
            else True
        )
        if require_full_frame_coverage and valid_frames.size != num_frames:
            missing = np.flatnonzero(~selected_pair_valid.any(axis=1)).astype(np.int64)
            raise RuntimeError(
                "Source-aware surface tracking leaves frames without local pairs: "
                f"{missing.tolist()}"
            )
        unique_sources, source_lookup = np.unique(selected_sources, return_inverse=True)
        selected_link_ids = None
        if source_link_ids is not None:
            selected_link_ids = source_link_ids[track_indices]
            selected_active_count = int(np.isin(selected_link_ids, list(active_links)).sum())
            if selected_active_count == 0:
                raise RuntimeError(
                    "Hard per-link source binding selected no active-link tracks"
                )
            link_ids, link_counts = np.unique(selected_link_ids, return_counts=True)
            print(
                "[Optimization] hard per-link source binding "
                f"link_counts={dict(zip(link_ids.tolist(), link_counts.tolist()))} "
                f"active_tracks={selected_active_count}"
            )
        print(
            "[Optimization] surface_track source_o2o_3d "
            f"tracks={num_tracks} selected={track_indices.shape[0]} "
            f"sources={unique_sources.shape[0]} window=+/-{source_window_radius} "
            f"motion_horizon={motion_horizon} "
            f"pairs={int(selected_pair_valid.sum())} "
            f"active_link_id={int(active_link_ids[0])} value={float(loss_cfg.value):.4g}"
        )
        prepared = {
            "mode": mode,
            "track_indices": torch.as_tensor(
                track_indices,
                dtype=torch.long,
                device=solver.device,
            ),
            "pixels": torch.as_tensor(
                tracks_2d[:, track_indices],
                dtype=torch.float32,
                device=solver.device,
            ),
            "intrinsics": torch.as_tensor(
                np.asarray(sequence["camera"]["intrinsics"], dtype=np.float32),
                dtype=torch.float32,
                device=solver.device,
            ),
            "source_points_2d": torch.as_tensor(
                source_points_2d[track_indices],
                dtype=torch.float32,
                device=solver.device,
            ),
            "pair_valid": torch.as_tensor(
                selected_pair_valid,
                dtype=torch.bool,
                device=solver.device,
            ),
            "source_frames": torch.as_tensor(
                unique_sources,
                dtype=torch.long,
                device=solver.device,
            ),
            "source_lookup": torch.as_tensor(
                source_lookup,
                dtype=torch.long,
                device=solver.device,
            ),
            "active_link_id": int(active_link_ids[0]),
            "value": float(loss_cfg.value),
            "source_window_radius": source_window_radius,
            "valid_frames": valid_frames.tolist(),
        }
        if selected_link_ids is not None:
            prepared["track_link_ids"] = torch.as_tensor(
                selected_link_ids,
                dtype=torch.long,
                device=solver.device,
            )
        if tracks_3d is not None and source_points_3d is not None:
            prepared["points_3d"] = torch.as_tensor(
                tracks_3d[:, track_indices],
                dtype=torch.float32,
                device=solver.device,
            )
            prepared["source_points_3d"] = torch.as_tensor(
                source_points_3d[track_indices],
                dtype=torch.float32,
                device=solver.device,
            )
        if mode == "source_soft_surface_flow_pixel":
            soft_binding_gradient = str(loss_cfg.soft_binding_gradient)
            if soft_binding_gradient not in {"full", "detached"}:
                raise RuntimeError(
                    "Soft surface-flow binding gradient must be 'full' or 'detached', "
                    f"got {soft_binding_gradient!r}"
                )
            soft_surface_scope = str(loss_cfg.soft_surface_scope)
            if soft_surface_scope not in {"active_link", "full_object"}:
                raise RuntimeError(
                    "Soft surface-flow scope must be 'active_link' or 'full_object', "
                    f"got {soft_surface_scope!r}"
                )
            soft_surface_sampling = str(loss_cfg.soft_surface_sampling)
            if soft_surface_sampling not in {"vertices", "face_centroids"}:
                raise RuntimeError(
                    "Soft surface-flow sampling must be 'vertices' or 'face_centroids', "
                    f"got {soft_surface_sampling!r}"
                )
            soft_surface_link_sampling = str(loss_cfg.soft_surface_link_sampling)
            if soft_surface_link_sampling not in {"global_area", "equal_links"}:
                raise RuntimeError(
                    "Soft surface-flow link sampling must be 'global_area' or 'equal_links', "
                    f"got {soft_surface_link_sampling!r}"
                )
            if (
                soft_surface_sampling != "face_centroids"
                and soft_surface_link_sampling != "global_area"
            ):
                raise RuntimeError(
                    "Per-link soft surface sampling requires soft_surface_sampling='face_centroids'"
                )
            faces = solver.tensor_asset.faces.detach().cpu().numpy().astype(np.int64)
            face_link_ids = compute_face_link_ids(solver.tensor_asset)
            if soft_surface_scope == "active_link":
                surface_face_mask = face_link_ids == int(active_link_ids[0])
            else:
                surface_face_mask = face_link_ids >= 0
            surface_faces = faces[surface_face_mask]
            surface_face_link_ids = face_link_ids[surface_face_mask]
            prepared["soft_surface_scope"] = soft_surface_scope
            prepared["soft_surface_sampling"] = soft_surface_sampling
            prepared["soft_surface_link_sampling"] = soft_surface_link_sampling
            internal_state = solver._to_internal_state(state0).detach()
            reference_vertices_world = solver._verts_world_batch_from_state(
                internal_state.select([0])
            )
            reference_vertices_cam_all = solver._transform_world_to_camera_points(
                reference_vertices_world
            )[0]
            if soft_surface_sampling == "vertices":
                surface_vertex_indices = np.unique(surface_faces.reshape(-1))
                if surface_vertex_indices.size < 3:
                    raise RuntimeError("Soft surface flow requires at least three surface vertices")
                if surface_vertex_indices.size > 512:
                    positions = np.linspace(
                        0,
                        surface_vertex_indices.size - 1,
                        512,
                    ).astype(np.int64)
                    surface_vertex_indices = surface_vertex_indices[positions]
                prepared["surface_vertex_indices"] = torch.as_tensor(
                    surface_vertex_indices,
                    dtype=torch.long,
                    device=solver.device,
                )
                reference_surface_cam = reference_vertices_cam_all[surface_vertex_indices]
            else:
                reference_vertices_np = (
                    reference_vertices_cam_all.detach().cpu().numpy().astype(np.float32, copy=False)
                )
                triangles = reference_vertices_np[surface_faces]
                face_areas = 0.5 * np.linalg.norm(
                    np.cross(
                        triangles[:, 1] - triangles[:, 0],
                        triangles[:, 2] - triangles[:, 0],
                    ),
                    axis=-1,
                )
                valid_faces = np.isfinite(face_areas) & (face_areas > 1.0e-12)
                surface_faces = surface_faces[valid_faces]
                surface_face_link_ids = surface_face_link_ids[valid_faces]
                face_areas = face_areas[valid_faces]
                if surface_faces.shape[0] < 3:
                    raise RuntimeError("Soft surface flow requires at least three valid faces")
                sample_count = min(512, int(surface_faces.shape[0]))
                if soft_surface_link_sampling == "global_area":
                    sampled_positions = _area_stratified_face_positions(
                        face_areas,
                        sample_count,
                    )
                else:
                    link_ids = np.unique(surface_face_link_ids)
                    link_capacities = np.asarray(
                        [(surface_face_link_ids == link_id).sum() for link_id in link_ids],
                        dtype=np.int64,
                    )
                    link_allocations = np.minimum(
                        link_capacities,
                        sample_count // link_ids.size,
                    )
                    remaining = sample_count - int(link_allocations.sum())
                    while remaining > 0:
                        available = np.flatnonzero(link_allocations < link_capacities)
                        if available.size == 0:
                            raise RuntimeError(
                                "Unable to allocate the requested per-link face samples"
                            )
                        take = available[:remaining]
                        link_allocations[take] += 1
                        remaining -= int(take.size)
                    sampled_by_link = []
                    for link_id, link_count in zip(
                        link_ids.tolist(),
                        link_allocations.tolist(),
                    ):
                        link_positions = np.flatnonzero(surface_face_link_ids == int(link_id))
                        selected_local = _area_stratified_face_positions(
                            face_areas[link_positions],
                            int(link_count),
                        )
                        sampled_by_link.append(link_positions[selected_local])
                    sampled_positions = np.concatenate(sampled_by_link)
                sampled_faces = surface_faces[sampled_positions]
                sampled_faces_t = torch.as_tensor(
                    sampled_faces,
                    dtype=torch.long,
                    device=solver.device,
                )
                prepared["surface_face_vertex_indices"] = sampled_faces_t
                reference_surface_cam = reference_vertices_cam_all[sampled_faces_t].mean(dim=1)
                sampled_link_ids, sampled_link_counts = np.unique(
                    surface_face_link_ids[sampled_positions],
                    return_counts=True,
                )
                print(
                    "[Optimization] soft surface samples "
                    f"scope={soft_surface_scope} sampling={soft_surface_sampling} "
                    f"link_sampling={soft_surface_link_sampling} "
                    "link_counts="
                    f"{dict(zip(sampled_link_ids.tolist(), sampled_link_counts.tolist()))}"
                )
            if soft_surface_scope == "active_link":
                reference_transform = _link_camera_transforms(
                    solver=solver,
                    eval_state=internal_state,
                    frame_indices=[0],
                    active_link_id=int(active_link_ids[0]),
                    zero_joints=False,
                    device=solver.device,
                )[0]
                prepared["active_vertices_local"] = torch.einsum(
                    "ij,nj->ni",
                    torch.linalg.inv(reference_transform),
                    F.pad(reference_surface_cam, (0, 1), value=1.0),
                )[..., :3].detach()
            prepared["soft_binding_temperature_px"] = max(
                float(loss_cfg.visible_binding_window_radius_px),
                1.0,
            )
            prepared["soft_binding_gradient"] = soft_binding_gradient
            soft_surface_residual = str(loss_cfg.soft_surface_residual)
            if soft_surface_residual not in {"flow", "target_reprojection"}:
                raise RuntimeError(
                    "Soft surface residual must be 'flow' or 'target_reprojection', "
                    f"got {soft_surface_residual!r}"
                )
            prepared["soft_surface_residual"] = soft_surface_residual
            object_init_q0_anchor_value = float(loss_cfg.object_init_q0_anchor_value)
            if object_init_q0_anchor_value < 0.0:
                raise RuntimeError("Object-init q0 anchor weight must be non-negative")
            if active_hinge_indices.shape == (1,):
                active_joint_type = "hinge"
                active_joint_index = int(active_hinge_indices[0])
                joint_values = state0.hinge
            else:
                active_joint_type = "slider"
                active_joint_index = int(active_slider_indices[0])
                joint_values = state0.slider
            if joint_values.ndim != 2 or active_joint_index >= int(joint_values.shape[1]):
                raise RuntimeError(
                    f"Invalid active {active_joint_type} index {active_joint_index} for state shape "
                    f"{tuple(joint_values.shape)}"
                )
            prepared["object_init_gauge_value"] = 0.0
            prepared["object_init_q0_anchor_value"] = object_init_q0_anchor_value
            prepared["object_init_joint_type"] = active_joint_type
            prepared["object_init_joint_index"] = active_joint_index
            prepared["object_init_joint"] = joint_values[0, active_joint_index].detach()
            if object_init_q0_anchor_value > 0.0:
                print(
                    "[Optimization] surface-track object-init q0 anchor "
                    f"value={object_init_q0_anchor_value:.4g} "
                    f"q={float(prepared['object_init_joint'].item()):.6g}"
                )
        if mode in {
            "source_pair_rotation_angle_3d",
            "source_pair_rotation_angle_3d_robust",
            "source_pair_translation_axis_3d_robust",
        }:
            internal_state = solver._to_internal_state(state0).detach()
            reference_transforms = _link_camera_transforms(
                solver=solver,
                eval_state=internal_state,
                frame_indices=list(range(num_frames)),
                active_link_id=int(active_link_ids[0]),
                zero_joints=False,
                device=solver.device,
            )
            observed_root_local = torch.einsum(
                "tij,tnj->tni",
                torch.linalg.inv(reference_transforms),
                F.pad(
                    torch.as_tensor(
                        tracks_3d[:, track_indices],
                        dtype=torch.float32,
                        device=solver.device,
                    ),
                    (0, 1),
                    value=1.0,
                ),
            )[..., :3].detach().cpu().numpy()

            epsilon = 1.0e-3
            epsilon_hinge = internal_state.hinge.detach().clone()
            epsilon_slider = internal_state.slider.detach().clone()
            if mode == "source_pair_translation_axis_3d_robust":
                active_joint_type = "slider"
                active_joint_index = int(active_slider_indices[0])
                epsilon_slider[:, active_joint_index] = epsilon
            else:
                active_joint_type = "hinge"
                active_joint_index = int(active_hinge_indices[0])
                epsilon_hinge[:, active_joint_index] = epsilon
            epsilon_state = internal_state.with_joints(
                hinge=epsilon_hinge,
                slider=epsilon_slider,
            )
            epsilon_transform = _link_camera_transforms(
                solver=solver,
                eval_state=epsilon_state,
                frame_indices=[0],
                active_link_id=int(active_link_ids[0]),
                zero_joints=False,
                device=solver.device,
            )[0]
            positive_delta = (
                torch.linalg.inv(reference_transforms[0]) @ epsilon_transform
            ).detach().cpu().numpy()
            if active_joint_type == "hinge":
                positive_rotation = positive_delta[:3, :3]
                positive_axis = np.array(
                    [
                        positive_rotation[2, 1] - positive_rotation[1, 2],
                        positive_rotation[0, 2] - positive_rotation[2, 0],
                        positive_rotation[1, 0] - positive_rotation[0, 1],
                    ],
                    dtype=np.float64,
                )
            else:
                positive_axis = np.asarray(positive_delta[:3, 3], dtype=np.float64)
            positive_axis_norm = float(np.linalg.norm(positive_axis))
            if not np.isfinite(positive_axis_norm) or positive_axis_norm <= 1.0e-8:
                raise RuntimeError(f"Could not resolve the positive CAD {active_joint_type} axis")
            positive_axis /= positive_axis_norm
            positive_axis_scale = positive_axis_norm / epsilon

            pair_sources = []
            pair_targets = []
            observed_joint_deltas = []
            observed_rmses = []
            for source_frame in unique_sources.tolist():
                source_mask = selected_sources == int(source_frame)
                target_start = max(int(source_frame) - source_window_radius, 0)
                target_end = min(int(source_frame) + source_window_radius + 1, num_frames)
                for target_frame in range(target_start, target_end):
                    valid = selected_pair_valid[target_frame] & source_mask
                    if int(valid.sum()) < 3:
                        continue
                    robust = mode in {
                        "source_pair_rotation_angle_3d_robust",
                        "source_pair_translation_axis_3d_robust",
                    }
                    rotation, translation, _, rmse = fit_kabsch_rotation(
                        observed_root_local[int(source_frame), valid],
                        observed_root_local[target_frame, valid],
                        trim_fraction=(
                            float(loss_cfg.kabsch_trim_fraction) if robust else 1.0
                        ),
                        trim_iterations=(
                            int(loss_cfg.kabsch_trim_iterations) if robust else 0
                        ),
                    )
                    if active_joint_type == "hinge":
                        cosine = float(np.clip((np.trace(rotation) - 1.0) / 2.0, -1.0, 1.0))
                        rotation_sine_axis = np.array(
                            [
                                rotation[2, 1] - rotation[1, 2],
                                rotation[0, 2] - rotation[2, 0],
                                rotation[1, 0] - rotation[0, 1],
                            ],
                            dtype=np.float64,
                        ) / 2.0
                        sine = float(np.dot(rotation_sine_axis, positive_axis))
                        observed_joint_delta = float(np.arctan2(sine, cosine))
                    else:
                        observed_joint_delta = float(
                            np.dot(translation, positive_axis) / positive_axis_scale
                        )
                    pair_sources.append(int(source_frame))
                    pair_targets.append(target_frame)
                    observed_joint_deltas.append(observed_joint_delta)
                    observed_rmses.append(rmse)
            covered_targets = np.unique(pair_targets)
            if covered_targets.size == 0:
                raise RuntimeError("Source-pair joint observations rejected every Kabsch pair")
            require_full_frame_coverage = (
                bool(loss_cfg.require_full_frame_coverage)
                if "require_full_frame_coverage" in loss_cfg
                else True
            )
            if require_full_frame_coverage and not np.array_equal(covered_targets, np.arange(num_frames)):
                missing = np.setdiff1d(np.arange(num_frames), covered_targets)
                raise RuntimeError(
                    "Source-pair joint observations leave frames uncovered: "
                    f"{missing.tolist()}"
                )
            prepared["valid_frames"] = covered_targets.astype(np.int64).tolist()
            prepared["pair_source_frames"] = torch.as_tensor(
                pair_sources,
                dtype=torch.long,
                device=solver.device,
            )
            prepared["pair_target_frames"] = torch.as_tensor(
                pair_targets,
                dtype=torch.long,
                device=solver.device,
            )
            prepared["observed_pair_joint_deltas"] = torch.as_tensor(
                observed_joint_deltas,
                dtype=torch.float32,
                device=solver.device,
            )
            prepared["observed_pair_rmses"] = torch.as_tensor(
                observed_rmses,
                dtype=torch.float32,
                device=solver.device,
            )
            prepared["active_joint_type"] = active_joint_type
            prepared["active_joint_index"] = active_joint_index
            angle_residual = str(loss_cfg.angle_residual)
            if angle_residual not in {"l1", "l2", "huber"}:
                raise RuntimeError(
                    "Source-pair angle residual must be 'l1', 'l2', or 'huber', "
                    f"got {angle_residual!r}"
                )
            prepared["angle_residual"] = angle_residual
            angle_huber_delta = float(loss_cfg.angle_huber_delta)
            if angle_huber_delta <= 0.0:
                raise RuntimeError(
                    "Source-pair angle Huber delta must be positive, "
                    f"got {angle_huber_delta}"
                )
            prepared["angle_huber_delta"] = angle_huber_delta
        return prepared

    if mode in {
        "reference_transform_3d",
        "reference_transform_pixel",
        "rigid_rotation_3d",
        "rigid_rotation_angle_3d",
        "robust_rigid_rotation_angle_3d",
    }:
        if active_link_ids.shape != (1,):
            raise RuntimeError(
                f"surface_track mode={mode!r} requires exactly one active link, "
                f"got {active_link_ids.tolist()}"
            )
        if active_hinge_indices.shape != (1,):
            raise RuntimeError(
                f"surface_track mode={mode!r} requires exactly one active hinge, "
                f"got {active_hinge_indices.tolist()}"
            )
        tracks_3d, required_visibility = _require_track3d_arrays(
            sequence["track"],
            num_frames,
        )
        if not np.array_equal(required_visibility, visibility_3d):
            raise RuntimeError(
                "surface_track visibility changed while loading reference-transform 3D observations"
            )
        ranked_indices = select_ref_transform_tracks(
            tracks_2d=tracks_2d,
            visibility_3d=visibility_3d,
            min_visible_frames=int(loss_cfg.min_visible_frames),
            min_motion_px=float(loss_cfg.min_motion_px),
            motion_score_power=float(loss_cfg.motion_score_power),
            max_tracks=0,
        )
        reference_valid = visibility_3d[canonical_frame, ranked_indices]
        reference_valid &= np.isfinite(tracks_3d[canonical_frame, ranked_indices]).all(axis=-1)
        reference_valid &= tracks_3d[canonical_frame, ranked_indices, 2] > 1.0e-6
        track_indices = ranked_indices[reference_valid]
        if int(loss_cfg.max_tracks) > 0:
            track_indices = track_indices[: int(loss_cfg.max_tracks)]
        if int(track_indices.shape[0]) < int(loss_cfg.min_bound_tracks):
            raise RuntimeError(
                "Reference-transform surface track selected too few frame-zero tracks: "
                f"{track_indices.shape[0]} < {int(loss_cfg.min_bound_tracks)}"
            )

        internal_state = solver._to_internal_state(state0).detach()
        reference_transform = _link_camera_transforms(
            solver=solver,
            eval_state=internal_state,
            frame_indices=[canonical_frame],
            active_link_id=int(active_link_ids[0]),
            zero_joints=False,
            device=solver.device,
        )[0]
        reference_points = torch.as_tensor(
            tracks_3d[canonical_frame, track_indices],
            dtype=torch.float32,
            device=solver.device,
        )
        reference_local = torch.einsum(
            "ij,nj->ni",
            torch.linalg.inv(reference_transform),
            F.pad(reference_points, (0, 1), value=1.0),
        )[..., :3]
        active_hinge_index = int(active_hinge_indices[0])
        if state0.hinge.ndim != 2 or active_hinge_index >= int(state0.hinge.shape[1]):
            raise RuntimeError(
                f"Invalid active hinge index {active_hinge_index} for state shape "
                f"{tuple(state0.hinge.shape)}"
            )
        reference_q = float(state0.hinge[canonical_frame, active_hinge_index].item())
        hinge_index = -1
        joint_limit = None
        for joint_info, bounds in zip(solver.joint_infos, solver.joint_limits):
            if str(joint_info["joint_type"]) != "hinge":
                continue
            hinge_index += 1
            if hinge_index == active_hinge_index:
                joint_limit = bounds
                break
        if joint_limit is None:
            raise RuntimeError(
                f"Missing finite joint limit for active hinge index {active_hinge_index}"
            )
        lower, upper = float(joint_limit[0]), float(joint_limit[1])
        if not np.isfinite([lower, upper]).all():
            raise RuntimeError(
                f"Non-finite joint limit for active hinge index {active_hinge_index}: "
                f"{joint_limit}"
            )
        articulation_direction = 1.0 if upper - reference_q >= reference_q - lower else -1.0
        if mode == "robust_rigid_rotation_angle_3d":
            trim_fraction = float(loss_cfg.kabsch_trim_fraction)
            trim_iterations = int(loss_cfg.kabsch_trim_iterations)
        else:
            trim_fraction = 1.0
            trim_iterations = 0
        target_rotations = []
        target_rotation_valid = []
        for frame_index in range(num_frames):
            valid = visibility_3d[canonical_frame, track_indices].copy()
            valid &= visibility_3d[frame_index, track_indices]
            valid &= np.isfinite(tracks_3d[canonical_frame, track_indices]).all(axis=-1)
            valid &= np.isfinite(tracks_3d[frame_index, track_indices]).all(axis=-1)
            if int(valid.sum()) < 3:
                target_rotations.append(np.eye(3, dtype=np.float32))
                target_rotation_valid.append(False)
                continue
            rotation, _, _, _ = fit_kabsch_rotation(
                tracks_3d[canonical_frame, track_indices[valid]],
                tracks_3d[frame_index, track_indices[valid]],
                trim_fraction=trim_fraction,
                trim_iterations=trim_iterations,
            )
            target_rotations.append(rotation.astype(np.float32))
            target_rotation_valid.append(True)
        print(
            "[Optimization] surface_track "
            f"mode={mode} tracks={tracks_2d.shape[1]} bound={track_indices.shape[0]} "
            f"active_link_ids={active_link_ids.tolist()} value={float(loss_cfg.value):.4g}"
        )
        return {
            "mode": mode,
            "points_3d": torch.as_tensor(
                tracks_3d,
                dtype=torch.float32,
                device=solver.device,
            ),
            "pixels": torch.as_tensor(
                tracks_2d,
                dtype=torch.float32,
                device=solver.device,
            ),
            "intrinsics": torch.as_tensor(
                np.asarray(sequence["camera"]["intrinsics"], dtype=np.float32),
                dtype=torch.float32,
                device=solver.device,
            ),
            "visibility": torch.as_tensor(
                visibility_3d,
                dtype=torch.bool,
                device=solver.device,
            ),
            "track_indices": torch.as_tensor(
                track_indices,
                dtype=torch.long,
                device=solver.device,
            ),
            "reference_local": reference_local,
            "reference_transform": reference_transform,
            "target_rotations": torch.as_tensor(
                np.stack(target_rotations),
                dtype=torch.float32,
                device=solver.device,
            ),
            "target_rotation_valid": torch.as_tensor(
                target_rotation_valid,
                dtype=torch.bool,
                device=solver.device,
            ),
            "active_link_id": int(active_link_ids[0]),
            "active_hinge_index": active_hinge_index,
            "reference_q": reference_q,
            "articulation_direction": articulation_direction,
            "canonical_bind_frame": canonical_frame,
            "value": float(loss_cfg.value),
            "pixel_displacement_ratio": pixel_displacement_ratio,
            "valid_frames": _selected_valid_frames(
                visibility_3d,
                track_indices,
                reference_frame=canonical_frame,
            ),
        }

    faces, binding = _prepare_surface_binding(
        solver=solver,
        state0=state0,
        tracks_2d=tracks_2d,
        visibility=visibility_3d,
        active_link_ids=active_link_ids,
        sequence=sequence,
        loss_cfg=loss_cfg,
    )
    track_indices = binding["track_indices"]
    device = solver.device
    prepared = {
        "mode": mode,
        "pixels": torch.as_tensor(tracks_2d, dtype=torch.float32, device=device),
        "visibility": torch.as_tensor(visibility_3d, dtype=torch.bool, device=device),
        "intrinsics": torch.as_tensor(
            np.asarray(sequence["camera"]["intrinsics"], dtype=np.float32),
            dtype=torch.float32,
            device=device,
        ),
        "face_vertex_indices": torch.as_tensor(
            faces[binding["face_indices"]],
            dtype=torch.long,
            device=device,
        ),
        "barycentric": torch.as_tensor(binding["barycentric"], dtype=torch.float32, device=device),
        "track_indices": torch.as_tensor(track_indices, dtype=torch.long, device=device),
        "weights": torch.as_tensor(binding["weights"], dtype=torch.float32, device=device),
        "canonical_bind_frame": canonical_frame,
        "value": float(loss_cfg.value),
        "pixel_displacement_ratio": pixel_displacement_ratio,
        "valid_frames": _selected_valid_frames(
            visibility_3d,
            track_indices,
            reference_frame=canonical_frame,
        ),
    }
    if mode == "full_3d":
        tracks_3d, required_visibility = _require_track3d_arrays(sequence["track"], num_frames)
        if not np.array_equal(required_visibility, visibility_3d):
            raise RuntimeError("surface_track visibility changed while loading full 3D observations")
        prepared["points_3d"] = torch.as_tensor(
            tracks_3d,
            dtype=torch.float32,
            device=device,
        )

    print(
        "[Optimization] surface_track "
        f"mode={mode} tracks={tracks_2d.shape[1]} bound={track_indices.shape[0]} "
        f"active_link_ids={active_link_ids.tolist()} value={float(loss_cfg.value):.4g}"
    )
    return prepared


def prepare_active_track_losses(
    *,
    solver,
    state0: ObjectState,
    sequence: dict,
    active_joints,
    stage_cfg,
) -> dict:
    """Prepare only the track losses enabled by the current optimization stage."""
    loss_cfg = stage_cfg.loss
    use_surface_track = "surface_track" in loss_cfg and bool(loss_cfg.surface_track.enabled)
    use_track2d = bool(loss_cfg.active_part_track_2d.enabled)
    use_track3d = bool(loss_cfg.active_part_track_3d.enabled)
    if use_surface_track and (use_track2d or use_track3d):
        raise RuntimeError(
            "surface_track is mutually exclusive with active_part_track_2d/active_part_track_3d"
        )
    if not use_surface_track and not use_track2d and not use_track3d:
        return {}
    if active_joints is None:
        raise RuntimeError("Active-part track losses require optimization.use_active_joints=true")

    active_link_ids = np.asarray(active_joints["active_link_ids"], dtype=np.int64).reshape(-1)
    active_hinge_indices = (
        torch.where(active_joints["hinge"])[0].detach().cpu().numpy().astype(np.int64)
    )
    active_slider_indices = (
        torch.where(active_joints["slider"])[0].detach().cpu().numpy().astype(np.int64)
    )

    track_data = {}
    if use_surface_track:
        track_data["surface_track"] = _prepare_surface_track(
            solver=solver,
            state0=state0,
            sequence=sequence,
            active_link_ids=active_link_ids,
            active_hinge_indices=active_hinge_indices,
            active_slider_indices=active_slider_indices,
            loss_cfg=loss_cfg.surface_track,
        )
    if use_track2d:
        track_data["track_2d"] = _prepare_track2d(
            solver=solver,
            state0=state0,
            sequence=sequence,
            active_link_ids=active_link_ids,
            loss_cfg=loss_cfg.active_part_track_2d,
        )
    if use_track3d:
        track_3d = _prepare_track3d(
            solver=solver,
            state0=state0,
            sequence=sequence,
            active_link_ids=active_link_ids,
            loss_cfg=loss_cfg.active_part_track_3d,
        )
        if track_3d is not None:
            track_data["track_3d"] = track_3d
    return track_data


def surface_f0_binding_frame(track_data: dict) -> int:
    """Return the delayed surface-binding frame, or zero when it does not apply."""
    if "track_3d" not in track_data or str(track_data["track_3d"]["mode"]) != "surface_f0":
        return 0
    binding_frame = int(track_data["track_3d"]["canonical_bind_frame"])
    if binding_frame < 0:
        raise RuntimeError(f"surface_f0 binding frame must be non-negative, got {binding_frame}")
    return binding_frame


def _surface_track_loss(
    solver,
    data: dict,
    eval_state: ObjectState,
    vertices_cam: torch.Tensor,
    frame_indices: list[int],
) -> torch.Tensor:
    if len(frame_indices) != int(vertices_cam.shape[0]):
        raise RuntimeError("Surface-track loss frame count does not match the vertex batch")

    if str(data["mode"]) in {
        "source_soft_surface_flow_pixel_with_angle",
        "source_soft_surface_flow_pixel_with_decaying_angle",
    }:
        valid_frames = set(data["valid_frames"])
        observed_frame_indices = [
            frame_index for frame_index in frame_indices if frame_index in valid_frames
        ]
        if not observed_frame_indices:
            return vertices_cam.new_zeros(())
        soft_flow = _surface_source_o2o_loss(
            solver=solver,
            data=data["soft_flow"],
            eval_state=eval_state,
            frame_indices=observed_frame_indices,
            device=vertices_cam.device,
        )
        if not bool(data["angle_auxiliary_available"]):
            return soft_flow
        angle = _surface_source_o2o_loss(
            solver=solver,
            data=data["angle"],
            eval_state=eval_state,
            frame_indices=observed_frame_indices,
            device=vertices_cam.device,
        )
        return soft_flow + angle

    if str(data["mode"]) in {
        "source_o2o_3d",
        "source_o2o_3d_hard_per_link",
        "source_o2o_3d_full_motion_selection",
        "source_o2o_3d_root_motion_selection",
        "source_o2o_3d_source_active_binding",
        "source_soft_surface_flow_pixel",
        "source_pair_rotation_angle_3d",
        "source_pair_rotation_angle_3d_robust",
        "source_pair_translation_axis_3d_robust",
        "source_o2o_3d_frame0_active_binding",
        "source_o2o_pixel",
    }:
        return _surface_source_o2o_loss(
            solver=solver,
            data=data,
            eval_state=eval_state,
            frame_indices=frame_indices,
            device=vertices_cam.device,
        )

    if str(data["mode"]) in {
        "reference_transform_3d",
        "reference_transform_pixel",
        "rigid_rotation_3d",
        "rigid_rotation_angle_3d",
        "robust_rigid_rotation_angle_3d",
    }:
        return _surface_reference_transform_loss(
            solver=solver,
            data=data,
            eval_state=eval_state,
            frame_indices=frame_indices,
            device=vertices_cam.device,
        )

    frame_t = torch.as_tensor(frame_indices, dtype=torch.long, device=vertices_cam.device)
    faces = data["face_vertex_indices"].to(device=vertices_cam.device, dtype=torch.long)
    barycentric = data["barycentric"].to(device=vertices_cam.device, dtype=vertices_cam.dtype)
    track_indices = data["track_indices"].to(device=vertices_cam.device, dtype=torch.long)
    weights = data["weights"].to(device=vertices_cam.device, dtype=vertices_cam.dtype)
    predicted = (vertices_cam[:, faces] * barycentric.reshape(1, -1, 3, 1)).sum(dim=2)

    pixels = data["pixels"].index_select(0, frame_t).index_select(1, track_indices)
    intrinsics = data["intrinsics"].to(device=vertices_cam.device, dtype=vertices_cam.dtype)
    if intrinsics.ndim == 2:
        intrinsics = intrinsics.unsqueeze(0).expand(int(data["pixels"].shape[0]), -1, -1)
    intrinsics = intrinsics.index_select(0, frame_t)

    mode = str(data["mode"])
    z = predicted[..., 2]
    auxiliary_difference = None
    if mode in {"pixel_reprojection", "pixel_displacement"}:
        prediction = torch.stack(
            [
                intrinsics[:, 0, 0, None] * predicted[..., 0] / z.clamp_min(1e-6)
                + intrinsics[:, 0, 2, None],
                intrinsics[:, 1, 1, None] * predicted[..., 1] / z.clamp_min(1e-6)
                + intrinsics[:, 1, 2, None],
            ],
            dim=-1,
        )
        pixel_displacement_ratio = float(data["pixel_displacement_ratio"])
        if mode == "pixel_reprojection" and pixel_displacement_ratio == 0.0:
            difference = prediction - pixels
            target_finite = torch.isfinite(pixels).all(dim=-1)
        elif mode == "pixel_displacement" or pixel_displacement_ratio > 0.0:
            reference_frame = int(data["canonical_bind_frame"])
            reference_state = eval_state.select([reference_frame])
            reference_vertices_world = solver._verts_world_batch_from_state(reference_state)
            reference_vertices_cam = solver._transform_world_to_camera_points(reference_vertices_world)
            reference_predicted = (
                reference_vertices_cam[:, faces] * barycentric.reshape(1, -1, 3, 1)
            ).sum(dim=2)
            reference_z = reference_predicted[..., 2]
            reference_intrinsics = data["intrinsics"].to(
                device=vertices_cam.device,
                dtype=vertices_cam.dtype,
            )
            if reference_intrinsics.ndim == 3:
                reference_intrinsics = reference_intrinsics[reference_frame]
            reference_prediction = torch.stack(
                [
                    reference_intrinsics[0, 0] * reference_predicted[..., 0]
                    / reference_z.clamp_min(1e-6)
                    + reference_intrinsics[0, 2],
                    reference_intrinsics[1, 1] * reference_predicted[..., 1]
                    / reference_z.clamp_min(1e-6)
                    + reference_intrinsics[1, 2],
                ],
                dim=-1,
            )
            reference_pixels = data["pixels"][reference_frame].index_select(0, track_indices)[None]
            displacement_difference = (prediction - reference_prediction) - (
                pixels - reference_pixels
            )
            if mode == "pixel_displacement":
                difference = displacement_difference
            elif mode == "pixel_reprojection":
                difference = prediction - pixels
                auxiliary_difference = displacement_difference
            target_finite = torch.isfinite(pixels).all(dim=-1)
            target_finite &= torch.isfinite(reference_pixels).all(dim=-1)
            target_finite &= torch.isfinite(reference_predicted).all(dim=-1)
            target_finite &= torch.isfinite(reference_prediction).all(dim=-1)
            target_finite &= reference_z > 1e-6
    elif mode == "full_3d":
        observed = data["points_3d"].index_select(0, frame_t).index_select(1, track_indices)
        difference = predicted - observed
        target_finite = torch.isfinite(observed).all(dim=-1) & (observed[..., 2] > 1e-6)
    elif mode == "depth_scaled_reprojection":
        x_u = (pixels[..., 0] - intrinsics[:, 0, 2, None]) / intrinsics[:, 0, 0, None]
        y_u = (pixels[..., 1] - intrinsics[:, 1, 2, None]) / intrinsics[:, 1, 1, None]
        difference = torch.stack(
            [predicted[..., 0] - z * x_u, predicted[..., 1] - z * y_u],
            dim=-1,
        )
        target_finite = torch.isfinite(pixels).all(dim=-1)
    else:
        raise RuntimeError(f"Unsupported prepared surface_track mode={mode!r}")

    visible = data["visibility"].index_select(0, frame_t).index_select(1, track_indices)
    reference_visible = data["visibility"][int(data["canonical_bind_frame"]), track_indices][None]
    valid = visible & reference_visible & target_finite
    valid &= torch.isfinite(predicted).all(dim=-1) & torch.isfinite(difference).all(dim=-1)
    valid &= z > 1e-6
    if not bool(valid.any().item()):
        return vertices_cam.new_zeros(())

    per_track = difference.abs().mean(dim=-1)
    if auxiliary_difference is not None:
        per_track = per_track + float(data["pixel_displacement_ratio"]) * (
            auxiliary_difference.abs().mean(dim=-1)
        )
    weight_map = weights[None] * valid.to(dtype=vertices_cam.dtype)
    per_frame = (per_track * weight_map).sum(dim=1) / weight_map.sum(dim=1).clamp_min(1.0)
    raw_loss = (per_frame * valid.any(dim=1)).sum()
    return float(data["value"]) * raw_loss


def _surface_source_o2o_loss(
    *,
    solver,
    data: dict,
    eval_state: ObjectState,
    frame_indices: list[int],
    device: torch.device,
) -> torch.Tensor:
    if str(data["mode"]) in {
        "source_pair_rotation_angle_3d",
        "source_pair_rotation_angle_3d_robust",
        "source_pair_translation_axis_3d_robust",
    }:
        pair_sources = data["pair_source_frames"].to(device=device, dtype=torch.long)
        pair_targets = data["pair_target_frames"].to(device=device, dtype=torch.long)
        observed_joint_deltas = data["observed_pair_joint_deltas"].to(
            device=device,
            dtype=torch.float32,
        )
        active_joint_type = str(data["active_joint_type"])
        active_joint_index = int(data["active_joint_index"])
        joint_values = eval_state.hinge if active_joint_type == "hinge" else eval_state.slider
        per_frame = []
        for frame_index in frame_indices:
            selected = pair_targets == int(frame_index)
            if not bool(selected.any().item()):
                raise RuntimeError(
                    f"Source-pair joint loss has no observation for frame {frame_index}"
                )
            source_q = joint_values[
                pair_sources[selected],
                active_joint_index,
            ]
            target_q = joint_values[int(frame_index), active_joint_index]
            residual = (target_q - source_q) - observed_joint_deltas[selected]
            if str(data["angle_residual"]) == "l1":
                per_frame.append(residual.abs().mean())
            elif str(data["angle_residual"]) == "l2":
                per_frame.append(residual.square().mean())
            elif str(data["angle_residual"]) == "huber":
                per_frame.append(
                    F.huber_loss(
                        residual,
                        torch.zeros_like(residual),
                        reduction="mean",
                        delta=float(data["angle_huber_delta"]),
                    )
                )
            else:
                raise RuntimeError(
                    "Unsupported source-pair angle residual: "
                    f"{data['angle_residual']!r}"
                )
        return float(data["value"]) * torch.stack(per_frame).sum()

    frame_t = torch.as_tensor(frame_indices, dtype=torch.long, device=device)
    mode = str(data["mode"])
    source_frames = data["source_frames"].to(device=device, dtype=torch.long)
    source_lookup = data["source_lookup"].to(device=device, dtype=torch.long)
    source_frame_indices = [int(index) for index in source_frames.detach().cpu().tolist()]
    if mode == "source_o2o_3d_hard_per_link":
        # Transport every observed source point with the relative FK of its
        # bound link.  Static-link tracks therefore stay q-independent, while
        # tracks on articulated links constrain the shared joint trajectory.
        track_link_ids = data["track_link_ids"].to(device=device, dtype=torch.long)
        target_state = eval_state.select(frame_indices)
        target_link_transforms = solver._object_link_world_transforms_batch(
            target_state,
            post_transform=solver.world_to_camera_transform,
        ).to(device=device, dtype=torch.float32)
        source_state = eval_state.select(source_frame_indices)
        source_link_transforms = solver._object_link_world_transforms_batch(
            source_state,
            post_transform=solver.world_to_camera_transform,
        ).to(device=device, dtype=torch.float32)
        current_transforms = target_link_transforms.index_select(1, track_link_ids)
        per_track_source_transforms = source_link_transforms[
            source_lookup,
            track_link_ids,
        ]
    else:
        current_transforms = _link_camera_transforms(
            solver=solver,
            eval_state=eval_state,
            frame_indices=frame_indices,
            active_link_id=int(data["active_link_id"]),
            zero_joints=False,
            device=device,
        )
        source_transforms = _link_camera_transforms(
            solver=solver,
            eval_state=eval_state,
            frame_indices=source_frame_indices,
            active_link_id=int(data["active_link_id"]),
            zero_joints=False,
            device=device,
        )
    if mode == "source_soft_surface_flow_pixel":
        soft_surface_scope = str(data["soft_surface_scope"])
        if soft_surface_scope == "active_link":
            active_vertices_local = data["active_vertices_local"].to(
                device=device,
                dtype=torch.float32,
            )
            padded_vertices = F.pad(active_vertices_local, (0, 1), value=1.0)
            source_vertices = torch.einsum(
                "uij,vj->uvi",
                source_transforms,
                padded_vertices,
            )[..., :3]
            target_vertices = torch.einsum(
                "bij,vj->bvi",
                current_transforms,
                padded_vertices,
            )[..., :3]
        elif soft_surface_scope == "full_object":
            source_state = eval_state.select(
                [int(index) for index in source_frames.detach().cpu().tolist()]
            )
            target_state = eval_state.select(frame_indices)
            all_source_vertices = solver._transform_world_to_camera_points(
                solver._verts_world_batch_from_state(source_state)
            )
            all_target_vertices = solver._transform_world_to_camera_points(
                solver._verts_world_batch_from_state(target_state)
            )
            soft_surface_sampling = str(data["soft_surface_sampling"])
            if soft_surface_sampling == "vertices":
                surface_vertex_indices = data["surface_vertex_indices"].to(
                    device=device,
                    dtype=torch.long,
                )
                source_vertices = all_source_vertices.index_select(1, surface_vertex_indices)
                target_vertices = all_target_vertices.index_select(1, surface_vertex_indices)
            elif soft_surface_sampling == "face_centroids":
                surface_faces = data["surface_face_vertex_indices"].to(
                    device=device,
                    dtype=torch.long,
                )
                source_vertices = all_source_vertices[:, surface_faces].mean(dim=2)
                target_vertices = all_target_vertices[:, surface_faces].mean(dim=2)
            else:
                raise RuntimeError(
                    f"Unsupported soft surface-flow sampling: {soft_surface_sampling!r}"
                )
        else:
            raise RuntimeError(f"Unsupported soft surface-flow scope: {soft_surface_scope!r}")
        intrinsics = data["intrinsics"].to(device=device, dtype=torch.float32)
        if intrinsics.ndim == 2:
            intrinsics = intrinsics.unsqueeze(0).expand(int(data["pixels"].shape[0]), -1, -1)
        source_intrinsics = intrinsics.index_select(0, source_frames)
        target_intrinsics = intrinsics.index_select(0, frame_t)
        source_z = source_vertices[..., 2].clamp_min(1.0e-6)
        target_z = target_vertices[..., 2].clamp_min(1.0e-6)
        source_projection = torch.stack(
            [
                source_intrinsics[:, 0, 0, None] * source_vertices[..., 0] / source_z
                + source_intrinsics[:, 0, 2, None],
                source_intrinsics[:, 1, 1, None] * source_vertices[..., 1] / source_z
                + source_intrinsics[:, 1, 2, None],
            ],
            dim=-1,
        )
        target_projection = torch.stack(
            [
                target_intrinsics[:, 0, 0, None] * target_vertices[..., 0] / target_z
                + target_intrinsics[:, 0, 2, None],
                target_intrinsics[:, 1, 1, None] * target_vertices[..., 1] / target_z
                + target_intrinsics[:, 1, 2, None],
            ],
            dim=-1,
        )
        pair_valid = data["pair_valid"].index_select(0, frame_t)
        source_pixels = data["source_points_2d"].to(device=device, dtype=torch.float32)
        target_pixels = data["pixels"].index_select(0, frame_t)
        temperature = float(data["soft_binding_temperature_px"])
        per_track_source_projection = source_projection.index_select(0, source_lookup)
        distances_squared = (
            source_pixels[:, None] - per_track_source_projection
        ).square().sum(dim=-1)
        binding_weights = torch.softmax(
            -distances_squared / (2.0 * temperature * temperature),
            dim=-1,
        )
        soft_binding_gradient = str(data["soft_binding_gradient"])
        if soft_binding_gradient == "detached":
            binding_weights = binding_weights.detach()
        elif soft_binding_gradient != "full":
            raise RuntimeError(
                f"Unsupported soft surface-flow binding gradient: {soft_binding_gradient!r}"
            )
        predicted_source = torch.einsum(
            "nv,nvd->nd",
            binding_weights,
            per_track_source_projection,
        )
        predicted_target = torch.einsum(
            "nv,bvd->bnd",
            binding_weights,
            target_projection,
        )
        soft_surface_residual = str(data["soft_surface_residual"])
        if soft_surface_residual == "flow":
            predicted_flow = predicted_target - predicted_source[None]
            observed_flow = target_pixels - source_pixels[None]
            per_track = (predicted_flow - observed_flow).abs().mean(dim=-1)
        elif soft_surface_residual == "target_reprojection":
            per_track = (predicted_target - target_pixels).abs().mean(dim=-1)
        else:
            raise RuntimeError(
                f"Unsupported soft surface residual: {soft_surface_residual!r}"
            )
        valid_float = pair_valid.to(dtype=per_track.dtype)
        per_frame = (per_track * valid_float).sum(dim=1) / valid_float.sum(dim=1)
        return float(data["value"]) * per_frame.sum()

    if mode != "source_o2o_3d_hard_per_link":
        per_track_source_transforms = source_transforms.index_select(0, source_lookup)
    source_points = data["source_points_3d"].to(device=device, dtype=torch.float32)
    source_local = torch.einsum(
        "nij,nj->ni",
        torch.linalg.inv(per_track_source_transforms),
        F.pad(source_points, (0, 1), value=1.0),
    )[..., :3]
    if mode == "source_o2o_3d_hard_per_link":
        predicted = torch.einsum(
            "bnij,nj->bni",
            current_transforms,
            F.pad(source_local, (0, 1), value=1.0),
        )[..., :3]
    else:
        predicted = torch.einsum(
            "bij,nj->bni",
            current_transforms,
            F.pad(source_local, (0, 1), value=1.0),
        )[..., :3]
    if mode == "source_o2o_pixel":
        intrinsics = data["intrinsics"].to(device=device, dtype=torch.float32)
        if intrinsics.ndim == 2:
            intrinsics = intrinsics.unsqueeze(0).expand(int(data["pixels"].shape[0]), -1, -1)
        intrinsics = intrinsics.index_select(0, frame_t)
        z = predicted[..., 2].clamp_min(1.0e-6)
        prediction = torch.stack(
            [
                intrinsics[:, 0, 0, None] * predicted[..., 0] / z
                + intrinsics[:, 0, 2, None],
                intrinsics[:, 1, 1, None] * predicted[..., 1] / z
                + intrinsics[:, 1, 2, None],
            ],
            dim=-1,
        )
        observed = data["pixels"].index_select(0, frame_t)
        difference = prediction - observed
    else:
        observed = data["points_3d"].index_select(0, frame_t)
        difference = predicted - observed
    valid = data["pair_valid"].index_select(0, frame_t)
    valid &= torch.isfinite(predicted).all(dim=-1)
    valid &= torch.isfinite(observed).all(dim=-1)
    valid &= torch.isfinite(difference).all(dim=-1)
    valid &= predicted[..., 2] > 1.0e-6
    if mode != "source_o2o_pixel":
        valid &= observed[..., 2] > 1.0e-6
    if not bool(valid.any(dim=1).all().item()):
        raise RuntimeError("Source-aware surface tracking batch contains a frame without valid pairs")

    per_track = difference.abs().mean(dim=-1)
    valid_float = valid.to(dtype=torch.float32)
    per_frame = (per_track * valid_float).sum(dim=1) / valid_float.sum(dim=1)
    return float(data["value"]) * per_frame.sum()


def _surface_reference_transform_loss(
    *,
    solver,
    data: dict,
    eval_state: ObjectState,
    frame_indices: list[int],
    device: torch.device,
) -> torch.Tensor:
    frame_t = torch.as_tensor(frame_indices, dtype=torch.long, device=device)
    track_indices = data["track_indices"].to(device=device, dtype=torch.long)
    current_transforms = _link_camera_transforms(
        solver=solver,
        eval_state=eval_state,
        frame_indices=frame_indices,
        active_link_id=int(data["active_link_id"]),
        zero_joints=False,
        device=device,
    )
    mode = str(data["mode"])
    if mode == "rigid_rotation_3d":
        reference_transform = data["reference_transform"].to(
            device=device,
            dtype=torch.float32,
        )
        predicted_rotations = (
            current_transforms[..., :3, :3]
            @ torch.linalg.inv(reference_transform[:3, :3])
        )
        target_rotations = data["target_rotations"].index_select(0, frame_t)
        valid = data["target_rotation_valid"].index_select(0, frame_t)
        if not bool(valid.any().item()):
            return torch.zeros((), dtype=torch.float32, device=device)
        per_frame = (predicted_rotations - target_rotations).abs().mean(dim=(-2, -1))
        return float(data["value"]) * per_frame[valid].sum()
    if mode in {"rigid_rotation_angle_3d", "robust_rigid_rotation_angle_3d"}:
        target_rotations = data["target_rotations"].index_select(0, frame_t)
        valid = data["target_rotation_valid"].index_select(0, frame_t)
        if not bool(valid.any().item()):
            return torch.zeros((), dtype=torch.float32, device=device)
        cosine = (
            (torch.diagonal(target_rotations, dim1=-2, dim2=-1).sum(dim=-1) - 1.0)
            / 2.0
        ).clamp(-1.0, 1.0)
        target_angles = torch.acos(cosine)
        predicted_angles = float(data["articulation_direction"]) * (
            eval_state.hinge[frame_t, int(data["active_hinge_index"])]
            - float(data["reference_q"])
        )
        per_frame = (predicted_angles - target_angles).abs()
        return float(data["value"]) * per_frame[valid].sum()

    reference_local = data["reference_local"].to(device=device, dtype=torch.float32)
    predicted = torch.einsum(
        "bij,nj->bni",
        current_transforms,
        F.pad(reference_local, (0, 1), value=1.0),
    )[..., :3]
    visibility = data["visibility"].index_select(0, frame_t).index_select(1, track_indices)
    reference_visible = data["visibility"][
        int(data["canonical_bind_frame"]),
        track_indices,
    ][None]
    if mode == "reference_transform_3d":
        observed = data["points_3d"].index_select(0, frame_t).index_select(1, track_indices)
        difference = predicted - observed
        target_finite = torch.isfinite(observed).all(dim=-1) & (observed[..., 2] > 1.0e-6)
    elif mode == "reference_transform_pixel":
        observed = data["pixels"].index_select(0, frame_t).index_select(1, track_indices)
        intrinsics = data["intrinsics"].to(device=device, dtype=torch.float32)
        if intrinsics.ndim == 2:
            intrinsics = intrinsics.unsqueeze(0).expand(int(data["pixels"].shape[0]), -1, -1)
        intrinsics = intrinsics.index_select(0, frame_t)
        z = predicted[..., 2].clamp_min(1.0e-6)
        projected = torch.stack(
            [
                intrinsics[:, 0, 0, None] * predicted[..., 0] / z
                + intrinsics[:, 0, 2, None],
                intrinsics[:, 1, 1, None] * predicted[..., 1] / z
                + intrinsics[:, 1, 2, None],
            ],
            dim=-1,
        )
        difference = projected - observed
        target_finite = torch.isfinite(observed).all(dim=-1)
    else:
        raise RuntimeError(f"Unsupported reference-transform surface track mode={mode!r}")

    valid = visibility & reference_visible & target_finite
    valid &= torch.isfinite(predicted).all(dim=-1) & torch.isfinite(difference).all(dim=-1)
    valid &= predicted[..., 2] > 1.0e-6
    if not bool(valid.any().item()):
        return torch.zeros((), dtype=torch.float32, device=device)

    per_track = difference.abs().mean(dim=-1)
    valid_float = valid.to(dtype=torch.float32)
    per_frame = (per_track * valid_float).sum(dim=1) / valid_float.sum(dim=1).clamp_min(1.0)
    return float(data["value"]) * (per_frame * valid.any(dim=1)).sum()


def _track2d_loss(data: dict, vertices_cam: torch.Tensor, frame_indices: list[int]) -> torch.Tensor:
    if len(frame_indices) != int(vertices_cam.shape[0]):
        raise RuntimeError("Active-part 2D loss frame count does not match the vertex batch")

    frame_t = torch.as_tensor(frame_indices, dtype=torch.long, device=vertices_cam.device)
    faces = data["face_vertex_indices"].to(device=vertices_cam.device, dtype=torch.long)
    barycentric = data["barycentric"].to(device=vertices_cam.device, dtype=vertices_cam.dtype)
    track_indices = data["track_indices"].to(device=vertices_cam.device, dtype=torch.long)
    weights = data["weights"].to(device=vertices_cam.device, dtype=vertices_cam.dtype)

    triangles = vertices_cam[:, faces]
    points_cam = (triangles * barycentric.reshape(1, -1, 3, 1)).sum(dim=2)
    z = points_cam[..., 2].clamp_min(1e-6)

    intrinsics = data["intrinsics"].to(device=vertices_cam.device, dtype=vertices_cam.dtype)
    if intrinsics.ndim == 2:
        intrinsics = intrinsics.unsqueeze(0).expand(int(data["tracks"].shape[0]), -1, -1)
    intrinsics = intrinsics.index_select(0, frame_t)
    predicted = torch.stack(
        [
            intrinsics[:, 0, 0, None] * points_cam[..., 0] / z + intrinsics[:, 0, 2, None],
            intrinsics[:, 1, 1, None] * points_cam[..., 1] / z + intrinsics[:, 1, 2, None],
        ],
        dim=-1,
    )

    target = data["tracks"].index_select(0, frame_t).index_select(1, track_indices)
    visible = data["visibility"].index_select(0, frame_t).index_select(1, track_indices)
    valid = visible & torch.isfinite(target).all(dim=-1) & torch.isfinite(predicted).all(dim=-1)
    valid &= points_cam[..., 2] > 1e-6
    if not bool(valid.any().item()):
        return vertices_cam.new_zeros(())

    difference = predicted - target
    absolute = difference.abs()
    delta = float(data["huber_delta_px"])
    huber = torch.where(
        absolute <= delta,
        0.5 * difference.square() / delta,
        absolute - 0.5 * delta,
    ).sum(dim=-1)
    weight_map = weights[None] * valid.to(dtype=vertices_cam.dtype)
    per_frame = (huber * weight_map).sum(dim=1) / weight_map.sum(dim=1).clamp_min(1.0)
    return float(data["value"]) * (per_frame * valid.any(dim=1)).sum()


def _track3d_surface_loss(
    data: dict,
    vertices_cam: torch.Tensor,
    frame_indices: list[int],
) -> torch.Tensor:
    if len(frame_indices) != int(vertices_cam.shape[0]):
        raise RuntimeError("Active-part 3D loss frame count does not match the vertex batch")

    frame_t = torch.as_tensor(frame_indices, dtype=torch.long, device=vertices_cam.device)
    faces = data["face_vertex_indices"].to(device=vertices_cam.device, dtype=torch.long)
    barycentric = data["barycentric"].to(device=vertices_cam.device, dtype=vertices_cam.dtype)
    track_indices = data["track_indices"].to(device=vertices_cam.device, dtype=torch.long)
    predicted = (vertices_cam[:, faces] * barycentric.reshape(1, -1, 3, 1)).sum(dim=2)
    target = data["tracks"].index_select(0, frame_t).index_select(1, track_indices)
    visible = data["visibility"].index_select(0, frame_t).index_select(1, track_indices)
    reference_visible = data["visibility"][int(data["canonical_bind_frame"]), track_indices][None]
    valid = visible & reference_visible
    valid &= torch.isfinite(target).all(dim=-1) & torch.isfinite(predicted).all(dim=-1)
    valid &= (target[..., 2] > 1e-6) & (predicted[..., 2] > 1e-6)
    if not bool(valid.any().item()):
        return vertices_cam.new_zeros(())

    per_track = (predicted - target).abs().mean(dim=-1)
    valid_float = valid.to(dtype=vertices_cam.dtype)
    per_frame = (per_track * valid_float).sum(dim=1) / valid_float.sum(dim=1).clamp_min(1.0)
    return float(data["value"]) * (per_frame * valid.any(dim=1)).sum()


def compute_track3d_surface_candidate_losses(
    *,
    solver,
    data: dict,
    candidate_state: ObjectState,
    frame_idx: int,
    device: torch.device,
) -> torch.Tensor:
    """Return one fixed-surface 3D track unary for each q candidate of one frame."""
    if candidate_state.hinge.ndim != 2:
        raise RuntimeError(
            "Joint-search track unary requires a batched candidate state, got "
            f"hinge shape {tuple(candidate_state.hinge.shape)}"
        )
    if data["mode"] != "surface_f0":
        raise RuntimeError(
            "joint_search supports active_part_track_3d only with mode='surface_f0', "
            f"got {data['mode']!r}"
        )

    candidate_count = int(candidate_state.hinge.shape[0])
    track_indices = data["track_indices"].to(device=device, dtype=torch.long)
    faces = data["face_vertex_indices"].to(device=device, dtype=torch.long)
    barycentric = data["barycentric"].to(device=device, dtype=torch.float32)
    tracks = data["tracks"]
    visibility = data["visibility"]
    current_points = tracks[int(frame_idx), track_indices].to(device=device, dtype=torch.float32)
    current_visibility = visibility[int(frame_idx), track_indices].to(device=device, dtype=torch.bool)
    binding_visibility = visibility[int(data["canonical_bind_frame"]), track_indices].to(
        device=device, dtype=torch.bool
    )
    vertices_cam = solver._verts_cam_batch_from_state(candidate_state)
    predicted = (vertices_cam[:, faces] * barycentric.reshape(1, -1, 3, 1)).sum(dim=2)

    valid = current_visibility & binding_visibility
    valid &= torch.isfinite(current_points).all(dim=-1)
    valid &= current_points[:, 2] > 1e-6
    valid = valid.unsqueeze(0).expand(candidate_count, -1)
    valid = valid & torch.isfinite(predicted).all(dim=-1) & (predicted[..., 2] > 1e-6)
    if not bool(valid.any().item()):
        return torch.zeros((candidate_count,), dtype=torch.float32, device=device)

    per_track = (predicted - current_points.unsqueeze(0)).abs().mean(dim=-1)
    valid_float = valid.to(dtype=per_track.dtype)
    per_candidate = (per_track * valid_float).sum(dim=1) / valid_float.sum(dim=1).clamp_min(1.0)
    visibility_weighting = str(data["visibility_weighting"])
    if visibility_weighting == "uniform":
        frame_confidence = torch.ones((), dtype=per_candidate.dtype, device=device)
    elif visibility_weighting == "sqrt_fraction":
        selected_count = max(int(track_indices.numel()), 1)
        frame_confidence = (
            current_visibility.to(dtype=per_candidate.dtype).sum() / float(selected_count)
        ).clamp(0.0, 1.0).sqrt()
    else:
        raise RuntimeError(
            "active_part_track_3d.visibility_weighting must be 'uniform' or "
            f"'sqrt_fraction', got {visibility_weighting!r}"
        )
    return float(data["value"]) * per_candidate * frame_confidence


def _zero_joint_state(state: ObjectState) -> ObjectState:
    return ObjectState(
        rotation=state.rotation,
        translation=state.translation,
        hinge=torch.zeros_like(state.hinge),
        slider=torch.zeros_like(state.slider),
        scale=state.scale,
    )


def _link_camera_transforms(
    *,
    solver,
    eval_state: ObjectState,
    frame_indices: list[int],
    active_link_id: int,
    zero_joints: bool,
    device: torch.device,
) -> torch.Tensor:
    frame_state = eval_state.select(frame_indices)
    if zero_joints:
        frame_state = _zero_joint_state(frame_state)
    link_transforms = solver._object_link_world_transforms_batch(
        frame_state,
        post_transform=solver.world_to_camera_transform,
    )
    return link_transforms[:, int(active_link_id)].to(device=device, dtype=torch.float32)


def _track3d_ref_transform_loss(
    *,
    solver,
    data: dict,
    eval_state: ObjectState,
    frame_indices: list[int],
    device: torch.device,
) -> torch.Tensor:
    if not frame_indices:
        return torch.zeros((), dtype=torch.float32, device=device)

    frame_t = torch.as_tensor(frame_indices, dtype=torch.long, device=device)
    track_indices = data["track_indices"].to(device=device, dtype=torch.long)
    reference_t = data["reference_frames"].to(device=device, dtype=torch.long)
    current_transforms = _link_camera_transforms(
        solver=solver,
        eval_state=eval_state,
        frame_indices=frame_indices,
        active_link_id=int(data["active_link_id"]),
        zero_joints=False,
        device=device,
    )
    reference_transforms = _link_camera_transforms(
        solver=solver,
        eval_state=eval_state,
        frame_indices=[int(index) for index in reference_t.detach().cpu().tolist()],
        active_link_id=int(data["active_link_id"]),
        zero_joints=str(data["reference_q_mode"]) == "qzero",
        device=device,
    )

    tracks = data["tracks"]
    visibility = data["visibility"]
    reference_points = tracks.index_select(0, reference_t).index_select(1, track_indices)
    current_points = tracks.index_select(0, frame_t).index_select(1, track_indices)
    reference_visibility = visibility.index_select(0, reference_t).index_select(1, track_indices)
    current_visibility = visibility.index_select(0, frame_t).index_select(1, track_indices)

    reference_local = torch.einsum(
        "rij,rnj->rni",
        torch.linalg.inv(reference_transforms),
        F.pad(reference_points, (0, 1), value=1.0),
    )[..., :3]
    predicted = torch.einsum(
        "bij,rnj->brni",
        current_transforms,
        F.pad(reference_local, (0, 1), value=1.0),
    )[..., :3]

    target = current_points[:, None]
    valid = current_visibility[:, None] & reference_visibility[None]
    valid &= torch.isfinite(predicted).all(dim=-1) & torch.isfinite(target).all(dim=-1)
    valid &= (predicted[..., 2] > 1e-6) & (target[..., 2] > 1e-6)
    if bool(data["exclude_same_frame"]):
        valid &= (frame_t[:, None] != reference_t[None, :])[:, :, None]
    if not bool(valid.any().item()):
        return torch.zeros((), dtype=torch.float32, device=device)

    per_pair_track = (predicted - target).abs().mean(dim=-1)
    valid_float = valid.to(dtype=torch.float32)
    per_frame = (
        (per_pair_track * valid_float).sum(dim=(1, 2))
        / valid_float.sum(dim=(1, 2)).clamp_min(1.0)
    )
    visibility_weighting = str(data["visibility_weighting"])
    if visibility_weighting == "uniform":
        frame_confidence = valid.any(dim=(1, 2)).to(dtype=torch.float32)
    elif visibility_weighting == "sqrt_fraction":
        # A frame supported by only a few tracks must not have the same
        # statistical influence as a well-observed frame.  Square-root
        # scaling preserves useful sparse observations without allowing a
        # single noisy track to steer the full articulation trajectory.
        selected_count = max(int(track_indices.numel()), 1)
        visible_fraction = (
            current_visibility.to(dtype=torch.float32).sum(dim=1)
            / float(selected_count)
        ).clamp(0.0, 1.0)
        frame_confidence = visible_fraction.sqrt()
    else:
        raise RuntimeError(
            "active_part_track_3d.visibility_weighting must be 'uniform' or "
            f"'sqrt_fraction', got {visibility_weighting!r}"
        )
    return float(data["value"]) * (per_frame * frame_confidence).sum()


def compute_active_track_losses(
    *,
    solver,
    track_data: dict,
    eval_state: ObjectState,
    vertices_cam: torch.Tensor,
    frame_indices: list[int],
) -> LossTerms:
    """Compute the active track terms prepared for the current stage."""
    losses: LossTerms = {}
    if "surface_track" in track_data:
        losses["surface_track"] = _surface_track_loss(
            solver,
            track_data["surface_track"],
            eval_state,
            vertices_cam,
            frame_indices,
        )
    if "track_2d" in track_data:
        losses["track_2d"] = _track2d_loss(
            track_data["track_2d"],
            vertices_cam,
            frame_indices,
        )
    if "track_3d" in track_data:
        data = track_data["track_3d"]
        if data["mode"] == "surface_f0":
            losses["track_3d"] = _track3d_surface_loss(data, vertices_cam, frame_indices)
        elif data["mode"] == "ref_transform":
            losses["track_3d"] = _track3d_ref_transform_loss(
                solver=solver,
                data=data,
                eval_state=eval_state,
                frame_indices=frame_indices,
                device=vertices_cam.device,
            )
        else:
            raise RuntimeError(f"Unsupported prepared track mode: {data['mode']!r}")
    return losses


def compute_surface_track_gauge_loss(
    *,
    track_data: dict,
    eval_state: ObjectState,
) -> LossTerms:
    """Apply optional soft anchors to the pairwise-flow q gauge."""
    data = track_data["surface_track"]
    losses = {}
    value = float(data["object_init_gauge_value"])
    joint_type = str(data["object_init_joint_type"])
    joint_index = int(data["object_init_joint_index"])
    joint_values = eval_state.hinge if joint_type == "hinge" else eval_state.slider
    if joint_values.ndim != 2 or joint_index >= int(joint_values.shape[1]):
        raise RuntimeError(
            f"Invalid gauge {joint_type} index {joint_index} for state shape "
            f"{tuple(joint_values.shape)}"
        )
    object_init_joint = data["object_init_joint"].to(
        device=joint_values.device,
        dtype=joint_values.dtype,
    )
    if value > 0.0:
        distance_squared = (joint_values[:, joint_index] - object_init_joint).square()
        losses["surface_track_gauge"] = value * distance_squared.amin()
    q0_anchor_value = float(data["object_init_q0_anchor_value"])
    if q0_anchor_value > 0.0:
        q0_distance_squared = (joint_values[0, joint_index] - object_init_joint).square()
        losses["surface_track_q0_anchor"] = q0_anchor_value * q0_distance_squared
    return losses


def apply_surface_track_sync_initialization(
    *,
    track_data: dict,
    state: ObjectState,
    joint_model,
) -> None:
    """Replace the active-joint starting path with the prepared pairwise sync result."""
    if "surface_track" not in track_data:
        return
    data = track_data["surface_track"]
    if "sync_joint_values" not in data:
        return
    joint_type = str(data["sync_joint_type"])
    joint_index = int(data["sync_joint_index"])
    joint_values = state.hinge if joint_type == "hinge" else state.slider
    values = data["sync_joint_values"].to(device=joint_values.device, dtype=joint_values.dtype)
    if values.shape != joint_values[:, joint_index].shape:
        raise RuntimeError(
            "Synchronized q path shape does not match the optimization state: "
            f"sync={tuple(values.shape)} state={tuple(joint_values[:, joint_index].shape)}"
        )
    with torch.no_grad():
        if joint_model is None:
            joint_values[:, joint_index].copy_(values)
        else:
            joint_base = joint_model.hinge_base if joint_type == "hinge" else joint_model.slider_base
            joint_base[:, joint_index].copy_(values)
    print(
        f"[Optimization] initialized active {joint_type} from pairwise synchronization "
        f"index={joint_index} q0={float(values[0].item()):.6g} "
        f"range={float((values.max() - values.min()).item()):.6g}",
        flush=True,
    )


def update_active_track_loss_schedule(
    *,
    track_data: dict,
    iteration: int,
    num_iters: int,
) -> None:
    """Update iteration-dependent weights for active tracking residuals."""
    if "surface_track" not in track_data:
        return
    data = track_data["surface_track"]
    if str(data["mode"]) != "source_soft_surface_flow_pixel_with_decaying_angle":
        return
    if not bool(data["angle_auxiliary_available"]):
        data["angle_auxiliary_current_value"] = 0.0
        return
    if num_iters <= 1 or not 0 <= iteration < num_iters:
        raise RuntimeError("Invalid optimization step for decaying angle tracking")

    decay_start = round(
        (num_iters - 1) * float(data["angle_auxiliary_decay_start_ratio"])
    )
    if iteration <= decay_start:
        weight = float(data["angle_auxiliary_start_value"])
    else:
        decay_progress = float(iteration - decay_start) / float(num_iters - 1 - decay_start)
        weight = float(data["angle_auxiliary_start_value"]) + decay_progress * (
            float(data["angle_auxiliary_end_value"])
            - float(data["angle_auxiliary_start_value"])
        )
    data["angle"]["value"] = weight
    data["angle_auxiliary_current_value"] = weight
