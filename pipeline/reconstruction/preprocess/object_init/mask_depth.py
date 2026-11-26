"""Single-pass mask/depth object initialization."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch

from pipeline.reconstruction.floor_support import object_floor_supported
from pipeline.reconstruction.preprocess.ground_plane import (
    Plane,
    load_ground_plane,
)
from pipeline.reconstruction.optimization.data_loader.assets import (
    load_object_axes,
    load_object_renderer,
)
from pipeline.reconstruction.preprocess.object_init.support import (
    align_pose_xy_to_mask_centroid,
    build_world_yaw_pose_hypotheses,
    extract_support_vertices_for_pose,
    solve_unconstrained_translation,
)
from pipeline.reconstruction.preprocess.camera.io import load_camera_meta
from pipeline.reconstruction.preprocess.object_init.object_pose_refine import (
    refinement_modes,
    refine_grounded_translation_scale,
    refine_object_pose_candidates,
)
from pipeline.utils.camera_utils import make_image_camera
from pipeline.utils.articulation_utils import split_joint_values
from pipeline.utils.human_utils import load_human_batch_world_zup
from pipeline.utils.io import load_mask


def _mask_area(mask_dir: Path, frame_index: int, *, allow_empty: bool = False) -> int:
    path = mask_dir / f"{int(frame_index):05d}.png"
    if not path.is_file():
        raise FileNotFoundError(f"Object-init mask not found: {path}")

    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise RuntimeError(f"Failed to read object-init mask: {path}")

    area = int(np.count_nonzero(mask))
    if area <= 0 and not allow_empty:
        raise RuntimeError(f"Object-init mask is empty: {path}")
    return area


def _largest_nonempty_mask_frame(mask_dir: Path, num_frames: int) -> int:
    """Return the earliest maximum-area frame, ignoring empty masks."""
    best: tuple[int, int] | None = None
    for frame_index in range(num_frames):
        path = mask_dir / f"{frame_index:05d}.png"
        if not path.is_file():
            raise FileNotFoundError(f"Object-init mask not found: {path}")
        mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise RuntimeError(f"Failed to read object-init mask: {path}")
        area = int(np.count_nonzero(mask))
        if area > 0 and (best is None or area > best[1]):
            best = (frame_index, area)
    if best is None:
        raise RuntimeError(f"Object-init has no non-empty full-object mask under {mask_dir}")
    return best[0]


def _select_pre_track_motion_frame(
    video_dir: Path,
    *,
    stride: int,
    motion_threshold_px: float,
    min_visible_tracks: int,
    min_visible_fraction: float = 0.75,
    min_visible_floor: int = 8,
) -> int:
    if stride <= 0:
        raise RuntimeError(
            f"object_init.frame_selection.stride must be positive, got {stride}"
        )
    if motion_threshold_px <= 0.0:
        raise RuntimeError(
            "object_init.frame_selection.motion_threshold_px must be positive, "
            f"got {motion_threshold_px}"
        )
    if min_visible_tracks <= 0:
        raise RuntimeError(
            "object_init.frame_selection.min_visible_tracks must be positive, "
            f"got {min_visible_tracks}"
        )
    if not 0.0 < min_visible_fraction <= 1.0:
        raise RuntimeError(
            "object_init.frame_selection.min_visible_fraction must be in (0,1], "
            f"got {min_visible_fraction}"
        )
    if min_visible_floor <= 0:
        raise RuntimeError(
            "object_init.frame_selection.min_visible_floor must be positive, "
            f"got {min_visible_floor}"
        )

    tracks_path = video_dir / "tracks" / "cotracker3" / "tracks_2d.npz"
    mask_dir = video_dir / "masks" / "objects" / "full"
    if not tracks_path.is_file():
        raise FileNotFoundError(f"Object-init tracks not found: {tracks_path}")
    if not mask_dir.is_dir():
        raise FileNotFoundError(f"Object-init mask directory not found: {mask_dir}")

    with np.load(str(tracks_path)) as payload:
        required = {"tracks_2d", "visibility", "point_source_frame"}
        missing = sorted(required - set(payload.files))
        if missing:
            raise RuntimeError(f"{tracks_path} missing required arrays: {missing}")

        tracks = np.asarray(payload["tracks_2d"], dtype=np.float32)
        visibility = np.asarray(payload["visibility"], dtype=bool)
        source_by_track = np.asarray(
            payload["point_source_frame"], dtype=np.int64
        ).reshape(-1)

    if tracks.ndim != 3 or tracks.shape[2] != 2:
        raise RuntimeError(
            f"{tracks_path} tracks_2d must have shape (T,N,2), got {tracks.shape}"
        )
    if visibility.shape != tracks.shape[:2]:
        raise RuntimeError(
            f"{tracks_path} visibility shape {visibility.shape} does not match {tracks.shape[:2]}"
        )
    if source_by_track.shape[0] != tracks.shape[1]:
        raise RuntimeError(
            f"{tracks_path} point_source_frame length {source_by_track.shape[0]} "
            f"does not match track count {tracks.shape[1]}"
        )

    num_frames = int(tracks.shape[0])
    source_frames = [
        int(value)
        for value in sorted(np.unique(source_by_track).tolist())
        if 0 <= int(value) < num_frames
    ]
    if not source_frames:
        raise RuntimeError(f"{tracks_path} contains no valid source frames")

    track_ids_by_source = {
        source_frame: np.flatnonzero(source_by_track == source_frame)
        for source_frame in source_frames
    }
    # ``motion_observed`` distinguishes a genuinely static frame from a track
    # visibility blind spot.  Treating both as zero motion can make an already
    # articulated, large-mask frame win the neutral-frame search.
    sampled: list[tuple[int, float, int, bool]] = []
    for frame_index in range(0, num_frames, stride):
        best_motion = 0.0
        motion_observed = False
        for source_frame in source_frames:
            if source_frame >= frame_index:
                continue

            track_ids = track_ids_by_source[source_frame]
            visible = (
                visibility[source_frame, track_ids] & visibility[frame_index, track_ids]
            )
            # ``min_visible_tracks`` was tuned for dense sliding-window tracks
            # (typically 2048 queries per source frame).  Online sparse tracks
            # can legitimately contain fewer tracks in total, so an absolute
            # threshold would silently ignore their early motion and select an
            # already-articulated initialization frame.  Cap it by a conservative
            # fraction of the available source tracks; dense inputs preserve the
            # historical absolute threshold exactly.
            available = int(track_ids.size)
            required_visible = min(
                min_visible_tracks,
                available,
                max(min_visible_floor, int(np.ceil(min_visible_fraction * available))),
            )
            if int(visible.sum()) < required_visible:
                continue

            motion_observed = True
            visible_ids = track_ids[visible]
            displacement = np.linalg.norm(
                tracks[frame_index, visible_ids] - tracks[source_frame, visible_ids],
                axis=1,
            )
            best_motion = max(best_motion, float(np.percentile(displacement, 90.0)))

        area = _mask_area(mask_dir, frame_index, allow_empty=True)
        if area == 0:
            print(f"[object_init] skip fully occluded frame={frame_index}: empty full-object mask")
            continue
        sampled.append((frame_index, best_motion, area, motion_observed))

    if not sampled:
        return _largest_nonempty_mask_frame(mask_dir, num_frames)

    # The first valid sample is the temporal baseline and is eligible even
    # though no earlier source exists from which to measure displacement.
    baseline_frame = int(sampled[0][0])

    onset_frame = next(
        (
            frame_index
            for frame_index, motion, _area, motion_observed in sampled
            if motion_observed and motion > motion_threshold_px
        ),
        None,
    )
    if onset_frame is None:
        reliable = [
            (frame_index, area)
            for frame_index, _motion, area, motion_observed in sampled
            if motion_observed or frame_index == baseline_frame
        ]
        fallback_frame = (
            int(max(reliable, key=lambda row: row[1])[0])
            if reliable
            else _largest_nonempty_mask_frame(mask_dir, num_frames)
        )
        print(
            "[object_init] pre_track_motion_max_area found no motion onset; "
            f"using largest reliably observed full-object mask frame={fallback_frame} "
            f"(threshold_px={motion_threshold_px}, stride={stride}, "
            f"min_visible_tracks={min_visible_tracks})"
        )
        return fallback_frame

    candidates = [
        (frame_index, area)
        for frame_index, _motion, area, motion_observed in sampled
        if frame_index < onset_frame
        and (motion_observed or frame_index == baseline_frame)
    ]
    if not candidates:
        raise RuntimeError(
            f"pre_track_motion_max_area found no valid frame before onset={onset_frame}"
        )
    return int(max(candidates, key=lambda row: row[1])[0])


def select_object_init_frame(video_dir: Path, frame_selection_cfg) -> int:
    video_dir = Path(video_dir).expanduser().resolve()
    strategy = str(frame_selection_cfg["strategy"])
    if strategy == "fixed":
        frame_index = int(frame_selection_cfg["frame_index"])
        if frame_index < 0:
            raise RuntimeError(
                "object_init.frame_selection.frame_index must be non-negative, "
                f"got {frame_index}"
            )
        _mask_area(video_dir / "masks" / "objects" / "full", frame_index)
        return frame_index

    if strategy == "pre_track_motion_max_area":
        return _select_pre_track_motion_frame(
            video_dir,
            stride=int(frame_selection_cfg["stride"]),
            motion_threshold_px=float(frame_selection_cfg["motion_threshold_px"]),
            min_visible_tracks=int(frame_selection_cfg["min_visible_tracks"]),
            min_visible_fraction=float(frame_selection_cfg["min_visible_fraction"]),
            min_visible_floor=int(frame_selection_cfg["min_visible_floor"]),
        )

    if strategy == "largest_mask_area":
        return _largest_nonempty_mask_frame(
            video_dir / "masks" / "objects" / "full",
            num_frames=len(list((video_dir / "frames").glob("*"))),
        )

    raise RuntimeError(
        "object_init.frame_selection.strategy must be 'fixed', "
        "'pre_track_motion_max_area', or 'largest_mask_area', got "
        f"{strategy!r}"
    )


def _normalize_horizontal(vector: np.ndarray, name: str) -> np.ndarray:
    """Project a direction onto the horizontal plane and normalize it."""
    value = np.asarray(vector, dtype=np.float64).reshape(3).copy()
    value[2] = 0.0
    norm = float(np.linalg.norm(value))

    if norm <= 1.0e-8:
        raise RuntimeError(
            f"{name} has no horizontal component for world-Z yaw initialization"
        )

    return value / norm


def _human_facing_yaw(
    object_front_dir: np.ndarray,
    human_front_world: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Return the yaw that turns the object front toward the human."""
    object_front = _normalize_horizontal(object_front_dir, "object canonical front")
    target_front = _normalize_horizontal(-np.asarray(human_front_world), "human front")
    object_angle = np.arctan2(object_front[1], object_front[0])
    target_angle = np.arctan2(target_front[1], target_front[0])
    yaw = np.rad2deg(target_angle - object_angle)

    return float((yaw + 180.0) % 360.0 - 180.0), target_front.astype(np.float32)


def _camera_facing_yaw(
    object_front_dir: np.ndarray,
    T_c2w: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Return the yaw that turns the object front toward the camera."""
    target_world = np.asarray(T_c2w, dtype=np.float64)[:3, :3] @ np.asarray(
        [0.0, 0.0, -1.0], dtype=np.float64
    )
    target_world = _normalize_horizontal(target_world, "camera-facing direction")
    object_front = _normalize_horizontal(object_front_dir, "object canonical front")
    yaw = np.rad2deg(
        np.arctan2(target_world[1], target_world[0])
        - np.arctan2(object_front[1], object_front[0])
    )

    return float((yaw + 180.0) % 360.0 - 180.0), target_world.astype(np.float32)


def _load_observation(video_dir: Path, frame_index: int):
    """Load the mask, depth, and camera matrices for one observation frame."""
    depth_path = video_dir / "depth" / "depth.npy"
    if not depth_path.is_file():
        raise FileNotFoundError(f"Aligned object-init depth not found: {depth_path}")

    depth_sequence = np.load(str(depth_path), mmap_mode="r")
    if depth_sequence.ndim != 3 or frame_index >= depth_sequence.shape[0]:
        raise RuntimeError(
            f"Aligned depth must have shape (T,H,W) and contain frame {frame_index}, "
            f"got {depth_sequence.shape}"
        )

    depth = np.asarray(depth_sequence[frame_index], dtype=np.float32).copy()
    mask = np.asarray(
        load_mask(video_dir / "masks" / "objects" / "full", frame_index), dtype=np.uint8
    )
    if depth.shape != mask.shape:
        raise RuntimeError(
            f"object-init mask/depth shape mismatch: {mask.shape} != {depth.shape}"
        )

    camera = load_camera_meta(video_dir)
    K = np.asarray(camera["intrinsics"]["K_fullimg"], dtype=np.float32).reshape(3, 3)
    T_c2w = np.asarray(camera["extrinsics"]["T_c2w"], dtype=np.float32).reshape(4, 4)
    T_w2c = np.asarray(camera["extrinsics"]["T_w2c"], dtype=np.float32).reshape(4, 4)

    return mask, depth, K, T_c2w, T_w2c


def _estimate_object_scale(depth, mask, K, vertices) -> float:
    """Compare the observed metric box diagonal with the rest mesh diagonal."""
    binary_mask = (mask > 0).astype(np.uint8)
    interior = cv2.erode(binary_mask, np.ones((5, 5), np.uint8), iterations=2)
    if interior.sum() < 10:
        interior = binary_mask
    depths = depth[interior > 0]
    depths = depths[depths > 0.001]
    if depths.size == 0:
        raise RuntimeError("No valid depth values within object mask")
    ys, xs = np.nonzero(binary_mask)
    pixel_diagonal = np.hypot(float(np.ptp(xs)), float(np.ptp(ys)))
    focal_length = (K[0, 0] + K[1, 1]) / 2.0
    mesh_diagonal = float(np.linalg.norm(np.ptp(vertices, axis=0)))
    if mesh_diagonal < 1e-8:
        raise RuntimeError("Degenerate CAD model (zero bounding box diagonal)")
    return float(pixel_diagonal * float(np.median(depths)) / focal_length / mesh_diagonal)


def initialize_mask_depth(
    *,
    video_dir: Path,
    config,
    object_source_uri: str | Path,
    debug_mode: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    """Return pose, xyz scale, joint seeds, and support geometry without writing files."""
    object_init_cfg = config["reconstruction"]["preprocess"]["object_init"]
    grounded_cfg = object_init_cfg["grounded_init"]
    grounded_enabled = bool(grounded_cfg["enabled"]) and object_floor_supported(config)
    frame_index = select_object_init_frame(
        video_dir, object_init_cfg["frame_selection"]
    )
    mask, depth, K, T_c2w, T_w2c = _load_observation(video_dir, frame_index)

    device_name = str(config["system"]["device"])
    device = torch.device("cuda:0" if device_name == "cuda" else device_name)

    renderer = load_object_renderer(
        object_source_uri=Path(object_source_uri).expanduser().resolve(),
        device=device,
    )
    object_front_dir, object_up_dir = load_object_axes(renderer)

    joint_values = renderer.asset.default_joint_values()
    if unknown := set(object_init_cfg["joint_values"]).difference(joint_values):
        raise ValueError(f"Unknown initial joint names: {', '.join(sorted(unknown))}")
    joint_values.update(object_init_cfg["joint_values"])
    hinge, slider = split_joint_values(renderer, joint_values)

    scale = _estimate_object_scale(depth, mask, K, renderer.get_combined_mesh().vertices)
    if debug_mode:
        print(f"[object_init] Estimated metric scale: {scale:.6f}")

    yaw_strategy = str(object_init_cfg["yaw_seed"]["strategy"])
    human_batch = load_human_batch_world_zup(
        video_dir=video_dir,
        smplx_model_path=str(
            Path(object_init_cfg["smplx_model_path"]).expanduser().resolve()
        ),
        max_frames=frame_index + 1,
    )
    if len(human_batch["front_dirs"]) <= frame_index:
        raise RuntimeError(
            f"object init requires human orientation for frame {frame_index}"
        )

    if yaw_strategy == "human_facing":
        yaw_deg, target_front_world = _human_facing_yaw(
            object_front_dir,
            human_batch["front_dirs"][frame_index],
        )
    elif yaw_strategy == "camera_facing":
        yaw_deg, target_front_world = _camera_facing_yaw(object_front_dir, T_c2w)
    else:
        raise RuntimeError(
            "object_init.yaw_seed.strategy must be 'human_facing' or 'camera_facing', "
            f"got {yaw_strategy!r}"
        )

    tensor_asset = renderer.asset.tensorize(
        device=device,
        dtype=torch.float32,
        include_materials=False,
    )
    hinge_fk, slider_fk = split_joint_values(renderer, joint_values, tensor_asset=tensor_asset)
    seed_pose = build_world_yaw_pose_hypotheses(
        translation_cam=np.zeros(3, dtype=np.float32),
        T_c2w=T_c2w,
        T_w2c=T_w2c,
        num_yaw_hypotheses=1,
        yaw_values_deg=np.asarray([yaw_deg], dtype=np.float64),
        yaw_override_deg=None,
    )[0]
    translation = solve_unconstrained_translation(
        R_cam=np.asarray(seed_pose["pose"], dtype=np.float64)[:3, :3],
        hinge_vals=hinge_fk,
        slider_vals=slider_fk,
        scale=scale,
        tensor_asset=tensor_asset,
        mask_input=mask,
        depth_input=depth,
        K=K,
        device=device,
    )
    pose_cam = np.asarray(seed_pose["pose"], dtype=np.float64).reshape(4, 4)
    pose_cam[:3, 3] = np.asarray(translation["translation_cam"], dtype=np.float64)
    pose_cam, _alignment = align_pose_xy_to_mask_centroid(
        renderer=renderer,
        scale=scale,
        hinge_vals=hinge,
        slider_vals=slider,
        pose_4x4=pose_cam,
        mask_input=mask,
        K=K,
        device=device,
    )
    scale_xyz = np.full(3, scale, dtype=np.float32)

    ground_target_gap_m = float(grounded_cfg["target_gap_m"])
    ground_plane_camera: Plane | None = None
    support_vertex_indices: np.ndarray | None = None
    if grounded_enabled:
        world_support = config["world"]["support"]
        if (
            str(world_support["geometry_type"]) != "plane"
            or str(world_support["plane_source"]) != "floor"
        ):
            raise RuntimeError(
                "object_init.grounded_init requires world.support "
                "geometry_type='plane' and plane_source='floor'"
            )
        configured_plane_offset = world_support["plane_offset"]
        ground_plane_camera = (
            load_ground_plane(video_dir)
            if configured_plane_offset is None
            else Plane(
                normal=np.asarray([0.0, 0.0, 1.0], dtype=np.float32),
                offset=float(configured_plane_offset),
            ).transformed(T_w2c)
        )
        seed_support = extract_support_vertices_for_pose(
            renderer=renderer,
            tensor_asset=tensor_asset,
            pose_cam=np.asarray(pose_cam, dtype=np.float32),
            hinge_vals=hinge_fk,
            slider_vals=slider_fk,
            scale=scale_xyz,
            object_up_dir=object_up_dir,
            device=device,
        )
        support_vertex_indices = np.asarray(
            seed_support["support_vertex_indices"], dtype=np.int64
        )

    refine_cfg = object_init_cfg["refine"]
    rotation_mode, yaw_update = refinement_modes(refine_cfg)
    soft_support = None
    if bool(refine_cfg["enabled"]):
        if yaw_strategy != "human_facing":
            raise RuntimeError(
                "object_init.refine.enabled currently requires "
                "yaw_seed.strategy='human_facing'"
            )

        refine_kwargs = {
            "renderer": renderer,
            "tensor_asset": tensor_asset,
            "pose_cam": np.asarray(pose_cam, dtype=np.float32),
            "scale_xyz": scale_xyz,
            "hinge": hinge_fk,
            "slider": slider_fk,
            "object_front_dir": object_front_dir,
            "human_root_world": np.asarray(
                human_batch["joints"][frame_index, 0], dtype=np.float32
            ),
            "T_c2w": T_c2w,
            "K": K,
            "target_mask": np.asarray(mask > 0, dtype=np.uint8),
            "target_depth": depth,
            "yaw_seed_cfg": object_init_cfg["yaw_seed"],
            "refine_cfg": refine_cfg,
            "debug_mode": debug_mode,
            "debug_dir": video_dir / "object_init",
        }
        refined_candidates = refine_object_pose_candidates(**refine_kwargs)
        default_winner = int(refined_candidates["default_winner_index"])
        pose_cam = np.asarray(refined_candidates["poses_cam"], dtype=np.float32)[
            default_winner
        ]
        scale_xyz = np.asarray(refined_candidates["scales_xyz"], dtype=np.float32)[
            default_winner
        ]
        best_loss = float(
            np.asarray(refined_candidates["appearance_losses"])[default_winner]
        )
        human_loss = float(
            np.asarray(refined_candidates["human_position_losses"])[default_winner]
        )
        if debug_mode:
            print(
                f"[object_init:debug] frame={frame_index} loss={best_loss:.6f} "
                f"human_position_loss={human_loss:.6f}"
            )

    if grounded_enabled:
        refined_support = extract_support_vertices_for_pose(
            renderer=renderer,
            tensor_asset=tensor_asset,
            pose_cam=pose_cam,
            hinge_vals=hinge_fk,
            slider_vals=slider_fk,
            scale=scale_xyz,
            object_up_dir=object_up_dir,
            device=device,
        )
        support_vertex_indices = np.asarray(
            refined_support["support_vertex_indices"], dtype=np.int64
        )
        pose_cam, scale_xyz, soft_support = refine_grounded_translation_scale(
            renderer=renderer,
            tensor_asset=tensor_asset,
            pose_cam=pose_cam,
            scale_xyz=scale_xyz,
            hinge=hinge_fk,
            slider=slider_fk,
            support_vertex_indices=support_vertex_indices,
            plane_normal=ground_plane_camera.normal,
            plane_offset=ground_plane_camera.offset,
            target_gap_m=ground_target_gap_m,
            K=K,
            target_mask=mask,
            target_depth=depth,
            refine_cfg=refine_cfg,
            soft_cfg=grounded_cfg["soft_support"],
        )

    hard_projection = None
    support_raw = extract_support_vertices_for_pose(
        renderer=renderer,
        tensor_asset=tensor_asset,
        pose_cam=np.asarray(pose_cam, dtype=np.float32),
        hinge_vals=hinge_fk,
        slider_vals=slider_fk,
        scale=scale_xyz,
        object_up_dir=object_up_dir,
        device=device,
        support_vertex_indices=support_vertex_indices,
    )
    if grounded_enabled:
        final_gap_before_projection_m = float(
            np.min(
                ground_plane_camera.signed_height(
                    support_raw["support_vertices_cam"]
                )
            )
        )
        plane_normal = np.asarray(ground_plane_camera.normal, dtype=np.float32)
        if not np.isclose(np.linalg.norm(plane_normal), 1.0, atol=1.0e-6):
            raise RuntimeError("ground plane normal must be unit length")
        translation_camera_m = -(
            final_gap_before_projection_m - ground_target_gap_m
        ) * plane_normal
        pose_cam = np.asarray(pose_cam, dtype=np.float32).copy()
        pose_cam[:3, 3] += translation_camera_m
        support_raw = extract_support_vertices_for_pose(
            renderer=renderer,
            tensor_asset=tensor_asset,
            pose_cam=pose_cam,
            hinge_vals=hinge_fk,
            slider_vals=slider_fk,
            scale=scale_xyz,
            object_up_dir=object_up_dir,
            device=device,
            support_vertex_indices=support_vertex_indices,
        )
        hard_projection = {
            "source": "post_soft_support",
            "translation_camera_m": translation_camera_m.tolist(),
            "final_gap_before_projection_m": final_gap_before_projection_m,
            "target_gap_m": ground_target_gap_m,
            "rotation_changed": False,
            "scale_changed": False,
            "yaw_changed": False,
        }
    support = {
        "init_frame_index": int(frame_index),
        "frame_selection_strategy": str(object_init_cfg["frame_selection"]["strategy"]),
        "vertex_indices": support_raw["support_vertex_indices"]
        .astype(np.int64)
        .tolist(),
        "normal_cam": np.asarray(support_raw["normal_cam"], dtype=np.float32).tolist(),
        "centroid_cam": np.asarray(
            support_raw["centroid_cam"], dtype=np.float32
        ).tolist(),
        "grounded_init": {"enabled": grounded_enabled},
        "refinement": {
            "rotation_mode": rotation_mode,
            "yaw_update": yaw_update,
            "human_position_loss_weight": float(refine_cfg["human_position_loss_weight"]),
        },
    }
    if grounded_enabled:
        final_gap_m = float(
            np.min(ground_plane_camera.signed_height(support_raw["support_vertices_cam"]))
        )
        support["grounded_init"].update(
            {
                "scene_plane_camera": ground_plane_camera.as_dict(),
                "target_gap_m": ground_target_gap_m,
                "final_min_gap_m": final_gap_m,
                "soft_support": soft_support,
                "hard_projection": hard_projection,
                "strict_equality": True,
            }
        )

    return (
        np.asarray(pose_cam, dtype=np.float32),
        np.asarray(scale_xyz, dtype=np.float32),
        np.asarray(hinge, dtype=np.float32),
        np.asarray(slider, dtype=np.float32),
        support,
    )
