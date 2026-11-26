"""Sequence data loaders for articulated object optimization."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch

from pipeline.reconstruction.floor_support import object_floor_supported
from pipeline.utils.io import (
    load_depth_sequence,
    load_frames,
    load_mask_float,
    load_video_fps,
)
from pipeline.utils.camera_utils import (
    make_image_camera,
    scale_intrinsics_for_resolution,
)
from pipeline.utils.human_utils import build_mano_contact_vertex_table, load_human_batch_world_zup
from pipeline.reconstruction.preprocess.camera.io import load_camera_meta
from pipeline.reconstruction.preprocess.contact.labels import (
    CONTACT_LABELS_FILENAME,
    FINGERTIP_MODE,
    load_contact_labels,
)
from pipeline.utils.masks import mask_centroid


_SMPLX_SOLE_VERTEX_IDS = np.asarray((8846, 5770, 8635, 8463), dtype=np.int64)


def _human_support_surface_z(human_batch: dict, smplx_model) -> float:
    """Use persisted root-Z support height, with a legacy fallback for old preprocess."""
    motion_meta = human_batch.get("motion_meta", {})
    if isinstance(motion_meta, dict):
        support_z = motion_meta.get("support_surface_z_m")
        if support_z is not None and np.isfinite(float(support_z)):
            return float(support_z)

    vertices = np.asarray(human_batch["vertices"], dtype=np.float32)
    if vertices.ndim != 3 or vertices.shape[-1] != 3:
        raise ValueError(f"human vertices must have shape (T,V,3), got {vertices.shape}")
    if vertices.shape[1] <= int(_SMPLX_SOLE_VERTEX_IDS.max()):
        raise RuntimeError("SMPL-X mesh does not contain the standard heel/toe landmarks")
    sole_points = vertices[:, _SMPLX_SOLE_VERTEX_IDS]

    from pipeline.reconstruction.preprocess.human.root_z_alignment import (
        GroundPlaneAlignmentConfig,
        solve_human_anchored_ground_plane,
    )

    estimate = solve_human_anchored_ground_plane(
        sole_points,
        plane_normal=np.asarray([0.0, 0.0, 1.0], dtype=np.float32),
        plane_offset=0.0,
        config=GroundPlaneAlignmentConfig(),
    )
    support_z = estimate.summary.get("support_height_before_median_m")
    if support_z is not None and np.isfinite(float(support_z)):
        return float(support_z)

    # Degenerate clips with no static support still use a robust sequence
    # quantile, never a single-frame global minimum.
    per_frame_min = np.minimum(
        sole_points[:, :2, 2].min(axis=1),
        sole_points[:, 2:, 2].min(axis=1),
    )
    return float(np.quantile(per_frame_min, 0.10))


def _grasp_loss_enabled(grasp_cfg) -> bool:
    return any(
        value > 0.0
        for value in (
            grasp_cfg.dis,
            grasp_cfg.fc,
            grasp_cfg.pen,
            grasp_cfg.prior,
            grasp_cfg.spen,
        )
    )


def _contact_supervision_enabled(optimization_cfg, stage_cfgs: list) -> bool:
    loss_cfgs = [optimization_cfg.loss, *(stage_cfg.loss for stage_cfg in stage_cfgs)]
    return any(
        loss.contact > 0.0
        or loss.contact_region_topk > 0.0
        or _grasp_loss_enabled(loss.grasp)
        or loss.object_local_contact_region > 0.0
        or loss.object_local_contact_temporal.velocity > 0.0
        or loss.object_local_contact_temporal.acceleration > 0.0
        or (
            bool(loss.no_contact_articulation.enabled)
            and "contact" in str(loss.no_contact_articulation.source)
        )
        for loss in loss_cfgs
    )


def _load_contact_batch(
    *,
    paths: dict,
    cfg,
    num_frames: int,
    smplx_assets: dict,
    stage_cfgs: list,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    optimization_cfg = cfg.optimization
    if not _contact_supervision_enabled(optimization_cfg, stage_cfgs):
        print("[Optimization] Hand/object contact schedule: disabled (contact losses <= 0)")
        return None

    labels_path = Path(paths["video_dir"]).resolve() / "contact" / CONTACT_LABELS_FILENAME
    labels = load_contact_labels(labels_path, expected_num_frames=num_frames)
    contact_mode = FINGERTIP_MODE
    geometry_cfg = optimization_cfg.contact
    contact_table = build_mano_contact_vertex_table(
        contact_mode=contact_mode,
        smplx_model_path=smplx_assets["model_path"],
        vertices_per_label=int(geometry_cfg.vertices_per_label),
        surface_side=str(geometry_cfg.surface_side),
        smplx_model=smplx_assets["model"],
    )
    vertex_ids = contact_table["contact_smplx_vertex_ids"].astype(np.int64)
    valid_mask = contact_table["contact_vertex_valid_mask"].astype(np.bool_)
    target_names = contact_table["contact_label_names"].astype("U32").reshape(-1)

    contact_frame_mask = labels.reshape(num_frames, -1).any(axis=1)
    print(
        "[Optimization] Hand/object contact schedule: "
        f"vlm_contact_frames={int(contact_frame_mask.sum())}/{num_frames}, "
        f"mode={contact_mode}, contact_labels={labels_path}"
    )
    return labels, vertex_ids, valid_mask, target_names


def load_mask_batch(
    *,
    paths: dict,
    cfg,
    frames: list[np.ndarray],
    intrinsics: np.ndarray,
    num_frames: int,
    stage_cfgs: list,
) -> dict:
    """Load object mask tensors and pixel-center targets at the mask-loss resolution."""
    video_dir = Path(paths["video_dir"])
    device = paths["device"]
    mask_dir = video_dir / "masks" / "objects" / "full"
    human_mask_dir = video_dir / "masks" / "human"
    occlusion_cfg = cfg.optimization.occlusion

    visual_stages = [
        stage_cfg
        for stage_cfg in stage_cfgs
        if float(stage_cfg.loss.mask.value) > 0.0
        or float(stage_cfg.loss.mask.center) > 0.0
        or float(stage_cfg.loss.part_mask.value) > 0.0
        or float(stage_cfg.loss.depth) > 0.0
        or (bool(stage_cfg.solver.use_rgb_optim_loss) and float(stage_cfg.loss.rgb) > 0.0)
    ]
    mask_cfgs = [stage_cfg.loss.mask for stage_cfg in visual_stages]
    for mask_cfg in mask_cfgs:
        if int(mask_cfg.loss_resolution) != 0:
            raise RuntimeError("mask.loss_resolution must be 0; optimization uses the source resolution")
    if len({int(mask_cfg.supervision_max_frames) for mask_cfg in mask_cfgs}) > 1:
        raise RuntimeError("Enabled stages must use one mask.supervision_max_frames")
    mask_supervision_max_frames = int(mask_cfgs[0].supervision_max_frames) if mask_cfgs else 0

    part_mask_cfgs = [
        stage_cfg.loss.part_mask
        for stage_cfg in stage_cfgs
        if float(stage_cfg.loss.part_mask.value) > 0.0
    ]
    if len(
        {
            (
                str(part_cfg.dir),
                float(part_cfg.min_area_px),
                int(part_cfg.supervision_max_frames),
            )
            for part_cfg in part_mask_cfgs
        }
    ) > 1:
        raise RuntimeError("Enabled stages must use one part-mask source and frame cap")
    part_mask_cfg = part_mask_cfgs[0] if part_mask_cfgs else None
    use_mask_loss = any(float(stage_cfg.loss.mask.value) > 0.0 for stage_cfg in stage_cfgs)
    use_mask_center = any(float(stage_cfg.loss.mask.center) > 0.0 for stage_cfg in stage_cfgs)
    use_part_mask_loss = bool(part_mask_cfgs)
    use_rgb_loss = any(
        bool(stage_cfg.solver.use_rgb_optim_loss) and float(stage_cfg.loss.rgb) > 0.0
        for stage_cfg in stage_cfgs
    )
    use_depth_loss = any(float(stage_cfg.loss.depth) > 0.0 for stage_cfg in stage_cfgs)
    source_height, source_width = frames[0].shape[:2]
    mask_loss_height, mask_loss_width = source_height, source_width
    use_object_mask = use_mask_loss or use_mask_center or use_rgb_loss or use_depth_loss
    mask_center_normalize = 2.0 / float(mask_loss_height + mask_loss_width)
    mask_gt_seq = [None] * num_frames
    part_mask_gt_seq = [None] * num_frames
    mask_camera_seq = [None] * num_frames
    per_frame_center_targets = [None] * num_frames
    human_mask_seq = [None] * num_frames

    if not use_object_mask and not use_part_mask_loss:
        return {
            "mask_gt_seq": mask_gt_seq,
            "part_mask_gt_seq": part_mask_gt_seq,
            "mask_camera_seq": mask_camera_seq,
            "per_frame_center_targets": per_frame_center_targets,
            "human_mask_seq": human_mask_seq,
            "mask_center_normalize": mask_center_normalize,
            "mask_loss_height": mask_loss_height,
            "mask_loss_width": mask_loss_width,
            "use_rgb_loss": use_rgb_loss,
        }

    scaled_intrinsics = scale_intrinsics_for_resolution(
        intrinsics,
        source_height=source_height,
        source_width=source_width,
        target_height=mask_loss_height,
        target_width=mask_loss_width,
    )
    mask_camera = make_image_camera(
        camera_intrinsics=scaled_intrinsics,
        width=mask_loss_width,
        height=mask_loss_height,
        znear=0.001,
        zfar=100.0,
    )

    part_mask_dir = None
    part_mask_min_area_px = 0.0
    if use_part_mask_loss:
        if part_mask_cfg is None:
            raise RuntimeError("Active part-mask loss requires a part-mask configuration")
        part_mask_dir = Path(str(part_mask_cfg.dir))
        if not part_mask_dir.is_absolute():
            part_mask_dir = video_dir / part_mask_dir
        if not part_mask_dir.is_dir():
            raise FileNotFoundError(f"Part-mask supervision directory not found: {part_mask_dir}")
        part_mask_min_area_px = float(part_mask_cfg.min_area_px)

    use_human_occlusion = bool(occlusion_cfg["enabled"]) and (
        bool(occlusion_cfg["apply_to_mask_loss"]) or bool(occlusion_cfg["apply_to_depth_loss"])
    )
    human_dilation_px = int(occlusion_cfg["human_mask_dilation_px"])
    human_dilation_kernel = None
    if use_human_occlusion and human_dilation_px > 0:
        kernel_size = 2 * human_dilation_px + 1
        human_dilation_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (kernel_size, kernel_size),
        )

    for frame_idx in range(num_frames):
        mask_image = None
        if use_object_mask:
            mask_image = load_mask_float(mask_dir, frame_idx).astype(np.float32)
            if mask_loss_height != source_height or mask_loss_width != source_width:
                # Object masks are resized once into the resolution used by mask rendering/loss.
                mask_image = cv2.resize(
                    mask_image,
                    dsize=(mask_loss_width, mask_loss_height),
                    interpolation=cv2.INTER_NEAREST,
                ).astype(np.float32)
            mask_gt_seq[frame_idx] = torch.as_tensor(mask_image, dtype=torch.float32, device=device)
        mask_camera_seq[frame_idx] = mask_camera
        if use_part_mask_loss:
            if part_mask_dir is None:
                raise RuntimeError("Part-mask directory was not initialized")
            part_mask_image = load_mask_float(part_mask_dir, frame_idx).astype(np.float32)
            if mask_loss_height != source_height or mask_loss_width != source_width:
                part_mask_image = cv2.resize(
                    part_mask_image,
                    dsize=(mask_loss_width, mask_loss_height),
                    interpolation=cv2.INTER_NEAREST,
                ).astype(np.float32)
            if float(part_mask_image.sum()) >= part_mask_min_area_px:
                part_mask_gt_seq[frame_idx] = torch.as_tensor(
                    part_mask_image,
                    dtype=torch.float32,
                    device=device,
                )

        if use_human_occlusion:
            human_mask = load_mask_float(human_mask_dir, frame_idx).astype(np.float32)
            if mask_loss_height != source_height or mask_loss_width != source_width:
                human_mask = cv2.resize(
                    human_mask,
                    dsize=(mask_loss_width, mask_loss_height),
                    interpolation=cv2.INTER_NEAREST,
                ).astype(np.float32)
            if human_dilation_kernel is not None:
                human_mask = cv2.dilate(
                    (human_mask > 0.5).astype(np.uint8),
                    human_dilation_kernel,
                    iterations=1,
                ).astype(np.float32)
            else:
                human_mask = (human_mask > 0.5).astype(np.float32)
            human_mask_seq[frame_idx] = torch.as_tensor(human_mask, dtype=torch.float32, device=device)

        if mask_image is not None:
            center = mask_centroid(mask_image)
            if center is not None:
                per_frame_center_targets[frame_idx] = torch.as_tensor(center, dtype=torch.float32, device=device)

    if mask_supervision_max_frames > 0:
        keep_ids = np.linspace(
            0,
            num_frames - 1,
            num=min(mask_supervision_max_frames, num_frames),
            dtype=np.int64,
        )
        keep = {int(frame_idx) for frame_idx in keep_ids.tolist()}
        for frame_idx in range(num_frames):
            if frame_idx in keep:
                continue
            mask_gt_seq[frame_idx] = None
            per_frame_center_targets[frame_idx] = None
            if not use_part_mask_loss and not use_rgb_loss:
                mask_camera_seq[frame_idx] = None
                human_mask_seq[frame_idx] = None
        print(f"[Optimization] Mask supervision subset: {len(keep)}/{num_frames} frames")

    if use_part_mask_loss and part_mask_cfg is not None and part_mask_cfg.supervision_max_frames > 0:
        keep_ids = np.linspace(
            0,
            num_frames - 1,
            num=min(part_mask_cfg.supervision_max_frames, num_frames),
            dtype=np.int64,
        )
        keep = {int(frame_idx) for frame_idx in keep_ids.tolist()}
        for frame_idx in range(num_frames):
            if frame_idx in keep:
                continue
            part_mask_gt_seq[frame_idx] = None
        print(f"[Optimization] Part-mask supervision subset: {len(keep)}/{num_frames} frames")

    return {
        "mask_gt_seq": mask_gt_seq,
        "part_mask_gt_seq": part_mask_gt_seq,
        "mask_camera_seq": mask_camera_seq,
        "per_frame_center_targets": per_frame_center_targets,
        "human_mask_seq": human_mask_seq,
        "mask_center_normalize": mask_center_normalize,
        "mask_loss_height": mask_loss_height,
        "mask_loss_width": mask_loss_width,
        "use_rgb_loss": use_rgb_loss,
    }


def load_track_batch(tracks_path: Path, max_frames: int | None) -> dict:
    """Load full-sequence 2D point tracks and trim them to the requested frame count."""
    tracks_path = Path(tracks_path).resolve()
    if not tracks_path.exists():
        raise RuntimeError(f"2D point tracks not found: {tracks_path}")

    with np.load(str(tracks_path), allow_pickle=False) as data:
        tracks_2d = np.asarray(data["tracks_2d"], dtype=np.float32)
        visibility = np.asarray(data["visibility"], dtype=np.bool_)
        point_source_frame = np.asarray(data["point_source_frame"], dtype=np.int32)
        tracks_3d = np.asarray(data["tracks_3d"], dtype=np.float32) if "tracks_3d" in data.files else None
        visibility_3d = np.asarray(data["visibility_3d"], dtype=np.bool_) if "visibility_3d" in data.files else None
        tracks_3d_frame = str(data["tracks_3d_frame"].item()) if "tracks_3d_frame" in data.files else ""
    if tracks_2d.ndim != 3 or tracks_2d.shape[-1] != 2:
        raise RuntimeError(f"tracks_2d must have shape [T,N,2], got {tracks_2d.shape}: {tracks_path}")
    if visibility.shape != tracks_2d.shape[:2]:
        raise RuntimeError(f"visibility must have shape {tracks_2d.shape[:2]}, got {visibility.shape}: {tracks_path}")
    if point_source_frame.shape != (tracks_2d.shape[1],):
        raise RuntimeError(
            "point_source_frame must have shape "
            f"{(tracks_2d.shape[1],)}, got {point_source_frame.shape}: {tracks_path}"
        )
    if tracks_3d is not None:
        expected_tracks_3d_shape = (tracks_2d.shape[0], tracks_2d.shape[1], 3)
        if tracks_3d.shape != expected_tracks_3d_shape:
            raise RuntimeError(
                f"tracks_3d must have shape {expected_tracks_3d_shape}, got {tracks_3d.shape}: {tracks_path}"
            )
        if tracks_3d_frame != "camera":
            raise RuntimeError(f"tracks_3d_frame must be 'camera', got {tracks_3d_frame!r}: {tracks_path}")
    if visibility_3d is not None and visibility_3d.shape != tracks_2d.shape[:2]:
        raise RuntimeError(
            f"visibility_3d must have shape {tracks_2d.shape[:2]}, got {visibility_3d.shape}: {tracks_path}"
        )
    if (tracks_3d is None) != (visibility_3d is None):
        raise RuntimeError(f"tracks_3d and visibility_3d must be present together: {tracks_path}")

    max_track_frames = int(min(tracks_2d.shape[0], max_frames)) if max_frames is not None else int(tracks_2d.shape[0])
    tracks_2d = tracks_2d[:max_track_frames]
    visibility = visibility[:max_track_frames]
    track_batch = {
        "tracks_2d": tracks_2d,
        "visibility": visibility,
        "point_source_frame": point_source_frame,
    }
    if tracks_3d is not None and visibility_3d is not None:
        track_batch["tracks_3d"] = tracks_3d[:max_track_frames]
        track_batch["visibility_3d"] = visibility_3d[:max_track_frames]
        track_batch["tracks_3d_frame"] = tracks_3d_frame
    return track_batch


def load_sequence_batch(
    *,
    paths: dict,
    cfg,
    track_batch: dict,
    smplx_assets: dict,
    stage_cfgs: list,
) -> dict:
    """Load one full optimization sequence with all per-frame tensors time-aligned."""
    video_dir = Path(paths["video_dir"]).resolve()
    device = paths["device"]
    world_cfg = cfg.world
    support_cfg = world_cfg.support
    if str(cfg.world.gravity_frame_source) == "robocasa" and str(cfg.object.rigid_pose_mode) == "fixed":
        pose_cfg = cfg.optimization.object_pose
        if any(str(mode) != "fixed" for mode in (pose_cfg.rotation.mode, pose_cfg.translation.mode, pose_cfg.scale.mode)):
            raise RuntimeError("RoboCasa known-scene object rotation, translation, and scale must be fixed")
        floor_supported = None
    else:
        floor_supported = object_floor_supported(cfg)

    support_geometry = str(support_cfg.geometry_type)
    support_plane_source = str(support_cfg.plane_source)
    if support_geometry == "":
        if support_plane_source != "":
            raise RuntimeError("world.support.geometry_type='' requires world.support.plane_source=''")
        use_support_plane = False
    elif support_geometry == "plane":
        if support_plane_source not in {"floor", "fp_init_bottom"}:
            raise RuntimeError(
                "world.support.geometry_type='plane' requires plane_source "
                f"'floor' or 'fp_init_bottom', got {support_plane_source!r}"
            )
        use_support_plane = True
    else:
        raise RuntimeError(f"Unsupported world.support.geometry_type: {support_geometry!r}")

    frames = load_frames(video_dir / "frames", max_frames=track_batch["tracks_2d"].shape[0])
    use_depth_loss = any(float(stage_cfg.loss.depth) > 0.0 for stage_cfg in stage_cfgs)
    depth_seq = (
        load_depth_sequence(video_dir / "depth" / "depth.npy", max_frames=track_batch["tracks_2d"].shape[0])
        if use_depth_loss
        else None
    )
    if depth_seq is None:
        print("[Optimization] Depth supervision disabled; skipping depth sequence")
    camera = load_camera_meta(video_dir)
    target_num_frames = min(track_batch["tracks_2d"].shape[0], len(frames))
    if depth_seq is not None:
        target_num_frames = min(target_num_frames, depth_seq.shape[0])
    K0 = np.asarray(camera["intrinsics"]["K_fullimg"], dtype=np.float32)
    if K0.shape != (3, 3):
        raise RuntimeError(f"camera/meta.json intrinsics.K_fullimg must be fixed (3,3), got {K0.shape}")
    intrinsics_seq = np.repeat(K0.reshape(1, 3, 3), target_num_frames, axis=0)

    # T_c2w maps camera-frame metric points to the z-up reconstruction world; T_w2c is its inverse.
    T_c2w = np.asarray(camera["extrinsics"]["T_c2w"], dtype=np.float32).reshape(4, 4)
    T_w2c = np.asarray(camera["extrinsics"]["T_w2c"], dtype=np.float32).reshape(4, 4)

    # Every time-dependent signal is trimmed to one shared T before optimization.
    num_frames = target_num_frames
    track_batch = {
        **track_batch,
        "tracks_2d": track_batch["tracks_2d"][:num_frames],
        "visibility": track_batch["visibility"][:num_frames],
    }
    if "tracks_3d" in track_batch:
        track_batch["tracks_3d"] = track_batch["tracks_3d"][:num_frames]
        track_batch["visibility_3d"] = track_batch["visibility_3d"][:num_frames]
    frames = frames[:num_frames]
    if depth_seq is not None:
        depth_seq = depth_seq[:num_frames]
    intrinsics = np.asarray(intrinsics_seq[0], dtype=np.float32)

    smplx_model = smplx_assets["model"]
    human_batch = load_human_batch_world_zup(
        video_dir=video_dir,
        smplx_model_path=str(smplx_assets["model_path"]),
        max_frames=num_frames,
        T_w2c=T_w2c,
        smplx_model=smplx_model,
        smplx_faces=smplx_assets["faces"],
    )
    # Human vertices are already z-up world-frame.  A global minimum is an
    # unstable ground estimate: one toe/mesh penetration in one frame can move
    # the Physics plane by many centimetres.  Use the persisted contact-aware
    # sole level, or reconstruct the same robust statistic for legacy results.
    if human_batch["vertices"].size == 0:
        raise RuntimeError("Optimization requires a non-empty human vertex sequence")
    human_support_surface_z = _human_support_surface_z(human_batch, smplx_model)
    ground_offset = human_support_surface_z
    if camera["extrinsics"]["source"] == "robocasa":
        from pipeline.reconstruction.preprocess.ground_plane import load_ground_plane

        scene_plane_world = load_ground_plane(video_dir).transformed(T_c2w)
        ground_offset = float(scene_plane_world.offset / scene_plane_world.normal[2])
    support_plane_normal = None
    support_plane_offset = None
    if use_support_plane:
        if support_cfg["plane_source"] == "floor":
            from pipeline.reconstruction.preprocess.ground_plane import (
                load_ground_plane,
            )

            scene_plane_world = load_ground_plane(video_dir).transformed(T_c2w)
            support_plane_normal = scene_plane_world.normal.astype(np.float32)
            support_plane_offset = (
                float(scene_plane_world.offset)
                if support_cfg["plane_offset"] is None
                else float(support_cfg["plane_offset"])
            )
            # The calibrated scene floor may retain a small tilt in the world
            # frame.  ``support_plane`` losses consume this actual normal, so
            # requiring it to be numerically identical to +Z rejects valid
            # floor-supported captures.  Only orientation is a frame contract.
            if float(support_plane_normal[2]) <= 0.0:
                raise RuntimeError(
                    "The observed scene floor must face the world upper half-space, got normal="
                    f"{support_plane_normal.tolist()}"
                )
            ground_offset = float(support_plane_offset / support_plane_normal[2])
        elif support_cfg["plane_source"] == "fp_init_bottom":
            from pipeline.reconstruction.preprocess.object_init.io import load_fp_support_plane_world

            support_plane_normal, fp_support_plane_offset = load_fp_support_plane_world(video_dir)
            support_plane_offset = (
                fp_support_plane_offset
                if support_cfg["plane_offset"] is None
                else float(support_cfg["plane_offset"])
            )
        else:
            raise RuntimeError(f"Unsupported world.support.plane_source: {support_cfg['plane_source']!r}")

    world_batch = {
        "ground_offset": ground_offset,
        "human_support_surface_z": human_support_surface_z,
        "floor_supported": floor_supported,
        "support_plane_normal": support_plane_normal,
        "support_plane_offset": support_plane_offset,
        "support": {
            "enabled": use_support_plane,
            "geometry_type": support_cfg["geometry_type"],
            "plane_source": support_cfg["plane_source"],
            "plane_offset": support_plane_offset,
        },
    }

    # Mask center is a pixel target in the mask-loss resolution, not full-image resolution.
    mask_batch = load_mask_batch(
        paths=paths,
        cfg=cfg,
        frames=frames,
        intrinsics=intrinsics,
        num_frames=num_frames,
        stage_cfgs=stage_cfgs,
    )
    use_rgb_loss = bool(mask_batch["use_rgb_loss"])
    frame_rgb_seq = [None] * num_frames
    if use_rgb_loss:
        mask_loss_height = int(mask_batch["mask_loss_height"])
        mask_loss_width = int(mask_batch["mask_loss_width"])
        for frame_idx in range(num_frames):
            frame_rgb = np.asarray(frames[frame_idx], dtype=np.uint8)
            if frame_rgb.shape[:2] != (mask_loss_height, mask_loss_width):
                frame_rgb = cv2.resize(
                    frame_rgb,
                    dsize=(mask_loss_width, mask_loss_height),
                    interpolation=cv2.INTER_AREA,
                )
            frame_rgb_seq[frame_idx] = torch.as_tensor(frame_rgb, dtype=torch.float32, device=device) / 255.0

    contact_batch = _load_contact_batch(
        paths=paths,
        cfg=cfg,
        num_frames=num_frames,
        smplx_assets=smplx_assets,
        stage_cfgs=stage_cfgs,
    )
    hand_contact_labels = None
    hand_contact_vertex_indices = None
    hand_contact_vertex_valid_mask = None
    contact_label_names = None
    if contact_batch is not None:
        (
            hand_contact_labels,
            hand_contact_vertex_indices,
            hand_contact_vertex_valid_mask,
            contact_label_names,
        ) = contact_batch
    contact_vertices_cam = None
    if hand_contact_vertex_indices is not None:
        safe_contact_vertex_indices = np.where(
            np.asarray(hand_contact_vertex_valid_mask, dtype=np.bool_),
            np.asarray(hand_contact_vertex_indices, dtype=np.int64),
            0,
        )
        flat_contact_vertex_indices = safe_contact_vertex_indices.reshape(-1)
        contact_vertices_cam = human_batch["vertices_cam"][:, flat_contact_vertex_indices, :]
        contact_vertices_cam = contact_vertices_cam.reshape(
            num_frames,
            int(hand_contact_vertex_indices.shape[0]),
            int(hand_contact_vertex_indices.shape[1]),
            3,
        )

    intrinsics_t = torch.as_tensor(intrinsics, dtype=torch.float32, device=device)
    frame_batches = []

    # Per-frame tensors keep units explicit: *_cam are camera-frame meters, *_world are z-up world vectors.
    for frame_idx in range(num_frames):
        frame_batch = {
            "vertex_indices": None,
            "target_2d": None,
            "visibility": None,
            "metric_depth_map": (
                None
                if depth_seq is None
                else torch.as_tensor(depth_seq[frame_idx], dtype=torch.float32, device=device)
            ),
            "hand_points_cam": torch.as_tensor(human_batch["hand_points_cam"][frame_idx], dtype=torch.float32, device=device),
            "hand_contact_vertices_cam": (
                None
                if contact_vertices_cam is None
                else torch.as_tensor(contact_vertices_cam[frame_idx], dtype=torch.float32, device=device)
            ),
            "hand_contact_mask": (
                None
                if hand_contact_labels is None
                else torch.as_tensor(hand_contact_labels[frame_idx], dtype=torch.bool, device=device)
            ),
            "hand_contact_vertex_valid_mask": (
                None
                if hand_contact_vertex_valid_mask is None
                else torch.as_tensor(hand_contact_vertex_valid_mask, dtype=torch.bool, device=device)
            ),
            "hand_contact_vertex_indices": (
                None
                if hand_contact_vertex_indices is None
                else torch.as_tensor(hand_contact_vertex_indices, dtype=torch.long, device=device)
            ),
            "contact_label_names": contact_label_names,
            "human_vertices_world": torch.as_tensor(human_batch["vertices"][frame_idx], dtype=torch.float32, device=device),
            "human_joints_world": torch.as_tensor(human_batch["joints"][frame_idx], dtype=torch.float32, device=device),
            "human_vertices_cam": torch.as_tensor(human_batch["vertices_cam"][frame_idx], dtype=torch.float32, device=device),
            "left_hand_pose": torch.as_tensor(human_batch["left_hand_pose"][frame_idx], dtype=torch.float32, device=device),
            "right_hand_pose": torch.as_tensor(human_batch["right_hand_pose"][frame_idx], dtype=torch.float32, device=device),
            "left_wrist_anchor_world": torch.as_tensor(human_batch["joints"][frame_idx, 20], dtype=torch.float32, device=device),
            "right_wrist_anchor_world": torch.as_tensor(human_batch["joints"][frame_idx, 21], dtype=torch.float32, device=device),
            "human_front_dir_world": torch.as_tensor(human_batch["front_dirs"][frame_idx], dtype=torch.float32, device=device),
            "human_up_dir_world": torch.as_tensor(human_batch["up_dirs"][frame_idx], dtype=torch.float32, device=device),
            "intrinsics": intrinsics_t,
            "mask_camera": mask_batch["mask_camera_seq"][frame_idx],
            "mask_gt": None,
            "part_mask_gt": None,
            "human_mask": mask_batch["human_mask_seq"][frame_idx],
            "frame_rgb": frame_rgb_seq[frame_idx],
            "target_center": None,
        }
        if mask_batch["mask_gt_seq"][frame_idx] is not None:
            frame_batch["mask_gt"] = mask_batch["mask_gt_seq"][frame_idx].to(device=device, dtype=torch.float32)
        if mask_batch["part_mask_gt_seq"][frame_idx] is not None:
            frame_batch["part_mask_gt"] = mask_batch["part_mask_gt_seq"][frame_idx].to(
                device=device,
                dtype=torch.float32,
            )
        if mask_batch["per_frame_center_targets"][frame_idx] is not None:
            frame_batch["target_center"] = mask_batch["per_frame_center_targets"][frame_idx].to(
                device=device,
                dtype=torch.float32,
            )
        frame_batches.append(frame_batch)

    return {
        "num_frames": num_frames,
        "fps": load_video_fps(video_dir),
        "frames": frame_batches,
        "track": track_batch,
        "image_frames": frames,
        "camera": {
            "intrinsics": intrinsics,
            "T_c2w": T_c2w,
            "T_w2c": T_w2c,
        },
        "human": {
            "smpl_params": {
                key: torch.as_tensor(value, dtype=torch.float32, device=device)
                for key, value in human_batch["smpl_params"].items()
            },
            "joints_world": torch.as_tensor(human_batch["joints"], dtype=torch.float32, device=device),
        },
        "mask_center_normalize": mask_batch["mask_center_normalize"],
        "world": world_batch,
    }
