"""Batched full-SO3/XYZ/XYZ refinement used by mask-depth object init."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from pytorch3d.transforms import axis_angle_to_matrix, matrix_to_axis_angle

from pipeline.utils.camera_utils import make_image_camera, scale_intrinsics_for_resolution
from pipeline.utils.geom_utils import trimmed_bidirectional_chamfer_loss
from pipeline.utils.masks import silhouette_mask_loss_with_visible_region


def build_yaw_seed_offsets(yaw_seed_cfg) -> np.ndarray:
    """Build the inclusive yaw-offset grid requested by the configuration."""
    minimum = float(yaw_seed_cfg["min_deg"])
    maximum = float(yaw_seed_cfg["max_deg"])
    step = float(yaw_seed_cfg["step_deg"])

    if step <= 0.0 or maximum < minimum:
        raise RuntimeError(
            "object_init.yaw_seed requires step_deg > 0 and max_deg >= min_deg, "
            f"got min={minimum}, max={maximum}, step={step}"
        )

    count_float = (maximum - minimum) / step
    count = int(round(count_float))
    if not np.isclose(count_float, count, atol=1.0e-7):
        raise RuntimeError("object_init.yaw_seed range must be exactly divisible by step_deg")

    return np.linspace(minimum, maximum, count + 1, dtype=np.float32)


def normalized_winner_scores(
    best_loss: torch.Tensor,
    human_position_loss: torch.Tensor,
    human_position_loss_weight: float,
) -> torch.Tensor:
    """Return minmax(mask loss) + weight * minmax(human-position loss)."""

    def normalize(values: torch.Tensor) -> torch.Tensor:
        value_range = values.max() - values.min()
        normalized = (values - values.min()) / value_range.clamp_min(1.0e-8)
        return torch.where(value_range <= 1.0e-8, torch.zeros_like(values), normalized)

    return normalize(best_loss) + float(human_position_loss_weight) * normalize(human_position_loss)


def refinement_modes(refine_cfg) -> tuple[str, str]:
    """Read the root-rotation parameterization and yaw-update policy.

    Configurations written before these choices existed retain the original
    full-SO3 behavior. The D3D default makes both choices explicit:
    gravity-aligned candidates and fixed yaw seeds.
    """
    rotation_mode = (
        str(refine_cfg["rotation_mode"])
        if "rotation_mode" in refine_cfg
        else "full_so3"
    )
    yaw_update = (
        str(refine_cfg["yaw_update"])
        if "yaw_update" in refine_cfg
        else "free"
    )
    if rotation_mode not in {"full_so3", "gravity_yaw_only"}:
        raise RuntimeError(
            "object_init.refine.rotation_mode must be 'full_so3' or "
            f"'gravity_yaw_only', got {rotation_mode!r}"
        )
    if yaw_update not in {"fixed", "free"}:
        raise RuntimeError(
            "object_init.refine.yaw_update must be 'fixed' or 'free', got "
            f"{yaw_update!r}"
        )
    if rotation_mode == "full_so3" and yaw_update != "free":
        raise RuntimeError("full_so3 object-init refinement requires yaw_update='free'")
    return rotation_mode, yaw_update


def build_depth_points(
    depth: torch.Tensor,
    mask: torch.Tensor,
    K: np.ndarray,
    num_samples: int,
) -> torch.Tensor:
    if depth.ndim != 2 or mask.shape != depth.shape:
        raise RuntimeError(
            "object-init depth/mask must share shape (H,W), "
            f"got {tuple(depth.shape)} and {tuple(mask.shape)}"
        )
    if num_samples <= 0:
        raise RuntimeError(
            f"object_init.refine.num_depth_samples must be positive, got {num_samples}"
        )

    ys, xs = torch.where((mask > 0.5) & torch.isfinite(depth) & (depth > 1.0e-4))
    if ys.numel() == 0:
        raise RuntimeError("object-init pointcloud depth loss has no valid masked depth pixels")

    if ys.numel() > num_samples:
        selected = torch.linspace(0, ys.numel() - 1, num_samples, device=depth.device).long()
        ys, xs = ys[selected], xs[selected]

    intrinsics = torch.as_tensor(K, dtype=depth.dtype, device=depth.device).reshape(3, 3)
    z = depth[ys, xs]
    x = (xs.to(depth.dtype) - intrinsics[0, 2]) * z / intrinsics[0, 0]
    y = (ys.to(depth.dtype) - intrinsics[1, 2]) * z / intrinsics[1, 1]
    return torch.stack([x, y, z], dim=1).detach()


def pointcloud_depth_loss_batch(
    vertices_cam: torch.Tensor,
    rendered_depth: torch.Tensor,
    target_points: torch.Tensor,
    K: np.ndarray,
    trim_pct: float,
    visibility_tolerance_m: float,
) -> torch.Tensor:
    if not 0.0 <= trim_pct < 1.0:
        raise RuntimeError(f"object_init.refine.depth_trim_pct must be in [0,1), got {trim_pct}")
    if visibility_tolerance_m <= 0.0:
        raise RuntimeError(
            "object_init.refine.depth_visibility_tolerance_m must be positive, "
            f"got {visibility_tolerance_m}"
        )

    height, width = rendered_depth.shape[-2:]
    intrinsics = torch.as_tensor(
        K, dtype=vertices_cam.dtype, device=vertices_cam.device
    ).reshape(3, 3)
    z = vertices_cam[..., 2]
    px = torch.round(
        vertices_cam[..., 0] * intrinsics[0, 0] / z.clamp_min(1.0e-4)
        + intrinsics[0, 2]
    ).long()
    py = torch.round(
        vertices_cam[..., 1] * intrinsics[1, 1] / z.clamp_min(1.0e-4)
        + intrinsics[1, 2]
    ).long()
    inside = (z > 1.0e-4) & (px >= 0) & (px < width) & (py >= 0) & (py < height)

    batch_ids = torch.arange(vertices_cam.shape[0], device=vertices_cam.device).reshape(-1, 1)
    surface_z = rendered_depth[
        batch_ids,
        py.clamp(0, height - 1),
        px.clamp(0, width - 1),
    ]
    visible = inside & (surface_z > 1.0e-4) & (
        (z - surface_z).abs() < visibility_tolerance_m
    )

    losses: list[torch.Tensor] = []
    for seed_index in range(vertices_cam.shape[0]):
        seed_vertices = vertices_cam[seed_index][visible[seed_index]]
        if seed_vertices.shape[0] == 0:
            losses.append(vertices_cam[seed_index].sum() * 0.0)
        else:
            losses.append(
                trimmed_bidirectional_chamfer_loss(
                    seed_vertices,
                    target_points,
                    trim_pct=trim_pct,
                )
            )

    return torch.stack(losses)


def _world_yaw_seeds(
    rotation_cam: torch.Tensor,
    T_c2w: torch.Tensor,
    offsets_deg: np.ndarray,
) -> torch.Tensor:
    """Build camera-space rotations from yaw offsets around the world vertical axis."""
    yaw = torch.deg2rad(
        torch.as_tensor(
            offsets_deg,
            dtype=rotation_cam.dtype,
            device=rotation_cam.device,
        )
    )
    zeros = torch.zeros_like(yaw)
    ones = torch.ones_like(yaw)
    cos = torch.cos(yaw)
    sin = torch.sin(yaw)

    rotation_world = torch.stack(
        [
            torch.stack([cos, -sin, zeros], dim=-1),
            torch.stack([sin, cos, zeros], dim=-1),
            torch.stack([zeros, zeros, ones], dim=-1),
        ],
        dim=1,
    )
    camera_to_world = T_c2w[:3, :3]
    world_to_camera = camera_to_world.transpose(0, 1)
    delta_cam = (
        world_to_camera.reshape(1, 3, 3)
        @ rotation_world
        @ camera_to_world.reshape(1, 3, 3)
    )

    return delta_cam @ rotation_cam.reshape(1, 3, 3)


def _human_position_loss(
    rotations_cam: torch.Tensor,
    translations_cam: torch.Tensor,
    T_c2w: torch.Tensor,
    object_front_dir: torch.Tensor,
    human_root_world: torch.Tensor,
) -> torch.Tensor:
    """Measure whether the object front points toward the human's position."""
    camera_rotation = T_c2w[:3, :3]
    rotations_world = camera_rotation.reshape(1, 3, 3) @ rotations_cam
    object_front = F.normalize(object_front_dir.reshape(3), dim=0, eps=1.0e-6)
    front_world = (rotations_world @ object_front.reshape(1, 3, 1)).squeeze(-1)
    front_world = front_world.clone()
    front_world[:, 2] = 0.0
    front_world = F.normalize(front_world, dim=-1, eps=1.0e-6)

    translations_world = (
        (camera_rotation @ translations_cam.T).T
        + T_c2w[:3, 3].reshape(1, 3)
    )
    direction_to_human = human_root_world.reshape(1, 3) - translations_world
    direction_to_human[:, 2] = 0.0
    direction_to_human = F.normalize(direction_to_human, dim=-1, eps=1.0e-6)
    return 1.0 - (front_world * direction_to_human).sum(dim=-1).clamp(-1.0, 1.0)


def _render_mask_depth(renderer, vertices_cam, faces, K, height, width):
    """Render silhouette masks and depth maps for a batch of object poses."""
    if renderer._renderer is None:
        raise RuntimeError("object-init refinement requires the CUDA mesh renderer")

    camera = make_image_camera(
        camera_intrinsics=K,
        width=width,
        height=height,
        znear=0.001,
        zfar=100.0,
    )
    return renderer._renderer.render_mask_depth_batch(
        vertices=vertices_cam,
        faces=faces,
        cameras=[camera],
    )


def _mask_loss_batch(predicted, target, valid, loss_type):
    """Compute one visible-region silhouette loss for each pose candidate."""
    return torch.stack(
        [
            silhouette_mask_loss_with_visible_region(
                pred_mask=predicted[index],
                gt_mask=target,
                valid_weight=valid,
                loss_type=loss_type,
            )
            for index in range(predicted.shape[0])
        ]
    )


def _save_debug_panel(
    path: Path,
    target: torch.Tensor,
    before: torch.Tensor,
    after: torch.Tensor,
) -> None:
    """Save a side-by-side target, initial, and refined silhouette image."""
    images = []
    for value in (target, before, after):
        gray = (value.detach().clamp(0.0, 1.0).cpu().numpy() * 255.0).astype(np.uint8)
        images.append(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))

    panel = np.concatenate(images, axis=1)
    path.parent.mkdir(parents=True, exist_ok=True)

    if not cv2.imwrite(str(path), panel):
        raise RuntimeError(f"Failed to write object-init debug image: {path}")


def refine_object_pose_candidates(
    *,
    renderer,
    tensor_asset,
    pose_cam: np.ndarray,
    scale_xyz: np.ndarray,
    hinge: np.ndarray,
    slider: np.ndarray,
    object_front_dir: np.ndarray,
    human_root_world: np.ndarray,
    T_c2w: np.ndarray,
    K: np.ndarray,
    target_mask: np.ndarray,
    target_depth: np.ndarray,
    yaw_seed_cfg,
    refine_cfg,
    debug_mode: bool,
    debug_dir: Path,
) -> dict[str, np.ndarray | int | str]:
    """Refine every yaw candidate and select one shared winner rule.

    The returned ``default_scores`` are exactly the scores used by the original
    default winner rule.  Callers that add a geometric constraint must transform
    each returned candidate independently and must not discard candidates before
    applying that constraint.
    """
    if str(yaw_seed_cfg["strategy"]) != "human_facing":
        raise RuntimeError("V27D refinement requires object_init.yaw_seed.strategy='human_facing'")

    device = renderer.device
    source_height, source_width = target_mask.shape
    max_side = int(refine_cfg["opt_max_side"])
    resize = min(1.0, float(max_side) / float(max(source_height, source_width)))
    height = max(1, int(round(source_height * resize)))
    width = max(1, int(round(source_width * resize)))
    K_opt = scale_intrinsics_for_resolution(K, source_height, source_width, height, width)

    target_np = cv2.resize(
        target_mask.astype(np.float32),
        (width, height),
        interpolation=cv2.INTER_NEAREST,
    )
    depth_np = cv2.resize(
        target_depth.astype(np.float32),
        (width, height),
        interpolation=cv2.INTER_LINEAR,
    )
    target = torch.as_tensor(target_np, dtype=torch.float32, device=device)
    depth = torch.as_tensor(depth_np, dtype=torch.float32, device=device)
    valid = torch.ones_like(target)

    pose = torch.as_tensor(pose_cam, dtype=torch.float32, device=device).reshape(4, 4)
    camera_to_world = torch.as_tensor(T_c2w, dtype=torch.float32, device=device).reshape(4, 4)
    offsets = build_yaw_seed_offsets(yaw_seed_cfg)
    seed_rotations = _world_yaw_seeds(pose[:3, :3], camera_to_world, offsets)
    num_seeds = int(seed_rotations.shape[0])

    rotation_mode, yaw_update = refinement_modes(refine_cfg)
    rotation = (
        torch.nn.Parameter(matrix_to_axis_angle(seed_rotations))
        if rotation_mode == "full_so3"
        else None
    )
    yaw_delta = (
        torch.nn.Parameter(torch.zeros(num_seeds, dtype=torch.float32, device=device))
        if rotation_mode == "gravity_yaw_only" and yaw_update == "free"
        else None
    )
    translation_raw = torch.nn.Parameter(torch.zeros((num_seeds, 3), device=device))
    log_scale_raw = torch.nn.Parameter(torch.zeros((num_seeds, 3), device=device))
    parameters = [
        {"params": [translation_raw], "lr": float(refine_cfg["lr_translation"])},
        {"params": [log_scale_raw], "lr": float(refine_cfg["lr_scale"])},
    ]
    if rotation is not None:
        parameters.insert(0, {"params": [rotation], "lr": float(refine_cfg["lr_rotation"])})
    if yaw_delta is not None:
        parameters.insert(0, {"params": [yaw_delta], "lr": float(refine_cfg["lr_rotation"])})
    optimizer = torch.optim.Adam(parameters)

    base_translation = pose[:3, 3].reshape(1, 3)
    base_scale = torch.as_tensor(scale_xyz, dtype=torch.float32, device=device).reshape(1, 3)
    hinge_batch = (
        torch.as_tensor(hinge, dtype=torch.float32, device=device)
        .reshape(1, -1)
        .expand(num_seeds, -1)
    )
    slider_batch = (
        torch.as_tensor(slider, dtype=torch.float32, device=device)
        .reshape(1, -1)
        .expand(num_seeds, -1)
    )

    best_loss = torch.full((num_seeds,), torch.inf, dtype=torch.float32, device=device)
    best_rotation = seed_rotations.detach().clone()
    best_translation = base_translation.expand(num_seeds, -1).detach().clone()
    best_scale = base_scale.expand(num_seeds, -1).detach().clone()

    pointcloud_weight = float(refine_cfg["pointcloud_depth_weight"])
    target_points = None
    if pointcloud_weight > 0.0:
        target_points = build_depth_points(
            depth,
            target,
            K_opt,
            int(refine_cfg["num_depth_samples"]),
        )

    for iteration in range(int(refine_cfg["iterations"])):
        if rotation is not None:
            rotations = axis_angle_to_matrix(rotation)
        elif yaw_delta is not None:
            world_to_camera = camera_to_world[:3, :3].transpose(0, 1)
            world_yaw_axis_camera = world_to_camera @ torch.as_tensor(
                [0.0, 0.0, 1.0], dtype=torch.float32, device=device
            )
            delta_camera = axis_angle_to_matrix(
                F.normalize(world_yaw_axis_camera, dim=0, eps=1.0e-8)
                .reshape(1, 3)
                * yaw_delta.reshape(-1, 1)
            )
            rotations = delta_camera @ seed_rotations
        else:
            rotations = seed_rotations
        translations = base_translation + float(refine_cfg["max_translation_m"]) * torch.tanh(
            translation_raw
        )
        scales = base_scale * torch.exp(
            float(refine_cfg["max_log_scale"]) * torch.tanh(log_scale_raw)
        )

        local_vertices = tensor_asset.forward_kinematics_batch(
            hinge=hinge_batch,
            slider=slider_batch,
            scale=scales,
            apply_global_transform=False,
        )
        vertices_cam = local_vertices @ rotations.transpose(1, 2) + translations.reshape(
            num_seeds, 1, 3
        )
        predicted_mask, predicted_depth = _render_mask_depth(
            renderer, vertices_cam, tensor_asset.faces, K_opt, height, width
        )

        losses: dict[str, torch.Tensor] = {
            "mask": float(refine_cfg["mask_weight"])
            * _mask_loss_batch(predicted_mask, target, valid, str(refine_cfg["mask_loss_type"]))
        }
        if pointcloud_weight > 0.0:
            losses["pointcloud_depth"] = pointcloud_weight * pointcloud_depth_loss_batch(
                vertices_cam,
                predicted_depth,
                target_points,
                K_opt,
                float(refine_cfg["depth_trim_pct"]),
                float(refine_cfg["depth_visibility_tolerance_m"]),
            )

        total = torch.stack(list(losses.values())).sum(dim=0)
        improved = total.detach() < best_loss
        best_loss = torch.where(improved, total.detach(), best_loss)
        best_rotation = torch.where(improved[:, None, None], rotations.detach(), best_rotation)
        best_translation = torch.where(improved[:, None], translations.detach(), best_translation)
        best_scale = torch.where(improved[:, None], scales.detach(), best_scale)

        optimizer.zero_grad(set_to_none=True)
        total.mean().backward()
        optimizer.step()

        if debug_mode and (iteration + 1) % 25 == 0:
            print(
                f"[object_init:debug] iteration={iteration + 1} "
                f"best_loss={best_loss.min().item():.6f}"
            )

    position_loss = _human_position_loss(
        best_rotation,
        best_translation,
        camera_to_world,
        torch.as_tensor(object_front_dir, dtype=torch.float32, device=device),
        torch.as_tensor(human_root_world, dtype=torch.float32, device=device),
    )
    human_position_loss_weight = float(refine_cfg["human_position_loss_weight"])
    if human_position_loss_weight < 0.0:
        raise RuntimeError(
            "object_init.refine.human_position_loss_weight must be non-negative, got "
            f"{human_position_loss_weight}"
        )
    scores = normalized_winner_scores(
        best_loss,
        position_loss,
        human_position_loss_weight,
    )
    winner = int(torch.argmin(scores).item())
    result_poses = (
        torch.eye(4, dtype=torch.float32, device=device)
        .reshape(1, 4, 4)
        .repeat(num_seeds, 1, 1)
    )
    result_poses[:, :3, :3] = best_rotation
    result_poses[:, :3, 3] = best_translation

    if debug_mode:
        with torch.no_grad():
            initial_local = tensor_asset.forward_kinematics_batch(
                hinge=hinge_batch[:1],
                slider=slider_batch[:1],
                scale=base_scale,
                apply_global_transform=False,
            )
            initial_vertices = initial_local @ pose[:3, :3].T + base_translation.reshape(1, 1, 3)
            final_vertices = tensor_asset.forward_kinematics_batch(
                hinge=hinge_batch[:1],
                slider=slider_batch[:1],
                scale=best_scale[winner].reshape(1, 3),
                apply_global_transform=False,
            ) @ best_rotation[winner].T + best_translation[winner].reshape(1, 1, 3)

            before, _ = _render_mask_depth(
                renderer,
                initial_vertices,
                tensor_asset.faces,
                K_opt,
                height,
                width,
            )
            after, _ = _render_mask_depth(
                renderer,
                final_vertices,
                tensor_asset.faces,
                K_opt,
                height,
                width,
            )
            _save_debug_panel(debug_dir / "refine_before_after.png", target, before[0], after[0])

    return {
        "poses_cam": result_poses.detach().cpu().numpy().astype(np.float32),
        "scales_xyz": best_scale.detach().cpu().numpy().astype(np.float32),
        # Keep the metric-depth seed as an explicit scale anchor.  A mask-only
        # refine can trade object size against camera-depth translation, while
        # the later shared-plane solve can disambiguate the two.
        "metric_seed_scale_xyz": base_scale[0].detach().cpu().numpy().astype(np.float32),
        "appearance_losses": best_loss.detach().cpu().numpy().astype(np.float32),
        "human_position_losses": position_loss.detach().cpu().numpy().astype(np.float32),
        "default_scores": scores.detach().cpu().numpy().astype(np.float32),
        "yaw_offsets_deg": np.asarray(offsets, dtype=np.float32),
        "rotation_mode": rotation_mode,
        "default_winner_index": winner,
    }


def refine_grounded_translation_scale(
    *,
    renderer,
    tensor_asset,
    pose_cam: np.ndarray,
    scale_xyz: np.ndarray,
    hinge: np.ndarray,
    slider: np.ndarray,
    support_vertex_indices: np.ndarray,
    plane_normal: np.ndarray,
    plane_offset: float,
    target_gap_m: float,
    K: np.ndarray,
    target_mask: np.ndarray,
    target_depth: np.ndarray,
    refine_cfg,
    soft_cfg,
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    """Softly refine scale/full-XYZ translation with rotation held fixed."""
    device = renderer.device
    source_height, source_width = target_mask.shape
    max_side = int(soft_cfg["opt_max_side"])
    resize = min(1.0, float(max_side) / float(max(source_height, source_width)))
    height = max(1, int(round(source_height * resize)))
    width = max(1, int(round(source_width * resize)))
    K_opt = scale_intrinsics_for_resolution(
        K, source_height, source_width, height, width
    )
    target = torch.as_tensor(
        cv2.resize(
            (np.asarray(target_mask) > 0).astype(np.float32),
            (width, height),
            interpolation=cv2.INTER_NEAREST,
        ),
        dtype=torch.float32,
        device=device,
    )
    depth = torch.as_tensor(
        cv2.resize(
            target_depth.astype(np.float32),
            (width, height),
            interpolation=cv2.INTER_LINEAR,
        ),
        dtype=torch.float32,
        device=device,
    )
    valid = torch.ones_like(target)

    pose = torch.as_tensor(pose_cam, dtype=torch.float32, device=device).reshape(4, 4)
    rotation = pose[:3, :3].detach()
    base_translation = pose[:3, 3].detach().reshape(1, 3)
    base_scale = torch.as_tensor(
        scale_xyz, dtype=torch.float32, device=device
    ).reshape(1, 3)
    hinge_batch = torch.as_tensor(
        hinge, dtype=torch.float32, device=device
    ).reshape(1, -1)
    slider_batch = torch.as_tensor(
        slider, dtype=torch.float32, device=device
    ).reshape(1, -1)
    support_ids = torch.as_tensor(
        support_vertex_indices, dtype=torch.long, device=device
    ).reshape(-1)
    if int(support_ids.numel()) == 0:
        raise RuntimeError("Soft grounded object init requires support vertices")
    normal = F.normalize(
        torch.as_tensor(plane_normal, dtype=torch.float32, device=device).reshape(3),
        dim=0,
        eps=1.0e-8,
    )
    offset = torch.as_tensor(float(plane_offset), dtype=torch.float32, device=device)

    max_translation = float(soft_cfg["max_translation_m"])
    max_log_scale = float(soft_cfg["max_log_scale"])
    if max_translation <= 0.0 or max_log_scale <= 0.0:
        raise RuntimeError("Soft grounded max translation/log-scale must be positive")
    translation_raw = torch.nn.Parameter(torch.zeros((1, 3), device=device))
    log_scale_raw = torch.nn.Parameter(torch.zeros((1, 3), device=device))
    optimizer = torch.optim.Adam(
        [
            {"params": [translation_raw], "lr": float(soft_cfg["lr_translation"])},
            {"params": [log_scale_raw], "lr": float(soft_cfg["lr_scale"])},
        ]
    )

    pointcloud_weight = float(soft_cfg["pointcloud_depth_weight"])
    target_points = None
    if pointcloud_weight > 0.0:
        target_points = build_depth_points(
            depth,
            target,
            K_opt,
            int(refine_cfg["num_depth_samples"]),
        )

    best_loss = float("inf")
    best_translation = base_translation.detach().clone()
    best_scale = base_scale.detach().clone()
    best_gap = float("nan")
    initial_gap = float("nan")
    best_terms: dict[str, float] = {}
    beta = float(soft_cfg["support_beta_m"])
    if beta <= 0.0:
        raise RuntimeError("soft_support.support_beta_m must be positive")
    for _iteration in range(int(soft_cfg["iterations"])):
        translation = base_translation + max_translation * torch.tanh(translation_raw)
        log_scale_delta = max_log_scale * torch.tanh(log_scale_raw)
        scale = base_scale * torch.exp(log_scale_delta)
        local_vertices = tensor_asset.forward_kinematics_batch(
            hinge=hinge_batch,
            slider=slider_batch,
            scale=scale,
            apply_global_transform=False,
        )
        vertices_cam = local_vertices @ rotation.T + translation.reshape(1, 1, 3)
        predicted_mask, predicted_depth = _render_mask_depth(
            renderer, vertices_cam, tensor_asset.faces, K_opt, height, width
        )
        mask_loss = float(soft_cfg["mask_weight"]) * _mask_loss_batch(
            predicted_mask,
            target,
            valid,
            str(refine_cfg["mask_loss_type"]),
        )[0]
        support_gap = (
            vertices_cam.index_select(1, support_ids) @ normal - offset
        ).amin()
        if _iteration == 0:
            initial_gap = float(support_gap.detach())
        support_loss = float(soft_cfg["support_weight"]) * F.smooth_l1_loss(
            support_gap,
            torch.as_tensor(target_gap_m, dtype=support_gap.dtype, device=device),
            beta=beta,
        )
        translation_prior = float(soft_cfg["translation_prior_weight"]) * (
            (translation - base_translation) / max_translation
        ).square().mean()
        scale_prior = float(soft_cfg["scale_prior_weight"]) * (
            log_scale_delta / max_log_scale
        ).square().mean()
        terms = {
            "mask": mask_loss,
            "support": support_loss,
            "translation_prior": translation_prior,
            "scale_prior": scale_prior,
        }
        if pointcloud_weight > 0.0:
            assert target_points is not None
            terms["pointcloud_depth"] = pointcloud_weight * pointcloud_depth_loss_batch(
                vertices_cam,
                predicted_depth,
                target_points,
                K_opt,
                float(refine_cfg["depth_trim_pct"]),
                float(refine_cfg["depth_visibility_tolerance_m"]),
            )[0]
        total = torch.stack(list(terms.values())).sum()
        if float(total.detach()) < best_loss:
            best_loss = float(total.detach())
            best_translation = translation.detach().clone()
            best_scale = scale.detach().clone()
            best_gap = float(support_gap.detach())
            best_terms = {key: float(value.detach()) for key, value in terms.items()}

        optimizer.zero_grad(set_to_none=True)
        total.backward()
        optimizer.step()

    result_pose = np.asarray(pose_cam, dtype=np.float32).reshape(4, 4).copy()
    result_pose[:3, 3] = best_translation[0].cpu().numpy().astype(np.float32)
    result_scale = best_scale[0].cpu().numpy().astype(np.float32)
    return result_pose, result_scale, {
        "selection": "soft_support_fixed_default_rotation",
        "iterations": int(soft_cfg["iterations"]),
        "best_loss": best_loss,
        "best_terms": best_terms,
        "initial_translation_cam": base_translation[0].cpu().numpy().tolist(),
        "final_translation_cam": result_pose[:3, 3].tolist(),
        "initial_scale_xyz": base_scale[0].cpu().numpy().tolist(),
        "final_scale_xyz": result_scale.tolist(),
        "initial_support_gap_m": initial_gap,
        "final_support_gap_m": best_gap,
    }
