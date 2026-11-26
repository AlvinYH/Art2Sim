"""Loss definitions for articulated object reconstruction.

2D and depth terms operate in the image camera frame. Support and human-facing
terms operate in the reconstruction world frame.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from pytorch3d.transforms import axis_angle_to_matrix, matrix_to_axis_angle

from pipeline.reconstruction.optimization.solver.grasp_energy import (
    compute_hoifhli_grasp_energy_smplx,
    compute_hoifhli_grasp_energy_batch,
    has_enabled_grasp_weights,
    knn_points,
)
from pipeline.reconstruction.optimization.solver.state import HumanState, ObjectState
from pipeline.utils.camera_utils import project_points_cam_to_image
from pipeline.utils.geom_utils import kaolin_signed_distance_to_mesh
from pipeline.utils.human_utils import smplx_hand_joint_id
from pipeline.utils.masks import (
    silhouette_mask_batch_losses_with_visible_region,
    silhouette_mask_loss_with_visible_region,
)


def joint_limit_penalty(
    hinge_vals: torch.Tensor,
    slider_vals: torch.Tensor,
    joint_infos: list,
    joint_limits: list,
) -> torch.Tensor:
    """Penalize hinge radians and slider meters that exceed URDF joint limits."""
    loss = hinge_vals.sum() * 0.0 + slider_vals.sum() * 0.0
    hinge_idx = 0
    slider_idx = 0
    for joint_idx, info in enumerate(joint_infos):
        bounds = joint_limits[joint_idx]
        if info["joint_type"] == "hinge":
            if bounds is not None:
                lo, hi = bounds
                val = hinge_vals[hinge_idx]
                loss = loss + F.relu(lo - val) ** 2 + F.relu(val - hi) ** 2
            hinge_idx += 1
        elif info["joint_type"] == "slider":
            if bounds is not None:
                lo, hi = bounds
                val = slider_vals[slider_idx]
                loss = loss + F.relu(lo - val) ** 2 + F.relu(val - hi) ** 2
            slider_idx += 1
    return loss


LossTerms = dict[str, torch.Tensor]
HumanKeypoint2dReference = tuple[torch.Tensor, torch.Tensor, torch.Tensor, object]


def smplx_keypoint2d_joint_weights(
    *,
    joint_count: int,
    body_weight: float,
    hand_weight: float,
    device: torch.device,
) -> torch.Tensor:
    """Build body-versus-hand weights for the canonical SMPL-X joint layout."""
    if joint_count <= 0:
        raise RuntimeError("optimization.human_keypoint2d.num_joints must be positive")
    if body_weight < 0.0:
        raise RuntimeError("optimization.human_keypoint2d.body_weight must be >= 0")
    if hand_weight < 0.0:
        raise RuntimeError("optimization.human_keypoint2d.hand_weight must be >= 0")
    weights = torch.full((joint_count,), float(body_weight), dtype=torch.float32, device=device)
    for side in ("left", "right"):
        for finger in ("index", "middle", "pinky", "ring", "thumb"):
            for segment in ("proximal", "middle", "distal"):
                joint_id = smplx_hand_joint_id(side=side, finger=finger, segment=segment)
                if joint_id < joint_count:
                    weights[joint_id] = float(hand_weight)
    return weights


def prepare_human_keypoint2d_reference(
    *,
    solver,
    sequence: dict,
    keypoint_cfg,
) -> HumanKeypoint2dReference:
    """Project the initial human joints into the image as a fixed target."""
    joint_count = int(keypoint_cfg.num_joints)
    joints_world = sequence["human"]["joints_world"][:, :joint_count]
    joints_cam = solver._transform_world_to_camera_points(joints_world)
    reference_uv = project_points_cam_to_image(
        joints_cam,
        sequence["frames"][0]["intrinsics"],
    ).detach()
    reference_valid = (
        torch.isfinite(reference_uv).all(dim=-1)
        & (joints_cam[..., 2] > float(keypoint_cfg.min_depth_m))
    ).detach()
    joint_weights = smplx_keypoint2d_joint_weights(
        joint_count=joint_count,
        body_weight=float(keypoint_cfg.body_weight),
        hand_weight=float(keypoint_cfg.hand_weight),
        device=solver.device,
    )
    return reference_uv, reference_valid, joint_weights, keypoint_cfg


def human_keypoint2d_projection_loss(
    *,
    joints_cam: torch.Tensor,
    reference_uv: torch.Tensor,
    reference_valid: torch.Tensor,
    K: torch.Tensor,
    loss_type: str,
    smooth_l1_beta_px: float,
    joint_weights: torch.Tensor,
    aggregation: str,
    topk_fraction: float,
    topk_min_count: int,
    min_depth_m: float,
) -> torch.Tensor:
    """Keep refined human joints close to the initial 2D projection."""
    joint_count = int(reference_uv.shape[-2])
    joints_cam = joints_cam[..., :joint_count, :]
    uv = project_points_cam_to_image(joints_cam, K)
    valid = reference_valid & torch.isfinite(uv).all(dim=-1) & (joints_cam[..., 2] > float(min_depth_m))
    if not bool(valid.any().item()):
        return joints_cam.sum() * 0.0
    residual_px = uv - reference_uv
    residual_valid = residual_px[valid]
    weights = joint_weights.to(device=residual_px.device, dtype=residual_px.dtype).reshape(1, joint_count)
    weights = weights.expand(valid.shape)[valid].reshape(-1, 1)
    weight_sum = weights.sum() * float(residual_valid.shape[-1])
    if float(weight_sum.item()) <= 0.0:
        return joints_cam.sum() * 0.0
    if loss_type == "l1":
        per_coord = residual_valid.abs()
    elif loss_type == "smooth_l1":
        per_coord = F.smooth_l1_loss(
            residual_valid,
            torch.zeros_like(residual_valid),
            beta=float(smooth_l1_beta_px),
            reduction="none",
        )
    else:
        raise RuntimeError(f"Unsupported human_keypoint2d loss_type={loss_type!r}")
    if aggregation == "mean":
        return (per_coord * weights).sum() / weight_sum
    if aggregation == "topk":
        if topk_fraction <= 0.0 or topk_fraction > 1.0:
            raise RuntimeError("optimization.human_keypoint2d.topk_fraction must be in (0, 1]")
        if topk_min_count <= 0:
            raise RuntimeError("optimization.human_keypoint2d.topk_min_count must be positive")
        weights_flat = weights.reshape(-1)
        positive = weights_flat > 0.0
        if not bool(positive.any().item()):
            return joints_cam.sum() * 0.0
        per_joint = per_coord.mean(dim=-1) * weights_flat
        per_joint = per_joint[positive]
        topk_count = min(
            int(per_joint.shape[0]),
            max(int(topk_min_count), int(math.ceil(float(per_joint.shape[0]) * float(topk_fraction)))),
        )
        return torch.topk(per_joint, k=topk_count, largest=True).values.mean()
    raise RuntimeError(f"Unsupported human_keypoint2d aggregation={aggregation!r}")


def human_keypoint2d_projection_batch_losses(
    *,
    joints_cam: torch.Tensor,
    reference_uv: torch.Tensor,
    reference_valid: torch.Tensor,
    intrinsics: torch.Tensor,
    loss_type: str,
    smooth_l1_beta_px: float,
    joint_weights: torch.Tensor,
    aggregation: str,
    topk_fraction: float,
    topk_min_count: int,
    min_depth_m: float,
) -> torch.Tensor:
    """Compute one human keypoint loss per frame."""
    joint_count = int(reference_uv.shape[1])
    joints_cam = joints_cam[:, :joint_count]
    uv = project_points_cam_to_image(joints_cam, intrinsics)
    valid = reference_valid & torch.isfinite(uv).all(dim=-1) & (joints_cam[..., 2] > float(min_depth_m))
    residual = uv - reference_uv
    if loss_type == "l1":
        per_coord = residual.abs()
    elif loss_type == "smooth_l1":
        per_coord = F.smooth_l1_loss(
            residual,
            torch.zeros_like(residual),
            beta=float(smooth_l1_beta_px),
            reduction="none",
        )
    else:
        raise RuntimeError(f"Unsupported human_keypoint2d loss_type={loss_type!r}")

    weights = joint_weights.to(device=residual.device, dtype=residual.dtype).reshape(1, joint_count)
    valid_weights = weights * valid.to(dtype=residual.dtype)
    if aggregation == "mean":
        numerator = (per_coord * valid_weights.unsqueeze(-1)).sum(dim=(1, 2))
        denominator = valid_weights.sum(dim=1) * int(residual.shape[-1])
        return numerator / denominator.clamp_min(1.0)
    if aggregation == "topk":
        per_joint = per_coord.mean(dim=-1) * weights
        positive = valid & (weights > 0.0)
        sorted_losses = per_joint.masked_fill(~positive, float("-inf")).sort(dim=1, descending=True).values
        positive_count = positive.sum(dim=1)
        topk_count = torch.ceil(positive_count * float(topk_fraction)).to(dtype=torch.long)
        topk_count = torch.maximum(
            topk_count,
            torch.full_like(topk_count, int(topk_min_count)),
        )
        topk_count = torch.minimum(topk_count, positive_count)
        ranks = torch.arange(joint_count, device=residual.device).reshape(1, -1)
        selected = ranks < topk_count.reshape(-1, 1)
        selected_losses = torch.where(selected, sorted_losses, torch.zeros_like(sorted_losses))
        return selected_losses.sum(dim=1) / topk_count.to(dtype=residual.dtype).clamp_min(1.0)
    raise RuntimeError(f"Unsupported human_keypoint2d aggregation={aggregation!r}")


def _subsample_points_deterministic(points: torch.Tensor, max_points: int) -> torch.Tensor:
    max_points_int = int(max_points)
    if max_points_int <= 0 or int(points.shape[0]) <= max_points_int:
        return points
    indices = torch.linspace(
        0,
        int(points.shape[0]) - 1,
        steps=max_points_int,
        device=points.device,
    ).long()
    return points.index_select(0, indices)


def grail_style_contact_region_loss(
    hand_points_cam: torch.Tensor,
    object_points_cam: torch.Tensor,
    *,
    intrinsics: torch.Tensor,
    top_k: int,
    max_points_per_cloud: int,
    huber_delta_m: float,
    symmetric: bool,
    max_contact_dist_m: float,
    screen_gate_px: float,
    depth_only: bool,
) -> torch.Tensor:
    """Robust GRAIL-style contact loss on hand points and object contact-region samples."""

    if hand_points_cam.ndim != 2 or hand_points_cam.shape[-1] != 3:
        raise RuntimeError(f"hand_points_cam must have shape (N,3), got {tuple(hand_points_cam.shape)}")
    if object_points_cam.ndim != 2 or object_points_cam.shape[-1] != 3:
        raise RuntimeError(f"object_points_cam must have shape (M,3), got {tuple(object_points_cam.shape)}")
    if int(top_k) <= 0:
        raise RuntimeError(f"contact_region_topk.top_k must be positive, got {top_k}")
    if int(max_points_per_cloud) < 0:
        raise RuntimeError(
            "contact_region_topk.max_points_per_cloud must be non-negative, "
            f"got {max_points_per_cloud}"
        )
    if float(huber_delta_m) <= 0.0:
        raise RuntimeError(f"contact_region_topk.huber_delta_m must be positive, got {huber_delta_m}")
    if float(max_contact_dist_m) < 0.0:
        raise RuntimeError(f"contact_region_topk.max_contact_dist_cm must be non-negative, got {max_contact_dist_m * 100.0}")
    if float(screen_gate_px) < 0.0:
        raise RuntimeError(f"contact_region_topk.screen_gate_px must be non-negative, got {screen_gate_px}")
    if hand_points_cam.numel() == 0 or object_points_cam.numel() == 0:
        return hand_points_cam.sum() * 0.0 + object_points_cam.sum() * 0.0

    hand_points_cam = _subsample_points_deterministic(hand_points_cam, int(max_points_per_cloud))
    object_points_cam = _subsample_points_deterministic(object_points_cam, int(max_points_per_cloud))
    if float(screen_gate_px) > 0.0:
        hand_xy = project_points_cam_to_image(hand_points_cam, intrinsics)
        object_xy = project_points_cam_to_image(object_points_cam, intrinsics)
        object_screen_dist = torch.cdist(object_xy.float(), hand_xy.float()).min(dim=1).values
        object_points_cam = object_points_cam[object_screen_dist <= float(screen_gate_px)]
        if object_points_cam.numel() == 0:
            return hand_points_cam.sum() * 0.0

    pairwise = torch.cdist(hand_points_cam.float(), object_points_cam.float())
    min_distance = pairwise.min()
    if float(max_contact_dist_m) > 0.0 and bool((min_distance > float(max_contact_dist_m)).item()):
        return pairwise.sum() * 0.0

    hand_to_object_idx = pairwise.argmin(dim=1)
    if bool(depth_only):
        hand_to_object = (hand_points_cam[:, 2] - object_points_cam.index_select(0, hand_to_object_idx)[:, 2]).abs()
    else:
        hand_to_object = pairwise.min(dim=1).values

    distances = [hand_to_object]
    if bool(symmetric):
        object_to_hand_idx = pairwise.argmin(dim=0)
        if bool(depth_only):
            object_to_hand = (object_points_cam[:, 2] - hand_points_cam.index_select(0, object_to_hand_idx)[:, 2]).abs()
        else:
            object_to_hand = pairwise.min(dim=0).values
        distances.append(object_to_hand)

    values = torch.cat(distances, dim=0)
    finite = torch.isfinite(values)
    if not bool(finite.any().item()):
        return pairwise.sum() * 0.0
    values = values[finite]
    keep = min(int(top_k), int(values.numel()))
    closest = values.topk(keep, largest=False).values
    return F.smooth_l1_loss(closest, torch.zeros_like(closest), beta=float(huber_delta_m))


def merge_losses(left: LossTerms, right: LossTerms) -> LossTerms:
    merged = dict(left)
    for name, value in right.items():
        if name in merged:
            merged[name] = merged[name] + value
        else:
            merged[name] = value
    return merged


def scale_losses(losses: LossTerms, denom: int) -> LossTerms:
    denom_int = int(denom)
    if denom_int <= 0:
        raise RuntimeError(f"loss term scale denominator must be positive, got {denom_int}")
    scale = 1.0 / float(denom_int)
    return {name: value * scale for name, value in losses.items()}


def sum_losses(losses: LossTerms, *, device: torch.device) -> torch.Tensor:
    total = torch.zeros((), dtype=torch.float32, device=device)
    for value in losses.values():
        total = total + value
    return total


def compute_full_sequence_joint_smooth_loss(
    *,
    state: ObjectState,
    weight: float,
) -> LossTerms:
    """Apply articulation acceleration smoothness over a materialized sequence."""
    if float(weight) <= 0.0:
        return {}
    loss = state.rotation.sum() * 0.0
    active = False
    if state.hinge.ndim == 2 and state.hinge.shape[0] >= 3 and state.hinge.numel() > 0:
        hinge_acc = state.hinge[2:] - 2.0 * state.hinge[1:-1] + state.hinge[:-2]
        loss = loss + float(weight) * hinge_acc.pow(2).sum() / max(int(state.hinge.shape[0]), 1)
        active = True
    if state.slider.ndim == 2 and state.slider.shape[0] >= 3 and state.slider.numel() > 0:
        slider_acc = state.slider[2:] - 2.0 * state.slider[1:-1] + state.slider[:-2]
        loss = loss + float(weight) * slider_acc.pow(2).sum() / max(int(state.slider.shape[0]), 1)
        active = True
    return {"smooth_joint": loss} if active else {}


def _joint_sequence(value: torch.Tensor, num_frames: int, *, name: str) -> torch.Tensor:
    if value.numel() == 0:
        return value.reshape(num_frames, 0)
    if value.ndim == 1:
        return value.reshape(1, -1).expand(num_frames, -1)
    if value.ndim == 2:
        if value.shape[0] != num_frames:
            raise RuntimeError(f"{name} has shape {tuple(value.shape)}, expected ({num_frames}, J)")
        return value
    raise RuntimeError(f"{name} must have shape (J,) or (T,J), got {tuple(value.shape)}")


def _deadzone_square(error: torch.Tensor, deadzone: float) -> torch.Tensor:
    return torch.relu(error.abs() - float(deadzone)).square()


def compute_no_contact_articulation_loss(
    *,
    state: ObjectState,
    base_state: ObjectState,
    static_weights: torch.Tensor,
    loss_cfg,
) -> LossTerms:
    """Keep articulation closed before reliable motion and still afterward."""
    num_frames = int(static_weights.shape[0])
    if num_frames <= 0:
        return {}
    anchor_weight = float(loss_cfg.anchor_weight)
    velocity_weight = float(loss_cfg.velocity_weight)
    if anchor_weight <= 0.0 and velocity_weight <= 0.0:
        return {}

    hinge = _joint_sequence(state.hinge, num_frames, name="state.hinge")
    slider = _joint_sequence(state.slider, num_frames, name="state.slider")
    if hinge.numel() == 0 and slider.numel() == 0:
        return {}
    base_hinge = _joint_sequence(base_state.hinge.detach(), num_frames, name="base_state.hinge")
    base_slider = _joint_sequence(base_state.slider.detach(), num_frames, name="base_state.slider")

    hinge_deadzone = float(loss_cfg.hinge_deadzone_deg) * np.pi / 180.0
    slider_deadzone = float(loss_cfg.slider_deadzone_cm) * 0.01
    loss = static_weights.sum() * 0.0

    anchor_weights = static_weights
    active_frames = torch.nonzero(static_weights <= 0.0, as_tuple=False).reshape(-1)
    if active_frames.numel() > 0:
        anchor_weights = static_weights.clone()
        anchor_weights[int(active_frames[0].item()):] = 0.0

    if anchor_weight > 0.0:
        anchor_weight_sum = anchor_weights.sum().clamp_min(1.0)
        if hinge.numel() > 0:
            anchor_hinge = base_hinge[:1].expand_as(hinge)
            hinge_penalty = _deadzone_square(hinge - anchor_hinge, hinge_deadzone)
            loss = loss + anchor_weight * (hinge_penalty * anchor_weights.reshape(-1, 1)).sum() / anchor_weight_sum
        if slider.numel() > 0:
            anchor_slider = base_slider[:1].expand_as(slider)
            slider_penalty = _deadzone_square(slider - anchor_slider, slider_deadzone)
            loss = loss + anchor_weight * (slider_penalty * anchor_weights.reshape(-1, 1)).sum() / anchor_weight_sum

    if velocity_weight > 0.0 and num_frames > 1:
        edge_weights = torch.minimum(static_weights[1:], static_weights[:-1])
        edge_weight_sum = edge_weights.sum().clamp_min(1.0)
        if hinge.numel() > 0:
            hinge_velocity = _deadzone_square(hinge[1:] - hinge[:-1], hinge_deadzone)
            loss = loss + velocity_weight * (hinge_velocity * edge_weights.reshape(-1, 1)).sum() / edge_weight_sum
        if slider.numel() > 0:
            slider_velocity = _deadzone_square(slider[1:] - slider[:-1], slider_deadzone)
            loss = loss + velocity_weight * (slider_velocity * edge_weights.reshape(-1, 1)).sum() / edge_weight_sum

    return {"no_contact_articulation": loss}


def losses_to_float_dict(losses: LossTerms, *, device: torch.device) -> dict[str, float]:
    values = {name: float(value.detach().cpu().item()) for name, value in losses.items()}
    values["total"] = float(sum_losses(losses, device=device).detach().cpu().item())
    return values


def format_losses(losses: LossTerms, *, device: torch.device) -> str:
    values = losses_to_float_dict(losses, device=device)
    keys = ("total", *losses.keys())
    return ", ".join(f"{key}={values[key]:.4f}" for key in keys)


def _time_major_joint_values(
    joint_values: torch.Tensor,
    *,
    num_frames: int,
    name: str,
) -> torch.Tensor:
    if joint_values.numel() == 0:
        return joint_values.reshape(num_frames, 0)
    if joint_values.ndim == 1:
        return joint_values.reshape(1, -1).expand(num_frames, -1)
    if joint_values.ndim != 2:
        raise RuntimeError(f"{name} must have shape (T,J) or (J,), got {tuple(joint_values.shape)}")
    if int(joint_values.shape[0]) == num_frames:
        return joint_values
    if int(joint_values.shape[0]) == 1:
        return joint_values.expand(num_frames, -1)
    raise RuntimeError(
        f"{name} has {int(joint_values.shape[0])} frames; expected {num_frames} or shared shape (1,J)"
    )


def _object_joint_phase_weights(
    *,
    stage_cfg,
    contact_reference_window: dict[str, object] | None,
    num_frames: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    phase_cfg = stage_cfg.loss.anchor.object_joint_phase
    weights_by_phase = {
        "pre_contact": float(phase_cfg.pre_contact),
        "active_contact": float(phase_cfg.active_contact),
        "post_contact": float(phase_cfg.post_contact),
    }
    for name, value in weights_by_phase.items():
        if value < 0.0:
            raise RuntimeError(f"hoi_align.loss.anchor.object_joint_phase.{name} must be non-negative")
    if contact_reference_window is None:
        raise RuntimeError(
            "hoi_align.loss.anchor.object_joint_phase.enabled=true requires an object-local contact "
            "reference prepass window"
        )
    start = int(contact_reference_window["active_span_start"])
    end = int(contact_reference_window["active_span_end"])
    if start < 0 or end < start or end >= num_frames:
        raise RuntimeError(
            "Invalid contact-reference active span for object-joint phase anchor: "
            f"active_span_start={start}, active_span_end={end}, num_frames={num_frames}"
        )
    weights = torch.full(
        (num_frames,),
        weights_by_phase["post_contact"],
        dtype=dtype,
        device=device,
    )
    if start > 0:
        weights[:start] = weights_by_phase["pre_contact"]
    weights[start : end + 1] = weights_by_phase["active_contact"]
    return weights


def compute_object_joint_phase_anchor_losses(
    *,
    eval_state: ObjectState,
    base_state: ObjectState,
    stage_cfg,
    contact_reference_window: dict[str, object] | None,
    num_frames: int,
) -> LossTerms:
    """Anchor articulation with explicit pre-, active-, and post-contact weights."""
    loss_cfg = stage_cfg.loss
    if loss_cfg.anchor.object_joint <= 0.0 or not bool(loss_cfg.anchor.object_joint_phase.enabled):
        return {}
    hinge = _time_major_joint_values(eval_state.hinge, num_frames=num_frames, name="eval_state.hinge")
    base_hinge = _time_major_joint_values(base_state.hinge, num_frames=num_frames, name="base_state.hinge")
    slider = _time_major_joint_values(eval_state.slider, num_frames=num_frames, name="eval_state.slider")
    base_slider = _time_major_joint_values(base_state.slider, num_frames=num_frames, name="base_state.slider")
    if hinge.shape != base_hinge.shape:
        raise RuntimeError(f"object hinge anchor shape mismatch: {tuple(hinge.shape)} vs {tuple(base_hinge.shape)}")
    if slider.shape != base_slider.shape:
        raise RuntimeError(f"object slider anchor shape mismatch: {tuple(slider.shape)} vs {tuple(base_slider.shape)}")
    joint_delta = torch.cat([hinge - base_hinge, slider - base_slider], dim=1)
    if joint_delta.numel() == 0:
        return {}
    phase_weights = _object_joint_phase_weights(
        stage_cfg=stage_cfg,
        contact_reference_window=contact_reference_window,
        num_frames=num_frames,
        device=joint_delta.device,
        dtype=joint_delta.dtype,
    )
    joint_loss = (phase_weights.reshape(num_frames, 1) * joint_delta.pow(2)).mean()
    return {"anchor_object_joint": loss_cfg.anchor.object_joint * joint_loss}


def compute_object_pose_anchor_losses(
    *,
    solver,
    eval_state: ObjectState,
    base_state: ObjectState,
    stage_cfg,
) -> LossTerms:
    """Softly anchor the rigid object state to the input stage result.

    The rotation residual is a true SO(3) geodesic residual in radians, the
    translation residual is measured in metres, and scale uses a dimensionless
    log ratio.  Articulation is intentionally handled separately so rigid-pose
    stabilization does not suppress the motion recovered by the HOI stage.
    """
    anchor_cfg = stage_cfg.loss.anchor
    if not bool(anchor_cfg.enabled):
        return {}

    weights = {
        "rotation": float(anchor_cfg.object_rotation),
        "translation": float(anchor_cfg.object_translation),
        "scale": float(anchor_cfg.object_scale),
    }
    for name, weight in weights.items():
        if weight < 0.0:
            raise RuntimeError(
                f"hoi_align.loss.anchor.object_{name} must be non-negative"
            )

    terms: LossTerms = {}
    if weights["rotation"] > 0.0:
        eval_rotation = solver._rotation_axis_angle_from_internal(eval_state.rotation)
        base_rotation = solver._rotation_axis_angle_from_internal(
            base_state.rotation.detach()
        ).to(device=eval_rotation.device, dtype=eval_rotation.dtype)
        eval_matrix = axis_angle_to_matrix(eval_rotation.reshape(-1, 3))
        base_matrix = axis_angle_to_matrix(base_rotation.reshape(-1, 3))
        if eval_matrix.shape != base_matrix.shape:
            if int(base_matrix.shape[0]) != 1:
                raise RuntimeError(
                    "Object rotation anchor shape mismatch: "
                    f"{tuple(eval_matrix.shape)} vs {tuple(base_matrix.shape)}"
                )
            base_matrix = base_matrix.expand_as(eval_matrix)
        relative_matrix = torch.matmul(eval_matrix, base_matrix.transpose(-1, -2))
        relative_rotation = matrix_to_axis_angle(relative_matrix)
        terms["anchor_object_rotation"] = weights["rotation"] * (
            relative_rotation.square().sum(dim=-1).mean()
        )

    if weights["translation"] > 0.0:
        translation_delta = eval_state.translation - base_state.translation.detach().to(
            device=eval_state.translation.device,
            dtype=eval_state.translation.dtype,
        )
        terms["anchor_object_translation"] = weights["translation"] * (
            translation_delta.square().sum(dim=-1).mean()
        )

    if weights["scale"] > 0.0:
        eval_scale = solver._actual_scale_tensor(eval_state)
        base_scale = solver._actual_scale_tensor(base_state.detach()).to(
            device=eval_scale.device,
            dtype=eval_scale.dtype,
        )
        scale_log_ratio = torch.log(
            eval_scale.clamp_min(1.0e-8) / base_scale.clamp_min(1.0e-8)
        )
        terms["anchor_object_scale"] = weights["scale"] * scale_log_ratio.square().mean()

    return terms


def temporal_diff(value: torch.Tensor, order: int) -> torch.Tensor:
    """Return first-, second-, or third-order temporal differences."""
    if value.numel() == 0 or int(value.shape[0]) <= int(order):
        return value[:0]
    if int(order) == 1:
        return value[1:] - value[:-1]
    if int(order) == 2:
        return value[2:] - 2.0 * value[1:-1] + value[:-2]
    if int(order) == 3:
        return value[3:] - 3.0 * value[2:-1] + 3.0 * value[1:-2] - value[:-3]
    raise RuntimeError(f"Unsupported temporal diff order={order}")


def robust_vector_norm_mean(value: torch.Tensor) -> torch.Tensor:
    """Mean robust vector norm used by HOI human/contact temporal losses."""
    if value.numel() == 0:
        return value.sum() * 0.0
    return (value.pow(2).sum(dim=-1) + 1.0e-8).sqrt().mean()


def _pose_axis_angle_blocks(params: dict[str, torch.Tensor]) -> torch.Tensor:
    """Pack SMPL-X root, body, and hands into time-major axis-angle joint blocks."""
    num_frames = int(params["global_orient"].shape[0])
    return torch.cat(
        [
            params["global_orient"].reshape(num_frames, 1, 3),
            params["body_pose"].reshape(num_frames, 21, 3),
            params["left_hand_pose"].reshape(num_frames, -1, 3),
            params["right_hand_pose"].reshape(num_frames, -1, 3),
        ],
        dim=1,
    )


def _preprocess_style_joint_motion_loss(joints_world: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    velocity = temporal_diff(joints_world, 1)
    acceleration = temporal_diff(joints_world, 2)
    return robust_vector_norm_mean(velocity), robust_vector_norm_mean(acceleration)


def _preprocess_style_rotation_motion_loss(params: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    pose_blocks = _pose_axis_angle_blocks(params)
    num_frames = int(pose_blocks.shape[0])
    num_joints = int(pose_blocks.shape[1])
    if num_frames <= 1:
        zero = pose_blocks.sum() * 0.0
        return zero, zero
    rot_mats = axis_angle_to_matrix(pose_blocks.reshape(-1, 3)).reshape(num_frames, num_joints, 3, 3)
    rot_delta = rot_mats[1:] @ rot_mats[:-1].transpose(-1, -2)
    omega = matrix_to_axis_angle(rot_delta.reshape(-1, 3, 3)).reshape(num_frames - 1, num_joints, 3)
    rotation_velocity = robust_vector_norm_mean(omega)
    if num_frames <= 2:
        return rotation_velocity, pose_blocks.sum() * 0.0
    return rotation_velocity, robust_vector_norm_mean(omega[1:] - omega[:-1])


def compute_human_temporal_breakdown(
    *,
    human_batch: dict[str, torch.Tensor],
    loss_cfg,
) -> LossTerms:
    """Regularize full-sequence refined SMPL-X motion."""
    joint_velocity, joint_acceleration = _preprocess_style_joint_motion_loss(human_batch["joints_world"])
    rotation_velocity, rotation_acceleration = _preprocess_style_rotation_motion_loss(human_batch["params"])
    terms: LossTerms = {}
    if loss_cfg.human_temporal.joint_velocity > 0.0:
        terms["human_joint_velocity"] = loss_cfg.human_temporal.joint_velocity * joint_velocity
    if loss_cfg.human_temporal.joint_acceleration > 0.0:
        terms["human_joint_acceleration"] = loss_cfg.human_temporal.joint_acceleration * joint_acceleration
    if loss_cfg.human_temporal.rotation_velocity > 0.0:
        terms["human_rotation_velocity"] = loss_cfg.human_temporal.rotation_velocity * rotation_velocity
    if loss_cfg.human_temporal.rotation_acceleration > 0.0:
        terms["human_rotation_acceleration"] = loss_cfg.human_temporal.rotation_acceleration * rotation_acceleration
    return terms


def _excess_jerk_norm_mean(
    *,
    current: torch.Tensor,
    reference: torch.Tensor,
    margin_ratio: float,
) -> torch.Tensor:
    current_jerk = temporal_diff(current, 3)
    reference_jerk = temporal_diff(reference.detach(), 3)
    if current_jerk.numel() == 0:
        return current.sum() * 0.0
    if current_jerk.shape != reference_jerk.shape:
        raise RuntimeError(
            "human temporal excess reference shape mismatch: "
            f"current={tuple(current_jerk.shape)} reference={tuple(reference_jerk.shape)}"
        )
    current_norm = torch.linalg.norm(current_jerk, dim=-1)
    reference_norm = torch.linalg.norm(reference_jerk, dim=-1)
    return torch.relu(current_norm - float(margin_ratio) * reference_norm).mean()


def compute_human_temporal_excess_breakdown(
    *,
    human_batch: dict[str, torch.Tensor],
    reference_joints_world: torch.Tensor,
    reference_params: dict[str, torch.Tensor],
    loss_cfg,
) -> LossTerms:
    """Keep body/hand jerk near the input sequence without freezing pose deltas."""
    if (
        loss_cfg.human_temporal_excess.body_joint_jerk <= 0.0
        and loss_cfg.human_temporal_excess.hand_joint_jerk <= 0.0
        and loss_cfg.human_temporal_excess.rotation_jerk <= 0.0
    ):
        return {}
    margin_ratio = float(loss_cfg.human_temporal_excess.margin_ratio)
    if margin_ratio <= 0.0:
        raise RuntimeError(f"human_temporal_excess.margin_ratio must be positive, got {margin_ratio}")

    current_joints = human_batch["joints_world"]
    reference_joints = reference_joints_world.to(device=current_joints.device, dtype=current_joints.dtype)
    if current_joints.shape != reference_joints.shape:
        raise RuntimeError(
            "human temporal excess joints reference shape mismatch: "
            f"current={tuple(current_joints.shape)} reference={tuple(reference_joints.shape)}"
        )

    current_pose_blocks = _pose_axis_angle_blocks(human_batch["params"])
    reference_pose_blocks = _pose_axis_angle_blocks(reference_params).to(
        device=current_pose_blocks.device,
        dtype=current_pose_blocks.dtype,
    )

    body_loss = _excess_jerk_norm_mean(
        current=current_joints[:, :25, :],
        reference=reference_joints[:, :25, :],
        margin_ratio=margin_ratio,
    )
    hand_loss = _excess_jerk_norm_mean(
        current=current_joints[:, 25:, :],
        reference=reference_joints[:, 25:, :],
        margin_ratio=margin_ratio,
    )
    rotation_loss = _excess_jerk_norm_mean(
        current=current_pose_blocks,
        reference=reference_pose_blocks,
        margin_ratio=margin_ratio,
    )
    terms: LossTerms = {}
    if loss_cfg.human_temporal_excess.body_joint_jerk > 0.0:
        terms["human_body_joint_jerk_excess"] = loss_cfg.human_temporal_excess.body_joint_jerk * body_loss
    if loss_cfg.human_temporal_excess.hand_joint_jerk > 0.0:
        terms["human_hand_joint_jerk_excess"] = loss_cfg.human_temporal_excess.hand_joint_jerk * hand_loss
    if loss_cfg.human_temporal_excess.rotation_jerk > 0.0:
        terms["human_rotation_jerk_excess"] = loss_cfg.human_temporal_excess.rotation_jerk * rotation_loss
    return terms


def aggregate_frame_losses(
    term_values: LossTerms,
    term_active: dict[str, torch.Tensor],
    aggregation_cfg,
) -> LossTerms:
    """Reduce fixed-shape per-frame losses over their active frames."""
    topk_terms = {
        "contact": bool(aggregation_cfg.topk.terms.contact),
        "contact_region_topk": bool(aggregation_cfg.topk.terms.contact_region_topk),
        "grasp_dis": bool(aggregation_cfg.topk.terms.grasp_dis),
        "grasp_pen": bool(aggregation_cfg.topk.terms.grasp_pen),
        "object_local_contact_region": bool(aggregation_cfg.topk.terms.object_local_contact_region),
    }
    aggregated: LossTerms = {}
    for name, values in term_values.items():
        values = values.reshape(-1)
        active = term_active[name].to(device=values.device, dtype=torch.bool).reshape(-1)
        if values.shape != active.shape:
            raise RuntimeError(
                f"Batched loss {name!r} has values {tuple(values.shape)} and active mask {tuple(active.shape)}"
            )

        active_count = active.to(dtype=values.dtype).sum()
        if bool(aggregation_cfg.topk.enabled) and name in topk_terms and topk_terms[name]:
            fraction = float(aggregation_cfg.topk.fraction)
            min_frames = int(aggregation_cfg.topk.min_frames)
            if fraction <= 0.0 or fraction > 1.0:
                raise RuntimeError(
                    f"loss_aggregation.topk.fraction must be in (0, 1], got {fraction}"
                )
            if min_frames <= 0:
                raise RuntimeError(
                    f"loss_aggregation.topk.min_frames must be positive, got {min_frames}"
                )

            sorted_values = torch.sort(
                torch.where(active, values, torch.full_like(values, -torch.inf)),
                descending=True,
            ).values
            selected_count = torch.ceil(active_count * fraction).clamp_min(float(min_frames))
            selected_count = torch.minimum(selected_count, active_count)
            selected = torch.arange(
                int(values.shape[0]),
                device=values.device,
                dtype=values.dtype,
            ) < selected_count
            aggregated[name] = torch.where(
                selected,
                sorted_values,
                torch.zeros_like(sorted_values),
            ).sum() / selected_count.clamp_min(1.0)
        else:
            aggregated[name] = torch.where(
                active,
                values,
                torch.zeros_like(values),
            ).sum() / active_count.clamp_min(1.0)
    return aggregated


def _tracking_loss(
    self,
    verts_cam: torch.Tensor,
    frame_inputs: dict[str, object],
    *,
    batch_size: Optional[int],
    loss_cfg,
) -> torch.Tensor:
    """Align projected object vertices to 2D tracking points in pixel coordinates."""
    visible_indices = torch.nonzero(frame_inputs["visibility"], as_tuple=False).flatten()
    if visible_indices.numel() < 3:
        return self._zero()
    if batch_size is not None and visible_indices.numel() > batch_size:
        perm = torch.randperm(visible_indices.numel(), device=self.device)[:batch_size]
        visible_indices = visible_indices[perm]
    verts_selected = verts_cam[frame_inputs["vertex_indices"][visible_indices]]
    # Camera-frame xyz is projected by K; residuals are measured in image pixels.
    proj = verts_selected @ frame_inputs["intrinsics"].T
    points_2d = proj[:, :2] / proj[:, 2:3].clamp_min(1e-6)
    target_2d = frame_inputs["target_2d"][visible_indices]
    diff = points_2d - target_2d
    return F.smooth_l1_loss(
        diff,
        torch.zeros_like(diff),
        beta=self.optimization_cfg.robust.huber_delta,
    )


def _human_visible_region(
    self,
    frame_inputs: dict[str, object],
    *,
    target_shape: tuple[int, int],
    loss_name: str,
) -> Optional[torch.Tensor]:
    """Return a boolean image mask for pixels not occluded by the human."""
    occlusion_cfg = self.optimization_cfg.occlusion
    if not bool(occlusion_cfg.enabled):
        return None
    if loss_name in {"mask", "part_mask", "rgb"} and not bool(occlusion_cfg.apply_to_mask_loss):
        return None
    if loss_name == "depth" and not bool(occlusion_cfg.apply_to_depth_loss):
        return None
    if loss_name not in {"mask", "part_mask", "depth", "rgb"}:
        raise ValueError(f"Unsupported occlusion loss_name: {loss_name!r}")

    human_mask = frame_inputs["human_mask"]
    if human_mask is None:
        return None
    if human_mask.ndim == 3:
        human_mask = human_mask[..., 0]
    target_height, target_width = int(target_shape[0]), int(target_shape[1])
    if human_mask.shape != (target_height, target_width):
        human_mask = F.interpolate(
            human_mask.unsqueeze(0).unsqueeze(0).float(),
            size=(target_height, target_width),
            mode="nearest",
        )[0, 0]
    return human_mask <= 0.5


def _depth_loss(self, verts_cam: torch.Tensor, frame_inputs: dict[str, object], *, loss_cfg) -> torch.Tensor:
    """Compare rendered object z-depth to metric camera depth inside the object mask."""
    render_alpha, render_depth = self.renderer._renderer.render_mask_depth_batch(
        vertices=verts_cam.unsqueeze(0),
        faces=self.tensor_asset.faces,
        cameras=[frame_inputs["mask_camera"]],
    )
    render_alpha = render_alpha[0]
    render_depth = render_depth[0]
    obs_depth = frame_inputs["metric_depth_map"]
    # MoGe/object depth is metric camera z; resize only to match the loss render resolution.
    render_height, render_width = render_depth.shape
    if obs_depth.shape != render_depth.shape:
        obs_depth = F.interpolate(
            obs_depth.unsqueeze(0).unsqueeze(0),
            size=(render_height, render_width),
            mode="bilinear",
            align_corners=False,
        )[0, 0]
    mask_gt = frame_inputs["mask_gt"]
    if mask_gt.ndim == 3:
        mask_gt = mask_gt[..., 0]
    if mask_gt.shape != render_depth.shape:
        mask_gt = F.interpolate(
            mask_gt.unsqueeze(0).unsqueeze(0).float(),
            size=(render_height, render_width),
            mode="bilinear",
            align_corners=False,
        )[0, 0]
    obs_valid = (mask_gt > 0.5) & (obs_depth > 1e-4)
    visible_region = _human_visible_region(
        self,
        frame_inputs,
        target_shape=(render_height, render_width),
        loss_name="depth",
    )
    if visible_region is not None:
        obs_valid = obs_valid & visible_region
    if not bool(obs_valid.any().item()):
        return self._zero()
    weight = render_alpha * obs_valid.float()
    weight_sum = weight.sum()
    if not bool((weight_sum > 1e-6).item()):
        return self._zero()
    render_depth_safe = render_depth.clamp(max=1e2)
    residual = render_depth_safe - obs_depth
    loss_type = str(loss_cfg.depth_loss_type).strip().lower()
    if loss_type == "videoartgs_log_l1":
        # VideoArtGS metric depth supervision uses log(1 + |render_depth - gt_depth|).
        per_pixel = torch.log1p(torch.abs(residual))
    elif loss_type == "l1":
        per_pixel = torch.abs(residual)
    elif loss_type == "smooth_l1":
        per_pixel = F.smooth_l1_loss(
            render_depth_safe,
            obs_depth,
            beta=float(loss_cfg.depth_huber_delta),
            reduction="none",
        )
    elif loss_type == "signed_mean_sq":
        visible_object = (render_alpha > 0.05) & obs_valid
        visible_count = visible_object.float().sum()
        if not bool((visible_count > 1.0).item()):
            return self._zero()
        signed_mean = (residual * visible_object.float()).sum() / visible_count
        return signed_mean.square()
    else:
        raise ValueError(f"Unsupported depth_loss_type: {loss_type!r}")
    return (per_pixel * weight).sum() / weight_sum


def _depth_batch_losses(
    self,
    verts_cam_batch: torch.Tensor,
    frame_inputs: dict[str, object],
    *,
    loss_cfg,
) -> torch.Tensor:
    batch_size = int(verts_cam_batch.shape[0])
    render_alpha, render_depth = self.renderer._renderer.render_mask_depth_batch(
        vertices=verts_cam_batch,
        faces=self.tensor_asset.faces,
        cameras=[frame_inputs["mask_camera"]] * batch_size,
    )
    obs_depth = frame_inputs["metric_depth_map"]
    if obs_depth.ndim == 3:
        obs_depth = obs_depth[..., 0]
    if obs_depth.shape != render_depth.shape[1:]:
        obs_depth = F.interpolate(
            obs_depth.unsqueeze(0).unsqueeze(0).float(),
            size=(int(render_depth.shape[1]), int(render_depth.shape[2])),
            mode="bilinear",
            align_corners=False,
        )[0, 0]
    mask_gt = frame_inputs["mask_gt"]
    if mask_gt.ndim == 3:
        mask_gt = mask_gt[..., 0]
    if mask_gt.shape != render_depth.shape[1:]:
        mask_gt = F.interpolate(
            mask_gt.unsqueeze(0).unsqueeze(0).float(),
            size=(int(render_depth.shape[1]), int(render_depth.shape[2])),
            mode="bilinear",
            align_corners=False,
        )[0, 0]
    obs_valid = (mask_gt > 0.5) & (obs_depth > 1.0e-4)
    visible_region = _human_visible_region(
        self,
        frame_inputs,
        target_shape=(int(render_depth.shape[1]), int(render_depth.shape[2])),
        loss_name="depth",
    )
    if visible_region is not None:
        obs_valid = obs_valid & visible_region

    weight = render_alpha * obs_valid.to(dtype=render_alpha.dtype).unsqueeze(0)
    weight_sum = weight.sum(dim=(1, 2))
    residual = render_depth.clamp(max=1.0e2) - obs_depth.unsqueeze(0)
    loss_type = str(loss_cfg.depth_loss_type).strip().lower()
    if loss_type == "videoartgs_log_l1":
        per_pixel = torch.log1p(torch.abs(residual))
    elif loss_type == "l1":
        per_pixel = torch.abs(residual)
    elif loss_type == "smooth_l1":
        per_pixel = F.smooth_l1_loss(
            render_depth.clamp(max=1.0e2),
            obs_depth.unsqueeze(0).expand_as(render_depth),
            beta=float(loss_cfg.depth_huber_delta),
            reduction="none",
        )
    elif loss_type == "signed_mean_sq":
        visible_object = (render_alpha > 0.05) & obs_valid.unsqueeze(0)
        visible_count = visible_object.sum(dim=(1, 2)).to(dtype=render_depth.dtype)
        signed_mean = (residual * visible_object).sum(dim=(1, 2)) / visible_count.clamp_min(1.0)
        return torch.where(visible_count > 1.0, signed_mean.square(), torch.zeros_like(signed_mean))
    else:
        raise ValueError(f"Unsupported depth_loss_type: {loss_type!r}")
    losses = (per_pixel * weight).sum(dim=(1, 2)) / weight_sum.clamp_min(1.0e-6)
    return torch.where(weight_sum > 1.0e-6, losses, torch.zeros_like(losses))


def _depth_state_for_grad_scope(state: ObjectState, scope: object) -> ObjectState:
    """Limit which object parameters receive gradients from the depth loss."""
    if scope is None:
        raise RuntimeError("optimization.loss.depth_grad_scope must be explicitly set")
    scope_name = str(scope).strip().lower()
    if scope_name == "":
        raise RuntimeError("optimization.loss.depth_grad_scope must be non-empty")
    if scope_name == "all":
        return state
    if scope_name == "global_pose":
        return ObjectState(
            rotation=state.rotation,
            translation=state.translation,
            hinge=state.hinge.detach(),
            slider=state.slider.detach(),
            scale=state.scale.detach(),
        )
    if scope_name == "translation":
        return ObjectState(
            rotation=state.rotation.detach(),
            translation=state.translation,
            hinge=state.hinge.detach(),
            slider=state.slider.detach(),
            scale=state.scale.detach(),
        )
    raise ValueError(
        "optimization.loss.depth_grad_scope must be one of "
        "all, global_pose, or translation; "
        f"got {scope_name!r}"
    )


def _contact_loss(
    self,
    object_points_cam: torch.Tensor,
    frame_inputs: dict[str, object],
    *,
    batch_size: Optional[int],
) -> torch.Tensor:
    """Pull active MANO/SMPL-X hand surface sets toward the object contact region."""
    if object_points_cam is None or object_points_cam.numel() == 0:
        raise RuntimeError("Contact loss requires non-empty object contact region points")
    contact_vertices = frame_inputs["hand_contact_vertices_cam"]
    contact_mask = frame_inputs["hand_contact_mask"]
    vertex_valid_mask = frame_inputs["hand_contact_vertex_valid_mask"]
    if contact_vertices is None or contact_mask is None:
        return self._zero()
    active_labels = contact_mask.reshape(-1)
    if not bool(active_labels.any().item()):
        return self._zero()
    active_vertices = contact_vertices[active_labels]
    if vertex_valid_mask is None:
        active_valid = torch.ones(
            active_vertices.shape[:2],
            dtype=torch.bool,
            device=active_vertices.device,
        )
    else:
        active_valid = vertex_valid_mask[active_labels]
    if not bool(active_valid.any().item()):
        return self._zero()

    hand_points = active_vertices[active_valid]
    if hand_points.numel() == 0:
        return self._zero()
    object_points_cam = object_points_cam.to(device=hand_points.device, dtype=hand_points.dtype)
    knn = knn_points(
        hand_points.reshape(1, -1, 3).contiguous(),
        object_points_cam.reshape(1, -1, 3).contiguous(),
        K=1,
    )
    nearest = torch.sqrt(knn.dists.reshape(-1).clamp_min(0.0))
    finite = torch.isfinite(nearest)
    if not bool(finite.any().item()):
        return self._zero()
    return nearest[finite].mean()


def _contact_batch_losses(
    object_points_cam: torch.Tensor,
    contact_vertices_cam: torch.Tensor,
    contact_masks: torch.Tensor,
    vertex_valid_masks: torch.Tensor,
) -> torch.Tensor:
    """Compute one contact loss per frame."""
    batch_size = int(object_points_cam.shape[0])
    query_points = contact_vertices_cam.reshape(batch_size, -1, 3)
    object_points = object_points_cam.to(device=query_points.device, dtype=query_points.dtype)
    nearest = knn_points(
        query_points.contiguous(),
        object_points.contiguous(),
        K=1,
    ).dists[:, :, 0].clamp_min(0.0).sqrt()
    active = contact_masks.unsqueeze(-1) & vertex_valid_masks
    active = active.reshape(batch_size, -1) & torch.isfinite(nearest)
    weights = active.to(dtype=nearest.dtype)
    return (nearest * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)


def _contact_region_topk_loss(
    self,
    object_points_cam: torch.Tensor,
    frame_inputs: dict[str, object],
) -> torch.Tensor:
    contact_vertices = frame_inputs["hand_contact_vertices_cam"]
    contact_mask = frame_inputs["hand_contact_mask"]
    vertex_valid_mask = frame_inputs["hand_contact_vertex_valid_mask"]
    if contact_vertices is None or contact_mask is None:
        return self._zero()
    active_labels = contact_mask.reshape(-1)
    if not bool(active_labels.any().item()):
        return self._zero()

    cfg = self.optimization_cfg.contact_region_topk
    aggregation = str(cfg.label_aggregation).strip()
    label_top_k = int(cfg.label_top_k)
    if label_top_k <= 0:
        raise RuntimeError(f"contact_region_topk.label_top_k must be positive, got {label_top_k}")
    object_points = object_points_cam.to(device=contact_vertices.device, dtype=contact_vertices.dtype)

    def label_loss(label_points: torch.Tensor) -> torch.Tensor:
        return grail_style_contact_region_loss(
            label_points,
            object_points,
            intrinsics=frame_inputs["intrinsics"],
            top_k=int(cfg.top_k),
            max_points_per_cloud=int(cfg.max_points_per_cloud),
            huber_delta_m=float(cfg.huber_delta_m),
            symmetric=bool(cfg.symmetric),
            max_contact_dist_m=float(cfg.max_contact_dist_cm) * 0.01,
            screen_gate_px=float(cfg.screen_gate_px),
            depth_only=bool(cfg.depth_only),
        )

    if aggregation == "points":
        active_vertices = contact_vertices[active_labels]
        if vertex_valid_mask is None:
            active_valid = torch.ones(active_vertices.shape[:2], dtype=torch.bool, device=active_vertices.device)
        else:
            active_valid = vertex_valid_mask[active_labels]
        if not bool(active_valid.any().item()):
            return self._zero()
        hand_points = active_vertices[active_valid]
        if hand_points.numel() == 0:
            return self._zero()
        return label_loss(hand_points)

    if aggregation not in {"label_mean", "label_best_k", "label_worst_k"}:
        raise RuntimeError(
            "contact_region_topk.label_aggregation must be points, label_mean, label_best_k, "
            f"or label_worst_k; got {aggregation!r}"
        )

    active_label_indices = torch.nonzero(active_labels, as_tuple=False).reshape(-1)
    losses: list[torch.Tensor] = []
    for label_idx_tensor in active_label_indices:
        label_idx = int(label_idx_tensor.item())
        label_vertices = contact_vertices[label_idx]
        if vertex_valid_mask is None:
            label_valid = torch.ones(
                label_vertices.shape[0],
                dtype=torch.bool,
                device=label_vertices.device,
            )
        else:
            label_valid = vertex_valid_mask[label_idx]
        if not bool(label_valid.any().item()):
            continue
        label_points = label_vertices[label_valid].reshape(-1, 3)
        if label_points.numel() == 0:
            continue
        losses.append(label_loss(label_points))
    if not losses:
        return self._zero()

    loss_values = torch.stack(losses)
    if aggregation == "label_mean":
        return loss_values.mean()
    keep = min(label_top_k, int(loss_values.numel()))
    if aggregation == "label_best_k":
        return loss_values.topk(keep, largest=False).values.mean()
    if aggregation == "label_worst_k":
        return loss_values.topk(keep, largest=True).values.mean()
    raise RuntimeError(f"Unhandled contact_region_topk.label_aggregation: {aggregation!r}")


def _hfacing_loss(self, state, frame_inputs: dict[str, object]) -> torch.Tensor:
    """Encourage the object front to face the human while object up follows human up."""
    if self.object_front_dir is None or self.object_up_dir is None:
        return self._zero()
    if frame_inputs["human_front_dir_world"] is None or frame_inputs["human_up_dir_world"] is None:
        return self._zero()
    from pytorch3d.transforms import axis_angle_to_matrix

    rot_mat = axis_angle_to_matrix(self._rotation_axis_angle_from_internal(state.rotation).reshape(1, 3))[0]
    object_front = F.normalize(rot_mat @ self.object_front_dir, dim=0, eps=1e-6)
    object_up = F.normalize(rot_mat @ self.object_up_dir, dim=0, eps=1e-6)
    human_front = F.normalize(frame_inputs["human_front_dir_world"], dim=0, eps=1e-6)
    human_up = F.normalize(frame_inputs["human_up_dir_world"], dim=0, eps=1e-6)
    # If object and human face each other, object_front is opposite to human_front in world frame.
    front_loss = 1.0 + torch.sum(human_front * object_front)
    up_loss = 1.0 - torch.sum(human_up * object_up)
    return front_loss + up_loss


def _object_upright_target_up(self, *, loss_cfg) -> torch.Tensor:
    """Resolve the world-frame target up direction for object roll/pitch regularization."""
    target_mode = str(loss_cfg.object_upright_target).strip()
    if target_mode == "support_plane":
        if self.support_plane_normal is None:
            raise RuntimeError(
                "optimization.loss.object_upright_target='support_plane' requires "
                "world.support.geometry_type='plane' with an available support_plane_normal"
            )
        target_up = self.support_plane_normal
    elif target_mode == "world_z":
        target_up = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float32, device=self.device)
    else:
        raise RuntimeError(
            "optimization.loss.object_upright_target must be 'support_plane' or 'world_z', "
            f"got {target_mode!r}"
        )

    target_up = F.normalize(target_up.to(device=self.device, dtype=torch.float32), dim=0, eps=1e-6)
    world_z = torch.tensor([0.0, 0.0, 1.0], dtype=target_up.dtype, device=target_up.device)
    if bool((torch.dot(target_up, world_z) < 0.0).item()):
        target_up = -target_up
    return target_up


def _object_upright_loss(self, state, *, loss_cfg) -> torch.Tensor:
    """Penalize object roll/pitch tilt while leaving yaw around the target up axis free."""
    target_up = _object_upright_target_up(self, loss_cfg=loss_cfg).to(dtype=state.rotation.dtype)
    object_up_dir = F.normalize(self.object_up_dir.to(dtype=state.rotation.dtype), dim=0, eps=1e-6)
    rot_mat = axis_angle_to_matrix(self._rotation_axis_angle_from_internal(state.rotation).reshape(-1, 3))
    object_up_world = torch.matmul(rot_mat, object_up_dir.reshape(1, 3, 1)).squeeze(-1)
    object_up_world = F.normalize(object_up_world, dim=-1, eps=1e-6)
    target_up_batch = target_up.reshape(1, 3).expand_as(object_up_world)
    cos_tilt = torch.sum(object_up_world * target_up_batch, dim=-1).clamp(-1.0, 1.0)
    sin_tilt = torch.linalg.vector_norm(torch.cross(object_up_world, target_up_batch, dim=-1), dim=-1).clamp(0.0, 1.0)
    tilt = torch.atan2(sin_tilt, cos_tilt)
    margin_deg = float(loss_cfg.object_upright_margin_deg)
    if margin_deg < 0.0:
        raise RuntimeError(
            "optimization.loss.object_upright_margin_deg must be non-negative, "
            f"got {margin_deg:.6f}"
        )
    margin_rad = torch.as_tensor(np.deg2rad(margin_deg), dtype=tilt.dtype, device=tilt.device)
    return F.relu(tilt - margin_rad).square().mean()


def _penetration_loss(
    self,
    state,
    frame_inputs: dict[str, object],
    *,
    verts_cam: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Measure human-object interpenetration from camera-frame human samples."""
    if self.penetration_mode == "kaolin":
        return _penetration_loss_kaolin(self, frame_inputs, verts_cam=verts_cam)
    return _penetration_loss_bbox(self, state, frame_inputs, verts_cam=verts_cam)


def _penetration_loss_kaolin(
    self,
    frame_inputs: dict[str, object],
    *,
    verts_cam: Optional[torch.Tensor],
) -> torch.Tensor:
    """Use mesh signed distance; negative SDF means a human point is inside the object."""
    human_points_cam = self._select_penetration_points(frame_inputs, verts_cam=verts_cam)
    if human_points_cam is None or human_points_cam.numel() == 0 or verts_cam is None:
        return self._zero()
    sdf = kaolin_signed_distance_to_mesh(
        points=human_points_cam.unsqueeze(0),
        vertices=verts_cam.unsqueeze(0),
        faces=self.penetration_faces,
    )[0]
    barrier_margin_m = float(self.penetration_cfg.barrier_margin_cm) * 0.01
    barrier = F.relu(barrier_margin_m - sdf)
    inside = sdf < 0.0
    if not bool(inside.any().item()):
        return barrier.mean()
    return (-sdf[inside]).mean() + barrier.mean()


def _extract_support_vertex_indices_world_torch(
    self,
    verts_world: torch.Tensor,
) -> Optional[torch.Tensor]:
    """Infer bottom-facing support vertices from the current world-frame object mesh."""
    if verts_world.numel() == 0:
        return None
    faces = self.object_faces
    vertex_link_ids = self.tensor_asset.vertex_link_ids.to(device=verts_world.device, dtype=torch.long)
    support_faces = faces
    if self.support_link_ids is not None and self.support_link_ids.numel() > 0:
        face_link_ids = vertex_link_ids.index_select(0, faces.reshape(-1)).reshape(faces.shape[0], 3)
        keep_face = (face_link_ids.unsqueeze(-1) == self.support_link_ids.reshape(1, 1, -1)).any(dim=-1).all(dim=1)
        support_faces = faces[keep_face]
    if support_faces.numel() == 0:
        return None
    tri = verts_world.index_select(0, support_faces.reshape(-1)).reshape(-1, 3, 3)
    edge_01 = tri[:, 1] - tri[:, 0]
    edge_02 = tri[:, 2] - tri[:, 0]
    normals = torch.cross(edge_01, edge_02, dim=1)
    double_area = torch.linalg.norm(normals, dim=1)
    valid = double_area > 1e-10
    normals_unit = torch.zeros_like(normals)
    if bool(valid.any().item()):
        normals_unit[valid] = normals[valid] / double_area[valid].unsqueeze(-1)
    abs_nz = normals_unit[:, 2].abs()
    face_centroid_z = tri[:, :, 2].mean(dim=1)
    bbox_min = verts_world.min(dim=0).values
    bbox_max = verts_world.max(dim=0).values
    bbox_diag = float(torch.linalg.norm(bbox_max - bbox_min).item())
    z_extent = float(max((bbox_max[2] - bbox_min[2]).item(), 1e-6))
    angle_cos_thresholds = [float(np.cos(np.deg2rad(v))) for v in (15.0, 25.0, 35.0, 45.0)]
    band_tolerances = [
        max(0.01, 0.02 * z_extent, 0.005 * bbox_diag),
        max(0.02, 0.04 * z_extent, 0.01 * bbox_diag),
        max(0.03, 0.06 * z_extent, 0.015 * bbox_diag),
    ]
    selected_faces = None
    # Prefer near-horizontal bottom faces; side faces can touch the z minimum only at an edge.
    for angle_cos in angle_cos_thresholds:
        horizontal = valid & (abs_nz >= angle_cos)
        if not bool(horizontal.any().item()):
            continue
        horizontal_faces = support_faces[horizontal]
        horizontal_z = face_centroid_z[horizontal]
        global_bottom = float(horizontal_z.min().item())
        for tol in band_tolerances:
            keep = horizontal_z <= (global_bottom + tol)
            if not bool(keep.any().item()):
                continue
            selected_faces = horizontal_faces[keep]
            break
        if selected_faces is not None and selected_faces.numel() > 0:
            break
    if selected_faces is None or selected_faces.numel() == 0:
        # Thin or noisy meshes may not expose horizontal faces, so use the bottom vertex band.
        min_z = float(verts_world[:, 2].min().item())
        tol = max(0.01, 0.02 * z_extent, 0.005 * bbox_diag)
        return torch.nonzero(verts_world[:, 2] <= (min_z + tol), as_tuple=False).reshape(-1)
    return torch.unique(selected_faces.reshape(-1))


def _support_plane_loss(self, verts_world: torch.Tensor) -> torch.Tensor:
    """Keep support vertices on the world plane n.dot(x)=offset when support is soft."""
    if (
        not self.object_floor_supported
        or self.use_support_plane_translation
        or self.support_plane_normal is None
        or self.support_plane_offset is None
        or verts_world.numel() == 0
    ):
        return self._zero()
    support_verts = verts_world
    if self.support_link_ids is not None and self.support_link_ids.numel() > 0:
        support_vertex_indices = _extract_support_vertex_indices_world_torch(self, verts_world)
        if support_vertex_indices is not None and support_vertex_indices.numel() > 0:
            support_verts = verts_world.index_select(0, support_vertex_indices)
    elif self.support_vertex_indices is not None and self.support_vertex_indices.numel() > 0:
        support_verts = verts_world.index_select(0, self.support_vertex_indices)
    if support_verts.numel() == 0:
        return self._zero()
    heights = torch.matmul(support_verts, self.support_plane_normal) - float(self.support_plane_offset)
    return (heights ** 2).mean()


def _support_plane_batch_losses(
    self,
    verts_world_batch: torch.Tensor,
) -> torch.Tensor:
    """Evaluate the existing soft support-plane loss independently per frame."""
    if verts_world_batch.ndim != 3 or int(verts_world_batch.shape[-1]) != 3:
        raise RuntimeError(
            "verts_world_batch must have shape [batch, vertices, 3], "
            f"got {tuple(verts_world_batch.shape)}"
        )
    if int(verts_world_batch.shape[0]) == 0:
        return verts_world_batch.new_zeros((0,))
    return torch.stack(
        [_support_plane_loss(self, verts_world) for verts_world in verts_world_batch],
        dim=0,
    )


def compute_batched_penetration_losses_kaolin(
    self,
    frame_inputs_batch: list[dict[str, object]],
    verts_cam_batch: torch.Tensor,
) -> torch.Tensor:
    """Compute per-frame mesh-SDF penetration losses for a camera-frame vertex batch."""
    if len(frame_inputs_batch) == 0:
        return torch.zeros((0,), dtype=torch.float32, device=self.device)
    all_losses = torch.zeros((len(frame_inputs_batch),), dtype=torch.float32, device=self.device)
    subbatch_size = min(int(self.penetration_cfg.batch_frames), len(frame_inputs_batch))
    for start in range(0, len(frame_inputs_batch), subbatch_size):
        end = min(start + subbatch_size, len(frame_inputs_batch))
        sub_inputs = frame_inputs_batch[start:end]
        sub_verts = verts_cam_batch[start:end]
        point_batches = [
            self._select_penetration_points(frame_inputs, verts_cam=sub_verts[local_idx])
            for local_idx, frame_inputs in enumerate(sub_inputs)
        ]
        max_points = max(
            (int(points.shape[0]) for points in point_batches if points is not None and points.numel() > 0),
            default=0,
        )
        if max_points <= 0:
            continue
        # SDF needs a dense tensor, so variable-length human samples keep a validity mask.
        padded_points = torch.zeros((end - start, max_points, 3), dtype=sub_verts.dtype, device=self.device)
        valid_mask = torch.zeros((end - start, max_points), dtype=torch.bool, device=self.device)
        for local_idx, points in enumerate(point_batches):
            if points is None or points.numel() == 0:
                continue
            num_points = int(points.shape[0])
            padded_points[local_idx, :num_points] = points
            valid_mask[local_idx, :num_points] = True
        sdf = kaolin_signed_distance_to_mesh(
            points=padded_points,
            vertices=sub_verts,
            faces=self.penetration_faces,
        )
        barrier_margin_m = float(self.penetration_cfg.barrier_margin_cm) * 0.01
        barrier = F.relu(barrier_margin_m - sdf).masked_fill(~valid_mask, 0.0)
        valid_count = valid_mask.sum(dim=1).clamp_min(1).to(dtype=barrier.dtype)
        barrier_mean = barrier.sum(dim=1) / valid_count
        inside = (sdf < 0.0) & valid_mask
        penetration_depth = (-sdf).masked_fill(~inside, 0.0)
        inside_count = inside.sum(dim=1)
        inside_mean = penetration_depth.sum(dim=1) / inside_count.clamp_min(1).to(
            dtype=penetration_depth.dtype
        )
        all_losses[start:end] = barrier_mean + torch.where(
            inside_count > 0,
            inside_mean,
            torch.zeros_like(inside_mean),
        )
    return all_losses


def _penetration_loss_bbox(
    self,
    state,
    frame_inputs: dict[str, object],
    *,
    verts_cam: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Approximate object penetration with per-link AABBs transformed into camera frame."""
    human_points_cam = self._select_penetration_points(frame_inputs, verts_cam=verts_cam)
    if human_points_cam is None or human_points_cam.numel() == 0:
        return self._zero()
    bbox_min = self.link_bbox_min_rest
    bbox_max = self.link_bbox_max_rest
    bbox_center = 0.5 * (bbox_min + bbox_max)
    half_extent = 0.5 * (bbox_max - bbox_min) * self.penetration_cfg.bbox_padding
    bbox_min = bbox_center - half_extent
    bbox_max = bbox_center + half_extent
    link_world = self._object_link_world_transforms(state, post_transform=self.world_to_camera_transform)
    inv_link_world = torch.linalg.inv(link_world)
    human_points_h = torch.cat(
        [
            human_points_cam,
            torch.ones((human_points_cam.shape[0], 1), dtype=human_points_cam.dtype, device=self.device),
        ],
        dim=-1,
    )
    local_points = torch.matmul(human_points_h.unsqueeze(0), inv_link_world.transpose(1, 2))[..., :3]
    sdf_parts = self._box_signed_distance(
        local_points.reshape(-1, 3),
        bbox_min.repeat_interleave(human_points_cam.shape[0], dim=0),
        bbox_max.repeat_interleave(human_points_cam.shape[0], dim=0),
    ).reshape(inv_link_world.shape[0], human_points_cam.shape[0])
    sdf_parts = torch.where(self.link_has_geometry.unsqueeze(-1), sdf_parts, torch.full_like(sdf_parts, float("inf")))
    sdf = sdf_parts.min(dim=0).values
    inside = sdf < 0.0
    if not bool(inside.any().item()):
        return self._zero()
    return (-sdf[inside]).mean()


def _smoothness_losses(
    self,
    state: "ObjectState",
    prev_state: Optional["ObjectState"],
    prev_prev_state: Optional["ObjectState"] = None,
    *,
    loss_cfg,
    smooth_joint_weight: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply temporal smoothness: pose/translation velocity and joint acceleration."""
    if prev_state is None:
        zero = self._zero()
        return zero, zero, zero
    smooth_rot = loss_cfg.smooth.rot * ((state.rotation - prev_state.rotation) ** 2).sum()
    cur_trans = self._effective_translation(state).reshape(-1, 3)
    prev_trans = self._effective_translation(prev_state).reshape(-1, 3)
    smooth_trans = loss_cfg.smooth.trans * ((cur_trans - prev_trans) ** 2).sum()
    smooth_joint = self._zero()
    if state.hinge.numel() > 0 and prev_state.hinge.numel() > 0:
        if prev_prev_state is not None and prev_prev_state.hinge.numel() > 0:
            hinge_acc = state.hinge - 2.0 * prev_state.hinge + prev_prev_state.hinge
            smooth_joint = smooth_joint + smooth_joint_weight * (hinge_acc ** 2).sum()
    if state.slider.numel() > 0 and prev_state.slider.numel() > 0:
        if prev_prev_state is not None and prev_prev_state.slider.numel() > 0:
            slider_acc = state.slider - 2.0 * prev_state.slider + prev_prev_state.slider
            smooth_joint = smooth_joint + smooth_joint_weight * (slider_acc ** 2).sum()
    return smooth_rot, smooth_trans, smooth_joint


def _soft_mask_centroid(mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the differentiable mask centroid and a scalar non-empty indicator."""
    weight = mask.clamp_min(0.0)
    total = weight.sum()
    height, width = int(weight.shape[0]), int(weight.shape[1])
    xs = torch.arange(width, device=weight.device, dtype=weight.dtype).view(1, width).expand(height, width)
    ys = torch.arange(height, device=weight.device, dtype=weight.dtype).view(height, 1).expand(height, width)
    safe_total = total.clamp_min(1e-8)
    cx = (weight * xs).sum() / safe_total
    cy = (weight * ys).sum() / safe_total
    return torch.stack([cx, cy], dim=0), (total > 1e-8).to(dtype=weight.dtype)


def _silhouette_mask_loss(
    self,
    pred_mask: torch.Tensor,
    gt_mask: torch.Tensor,
    frame_inputs: dict[str, object],
    *,
    loss_type: str,
    loss_name: str,
) -> torch.Tensor:
    """Compute a silhouette loss between a rendered alpha mask and a target mask."""
    gt_mask = gt_mask.float()
    if gt_mask.ndim == 3:
        gt_mask = gt_mask[..., 0]
    if gt_mask.shape != pred_mask.shape:
        gt_mask = F.interpolate(
            gt_mask.unsqueeze(0).unsqueeze(0).float(),
            size=(int(pred_mask.shape[0]), int(pred_mask.shape[1])),
            mode="nearest",
        )[0, 0]
    visible_region = _human_visible_region(
        self,
        frame_inputs,
        target_shape=(int(pred_mask.shape[0]), int(pred_mask.shape[1])),
        loss_name=loss_name,
    )
    if visible_region is None:
        valid_weight = torch.ones_like(gt_mask, dtype=gt_mask.dtype)
    else:
        valid_weight = visible_region.to(device=gt_mask.device, dtype=gt_mask.dtype)
    return silhouette_mask_loss_with_visible_region(
        pred_mask=pred_mask,
        gt_mask=gt_mask,
        valid_weight=valid_weight,
        loss_type=loss_type,
    )


def _silhouette_mask_batch_losses(
    self,
    pred_masks: torch.Tensor,
    frame_inputs: list[dict[str, object]],
    *,
    target_name: str,
    loss_type: str,
    loss_name: str,
) -> torch.Tensor:
    gt_masks: list[torch.Tensor] = []
    valid_weights: list[torch.Tensor] = []
    height, width = int(pred_masks.shape[1]), int(pred_masks.shape[2])
    for item in frame_inputs:
        gt_mask = item[target_name].float()
        if gt_mask.ndim == 3:
            gt_mask = gt_mask[..., 0]
        if gt_mask.shape != (height, width):
            gt_mask = F.interpolate(
                gt_mask.unsqueeze(0).unsqueeze(0),
                size=(height, width),
                mode="nearest",
            )[0, 0]
        visible_region = _human_visible_region(
            self,
            item,
            target_shape=(height, width),
            loss_name=loss_name,
        )
        valid_weight = torch.ones_like(gt_mask) if visible_region is None else visible_region.to(dtype=gt_mask.dtype)
        gt_masks.append(gt_mask)
        valid_weights.append(valid_weight)

    return silhouette_mask_batch_losses_with_visible_region(
        pred_masks=pred_masks,
        gt_masks=torch.stack(gt_masks, dim=0),
        valid_weights=torch.stack(valid_weights, dim=0),
        loss_type=loss_type,
    )


def _mask_center_batch_losses(
    self,
    pred_masks: torch.Tensor,
    frame_inputs: list[dict[str, object]],
) -> torch.Tensor:
    weights = pred_masks.clamp_min(0.0)
    totals = weights.sum(dim=(1, 2))
    height, width = int(weights.shape[1]), int(weights.shape[2])
    xs = torch.arange(width, device=weights.device, dtype=weights.dtype).reshape(1, 1, width)
    ys = torch.arange(height, device=weights.device, dtype=weights.dtype).reshape(1, height, 1)
    centers = torch.stack(
        [
            (weights * xs).sum(dim=(1, 2)) / totals.clamp_min(1.0e-8),
            (weights * ys).sum(dim=(1, 2)) / totals.clamp_min(1.0e-8),
        ],
        dim=1,
    )
    targets = torch.stack([item["target_center"] for item in frame_inputs], dim=0).to(
        device=weights.device,
        dtype=weights.dtype,
    )
    valid = (totals > 1.0e-8).to(dtype=weights.dtype)
    return valid * self.mask_center_normalize * (centers - targets).square().sum(dim=1)


def prepare_hoi_primary_batch_inputs(
    solver,
    *,
    frame_inputs: list[dict[str, object]],
    require_mask: bool,
    require_mask_center: bool = False,
) -> dict[str, object]:
    """Prepare frame supervision tensors reused throughout one HOI phase."""
    reference = frame_inputs[0]
    contact_reference = reference["hand_contact_mask"]
    if contact_reference is None:
        # A contact-disabled RGB run carries no hand-region labels at all.
        # Keep an explicit empty tensor rather than manufacturing labels so the
        # shared batched HOI path can still execute silhouette-only refinement.
        contact_masks = torch.zeros(
            (len(frame_inputs), 0), device=solver.device, dtype=torch.bool
        )
        vertex_indices = torch.empty((0, 0), device=solver.device, dtype=torch.long)
        vertex_valid = torch.empty((0, 0), device=solver.device, dtype=torch.bool)
    else:
        if any(item["hand_contact_mask"] is None for item in frame_inputs):
            raise RuntimeError("HOI contact masks must be present for every frame or absent for every frame")
        contact_masks = torch.stack(
            [item["hand_contact_mask"].reshape(-1) for item in frame_inputs],
            dim=0,
        ).to(device=solver.device, dtype=torch.bool)
        vertex_indices = reference["hand_contact_vertex_indices"].to(
            device=solver.device,
            dtype=torch.long,
        )
        vertex_valid = reference["hand_contact_vertex_valid_mask"].to(
            device=solver.device,
            dtype=torch.bool,
        )

    mask_reference = frame_inputs[0]["mask_gt"]
    if mask_reference is None:
        if require_mask or require_mask_center or any(item["mask_gt"] is not None for item in frame_inputs):
            raise RuntimeError("HOI alignment requires mask_gt for every supervised frame")
        return {
            "contact_masks": contact_masks,
            "contact_active_by_frame": contact_masks.any(dim=1).tolist(),
            "contact_vertex_indices": vertex_indices,
            "contact_vertex_valid": vertex_valid,
            "intrinsics": torch.stack(
                [item["intrinsics"] for item in frame_inputs], dim=0,
            ).to(device=solver.device, dtype=torch.float32),
            "mask_targets": None,
            "mask_valid_weights": None,
            "center_targets": None,
        }
    if mask_reference.ndim == 3:
        mask_reference = mask_reference[..., 0]
    height, width = int(mask_reference.shape[0]), int(mask_reference.shape[1])
    mask_targets: list[torch.Tensor] = []
    mask_valid_weights: list[torch.Tensor] = []
    center_targets: list[torch.Tensor] = []
    for item in frame_inputs:
        if item["mask_gt"] is None:
            raise RuntimeError("HOI alignment requires mask_gt for every frame")
        if item["mask_camera"] is None:
            raise RuntimeError("HOI alignment requires mask_camera for every frame")
        if require_mask_center and item["target_center"] is None:
            raise RuntimeError("HOI alignment requires target_center for every frame")

        gt_mask = item["mask_gt"].to(device=solver.device, dtype=torch.float32)
        if gt_mask.ndim == 3:
            gt_mask = gt_mask[..., 0]
        if gt_mask.shape != (height, width):
            gt_mask = F.interpolate(
                gt_mask.reshape(1, 1, *gt_mask.shape),
                size=(height, width),
                mode="nearest",
            )[0, 0]
        visible_region = _human_visible_region(
            solver,
            item,
            target_shape=(height, width),
            loss_name="mask",
        )
        valid_weight = (
            torch.ones_like(gt_mask)
            if visible_region is None
            else visible_region.to(device=solver.device, dtype=gt_mask.dtype)
        )
        mask_targets.append(gt_mask)
        mask_valid_weights.append(valid_weight)
        if require_mask_center:
            center_targets.append(
                item["target_center"].to(device=solver.device, dtype=torch.float32)
            )

    return {
        "contact_masks": contact_masks,
        "contact_active_by_frame": contact_masks.any(dim=1).tolist(),
        "contact_vertex_indices": vertex_indices,
        "contact_vertex_valid": vertex_valid,
        "intrinsics": torch.stack(
            [item["intrinsics"] for item in frame_inputs],
            dim=0,
        ).to(device=solver.device, dtype=torch.float32),
        "mask_targets": torch.stack(mask_targets, dim=0),
        "mask_valid_weights": torch.stack(mask_valid_weights, dim=0),
        "center_targets": (
            torch.stack(center_targets, dim=0) if require_mask_center else None
        ),
    }


def _mask_center_losses_from_targets(
    solver,
    pred_masks: torch.Tensor,
    targets: torch.Tensor,
) -> torch.Tensor:
    """Compute mask-center residuals against prepared targets."""
    weights = pred_masks.clamp_min(0.0)
    totals = weights.sum(dim=(1, 2))
    height, width = int(weights.shape[1]), int(weights.shape[2])
    xs = torch.arange(width, device=weights.device, dtype=weights.dtype).reshape(1, 1, width)
    ys = torch.arange(height, device=weights.device, dtype=weights.dtype).reshape(1, height, 1)
    centers = torch.stack(
        [
            (weights * xs).sum(dim=(1, 2)) / totals.clamp_min(1.0e-8),
            (weights * ys).sum(dim=(1, 2)) / totals.clamp_min(1.0e-8),
        ],
        dim=1,
    )
    valid = (totals > 1.0e-8).to(dtype=weights.dtype)
    return valid * solver.mask_center_normalize * (centers - targets).square().sum(dim=1)


def _mask_loss(
    self,
    verts_cam: Optional[torch.Tensor],
    frame_inputs: dict[str, object],
    *,
    loss_cfg,
    pred_mask: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute object silhouette and mask-center losses at mask-render resolution."""
    if pred_mask is None:
        pred_mask = self._render_masks_batch(
            verts_cam_batch=verts_cam.unsqueeze(0),
            cameras=[frame_inputs["mask_camera"]],
        )[0]

    mask_loss = self._zero()
    if loss_cfg.mask.value > 0.0 and frame_inputs["mask_gt"] is not None:
        mask_loss = _silhouette_mask_loss(
            self,
            pred_mask,
            frame_inputs["mask_gt"],
            frame_inputs,
            loss_type=loss_cfg.mask.type,
            loss_name="mask",
        )

    center_loss = self._zero()
    if loss_cfg.mask.center > 0.0 and frame_inputs["target_center"] is not None:
        pred_center, center_valid = _soft_mask_centroid(pred_mask)
        # The center residual is in pixels and scaled by 2/(H+W) in the loader.
        center_loss = (
            center_valid
            * self.mask_center_normalize
            * ((pred_center - frame_inputs["target_center"]) ** 2).sum()
        )
    return mask_loss, center_loss


def _part_mask_loss(
    self,
    verts_cam: Optional[torch.Tensor],
    frame_inputs: dict[str, object],
    *,
    loss_cfg,
    pred_part_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute active-part silhouette loss at the mask-render resolution."""
    if loss_cfg.part_mask.value <= 0.0 or frame_inputs["part_mask_gt"] is None:
        return self._zero()
    if pred_part_mask is None:
        pred_part_mask = self._render_part_masks_batch(
            verts_cam_batch=verts_cam.unsqueeze(0),
            cameras=[frame_inputs["mask_camera"]],
        )[0]
    return _silhouette_mask_loss(
        self,
        pred_part_mask,
        frame_inputs["part_mask_gt"],
        frame_inputs,
        loss_type=loss_cfg.part_mask.type,
        loss_name="part_mask",
    )


def _state_joint_map(self, state: "ObjectState") -> dict[str, torch.Tensor]:
    """Return link-name keyed physical joint values for the articulated renderer."""
    hinge_vals = state.hinge.reshape(-1)
    slider_vals = state.slider.reshape(-1)
    hinge_idx = 0
    slider_idx = 0
    joint_states: dict[str, torch.Tensor] = {}
    for info in self.joint_infos:
        joint_type = str(info["joint_type"])
        link_name = str(info["link_name"])
        if joint_type == "hinge":
            if hinge_idx < int(hinge_vals.numel()):
                joint_states[link_name] = hinge_vals[hinge_idx]
            hinge_idx += 1
        elif joint_type == "slider":
            if slider_idx < int(slider_vals.numel()):
                joint_states[link_name] = slider_vals[slider_idx]
            slider_idx += 1
    return joint_states


def _render_rgb_mask_from_state(
    self,
    *,
    state: "ObjectState",
    frame_inputs: dict[str, object],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Render textured object RGB and alpha for one solver state in camera space."""
    if self.renderer is None or self.renderer._renderer is None:
        raise RuntimeError("RGB optimization loss requires a CUDA articulated renderer")
    camera = frame_inputs["mask_camera"]
    if camera is None:
        raise RuntimeError("RGB optimization loss requires frame_inputs['mask_camera']")

    rotation_world = axis_angle_to_matrix(
        self._rotation_axis_angle_from_internal(state.rotation).reshape(1, 3)
    )[0]
    translation_world = self._effective_translation(state).reshape(3)
    world_to_camera = self.world_to_camera_transform.to(device=self.device, dtype=torch.float32)
    rotation_cam = world_to_camera[:3, :3] @ rotation_world
    translation_cam = world_to_camera[:3, :3] @ translation_world + world_to_camera[:3, 3]

    primitives = self.renderer.compose_primitives(
        joint_states=_state_joint_map(self, state),
        scale=self._actual_scale_tensor(state),
        rotation=rotation_cam,
        translation=translation_cam,
    )
    old_background = self.renderer._renderer.background_color
    self.renderer._renderer.background_color = torch.zeros_like(old_background)
    try:
        render_out = self.renderer._renderer.render(primitives=primitives, camera=camera)
    finally:
        self.renderer._renderer.background_color = old_background
    return render_out.rgb.float().clamp(0.0, 1.0), render_out.mask.float().clamp(0.0, 1.0)


def _rgb_loss(
    self,
    state: "ObjectState",
    frame_inputs: dict[str, object],
    *,
    loss_cfg,
    pred_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compare rendered object appearance to the observed RGB inside configured object pixels."""
    frame_rgb = frame_inputs["frame_rgb"]
    if frame_rgb is None:
        return self._zero()
    pred_rgb, rgb_mask = _render_rgb_mask_from_state(
        self,
        state=state,
        frame_inputs=frame_inputs,
    )
    if pred_mask is None:
        pred_mask = rgb_mask
    obs_rgb = frame_rgb.to(device=self.device, dtype=torch.float32)
    if bool((obs_rgb.max() > 1.5).item()):
        obs_rgb = obs_rgb / 255.0
    if obs_rgb.shape[:2] != pred_rgb.shape[:2]:
        obs_rgb = F.interpolate(
            obs_rgb.permute(2, 0, 1).unsqueeze(0),
            size=pred_rgb.shape[:2],
            mode="bilinear",
            align_corners=False,
        )[0].permute(1, 2, 0)

    gt_mask = frame_inputs["mask_gt"]
    if gt_mask is None:
        return self._zero()
    if gt_mask.ndim == 3:
        gt_mask = gt_mask[..., 0]
    if gt_mask.shape != pred_mask.shape:
        gt_mask = F.interpolate(
            gt_mask.unsqueeze(0).unsqueeze(0).float(),
            size=pred_mask.shape,
            mode="nearest",
        )[0, 0]

    gt_fg = gt_mask > 0.5
    pred_fg = pred_mask > 0.5
    visible_region = _human_visible_region(
        self,
        frame_inputs,
        target_shape=(int(pred_mask.shape[0]), int(pred_mask.shape[1])),
        loss_name="rgb",
    )
    if visible_region is not None:
        gt_fg = gt_fg & visible_region
        pred_fg = pred_fg & visible_region

    region = str(loss_cfg.rgb_region).strip().lower()
    if region == "intersection":
        eval_mask = gt_fg & pred_fg
    elif region == "union":
        eval_mask = gt_fg | pred_fg
    elif region == "gt":
        eval_mask = gt_fg
    elif region == "pred":
        eval_mask = pred_fg
    else:
        raise ValueError(f"Unsupported optimization.loss.rgb_region: {region!r}")
    if not bool(eval_mask.any().item()):
        return self._zero()
    per_pixel = torch.abs(pred_rgb - obs_rgb).mean(dim=-1)
    return per_pixel[eval_mask].mean()


def _frame_has_active_hand_contact(frame_inputs: dict[str, object]) -> bool:
    hand_contact_mask = frame_inputs["hand_contact_mask"]
    if hand_contact_mask is None or hand_contact_mask.numel() == 0:
        return False
    return bool(hand_contact_mask.reshape(-1).any().item())


def _frame_has_grasp_supervision(
    self,
    frame_inputs: dict[str, object],
    *,
    has_active_contact: bool,
    loss_cfg,
) -> bool:
    if not has_enabled_grasp_weights(loss_cfg.grasp) or not has_active_contact:
        return False
    if self.hoifhli_grasp_assets is None:
        raise RuntimeError("HOI-FHLI-style grasp loss is enabled but grasp assets were not loaded")
    if frame_inputs["human_vertices_world"] is None or frame_inputs["human_vertices_world"].numel() == 0:
        raise RuntimeError("HOI-FHLI-style grasp loss requires human_vertices_world for active contact frames")
    if frame_inputs["contact_label_names"] is None:
        raise RuntimeError("HOI-FHLI-style grasp loss requires contact_label_names for active contact frames")
    return True


def has_frame_supervision(
    self,
    frame_inputs: dict[str, object],
    *,
    stage_cfg,
) -> bool:
    """Return whether any enabled loss has usable supervision for one frame."""
    loss_cfg = stage_cfg.loss
    has_renderer = self.renderer is not None and self.renderer._renderer is not None
    can_render_mask = has_renderer and frame_inputs["mask_camera"] is not None
    has_active_contact = _frame_has_active_hand_contact(frame_inputs)
    has_grasp = _frame_has_grasp_supervision(
        self,
        frame_inputs,
        has_active_contact=has_active_contact,
        loss_cfg=loss_cfg,
    )
    has_object_upright = loss_cfg.object_upright > 0.0 and self.object_up_dir is not None
    if has_object_upright:
        _object_upright_target_up(self, loss_cfg=loss_cfg)
    return any(
        (
            loss_cfg.track_2d > 0.0
            and frame_inputs["vertex_indices"] is not None
            and frame_inputs["target_2d"] is not None
            and frame_inputs["visibility"] is not None
            and int(frame_inputs["visibility"].sum().item()) >= 3,
            loss_cfg.depth > 0.0
            and has_renderer
            and frame_inputs["metric_depth_map"] is not None
            and frame_inputs["metric_depth_map"].numel() > 0
            and frame_inputs["mask_camera"] is not None
            and frame_inputs["mask_gt"] is not None,
            (loss_cfg.contact > 0.0 or loss_cfg.contact_region_topk > 0.0)
            and frame_inputs["hand_contact_vertices_cam"] is not None
            and frame_inputs["hand_contact_vertices_cam"].numel() > 0
            and has_active_contact,
            has_grasp,
            loss_cfg.penetration > 0.0
            and (
                (frame_inputs["hand_points_cam"] is not None and frame_inputs["hand_points_cam"].numel() > 0)
                or (frame_inputs["human_vertices_cam"] is not None and frame_inputs["human_vertices_cam"].numel() > 0)
            ),
            loss_cfg.hfacing > 0.0
            and self.object_front_dir is not None
            and self.object_up_dir is not None
            and frame_inputs["human_front_dir_world"] is not None
            and frame_inputs["human_up_dir_world"] is not None,
            has_object_upright,
            self.object_floor_supported
            and not self.use_support_plane_translation
            and loss_cfg.support_plane > 0.0
            and self.support_plane_normal is not None
            and self.support_plane_offset is not None,
            can_render_mask
            and (
                (loss_cfg.mask.value > 0.0 and frame_inputs["mask_gt"] is not None)
                or (loss_cfg.mask.center > 0.0 and frame_inputs["target_center"] is not None)
            ),
            loss_cfg.part_mask.value > 0.0 and can_render_mask and frame_inputs["part_mask_gt"] is not None,
            bool(stage_cfg.solver.use_rgb_optim_loss)
            and loss_cfg.rgb > 0.0
            and has_renderer
            and frame_inputs["frame_rgb"] is not None
            and frame_inputs["mask_camera"] is not None
            and frame_inputs["mask_gt"] is not None,
        )
    )


def _weighted_grasp_losses(
    self,
    *,
    frame_inputs: dict[str, object],
    object_surface_points_world: torch.Tensor,
    object_surface_normals_world: torch.Tensor,
    loss_cfg,
) -> LossTerms:
    raw_terms = compute_hoifhli_grasp_energy_smplx(
        assets=self.hoifhli_grasp_assets,
        frame_inputs=frame_inputs,
        object_surface_points_world=object_surface_points_world,
        object_surface_normals_world=object_surface_normals_world,
        contact_points_per_label=int(self.optimization_cfg.grasp.contact_points_per_label),
        prior_wrist_anchor_weight=self.optimization_cfg.grasp.prior_wrist_anchor_weight,
    )
    terms: LossTerms = {}
    for name, weight, raw_name in (
        ("grasp_dis", loss_cfg.grasp.dis, "dis"),
        ("grasp_fc", loss_cfg.grasp.fc, "fc"),
        ("grasp_pen", loss_cfg.grasp.pen, "pen"),
        ("grasp_prior", loss_cfg.grasp.prior, "prior"),
        ("grasp_spen", loss_cfg.grasp.spen, "spen"),
    ):
        if weight > 0.0:
            terms[name] = weight * raw_terms[raw_name]
    return terms


def compute_joint_search_candidate_losses(
    solver,
    *,
    verts_cam_batch: torch.Tensor,
    frame_inputs: dict[str, object],
    pred_masks: torch.Tensor | None,
    pred_part_masks: torch.Tensor | None,
    stage_cfg,
) -> torch.Tensor:
    """Compute the joint-search objective for every candidate."""
    loss_cfg = stage_cfg.loss
    batch_size = int(verts_cam_batch.shape[0])
    losses = torch.zeros(batch_size, dtype=verts_cam_batch.dtype, device=verts_cam_batch.device)
    shared_inputs = [frame_inputs]

    if loss_cfg.mask.value > 0.0 and pred_masks is not None and frame_inputs["mask_gt"] is not None:
        losses = losses + loss_cfg.mask.value * _silhouette_mask_batch_losses(
            solver,
            pred_masks,
            shared_inputs,
            target_name="mask_gt",
            loss_type=loss_cfg.mask.type,
            loss_name="mask",
        )
    if loss_cfg.mask.center > 0.0 and pred_masks is not None and frame_inputs["target_center"] is not None:
        losses = losses + loss_cfg.mask.center * _mask_center_batch_losses(
            solver,
            pred_masks,
            shared_inputs,
        )
    if loss_cfg.part_mask.value > 0.0 and pred_part_masks is not None and frame_inputs["part_mask_gt"] is not None:
        losses = losses + loss_cfg.part_mask.value * _silhouette_mask_batch_losses(
            solver,
            pred_part_masks,
            shared_inputs,
            target_name="part_mask_gt",
            loss_type=loss_cfg.part_mask.type,
            loss_name="part_mask",
        )
    if loss_cfg.depth > 0.0:
        losses = losses + loss_cfg.depth * _depth_batch_losses(
            solver,
            verts_cam_batch,
            frame_inputs,
            loss_cfg=loss_cfg,
        )
    if (
        loss_cfg.contact > 0.0
        and frame_inputs["hand_contact_vertices_cam"] is not None
        and _frame_has_active_hand_contact(frame_inputs)
    ):
        object_points = solver.contact_object_surface_points_cam_batch(verts_cam_batch)
        contact_vertices = frame_inputs["hand_contact_vertices_cam"].unsqueeze(0).expand(batch_size, -1, -1, -1)
        contact_masks = frame_inputs["hand_contact_mask"].reshape(1, -1).expand(batch_size, -1)
        valid_masks = frame_inputs["hand_contact_vertex_valid_mask"].unsqueeze(0).expand(batch_size, -1, -1)
        losses = losses + loss_cfg.contact * _contact_batch_losses(
            object_points,
            contact_vertices,
            contact_masks,
            valid_masks,
        )
    return losses


def compute_hoi_primary_batch_losses(
    solver,
    *,
    frame_indices: list[int],
    batch_inputs: dict[str, object],
    pred_masks: torch.Tensor | None,
    object_vertices_world: torch.Tensor,
    object_points_cam: torch.Tensor | None,
    object_surface_points_world: torch.Tensor | None,
    object_surface_normals_world: torch.Tensor | None,
    human_batch: dict[str, object],
    grasp_batch_inputs: dict[str, torch.Tensor] | None,
    grasp_human_geometry: dict[str, torch.Tensor] | None,
    stage_cfg,
    mask_center_weight: float,
) -> tuple[LossTerms, dict[str, torch.Tensor]]:
    """Batch the mask, contact, and grasp terms used by HOI alignment."""
    loss_cfg = stage_cfg.loss
    frame_index = torch.as_tensor(
        frame_indices,
        dtype=torch.long,
        device=human_batch["vertices_world"].device,
    )
    contact_masks = batch_inputs["contact_masks"].index_select(0, frame_index)
    contact_active = contact_masks.any(dim=1)
    values: LossTerms = {}
    active: dict[str, torch.Tensor] = {}

    if (
        solver.object_floor_supported
        and not solver.use_support_plane_translation
        and loss_cfg.support_plane > 0.0
        and solver.support_plane_normal is not None
        and solver.support_plane_offset is not None
    ):
        support_losses = loss_cfg.support_plane * _support_plane_batch_losses(
            solver,
            object_vertices_world,
        )
        values["support_plane"] = support_losses
        active["support_plane"] = torch.ones_like(support_losses, dtype=torch.bool)

    if loss_cfg.mask.value > 0.0:
        mask_losses = silhouette_mask_batch_losses_with_visible_region(
            pred_masks=pred_masks,
            gt_masks=batch_inputs["mask_targets"].index_select(0, frame_index).to(
                device=pred_masks.device,
                dtype=pred_masks.dtype,
            ),
            valid_weights=batch_inputs["mask_valid_weights"].index_select(0, frame_index).to(
                device=pred_masks.device,
                dtype=pred_masks.dtype,
            ),
            loss_type=loss_cfg.mask.type,
        )
        values["mask"] = loss_cfg.mask.value * mask_losses
        active["mask"] = torch.ones_like(mask_losses, dtype=torch.bool)

    if mask_center_weight > 0.0:
        center_losses = _mask_center_losses_from_targets(
            solver,
            pred_masks,
            batch_inputs["center_targets"].index_select(0, frame_index).to(
                device=pred_masks.device,
                dtype=pred_masks.dtype,
            ),
        )
        values["mask_center"] = mask_center_weight * center_losses
        active["mask_center"] = torch.ones_like(center_losses, dtype=torch.bool)

    contact_vertices = None
    if loss_cfg.contact > 0.0 or loss_cfg.contact_region_topk > 0.0:
        contact_vertices = solver.hand_contact_vertices_cam_from_human(
            human_vertices_world=human_batch["vertices_world"],
            hand_contact_vertex_indices=batch_inputs["contact_vertex_indices"],
            hand_contact_vertex_valid_mask=batch_inputs["contact_vertex_valid"],
        )

    if loss_cfg.contact > 0.0:
        valid_masks = batch_inputs["contact_vertex_valid"].unsqueeze(0).expand(
            len(frame_indices),
            -1,
            -1,
        )
        contact_losses = loss_cfg.contact * _contact_batch_losses(
            object_points_cam,
            contact_vertices,
            contact_masks,
            valid_masks,
        )
        values["contact"] = torch.where(
            contact_active,
            contact_losses,
            torch.zeros_like(contact_losses),
        )
        active["contact"] = contact_active

    if loss_cfg.contact_region_topk > 0.0:
        topk_losses = []
        for local_idx in range(len(frame_indices)):
            topk_losses.append(
                _contact_region_topk_loss(
                    solver,
                    object_points_cam[local_idx],
                    {
                        "hand_contact_vertices_cam": contact_vertices[local_idx],
                        "hand_contact_mask": contact_masks[local_idx],
                        "hand_contact_vertex_valid_mask": batch_inputs["contact_vertex_valid"],
                        "intrinsics": batch_inputs["intrinsics"][frame_index[local_idx]],
                    },
                )
            )
        topk_values = loss_cfg.contact_region_topk * torch.stack(topk_losses)
        values["contact_region_topk"] = torch.where(
            contact_active,
            topk_values,
            torch.zeros_like(topk_values),
        )
        active["contact_region_topk"] = contact_active

    if has_enabled_grasp_weights(loss_cfg.grasp):
        if solver.hoifhli_grasp_assets is None:
            raise RuntimeError("HOI-FHLI-style grasp loss is enabled but grasp assets were not loaded")
        if grasp_batch_inputs is None:
            raise RuntimeError("HOI grasp batch inputs were not prepared")
        if grasp_human_geometry is None:
            raise RuntimeError("HOI grasp human geometry was not computed")
        raw_terms = compute_hoifhli_grasp_energy_batch(
            frame_indices=frame_index,
            batch_inputs=grasp_batch_inputs,
            human_geometry=grasp_human_geometry,
            object_surface_points_world=object_surface_points_world,
            object_surface_normals_world=object_surface_normals_world,
            contact_points_per_label=int(solver.optimization_cfg.grasp.contact_points_per_label),
        )
        for name, weight, raw_name in (
            ("grasp_dis", loss_cfg.grasp.dis, "dis"),
            ("grasp_fc", loss_cfg.grasp.fc, "fc"),
            ("grasp_pen", loss_cfg.grasp.pen, "pen"),
            ("grasp_prior", loss_cfg.grasp.prior, "prior"),
            ("grasp_spen", loss_cfg.grasp.spen, "spen"),
        ):
            if weight > 0.0:
                weighted = weight * raw_terms[raw_name]
                values[name] = torch.where(
                    contact_active,
                    weighted,
                    torch.zeros_like(weighted),
                )
                active[name] = contact_active

    return values, active


def compute_hoi_state_regularizer_batch_losses(
    solver,
    *,
    eval_state: ObjectState,
    frame_indices: list[int],
    frame_active: torch.Tensor,
    stage_cfg,
) -> tuple[LossTerms, dict[str, torch.Tensor]]:
    """Evaluate object limit and smoothness terms for a sampled frame batch."""
    loss_cfg = stage_cfg.loss
    frame_index = torch.as_tensor(
        frame_indices,
        dtype=torch.long,
        device=eval_state.rotation.device,
    )
    state = eval_state.select(frame_index)
    frame_active = frame_active.to(device=state.rotation.device, dtype=torch.bool)
    values: LossTerms = {}
    active: dict[str, torch.Tensor] = {}

    if loss_cfg.limit > 0.0:
        limit = state.rotation.sum(dim=1) * 0.0
        hinge_index = 0
        slider_index = 0
        for joint_idx, info in enumerate(solver.joint_infos):
            bounds = solver.joint_limits[joint_idx]
            if info["joint_type"] == "hinge":
                if bounds is not None:
                    lo, hi = bounds
                    joint_value = state.hinge[:, hinge_index]
                    limit = limit + F.relu(lo - joint_value).square()
                    limit = limit + F.relu(joint_value - hi).square()
                hinge_index += 1
            elif info["joint_type"] == "slider":
                if bounds is not None:
                    lo, hi = bounds
                    joint_value = state.slider[:, slider_index]
                    limit = limit + F.relu(lo - joint_value).square()
                    limit = limit + F.relu(joint_value - hi).square()
                slider_index += 1
        values["limit"] = torch.where(
            frame_active,
            loss_cfg.limit * limit,
            torch.zeros_like(limit),
        )
        active["limit"] = frame_active

    previous_index = (frame_index - 1).clamp_min(0)
    previous_state = eval_state.select(previous_index)
    has_previous = frame_index > 0
    if loss_cfg.smooth.rot > 0.0:
        smooth_rot = loss_cfg.smooth.rot * (
            state.rotation - previous_state.rotation
        ).square().sum(dim=1)
        smooth_rot = torch.where(has_previous, smooth_rot, torch.zeros_like(smooth_rot))
        values["smooth_rot"] = torch.where(
            frame_active,
            smooth_rot,
            torch.zeros_like(smooth_rot),
        )
        active["smooth_rot"] = frame_active
    if loss_cfg.smooth.trans > 0.0:
        translation = solver._effective_translation(state).reshape(len(frame_indices), 3)
        previous_translation = solver._effective_translation(previous_state).reshape(
            len(frame_indices),
            3,
        )
        smooth_trans = loss_cfg.smooth.trans * (
            translation - previous_translation
        ).square().sum(dim=1)
        smooth_trans = torch.where(has_previous, smooth_trans, torch.zeros_like(smooth_trans))
        values["smooth_trans"] = torch.where(
            frame_active,
            smooth_trans,
            torch.zeros_like(smooth_trans),
        )
        active["smooth_trans"] = frame_active
    if loss_cfg.smooth.joint > 0.0:
        previous_previous_index = (frame_index - 2).clamp_min(0)
        previous_previous_state = eval_state.select(previous_previous_index)
        smooth_joint = state.rotation.sum(dim=1) * 0.0
        if state.hinge.numel() > 0:
            hinge_acceleration = (
                state.hinge
                - 2.0 * previous_state.hinge
                + previous_previous_state.hinge
            )
            smooth_joint = smooth_joint + loss_cfg.smooth.joint * hinge_acceleration.square().sum(dim=1)
        if state.slider.numel() > 0:
            slider_acceleration = (
                state.slider
                - 2.0 * previous_state.slider
                + previous_previous_state.slider
            )
            smooth_joint = smooth_joint + loss_cfg.smooth.joint * slider_acceleration.square().sum(dim=1)
        smooth_joint = torch.where(frame_index > 1, smooth_joint, torch.zeros_like(smooth_joint))
        values["smooth_joint"] = torch.where(
            frame_active,
            smooth_joint,
            torch.zeros_like(smooth_joint),
        )
        active["smooth_joint"] = frame_active

    return values, active


def _add_object_regularizers(
    self,
    losses: LossTerms,
    *,
    state: ObjectState,
    frame_inputs: dict[str, object],
    verts_world: Optional[torch.Tensor],
    loss_cfg,
) -> Optional[torch.Tensor]:
    if (
        loss_cfg.hfacing > 0.0
        and self.object_front_dir is not None
        and self.object_up_dir is not None
        and frame_inputs["human_front_dir_world"] is not None
        and frame_inputs["human_up_dir_world"] is not None
    ):
        losses["hfacing"] = loss_cfg.hfacing * _hfacing_loss(self, state, frame_inputs)

    if loss_cfg.object_upright > 0.0 and self.object_up_dir is not None:
        _object_upright_target_up(self, loss_cfg=loss_cfg)
        losses["object_upright"] = loss_cfg.object_upright * _object_upright_loss(
            self,
            state,
            loss_cfg=loss_cfg,
        )
    if (
        self.object_floor_supported
        and not self.use_support_plane_translation
        and loss_cfg.support_plane > 0.0
        and self.support_plane_normal is not None
        and self.support_plane_offset is not None
    ):
        if verts_world is None:
            verts_world = self._verts_world_from_state(state)
        losses["support_plane"] = loss_cfg.support_plane * _support_plane_loss(self, verts_world)
    return verts_world


def _add_state_regularizers(
    self,
    losses: LossTerms,
    *,
    state: ObjectState,
    prev_state: Optional[ObjectState],
    prev_prev_state: Optional[ObjectState],
    loss_cfg,
    smooth_joint_weight: float,
) -> None:
    if loss_cfg.limit > 0.0:
        losses["limit"] = loss_cfg.limit * joint_limit_penalty(
            state.hinge,
            state.slider,
            self.joint_infos,
            self.joint_limits,
        )

    smooth_rot_loss, smooth_trans_loss, smooth_joint_loss = _smoothness_losses(
        self,
        state,
        prev_state,
        prev_prev_state,
        loss_cfg=loss_cfg,
        smooth_joint_weight=smooth_joint_weight,
    )
    if loss_cfg.smooth.rot > 0.0:
        losses["smooth_rot"] = smooth_rot_loss
    if loss_cfg.smooth.trans > 0.0:
        losses["smooth_trans"] = smooth_trans_loss
    if smooth_joint_weight > 0.0:
        losses["smooth_joint"] = smooth_joint_loss


def compute_frame_losses(
    solver,
    *,
    state: ObjectState,
    prev_state: Optional[ObjectState],
    prev_prev_state: Optional[ObjectState],
    frame_inputs: dict[str, object],
    predictions: dict[str, object],
    stage_cfg,
    mask_center_weight: float,
    smooth_joint_weight: float,
    human_batch: dict[str, object] | None = None,
    human_local_idx: int | None = None,
    primary_terms: LossTerms | None = None,
) -> LossTerms:
    """Evaluate active weighted loss terms for one frame."""
    loss_cfg = stage_cfg.loss
    needs_dynamic_human = (
        primary_terms is None
        or loss_cfg.contact_region_topk > 0.0
        or loss_cfg.penetration > 0.0
    )
    if human_batch is not None and needs_dynamic_human:
        if human_local_idx is None:
            raise RuntimeError("compute_frame_losses requires human_local_idx with human_batch")
        human_vertices_world = human_batch["vertices_world"][human_local_idx]
        hand_contact_vertices_cam = None
        if frame_inputs["hand_contact_vertex_indices"] is not None:
            hand_contact_vertices_cam = solver.hand_contact_vertices_cam_from_human(
                human_vertices_world=human_vertices_world.unsqueeze(0),
                hand_contact_vertex_indices=frame_inputs["hand_contact_vertex_indices"],
                hand_contact_vertex_valid_mask=frame_inputs["hand_contact_vertex_valid_mask"],
            )[0]
        frame_inputs = {
            **frame_inputs,
            "human_vertices_world": human_vertices_world,
            "human_joints_world": human_batch["joints_world"][human_local_idx],
            "human_vertices_cam": solver._transform_world_to_camera_points(human_vertices_world),
            "left_hand_pose": human_batch["params"]["left_hand_pose"][human_local_idx],
            "right_hand_pose": human_batch["params"]["right_hand_pose"][human_local_idx],
            "hand_contact_vertices_cam": hand_contact_vertices_cam,
        }

    verts_cam = predictions["verts_cam"] if "verts_cam" in predictions else None
    verts_world = predictions["verts_world"] if "verts_world" in predictions else None
    pred_mask = predictions["pred_mask"] if "pred_mask" in predictions else None
    pred_part_mask = predictions["pred_part_mask"] if "pred_part_mask" in predictions else None
    object_points_cam = predictions["object_points_cam"] if "object_points_cam" in predictions else None
    object_surface_points_world = (
        predictions["object_surface_points_world"] if "object_surface_points_world" in predictions else None
    )
    object_surface_normals_world = (
        predictions["object_surface_normals_world"] if "object_surface_normals_world" in predictions else None
    )
    precomputed_penetration_loss = (
        predictions["penetration_loss"] if "penetration_loss" in predictions else None
    )
    track_batch_size = predictions["track_batch_size"] if "track_batch_size" in predictions else None
    contact_batch_size = predictions["contact_batch_size"] if "contact_batch_size" in predictions else None
    anchor_terms = predictions["anchor_terms"] if "anchor_terms" in predictions else None

    terms: LossTerms = {} if primary_terms is None else dict(primary_terms)
    has_renderer = solver.renderer is not None and solver.renderer._renderer is not None
    can_render_mask = has_renderer and frame_inputs["mask_camera"] is not None
    has_active_contact = _frame_has_active_hand_contact(frame_inputs)

    if (
        loss_cfg.track_2d > 0.0
        and frame_inputs["vertex_indices"] is not None
        and frame_inputs["target_2d"] is not None
        and frame_inputs["visibility"] is not None
        and int(frame_inputs["visibility"].sum().item()) >= 3
    ):
        if verts_cam is None:
            verts_cam = solver._verts_cam_from_state(state)
        terms["track_2d"] = loss_cfg.track_2d * _tracking_loss(
            solver,
            verts_cam,
            frame_inputs,
            batch_size=track_batch_size,
            loss_cfg=loss_cfg,
        )

    if (
        loss_cfg.depth > 0.0
        and has_renderer
        and frame_inputs["metric_depth_map"] is not None
        and frame_inputs["metric_depth_map"].numel() > 0
        and frame_inputs["mask_camera"] is not None
        and frame_inputs["mask_gt"] is not None
    ):
        depth_state = _depth_state_for_grad_scope(state, loss_cfg.depth_grad_scope)
        if depth_state is state:
            if verts_cam is None:
                verts_cam = solver._verts_cam_from_state(state)
            depth_verts_cam = verts_cam
        else:
            depth_verts_cam = solver._verts_cam_from_state(depth_state)
        terms["depth"] = loss_cfg.depth * _depth_loss(solver, depth_verts_cam, frame_inputs, loss_cfg=loss_cfg)

    if primary_terms is None and (
        loss_cfg.contact > 0.0
        and frame_inputs["hand_contact_vertices_cam"] is not None
        and frame_inputs["hand_contact_vertices_cam"].numel() > 0
        and has_active_contact
    ):
        if verts_cam is None:
            verts_cam = solver._verts_cam_from_state(state)
        if object_points_cam is None:
            object_points_cam = solver.contact_object_surface_points_cam(verts_cam)
        terms["contact"] = loss_cfg.contact * _contact_loss(
            solver,
            object_points_cam,
            frame_inputs,
            batch_size=contact_batch_size,
        )

    if (
        loss_cfg.contact_region_topk > 0.0
        and frame_inputs["hand_contact_vertices_cam"] is not None
        and frame_inputs["hand_contact_vertices_cam"].numel() > 0
        and has_active_contact
    ):
        if verts_cam is None:
            verts_cam = solver._verts_cam_from_state(state)
        if object_points_cam is None:
            object_points_cam = solver.contact_object_surface_points_cam(verts_cam)
        terms["contact_region_topk"] = loss_cfg.contact_region_topk * _contact_region_topk_loss(
            solver,
            object_points_cam,
            frame_inputs,
        )

    if primary_terms is None and _frame_has_grasp_supervision(
        solver,
        frame_inputs,
        has_active_contact=has_active_contact,
        loss_cfg=loss_cfg,
    ):
        if verts_world is None:
            verts_world = solver._verts_world_from_state(state)
        if object_surface_points_world is None or object_surface_normals_world is None:
            object_surface_points_world, object_surface_normals_world = solver.contact_object_surface_points_normals_world(
                verts_world
            )
        terms.update(
            _weighted_grasp_losses(
                solver,
                frame_inputs=frame_inputs,
                object_surface_points_world=object_surface_points_world,
                object_surface_normals_world=object_surface_normals_world,
                loss_cfg=loss_cfg,
            )
        )

    if (
        loss_cfg.penetration > 0.0
        and (
            (frame_inputs["hand_points_cam"] is not None and frame_inputs["hand_points_cam"].numel() > 0)
            or (frame_inputs["human_vertices_cam"] is not None and frame_inputs["human_vertices_cam"].numel() > 0)
        )
    ):
        if precomputed_penetration_loss is None:
            if verts_cam is None:
                verts_cam = solver._verts_cam_from_state(state)
            terms["penetration"] = loss_cfg.penetration * _penetration_loss(
                solver,
                state,
                frame_inputs,
                verts_cam=verts_cam,
            )
        else:
            terms["penetration"] = loss_cfg.penetration * precomputed_penetration_loss

    verts_world = _add_object_regularizers(
        solver,
        terms,
        state=state,
        frame_inputs=frame_inputs,
        verts_world=verts_world,
        loss_cfg=loss_cfg,
    )

    if primary_terms is None and (
        (pred_mask is not None or can_render_mask)
        and (
            (loss_cfg.mask.value > 0.0 and frame_inputs["mask_gt"] is not None)
            or (mask_center_weight > 0.0 and frame_inputs["target_center"] is not None)
        )
    ):
        if pred_mask is None and verts_cam is None:
            verts_cam = solver._verts_cam_from_state(state)
        mask_loss, center_loss = _mask_loss(
            solver,
            verts_cam,
            frame_inputs,
            loss_cfg=loss_cfg,
            pred_mask=pred_mask,
        )
        if loss_cfg.mask.value > 0.0:
            terms["mask"] = loss_cfg.mask.value * mask_loss
        if mask_center_weight > 0.0:
            terms["mask_center"] = mask_center_weight * center_loss

    if loss_cfg.part_mask.value > 0.0 and (pred_part_mask is not None or can_render_mask) and frame_inputs["part_mask_gt"] is not None:
        if pred_part_mask is None and verts_cam is None:
            verts_cam = solver._verts_cam_from_state(state)
        terms["part_mask"] = loss_cfg.part_mask.value * _part_mask_loss(
            solver,
            verts_cam,
            frame_inputs,
            loss_cfg=loss_cfg,
            pred_part_mask=pred_part_mask,
        )

    if (
        bool(stage_cfg.solver.use_rgb_optim_loss)
        and loss_cfg.rgb > 0.0
        and has_renderer
        and frame_inputs["frame_rgb"] is not None
        and frame_inputs["mask_camera"] is not None
        and frame_inputs["mask_gt"] is not None
    ):
        terms["rgb"] = loss_cfg.rgb * _rgb_loss(
            solver,
            state,
            frame_inputs,
            loss_cfg=loss_cfg,
            pred_mask=pred_mask,
        )

    if not terms and anchor_terms is None:
        return {}

    _add_state_regularizers(
        solver,
        terms,
        state=state,
        prev_state=prev_state,
        prev_prev_state=prev_prev_state,
        loss_cfg=loss_cfg,
        smooth_joint_weight=smooth_joint_weight,
    )

    if anchor_terms is not None:
        terms.update(anchor_terms)
    return terms
