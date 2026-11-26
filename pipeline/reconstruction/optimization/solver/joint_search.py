"""Joint refinement helpers shared by optimization runners."""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import torch
from omegaconf import DictConfig

from pipeline.reconstruction.optimization.solver.state import ObjectState
from pipeline.reconstruction.optimization.solver.fit import ArticulatedSolver
from pipeline.reconstruction.optimization.solver.losses import compute_joint_search_candidate_losses
from pipeline.reconstruction.optimization.tracks.active_track import (
    compute_track3d_surface_candidate_losses,
)


def _validate_joint_search_losses(joint_search_cfg: DictConfig) -> None:
    """Reject losses that are not part of the joint-search winner objective."""
    loss_cfg = joint_search_cfg.loss
    supported = {
        "mask": float(loss_cfg.mask.value),
        "mask_center": float(loss_cfg.mask.center),
        "part_mask": float(loss_cfg.part_mask.value),
        "depth": float(loss_cfg.depth),
        "contact": float(loss_cfg.contact),
    }
    negative = [name for name, value in supported.items() if value < 0.0]
    if negative:
        raise RuntimeError(f"joint_search loss weights must be non-negative: {sorted(negative)}")
    if not any(value > 0.0 for value in supported.values()):
        raise RuntimeError(
            "joint_search requires a positive mask, mask_center, part_mask, depth, or contact weight"
        )
    unsupported = {
        "limit": float(loss_cfg.limit),
        "smooth.rot": float(loss_cfg.smooth.rot),
        "smooth.trans": float(loss_cfg.smooth.trans),
        "smooth.joint": float(loss_cfg.smooth.joint),
        "track_2d": float(loss_cfg.track_2d),
        "active_part_track_2d": float(loss_cfg.active_part_track_2d.value),
        "rgb": float(loss_cfg.rgb),
        "contact_region_topk": float(loss_cfg.contact_region_topk),
        "human_keypoint2d": float(loss_cfg.human_keypoint2d),
        "grasp.dis": float(loss_cfg.grasp.dis),
        "grasp.fc": float(loss_cfg.grasp.fc),
        "grasp.pen": float(loss_cfg.grasp.pen),
        "grasp.prior": float(loss_cfg.grasp.prior),
        "grasp.spen": float(loss_cfg.grasp.spen),
        "object_local_contact_region": float(loss_cfg.object_local_contact_region),
        "object_local_contact_temporal.velocity": float(loss_cfg.object_local_contact_temporal.velocity),
        "object_local_contact_temporal.acceleration": float(loss_cfg.object_local_contact_temporal.acceleration),
        "human_temporal.joint_velocity": float(loss_cfg.human_temporal.joint_velocity),
        "human_temporal.joint_acceleration": float(loss_cfg.human_temporal.joint_acceleration),
        "human_temporal.rotation_velocity": float(loss_cfg.human_temporal.rotation_velocity),
        "human_temporal.rotation_acceleration": float(loss_cfg.human_temporal.rotation_acceleration),
        "human_temporal_excess.body_joint_jerk": float(loss_cfg.human_temporal_excess.body_joint_jerk),
        "human_temporal_excess.hand_joint_jerk": float(loss_cfg.human_temporal_excess.hand_joint_jerk),
        "human_temporal_excess.rotation_jerk": float(loss_cfg.human_temporal_excess.rotation_jerk),
        "support_plane": float(loss_cfg.support_plane),
        "object_upright": float(loss_cfg.object_upright),
        "penetration": float(loss_cfg.penetration),
        "hfacing": float(loss_cfg.hfacing),
    }
    enabled_flags = {
        "active_part_track_2d.enabled": bool(loss_cfg.active_part_track_2d.enabled),
        "no_contact_articulation.enabled": bool(loss_cfg.no_contact_articulation.enabled),
        "anchor.enabled": bool(loss_cfg.anchor.enabled),
    }
    active = [name for name, value in unsupported.items() if value != 0.0]
    active.extend(name for name, enabled in enabled_flags.items() if enabled)
    if active:
        raise RuntimeError(
            "joint_search supports only mask, part_mask, mask_center, depth, contact, and "
            "active_part_track_3d losses; "
            f"disable unsupported terms: {sorted(active)}"
        )


def _require_joint_type(joint_type: str) -> None:
    if joint_type not in {"hinge", "slider"}:
        raise RuntimeError(
            "joint_search joint_type must be 'hinge' or 'slider', "
            f"got {joint_type!r}"
        )


def _joint_values(state: ObjectState, *, joint_type: str) -> torch.Tensor:
    """Return the articulated coordinate tensor selected by ``joint_type``."""
    _require_joint_type(joint_type)
    return state.hinge if joint_type == "hinge" else state.slider


def _with_joint_values(
    state: ObjectState,
    *,
    joint_type: str,
    joint_values: torch.Tensor,
) -> ObjectState:
    """Replace one articulated coordinate tensor without changing the other state."""
    _require_joint_type(joint_type)
    if joint_type == "hinge":
        return state.with_joints(hinge=joint_values, slider=state.slider)
    return state.with_joints(hinge=state.hinge, slider=joint_values)


def specialize_joint_search_config(
    joint_search_cfg: DictConfig,
    *,
    joint_type: str,
) -> DictConfig:
    """Return the common search config with the declared slider objective applied."""
    _require_joint_type(joint_type)
    if joint_type == "hinge":
        return joint_search_cfg

    specialized = deepcopy(joint_search_cfg)
    specialized.loss.mask.type = str(specialized.slider_search.mask_loss_type)
    specialized.loss.active_part_track_3d.value = float(
        specialized.slider_search.track_3d_value
    )
    return specialized


def _joint_limits_for_type(
    solver: ArticulatedSolver,
    *,
    joint_type: str,
) -> list[tuple[float, float] | None]:
    """Return asset limits in the same type-local order as ``ObjectState``."""
    _require_joint_type(joint_type)
    if solver.joint_limits is None:
        raise RuntimeError("Joint search requires asset joint limits")
    limits: list[tuple[float, float] | None] = []
    for joint_info, joint_limit in zip(solver.joint_infos, solver.joint_limits):
        if str(joint_info["joint_type"]) == joint_type:
            limits.append(joint_limit)
    return limits


def _build_joint_search_bounds(
    solver: ArticulatedSolver,
    *,
    joint_type: str,
    joint_indices: list[int],
) -> list[tuple[float, float]]:
    """Return type-local asset bounds."""
    _require_joint_type(joint_type)
    bounds: list[tuple[float, float]] = []
    limits = _joint_limits_for_type(solver, joint_type=joint_type)
    for joint_index in joint_indices:
        limit = limits[joint_index]
        if limit is None:
            raise RuntimeError(
                f"{joint_type} joint {joint_index} has no asset limits; joint_search requires explicit limits"
            )
        bounds.append((float(limit[0]), float(limit[1])))
    return bounds


def _resolve_joint_search_indices(
    joint_indices,
    *,
    num_joints: int,
    joint_type: str,
) -> list[int]:
    """Return type-local dimensions optimized by the common black-box search."""
    _require_joint_type(joint_type)
    if joint_indices is None or len(joint_indices) == 0:
        return list(range(num_joints))
    resolved = sorted({int(joint_idx) for joint_idx in joint_indices})
    for joint_idx in resolved:
        if joint_idx < 0 or joint_idx >= num_joints:
            raise RuntimeError(
                f"optimization.joint_search contains out-of-range {joint_type} index {joint_idx}; "
                f"valid range is [0, {num_joints - 1}]"
            )
    return resolved


def _interpolate_sparse_joint_search(
    refined: np.ndarray,
    *,
    search_frame_indices: list[int],
    search_joint_indices: list[int],
) -> np.ndarray:
    """Interpolate sparse keyframe search results into a dense joint sequence."""
    if not search_frame_indices or not search_joint_indices:
        return refined
    out = np.asarray(refined, dtype=np.float32).copy()
    num_frames = int(out.shape[0])
    keyframes = sorted({0, *search_frame_indices})
    keyframes = sorted({int(frame_idx) for frame_idx in keyframes if 0 <= int(frame_idx) < num_frames})
    xs = np.asarray(keyframes, dtype=np.float32)
    frame_x = np.arange(num_frames, dtype=np.float32)
    for joint_idx in search_joint_indices:
        ys = out[keyframes, joint_idx].astype(np.float32, copy=False)
        out[:, joint_idx] = np.interp(frame_x, xs, ys).astype(np.float32)
    return out


def _build_joint_search_template_state(
    *,
    solver: ArticulatedSolver,
    state: ObjectState,
) -> ObjectState:
    """Keep root pose and scale fixed while per-frame hinge values are searched."""
    rot_raw = state.rotation.detach()
    trans_raw = state.translation.detach()
    scale_raw = state.scale.detach()
    return ObjectState(
        rotation=rot_raw[0] if rot_raw.ndim == 2 else rot_raw,
        translation=trans_raw[0] if trans_raw.ndim == 2 else trans_raw,
        hinge=state.hinge.detach(),
        slider=state.slider.detach(),
        scale=(
            torch.log(scale_raw.clamp_min(1e-6))
            if solver.object_pose_cfg.scale.mode == "log_scale"
            else scale_raw
        ),
    )


def _expand_joint_search_init_values(
    *,
    joint_values: torch.Tensor,
    num_frames: int,
) -> np.ndarray:
    """Expand one type-local initial coordinate tensor to the (T,J) search layout."""
    values = joint_values.detach()
    if values.ndim == 1:
        values = values.unsqueeze(0).expand(num_frames, -1)
    return values.clone().cpu().numpy()


def _evaluate_joint_search_losses(
    *,
    solver: ArticulatedSolver,
    template_state: ObjectState,
    frame_input: dict,
    base_joint_values: np.ndarray,
    search_joint_indices: list[int],
    joint_values: np.ndarray,
    joint_type: str,
    joint_search_cfg: DictConfig,
    active_tracks: dict | None,
    frame_idx: int,
) -> np.ndarray:
    """Evaluate one joint type's candidates while preserving candidate order."""
    _require_joint_type(joint_type)
    candidate_values = np.asarray(joint_values, dtype=np.float32)
    if candidate_values.ndim == 1:
        candidate_values = candidate_values.reshape(-1, 1)
    num_candidates = int(candidate_values.shape[0])
    full_joint_values = np.repeat(
        np.asarray(base_joint_values, dtype=np.float32).reshape(1, -1),
        num_candidates,
        axis=0,
    )
    full_joint_values[:, np.asarray(search_joint_indices, dtype=np.int64)] = candidate_values

    frame_state = template_state.at(frame_idx)
    candidate_template = ObjectState(
        rotation=template_state.rotation,
        translation=template_state.translation,
        hinge=frame_state.hinge,
        slider=frame_state.slider,
        scale=template_state.scale,
    )
    candidate_state = _with_joint_values(
        candidate_template,
        joint_type=joint_type,
        joint_values=torch.as_tensor(full_joint_values, dtype=torch.float32, device=solver.device),
    )
    loss_cfg = joint_search_cfg.loss
    render_chunk_size = int(joint_search_cfg.solver.render_chunk_size)
    candidate_losses: list[torch.Tensor] = []

    with torch.no_grad():
        for start in range(0, num_candidates, render_chunk_size):
            end = min(start + render_chunk_size, num_candidates)
            chunk_indices = list(range(start, end))
            chunk_state = candidate_state.select(chunk_indices)
            verts_cam_batch = solver._verts_cam_batch_from_state(chunk_state)

            pred_masks = None
            if (
                solver.renderer is not None
                and solver.renderer._renderer is not None
                and frame_input["mask_camera"] is not None
                and (
                    (loss_cfg.mask.value > 0.0 and frame_input["mask_gt"] is not None)
                    or (loss_cfg.mask.center > 0.0 and frame_input["target_center"] is not None)
                )
            ):
                pred_masks = solver._render_masks_batch(
                    verts_cam_batch=verts_cam_batch,
                    cameras=[frame_input["mask_camera"]] * len(chunk_indices),
                )

            pred_part_masks = None
            if (
                solver.renderer is not None
                and solver.renderer._renderer is not None
                and frame_input["mask_camera"] is not None
                and loss_cfg.part_mask.value > 0.0
                and frame_input["part_mask_gt"] is not None
            ):
                pred_part_masks = solver._render_part_masks_batch(
                    verts_cam_batch=verts_cam_batch,
                    cameras=[frame_input["mask_camera"]] * len(chunk_indices),
                )

            losses = compute_joint_search_candidate_losses(
                solver,
                verts_cam_batch=verts_cam_batch,
                frame_inputs=frame_input,
                pred_masks=pred_masks,
                pred_part_masks=pred_part_masks,
                stage_cfg=joint_search_cfg,
            )
            if "track_3d" in (active_tracks or {}):
                losses = losses + compute_track3d_surface_candidate_losses(
                    solver=solver,
                    data=active_tracks["track_3d"],
                    candidate_state=chunk_state,
                    frame_idx=int(frame_idx),
                    device=solver.device,
                )
            candidate_losses.append(losses)

    return torch.cat(candidate_losses).detach().cpu().numpy().astype(np.float64, copy=False)


def _joint_grid_candidates(
    *,
    current: float,
    lower: float,
    upper: float,
    samples: int,
) -> np.ndarray:
    samples = int(samples)
    if samples < 3:
        raise RuntimeError(f"joint_search.search.grid_samples must be at least 3, got {samples}")
    values = np.linspace(float(lower), float(upper), samples, dtype=np.float64)
    values = np.concatenate([values, np.asarray([float(current)], dtype=np.float64)])
    values = np.unique(np.round(values, decimals=10))
    values.sort()
    return values.astype(np.float32, copy=False)


def _optimize_joint_sequence_with_grid_dp(
    *,
    solver: ArticulatedSolver,
    frame_data: list,
    refined: np.ndarray,
    template_state: ObjectState,
    search_frame_indices: list[int],
    search_joint_indices: list[int],
    joint_type: str,
    bounds: list[tuple[float, float]],
    joint_search_cfg: DictConfig,
    active_tracks: dict | None,
) -> tuple[np.ndarray, int, int]:
    """Solve a one-dimensional type-local trajectory with grid unaries and smoothing."""
    _require_joint_type(joint_type)
    if len(search_joint_indices) != 1:
        raise RuntimeError(
            "joint-search optimizer=grid_dp currently supports exactly one active joint of one type; "
            f"joint_type={joint_type} count={len(search_joint_indices)}"
        )
    if len(bounds) != 1:
        raise RuntimeError(f"joint grid_dp bounds dim mismatch: {len(bounds)}")

    joint_idx = int(search_joint_indices[0])
    candidates = _joint_grid_candidates(
        current=float(refined[search_frame_indices[0], joint_idx]),
        lower=float(bounds[0][0]),
        upper=float(bounds[0][1]),
        samples=int(joint_search_cfg.search.grid_samples),
    )
    num_keyframes = len(search_frame_indices)
    num_candidates = int(candidates.shape[0])
    unary = np.zeros((num_keyframes, num_candidates), dtype=np.float64)
    evals = 0

    for key_idx, frame_idx in enumerate(search_frame_indices):
        contact_mask = frame_data[frame_idx]["hand_contact_mask"]
        has_contact = (
            joint_search_cfg.loss.contact > 0.0
            and contact_mask is not None
            and contact_mask.numel() > 0
            and bool(contact_mask.reshape(-1).any().item())
        )
        has_observation = (
            frame_data[frame_idx]["mask_gt"] is not None
            or frame_data[frame_idx]["target_center"] is not None
            or has_contact
        )
        if not has_observation:
            continue

        unary[key_idx] = _evaluate_joint_search_losses(
            solver=solver,
            template_state=template_state,
            frame_input=frame_data[frame_idx],
            base_joint_values=refined[frame_idx],
            search_joint_indices=search_joint_indices,
            joint_values=candidates.reshape(-1, 1),
            joint_type=joint_type,
            joint_search_cfg=joint_search_cfg,
            active_tracks=active_tracks,
            frame_idx=frame_idx,
        )
        evals += num_candidates

        if (key_idx + 1) % 10 == 0 or key_idx + 1 == num_keyframes:
            print(
                f"[Optimization][ObjectPoseRecon][JointSearch] grid_dp unary "
                f"{key_idx + 1:03d}/{num_keyframes:03d} "
                f"evals={evals}"
            )

    temporal_weight = float(joint_search_cfg.w_temporal)
    pairwise = temporal_weight * (candidates[:, None] - candidates[None, :]) ** 2
    costs = unary[0].copy()
    backptr = np.zeros((num_keyframes, num_candidates), dtype=np.int64)
    for key_idx in range(1, num_keyframes):
        transition_costs = costs[:, None] + pairwise
        prev_choice = np.argmin(transition_costs, axis=0)
        costs = unary[key_idx] + transition_costs[prev_choice, np.arange(num_candidates)]
        backptr[key_idx] = prev_choice

    chosen = np.zeros(num_keyframes, dtype=np.int64)
    chosen[-1] = int(np.argmin(costs))
    for key_idx in range(num_keyframes - 1, 0, -1):
        chosen[key_idx - 1] = backptr[key_idx, chosen[key_idx]]

    out = refined.copy()
    for key_idx, frame_idx in enumerate(search_frame_indices):
        out[frame_idx, joint_idx] = float(candidates[chosen[key_idx]])

    improved = int(np.sum(np.abs(out[search_frame_indices, joint_idx] - refined[search_frame_indices, joint_idx]) > 1e-6))
    return out, improved, evals


def run_joint_search(
    *,
    solver: ArticulatedSolver,
    state: ObjectState,
    sequence: dict,
    joint_search_cfg: DictConfig,
    joint_type: str,
    search_joint_indices: list[int] | None,
    search_frame_indices: list[int],
    active_tracks: dict | None = None,
) -> torch.Tensor:
    """Search one type-local joint trajectory with grid unaries and Viterbi smoothing."""
    _require_joint_type(joint_type)
    _validate_joint_search_losses(joint_search_cfg)
    frame_data = sequence["frames"]
    num_frames = len(frame_data)
    template_state = _build_joint_search_template_state(solver=solver, state=state)
    initial_joint_values = _joint_values(state, joint_type=joint_type)
    refined = _expand_joint_search_init_values(
        joint_values=initial_joint_values,
        num_frames=num_frames,
    )
    deduped_search_frames: list[int] = []
    seen_search_frames: set[int] = set()
    for raw_frame_idx in search_frame_indices:
        frame_idx = int(raw_frame_idx)
        if frame_idx < 0 or frame_idx >= num_frames:
            raise RuntimeError(
                f"optimization.joint_search search frame {frame_idx} is out of range "
                f"for sequence length {num_frames}"
            )
        if frame_idx in seen_search_frames:
            continue
        seen_search_frames.add(frame_idx)
        deduped_search_frames.append(frame_idx)
    search_frame_indices = sorted(deduped_search_frames)
    if not search_frame_indices:
        raise RuntimeError("optimization.joint_search resolved no search frames")
    search_joint_indices = _resolve_joint_search_indices(
        search_joint_indices,
        num_joints=int(refined.shape[1]),
        joint_type=joint_type,
    )
    all_bounds = _build_joint_search_bounds(
        solver,
        joint_type=joint_type,
        joint_indices=search_joint_indices,
    )
    bounds = all_bounds
    # Grid-DP has a one-dimensional state space. For assets whose reviewed
    # active part maps to multiple joints of the same type (for example a
    # double-door cabinet), optimize each joint conditionally while preserving
    # the latest trajectories of the others.
    improved_frames = 0
    total_evals = 0
    for position, (joint_idx, joint_bounds) in enumerate(zip(search_joint_indices, bounds), start=1):
        if len(search_joint_indices) > 1:
            print(
                "[Optimization][ObjectPoseRecon][JointSearch] "
                f"conditional grid_dp joint_index={joint_idx} "
                f"({position}/{len(search_joint_indices)})"
            )
        refined, joint_improved_frames, joint_total_evals = _optimize_joint_sequence_with_grid_dp(
            solver=solver,
            frame_data=frame_data,
            refined=refined,
            template_state=template_state,
            search_frame_indices=search_frame_indices,
            search_joint_indices=[joint_idx],
            joint_type=joint_type,
            bounds=[joint_bounds],
            joint_search_cfg=joint_search_cfg,
            active_tracks=active_tracks,
        )
        improved_frames += joint_improved_frames
        total_evals += joint_total_evals
    print(
        "[Optimization][ObjectPoseRecon][JointSearch] Done: "
        f"joint_type={joint_type} optimizer=grid_dp, "
        f"{improved_frames}/{len(search_frame_indices) * len(search_joint_indices)} conditional searches changed, "
        f"total_evals={total_evals}"
    )
    if bool(joint_search_cfg.interpolate_unsearched):
        refined = _interpolate_sparse_joint_search(
            refined,
            search_frame_indices=search_frame_indices,
            search_joint_indices=search_joint_indices,
        )
    return torch.tensor(refined, dtype=torch.float32, device=solver.device)
