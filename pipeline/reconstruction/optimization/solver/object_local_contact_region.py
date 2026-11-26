"""Object-local contact region losses and anchors for HOI alignment."""

from __future__ import annotations

import math
from pathlib import Path

import torch
from pytorch3d.transforms import axis_angle_to_matrix

from pipeline.reconstruction.optimization.results import (
    load_human_refine_state,
    load_optimization_resume,
)
from pipeline.reconstruction.optimization.solver.losses import LossTerms, robust_vector_norm_mean
from pipeline.reconstruction.optimization.solver.state import HumanState, ObjectState


GLOBAL_CONTACT_REGION_ANCHOR_LABEL = -1


def _human_contact_vertices_world(
    *,
    human_vertices_world: torch.Tensor,
    frame_inputs: dict[str, object],
) -> torch.Tensor:
    """Gather dynamic SMPL-X hand-contact vertices in world coordinates."""
    if frame_inputs["hand_contact_vertex_indices"] is None:
        raise RuntimeError("object_local_contact_region loss requires hand_contact_vertex_indices")
    if frame_inputs["hand_contact_vertex_valid_mask"] is None:
        raise RuntimeError("object_local_contact_region loss requires hand_contact_vertex_valid_mask")
    vertex_indices = frame_inputs["hand_contact_vertex_indices"].to(device=human_vertices_world.device, dtype=torch.long)
    valid_mask = frame_inputs["hand_contact_vertex_valid_mask"].to(device=human_vertices_world.device, dtype=torch.bool)
    if vertex_indices.shape != valid_mask.shape:
        raise RuntimeError(
            "hand_contact_vertex_indices and hand_contact_vertex_valid_mask shape mismatch: "
            f"{tuple(vertex_indices.shape)} vs {tuple(valid_mask.shape)}"
        )
    safe_indices = torch.where(valid_mask, vertex_indices, torch.zeros_like(vertex_indices))
    gathered = human_vertices_world.index_select(1, safe_indices.reshape(-1))
    return gathered.reshape(
        int(human_vertices_world.shape[0]),
        int(vertex_indices.shape[0]),
        int(vertex_indices.shape[1]),
        3,
    )


def _select_anchor_indices(indices: torch.Tensor, *, max_count: int) -> torch.Tensor:
    """Keep a deterministic subset of surface sample indices for one contact label."""
    unique = torch.unique(indices.reshape(-1), sorted=True)
    if int(unique.numel()) <= max_count:
        return unique
    pick = torch.linspace(0, int(unique.numel()) - 1, max_count, device=unique.device)
    return unique.index_select(0, pick.round().to(dtype=torch.long))


def _select_frequent_anchor_indices(indices: torch.Tensor, *, max_count: int) -> torch.Tensor:
    """Keep the most repeatedly observed object-local surface samples."""
    unique, counts = torch.unique(indices.reshape(-1), sorted=True, return_counts=True)
    if int(unique.numel()) <= max_count:
        return unique
    tie_break = torch.arange(int(unique.numel()), dtype=torch.float32, device=unique.device) * 1.0e-6
    order = torch.argsort(counts.to(dtype=torch.float32) - tie_break, descending=True)
    return unique.index_select(0, order[:max_count])


def _contiguous_spans(indices: list[int]) -> list[tuple[int, int]]:
    if len(indices) == 0:
        return []
    spans: list[tuple[int, int]] = []
    start = indices[0]
    previous = indices[0]
    for frame_idx in indices[1:]:
        if frame_idx == previous + 1:
            previous = frame_idx
            continue
        spans.append((start, previous))
        start = frame_idx
        previous = frame_idx
    spans.append((start, previous))
    return spans


def _state_time_tensor(tensor: torch.Tensor, *, num_frames: int, name: str) -> torch.Tensor:
    value = torch.as_tensor(tensor, dtype=torch.float32)
    if value.ndim == 0:
        return value.reshape(1, 1).expand(num_frames, 1)
    if value.ndim == 1:
        if int(value.shape[0]) == num_frames:
            return value.reshape(num_frames, 1)
        return value.reshape(1, -1).expand(num_frames, -1)
    if value.ndim == 2:
        if int(value.shape[0]) == num_frames:
            return value
        if int(value.shape[0]) == 1:
            return value.expand(num_frames, -1)
    raise RuntimeError(
        f"ObjectState.{name} must be shared or frame-major over {num_frames} frames, got {tuple(value.shape)}"
    )


def _rotation_sequence_drift_deg(rotation: torch.Tensor, *, start: int) -> torch.Tensor:
    if rotation.numel() == 0:
        return torch.zeros((int(rotation.shape[0]),), dtype=torch.float32, device=rotation.device)
    if int(rotation.shape[1]) == 3:
        rot_mats = axis_angle_to_matrix(rotation)
        rel = rot_mats @ rot_mats[start].transpose(-1, -2).reshape(1, 3, 3)
        trace = rel.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
        angle = torch.acos(torch.clamp((trace - 1.0) * 0.5, -1.0, 1.0))
        return angle * (180.0 / math.pi)
    return torch.linalg.norm(rotation - rotation[start : start + 1], dim=-1) * (180.0 / math.pi)


def _object_stability_drift_metrics(
    *,
    reference_state: ObjectState,
    num_frames: int,
    start: int,
) -> dict[str, torch.Tensor]:
    translation = _state_time_tensor(reference_state.translation, num_frames=num_frames, name="translation")
    rotation = _state_time_tensor(reference_state.rotation, num_frames=num_frames, name="rotation")
    hinge = _state_time_tensor(reference_state.hinge, num_frames=num_frames, name="hinge")
    slider = _state_time_tensor(reference_state.slider, num_frames=num_frames, name="slider")
    translation_drift_cm = torch.linalg.norm(translation - translation[start : start + 1], dim=-1) * 100.0
    rotation_drift_deg = _rotation_sequence_drift_deg(rotation, start=start)
    if int(hinge.shape[1]) == 0:
        hinge_drift_deg = torch.zeros((num_frames,), dtype=torch.float32, device=hinge.device)
    else:
        hinge_drift_deg = (hinge - hinge[start : start + 1]).abs().amax(dim=-1) * (180.0 / math.pi)
    if int(slider.shape[1]) == 0:
        slider_drift_cm = torch.zeros((num_frames,), dtype=torch.float32, device=slider.device)
    else:
        slider_drift_cm = (slider - slider[start : start + 1]).abs().amax(dim=-1) * 100.0
    return {
        "translation_cm": translation_drift_cm,
        "rotation_deg": rotation_drift_deg,
        "hinge_deg": hinge_drift_deg,
        "slider_cm": slider_drift_cm,
    }


def _frame_is_object_stable(
    *,
    drift_metrics: dict[str, torch.Tensor],
    frame_idx: int,
    max_translation_drift_cm: float,
    max_rotation_drift_deg: float,
    max_hinge_drift_deg: float,
    max_slider_drift_cm: float,
) -> tuple[bool, str]:
    if float(drift_metrics["translation_cm"][frame_idx].item()) > max_translation_drift_cm:
        return False, "translation_drift"
    if float(drift_metrics["rotation_deg"][frame_idx].item()) > max_rotation_drift_deg:
        return False, "rotation_drift"
    if float(drift_metrics["hinge_deg"][frame_idx].item()) > max_hinge_drift_deg:
        return False, "hinge_drift"
    if float(drift_metrics["slider_cm"][frame_idx].item()) > max_slider_drift_cm:
        return False, "slider_drift"
    return True, "active_span_end"


def _select_stable_contact_reference_window(
    *,
    region_cfg,
    contact_active: torch.Tensor,
    reference_state: ObjectState,
    num_frames: int,
) -> dict[str, object]:
    """Select the first active-contact interval where the object stays stable."""

    min_frames = int(region_cfg.auto_window_min_frames)
    max_translation_drift_cm = float(region_cfg.auto_window_max_rigid_translation_drift_cm)
    max_rotation_drift_deg = float(region_cfg.auto_window_max_rigid_rotation_drift_deg)
    max_hinge_drift_deg = float(region_cfg.auto_window_max_hinge_drift_deg)
    max_slider_drift_cm = float(region_cfg.auto_window_max_slider_drift_cm)
    active_frames = torch.nonzero(
        contact_active,
        as_tuple=False,
    ).reshape(-1).tolist()
    candidate_spans = [
        span
        for span in _contiguous_spans(active_frames)
        if span[1] - span[0] + 1 >= min_frames
    ]
    if len(candidate_spans) == 0:
        raise RuntimeError(
            "hoi_align.object_local_contact_region contact-reference prepass found no contiguous active-contact "
            f"span with at least {min_frames} frames"
        )

    for span_start, span_end in candidate_spans:
        drift_metrics = _object_stability_drift_metrics(
            reference_state=reference_state,
            num_frames=num_frames,
            start=span_start,
        )
        ref_end = span_start - 1
        end_reason = "active_span_end"
        for frame_idx in range(span_start, span_end + 1):
            stable, reason = _frame_is_object_stable(
                drift_metrics=drift_metrics,
                frame_idx=frame_idx,
                max_translation_drift_cm=max_translation_drift_cm,
                max_rotation_drift_deg=max_rotation_drift_deg,
                max_hinge_drift_deg=max_hinge_drift_deg,
                max_slider_drift_cm=max_slider_drift_cm,
            )
            if not stable:
                end_reason = reason
                break
            ref_end = frame_idx
        if ref_end - span_start + 1 < min_frames:
            continue
        window_idx = torch.arange(
            span_start,
            ref_end + 1,
            dtype=torch.long,
            device=drift_metrics["translation_cm"].device,
        )
        return {
            "start": span_start,
            "end": ref_end,
            "active_span_start": span_start,
            "active_span_end": span_end,
            "end_reason": end_reason,
            "max_translation_drift_cm": float(
                drift_metrics["translation_cm"].index_select(0, window_idx).max().item()
            ),
            "max_rotation_drift_deg": float(
                drift_metrics["rotation_deg"].index_select(0, window_idx).max().item()
            ),
            "max_hinge_drift_deg": float(
                drift_metrics["hinge_deg"].index_select(0, window_idx).max().item()
            ),
            "max_slider_drift_cm": float(
                drift_metrics["slider_cm"].index_select(0, window_idx).max().item()
            ),
        }

    raise RuntimeError(
        "hoi_align.object_local_contact_region contact-reference prepass found active-contact spans, "
        "but none stayed object-stable for the required minimum window length"
    )


def _reference_ranges_by_label(
    *,
    region_cfg,
    contact_masks: torch.Tensor,
    reference_state: ObjectState,
    primary_window: dict[str, object],
    num_frames: int,
) -> dict[int, tuple[int, int]]:
    """Select one stable reference range for every active contact label."""
    reference_start = int(primary_window["start"])
    reference_end = int(primary_window["end"])
    reference_index = torch.as_tensor(
        list(range(reference_start, reference_end + 1)),
        dtype=torch.long,
        device=contact_masks.device,
    )
    active_labels = contact_masks.any(dim=0)
    referenced_labels = contact_masks.index_select(0, reference_index).any(dim=0)
    referenced_by_label = referenced_labels.tolist()

    reference_ranges = {}
    for label_idx in torch.nonzero(active_labels, as_tuple=False).reshape(-1).tolist():
        if referenced_by_label[label_idx]:
            label_window = primary_window
        else:
            label_window = _select_stable_contact_reference_window(
                region_cfg=region_cfg,
                contact_active=contact_masks[:, label_idx],
                reference_state=reference_state,
                num_frames=num_frames,
            )
        reference_ranges[label_idx] = (
            int(label_window["start"]),
            int(label_window["end"]),
        )
    return reference_ranges


def build_object_local_contact_region_anchors(
    *,
    solver,
    sequence: dict,
    reference_state: ObjectState,
    reference_human_state: HumanState,
    reference_human_vertices_world: torch.Tensor | None,
    stage_cfg,
    contact_reference_window: dict[str, object] | None,
) -> tuple[dict[int, dict[str, torch.Tensor]], dict[str, object]]:
    """Bind each active contact label to object contact-surface samples from a reference window."""
    frame_data = sequence["frames"]
    base_smpl_params = sequence["human"]["smpl_params"]
    num_frames = int(sequence["num_frames"])
    region_cfg = stage_cfg.object_local_contact_region
    reference_mode = str(region_cfg.reference_mode).strip().lower()
    frequency_mode = {
        "frequency": True,
        "window": False,
    }[reference_mode]
    anchor_selector = {
        "frequency": _select_frequent_anchor_indices,
        "window": _select_anchor_indices,
    }[reference_mode]
    contact_masks = torch.stack(
        [frame_inputs["hand_contact_mask"].reshape(-1) for frame_inputs in frame_data],
        dim=0,
    ).to(dtype=torch.bool)

    if contact_reference_window is None:
        sequence_contact_active = contact_masks.sum(dim=1) >= int(
            region_cfg.auto_window_min_active_labels
        )
        reference_window = _select_stable_contact_reference_window(
            region_cfg=region_cfg,
            contact_active=sequence_contact_active,
            reference_state=reference_state,
            num_frames=num_frames,
        )
        reference_source = "prepass"
    else:
        reference_window = contact_reference_window
        reference_source = "prepass_reuse"

    reference_ranges = _reference_ranges_by_label(
        region_cfg=region_cfg,
        contact_masks=contact_masks,
        reference_state=reference_state,
        primary_window=reference_window,
        num_frames=num_frames,
    )
    ref_start = int(reference_window["start"])
    ref_end = int(reference_window["end"])
    if ref_start < 0 or ref_end < ref_start or ref_end >= num_frames:
        raise RuntimeError(
            "hoi_align.object_local_contact_region reference window is outside the sequence: "
            f"start={ref_start}, end={ref_end}, num_frames={num_frames}"
        )
    print(
        f"[Optimization] object_local_contact_region reference_{reference_source}="
        f"{ref_start}-{ref_end} active_span={reference_window['active_span_start']}-"
        f"{reference_window['active_span_end']} end_reason={reference_window['end_reason']} "
        f"max_drift=trans{float(reference_window['max_translation_drift_cm']):.3f}cm/"
        f"rot{float(reference_window['max_rotation_drift_deg']):.3f}deg/"
        f"hinge{float(reference_window['max_hinge_drift_deg']):.3f}deg/"
        f"slider{float(reference_window['max_slider_drift_cm']):.3f}cm"
    )
    max_samples = int(region_cfg.max_samples_per_label)
    max_global_samples = int(region_cfg.global_max_samples)
    max_distance_m = float(region_cfg.reference_max_distance_cm) * 0.01
    prune_reference_by_signed_side = bool(region_cfg.reference_signed_side_prune_enabled)
    prune_margin_m = float(region_cfg.reference_signed_side_prune_margin_cm) * 0.01

    ref_frames = sorted(
        {
            frame_idx
            for label_start, label_end in reference_ranges.values()
            for frame_idx in range(int(label_start), int(label_end) + 1)
        }
    )
    ref_state = reference_state.select(ref_frames)
    ref_verts_world = solver._verts_world_batch_from_state(ref_state)
    if reference_human_vertices_world is None:
        human_vertices_world = solver.forward_human_state_batch(
            base_smpl_params=base_smpl_params,
            human_state=reference_human_state,
            frame_indices=ref_frames,
            optimize_human_body=bool(stage_cfg.optimize.human_body),
            optimize_human_arm=bool(stage_cfg.optimize.human_arm),
        )["vertices_world"]
    else:
        ref_index = torch.as_tensor(
            ref_frames,
            dtype=torch.long,
            device=reference_human_vertices_world.device,
        )
        human_vertices_world = reference_human_vertices_world.index_select(0, ref_index)
    label_to_indices: dict[int, list[torch.Tensor]] = {}
    label_to_signed: dict[int, list[torch.Tensor]] = {}
    global_candidate_indices: list[torch.Tensor] = []
    global_signed_values: list[torch.Tensor] = []
    for local_idx, frame_idx in enumerate(ref_frames):
        frame_inputs = frame_data[frame_idx]
        contact_vertices_world = _human_contact_vertices_world(
            human_vertices_world=human_vertices_world[local_idx : local_idx + 1],
            frame_inputs=frame_inputs,
        )[0]
        contact_mask = frame_inputs["hand_contact_mask"].reshape(-1).to(device=solver.device, dtype=torch.bool)
        valid_mask = frame_inputs["hand_contact_vertex_valid_mask"].to(device=solver.device, dtype=torch.bool)
        object_surface_points, object_surface_normals = solver.contact_object_surface_points_normals_world(
            ref_verts_world[local_idx]
        )
        active_labels = torch.nonzero(contact_mask, as_tuple=False).reshape(-1)
        for label_idx_tensor in active_labels:
            label_idx = int(label_idx_tensor.item())
            points = contact_vertices_world[label_idx][valid_mask[label_idx]]
            if int(points.numel()) == 0:
                continue
            nearest_indices_all = _dense_pairwise_nearest_indices(
                points=points,
                targets=object_surface_points,
            )
            nearest_points_all = object_surface_points.index_select(0, nearest_indices_all)
            nearest_distances_all = torch.linalg.norm(points - nearest_points_all, dim=-1)
            if frequency_mode:
                keep = nearest_distances_all <= max_distance_m
                if not bool(keep.any().item()):
                    continue
                nearest_indices = nearest_indices_all[keep]
                points_for_signed = points[keep]
            else:
                nearest_indices = nearest_indices_all
                points_for_signed = points
            if label_idx not in label_to_indices:
                label_to_indices[label_idx] = []
                label_to_signed[label_idx] = []
            label_to_indices[label_idx].append(nearest_indices.detach())
            nearest_points = object_surface_points.index_select(0, nearest_indices)
            nearest_normals = object_surface_normals.index_select(0, nearest_indices)
            signed = ((points_for_signed - nearest_points) * nearest_normals).sum(dim=-1)
            label_to_signed[label_idx].append(signed.detach())
            global_candidate_indices.append(nearest_indices.detach())
            global_signed_values.append(signed.detach())

    if not label_to_indices:
        raise RuntimeError("object_local_contact_region loss found no reference contact anchors")
    global_ref_signed = torch.cat(global_signed_values).median()
    global_ref_sign = torch.where(
        global_ref_signed >= 0.0,
        torch.ones_like(global_ref_signed),
        -torch.ones_like(global_ref_signed),
    )
    global_anchor_indices = _select_anchor_indices(
        torch.cat(global_candidate_indices),
        max_count=max_global_samples,
    )
    anchors = {}
    for label_idx, indices in label_to_indices.items():
        all_indices = torch.cat(indices)
        if prune_reference_by_signed_side:
            signed = torch.cat(label_to_signed[label_idx])
            keep = (signed * global_ref_sign.reshape(())) >= prune_margin_m
            if not bool(keep.any().item()):
                raise RuntimeError(
                    "object_local_contact_region reference signed-side pruning removed all samples for "
                    f"label={label_idx}; try disabling reference_signed_side_prune or lowering the margin"
                )
            all_indices = all_indices[keep]
        selected_indices = anchor_selector(all_indices, max_count=max_samples)
        anchors[label_idx] = {
            "indices": selected_indices,
            "global_ref_sign": global_ref_sign.reshape(()),
        }
    anchors[GLOBAL_CONTACT_REGION_ANCHOR_LABEL] = {
        "indices": global_anchor_indices,
        "global_ref_sign": global_ref_sign.reshape(()),
    }
    label_to_anchor_signed: dict[int, list[torch.Tensor]] = {}
    global_anchor_signed_values = []
    for local_idx, frame_idx in enumerate(ref_frames):
        frame_inputs = frame_data[frame_idx]
        contact_vertices_world = _human_contact_vertices_world(
            human_vertices_world=human_vertices_world[local_idx : local_idx + 1],
            frame_inputs=frame_inputs,
        )[0]
        contact_mask = frame_inputs["hand_contact_mask"].reshape(-1).to(device=solver.device, dtype=torch.bool)
        valid_mask = frame_inputs["hand_contact_vertex_valid_mask"].to(device=solver.device, dtype=torch.bool)
        object_surface_points, object_surface_normals = solver.contact_object_surface_points_normals_world(
            ref_verts_world[local_idx]
        )
        active_labels = torch.nonzero(contact_mask, as_tuple=False).reshape(-1)
        for label_idx_tensor in active_labels:
            label_idx = int(label_idx_tensor.item())
            points = contact_vertices_world[label_idx][valid_mask[label_idx]]
            if int(points.numel()) == 0:
                continue
            global_anchor_indices = anchors[GLOBAL_CONTACT_REGION_ANCHOR_LABEL]["indices"].to(
                device=object_surface_points.device,
                dtype=torch.long,
            )
            global_targets = object_surface_points.index_select(0, global_anchor_indices)
            global_target_normals = object_surface_normals.index_select(0, global_anchor_indices)
            global_nearest_indices = _dense_pairwise_nearest_indices(points=points, targets=global_targets)
            global_nearest_points = global_targets.index_select(0, global_nearest_indices)
            global_nearest_normals = global_target_normals.index_select(0, global_nearest_indices)
            global_signed = ((points - global_nearest_points) * global_nearest_normals).sum(dim=-1)
            global_anchor_signed_values.append(global_signed.detach())
            if label_idx not in anchors:
                continue
            anchor_indices = anchors[label_idx]["indices"].to(device=object_surface_points.device, dtype=torch.long)
            targets = object_surface_points.index_select(0, anchor_indices)
            target_normals = object_surface_normals.index_select(0, anchor_indices)
            nearest_indices = _dense_pairwise_nearest_indices(points=points, targets=targets)
            nearest_points = targets.index_select(0, nearest_indices)
            nearest_normals = target_normals.index_select(0, nearest_indices)
            signed = ((points - nearest_points) * nearest_normals).sum(dim=-1)
            if label_idx not in label_to_anchor_signed:
                label_to_anchor_signed[label_idx] = []
            label_to_anchor_signed[label_idx].append(signed.detach())
    if not global_anchor_signed_values:
        raise RuntimeError("object_local_contact_region global anchor has no reference signed-side samples")
    global_anchor_signed = torch.cat(global_anchor_signed_values).median()
    global_anchor_ref_sign = torch.where(
        global_anchor_signed >= 0.0,
        torch.ones_like(global_anchor_signed),
        -torch.ones_like(global_anchor_signed),
    )
    anchors[GLOBAL_CONTACT_REGION_ANCHOR_LABEL]["anchor_ref_sign"] = global_anchor_ref_sign.reshape(())
    for label_idx, anchor_signed_values in label_to_anchor_signed.items():
        ref_anchor_signed = torch.cat(anchor_signed_values).median()
        anchor_ref_sign = torch.where(
            ref_anchor_signed >= 0.0,
            torch.ones_like(ref_anchor_signed),
            -torch.ones_like(ref_anchor_signed),
        )
        anchors[label_idx]["anchor_ref_sign"] = anchor_ref_sign.reshape(())
    for label_idx, anchor in anchors.items():
        if label_idx == GLOBAL_CONTACT_REGION_ANCHOR_LABEL:
            continue
        anchor["global_ref_sign"] = global_ref_sign.reshape(())
        if "anchor_ref_sign" not in anchor:
            raise RuntimeError(f"object_local_contact_region anchor {label_idx} has no reference anchor-side sign")
    return anchors, reference_window


def prepare_object_local_contact_region(
    *,
    cfg,
    solver,
    sequence: dict,
    initial_state: ObjectState,
    base_state: ObjectState,
    base_human_state: HumanState,
    reference_human_vertices_world: torch.Tensor | None,
    stage_cfg,
    contact_reference_window: dict[str, object] | None,
    stage_name: str,
) -> tuple[dict[int, dict[str, torch.Tensor]], dict[str, object] | None]:
    """Prepare the contact anchors used by one HOI-align stage."""
    if stage_cfg.loss.object_local_contact_region <= 0.0:
        return {}, contact_reference_window

    has_active_contact = any(
        bool(frame_inputs["hand_contact_mask"].any().item())
        for frame_inputs in sequence["frames"]
    )
    if not has_active_contact:
        print(
            f"[Optimization][{stage_name}] object_local_contact_region skipped: "
            "no active hand contact labels"
        )
        return {}, contact_reference_window

    region_cfg = stage_cfg.object_local_contact_region
    num_frames = int(sequence["num_frames"])
    reference_state = base_state
    reference_human_state = base_human_state
    reference_path_text = str(region_cfg.reference_result_path).strip()

    if reference_path_text:
        reference_path = Path(reference_path_text).expanduser().resolve()
        loaded_state, _, _, _ = load_optimization_resume(
            reference_path,
            init_state=initial_state.detach(),
            num_frames=num_frames,
            pose_mode=str(cfg.object.rigid_pose_mode),
            device=solver.device,
            joint_parameterization_cfg=stage_cfg.solver.joint_parameterization,
            joint_infos=solver.joint_infos,
        )
        reference_state = solver._to_internal_state(loaded_state.detach())

        if bool(region_cfg.reference_use_human_refine):
            reference_human_state = load_human_refine_state(
                reference_path,
                num_frames=num_frames,
                root_translation_mode=str(stage_cfg.human_parameterization.root_translation_mode),
                device=solver.device,
            )
        print(
            f"[Optimization][{stage_name}] object_local_contact_region reference_result="
            f"{reference_path} use_human_refine={bool(region_cfg.reference_use_human_refine)}"
        )
    elif bool(region_cfg.reference_use_human_refine):
        raise RuntimeError(
            "hoi_align.object_local_contact_region.reference_use_human_refine=true requires "
            "reference_result_path"
        )

    anchors, resolved_window = build_object_local_contact_region_anchors(
        solver=solver,
        sequence=sequence,
        reference_state=reference_state,
        reference_human_state=reference_human_state,
        reference_human_vertices_world=reference_human_vertices_world,
        stage_cfg=stage_cfg,
        contact_reference_window=contact_reference_window,
    )
    print(
        f"[Optimization][{stage_name}] object_local_contact_region anchors="
        f"{len(anchors)} groups (mode={region_cfg.reference_mode})"
    )
    return anchors, resolved_window


def _normal_tangent_basis(normals: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build a stable local frame whose z-axis follows each object surface normal."""
    normal = torch.nn.functional.normalize(normals, dim=-1, eps=1.0e-8)
    z_ref = torch.tensor([0.0, 0.0, 1.0], dtype=normal.dtype, device=normal.device).expand_as(normal)
    x_ref = torch.tensor([1.0, 0.0, 0.0], dtype=normal.dtype, device=normal.device).expand_as(normal)
    use_x_ref = normal[..., 2].abs() > 0.95
    ref = torch.where(use_x_ref.unsqueeze(-1), x_ref, z_ref)
    tangent_u = torch.nn.functional.normalize(torch.cross(ref, normal, dim=-1), dim=-1, eps=1.0e-8)
    tangent_v = torch.nn.functional.normalize(torch.cross(normal, tangent_u, dim=-1), dim=-1, eps=1.0e-8)
    return tangent_u, tangent_v, normal


def _batched_knn_k1_indices(
    *,
    points: torch.Tensor,
    targets: torch.Tensor,
    lengths_points: torch.Tensor | None = None,
    lengths_targets: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return nearest target indices for batched point sets."""
    if points.ndim != 3 or targets.ndim != 3:
        raise RuntimeError(f"batched KNN expects (B,N,3) and (B,M,3), got {tuple(points.shape)} and {tuple(targets.shape)}")
    if int(points.shape[0]) != int(targets.shape[0]) or int(points.shape[2]) != 3 or int(targets.shape[2]) != 3:
        raise RuntimeError(f"batched KNN shape mismatch: points={tuple(points.shape)}, targets={tuple(targets.shape)}")
    from pytorch3d.ops import knn_points

    knn = knn_points(points, targets, lengths1=lengths_points, lengths2=lengths_targets, K=1, return_nn=False)
    return knn.idx[..., 0]


def _gather_batched_points(values: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """Gather (B,N,3) values with (B,K) indices along the point dimension."""
    if values.ndim != 3 or indices.ndim != 2:
        raise RuntimeError(f"batched gather expects values=(B,N,3), indices=(B,K), got {tuple(values.shape)} and {tuple(indices.shape)}")
    if int(values.shape[0]) != int(indices.shape[0]) or int(values.shape[2]) != 3:
        raise RuntimeError(f"batched gather shape mismatch: values={tuple(values.shape)}, indices={tuple(indices.shape)}")
    return torch.gather(values, 1, indices.unsqueeze(-1).expand(-1, -1, 3))


def _dense_pairwise_nearest_indices(*, points: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Nearest target indices with torch.min tie behavior, used for non-hot reference construction."""
    if points.ndim != 2 or targets.ndim != 2 or int(points.shape[1]) != 3 or int(targets.shape[1]) != 3:
        raise RuntimeError(f"dense nearest expects (N,3) and (M,3), got {tuple(points.shape)} and {tuple(targets.shape)}")
    squared_distances = (points.reshape(-1, 1, 3) - targets.reshape(1, -1, 3)).pow(2).sum(dim=-1)
    return squared_distances.min(dim=1).indices


def _coverage_distance_loss_batched(values: torch.Tensor, *, fraction: float, radius_m: float) -> torch.Tensor:
    """Batched version of _coverage_distance_loss over rows."""
    if values.ndim != 2:
        raise RuntimeError(f"batched coverage expects shape (B,N), got {tuple(values.shape)}")
    if radius_m < 0.0:
        raise RuntimeError(f"object_local_contact_region coverage radius must be non-negative, got {radius_m}")
    if fraction <= 0.0 or fraction > 1.0:
        raise RuntimeError(f"object_local_contact_region.coverage_topk_fraction must be in (0, 1], got {fraction}")
    residual = values if radius_m == 0.0 else torch.relu(values - radius_m)
    count = max(int(math.ceil(int(values.shape[1]) * fraction)), 1)
    count = min(count, int(values.shape[1]))
    return torch.topk(residual, k=count, dim=1, largest=True).values.mean(dim=1)


def _masked_topk_mean(
    values: torch.Tensor,
    valid: torch.Tensor,
    *,
    fraction: float,
) -> torch.Tensor:
    """Return a fixed-shape top-k mean over valid values in each row."""
    valid_count = valid.sum(dim=1)
    selected_count = torch.ceil(valid_count.to(dtype=values.dtype) * fraction).clamp_min(1.0)
    selected_count = torch.minimum(selected_count, valid_count.to(dtype=values.dtype))
    sorted_values = torch.sort(
        torch.where(valid, values, torch.full_like(values, -torch.inf)),
        dim=1,
        descending=True,
    ).values
    selected = torch.arange(
        int(values.shape[1]),
        device=values.device,
        dtype=values.dtype,
    ).reshape(1, -1) < selected_count.reshape(-1, 1)
    return torch.where(selected, sorted_values, torch.zeros_like(sorted_values)).sum(dim=1) / (
        selected_count.clamp_min(1.0)
    )


def prepare_object_local_contact_region_batch_inputs(
    *,
    solver,
    sequence: dict,
    anchors: dict[int, dict[str, torch.Tensor]],
    stage_cfg,
) -> dict[str, torch.Tensor]:
    """Prepare fixed label and anchor tensors for spatial contact-region loss."""
    frame_data = sequence["frames"]
    contact_masks = torch.stack(
        [item["hand_contact_mask"].reshape(-1) for item in frame_data],
        dim=0,
    ).to(device=solver.device, dtype=torch.bool)
    vertex_indices = frame_data[0]["hand_contact_vertex_indices"].to(
        device=solver.device,
        dtype=torch.long,
    )
    vertex_valid = frame_data[0]["hand_contact_vertex_valid_mask"].to(
        device=solver.device,
        dtype=torch.bool,
    )
    point_order = torch.argsort(
        vertex_valid.to(dtype=torch.int64),
        dim=1,
        descending=True,
        stable=True,
    )
    vertex_indices = torch.gather(vertex_indices, 1, point_order)
    vertex_valid = torch.gather(vertex_valid, 1, point_order)
    safe_vertex_indices = torch.where(
        vertex_valid,
        vertex_indices,
        torch.zeros_like(vertex_indices),
    )

    region_cfg = stage_cfg.object_local_contact_region
    label_count = int(contact_masks.shape[1])
    active_labels = contact_masks.any(dim=0).tolist()
    anchor_counts = [
        int(anchors[label_idx]["indices"].numel())
        for label_idx in range(label_count)
        if active_labels[label_idx]
    ]
    if not anchor_counts:
        raise RuntimeError("object_local_contact_region loss found no active label anchors")
    max_anchor_count = max(anchor_counts)
    anchor_indices = torch.zeros(
        (label_count, max_anchor_count),
        dtype=torch.long,
        device=solver.device,
    )
    anchor_valid = torch.zeros_like(anchor_indices, dtype=torch.bool)
    anchor_present = torch.zeros(label_count, dtype=torch.bool, device=solver.device)
    anchor_ref_sign = torch.zeros(label_count, dtype=torch.float32, device=solver.device)
    global_ref_sign = torch.zeros(label_count, dtype=torch.float32, device=solver.device)
    for label_idx in range(label_count):
        if not active_labels[label_idx]:
            continue
        indices = anchors[label_idx]["indices"].to(device=solver.device, dtype=torch.long)
        count = int(indices.numel())
        if count == 0:
            raise RuntimeError(
                f"object_local_contact_region loss has empty reference anchor for active contact label {label_idx}"
            )
        anchor_indices[label_idx, :count] = indices
        anchor_valid[label_idx, :count] = True
        anchor_present[label_idx] = True
        anchor_ref_sign[label_idx] = anchors[label_idx]["anchor_ref_sign"].to(
            device=solver.device,
            dtype=torch.float32,
        )
        global_ref_sign[label_idx] = anchors[label_idx]["global_ref_sign"].to(
            device=solver.device,
            dtype=torch.float32,
        )

    global_anchor_indices = torch.empty(0, dtype=torch.long, device=solver.device)
    if (
        region_cfg.global_region_distance_weight > 0.0
        or region_cfg.global_region_coverage_weight > 0.0
        or region_cfg.global_region_signed_side_weight > 0.0
    ):
        global_anchor = anchors[GLOBAL_CONTACT_REGION_ANCHOR_LABEL]
        global_anchor_indices = global_anchor["indices"].to(
            device=solver.device,
            dtype=torch.long,
        )
        global_anchor_ref_sign = global_anchor["anchor_ref_sign"].to(
            device=solver.device,
            dtype=torch.float32,
        )
    else:
        global_anchor_ref_sign = torch.zeros((), dtype=torch.float32, device=solver.device)

    surface_indices = torch.arange(
        int(solver.contact_surface_face_vidx.shape[0]),
        dtype=torch.long,
        device=solver.device,
    )
    return {
        "contact_masks": contact_masks,
        "safe_vertex_indices": safe_vertex_indices,
        "vertex_valid": vertex_valid,
        "anchor_indices": anchor_indices,
        "anchor_valid": anchor_valid,
        "anchor_present": anchor_present,
        "anchor_ref_sign": anchor_ref_sign,
        "global_ref_sign": global_ref_sign,
        "global_anchor_indices": global_anchor_indices,
        "global_anchor_ref_sign": global_anchor_ref_sign,
        "surface_indices": surface_indices,
    }


def object_local_contact_region_batch_losses(
    *,
    solver,
    verts_world_batch: torch.Tensor,
    human_vertices_world_batch: torch.Tensor,
    frame_indices: list[int],
    batch_inputs: dict[str, torch.Tensor],
    stage_cfg,
) -> torch.Tensor:
    """Compute per-frame object-local contact-region losses."""
    region_cfg = stage_cfg.object_local_contact_region
    frame_index = torch.as_tensor(
        frame_indices,
        dtype=torch.long,
        device=solver.device,
    )
    contact_masks = batch_inputs["contact_masks"].index_select(0, frame_index)
    vertex_valid = batch_inputs["vertex_valid"]
    safe_vertex_indices = batch_inputs["safe_vertex_indices"]
    batch_size = int(frame_index.shape[0])
    label_count, point_count = (
        int(safe_vertex_indices.shape[0]),
        int(safe_vertex_indices.shape[1]),
    )
    contact_vertices = human_vertices_world_batch.index_select(
        1,
        safe_vertex_indices.reshape(-1),
    ).reshape(batch_size, label_count, point_count, 3)
    surface_points, surface_normals = _contact_surface_points_normals_world_subset(
        solver=solver,
        verts_world=verts_world_batch,
        sample_indices=batch_inputs["surface_indices"],
    )

    anchor_indices = batch_inputs["anchor_indices"]
    anchor_valid = batch_inputs["anchor_valid"]
    anchor_present = batch_inputs["anchor_present"]
    anchor_count = int(anchor_indices.shape[1])
    targets = surface_points.index_select(1, anchor_indices.reshape(-1)).reshape(
        batch_size,
        label_count,
        anchor_count,
        3,
    )
    target_normals = surface_normals.index_select(1, anchor_indices.reshape(-1)).reshape(
        batch_size,
        label_count,
        anchor_count,
        3,
    )
    flat_points = contact_vertices.reshape(batch_size * label_count, point_count, 3)
    flat_targets = targets.reshape(batch_size * label_count, anchor_count, 3)
    target_lengths = anchor_valid.sum(dim=1).clamp_min(1).reshape(1, label_count).expand(
        batch_size,
        -1,
    ).reshape(-1)
    nearest_indices = _batched_knn_k1_indices(
        points=flat_points,
        targets=flat_targets,
        lengths_targets=target_lengths,
    )
    nearest_points = _gather_batched_points(
        flat_targets,
        nearest_indices,
    ).reshape(batch_size, label_count, point_count, 3)
    nearest_normals = _gather_batched_points(
        target_normals.reshape(batch_size * label_count, anchor_count, 3),
        nearest_indices,
    ).reshape(batch_size, label_count, point_count, 3)

    point_active = (
        contact_masks.unsqueeze(-1)
        & anchor_present.reshape(1, label_count, 1)
        & vertex_valid.reshape(1, label_count, point_count)
    )
    point_weight = point_active.to(dtype=verts_world_batch.dtype)
    distances = torch.linalg.vector_norm(contact_vertices - nearest_points, dim=-1)
    distance_sum = (distances * point_weight).sum(dim=(1, 2))
    distance_count = point_weight.sum(dim=(1, 2))
    has_distance = distance_count > 0.0
    losses = torch.where(
        has_distance,
        distance_sum / distance_count.clamp_min(1.0),
        torch.zeros_like(distance_sum),
    )

    if region_cfg.coverage_weight > 0.0:
        point_lengths = vertex_valid.sum(dim=1).clamp_min(1).reshape(
            1,
            label_count,
        ).expand(batch_size, -1).reshape(-1)
        target_to_point_indices = _batched_knn_k1_indices(
            points=flat_targets,
            targets=flat_points,
            lengths_points=target_lengths,
            lengths_targets=point_lengths,
        )
        nearest_contact_points = _gather_batched_points(
            flat_points,
            target_to_point_indices,
        )
        coverage_distances = torch.linalg.vector_norm(
            flat_targets - nearest_contact_points,
            dim=-1,
        )
        coverage_residual = torch.relu(
            coverage_distances - float(region_cfg.coverage_radius_cm) * 0.01
        )
        coverage_valid = anchor_valid.reshape(1, label_count, anchor_count).expand(
            batch_size,
            -1,
            -1,
        ).reshape(batch_size * label_count, anchor_count)
        coverage = _masked_topk_mean(
            coverage_residual,
            coverage_valid,
            fraction=float(region_cfg.coverage_topk_fraction),
        ).reshape(batch_size, label_count)
        label_active = contact_masks & anchor_present.reshape(1, label_count)
        label_weight = label_active.to(dtype=coverage.dtype)
        losses = losses + float(region_cfg.coverage_weight) * (
            coverage * label_weight
        ).sum(dim=1) / label_weight.sum(dim=1).clamp_min(1.0)

    if region_cfg.signed_side_weight > 0.0:
        signed = ((contact_vertices - nearest_points) * nearest_normals).sum(dim=-1)
        side = torch.relu(
            -batch_inputs["anchor_ref_sign"].reshape(1, label_count, 1) * signed
            - float(region_cfg.signed_side_margin_cm) * 0.01
        )
        losses = losses + float(region_cfg.signed_side_weight) * (
            side * point_weight
        ).sum(dim=(1, 2)) / distance_count.clamp_min(1.0)

    if region_cfg.global_signed_side_weight > 0.0:
        surface_count = int(surface_points.shape[1])
        flat_surfaces = surface_points.reshape(
            batch_size,
            1,
            surface_count,
            3,
        ).expand(-1, label_count, -1, -1).reshape(
            batch_size * label_count,
            surface_count,
            3,
        )
        flat_surface_normals = surface_normals.reshape(
            batch_size,
            1,
            surface_count,
            3,
        ).expand(-1, label_count, -1, -1).reshape(
            batch_size * label_count,
            surface_count,
            3,
        )
        surface_nearest_indices = _batched_knn_k1_indices(
            points=flat_points,
            targets=flat_surfaces,
        )
        surface_nearest_points = _gather_batched_points(
            flat_surfaces,
            surface_nearest_indices,
        ).reshape(batch_size, label_count, point_count, 3)
        surface_nearest_normals = _gather_batched_points(
            flat_surface_normals,
            surface_nearest_indices,
        ).reshape(batch_size, label_count, point_count, 3)
        signed = (
            (contact_vertices - surface_nearest_points) * surface_nearest_normals
        ).sum(dim=-1)
        side = torch.relu(
            -batch_inputs["global_ref_sign"].reshape(1, label_count, 1) * signed
            - float(region_cfg.global_signed_side_margin_cm) * 0.01
        )
        losses = losses + float(region_cfg.global_signed_side_weight) * (
            side * point_weight
        ).sum(dim=(1, 2)) / distance_count.clamp_min(1.0)

    if (
        region_cfg.global_region_distance_weight > 0.0
        or region_cfg.global_region_coverage_weight > 0.0
        or region_cfg.global_region_signed_side_weight > 0.0
    ):
        all_points = contact_vertices.reshape(batch_size, label_count * point_count, 3)
        all_point_valid = (
            contact_masks.unsqueeze(-1)
            & vertex_valid.reshape(1, label_count, point_count)
        ).reshape(batch_size, label_count * point_count)
        point_order = torch.argsort(
            all_point_valid.to(dtype=torch.int64),
            dim=1,
            descending=True,
            stable=True,
        )
        packed_points = torch.gather(
            all_points,
            1,
            point_order.unsqueeze(-1).expand(-1, -1, 3),
        )
        packed_lengths = all_point_valid.sum(dim=1)
        valid_prefix = (
            torch.arange(
                label_count * point_count,
                device=solver.device,
            ).reshape(1, -1)
            < packed_lengths.reshape(-1, 1)
        )
        global_anchor_indices = batch_inputs["global_anchor_indices"]
        global_targets = surface_points.index_select(1, global_anchor_indices)
        global_normals = surface_normals.index_select(1, global_anchor_indices)
        nearest_global_indices = _batched_knn_k1_indices(
            points=packed_points,
            targets=global_targets,
            lengths_points=packed_lengths.clamp_min(1),
        )
        nearest_global_points = _gather_batched_points(
            global_targets,
            nearest_global_indices,
        )
        nearest_global_normals = _gather_batched_points(
            global_normals,
            nearest_global_indices,
        )
        global_distances = torch.linalg.vector_norm(
            packed_points - nearest_global_points,
            dim=-1,
        )
        valid_weight = valid_prefix.to(dtype=global_distances.dtype)
        if region_cfg.global_region_distance_weight > 0.0:
            global_distance = (global_distances * valid_weight).sum(dim=1) / (
                packed_lengths.to(dtype=global_distances.dtype).clamp_min(1.0)
            )
            losses = losses + float(region_cfg.global_region_distance_weight) * global_distance
        if region_cfg.global_region_coverage_weight > 0.0:
            target_to_point_indices = _batched_knn_k1_indices(
                points=global_targets,
                targets=packed_points,
                lengths_targets=packed_lengths.clamp_min(1),
            )
            nearest_global_contact = _gather_batched_points(
                packed_points,
                target_to_point_indices,
            )
            global_coverage_distances = torch.linalg.vector_norm(
                global_targets - nearest_global_contact,
                dim=-1,
            )
            global_coverage = _coverage_distance_loss_batched(
                global_coverage_distances,
                fraction=float(region_cfg.global_region_coverage_topk_fraction),
                radius_m=float(region_cfg.global_region_coverage_radius_cm) * 0.01,
            )
            losses = losses + float(region_cfg.global_region_coverage_weight) * global_coverage
        if region_cfg.global_region_signed_side_weight > 0.0:
            signed = (
                (packed_points - nearest_global_points) * nearest_global_normals
            ).sum(dim=-1)
            side = torch.relu(
                -batch_inputs["global_anchor_ref_sign"] * signed
                - float(region_cfg.global_region_signed_side_margin_cm) * 0.01
            )
            side_mean = (side * valid_weight).sum(dim=1) / (
                packed_lengths.to(dtype=side.dtype).clamp_min(1.0)
            )
            losses = losses + float(region_cfg.global_region_signed_side_weight) * side_mean

    return torch.where(has_distance, losses, torch.zeros_like(losses))

def _contact_surface_points_normals_world_subset(
    *,
    solver,
    verts_world: torch.Tensor,
    sample_indices: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate only selected contact-surface barycentric samples in world frame."""
    if (
        solver.contact_surface_face_vidx is None
        or solver.contact_surface_barycentric is None
        or int(solver.contact_surface_face_vidx.numel()) == 0
    ):
        raise RuntimeError("object_local_contact_region temporal loss requires contact-surface samples")
    if sample_indices.ndim != 1:
        raise RuntimeError(f"sample_indices must have shape (N,), got {tuple(sample_indices.shape)}")
    if int(sample_indices.numel()) == 0:
        raise RuntimeError("object_local_contact_region temporal loss requires non-empty surface sample indices")
    sample_indices = sample_indices.to(device=verts_world.device, dtype=torch.long)
    face_vidx = solver.contact_surface_face_vidx.to(device=verts_world.device, dtype=torch.long).index_select(
        0,
        sample_indices,
    )
    bary = solver.contact_surface_barycentric.to(device=verts_world.device, dtype=verts_world.dtype).index_select(
        0,
        sample_indices,
    )
    if verts_world.ndim == 2:
        tri = verts_world.index_select(0, face_vidx.reshape(-1)).reshape(-1, 3, 3)
        points = (tri * bary.unsqueeze(-1)).sum(dim=1)
        normals = torch.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], dim=1)
        normals = torch.nn.functional.normalize(normals, dim=-1, eps=1.0e-12)
        return points, normals
    if verts_world.ndim == 3:
        tri = verts_world.index_select(1, face_vidx.reshape(-1)).reshape(
            int(verts_world.shape[0]),
            int(face_vidx.shape[0]),
            3,
            3,
        )
        points = (tri * bary.reshape(1, int(bary.shape[0]), 3, 1)).sum(dim=2)
        normals = torch.cross(tri[:, :, 1] - tri[:, :, 0], tri[:, :, 2] - tri[:, :, 0], dim=2)
        normals = torch.nn.functional.normalize(normals, dim=-1, eps=1.0e-12)
        return points, normals
    raise RuntimeError(f"verts_world must have shape (V,3) or (B,V,3), got {tuple(verts_world.shape)}")


def compute_contact_surface_batch(
    *,
    solver,
    verts_world_batch: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute contact-surface points and normals for a frame batch."""
    if solver.contact_surface_face_vidx is None:
        raise RuntimeError("HOI-align contact/grasp losses require contact-surface face indices")
    num_samples = int(solver.contact_surface_face_vidx.shape[0])
    if num_samples <= 0:
        raise RuntimeError("HOI-align contact/grasp losses require non-empty contact-surface samples")
    surface_indices = torch.arange(num_samples, device=verts_world_batch.device, dtype=torch.long)
    surface_points_world, surface_normals_world = _contact_surface_points_normals_world_subset(
        solver=solver,
        verts_world=verts_world_batch,
        sample_indices=surface_indices,
    )
    surface_points_cam = solver._transform_world_to_camera_points(surface_points_world)
    return surface_points_cam, surface_points_world, surface_normals_world


def _remap_temporal_contact_region_anchors_to_subset(
    *,
    solver,
    object_local_contact_region_anchors: dict[int, dict[str, torch.Tensor]],
) -> tuple[torch.Tensor, dict[int, dict[str, torch.Tensor]]]:
    """Return the union of temporal label anchors and remap per-label indices into that subset."""
    label_indices: list[torch.Tensor] = []
    for label_idx, anchor in object_local_contact_region_anchors.items():
        if label_idx == GLOBAL_CONTACT_REGION_ANCHOR_LABEL:
            continue
        indices = anchor["indices"].to(device=solver.device, dtype=torch.long).reshape(-1)
        if int(indices.numel()) > 0:
            label_indices.append(indices)
    if not label_indices:
        raise RuntimeError("object_local_contact_region temporal loss found no per-label anchor indices")
    subset_indices = torch.unique(torch.cat(label_indices, dim=0), sorted=True)
    remapped: dict[int, dict[str, torch.Tensor]] = {}
    for label_idx, anchor in object_local_contact_region_anchors.items():
        if label_idx == GLOBAL_CONTACT_REGION_ANCHOR_LABEL:
            continue
        original_indices = anchor["indices"].to(device=solver.device, dtype=torch.long).reshape(-1)
        local_indices = torch.searchsorted(subset_indices, original_indices)
        if int(local_indices.numel()) != int(original_indices.numel()):
            raise RuntimeError("object_local_contact_region temporal anchor remap changed the anchor count")
        remapped_anchor = {key: value for key, value in anchor.items()}
        remapped_anchor["indices"] = local_indices
        remapped[label_idx] = remapped_anchor
    return subset_indices, remapped


def prepare_object_local_contact_region_temporal_inputs(
    *,
    solver,
    sequence: dict,
    object_local_contact_region_anchors: dict[int, dict[str, torch.Tensor]],
    stage_cfg,
) -> dict[str, torch.Tensor]:
    """Prepare padded label tensors used by temporal contact loss."""
    frame_data = sequence["frames"]
    contact_masks = torch.stack(
        [item["hand_contact_mask"].reshape(-1) for item in frame_data],
        dim=0,
    ).to(device=solver.device, dtype=torch.bool)
    active_frame_indices = torch.nonzero(
        contact_masks.any(dim=1),
        as_tuple=False,
    ).reshape(-1)
    if int(active_frame_indices.numel()) == 0:
        return {"active_frame_indices": active_frame_indices}

    surface_indices, temporal_anchors = _remap_temporal_contact_region_anchors_to_subset(
        solver=solver,
        object_local_contact_region_anchors=object_local_contact_region_anchors,
    )
    vertex_indices = frame_data[0]["hand_contact_vertex_indices"].to(
        device=solver.device,
        dtype=torch.long,
    )
    vertex_valid = frame_data[0]["hand_contact_vertex_valid_mask"].to(
        device=solver.device,
        dtype=torch.bool,
    )
    point_order = torch.argsort(
        vertex_valid.to(dtype=torch.int64),
        dim=1,
        descending=True,
        stable=True,
    )
    vertex_indices = torch.gather(vertex_indices, 1, point_order)
    vertex_valid = torch.gather(vertex_valid, 1, point_order)
    safe_vertex_indices = torch.where(
        vertex_valid,
        vertex_indices,
        torch.zeros_like(vertex_indices),
    )

    active_contact_masks = contact_masks.index_select(0, active_frame_indices)
    label_count = int(contact_masks.shape[1])
    active_labels = active_contact_masks.any(dim=0).tolist()
    frame_counts = [
        int(active_contact_masks[:, label_idx].sum())
        for label_idx in range(label_count)
        if active_labels[label_idx]
    ]
    anchor_counts = [
        int(temporal_anchors[label_idx]["indices"].numel())
        for label_idx in range(label_count)
        if active_labels[label_idx]
    ]
    if not frame_counts or not anchor_counts:
        raise RuntimeError("object_local_contact_region temporal loss found no active label anchors")

    frame_positions = torch.zeros(
        (label_count, max(frame_counts)),
        dtype=torch.long,
        device=solver.device,
    )
    frame_valid = torch.zeros_like(frame_positions, dtype=torch.bool)
    anchor_indices = torch.zeros(
        (label_count, max(anchor_counts)),
        dtype=torch.long,
        device=solver.device,
    )
    anchor_valid = torch.zeros_like(anchor_indices, dtype=torch.bool)
    label_present = torch.zeros(label_count, dtype=torch.bool, device=solver.device)
    for label_idx in range(label_count):
        if not active_labels[label_idx]:
            continue
        current_frames = torch.nonzero(
            active_contact_masks[:, label_idx],
            as_tuple=False,
        ).reshape(-1)
        current_anchors = temporal_anchors[label_idx]["indices"].to(
            device=solver.device,
            dtype=torch.long,
        )
        frame_count = int(current_frames.numel())
        anchor_count = int(current_anchors.numel())
        if frame_count == 0 or anchor_count == 0:
            continue
        frame_positions[label_idx, :frame_count] = current_frames
        frame_valid[label_idx, :frame_count] = True
        anchor_indices[label_idx, :anchor_count] = current_anchors
        anchor_valid[label_idx, :anchor_count] = True
        label_present[label_idx] = True

    return {
        "active_frame_indices": active_frame_indices,
        "surface_indices": surface_indices,
        "safe_vertex_indices": safe_vertex_indices,
        "vertex_valid": vertex_valid,
        "frame_positions": frame_positions,
        "frame_valid": frame_valid,
        "anchor_indices": anchor_indices,
        "anchor_valid": anchor_valid,
        "label_present": label_present,
    }



def object_local_contact_region_temporal_losses(
    *,
    solver,
    eval_state: ObjectState,
    human_batch: dict[str, torch.Tensor],
    temporal_inputs: dict[str, torch.Tensor],
    stage_cfg,
) -> LossTerms:
    """Smooth contact residuals in each moving object surface frame."""
    loss_cfg = stage_cfg.loss
    active_frame_indices = temporal_inputs["active_frame_indices"]
    if int(active_frame_indices.numel()) == 0:
        return {}

    active_state = eval_state.select(active_frame_indices)
    active_verts_world = solver._verts_world_batch_from_state(active_state)
    surface_points, surface_normals = _contact_surface_points_normals_world_subset(
        solver=solver,
        verts_world=active_verts_world,
        sample_indices=temporal_inputs["surface_indices"],
    )
    safe_vertex_indices = temporal_inputs["safe_vertex_indices"]
    vertex_valid = temporal_inputs["vertex_valid"]
    active_human_vertices = human_batch["vertices_world"].index_select(
        0,
        active_frame_indices,
    )
    frame_count = int(active_human_vertices.shape[0])
    label_count, point_count = (
        int(safe_vertex_indices.shape[0]),
        int(safe_vertex_indices.shape[1]),
    )
    contact_vertices = active_human_vertices.index_select(
        1,
        safe_vertex_indices.reshape(-1),
    ).reshape(frame_count, label_count, point_count, 3)

    frame_positions = temporal_inputs["frame_positions"]
    frame_valid = temporal_inputs["frame_valid"]
    label_frame_count = int(frame_positions.shape[1])
    points_by_label = contact_vertices.permute(1, 0, 2, 3)
    selected_points = torch.gather(
        points_by_label,
        1,
        frame_positions.reshape(label_count, label_frame_count, 1, 1).expand(
            -1,
            -1,
            point_count,
            3,
        ),
    )
    surface_count = int(surface_points.shape[1])
    surface_points_by_label = surface_points.reshape(
        1,
        frame_count,
        surface_count,
        3,
    ).expand(label_count, -1, -1, -1)
    surface_normals_by_label = surface_normals.reshape(
        1,
        frame_count,
        surface_count,
        3,
    ).expand(label_count, -1, -1, -1)
    selected_surface_points = torch.gather(
        surface_points_by_label,
        1,
        frame_positions.reshape(label_count, label_frame_count, 1, 1).expand(
            -1,
            -1,
            surface_count,
            3,
        ),
    )
    selected_surface_normals = torch.gather(
        surface_normals_by_label,
        1,
        frame_positions.reshape(label_count, label_frame_count, 1, 1).expand(
            -1,
            -1,
            surface_count,
            3,
        ),
    )

    anchor_indices = temporal_inputs["anchor_indices"]
    anchor_valid = temporal_inputs["anchor_valid"]
    anchor_count = int(anchor_indices.shape[1])
    target_index = anchor_indices.reshape(
        label_count,
        1,
        anchor_count,
        1,
    ).expand(-1, label_frame_count, -1, 3)
    targets = torch.gather(selected_surface_points, 2, target_index)
    target_normals = torch.gather(selected_surface_normals, 2, target_index)
    flat_count = label_count * label_frame_count
    flat_points = selected_points.reshape(flat_count, point_count, 3)
    flat_targets = targets.reshape(flat_count, anchor_count, 3)
    target_lengths = anchor_valid.sum(dim=1).clamp_min(1).reshape(
        label_count,
        1,
    ).expand(-1, label_frame_count).reshape(-1)
    nearest_indices = _batched_knn_k1_indices(
        points=flat_points,
        targets=flat_targets,
        lengths_targets=target_lengths,
    )
    nearest_points = _gather_batched_points(
        flat_targets,
        nearest_indices,
    ).reshape(label_count, label_frame_count, point_count, 3)
    nearest_normals = _gather_batched_points(
        target_normals.reshape(flat_count, anchor_count, 3),
        nearest_indices,
    ).reshape(label_count, label_frame_count, point_count, 3)

    tangent_u, tangent_v, normal = _normal_tangent_basis(nearest_normals)
    residual = selected_points - nearest_points
    local_residual = torch.stack(
        [
            (residual * tangent_u).sum(dim=-1),
            (residual * tangent_v).sum(dim=-1),
            (residual * normal).sum(dim=-1),
        ],
        dim=-1,
    )
    point_weight = vertex_valid.to(dtype=local_residual.dtype).reshape(
        label_count,
        1,
        point_count,
        1,
    )
    features = (local_residual * point_weight).sum(dim=2) / point_weight.sum(
        dim=2,
    ).clamp_min(1.0)

    frame_numbers = active_frame_indices.index_select(
        0,
        frame_positions.reshape(-1),
    ).reshape(label_count, label_frame_count).to(dtype=features.dtype)
    frame_gaps = (frame_numbers[:, 1:] - frame_numbers[:, :-1]).clamp_min(
        1.0,
    ).unsqueeze(-1)
    velocity = (features[:, 1:] - features[:, :-1]) / frame_gaps
    velocity_valid = frame_valid[:, 1:] & frame_valid[:, :-1]
    velocity_norm = (velocity.square().sum(dim=-1) + 1.0e-8).sqrt()
    velocity_weight = velocity_valid.to(dtype=velocity_norm.dtype)
    velocity_loss = (velocity_norm * velocity_weight).sum() / velocity_weight.sum().clamp_min(
        1.0
    )

    acceleration_gaps = (
        (frame_gaps[:, 1:] + frame_gaps[:, :-1]) * 0.5
    ).clamp_min(1.0)
    acceleration = (velocity[:, 1:] - velocity[:, :-1]) / acceleration_gaps
    acceleration_valid = velocity_valid[:, 1:] & velocity_valid[:, :-1]
    acceleration_norm = (acceleration.square().sum(dim=-1) + 1.0e-8).sqrt()
    acceleration_weight = acceleration_valid.to(dtype=acceleration_norm.dtype)
    acceleration_loss = (
        acceleration_norm * acceleration_weight
    ).sum() / acceleration_weight.sum().clamp_min(1.0)

    terms: LossTerms = {}
    if loss_cfg.object_local_contact_temporal.velocity > 0.0:
        terms["object_local_contact_velocity"] = (
            loss_cfg.object_local_contact_temporal.velocity * velocity_loss
        )
    if loss_cfg.object_local_contact_temporal.acceleration > 0.0:
        terms["object_local_contact_acceleration"] = (
            loss_cfg.object_local_contact_temporal.acceleration * acceleration_loss
        )
    return terms
