"""Coupled hand/object refinement for the HOI-align stage."""

from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path

import torch

from pipeline.reconstruction.optimization.data_loader.assets import load_contact_vertex_indices
from pipeline.reconstruction.optimization.optimize import (
    FrameBatchSampler,
    _format_optimizer_lrs,
    iter_frame_chunks,
    make_optimizable_sequence_state,
    project_direct_joints_to_limits_,
)
from pipeline.reconstruction.optimization.params import (
    HumanCubicSpline,
    HumanTimeMLP,
    JointTimeMLP,
)
from pipeline.reconstruction.optimization.results import load_human_refine_state
from pipeline.reconstruction.optimization.solver.losses import (
    HumanKeypoint2dReference,
    LossTerms,
    aggregate_frame_losses,
    compute_human_temporal_breakdown,
    compute_human_temporal_excess_breakdown,
    compute_batched_penetration_losses_kaolin,
    compute_hoi_primary_batch_losses,
    compute_hoi_state_regularizer_batch_losses,
    compute_object_joint_phase_anchor_losses,
    compute_object_pose_anchor_losses,
    format_losses,
    has_frame_supervision,
    human_keypoint2d_projection_batch_losses,
    merge_losses,
    prepare_hoi_primary_batch_inputs,
    prepare_human_keypoint2d_reference,
    sum_losses,
)
from pipeline.reconstruction.optimization.solver.grasp_energy import (
    anneal_hoifhli_contact_point_indices,
    compute_hoifhli_grasp_human_geometry,
    has_enabled_grasp_weights,
    prepare_hoifhli_grasp_batch_inputs,
    select_hoifhli_grasp_human_geometry,
)
from pipeline.reconstruction.optimization.solver.state import (
    HumanState,
    ObjectState,
    apply_joint_optimization_mask,
    apply_joint_prefix_initial_values,
    restore_fixed_joints,
)
from pipeline.reconstruction.optimization.solver.object_local_contact_region import (
    compute_contact_surface_batch,
    object_local_contact_region_batch_losses,
    object_local_contact_region_temporal_losses,
    prepare_object_local_contact_region,
    prepare_object_local_contact_region_batch_inputs,
    prepare_object_local_contact_region_temporal_inputs,
)
from pipeline.utils.geom_utils import kaolin_signed_distance_to_mesh


BestCheckpoint = tuple[
    float,
    int,
    ObjectState,
    HumanState,
    dict[str, torch.Tensor] | None,
    dict[str, torch.Tensor] | None,
    torch.Tensor,
]


def _build_hand_object_optimizer(
    *,
    object_state: ObjectState,
    object_params: list[torch.Tensor],
    object_residual_params: list[torch.Tensor],
    joint_model: JointTimeMLP | None,
    human_param_groups: dict[str, list[torch.Tensor]],
    solver_cfg,
) -> torch.optim.Optimizer:
    """Build the optimizer for active object and human parameters."""
    joint_params = (
        []
        if joint_model is None
        else [param for param in joint_model.parameters() if param.requires_grad]
    )
    joint_param_ids = {id(param) for param in joint_params}
    articulation_param_ids = {id(object_state.hinge), id(object_state.slider)}
    direct_articulation_params = [
        param
        for param in object_params
        if id(param) in articulation_param_ids and id(param) not in joint_param_ids
    ]
    object_base_params = [
        param
        for param in object_params
        if id(param) not in joint_param_ids and id(param) not in articulation_param_ids
    ]
    object_base_params += list(object_residual_params)
    object_articulation_params = direct_articulation_params + joint_params

    group_specs = (
        (object_base_params, solver_cfg.object_lr, "object_state"),
        (object_articulation_params, solver_cfg.object_articulation_lr, "object_articulation"),
        (
            human_param_groups["root_translation"],
            solver_cfg.human_root_translation_lr,
            "human_root_translation",
        ),
        (
            human_param_groups["root_orientation"],
            solver_cfg.human_root_orientation_lr,
            "human_root_orientation",
        ),
        (human_param_groups["body"], solver_cfg.human_body_lr, "human_body"),
        (human_param_groups["hand"], solver_cfg.human_hand_lr, "human_hand"),
    )
    param_groups = [
        {"params": params, "lr": float(lr), "name": name}
        for params, lr, name in group_specs
        if params
    ]
    if not param_groups:
        raise RuntimeError("hoi_align hand_object_refine selected no optimizable object or human parameters")

    return torch.optim.Adam(param_groups, lr=float(solver_cfg.object_lr))


def _valid_hoi_align_frames(
    solver,
    frame_data: list[dict[str, object]],
    contact_active_by_frame: list[bool],
    stage_cfg,
) -> list[int]:
    """Choose frames with contact/grasp supervision, or all frames for anchor-only polish."""
    loss_cfg = stage_cfg.loss
    supervised_frames = [
        frame_idx
        for frame_idx, frame_inputs in enumerate(frame_data)
        if has_frame_supervision(solver, frame_inputs, stage_cfg=stage_cfg)
    ]
    if loss_cfg.object_local_contact_region > 0.0:
        object_local_frames = [
            frame_idx
            for frame_idx, contact_active in enumerate(contact_active_by_frame)
            if contact_active
        ]
        supervised_frames = sorted(set(supervised_frames).union(object_local_frames))
    if supervised_frames:
        return supervised_frames
    if bool(stage_cfg.loss.anchor.enabled):
        return list(range(len(frame_data)))
    return []


def _current_object_state(
    object_state: ObjectState,
    *,
    base_state: ObjectState,
    joint_model: JointTimeMLP | None,
    active_joints,
    residual_translation: torch.Tensor | None,
    residual_translation_axes: torch.Tensor,
    fixed_first_frame: bool,
) -> ObjectState:
    """Apply the active articulation mask and shared translation residual."""
    state = object_state
    if joint_model is not None:
        hinge, slider = joint_model()
        state = state.with_joints(hinge=hinge, slider=slider)
    if active_joints is not None:
        state = apply_joint_optimization_mask(
            state,
            base_state=base_state,
            active_joints=active_joints,
        )
    if fixed_first_frame:
        state = apply_joint_prefix_initial_values(
            state, initial_state=base_state, active_joints=active_joints, end_frame=1,
        )
    if residual_translation is not None:
        state = state.with_translation(
            state.translation + residual_translation * residual_translation_axes
        )
    return state


def _render_chunk_pred_masks(
    *,
    solver,
    frame_data: list[dict[str, object]],
    chunk_frames: list[int],
    verts_cam_batch: torch.Tensor,
    loss_cfg,
) -> torch.Tensor:
    """Render one predicted object mask for every frame in the chunk."""
    if loss_cfg.mask.value <= 0.0 and loss_cfg.mask.center <= 0.0:
        raise RuntimeError("HOI alignment requires an active mask or mask-center loss")
    if solver.renderer is None or solver.renderer._renderer is None:
        raise RuntimeError("HOI alignment mask loss requires an initialized renderer")

    cameras = [frame_data[frame_idx]["mask_camera"] for frame_idx in chunk_frames]
    return solver._render_masks_batch(
        verts_cam_batch=verts_cam_batch,
        cameras=cameras,
    )


def _select_human_batch(
    human_batch: dict[str, object],
    frame_indices: list[int],
) -> dict[str, object]:
    """Select frames from one full-sequence SMPL-X forward."""
    vertices_world = human_batch["vertices_world"]
    index = torch.as_tensor(
        frame_indices,
        dtype=torch.long,
        device=vertices_world.device,
    )
    return {
        "vertices_world": vertices_world.index_select(0, index),
        "joints_world": human_batch["joints_world"].index_select(0, index),
        "params": {
            name: value.index_select(0, index)
            for name, value in human_batch["params"].items()
        },
        "human_state": human_batch["human_state"].select(index),
    }


def _compute_hoi_align_frame_term_batches(
    *,
    solver,
    sequence: dict,
    stage_cfg,
    eval_state: ObjectState,
    human_state: HumanState,
    frame_indices: list[int],
    human_keypoint2d_ref: HumanKeypoint2dReference | None,
    contact_region_batch_inputs: dict[str, torch.Tensor],
    grasp_batch_inputs: dict[str, torch.Tensor] | None,
    update_grasp_assignment: bool,
    fixed_grasp_human_geometry: dict[str, torch.Tensor] | None,
    primary_batch_inputs: dict[str, object],
    mask_center_weight: float,
    full_human_batch: dict[str, object] | None,
) -> tuple[LossTerms, dict[str, torch.Tensor]]:
    """Compute fixed-shape per-frame terms for one sampled batch."""
    frame_data = sequence["frames"]
    base_smpl_params = sequence["human"]["smpl_params"]
    loss_cfg = stage_cfg.loss
    render_chunk_size = max(int(stage_cfg.solver.render_chunk_size), 1)
    value_chunks: dict[str, list[torch.Tensor]] = {}
    active_chunks: dict[str, list[torch.Tensor]] = {}

    for chunk_frames in iter_frame_chunks(frame_indices, render_chunk_size):
        chunk_state = eval_state.select(chunk_frames)
        chunk_verts_world = solver._verts_world_batch_from_state(chunk_state)
        chunk_verts_cam = solver._transform_world_to_camera_points(chunk_verts_world)
        if full_human_batch is None:
            human_batch = solver.forward_human_state_batch(
                base_smpl_params=base_smpl_params,
                human_state=human_state,
                frame_indices=chunk_frames,
                optimize_human_body=bool(stage_cfg.optimize.human_body),
                optimize_human_arm=bool(stage_cfg.optimize.human_arm),
            )
        else:
            human_batch = _select_human_batch(full_human_batch, chunk_frames)

        chunk_surface_points_cam = None
        chunk_surface_points_world = None
        chunk_surface_normals_world = None
        if (
            loss_cfg.contact > 0.0
            or loss_cfg.contact_region_topk > 0.0
            or has_enabled_grasp_weights(loss_cfg.grasp)
        ):
            (
                chunk_surface_points_cam,
                chunk_surface_points_world,
                chunk_surface_normals_world,
            ) = compute_contact_surface_batch(
                solver=solver,
                verts_world_batch=chunk_verts_world,
            )
        chunk_pred_masks = None
        if loss_cfg.mask.value > 0.0 or loss_cfg.mask.center > 0.0:
            chunk_pred_masks = _render_chunk_pred_masks(
                solver=solver,
                frame_data=frame_data,
                chunk_frames=chunk_frames,
                verts_cam_batch=chunk_verts_cam,
                loss_cfg=loss_cfg,
            )
        grasp_human_geometry = None
        if has_enabled_grasp_weights(loss_cfg.grasp):
            frame_index = torch.as_tensor(
                chunk_frames,
                dtype=torch.long,
                device=solver.device,
            )
            if fixed_grasp_human_geometry is None:
                grasp_human_geometry = compute_hoifhli_grasp_human_geometry(
                    assets=solver.hoifhli_grasp_assets,
                    frame_indices=frame_index,
                    batch_inputs=grasp_batch_inputs,
                    human_vertices_world=human_batch["vertices_world"],
                    human_joints_world=human_batch["joints_world"],
                    left_hand_pose=human_batch["params"]["left_hand_pose"],
                    right_hand_pose=human_batch["params"]["right_hand_pose"],
                    prior_wrist_anchor_weight=solver.optimization_cfg.grasp.prior_wrist_anchor_weight,
                )
            else:
                grasp_human_geometry = select_hoifhli_grasp_human_geometry(
                    fixed_grasp_human_geometry,
                    frame_index,
                )
            if (
                str(solver.optimization_cfg.grasp.contact_assignment) == "annealing"
                and update_grasp_assignment
            ):
                anneal_hoifhli_contact_point_indices(
                    frame_indices=frame_index,
                    batch_inputs=grasp_batch_inputs,
                    human_geometry=grasp_human_geometry,
                    object_surface_points_world=chunk_surface_points_world,
                    object_surface_normals_world=chunk_surface_normals_world,
                    grasp_cfg=solver.optimization_cfg.grasp,
                    grasp_loss_cfg=loss_cfg.grasp,
                )
        chunk_values, chunk_active = compute_hoi_primary_batch_losses(
            solver,
            frame_indices=chunk_frames,
            batch_inputs=primary_batch_inputs,
            pred_masks=chunk_pred_masks,
            object_vertices_world=chunk_verts_world,
            object_points_cam=chunk_surface_points_cam,
            object_surface_points_world=chunk_surface_points_world,
            object_surface_normals_world=chunk_surface_normals_world,
            human_batch=human_batch,
            grasp_batch_inputs=grasp_batch_inputs,
            grasp_human_geometry=grasp_human_geometry,
            stage_cfg=stage_cfg,
            mask_center_weight=mask_center_weight,
        )

        if grasp_human_geometry is not None and loss_cfg.sdf_pen > 0.0:
            hand = grasp_human_geometry["hand_vertices"]
            batch_size = len(hand)
            labels = grasp_batch_inputs["contact_masks"].index_select(0, frame_index)
            side = (labels.float() @ grasp_batch_inputs["label_sides"].float()) > 0
            active = side.reshape(-1).nonzero(as_tuple=True)[0]
            side_pen = hand.new_zeros(batch_size * 2)
            if active.numel():
                points = hand.reshape(batch_size * 2, hand.shape[2], 3).index_select(0, active)
                objects = chunk_verts_world.index_select(0, torch.div(active, 2, rounding_mode="floor"))
                sdf = kaolin_signed_distance_to_mesh(
                    points=points, vertices=objects, faces=solver.contact_region_faces,
                )
                # Keep deeply penetrating finger vertices from being diluted by the full hand.
                active_pen = torch.relu(-sdf).topk(16, dim=1).values.mean(dim=1)
                side_pen = side_pen.index_copy(0, active, active_pen)
            chunk_values["probe_sdf_pen"] = loss_cfg.sdf_pen * side_pen.reshape(batch_size, 2).sum(dim=1)
            chunk_active["probe_sdf_pen"] = side.any(dim=1)

        if loss_cfg.penetration > 0.0:
            if solver.penetration_mode != "kaolin":
                raise RuntimeError(
                    "HOI-align penetration loss requires optimization.penetration.mode='kaolin'"
                )
            human_vertices_cam = solver._transform_world_to_camera_points(
                human_batch["vertices_world"]
            )
            penetration_inputs = [
                {
                    **frame_data[frame_idx],
                    "human_vertices_cam": human_vertices_cam[local_idx],
                }
                for local_idx, frame_idx in enumerate(chunk_frames)
            ]
            penetration_losses = loss_cfg.penetration * compute_batched_penetration_losses_kaolin(
                solver,
                penetration_inputs,
                chunk_verts_cam,
            )
            chunk_values["penetration"] = penetration_losses
            chunk_active["penetration"] = torch.ones_like(
                penetration_losses,
                dtype=torch.bool,
            )

        frame_active = torch.zeros(
            len(chunk_frames),
            dtype=torch.bool,
            device=solver.device,
        )
        for active_mask in chunk_active.values():
            frame_active = frame_active | active_mask
        regularizer_values, regularizer_active = compute_hoi_state_regularizer_batch_losses(
            solver,
            eval_state=eval_state,
            frame_indices=chunk_frames,
            frame_active=frame_active,
            stage_cfg=stage_cfg,
        )
        chunk_values.update(regularizer_values)
        chunk_active.update(regularizer_active)

        chunk_inputs = [frame_data[frame_idx] for frame_idx in chunk_frames]
        if human_keypoint2d_ref is not None:
            reference_uv, reference_valid, joint_weights, keypoint_cfg = human_keypoint2d_ref
            frame_index = torch.as_tensor(chunk_frames, dtype=torch.long, device=solver.device)
            keypoint_count = int(reference_uv.shape[1])
            joints_cam = solver._transform_world_to_camera_points(
                human_batch["joints_world"][:, :keypoint_count]
            )
            keypoint_losses = loss_cfg.human_keypoint2d * human_keypoint2d_projection_batch_losses(
                joints_cam=joints_cam,
                reference_uv=reference_uv.index_select(0, frame_index),
                reference_valid=reference_valid.index_select(0, frame_index),
                intrinsics=torch.stack([item["intrinsics"] for item in chunk_inputs], dim=0),
                loss_type=str(keypoint_cfg.loss_type),
                smooth_l1_beta_px=float(keypoint_cfg.smooth_l1_beta_px),
                joint_weights=joint_weights,
                aggregation=str(keypoint_cfg.aggregation),
                topk_fraction=float(keypoint_cfg.topk_fraction),
                topk_min_count=int(keypoint_cfg.topk_min_count),
                min_depth_m=float(keypoint_cfg.min_depth_m),
            )
            chunk_values["human_keypoint2d"] = keypoint_losses
            chunk_active["human_keypoint2d"] = torch.ones_like(
                keypoint_losses,
                dtype=torch.bool,
            )

        if contact_region_batch_inputs:
            region_losses = object_local_contact_region_batch_losses(
                solver=solver,
                verts_world_batch=chunk_verts_world,
                human_vertices_world_batch=human_batch["vertices_world"],
                frame_indices=chunk_frames,
                batch_inputs=contact_region_batch_inputs,
                stage_cfg=stage_cfg,
            )
            chunk_values["object_local_contact_region"] = (
                loss_cfg.object_local_contact_region * region_losses
            )
            chunk_active["object_local_contact_region"] = torch.ones_like(
                region_losses,
                dtype=torch.bool,
            )

        for name, values in chunk_values.items():
            value_chunks.setdefault(name, []).append(values)
            active_chunks.setdefault(name, []).append(chunk_active[name])

    return (
        {name: torch.cat(chunks, dim=0) for name, chunks in value_chunks.items()},
        {name: torch.cat(chunks, dim=0) for name, chunks in active_chunks.items()},
    )


def _compute_final_losses(
    *,
    solver,
    sequence: dict,
    eval_state: ObjectState,
    human_state: HumanState,
    stage_cfg,
    valid_frames: list[int],
    contact_region_batch_inputs: dict[str, torch.Tensor],
    grasp_batch_inputs: dict[str, torch.Tensor] | None,
    fixed_grasp_human_geometry: dict[str, torch.Tensor] | None,
    primary_batch_inputs: dict[str, object],
    full_human_batch: dict[str, object] | None,
) -> torch.Tensor:
    """Evaluate final per-frame HOI-align losses with refined human geometry."""
    losses = torch.full(
        (len(sequence["frames"]),),
        float("inf"),
        dtype=torch.float32,
        device=solver.device,
    )
    with torch.no_grad():
        term_values, term_active = _compute_hoi_align_frame_term_batches(
            solver=solver,
            sequence=sequence,
            stage_cfg=stage_cfg,
            eval_state=eval_state,
            human_state=human_state,
            frame_indices=valid_frames,
            human_keypoint2d_ref=None,
            contact_region_batch_inputs=contact_region_batch_inputs,
            grasp_batch_inputs=grasp_batch_inputs,
            update_grasp_assignment=False,
            fixed_grasp_human_geometry=fixed_grasp_human_geometry,
            primary_batch_inputs=primary_batch_inputs,
            mask_center_weight=0.0,
            full_human_batch=full_human_batch,
        )
        frame_losses = torch.zeros(
            len(valid_frames),
            dtype=torch.float32,
            device=solver.device,
        )
        for name, values in term_values.items():
            frame_losses = frame_losses + torch.where(
                term_active[name],
                values,
                torch.zeros_like(values),
            )
        frame_index = torch.as_tensor(valid_frames, dtype=torch.long, device=solver.device)
        losses.index_copy_(0, frame_index, frame_losses)
    return losses.detach()


def _compute_hoi_align_frame_terms(
    *,
    solver,
    sequence: dict,
    stage_cfg,
    base_state: ObjectState,
    eval_state: ObjectState,
    human_state_iter: HumanState,
    batch_frames: list[int],
    human_keypoint2d_ref: HumanKeypoint2dReference | None,
    contact_region_batch_inputs: dict[str, torch.Tensor],
    grasp_batch_inputs: dict[str, torch.Tensor] | None,
    update_grasp_assignment: bool,
    fixed_grasp_human_geometry: dict[str, torch.Tensor] | None,
    primary_batch_inputs: dict[str, object],
    contact_reference_window: dict[str, object] | None,
    full_human_batch: dict[str, object] | None,
) -> dict[str, torch.Tensor]:
    """Forward one sampled frame batch and aggregate its active frame losses."""
    term_values, term_active = _compute_hoi_align_frame_term_batches(
        solver=solver,
        sequence=sequence,
        stage_cfg=stage_cfg,
        eval_state=eval_state,
        human_state=human_state_iter,
        frame_indices=batch_frames,
        human_keypoint2d_ref=human_keypoint2d_ref,
        contact_region_batch_inputs=contact_region_batch_inputs,
        grasp_batch_inputs=grasp_batch_inputs,
        update_grasp_assignment=update_grasp_assignment,
        fixed_grasp_human_geometry=fixed_grasp_human_geometry,
        primary_batch_inputs=primary_batch_inputs,
        mask_center_weight=stage_cfg.loss.mask.center,
        full_human_batch=full_human_batch,
    )

    batch_terms = aggregate_frame_losses(
        term_values,
        term_active,
        stage_cfg.loss_aggregation,
    )
    return merge_losses(
        merge_losses(
            batch_terms,
            compute_object_pose_anchor_losses(
                solver=solver,
                eval_state=eval_state,
                base_state=base_state,
                stage_cfg=stage_cfg,
            ),
        ),
        compute_object_joint_phase_anchor_losses(
            eval_state=eval_state,
            base_state=base_state,
            stage_cfg=stage_cfg,
            contact_reference_window=contact_reference_window,
            num_frames=int(sequence["num_frames"]),
        ),
    )


def _compute_hoi_align_temporal_terms(
    *,
    solver,
    sequence: dict,
    stage_cfg,
    eval_state: ObjectState,
    human_state_iter: HumanState,
    object_local_contact_temporal_inputs: dict[str, object] | None,
    full_human_batch: dict[str, object] | None,
) -> tuple[dict[str, torch.Tensor], dict[str, object] | None]:
    """Compute full-sequence human and object-local temporal terms when active."""
    loss_cfg = stage_cfg.loss
    human_temporal_enabled = (
        loss_cfg.human_temporal.joint_velocity > 0.0
        or loss_cfg.human_temporal.joint_acceleration > 0.0
        or loss_cfg.human_temporal.rotation_velocity > 0.0
        or loss_cfg.human_temporal.rotation_acceleration > 0.0
        or loss_cfg.human_temporal_excess.body_joint_jerk > 0.0
        or loss_cfg.human_temporal_excess.hand_joint_jerk > 0.0
        or loss_cfg.human_temporal_excess.rotation_jerk > 0.0
    )
    object_local_temporal_enabled = object_local_contact_temporal_inputs is not None and (
        loss_cfg.object_local_contact_temporal.velocity > 0.0
        or loss_cfg.object_local_contact_temporal.acceleration > 0.0
    )
    if not human_temporal_enabled and not object_local_temporal_enabled:
        return {}, full_human_batch

    base_smpl_params = sequence["human"]["smpl_params"]
    num_frames = int(sequence["num_frames"])
    if full_human_batch is None:
        full_human_batch = solver.forward_human_state_batch(
            base_smpl_params=base_smpl_params,
            human_state=human_state_iter,
            frame_indices=list(range(num_frames)),
            optimize_human_body=bool(stage_cfg.optimize.human_body),
            optimize_human_arm=bool(stage_cfg.optimize.human_arm),
        )
    temporal_terms: dict[str, torch.Tensor] = {}
    if human_temporal_enabled:
        temporal_terms = merge_losses(
            temporal_terms,
            compute_human_temporal_breakdown(
                human_batch=full_human_batch,
                loss_cfg=loss_cfg,
            ),
        )
        temporal_terms = merge_losses(
            temporal_terms,
            compute_human_temporal_excess_breakdown(
                human_batch=full_human_batch,
                reference_joints_world=sequence["human"]["joints_world"],
                reference_params=base_smpl_params,
                loss_cfg=loss_cfg,
            ),
        )
    if object_local_temporal_enabled:
        temporal_terms = merge_losses(
            temporal_terms,
            object_local_contact_region_temporal_losses(
                solver=solver,
                eval_state=eval_state,
                human_batch=full_human_batch,
                temporal_inputs=object_local_contact_temporal_inputs,
                stage_cfg=stage_cfg,
            ),
        )
    return temporal_terms, full_human_batch


def _evaluate_hoi_align_best_checkpoint(
    *,
    solver,
    sequence: dict,
    stage_cfg,
    stage_name: str,
    step: int,
    internal_state: ObjectState,
    human_state: HumanState,
    contact_region_batch_inputs: dict[str, torch.Tensor],
    grasp_batch_inputs: dict[str, torch.Tensor] | None,
    fixed_grasp_human_geometry: dict[str, torch.Tensor] | None,
    primary_batch_inputs: dict[str, object],
    joint_model: JointTimeMLP | None,
    best_checkpoint: BestCheckpoint | None,
    full_human_batch: dict[str, object] | None,
) -> BestCheckpoint | None:
    """Evaluate and retain a complete detached full-sequence checkpoint."""
    checkpoint_losses = _compute_final_losses(
        solver=solver,
        sequence=sequence,
        eval_state=internal_state,
        human_state=human_state,
        stage_cfg=stage_cfg,
        valid_frames=list(range(len(sequence["frames"]))),
        contact_region_batch_inputs=contact_region_batch_inputs,
        grasp_batch_inputs=grasp_batch_inputs,
        fixed_grasp_human_geometry=fixed_grasp_human_geometry,
        primary_batch_inputs=primary_batch_inputs,
        full_human_batch=full_human_batch,
    )
    score = float(checkpoint_losses.detach().float().mean().item())
    if best_checkpoint is not None:
        best_score, _, _, _, _, _, _ = best_checkpoint
        if score >= best_score:
            return best_checkpoint

    checkpoint = (
        score,
        step,
        internal_state.detach_clone(),
        human_state.detach_clone(),
        (
            None
            if joint_model is None
            else {name: value.detach().clone() for name, value in joint_model.state_dict().items()}
        ),
        (
            None
            if grasp_batch_inputs is None or "contact_point_indices" not in grasp_batch_inputs
            else {
                name: grasp_batch_inputs[name].detach().clone()
                for name in ("contact_point_indices", "contact_annealing_steps")
            }
        ),
        checkpoint_losses.detach().clone(),
    )
    print(
        f"[Optimization][{stage_name}] full-sequence best iter={step:03d} "
        f"mean_loss={score:.4f}"
    )
    return checkpoint


def optimize_hand_object_refine(
    *,
    cfg,
    sequence: dict,
    solver,
    active_joints,
    initial_state: ObjectState,
    initial_joint_time_model: JointTimeMLP | None,
    initial_human_state: HumanState | None = None,
    contact_reference_window: dict[str, object] | None = None,
    stage_cfg,
    stage_name: str = "hoi_align",
) -> tuple[
    ObjectState,
    torch.Tensor,
    JointTimeMLP | None,
    dict[str, torch.Tensor],
    HumanState,
    dict[str, object] | None,
]:
    """Run coupled HOI-align polish from the current object result and frozen SMPL-X sequence."""
    device = solver.device
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    phase_start = time.perf_counter()
    frame_data = sequence["frames"]
    num_frames = int(sequence["num_frames"])
    base_smpl_params = sequence["human"]["smpl_params"]
    stage_solver_cfg = stage_cfg.solver
    loss_cfg = stage_cfg.loss
    num_iters = int(stage_solver_cfg.num_opt_iters)

    if loss_cfg.sdf_pen > 0.0 and has_enabled_grasp_weights(loss_cfg.grasp):
        contact_ids = load_contact_vertex_indices(
            contact_vertices_path=Path(cfg.optimization.contact.vertices_path),
            tensor_asset=solver.tensor_asset,
        )
        contact_mask = torch.zeros(
            len(solver.tensor_asset.rest_vertices), device=solver.device, dtype=torch.bool,
        )
        contact_mask[contact_ids] = True
        solver.contact_region_faces = solver.object_faces[contact_mask[solver.object_faces].all(dim=1)]
        faces = solver.contact_region_faces
        if faces.numel() == 0:
            raise RuntimeError("HOI-align SDF penetration requires a nonempty contact-region mesh")

    human_parameterization_cfg = stage_cfg.human_parameterization
    human_parameterization_mode = str(human_parameterization_cfg.mode)
    if human_parameterization_mode not in {"direct", "spline", "mlp"}:
        raise RuntimeError(f"Unsupported hoi_align.human_parameterization.mode={human_parameterization_mode!r}")
    root_translation_mode = str(human_parameterization_cfg.root_translation_mode)
    base_human_state = HumanState.from_base(
        base_smpl_params=base_smpl_params,
        device=device,
        root_translation_mode=root_translation_mode,
    )

    base_state = solver._to_internal_state(initial_state.detach())
    optimize_rotation = bool(stage_cfg.optimize.rotation) and str(cfg.optimization.object_pose.rotation.mode) != "fixed"
    optimize_translation = (
        bool(stage_cfg.optimize.translation) and str(cfg.optimization.object_pose.translation.mode) != "fixed"
    )
    optimize_joints = (
        bool(stage_cfg.optimize.articulation) and str(cfg.optimization.object_pose.articulation.mode) != "fixed"
    )
    optimize_object_scale = bool(stage_cfg.optimize.scale) and str(cfg.optimization.object_pose.scale.mode) != "fixed"
    object_state, object_params, joint_model = make_optimizable_sequence_state(
        solver,
        initial_state.detach(),
        joint_parameterization_cfg=stage_solver_cfg.joint_parameterization,
        optimize_rotation=optimize_rotation,
        optimize_translation=optimize_translation,
        optimize_joints=optimize_joints,
        optimize_object_scale=optimize_object_scale,
        initial_joint_time_model=initial_joint_time_model,
        allow_empty=True,
    )
    residual_cfg = stage_cfg.object_residual
    residual_translation_mode = str(residual_cfg.translation_mode)
    if residual_translation_mode == "fixed":
        residual_translation = None
        residual_translation_axes = torch.zeros(3, dtype=torch.float32, device=device)
    elif residual_translation_mode in {"shared_xyz", "shared_z"}:
        residual_translation = torch.nn.Parameter(torch.zeros(3, dtype=torch.float32, device=device))
        residual_translation_axes = (
            torch.ones(3, dtype=torch.float32, device=device)
            if residual_translation_mode == "shared_xyz"
            else torch.tensor([0.0, 0.0, 1.0], dtype=torch.float32, device=device)
        )
    else:
        raise RuntimeError(
            f"Unsupported hoi_align.object_residual.translation_mode={residual_translation_mode!r}"
        )
    clamp_residual_translation = bool(residual_cfg.clamp_translation)
    max_residual_translation_m = float(residual_cfg.max_translation_cm) * 0.01
    object_residual_params = [] if residual_translation is None else [residual_translation]

    if bool(stage_cfg.resume_human_refine_state):
        if initial_human_state is None:
            resume_path = Path(str(cfg.optimization.resume_global_opt_result_path)).expanduser().resolve()
            initial_human_state = load_human_refine_state(
                resume_path,
                num_frames=num_frames,
                root_translation_mode=root_translation_mode,
                device=device,
            )
    elif initial_human_state is not None:
        raise RuntimeError(
            f"{stage_name} received an initial human refine state, but "
            "stage_cfg.resume_human_refine_state is false"
        )
    root_orientation_mode = str(human_parameterization_cfg.root_orientation_mode)
    if root_orientation_mode not in {"fixed", "per_frame"}:
        raise RuntimeError("HOI-align direct human refine supports root_orientation_mode='fixed' or 'per_frame'")
    human_state_base = (
        base_human_state
        if initial_human_state is None
        else initial_human_state.with_root_modes(
            num_frames=num_frames,
            root_translation_mode=root_translation_mode,
            root_orientation_mode=root_orientation_mode,
            device=device,
        )
    )
    direct_human_state = human_parameterization_mode == "direct"
    human_state = human_state_base.make_optimizable(
        device=device,
        requires_grad_root_translation=direct_human_state and bool(stage_cfg.optimize.human_root),
        requires_grad_root_orientation=(
            direct_human_state
            and bool(stage_cfg.optimize.human_root)
            and root_orientation_mode == "per_frame"
        ),
        requires_grad_body=(
            direct_human_state
            and (bool(stage_cfg.optimize.human_body) or bool(stage_cfg.optimize.human_arm))
        ),
        requires_grad_hand=direct_human_state and bool(stage_cfg.optimize.human_hand),
    )
    human_param_groups = human_state.param_groups()
    human_time_model = None
    if human_parameterization_mode == "spline":
        human_time_model_type = HumanCubicSpline
    elif human_parameterization_mode == "mlp":
        human_time_model_type = HumanTimeMLP
    else:
        human_time_model_type = None
    if human_time_model_type is not None:
        human_time_model = human_time_model_type(
            base_state=human_state.detach(),
            cfg=human_parameterization_cfg,
            optimize_cfg=stage_cfg.optimize,
        )
        human_param_groups = human_time_model.param_groups()
    optimizer = _build_hand_object_optimizer(
        object_state=object_state,
        object_params=object_params,
        object_residual_params=object_residual_params,
        joint_model=joint_model,
        human_param_groups=human_param_groups,
        solver_cfg=stage_solver_cfg,
    )
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=max(round(stage_solver_cfg.lr_decay_step_ratio * num_iters), 1),
        gamma=stage_solver_cfg.lr_decay_gamma,
    )
    human_params = [param for group in human_param_groups.values() for param in group]
    all_params = [
        param for group in optimizer.param_groups if group["lr"] > 0.0
        for param in group["params"]
    ]

    primary_batch_inputs = prepare_hoi_primary_batch_inputs(
        solver,
        frame_inputs=frame_data,
        require_mask_center=loss_cfg.mask.center > 0.0,
        require_mask=loss_cfg.mask.value > 0.0 or loss_cfg.depth > 0.0 or loss_cfg.rgb > 0.0,
    )
    contact_active_by_frame = primary_batch_inputs["contact_active_by_frame"]
    grasp_batch_inputs = None
    if has_enabled_grasp_weights(loss_cfg.grasp):
        grasp_assets = solver.hoifhli_grasp_assets
        if str(solver.optimization_cfg.grasp.contact_assignment) in {"opposed_mesh", "opposed_mesh_contact_only"}:
            grasp_assets = grasp_assets.copy()
            dominant_joint = solver.smplx_model.lbs_weights.argmax(dim=1)
            finger_vertices = []
            for side, first_joint in (("left", 25), ("right", 40)):
                hand_joints = dominant_joint.index_select(0, grasp_assets[f"{side}_hand_vertex_ids"])
                finger_vertices.append([
                    torch.nonzero((hand_joints >= first_joint + 3 * finger) & (hand_joints < first_joint + 3 * finger + 3)).reshape(-1)
                    for finger in range(5)
                ])
            grasp_assets["finger_mesh_indices"] = finger_vertices
        grasp_batch_inputs = prepare_hoifhli_grasp_batch_inputs(
            assets=grasp_assets,
            frame_inputs=frame_data,
            grasp_cfg=solver.optimization_cfg.grasp,
            device=device,
        )
        if str(solver.optimization_cfg.grasp.contact_assignment) == "annealing":
            annealing_cfg = solver.optimization_cfg.grasp.annealing
            print(
                f"[Optimization][{stage_name}] HOI-FHLI contact assignment "
                f"candidates={int(grasp_batch_inputs['candidate_valid'].sum(dim=1).max().item())}, "
                f"points={int(solver.optimization_cfg.grasp.contact_points_per_label)}, "
                f"switch_probability={float(annealing_cfg.switch_possibility):.3f}, "
                f"temperature={float(annealing_cfg.starting_temperature):.3f}, "
                f"period={int(annealing_cfg.annealing_period)}, "
                f"decay={float(annealing_cfg.temperature_decay):.3f}"
            )
    contact_only = str(solver.optimization_cfg.grasp.contact_assignment) == "opposed_mesh_contact_only"
    if contact_only:
        if grasp_batch_inputs is None or bool(stage_cfg.optimize.human_root) or bool(stage_cfg.optimize.human_body):
            raise RuntimeError("Contact-only hand refinement requires grasp labels, fixed root, and arm-only body refinement")
        side_contact = (
            grasp_batch_inputs["contact_masks"].to(dtype=torch.float32)
            @ grasp_batch_inputs["label_sides"].to(dtype=torch.float32)
        ) > 0
        side_weight = side_contact.to(dtype=torch.float32)
        for offset in range(1, 9):
            weight = 1.0 - offset / 9.0
            side_weight[offset:] = torch.maximum(
                side_weight[offset:], side_contact[:-offset].to(dtype=torch.float32) * weight,
            )
            side_weight[:-offset] = torch.maximum(
                side_weight[:-offset], side_contact[offset:].to(dtype=torch.float32) * weight,
            )
        body_contact = torch.zeros_like(human_state_base.body_pose)
        for side, joints in enumerate(((13, 16, 18, 20), (14, 17, 19, 21))):
            for joint in joints:
                body_contact[:, 3 * (joint - 1):3 * joint] = side_weight[:, side, None]

    def current_human_state():
        state = human_time_model() if human_time_model is not None else human_state
        if not contact_only:
            return state
        return replace(
            state,
            body_pose=human_state_base.body_pose + (state.body_pose - human_state_base.body_pose) * body_contact,
            left_hand_pose=human_state_base.left_hand_pose + (state.left_hand_pose - human_state_base.left_hand_pose) * side_weight[:, :1],
            right_hand_pose=human_state_base.right_hand_pose + (state.right_hand_pose - human_state_base.right_hand_pose) * side_weight[:, 1:2],
        )

    valid_frames = _valid_hoi_align_frames(
        solver,
        frame_data,
        contact_active_by_frame,
        stage_cfg,
    )
    if not valid_frames:
        raise RuntimeError("hoi_align hand_object_refine found no frames with contact, grasp, or anchor supervision")
    human_keypoint2d_ref = None
    if loss_cfg.human_keypoint2d > 0.0:
        keypoint_cfg = cfg.optimization.human_keypoint2d
        human_keypoint2d_ref = prepare_human_keypoint2d_reference(
            solver=solver,
            sequence=sequence,
            keypoint_cfg=keypoint_cfg,
        )
        reference_uv, reference_valid, _, _ = human_keypoint2d_ref
        print(
            f"[Optimization][{stage_name}] human_keypoint2d reference joints={reference_uv.shape[1]} "
            f"loss={keypoint_cfg.loss_type} valid={int(reference_valid.sum().item())}/{reference_valid.numel()} "
            f"aggregation={keypoint_cfg.aggregation} topk_fraction={float(keypoint_cfg.topk_fraction):.3f} "
            f"topk_min_count={int(keypoint_cfg.topk_min_count)} "
            f"body_weight={float(keypoint_cfg.body_weight):.3f} "
            f"hand_weight={float(keypoint_cfg.hand_weight):.3f}"
        )
    frame_batch_size = int(stage_solver_cfg.frame_batch_size)
    if frame_batch_size <= 0:
        frame_batch_size = len(valid_frames)
    frame_batch_size = min(frame_batch_size, len(valid_frames))
    render_chunk_size = max(int(stage_solver_cfg.render_chunk_size), 1)
    frame_sampler = FrameBatchSampler(
        valid_frames,
        frame_batch_size,
        mode=str(stage_solver_cfg.frame_sampler),
        seed=int(stage_solver_cfg.frame_sampler_seed),
        device=device,
    )
    fixed_human_batch = None
    if not human_params:
        fixed_human_state = current_human_state()
        with torch.no_grad():
            fixed_human_batch = solver.forward_human_state_batch(
                base_smpl_params=base_smpl_params,
                human_state=fixed_human_state,
                frame_indices=list(range(num_frames)),
                optimize_human_body=bool(stage_cfg.optimize.human_body),
                optimize_human_arm=bool(stage_cfg.optimize.human_arm),
            )
    fixed_grasp_human_geometry = None
    if fixed_human_batch is not None and has_enabled_grasp_weights(loss_cfg.grasp):
        with torch.no_grad():
            fixed_grasp_human_geometry = compute_hoifhli_grasp_human_geometry(
                assets=solver.hoifhli_grasp_assets,
                frame_indices=torch.arange(num_frames, device=device),
                batch_inputs=grasp_batch_inputs,
                human_vertices_world=fixed_human_batch["vertices_world"],
                human_joints_world=fixed_human_batch["joints_world"],
                left_hand_pose=fixed_human_batch["params"]["left_hand_pose"],
                right_hand_pose=fixed_human_batch["params"]["right_hand_pose"],
                prior_wrist_anchor_weight=solver.optimization_cfg.grasp.prior_wrist_anchor_weight,
            )
    reference_human_vertices_world = None
    if (
        fixed_human_batch is not None
        and initial_human_state is None
        and not str(stage_cfg.object_local_contact_region.reference_result_path).strip()
        and not bool(stage_cfg.object_local_contact_region.reference_use_human_refine)
    ):
        reference_human_vertices_world = fixed_human_batch["vertices_world"]

    object_local_contact_region_anchors, resolved_contact_reference_window = (
        prepare_object_local_contact_region(
            cfg=cfg,
            solver=solver,
            sequence=sequence,
            initial_state=initial_state,
            base_state=base_state,
            base_human_state=base_human_state,
            reference_human_vertices_world=reference_human_vertices_world,
            stage_cfg=stage_cfg,
            contact_reference_window=contact_reference_window,
            stage_name=stage_name,
        )
    )
    contact_region_batch_inputs = {}
    if loss_cfg.object_local_contact_region > 0.0 and object_local_contact_region_anchors:
        contact_region_batch_inputs = prepare_object_local_contact_region_batch_inputs(
            solver=solver,
            sequence=sequence,
            anchors=object_local_contact_region_anchors,
            stage_cfg=stage_cfg,
        )
    object_local_contact_temporal_inputs = None
    if (
        loss_cfg.object_local_contact_temporal.velocity > 0.0
        or loss_cfg.object_local_contact_temporal.acceleration > 0.0
    ) and object_local_contact_region_anchors:
        object_local_contact_temporal_inputs = prepare_object_local_contact_region_temporal_inputs(
            solver=solver,
            sequence=sequence,
            object_local_contact_region_anchors=object_local_contact_region_anchors,
            stage_cfg=stage_cfg,
        )
    print(
        f"[Optimization][{stage_name}] hand_object_refine batch={frame_batch_size}/{len(valid_frames)}, "
        f"render_chunk={render_chunk_size}, sampler={frame_sampler.mode}, "
        f"object_lr={stage_solver_cfg.object_lr}, object_articulation_lr={stage_solver_cfg.object_articulation_lr}, "
        f"human_root_translation_lr={stage_solver_cfg.human_root_translation_lr}, "
        f"human_root_orientation_lr={stage_solver_cfg.human_root_orientation_lr}, "
        f"human_body_lr={stage_solver_cfg.human_body_lr}, human_hand_lr={stage_solver_cfg.human_hand_lr}"
    )

    select_best_full_sequence = bool(stage_solver_cfg.select_best_full_sequence)
    select_best_full_sequence_every = int(stage_solver_cfg.select_best_full_sequence_every)
    best_checkpoint = None
    if select_best_full_sequence:
        print(
            f"[Optimization][{stage_name}] full-sequence best checkpointing enabled "
            f"every {select_best_full_sequence_every} iter"
        )
    report_every = int(cfg.optimization.log_every)
    for iteration in range(num_iters):
        optimizer.zero_grad()
        batch_frames = frame_sampler.sample()
        human_state_iter = current_human_state()
        eval_state = _current_object_state(
            object_state,
            base_state=base_state,
            joint_model=joint_model,
            active_joints=active_joints,
            residual_translation=residual_translation,
            residual_translation_axes=residual_translation_axes,
            fixed_first_frame=str(cfg.object.source_type) == "robocasa",
        )
        temporal_terms, full_human_batch = _compute_hoi_align_temporal_terms(
            solver=solver,
            sequence=sequence,
            stage_cfg=stage_cfg,
            eval_state=eval_state,
            human_state_iter=human_state_iter,
            object_local_contact_temporal_inputs=object_local_contact_temporal_inputs,
            full_human_batch=fixed_human_batch,
        )
        batch_terms = _compute_hoi_align_frame_terms(
            solver=solver,
            sequence=sequence,
            stage_cfg=stage_cfg,
            base_state=base_state,
            eval_state=eval_state,
            human_state_iter=human_state_iter,
            batch_frames=batch_frames,
            human_keypoint2d_ref=human_keypoint2d_ref,
            contact_region_batch_inputs=contact_region_batch_inputs,
            grasp_batch_inputs=grasp_batch_inputs,
            update_grasp_assignment=True,
            fixed_grasp_human_geometry=fixed_grasp_human_geometry,
            primary_batch_inputs=primary_batch_inputs,
            contact_reference_window=resolved_contact_reference_window,
            full_human_batch=full_human_batch,
        )
        total_loss = sum_losses(batch_terms, device=device) + sum_losses(
            temporal_terms,
            device=device,
        )
        if total_loss.requires_grad:
            total_loss.backward()
        batch_terms = merge_losses(batch_terms, temporal_terms)

        if object_state.translation.grad is not None:
            object_state.translation.grad.copy_(solver.project_translation_gradient(object_state.translation.grad))
        if human_state.body_pose.grad is not None and not bool(stage_cfg.optimize.human_body):
            human_state.body_pose.grad.mul_(solver.human_arm_body_pose_mask.reshape(1, -1))
        if stage_solver_cfg.grad_clip_norm > 0.0:
            torch.nn.utils.clip_grad_norm_(all_params, max_norm=stage_solver_cfg.grad_clip_norm)
        optimizer.step()
        if clamp_residual_translation and residual_translation is not None:
            with torch.no_grad():
                residual_translation.clamp_(
                    min=-max_residual_translation_m,
                    max=max_residual_translation_m,
                )
        restore_fixed_joints(
            object_state,
            base_state=base_state,
            active_joints=active_joints,
        )
        if joint_model is None:
            project_direct_joints_to_limits_(object_state, solver)
        scheduler.step()

        report_iteration = bool(cfg.preprocess.debug_mode) and (
            iteration == 0
            or (iteration + 1) % report_every == 0
            or (iteration + 1) == num_iters
        )
        if report_iteration:
            print(
                f"[Optimization][{stage_name}] Iter {iteration + 1:03d}/"
                f"{num_iters:03d} "
                f"lr={_format_optimizer_lrs(optimizer)}, "
                f"{format_losses(batch_terms, device=device)}"
            )
        step = iteration + 1
        evaluate_checkpoint = select_best_full_sequence and (
            step % select_best_full_sequence_every == 0
            or step == num_iters
        )
        if evaluate_checkpoint:
            checkpoint_internal_state = _current_object_state(
                object_state,
                base_state=base_state,
                joint_model=joint_model,
                active_joints=active_joints,
                residual_translation=residual_translation,
                residual_translation_axes=residual_translation_axes,
                fixed_first_frame=str(cfg.object.source_type) == "robocasa",
            ).detach()
            checkpoint_human_state = current_human_state().detach()
            best_checkpoint = _evaluate_hoi_align_best_checkpoint(
                solver=solver,
                sequence=sequence,
                stage_cfg=stage_cfg,
                stage_name=stage_name,
                step=step,
                internal_state=checkpoint_internal_state,
                human_state=checkpoint_human_state,
                contact_region_batch_inputs=contact_region_batch_inputs,
                grasp_batch_inputs=grasp_batch_inputs,
                fixed_grasp_human_geometry=fixed_grasp_human_geometry,
                primary_batch_inputs=primary_batch_inputs,
                joint_model=joint_model,
                best_checkpoint=best_checkpoint,
                full_human_batch=fixed_human_batch,
            )

    if select_best_full_sequence:
        if best_checkpoint is None:
            raise RuntimeError(f"{stage_name} did not evaluate any full-sequence best checkpoints")
        (
            best_score,
            best_iteration,
            final_internal_state,
            final_human_state,
            joint_model_state,
            grasp_assignment_state,
            final_losses,
        ) = best_checkpoint
        if joint_model is not None:
            if joint_model_state is None:
                raise RuntimeError(f"{stage_name} best checkpoint is missing joint model state")
            joint_model.load_state_dict(joint_model_state)
        if grasp_assignment_state is not None:
            for name, value in grasp_assignment_state.items():
                grasp_batch_inputs[name].copy_(value)
        print(
            f"[Optimization][{stage_name}] selected full-sequence best "
            f"iter={best_iteration:03d}/{num_iters:03d} "
            f"mean_loss={best_score:.4f}"
        )
    else:
        final_internal_state = _current_object_state(
            object_state,
            base_state=base_state,
            joint_model=joint_model,
            active_joints=active_joints,
            residual_translation=residual_translation,
            residual_translation_axes=residual_translation_axes,
            fixed_first_frame=str(cfg.object.source_type) == "robocasa",
        ).detach()
        final_human_state = current_human_state().detach()
        final_losses = _compute_final_losses(
            solver=solver,
            sequence=sequence,
            eval_state=final_internal_state.detach(),
            human_state=final_human_state,
            stage_cfg=stage_cfg,
            valid_frames=list(range(len(frame_data))),
            contact_region_batch_inputs=contact_region_batch_inputs,
            grasp_batch_inputs=grasp_batch_inputs,
            fixed_grasp_human_geometry=fixed_grasp_human_geometry,
            primary_batch_inputs=primary_batch_inputs,
            full_human_batch=fixed_human_batch,
        )

    final_state = solver._export_state(final_internal_state).detach()
    if fixed_human_batch is None:
        final_human_batch = solver.forward_human_state_batch(
            base_smpl_params=base_smpl_params,
            human_state=final_human_state,
            frame_indices=list(range(num_frames)),
            optimize_human_body=bool(stage_cfg.optimize.human_body),
            optimize_human_arm=bool(stage_cfg.optimize.human_arm),
        )
    else:
        final_human_batch = fixed_human_batch
    final_human_params = {
        key: value.detach()
        for key, value in final_human_batch["params"].items()
    }
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    print(f"[Optimization][{stage_name}] timing elapsed_s={time.perf_counter() - phase_start:.3f}")
    return (
        final_state,
        final_losses,
        joint_model,
        final_human_params,
        final_human_state,
        resolved_contact_reference_window,
    )
