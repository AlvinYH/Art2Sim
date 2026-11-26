"""Plain reconstruction optimization entry."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import random

# Deterministic HOI alignment requires this before CUDA initializes cuBLAS.
if "CUBLAS_WORKSPACE_CONFIG" not in os.environ:
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf

from pipeline.reconstruction.optimization.data_loader.assets import (
    build_contact_surface_sampler,
    load_active_joint_result,
    load_object_inputs,
)
from pipeline.reconstruction.optimization.data_loader.sequence import (
    load_sequence_batch,
    load_track_batch,
)
from pipeline.reconstruction.optimization.optimize import (
    compute_sequence_losses,
    optimize_sequence,
)
from pipeline.reconstruction.optimization.hoi_align import optimize_hand_object_refine
from pipeline.reconstruction.optimization.solver.constraints import apply_initial_support_constraints
from pipeline.reconstruction.optimization.solver.fit import ArticulatedSolver
from pipeline.reconstruction.optimization.solver.joint_search import (
    run_joint_search as run_joint_search_core,
    specialize_joint_search_config,
)
from pipeline.reconstruction.optimization.tracks.active_track import (
    prepare_active_track_losses,
    surface_f0_binding_frame,
)
from pipeline.reconstruction.optimization.solver.grasp_energy import (
    has_enabled_grasp_weights,
    load_hoifhli_grasp_assets,
)
from pipeline.reconstruction.optimization.results import (
    load_optimization_resume,
    prepare_result_export,
    write_result_pt,
)
from pipeline.reconstruction.optimization.solver.state import (
    ObjectState,
    apply_joint_prefix_initial_values,
    build_sequence_state,
    enforce_rigid_pose_mode,
)
from pipeline.utils.io import flush_async_image_saves
from pipeline.utils.smplx_utils import build_smplx_model


def _set_optimization_random_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    print(f"[Optimization] random_seed={seed}")




def build_paths(args) -> dict:
    """Resolve CLI paths and output folders for one reconstruction run."""
    object_source_type = args.object_source_type
    object_source_uri = args.object_source_uri
    if not object_source_type:
        raise RuntimeError("--object_source_type is required")
    if not object_source_uri:
        raise RuntimeError("--object_source_uri is required")

    object_source_uri = Path(object_source_uri).expanduser().resolve()
    if not object_source_uri.exists():
        raise RuntimeError(f"Object source path not found: {object_source_uri}")

    video_dir = Path(args.video_dir).resolve()
    output_dir = Path(args.output).resolve() if args.output else video_dir / "output"
    output_dir.mkdir(parents=True, exist_ok=True)

    return {
        "video_dir": video_dir,
        "video_path": Path(args.video_path).resolve() if args.video_path else None,
        "object_source_type": object_source_type,
        "object_source_uri": object_source_uri,
        "output_dir": output_dir,
        "vis_dir": output_dir / "vis",
        "max_frames": args.max_frames,
        "smplx_model_path": Path(args.smplx_model_path).resolve(),
        "device": torch.device("cuda:0") if args.device == "cuda" else torch.device(args.device),
    }


def load_smplx_assets(paths: dict) -> dict:
    """Create the one shared SMPL-X model used by loading and optimization."""
    model_path = paths["smplx_model_path"]
    model, faces = build_smplx_model(str(model_path))
    model = model.to(device=paths["device"])
    model.eval()
    return {
        "model": model,
        "faces": faces,
        "model_path": model_path,
    }


def _iter_active_phase_cfgs(optimization_cfg: DictConfig):
    """Yield the phases executed by the two reconstruction stages."""
    for stage_cfg in (
        optimization_cfg.stages.object_pose_recon,
        optimization_cfg.stages.hoi_align,
    ):
        if not bool(stage_cfg.enabled):
            continue

        for phase_name in stage_cfg.phase_order:
            yield stage_cfg.phases[str(phase_name)]


def _contact_or_grasp_enabled(optimization_cfg: DictConfig) -> bool:
    """Check global and enabled-stage losses that require contact-region surface samples."""
    if (
        optimization_cfg.loss.contact > 0.0
        or optimization_cfg.loss.contact_region_topk > 0.0
        or has_enabled_grasp_weights(optimization_cfg.loss.grasp)
        or optimization_cfg.loss.object_local_contact_region > 0.0
        or optimization_cfg.loss.object_local_contact_temporal.velocity > 0.0
        or optimization_cfg.loss.object_local_contact_temporal.acceleration > 0.0
    ):
        return True
    for stage_cfg in _iter_active_phase_cfgs(optimization_cfg):
        if (
            stage_cfg.loss.contact > 0.0
            or stage_cfg.loss.contact_region_topk > 0.0
            or has_enabled_grasp_weights(stage_cfg.loss.grasp)
            or stage_cfg.loss.object_local_contact_region > 0.0
            or stage_cfg.loss.object_local_contact_temporal.velocity > 0.0
            or stage_cfg.loss.object_local_contact_temporal.acceleration > 0.0
        ):
            return True
    return False


def _grasp_enabled_anywhere(optimization_cfg: DictConfig) -> bool:
    """Check global and enabled-stage grasp terms for HOI-FHLI asset loading."""
    if has_enabled_grasp_weights(optimization_cfg.loss.grasp):
        return True
    for stage_cfg in _iter_active_phase_cfgs(optimization_cfg):
        if has_enabled_grasp_weights(stage_cfg.loss.grasp):
            return True
    return False


def _active_part_mask_cfg(optimization_cfg: DictConfig):
    """Return the one finalized part-mask target used by enabled runtime stages."""
    active = [
        stage_cfg.loss.part_mask
        for stage_cfg in _iter_active_phase_cfgs(optimization_cfg)
        if float(stage_cfg.loss.part_mask.value) > 0.0
    ]
    if not active:
        return None
    target_keys = {
        (
            str(part_cfg.link_selection),
            tuple(str(name) for name in part_cfg.link_names),
        )
        for part_cfg in active
    }
    if len(target_keys) != 1:
        raise RuntimeError("Enabled stages must use one consistent part_mask link target")
    return active[0]


def load_sequence_inputs(paths: dict, cfg: DictConfig, smplx_assets: dict) -> dict:
    """Load time-aligned tracks, human motion, masks, depth, and world/camera transforms."""
    video_dir = paths["video_dir"]
    track_model = str(cfg.preprocess.tracks.model).strip()
    if track_model not in {"tapip3d", "cotracker3"}:
        raise RuntimeError(f"Unsupported preprocess.tracks.model={track_model!r}")
    tracks_path = (video_dir / "tracks" / track_model / "tracks_2d.npz").resolve()
    track_batch = load_track_batch(tracks_path, paths["max_frames"])
    print(f"[Optimization] Tracks: T={track_batch['tracks_2d'].shape[0]}, N={track_batch['tracks_2d'].shape[1]}")
    print("[Optimization] Track format: full_sequence")

    support_plane_source = cfg.world.support.plane_source
    stage_cfgs = list(_iter_active_phase_cfgs(cfg.optimization))
    sequence = load_sequence_batch(
        paths=paths,
        cfg=cfg,
        track_batch=track_batch,
        smplx_assets=smplx_assets,
        stage_cfgs=stage_cfgs,
    )
    support_plane_offset = sequence["world"]["support_plane_offset"]
    if support_plane_offset is not None:
        print(f"[Optimization] Support plane enabled: source={support_plane_source}, offset={support_plane_offset:.6f}")
    elif bool(sequence["world"]["support"]["enabled"]):
        print(f"[Optimization] Support plane pending: source={support_plane_source}")
    return sequence


def build_solver(
    paths: dict,
    cfg: DictConfig,
    sequence: dict,
    smplx_assets: dict,
    object_ctx: dict,
    active_joints,
):
    """Bind object assets, world support data, and geometry into the differentiable solver."""
    contact_surface_required = _contact_or_grasp_enabled(cfg.optimization)
    grasp_assets = None
    if _grasp_enabled_anywhere(cfg.optimization):
        if str(cfg.optimization.grasp.object_surface).strip() != "contact_region":
            raise RuntimeError(
                "HOI-FHLI-style grasp loss requires optimization.grasp.object_surface='contact_region'"
            )
        asset_root = str(cfg.optimization.grasp.asset_root).strip()
        if not asset_root:
            raise RuntimeError(
                "HOI-FHLI-style grasp loss is enabled but optimization.grasp.asset_root is empty"
            )
        grasp_assets = load_hoifhli_grasp_assets(asset_root, device=paths["device"])
    contact_surface_sampler = None
    if contact_surface_required:
        contact_surface_sampler = build_contact_surface_sampler(
            contact_vertices_path=Path(cfg.optimization.contact.vertices_path),
            tensor_asset=object_ctx["tensor_asset"],
            contact_cfg=cfg.optimization.contact,
        )
        print(
            "[Optimization] Contact region: "
            f"surface_samples={int(contact_surface_sampler[0].shape[0])}, "
            f"source={paths['object_source_type']}"
        )

    solver = ArticulatedSolver(
        cfg=cfg,
        paths=paths,
        sequence=sequence,
        smplx_assets=smplx_assets,
        object_ctx=object_ctx,
        contact_surface_sampler=contact_surface_sampler,
        part_mask_cfg=_active_part_mask_cfg(cfg.optimization),
        active_joints=active_joints,
        grasp_assets=grasp_assets,
    )
    print(
        "[Optimization] Solver flags: "
        f"scale_mode={cfg.optimization.object_pose.scale.mode}, "
        f"hard_floor_support={solver.use_support_plane_translation}, "
        f"rotation_mode={cfg.optimization.object_pose.rotation.mode}, "
        f"translation_mode={cfg.optimization.object_pose.translation.mode}, "
        f"floor_yaw_only={solver.floor_yaw_only}, "
        f"object_pose_recon={cfg.optimization.stages.object_pose_recon.enabled}, "
        f"hoi_align={cfg.optimization.stages.hoi_align.enabled}"
    )
    return solver


def maybe_resume_global_optimization(
    *,
    paths: dict,
    cfg: DictConfig,
    sequence: dict,
    object_ctx: dict,
):
    """Resume the global sequence state from a previous result.pt if the config requests it."""
    resume_path = cfg.optimization.resume_global_opt_result_path
    if not resume_path:
        return None

    object_stage_cfg = cfg.optimization.stages.object_pose_recon
    if len(object_stage_cfg.phase_order) == 0:
        raise RuntimeError("object_pose_recon.phase_order must not be empty when resuming optimization")
    final_phase_name = str(object_stage_cfg.phase_order[-1])
    final_phase_cfg = object_stage_cfg.phases[final_phase_name]

    result_path = Path(resume_path).expanduser().resolve()
    print(f"[Optimization] Resuming global optimization state from: {result_path}")
    state, losses, joint_time_model, contact_reference_window = load_optimization_resume(
        result_path,
        init_state=object_ctx["initial_state"],
        num_frames=int(sequence["num_frames"]),
        pose_mode=cfg.object.rigid_pose_mode,
        device=paths["device"],
        joint_parameterization_cfg=final_phase_cfg.solver.joint_parameterization,
        joint_infos=object_ctx["joint_infos"],
    )
    if contact_reference_window is not None:
        print(
            "[Optimization] Resuming HOI-align contact reference window from "
            f"{result_path}: {contact_reference_window['start']}-{contact_reference_window['end']}"
        )
    return state, losses, joint_time_model, contact_reference_window


def optimize_phase(
    state: ObjectState,
    *,
    paths: dict,
    pipeline_cfg: DictConfig,
    sequence: dict,
    solver,
    active_joints,
    name: str,
    cfg: DictConfig,
    no_contact_reference_state: ObjectState,
    joint_time_model=None,
):
    """Optimize one continuous phase and return its in-memory state."""
    loss_cfg = cfg.loss
    print(
        f"[Optimization][{name}] phase weights: "
        f"contact={float(loss_cfg.contact):.4f}, "
        f"contact_region_topk={float(loss_cfg.contact_region_topk):.4f}, "
        f"part_mask={float(loss_cfg.part_mask.value):.4f}, "
        f"object_upright={float(loss_cfg.object_upright):.4f}, "
        f"support_plane={float(loss_cfg.support_plane):.4f}"
    )
    state, joint_time_model = optimize_sequence(
        paths=paths,
        cfg=pipeline_cfg,
        sequence=sequence,
        solver=solver,
        active_joints=active_joints,
        initial_state=state,
        no_contact_reference_state=no_contact_reference_state,
        initial_joint_time_model=joint_time_model,
        stage_cfg=cfg,
        stage_name=name,
    )
    state = enforce_rigid_pose_mode(state, pose_mode=str(pipeline_cfg.object.rigid_pose_mode))
    return state, joint_time_model


def _joint_search_active_indices(
    active_joints,
    *,
    joint_type: str,
) -> list[int] | None:
    """Return active type-local indices, or None when the all-joints ablation is enabled."""
    if joint_type not in {"hinge", "slider"}:
        raise RuntimeError(
            "joint_search joint_type must be 'hinge' or 'slider', "
            f"got {joint_type!r}"
        )
    if active_joints is None:
        print(f"[Optimization][JointSearch] active-joint mask disabled; searching all {joint_type} joints")
        return None

    active_mask = active_joints[joint_type]
    active_indices = [
        int(idx)
        for idx in torch.nonzero(active_mask, as_tuple=False).flatten().detach().cpu().tolist()
    ]
    if not active_indices:
        return []
    active_names = [
        str(item["joint_name"])
        for item in active_joints[f"{joint_type}_joints"]
        if bool(item["active"])
    ]
    print(
        f"[Optimization][JointSearch] active {joint_type} "
        f"indices={active_indices} names={active_names}"
    )
    return active_indices


def _joint_search_frame_indices(num_frames: int, cfg: DictConfig) -> list[int]:
    """Return the fixed-stride keyframes used by the V27D search phase."""
    frame_interval = int(cfg.frame_interval)
    if frame_interval <= 0:
        raise RuntimeError("object_pose_recon.phases.joint_search.frame_interval must be positive")
    if str(cfg.search_frame_source) != "stride":
        raise RuntimeError(
            "object_pose_recon.phases.joint_search.search_frame_source must be 'stride', "
            f"got {cfg.search_frame_source!r}"
        )
    selected = list(range(0, num_frames, frame_interval))
    print(
        "[Optimization][JointSearch] search frames "
        f"source=stride interval={frame_interval} count={len(selected)}/{num_frames} "
        f"first={selected[0]} last={selected[-1]}"
    )
    return selected


def run_joint_search(
    state: ObjectState,
    *,
    paths: dict,
    pipeline_cfg: DictConfig,
    sequence: dict,
    solver,
    active_joints,
    cfg: DictConfig,
    joint_type: str,
) -> ObjectState:
    """Run the common grid/DP search for one articulated joint type."""
    search_joint_indices = _joint_search_active_indices(
        active_joints,
        joint_type=joint_type,
    )
    if search_joint_indices == []:
        print(f"[Optimization][JointSearch] no active {joint_type} joints; skipping search")
        return state
    if solver.joint_limits is None:
        raise RuntimeError("Joint search requires asset joint limits")

    search_cfg = specialize_joint_search_config(cfg, joint_type=joint_type)
    initial_state = state.detach()

    active_tracks = prepare_active_track_losses(
        solver=solver,
        state0=state,
        sequence=sequence,
        active_joints=active_joints,
        stage_cfg=search_cfg,
    )
    surface_f0_binding_frame_index = surface_f0_binding_frame(active_tracks)
    if str(pipeline_cfg.object.source_type) == "robocasa":
        surface_f0_binding_frame_index = max(surface_f0_binding_frame_index, 1)
    if "track_3d" in active_tracks:
        track3d = active_tracks["track_3d"]
        if str(track3d["mode"]) == "surface_f0":
            print(
                "[Optimization] fullmask_track_3d "
                f"selected={int(track3d['track_indices'].numel())} scope=active_link "
                f"joint_type={joint_type} binding_frame={int(track3d['canonical_bind_frame'])} "
                f"value={float(track3d['value']):.4g}; "
                "fixed CAD-surface points predicted by FK"
            )
        elif str(track3d["mode"]) == "ref_transform":
            reference_frames = track3d["reference_frames"].detach().cpu().tolist()
            print(
                "[Optimization] ref_transform_track_3d "
                f"selected={int(track3d['track_indices'].numel())} scope=active_link "
                f"joint_type={joint_type} refs={reference_frames} "
                f"reference_q_mode={track3d['reference_q_mode']} "
                f"value={float(track3d['value']):.4g}"
            )
        else:
            raise RuntimeError(f"Unsupported active track mode: {track3d['mode']!r}")
    if joint_type == "slider":
        print(f"[Optimization][SliderSearch] mask objective={search_cfg.loss.mask.type}")
    search_frame_indices = _joint_search_frame_indices(int(sequence["num_frames"]), search_cfg)
    if surface_f0_binding_frame_index > 0:
        search_frame_indices = [
            frame_idx for frame_idx in search_frame_indices if frame_idx >= surface_f0_binding_frame_index
        ]
        print(
            "[Optimization][JointSearch] surface_f0 delayed binding: "
            f"skipping frames [0, {surface_f0_binding_frame_index}) and fixing active joints to q_init"
        )
    refined_joint_values = run_joint_search_core(
        solver=solver,
        state=state,
        sequence=sequence,
        joint_search_cfg=search_cfg,
        joint_type=joint_type,
        search_joint_indices=search_joint_indices,
        search_frame_indices=search_frame_indices,
        active_tracks=active_tracks,
    )

    state = initial_state.with_joints(
        hinge=refined_joint_values if joint_type == "hinge" else initial_state.hinge,
        slider=refined_joint_values if joint_type == "slider" else initial_state.slider,
    )
    state = apply_joint_prefix_initial_values(
        state,
        initial_state=initial_state,
        active_joints=active_joints,
        end_frame=surface_f0_binding_frame_index,
    )
    return state


def run_object_pose_recon(
    state: ObjectState,
    *,
    paths: dict,
    cfg: DictConfig,
    sequence: dict,
    solver,
    active_joints,
):
    """Run the configured phases of object pose reconstruction."""
    stage_cfg = cfg.optimization.stages.object_pose_recon
    phase_names = [str(name) for name in stage_cfg.phase_order]
    if not phase_names:
        raise RuntimeError("object_pose_recon.phase_order must not be empty")

    joint_time_model = None
    no_contact_reference_state = state.detach()
    for phase_name in phase_names:
        phase_cfg = stage_cfg.phases[phase_name]

        if phase_name == "joint_search":
            state = run_joint_search(
                state,
                paths=paths,
                pipeline_cfg=cfg,
                sequence=sequence,
                solver=solver,
                active_joints=active_joints,
                cfg=phase_cfg,
                joint_type="hinge",
            )
            # Joint search replaces the trajectory with direct joint values.
            joint_time_model = None
        elif phase_name in {"joint_warm_start", "joint_refine", "active_part_refine"}:
            state, joint_time_model = optimize_phase(
                state,
                paths=paths,
                pipeline_cfg=cfg,
                sequence=sequence,
                solver=solver,
                active_joints=active_joints,
                name=phase_name,
                cfg=phase_cfg,
                no_contact_reference_state=no_contact_reference_state,
                joint_time_model=joint_time_model,
            )
        else:
            raise RuntimeError(f"Unsupported object_pose_recon phase: {phase_name!r}")

    slider_search_cfg = stage_cfg.phases.joint_search
    if bool(slider_search_cfg.slider_search.enabled):
        state = run_joint_search(
            state,
            paths=paths,
            pipeline_cfg=cfg,
            sequence=sequence,
            solver=solver,
            active_joints=active_joints,
            cfg=slider_search_cfg,
            joint_type="slider",
        )
        # Grid search writes a direct trajectory, just as the hinge phase does.
        joint_time_model = None

    losses = compute_sequence_losses(
        solver,
        state,
        sequence["frames"],
        stage_cfg=phase_cfg,
    )

    return state, losses, joint_time_model


def run_hoi_align(
    state: ObjectState,
    *,
    paths: dict,
    cfg: DictConfig,
    sequence: dict,
    solver,
    active_joints,
    joint_time_model,
    contact_reference_window: dict[str, object] | None,
):
    """Run the configured phases of human-object alignment."""
    stage_cfg = cfg.optimization.stages.hoi_align
    phase_names = [str(name) for name in stage_cfg.phase_order]
    if not phase_names:
        raise RuntimeError("hoi_align.phase_order must not be empty")

    if str(cfg.optimization.grasp.contact_assignment) == "opposed_mesh_contact_only":
        contact_masks = [frame["hand_contact_mask"] for frame in sequence["frames"]]
        if any(mask is None for mask in contact_masks):
            raise RuntimeError("Contact-only HOI alignment requires contact labels for every frame")
        if not any(bool(mask.any().item()) for mask in contact_masks):
            print("[Optimization] No labeled contact frames; keeping the first-stage result")
            losses = torch.zeros(len(contact_masks), dtype=torch.float32, device=solver.device)
            return state, losses, joint_time_model, None, None, contact_reference_window

    _set_optimization_random_seed(int(stage_cfg.random_seed))
    human_params_override = None
    human_refine_state = None

    deterministic = any(float(stage_cfg.phases[name].loss.sdf_pen) > 0.0 for name in phase_names)
    previous_deterministic = torch.are_deterministic_algorithms_enabled()
    previous_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    if deterministic:
        if solver.device.type == "cuda" and (
            "CUBLAS_WORKSPACE_CONFIG" not in os.environ
            or os.environ["CUBLAS_WORKSPACE_CONFIG"] not in {":4096:8", ":16:8"}
        ):
            raise RuntimeError("SDF HOI Align requires CUBLAS_WORKSPACE_CONFIG=:4096:8 before starting Python")
        torch.use_deterministic_algorithms(True)
    try:
        for phase_name in phase_names:
            phase_cfg = stage_cfg.phases[phase_name]
            (
                state,
                losses,
                joint_time_model,
                human_params_override,
                human_refine_state,
                contact_reference_window,
            ) = optimize_hand_object_refine(
                cfg=cfg,
                sequence=sequence,
                solver=solver,
                active_joints=active_joints,
                initial_state=state,
                initial_joint_time_model=joint_time_model,
                initial_human_state=(
                    human_refine_state if bool(phase_cfg.resume_human_refine_state) else None
                ),
                contact_reference_window=contact_reference_window,
                stage_cfg=phase_cfg,
                stage_name=phase_name,
            )
            state = enforce_rigid_pose_mode(state, pose_mode=str(cfg.object.rigid_pose_mode))
    finally:
        if deterministic:
            torch.use_deterministic_algorithms(previous_deterministic, warn_only=previous_warn_only)

    return (
        state,
        losses,
        joint_time_model,
        human_params_override,
        human_refine_state,
        contact_reference_window,
    )


def run_optimization_from_config(args, cfg: DictConfig) -> None:
    """Run the full optimization pipeline in one Python process."""
    for name, value, allowed in [
        ("optimization.object_pose.rotation.mode", cfg.optimization.object_pose.rotation.mode, {"fixed", "yaw_only", "full_so3"}),
        ("optimization.object_pose.translation.mode", cfg.optimization.object_pose.translation.mode, {"fixed", "full_xyz", "ground_support"}),
        ("optimization.object_pose.scale.mode", cfg.optimization.object_pose.scale.mode, {"fixed", "log_scale", "linear"}),
        ("optimization.object_pose.scale.axes", cfg.optimization.object_pose.scale.axes, {"uniform", "xyz"}),
        ("optimization.object_pose.articulation.mode", cfg.optimization.object_pose.articulation.mode, {"fixed", "direct", "bounded"}),
        ("optimization.solver.frame_sampler", cfg.optimization.solver.frame_sampler, {"random", "epoch_shuffle"}),
        ("optimization.loss.object_upright_target", cfg.optimization.loss.object_upright_target, {"support_plane", "world_z"}),
        ("object.rigid_pose_mode", cfg.object.rigid_pose_mode, {"fixed", "free"}),
    ]:
        if value not in allowed:
            raise RuntimeError(f"{name} must be one of {sorted(allowed)}, got: {value!r}")
    if cfg.optimization.loss.object_upright_margin_deg < 0.0:
        raise RuntimeError(
            "optimization.loss.object_upright_margin_deg must be non-negative, "
            f"got: {cfg.optimization.loss.object_upright_margin_deg!r}"
        )
    if not bool(cfg.preprocess.object_init.enabled):
        raise RuntimeError("preprocess.object_init.enabled must be true")
    support_geometry = cfg.world.support.geometry_type
    support_plane_source = cfg.world.support.plane_source
    if support_geometry == "":
        if support_plane_source != "":
            raise RuntimeError("world.support.geometry_type='' requires world.support.plane_source=''")
    elif support_geometry == "plane":
        if support_plane_source not in {"floor", "fp_init_bottom"}:
            raise RuntimeError(
                "world.support.geometry_type='plane' requires world.support.plane_source "
                f"to be 'floor' or 'fp_init_bottom', got {support_plane_source!r}"
            )
        if support_plane_source == "fp_init_bottom" and cfg.preprocess.object_init.method != "foundation_pose":
            raise RuntimeError("world.support.plane_source='fp_init_bottom' requires object_init.method='foundation_pose'")
    else:
        raise RuntimeError(f"Unsupported world.support.geometry_type: {support_geometry!r}")
    if (
        cfg.optimization.object_pose.rotation.mode == "yaw_only"
        or cfg.optimization.object_pose.translation.mode == "ground_support"
    ) and support_geometry != "plane":
        raise RuntimeError(
            "optimization.object_pose requests support-plane DOFs, "
            "but world.support.geometry_type is not 'plane'"
        )
    _set_optimization_random_seed(int(cfg.optimization.solver.random_seed))

    # 1. Load sequence observations and object asset.
    paths = build_paths(args)
    paths["pose_mode"] = cfg.object.rigid_pose_mode
    smplx_assets = load_smplx_assets(paths)
    sequence = load_sequence_inputs(paths, cfg, smplx_assets)
    object_ctx = load_object_inputs(paths, sequence)
    object_ctx["initial_state"] = apply_initial_support_constraints(
        object_ctx["initial_state"],
        tensor_asset=object_ctx["tensor_asset"],
        support_vertex_indices=object_ctx["support_vertex_indices"],
        world=sequence["world"],
        object_pose_cfg=cfg.optimization.object_pose,
    )

    # 2. Bind active articulation DOFs and construct the solver.
    active_joints = load_active_joint_result(
        video_dir=paths["video_dir"],
        device=paths["device"],
        use_active_joints=bool(cfg.optimization.use_active_joints),
        object_ctx=object_ctx,
    )
    solver = build_solver(
        paths,
        cfg,
        sequence,
        smplx_assets,
        object_ctx,
        active_joints,
    )
    print(
        f"[Optimization] Optimizing {sequence['num_frames']} frames "
        f"(pose_mode={cfg.object.rigid_pose_mode}) ..."
    )
    camera, smpl_incam, smpl_global = prepare_result_export(paths)

    # 3. Reconstruct the object in one fixed multi-phase stage, or resume a completed stage.
    resumed = maybe_resume_global_optimization(
        paths=paths,
        cfg=cfg,
        sequence=sequence,
        object_ctx=object_ctx,
    )
    if resumed is None:
        if not bool(cfg.optimization.stages.object_pose_recon.enabled):
            raise RuntimeError(
                "object_pose_recon must be enabled when optimization.resume_global_opt_result_path is null"
            )
        state = build_sequence_state(
            object_ctx["initial_state"],
            num_frames=int(sequence["num_frames"]),
            pose_mode=cfg.object.rigid_pose_mode,
            device=paths["device"],
            scale_axes=cfg.optimization.object_pose.scale.axes,
        ).detach()
        state, losses, joint_time_model = run_object_pose_recon(
            state,
            paths=paths,
            cfg=cfg,
            sequence=sequence,
            solver=solver,
            active_joints=active_joints,
        )
        write_result_pt(
            paths["output_dir"] / "result_object_pose_recon.pt",
            paths,
            cfg,
            sequence,
            object_ctx,
            state,
            camera=camera,
            smpl_incam_base=smpl_incam,
            smpl_global_base=smpl_global,
            losses=losses,
            stage_name="object_pose_recon",
            joint_time_model=joint_time_model,
        )
        resumed_contact_reference_window = None
    else:
        state, losses, joint_time_model, resumed_contact_reference_window = resumed
    human_params_override = None
    human_refine_state = None
    hoi_align_contact_reference_window: dict[str, object] | None = resumed_contact_reference_window

    if bool(cfg.optimization.stages.hoi_align.enabled):
        (
            state,
            losses,
            joint_time_model,
            human_params_override,
            human_refine_state,
            hoi_align_contact_reference_window,
        ) = run_hoi_align(
            state,
            paths=paths,
            cfg=cfg,
            sequence=sequence,
            solver=solver,
            active_joints=active_joints,
            joint_time_model=joint_time_model,
            contact_reference_window=hoi_align_contact_reference_window,
        )
        write_result_pt(
            paths["output_dir"] / "result_hoi_align.pt",
            paths,
            cfg,
            sequence,
            object_ctx,
            state,
            camera=camera,
            smpl_incam_base=smpl_incam,
            smpl_global_base=smpl_global,
            losses=losses,
            stage_name="hoi_align",
            joint_time_model=joint_time_model,
            human_params_override=human_params_override,
            human_refine_state=human_refine_state,
            contact_reference_window=hoi_align_contact_reference_window,
        )

    result_path = write_result_pt(
        paths["output_dir"] / "result.pt",
        paths,
        cfg,
        sequence,
        object_ctx,
        state,
        camera=camera,
        smpl_incam_base=smpl_incam,
        smpl_global_base=smpl_global,
        losses=losses,
        stage_name="final",
        joint_time_model=joint_time_model,
        human_params_override=human_params_override,
        human_refine_state=human_refine_state,
        contact_reference_window=hoi_align_contact_reference_window,
    )

    all_losses = losses.detach().cpu().numpy().astype(np.float64, copy=False)
    if bool(cfg.preprocess.debug_mode) and bool(cfg.optimization.vis.save_stages):
        flush_async_image_saves()
    print(
        f"\n[Optimization] wrote {result_path}\n"
        f"  world_ground_offset={sequence['world']['ground_offset']:.6f}, losses mean={all_losses.mean():.4f}\n\n[Optimization] Done."
    )


def main() -> None:
    """Run one optimization case from an explicit resolved config file."""
    parser = argparse.ArgumentParser(description="Articulated reconstruction optimization")
    parser.add_argument("--video_dir", required=True)
    parser.add_argument("--video_path", default="")
    parser.add_argument("--object_source_type", default="")
    parser.add_argument("--object_source_uri", default="")
    parser.add_argument("--output", default=None)
    parser.add_argument("--max_frames", type=int, default=None)
    parser.add_argument("--config", required=True)
    parser.add_argument("--smplx_model_path", default="ckpts/body_model/smplx/SMPLX_NEUTRAL.npz")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    cfg = OmegaConf.load(args.config)
    OmegaConf.set_struct(cfg, True)
    run_optimization_from_config(args, cfg)


if __name__ == "__main__":
    main()
