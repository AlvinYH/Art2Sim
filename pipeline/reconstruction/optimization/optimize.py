"""Articulated-object sequence optimization."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch

from pipeline.reconstruction.optimization.solver.losses import (
    LossTerms,
    merge_losses,
    compute_batched_penetration_losses_kaolin,
    compute_full_sequence_joint_smooth_loss,
    compute_frame_losses,
    compute_no_contact_articulation_loss,
    format_losses,
    has_frame_supervision,
    losses_to_float_dict,
    scale_losses,
    sum_losses,
)
from pipeline.reconstruction.optimization.params import JointTimeMLP
from pipeline.reconstruction.optimization.solver.state import (
    ObjectState,
    apply_joint_prefix_initial_values,
    apply_joint_optimization_mask,
    build_sequence_state,
    clone_optim_tensor,
    restore_fixed_joints,
    restore_joint_prefix_initial_values,
)
from pipeline.reconstruction.optimization.tracks.active_track import (
    compute_active_track_losses,
    prepare_active_track_losses,
    surface_f0_binding_frame,
)


def _joint_limit_tensors_for_time_mlp(
    solver,
    *,
    hinge: torch.Tensor,
    slider: torch.Tensor,
    enabled: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    if not enabled:
        return None, None

    hinge_limits: list[tuple[float, float]] = []
    slider_limits: list[tuple[float, float]] = []
    for joint_info, bounds in zip(solver.joint_infos, solver.joint_limits):
        if bounds is None:
            raise RuntimeError(f"Joint {joint_info['joint_name']} has no asset limits for MLP constraints")
        lower, upper = float(bounds[0]), float(bounds[1])
        joint_type = str(joint_info["joint_type"])
        if joint_type == "hinge":
            hinge_limits.append((lower, upper))
        elif joint_type == "slider":
            slider_limits.append((lower, upper))
        else:
            raise RuntimeError(f"Unsupported joint type for MLP joint-limit constraints: {joint_type!r}")

    if len(hinge_limits) != int(hinge.shape[1]):
        raise RuntimeError(
            "MLP hinge limit count mismatch: "
            f"limits={len(hinge_limits)} hinge_shape={tuple(hinge.shape)}"
        )
    if len(slider_limits) != int(slider.shape[1]):
        raise RuntimeError(
            "MLP slider limit count mismatch: "
            f"limits={len(slider_limits)} slider_shape={tuple(slider.shape)}"
        )

    hinge_tensor = torch.tensor(hinge_limits, device=hinge.device, dtype=hinge.dtype).reshape(-1, 2)
    slider_tensor = torch.tensor(slider_limits, device=slider.device, dtype=slider.dtype).reshape(-1, 2)
    return hinge_tensor, slider_tensor


def _make_sequence_optimizer(
    params: list[torch.Tensor],
    *,
    joint_model: JointTimeMLP | None,
    base_lr: float,
    joint_parameterization_cfg,
) -> torch.optim.Optimizer:
    if joint_model is None:
        return torch.optim.Adam([{"params": params, "lr": base_lr, "name": "sequence_state"}], lr=base_lr)

    joint_params = [param for param in joint_model.parameters() if param.requires_grad]
    joint_param_ids = {id(param) for param in joint_params}
    base_params = [param for param in params if id(param) not in joint_param_ids]
    param_groups: list[dict[str, object]] = []
    if base_params:
        param_groups.append({"params": base_params, "lr": float(base_lr), "name": "sequence_state"})
    if joint_params:
        param_groups.append(
            {
                "params": joint_params,
                "lr": float(joint_parameterization_cfg.mlp.lr),
                "name": "joint_time_mlp",
            }
        )
    return torch.optim.Adam(param_groups, lr=base_lr)


def _format_optimizer_lrs(optimizer: torch.optim.Optimizer) -> str:
    if len(optimizer.param_groups) == 1:
        return f"{optimizer.param_groups[0]['lr']:.4f}"
    parts = []
    for idx, group in enumerate(optimizer.param_groups):
        name = str(group["name"])
        parts.append(f"{name}={float(group['lr']):.4f}")
    return ",".join(parts)


def make_optimizable_sequence_state(
    solver,
    state: ObjectState,
    *,
    joint_parameterization_cfg,
    optimize_rotation: bool,
    optimize_translation: bool,
    optimize_joints: bool,
    optimize_object_scale: bool,
    initial_joint_time_model: JointTimeMLP | None = None,
    allow_empty: bool = False,
) -> tuple[ObjectState, list[torch.Tensor], JointTimeMLP | None]:
    """Create the trainable sequence state and joint trajectory model."""
    # Yaw-only rotation stays on the support plane.
    internal = solver._to_internal_state(state)
    rotation = clone_optim_tensor(internal.rotation, requires_grad=optimize_rotation, device=solver.device)
    translation = clone_optim_tensor(internal.translation, requires_grad=optimize_translation, device=solver.device)

    joint_mode = joint_parameterization_cfg.mode
    if joint_mode not in {"direct", "mlp"}:
        raise RuntimeError(f"Unsupported optimization.solver.joint_parameterization.mode={joint_mode!r}")

    joint_model: JointTimeMLP | None = None
    if optimize_joints and joint_mode == "mlp" and (internal.hinge.numel() > 0 or internal.slider.numel() > 0):
        hinge = clone_optim_tensor(internal.hinge, requires_grad=False, device=solver.device)
        slider = clone_optim_tensor(internal.slider, requires_grad=False, device=solver.device)
        mlp_cfg = joint_parameterization_cfg.mlp
        constrain_to_joint_limits = bool(mlp_cfg.constrain_to_joint_limits)
        hinge_limits, slider_limits = _joint_limit_tensors_for_time_mlp(
            solver,
            hinge=hinge,
            slider=slider,
            enabled=constrain_to_joint_limits,
        )

        if initial_joint_time_model is None:
            joint_model = JointTimeMLP(
                base_state=internal.with_joints(hinge=hinge, slider=slider),
                cfg=mlp_cfg,
                hinge_limits=hinge_limits,
                slider_limits=slider_limits,
            ).to(device=solver.device)
        else:
            joint_model = initial_joint_time_model.to(device=solver.device)
            joint_model.train()

            if bool(joint_model.constrain_to_joint_limits) != constrain_to_joint_limits:
                raise RuntimeError(
                    "Serialized joint_time_model constrain_to_joint_limits does not match "
                    "optimization.solver.joint_parameterization.constrain_to_joint_limits"
                )
            with torch.no_grad():
                hinge_check, slider_check = joint_model()

            if tuple(hinge_check.shape) != tuple(hinge.shape) or tuple(slider_check.shape) != tuple(slider.shape):
                raise RuntimeError(
                    "Initial joint_time_model output shape does not match the optimization state: "
                    f"model hinge={tuple(hinge_check.shape)} slider={tuple(slider_check.shape)}; "
                    f"state hinge={tuple(hinge.shape)} slider={tuple(slider.shape)}"
                )

        for param in joint_model.parameters():
            param.requires_grad_(bool(optimize_joints))
    else:
        hinge = clone_optim_tensor(
            internal.hinge,
            requires_grad=optimize_joints and internal.hinge.numel() > 0,
            device=solver.device,
        )
        slider = clone_optim_tensor(
            internal.slider,
            requires_grad=optimize_joints and internal.slider.numel() > 0,
            device=solver.device,
        )

    scale = clone_optim_tensor(internal.scale, requires_grad=optimize_object_scale, device=solver.device)

    params = [value for value in (rotation, translation, hinge, slider, scale) if value.requires_grad]
    if joint_model is not None and optimize_joints:
        params.extend([param for param in joint_model.parameters() if param.requires_grad])
    if not params and not allow_empty:
        raise RuntimeError("No optimizable tensors were selected for sequence optimization")

    optimizable_state = ObjectState(
        rotation=rotation,
        translation=translation,
        hinge=hinge,
        slider=slider,
        scale=scale,
    )
    return optimizable_state, params, joint_model


class FrameBatchSampler:
    """Sample supervised frames in random or shuffled-epoch order."""

    def __init__(
        self,
        valid_frames: list[int],
        frame_batch_size: int,
        *,
        mode: str,
        seed: int,
        device: torch.device,
    ) -> None:
        self.valid_frames = list(valid_frames)
        self.frame_batch_size = int(frame_batch_size)
        self.mode = str(mode).strip().lower()
        self.device = device
        self.generator = torch.Generator(device=device)
        self.generator.manual_seed(int(seed))
        self._perm: torch.Tensor | None = None
        self._cursor = 0

        if self.mode not in {"random", "epoch_shuffle"}:
            raise RuntimeError(
                "optimization.solver.frame_sampler must be 'random' or 'epoch_shuffle', "
                f"got: {mode!r}"
            )

    def _reshuffle(self) -> None:
        self._perm = torch.randperm(len(self.valid_frames), device=self.device, generator=self.generator)
        self._cursor = 0

    def _sample_epoch_shuffle(self) -> list[int]:
        batch_indices: list[int] = []
        target_size = min(self.frame_batch_size, len(self.valid_frames))

        # Start a new shuffle when the current pass cannot fill the batch.
        while len(batch_indices) < target_size:
            if self._perm is None or self._cursor >= len(self.valid_frames):
                self._reshuffle()

            assert self._perm is not None
            take = min(target_size - len(batch_indices), len(self.valid_frames) - self._cursor)
            if take <= 0:
                continue

            chunk = self._perm[self._cursor:self._cursor + take]
            batch_indices.extend(int(idx) for idx in chunk.tolist())
            self._cursor += take

        return [self.valid_frames[idx] for idx in batch_indices]

    def sample(self) -> list[int]:
        if self.frame_batch_size <= 0 or self.frame_batch_size >= len(self.valid_frames):
            return self.valid_frames
        if self.mode == "random":
            perm = torch.randperm(len(self.valid_frames), device=self.device, generator=self.generator)
            return [self.valid_frames[int(idx)] for idx in perm[: self.frame_batch_size].tolist()]

        return self._sample_epoch_shuffle()


def iter_frame_chunks(frame_indices: list[int], chunk_size: int):
    """Yield frame batches that fit in rendering memory."""
    chunk_size = max(int(chunk_size), 1)

    for chunk_start in range(0, len(frame_indices), chunk_size):
        yield frame_indices[chunk_start:chunk_start + chunk_size]


def _resolve_frame_indices(value, *, num_frames: int) -> list[int] | None:
    if value is None:
        return None

    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise RuntimeError("optimization.solver.frame_indices must be null or a list of integers")

    raw_values = list(value)
    if not raw_values:
        raise RuntimeError("optimization.solver.frame_indices must not be an empty list; use null for all frames")

    frame_indices: list[int] = []
    seen: set[int] = set()
    for item in raw_values:
        if isinstance(item, bool) or not isinstance(item, (int, np.integer)):
            raise RuntimeError(
                "optimization.solver.frame_indices must contain only integers, "
                f"got {item!r}"
            )

        frame_idx = int(item)
        if frame_idx < 0 or frame_idx >= num_frames:
            raise RuntimeError(
                f"optimization.solver.frame_indices contains out-of-range frame {frame_idx}; "
                f"valid range is [0, {num_frames - 1}]"
            )

        if frame_idx not in seen:
            seen.add(frame_idx)
            frame_indices.append(frame_idx)

    return sorted(frame_indices)


def _expand_frame_span(start: int, end: int, *, num_frames: int, min_frames: int) -> tuple[int, int]:
    if num_frames <= 0:
        raise RuntimeError("Cannot expand frame span for empty sequence")
    start = max(0, min(int(start), num_frames - 1))
    end = max(0, min(int(end), num_frames - 1))
    if end < start:
        start, end = end, start
    target = max(int(min_frames), 1)
    while end - start + 1 < target and (start > 0 or end < num_frames - 1):
        if start > 0:
            start -= 1
        if end - start + 1 >= target:
            break
        if end < num_frames - 1:
            end += 1
    return start, end


def _dilate_frame_mask(mask: torch.Tensor, radius: int) -> torch.Tensor:
    """Extend selected frames to their temporal neighbors."""
    if mask.ndim != 1:
        raise RuntimeError(f"Temporal frame mask must have shape (T,), got {tuple(mask.shape)}")
    if int(radius) <= 0:
        return mask
    padded = torch.nn.functional.max_pool1d(
        mask.to(dtype=torch.float32).reshape(1, 1, -1),
        kernel_size=2 * int(radius) + 1,
        stride=1,
        padding=int(radius),
    ).reshape(-1)
    return padded > 0.0


def _active_frame_sampling_mask_from_frames(
    frame_data: list[dict[str, object]],
    *,
    device: torch.device,
    sampling_cfg,
) -> torch.Tensor:
    """Select frames with contact or visible object motion."""
    source = str(sampling_cfg.source).strip()

    contact_active = _contact_active_mask_from_frames(frame_data, device=device)
    contact_active = _dilate_frame_mask(contact_active, int(sampling_cfg.contact_dilation_frames))
    motion_active = _mask_motion_active_mask_from_frames(
        frame_data,
        device=device,
        threshold=float(sampling_cfg.mask_motion_threshold),
    )
    motion_active = _dilate_frame_mask(motion_active, int(sampling_cfg.mask_motion_dilation_frames))

    if source == "mask_motion":
        active = motion_active
    elif source == "contact":
        active = contact_active
    elif source == "contact_or_mask_motion":
        active = torch.logical_or(contact_active, motion_active)
    elif source == "contact_and_mask_motion":
        active = torch.logical_and(contact_active, motion_active)
    else:
        raise RuntimeError(
            "optimization.solver.active_frame_sampling.source must be "
            f"'mask_motion', 'contact', 'contact_or_mask_motion', or 'contact_and_mask_motion', got {source!r}"
        )

    active_indices = torch.nonzero(active, as_tuple=False).reshape(-1).detach().cpu().numpy().astype(np.int64)
    if active_indices.size == 0:
        raise RuntimeError(
            "optimization.solver.active_frame_sampling produced no active frames; "
            "adjust mask_motion_threshold/contact source or disable active_frame_sampling"
        )
    start = int(active_indices[0]) - int(sampling_cfg.pre_pad)
    end = int(active_indices[-1]) + int(sampling_cfg.post_pad)
    start, end = _expand_frame_span(
        start,
        end,
        num_frames=len(frame_data),
        min_frames=int(sampling_cfg.min_frames),
    )
    span_mask = torch.zeros((len(frame_data),), dtype=torch.bool, device=device)
    span_mask[start:end + 1] = True
    return span_mask


def _contact_active_mask_from_frames(frame_data: list[dict[str, object]], *, device: torch.device) -> torch.Tensor:
    """Mark frames with hand-object contact."""
    values: list[bool] = []

    for frame_inputs in frame_data:
        hand_contact_mask = frame_inputs["hand_contact_mask"]
        if hand_contact_mask is None:
            values.append(False)
        else:
            values.append(bool(hand_contact_mask.reshape(-1).any().item()))

    return torch.as_tensor(values, dtype=torch.bool, device=device)


def _mask_motion_active_mask_from_frames(
    frame_data: list[dict[str, object]],
    *,
    device: torch.device,
    threshold: float,
) -> torch.Tensor:
    """Mark frames where the object mask changes enough."""
    if float(threshold) <= 0.0:
        return torch.zeros((len(frame_data),), dtype=torch.bool, device=device)

    motion = torch.zeros((len(frame_data),), dtype=torch.bool, device=device)
    prev_mask = None

    for frame_idx, frame_inputs in enumerate(frame_data):
        mask_gt = frame_inputs["mask_gt"]
        if mask_gt is None:
            prev_mask = None
            continue
        cur_mask = mask_gt.to(device=device) > 0.5
        if prev_mask is not None:
            changed = torch.logical_xor(cur_mask, prev_mask).to(dtype=torch.float32).sum()
            union = torch.logical_or(cur_mask, prev_mask).to(dtype=torch.float32).sum().clamp_min(1.0)
            motion[frame_idx] = (changed / union) > float(threshold)
        prev_mask = cur_mask

    return motion


def _build_no_contact_static_weights(
    frame_data: list[dict[str, object]],
    *,
    device: torch.device,
    loss_cfg,
) -> torch.Tensor:
    """Weight frames where the object's articulation should stay still."""
    contact_active = _contact_active_mask_from_frames(frame_data, device=device)
    contact_active = _dilate_frame_mask(contact_active, int(loss_cfg.contact_dilation_frames))

    source = str(loss_cfg.source).strip()
    if source == "mask_motion":
        motion_active = _mask_motion_active_mask_from_frames(
            frame_data,
            device=device,
            threshold=float(loss_cfg.mask_motion_threshold),
        )
        release_mask = _dilate_frame_mask(motion_active, int(loss_cfg.mask_motion_dilation_frames))
    elif source == "contact":
        release_mask = contact_active
    elif source == "contact_and_mask_motion":
        motion_active = _mask_motion_active_mask_from_frames(
            frame_data,
            device=device,
            threshold=float(loss_cfg.mask_motion_threshold),
        )
        motion_active = _dilate_frame_mask(motion_active, int(loss_cfg.mask_motion_dilation_frames))
        release_mask = torch.logical_and(contact_active, motion_active)
    elif source == "contact_or_mask_motion":
        motion_active = _mask_motion_active_mask_from_frames(
            frame_data,
            device=device,
            threshold=float(loss_cfg.mask_motion_threshold),
        )
        motion_active = _dilate_frame_mask(motion_active, int(loss_cfg.mask_motion_dilation_frames))
        release_mask = torch.logical_or(contact_active, motion_active)
    else:
        raise RuntimeError(
            "optimization.loss.no_contact_articulation.source must be "
            f"'mask_motion', 'contact', 'contact_and_mask_motion', or 'contact_or_mask_motion', got {source!r}"
        )

    return (~release_mask).to(dtype=torch.float32)


def _validate_no_contact_articulation(
    loss_cfg,
    *,
    state: ObjectState,
    optimize_joints: bool,
) -> None:
    """Validate the no-contact articulation loss settings."""
    anchor_weight = float(loss_cfg.anchor_weight)
    velocity_weight = float(loss_cfg.velocity_weight)

    if anchor_weight < 0.0 or velocity_weight < 0.0:
        raise RuntimeError("no_contact_articulation weights must be non-negative")
    if anchor_weight == 0.0 and velocity_weight == 0.0:
        raise RuntimeError(
            "no_contact_articulation.enabled=true requires a positive anchor_weight or velocity_weight"
        )

    if float(loss_cfg.hinge_deadzone_deg) < 0.0 or float(loss_cfg.slider_deadzone_cm) < 0.0:
        raise RuntimeError("no_contact_articulation deadzones must be non-negative")

    if state.hinge.numel() == 0 and state.slider.numel() == 0:
        raise RuntimeError("no_contact_articulation requires an articulated object")
    if not optimize_joints:
        raise RuntimeError("no_contact_articulation requires articulation optimization in the current stage")


def _optimization_schedule(solver_cfg, loss_cfg, *, num_iters: int) -> tuple[int, float, int, int]:
    """Set the warm-up and ramp periods for scheduled losses."""
    mask_center_warmup_ratio = float(solver_cfg.mask_center_warmup_ratio)
    smooth_joint_start_ratio = float(solver_cfg.smooth_joint_start_ratio)
    smooth_joint_ramp_iters = int(solver_cfg.smooth_joint_ramp_iters)
    if not 0.0 <= mask_center_warmup_ratio <= 1.0:
        raise RuntimeError("solver.mask_center_warmup_ratio must be in [0, 1]")
    if not 0.0 <= smooth_joint_start_ratio <= 1.0:
        raise RuntimeError("solver.smooth_joint_start_ratio must be in [0, 1]")
    if smooth_joint_ramp_iters < 0:
        raise RuntimeError("solver.smooth_joint_ramp_iters must be non-negative")

    mask_center_warmup_iters = 0
    if float(loss_cfg.mask.center) > 0.0:
        mask_center_warmup_iters = round(num_iters * mask_center_warmup_ratio)
    smooth_joint_start_iters = 0
    if float(loss_cfg.smooth.joint) > 0.0 and smooth_joint_start_ratio > 0.0:
        smooth_joint_start_iters = round(num_iters * smooth_joint_start_ratio)

    return (
        mask_center_warmup_iters,
        smooth_joint_start_ratio,
        smooth_joint_start_iters,
        smooth_joint_ramp_iters,
    )


def project_direct_joints_to_limits_(state: ObjectState, solver) -> None:
    """Keep directly optimized joints within their motion limits."""
    hinge_idx = 0
    slider_idx = 0

    with torch.no_grad():
        for joint_info, bounds in zip(solver.joint_infos, solver.joint_limits):
            joint_type = str(joint_info["joint_type"])
            if bounds is None and not joint_info['no_limit']:
                raise RuntimeError(f"Joint {joint_info['joint_name']} has no asset limits for projection")
            if joint_type == "hinge":
                if bounds is not None and state.hinge.numel() > 0:
                    lower, upper = float(bounds[0]), float(bounds[1])
                    state.hinge[..., hinge_idx].clamp_(min=lower, max=upper)
                hinge_idx += 1
            elif joint_type == "slider":
                if bounds is not None and state.slider.numel() > 0:
                    lower, upper = float(bounds[0]), float(bounds[1])
                    state.slider[..., slider_idx].clamp_(min=lower, max=upper)
                slider_idx += 1


def compute_sequence_losses(
    solver,
    state: ObjectState,
    frame_data: list[dict[str, object]],
    *,
    stage_cfg,
) -> torch.Tensor:
    """Compute the final loss for each supervised frame."""
    loss_cfg = stage_cfg.loss
    losses = torch.full((len(frame_data),), float("inf"), dtype=torch.float32, device=solver.device)

    with torch.no_grad():
        for frame_idx, frame_inputs in enumerate(frame_data):
            if not has_frame_supervision(solver, frame_inputs, stage_cfg=stage_cfg):
                continue
            prev_state = state.at(frame_idx - 1) if frame_idx > 0 else None
            prev_prev_state = state.at(frame_idx - 2) if frame_idx > 1 else None
            losses[frame_idx] = sum_losses(
                compute_frame_losses(
                    solver,
                    state=state.at(frame_idx),
                    prev_state=prev_state,
                    prev_prev_state=prev_prev_state,
                    frame_inputs=frame_inputs,
                    predictions={},
                    stage_cfg=stage_cfg,
                    mask_center_weight=0.0,
                    smooth_joint_weight=loss_cfg.smooth.joint,
                ),
                device=solver.device,
            )

    return losses.detach()


def optimize_sequence(
    *,
    paths: dict,
    cfg,
    sequence: dict,
    solver,
    active_joints,
    initial_state: ObjectState,
    no_contact_reference_state: ObjectState | None = None,
    initial_joint_time_model: JointTimeMLP | None = None,
    stage_cfg,
    stage_name: str = "object_pose_recon",
) -> tuple[ObjectState, JointTimeMLP | None]:
    """Optimize object pose and articulation across a video sequence."""
    loss_cfg = stage_cfg.loss
    if float(loss_cfg.track_2d) > 0.0:
        raise RuntimeError(
            "Unified optimize_sequence does not support 2D segment correspondences; "
            "set stage_cfg.loss.track_2d=0 before running this stage"
        )

    frame_data = sequence["frames"]
    num_frames = int(sequence["num_frames"])
    vis_cfg = cfg.optimization.vis
    solver_cfg = stage_cfg.solver
    num_iters = solver_cfg.num_opt_iters

    state0 = initial_state.detach()
    no_contact_base_state = (
        state0
        if no_contact_reference_state is None
        else no_contact_reference_state.detach()
    )
    optimize_rotation = bool(stage_cfg.optimize.rotation) and str(cfg.optimization.object_pose.rotation.mode) != "fixed"
    optimize_translation = (
        bool(stage_cfg.optimize.translation) and str(cfg.optimization.object_pose.translation.mode) != "fixed"
    )
    optimize_joints = (
        bool(stage_cfg.optimize.articulation) and str(cfg.optimization.object_pose.articulation.mode) != "fixed"
    )
    optimize_object_scale = bool(stage_cfg.optimize.scale) and str(cfg.optimization.object_pose.scale.mode) != "fixed"

    joint_parameterization_cfg = solver_cfg.joint_parameterization
    qzero_mlp_reinit_allowed = (
        str(stage_name) == "object_articulation_gradient_refine"
        and str(stage_cfg.joint_init_mode).strip().lower() == "zero"
    )

    if (
        initial_joint_time_model is None
        and str(joint_parameterization_cfg.mode) == "mlp"
        and optimize_joints
        and not bool(joint_parameterization_cfg.mlp.residual)
        and not qzero_mlp_reinit_allowed
    ):
        raise RuntimeError(
            f"{stage_name} is resuming with joint_parameterization.mode='mlp' and residual=false, "
            "but the input result has no serialized joint_time_model. Refusing to reinitialize the "
            "joint MLP because that would discard the resumed joint trajectory."
        )

    state, params, joint_model = make_optimizable_sequence_state(
        solver,
        state0,
        joint_parameterization_cfg=joint_parameterization_cfg,
        optimize_rotation=optimize_rotation,
        optimize_translation=optimize_translation,
        optimize_joints=optimize_joints,
        optimize_object_scale=optimize_object_scale,
        initial_joint_time_model=initial_joint_time_model,
        allow_empty=True,
    )
    # A recipe may deliberately use an optimization phase as a typed
    # passthrough checkpoint (for example, an externally calibrated ARCTIC
    # pose trajectory where every free-root and articulation DOF is frozen).
    # Preserve the input exactly instead of constructing an empty optimizer.
    # Existing recipes with at least one enabled parameter keep the original
    # execution path below.
    if not params:
        print(f"[Optimization] {stage_name}: no optimizable tensors; preserving input state")
        return state0, initial_joint_time_model
    internal_base_state = solver._to_internal_state(state0).detach()
    no_contact_base_state = solver._to_internal_state(no_contact_base_state).detach()
    project_joint_limits_after_step = bool(solver_cfg.project_joint_limits_after_step)
    if project_joint_limits_after_step and joint_model is not None:
        raise RuntimeError(
            "optimization.solver.project_joint_limits_after_step=true currently requires "
            "optimization.solver.joint_parameterization.mode='direct'"
        )

    active_tracks = prepare_active_track_losses(
        solver=solver,
        state0=state0,
        sequence=sequence,
        active_joints=active_joints,
        stage_cfg=stage_cfg,
    )
    surface_f0_binding_frame_index = surface_f0_binding_frame(active_tracks)
    if str(cfg.object.source_type) == "robocasa":
        surface_f0_binding_frame_index = max(surface_f0_binding_frame_index, 1)
    if surface_f0_binding_frame_index > 0:
        print(
            "[Optimization] surface_f0 delayed binding: "
            f"active joints fixed to q_init on frames [0, {surface_f0_binding_frame_index})"
        )

    valid_frames = [
        frame_idx
        for frame_idx, frame_inputs in enumerate(frame_data)
        if has_frame_supervision(solver, frame_inputs, stage_cfg=stage_cfg)
    ]
    for track_name, track_data in active_tracks.items():
        active_track_frames = track_data["valid_frames"]
        valid_frames = sorted(set(valid_frames).union(active_track_frames))
        print(
            f"[Optimization] active_part_{track_name} supervised frames: "
            f"{len(active_track_frames)}/{num_frames}"
        )

    frame_subset = _resolve_frame_indices(solver_cfg.frame_indices, num_frames=num_frames)
    if frame_subset is not None:
        subset_set = set(frame_subset)
        before_count = len(valid_frames)
        valid_frames = [frame_idx for frame_idx in valid_frames if frame_idx in subset_set]
        missing_supervision = [frame_idx for frame_idx in frame_subset if frame_idx not in valid_frames]
        print(
            "[Optimization] frame_indices subset enabled: "
            f"{len(valid_frames)}/{before_count} supervised frames retained; "
            f"indices={frame_subset}"
        )
        if missing_supervision:
            print(
                "[Optimization] frame_indices without usable supervision: "
                f"{missing_supervision}"
            )

    if not valid_frames:
        requested_optional_tracks = bool(loss_cfg.active_part_track_2d.enabled) or bool(
            loss_cfg.active_part_track_3d.enabled
        )
        if requested_optional_tracks and not active_tracks:
            print(
                f"[Optimization] {stage_name}: optional active-part tracks are unavailable; "
                "preserving input state",
            )
            return state0, initial_joint_time_model
        raise RuntimeError("Sequence optimization found no valid frames with optimization supervision")

    optimizer = _make_sequence_optimizer(
        params,
        joint_model=joint_model,
        base_lr=float(solver_cfg.lr),
        joint_parameterization_cfg=joint_parameterization_cfg,
    )
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=max(round(solver_cfg.lr_decay_step_ratio * num_iters), 1),
        gamma=solver_cfg.lr_decay_gamma,
    )
    frame_batch_size = solver_cfg.frame_batch_size
    if frame_batch_size <= 0:
        frame_batch_size = len(valid_frames)
    frame_batch_size = min(frame_batch_size, len(valid_frames))

    render_chunk_size = solver_cfg.render_chunk_size
    if loss_cfg.mask.value <= 0.0 and loss_cfg.part_mask.value <= 0.0 and loss_cfg.mask.center <= 0.0:
        render_chunk_size = frame_batch_size
    render_chunk_size = max(render_chunk_size, 1)

    sampling_frames = valid_frames
    active_frame_sampling_cfg = solver_cfg.active_frame_sampling
    if bool(active_frame_sampling_cfg.enabled):
        active_sampling_mask = _active_frame_sampling_mask_from_frames(
            frame_data,
            device=paths["device"],
            sampling_cfg=active_frame_sampling_cfg,
        )
        active_sampling_set = {
            int(frame_idx)
            for frame_idx in torch.nonzero(active_sampling_mask, as_tuple=False).reshape(-1).detach().cpu().tolist()
        }
        sampling_frames = [frame_idx for frame_idx in valid_frames if frame_idx in active_sampling_set]
        if not sampling_frames:
            raise RuntimeError(
                "optimization.solver.active_frame_sampling retained no valid supervised frames; "
                "adjust active_frame_sampling settings"
            )
        print(
            "[Optimization] active_frame_sampling "
            f"source={str(active_frame_sampling_cfg.source)} "
            f"frames={len(sampling_frames)}/{len(valid_frames)} "
            f"span={sampling_frames[0]}-{sampling_frames[-1]} "
            f"mask_motion_threshold={float(active_frame_sampling_cfg.mask_motion_threshold):.4g}"
        )

    full_sequence_joint_smooth = bool(solver_cfg.full_sequence_joint_smooth)
    if full_sequence_joint_smooth and loss_cfg.smooth.joint > 0.0:
        print("[Optimization] full-sequence joint smooth enabled")

    frame_batch_size = min(frame_batch_size, len(sampling_frames))
    frame_sampler = FrameBatchSampler(
        sampling_frames,
        int(frame_batch_size),
        mode=str(solver_cfg.frame_sampler),
        seed=int(solver_cfg.frame_sampler_seed),
        device=paths["device"],
    )
    print(
        f"[Optimization] sequence stage={stage_name} batch={frame_batch_size}/{len(sampling_frames)}, "
        f"render_chunk={render_chunk_size}, sampler={frame_sampler.mode}, "
        f"pose_mode={cfg.object.rigid_pose_mode}"
    )

    (
        mask_center_warmup_iters,
        smooth_joint_start_ratio,
        smooth_joint_start_iters,
        smooth_joint_ramp_iters,
    ) = _optimization_schedule(solver_cfg, loss_cfg, num_iters=num_iters)
    if mask_center_warmup_iters > 0:
        print(f"[Optimization] mask_center warmup: {mask_center_warmup_iters}/{num_iters} iters")

    base_smooth_joint_weight = float(loss_cfg.smooth.joint)
    if base_smooth_joint_weight > 0.0 and smooth_joint_start_ratio > 0.0:
        ramp_msg = f", ramp_iters={smooth_joint_ramp_iters}" if smooth_joint_ramp_iters > 0 else ""
        print(
            f"[Optimization] joint smooth enabled after iter {smooth_joint_start_iters}/{num_iters} "
            f"(base weight={base_smooth_joint_weight:.4f}{ramp_msg})"
        )

    print(f"[Optimization] joint parameterization: {'mlp' if joint_model is not None else 'direct'}")
    if active_joints is not None:
        active_names = [
            str(item["joint_name"])
            for item in list(active_joints["hinge_joints"]) + list(active_joints["slider_joints"])
            if bool(item["active"])
        ]
        print(f"[Optimization] active joints: {active_names} from {active_joints['result']}")
    else:
        print("[Optimization] active-joint mask disabled; all joints are optimizable")

    if state.scale.requires_grad:
        print("[Optimization] scale optimization enabled")

    no_contact_articulation_cfg = stage_cfg.loss.no_contact_articulation
    no_contact_static_weights = None
    if bool(no_contact_articulation_cfg.enabled):
        _validate_no_contact_articulation(
            no_contact_articulation_cfg,
            state=state,
            optimize_joints=optimize_joints,
        )
        no_contact_static_weights = _build_no_contact_static_weights(
            frame_data,
            device=paths["device"],
            loss_cfg=no_contact_articulation_cfg,
        )
        if frame_subset is not None:
            subset_mask = torch.zeros_like(no_contact_static_weights, dtype=torch.bool, device=paths["device"])
            subset_idx = torch.as_tensor(frame_subset, device=paths["device"], dtype=torch.long)
            subset_mask[subset_idx] = True
            no_contact_static_weights = no_contact_static_weights * subset_mask.to(dtype=no_contact_static_weights.dtype)

        static_count = int((no_contact_static_weights > 0.0).sum().item())
        print(
            "[Optimization] no_contact_articulation "
            f"source={str(no_contact_articulation_cfg.source)} "
            f"static_frames={static_count}/{num_frames} "
            f"anchor_weight={float(no_contact_articulation_cfg.anchor_weight):.4g} "
            f"velocity_weight={float(no_contact_articulation_cfg.velocity_weight):.4g}"
        )

    tb_writer = None
    if bool(cfg.preprocess.debug_mode) and bool(vis_cfg.tensorboard):
        try:
            from torch.utils.tensorboard import SummaryWriter
        except ImportError as exc:
            raise RuntimeError("TensorBoard logging requested but torch.utils.tensorboard is unavailable") from exc
        tensorboard_dir = paths["output_dir"] / "tensorboard"
        tensorboard_dir.mkdir(parents=True, exist_ok=True)
        tb_writer = SummaryWriter(log_dir=str(tensorboard_dir), flush_secs=10)

    debug_mode = bool(cfg.preprocess.debug_mode)
    report_every = int(cfg.optimization.log_every)
    if report_every <= 0:
        raise RuntimeError("optimization.log_every must be positive")

    try:
        for iteration in range(num_iters):
            optimizer.zero_grad()

            # Use the mask center only as an early, coarse alignment cue.
            mask_center_weight = loss_cfg.mask.center if iteration < mask_center_warmup_iters else 0.0
            iter_smooth_joint_weight = base_smooth_joint_weight
            if smooth_joint_start_iters > 0:
                if iteration < smooth_joint_start_iters:
                    iter_smooth_joint_weight = 0.0
                elif smooth_joint_ramp_iters > 0:
                    ramp_step = min(iteration - smooth_joint_start_iters + 1, smooth_joint_ramp_iters)
                    iter_smooth_joint_weight = base_smooth_joint_weight * (
                        float(ramp_step) / float(smooth_joint_ramp_iters)
                    )
            frame_smooth_joint_weight = 0.0 if full_sequence_joint_smooth else iter_smooth_joint_weight
            batch_frames = frame_sampler.sample()
            batch_breakdown = {}

            for chunk_frames in iter_frame_chunks(batch_frames, render_chunk_size):
                eval_state = state
                if joint_model is not None:
                    hinge, slider = joint_model()
                    eval_state = state.with_joints(hinge=hinge, slider=slider)
                if active_joints is not None:
                    eval_state = apply_joint_optimization_mask(
                        eval_state,
                        base_state=internal_base_state,
                        active_joints=active_joints,
                    )
                eval_state = apply_joint_prefix_initial_values(
                    eval_state,
                    initial_state=internal_base_state,
                    active_joints=active_joints,
                    end_frame=surface_f0_binding_frame_index,
                )
                chunk_state = eval_state.select(chunk_frames)
                chunk_verts_world = solver._verts_world_batch_from_state(chunk_state)
                chunk_verts_cam = solver._transform_world_to_camera_points(chunk_verts_world)

                chunk_mask_map: dict[int, torch.Tensor] = {}
                mask_render_indices = [
                    local_idx
                    for local_idx, frame_idx in enumerate(chunk_frames)
                    if loss_cfg.mask.value > 0.0
                    and frame_data[frame_idx]["mask_gt"] is not None
                    and frame_data[frame_idx]["mask_camera"] is not None
                ]
                if mask_render_indices:
                    render_index_t = torch.as_tensor(mask_render_indices, device=paths["device"], dtype=torch.long)
                    render_masks = solver._render_masks_batch(
                        verts_cam_batch=chunk_verts_cam.index_select(0, render_index_t),
                        cameras=[frame_data[chunk_frames[local_idx]]["mask_camera"] for local_idx in mask_render_indices],
                    )
                    for render_batch_idx, local_idx in enumerate(mask_render_indices):
                        chunk_mask_map[local_idx] = render_masks[render_batch_idx]

                chunk_part_mask_map: dict[int, torch.Tensor] = {}
                part_mask_render_indices = [
                    local_idx
                    for local_idx, frame_idx in enumerate(chunk_frames)
                    if loss_cfg.part_mask.value > 0.0
                    and frame_data[frame_idx]["part_mask_gt"] is not None
                    and frame_data[frame_idx]["mask_camera"] is not None
                ]
                if part_mask_render_indices:
                    render_index_t = torch.as_tensor(part_mask_render_indices, device=paths["device"], dtype=torch.long)
                    render_part_masks = solver._render_part_masks_batch(
                        verts_cam_batch=chunk_verts_cam.index_select(0, render_index_t),
                        cameras=[
                            frame_data[chunk_frames[local_idx]]["mask_camera"]
                            for local_idx in part_mask_render_indices
                        ],
                    )
                    for render_batch_idx, local_idx in enumerate(part_mask_render_indices):
                        chunk_part_mask_map[local_idx] = render_part_masks[render_batch_idx]

                chunk_penetration_losses = None
                if loss_cfg.penetration > 0.0 and solver.penetration_mode == "kaolin":
                    # Kaolin mode measures human-object penetration as signed distance in camera-frame meters.
                    chunk_penetration_losses = compute_batched_penetration_losses_kaolin(
                        solver,
                        [frame_data[frame_idx] for frame_idx in chunk_frames],
                        chunk_verts_cam,
                    )

                chunk_breakdown = {}
                if active_tracks:
                    chunk_breakdown = merge_losses(
                        chunk_breakdown,
                        compute_active_track_losses(
                            solver=solver,
                            track_data=active_tracks,
                            eval_state=eval_state,
                            vertices_cam=chunk_verts_cam,
                            frame_indices=chunk_frames,
                        ),
                    )
                for local_idx, frame_idx in enumerate(chunk_frames):
                    # Temporal losses are defined on frame edges, so frame 0 has no previous state.
                    prev_state = eval_state.at(frame_idx - 1) if frame_idx > 0 else None
                    prev_prev_state = eval_state.at(frame_idx - 2) if frame_idx > 1 else None
                    predictions: dict[str, object] = {
                        "verts_cam": chunk_verts_cam[local_idx],
                        "verts_world": chunk_verts_world[local_idx],
                    }
                    if local_idx in chunk_mask_map:
                        predictions["pred_mask"] = chunk_mask_map[local_idx]
                    if local_idx in chunk_part_mask_map:
                        predictions["pred_part_mask"] = chunk_part_mask_map[local_idx]
                    if chunk_penetration_losses is not None:
                        predictions["penetration_loss"] = chunk_penetration_losses[local_idx]
                    chunk_breakdown = merge_losses(
                        chunk_breakdown,
                        compute_frame_losses(
                            solver,
                            state=eval_state.at(frame_idx),
                            prev_state=prev_state,
                            prev_prev_state=prev_prev_state,
                            frame_inputs=frame_data[frame_idx],
                            predictions=predictions,
                            stage_cfg=stage_cfg,
                            mask_center_weight=mask_center_weight,
                            smooth_joint_weight=frame_smooth_joint_weight,
                        )
                    )
                batch_breakdown = merge_losses(batch_breakdown, chunk_breakdown)
                (sum_losses(chunk_breakdown, device=paths["device"]) / max(len(batch_frames), 1)).backward()

            batch_breakdown = scale_losses(batch_breakdown, len(batch_frames))
            if full_sequence_joint_smooth:
                eval_state = state
                if joint_model is not None:
                    hinge, slider = joint_model()
                    eval_state = state.with_joints(hinge=hinge, slider=slider)
                if active_joints is not None:
                    eval_state = apply_joint_optimization_mask(
                        eval_state,
                        base_state=internal_base_state,
                        active_joints=active_joints,
                    )
                eval_state = apply_joint_prefix_initial_values(
                    eval_state,
                    initial_state=internal_base_state,
                    active_joints=active_joints,
                    end_frame=surface_f0_binding_frame_index,
                )
                smooth_breakdown = compute_full_sequence_joint_smooth_loss(
                    state=eval_state,
                    weight=iter_smooth_joint_weight,
                )
                smooth_total = sum_losses(smooth_breakdown, device=paths["device"])
                if smooth_total.requires_grad:
                    smooth_total.backward()
                    batch_breakdown = merge_losses(batch_breakdown, smooth_breakdown)

            if no_contact_static_weights is not None:
                eval_state = state
                if joint_model is not None:
                    hinge, slider = joint_model()
                    eval_state = state.with_joints(hinge=hinge, slider=slider)
                if active_joints is not None:
                    eval_state = apply_joint_optimization_mask(
                        eval_state,
                        base_state=internal_base_state,
                        active_joints=active_joints,
                    )
                eval_state = apply_joint_prefix_initial_values(
                    eval_state,
                    initial_state=internal_base_state,
                    active_joints=active_joints,
                    end_frame=surface_f0_binding_frame_index,
                )
                no_contact_breakdown = compute_no_contact_articulation_loss(
                    state=eval_state,
                    base_state=no_contact_base_state,
                    static_weights=no_contact_static_weights,
                    loss_cfg=no_contact_articulation_cfg,
                )
                no_contact_total = sum_losses(no_contact_breakdown, device=paths["device"])
                if not no_contact_total.requires_grad:
                    raise RuntimeError(
                        "no_contact_articulation produced no optimizable loss after validation"
                    )
                no_contact_total.backward()
                batch_breakdown = merge_losses(batch_breakdown, no_contact_breakdown)

            if state.translation.grad is not None:
                state.translation.grad.copy_(solver.project_translation_gradient(state.translation.grad))
            if solver_cfg.grad_clip_norm > 0.0:
                torch.nn.utils.clip_grad_norm_(params, max_norm=solver_cfg.grad_clip_norm)
            optimizer.step()
            restore_fixed_joints(state, base_state=internal_base_state, active_joints=active_joints)
            if project_joint_limits_after_step:
                project_direct_joints_to_limits_(state, solver)
            restore_joint_prefix_initial_values(
                state,
                initial_state=internal_base_state,
                active_joints=active_joints,
                end_frame=surface_f0_binding_frame_index,
            )
            scheduler.step()

            report_iteration = debug_mode and (
                iteration == 0
                or (iteration + 1) % report_every == 0
                or (iteration + 1) == num_iters
            )
            if report_iteration:
                scale_grad_str = ""
                if vis_cfg.scale_grad and state.scale.requires_grad:
                    scale_grad = (
                        0.0 if state.scale.grad is None else float(state.scale.grad.detach().abs().mean().item())
                    )
                    scale_grad_str = f", scale_grad={scale_grad:.6e}"
                scale_actual_t = solver._actual_scale_tensor(state).detach().reshape(-1)
                scale_actual = float(scale_actual_t.mean().item())
                if tb_writer is not None:
                    step = iteration + 1
                    for key, value in losses_to_float_dict(batch_breakdown, device=paths["device"]).items():
                        tb_writer.add_scalar(f"loss/{key}", value, step)
                    tb_writer.add_scalar("optim/lr", float(optimizer.param_groups[0]["lr"]), step)
                    for group in optimizer.param_groups:
                        group_name = str(group["name"])
                        tb_writer.add_scalar(f"optim/lr_{group_name}", float(group["lr"]), step)
                    tb_writer.add_scalar("optim/scale", scale_actual, step)

                if state.scale.requires_grad and scale_actual_t.numel() == 3:
                    scale_values = ",".join(f"{float(v):.4f}" for v in scale_actual_t.tolist())
                    scale_str = f", scale_xyz=[{scale_values}]"
                else:
                    scale_str = f", scale={scale_actual:.4f}" if state.scale.requires_grad else ""
                print(
                    f"[Optimization] Iter {iteration + 1:03d}/{num_iters:03d} "
                    f"lr={_format_optimizer_lrs(optimizer)}, "
                    f"{format_losses(batch_breakdown, device=paths['device'])}{scale_str}{scale_grad_str}"
                )
    finally:
        if tb_writer is not None:
            tb_writer.flush()
            tb_writer.close()

    final_state = state
    if joint_model is not None:
        hinge, slider = joint_model()
        final_state = state.with_joints(hinge=hinge, slider=slider)

    if active_joints is not None:
        final_state = apply_joint_optimization_mask(
            final_state,
            base_state=internal_base_state,
            active_joints=active_joints,
        )
    final_state = apply_joint_prefix_initial_values(
        final_state,
        initial_state=internal_base_state,
        active_joints=active_joints,
        end_frame=surface_f0_binding_frame_index,
    )

    if bool(solver_cfg.project_joint_limits_at_stage_end):
        project_direct_joints_to_limits_(final_state, solver)
    final_state = apply_joint_prefix_initial_values(
        final_state,
        initial_state=internal_base_state,
        active_joints=active_joints,
        end_frame=surface_f0_binding_frame_index,
    )

    return solver._export_state(final_state).detach(), joint_model
