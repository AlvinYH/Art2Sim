"""Shared articulated object state container."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from pytorch3d.transforms import axis_angle_to_matrix


@dataclass(frozen=True)
class ObjectState:
    """Dynamic object state used by FK, rendering, and optimization.

    Root rotation/translation and joint tensors use (D,) for clip-shared state and (T,D) for per-frame state.
    """

    rotation: torch.Tensor
    translation: torch.Tensor
    hinge: torch.Tensor
    slider: torch.Tensor
    scale: torch.Tensor

    def with_translation(self, translation: torch.Tensor) -> "ObjectState":
        """Replace root translation while preserving all other state tensors."""
        return ObjectState(
            rotation=self.rotation,
            translation=translation,
            hinge=self.hinge,
            slider=self.slider,
            scale=self.scale,
        )

    def with_joints(self, *, hinge: torch.Tensor, slider: torch.Tensor) -> "ObjectState":
        """Replace articulated coordinates without rebuilding unrelated object state fields."""
        return ObjectState(
            rotation=self.rotation,
            translation=self.translation,
            hinge=hinge,
            slider=slider,
            scale=self.scale,
        )

    def detach(self) -> "ObjectState":
        """Detach state tensors while preserving their shared/per-frame shapes."""
        return ObjectState(
            rotation=self.rotation.detach(),
            translation=self.translation.detach(),
            hinge=self.hinge.detach(),
            slider=self.slider.detach(),
            scale=self.scale.detach(),
        )

    def detach_clone(self) -> "ObjectState":
        """Detach and clone state tensors before a stage mutates its copy."""
        return ObjectState(
            rotation=self.rotation.detach().clone(),
            translation=self.translation.detach().clone(),
            hinge=self.hinge.detach().clone(),
            slider=self.slider.detach().clone(),
            scale=self.scale.detach().clone(),
        )

    def at(self, frame_idx: int) -> "ObjectState":
        """Return one frame view; shared tensors remain shared for fixed-pose mode."""
        return ObjectState(
            rotation=self.rotation[frame_idx] if self.rotation.ndim > 1 else self.rotation,
            translation=self.translation[frame_idx] if self.translation.ndim > 1 else self.translation,
            hinge=self.hinge[frame_idx] if self.hinge.ndim > 1 else self.hinge,
            slider=self.slider[frame_idx] if self.slider.ndim > 1 else self.slider,
            scale=self.scale[frame_idx] if self.scale.ndim > 1 else self.scale,
        )

    def select(self, frame_indices: list[int] | torch.Tensor) -> "ObjectState":
        """Return a frame batch while keeping scalar/shared scale semantics intact."""
        idx = torch.as_tensor(frame_indices, device=self.rotation.device, dtype=torch.long)
        batch_size = int(idx.shape[0])
        if self.scale.ndim == 0:
            scale = self.scale.reshape(())
        elif self.scale.ndim == 1 and self.scale.shape[0] in {1, 3}:
            scale = self.scale.unsqueeze(0).expand(batch_size, -1) if self.scale.shape[0] == 3 else self.scale.reshape(())
        elif self.scale.ndim == 1:
            scale = self.scale.index_select(0, idx)
        else:
            scale = self.scale.index_select(0, idx)
        return ObjectState(
            rotation=self.rotation.index_select(0, idx) if self.rotation.ndim > 1 else self.rotation.unsqueeze(0).expand(batch_size, -1),
            translation=self.translation.index_select(0, idx) if self.translation.ndim > 1 else self.translation.unsqueeze(0).expand(batch_size, -1),
            hinge=self.hinge.index_select(0, idx) if self.hinge.ndim > 1 else self.hinge.unsqueeze(0).expand(batch_size, -1),
            slider=self.slider.index_select(0, idx) if self.slider.ndim > 1 else self.slider.unsqueeze(0).expand(batch_size, -1),
            scale=scale,
        )


def _mask_joint_tensor(
    current: torch.Tensor,
    base: torch.Tensor,
    active: torch.Tensor,
) -> torch.Tensor:
    if current.numel() == 0:
        return current
    if current.shape != base.shape:
        raise RuntimeError(
            f"Active-joint base/current shape mismatch: {tuple(base.shape)} vs {tuple(current.shape)}"
        )
    if active.numel() != current.shape[-1]:
        raise RuntimeError(
            f"Active-joint mask width mismatch: {int(active.numel())} vs {int(current.shape[-1])}"
        )

    active_view = active.reshape((1,) * (current.ndim - 1) + (-1,)).expand_as(current)
    return torch.where(active_view, current, base.to(device=current.device, dtype=current.dtype))


def apply_joint_optimization_mask(
    state: ObjectState,
    *,
    base_state: ObjectState,
    active_joints: dict[str, object] | None,
) -> ObjectState:
    """Keep inactive articulation coordinates fixed at their initial values."""
    if active_joints is None:
        return state

    hinge = _mask_joint_tensor(state.hinge, base_state.hinge, active_joints["hinge"])
    slider = _mask_joint_tensor(state.slider, base_state.slider, active_joints["slider"])
    return state.with_joints(hinge=hinge, slider=slider)


def restore_fixed_joints(
    state: ObjectState,
    *,
    base_state: ObjectState,
    active_joints: dict[str, object] | None,
) -> None:
    """Restore inactive articulation parameters after an optimizer step."""
    if active_joints is None:
        return

    with torch.no_grad():
        if state.hinge.requires_grad and state.hinge.numel() > 0:
            active = active_joints["hinge"].reshape(1, -1).expand_as(state.hinge)
            state.hinge.data = torch.where(
                active,
                state.hinge.data,
                base_state.hinge.to(state.hinge.device),
            )
        if state.slider.requires_grad and state.slider.numel() > 0:
            active = active_joints["slider"].reshape(1, -1).expand_as(state.slider)
            state.slider.data = torch.where(
                active,
                state.slider.data,
                base_state.slider.to(state.slider.device),
            )


def _restore_joint_prefix(
    current: torch.Tensor,
    initial: torch.Tensor,
    *,
    active: torch.Tensor | None,
    end_frame: int,
) -> torch.Tensor:
    if current.shape != initial.shape:
        raise RuntimeError(
            "Joint initial/current shape mismatch: "
            f"{tuple(initial.shape)} vs {tuple(current.shape)}"
        )
    if end_frame <= 0 or current.numel() == 0:
        return current
    if current.ndim != 2:
        raise RuntimeError("A delayed surface-binding frame requires per-frame joint coordinates")
    if end_frame > int(current.shape[0]):
        raise RuntimeError(
            f"Joint initial-prefix end frame {end_frame} exceeds sequence length {int(current.shape[0])}"
        )
    if active is None:
        active = torch.ones(current.shape[1], dtype=torch.bool, device=current.device)
    if active.numel() != current.shape[1]:
        raise RuntimeError(
            f"Active-joint mask width mismatch: {int(active.numel())} vs {int(current.shape[1])}"
        )
    prefix = torch.arange(current.shape[0], device=current.device) < end_frame
    restore_mask = prefix[:, None] & active.to(device=current.device, dtype=torch.bool)[None]
    return torch.where(restore_mask, initial.to(device=current.device, dtype=current.dtype), current)


def apply_joint_prefix_initial_values(
    state: ObjectState,
    *,
    initial_state: ObjectState,
    active_joints: dict[str, object] | None,
    end_frame: int,
) -> ObjectState:
    """Fix active joints to q_init before a delayed surface-track binding frame."""
    hinge_active = None if active_joints is None else active_joints["hinge"]
    slider_active = None if active_joints is None else active_joints["slider"]
    return state.with_joints(
        hinge=_restore_joint_prefix(
            state.hinge,
            initial_state.hinge,
            active=hinge_active,
            end_frame=end_frame,
        ),
        slider=_restore_joint_prefix(
            state.slider,
            initial_state.slider,
            active=slider_active,
            end_frame=end_frame,
        ),
    )


def restore_joint_prefix_initial_values(
    state: ObjectState,
    *,
    initial_state: ObjectState,
    active_joints: dict[str, object] | None,
    end_frame: int,
) -> None:
    """Restore direct joint parameters to q_init before a surface-track binding frame."""
    if end_frame <= 0:
        return
    hinge_active = None if active_joints is None else active_joints["hinge"]
    slider_active = None if active_joints is None else active_joints["slider"]
    with torch.no_grad():
        if state.hinge.requires_grad:
            state.hinge.data = _restore_joint_prefix(
                state.hinge.data,
                initial_state.hinge,
                active=hinge_active,
                end_frame=end_frame,
            )
        if state.slider.requires_grad:
            state.slider.data = _restore_joint_prefix(
                state.slider.data,
                initial_state.slider,
                active=slider_active,
                end_frame=end_frame,
            )


HUMAN_STATE_SPECS = (
    ("global_orient", 3),
    ("transl", 3),
    ("shared_transl_residual", 3),
    ("root_translation_axes", 3),
    ("body_pose", 63),
    ("left_hand_pose", 45),
    ("right_hand_pose", 45),
)


@dataclass(frozen=True)
class HumanState:
    """Absolute SMPL-X tensor bundle with ObjectState-style time indexing."""

    global_orient: torch.Tensor
    transl: torch.Tensor
    shared_transl_residual: torch.Tensor
    root_translation_axes: torch.Tensor
    body_pose: torch.Tensor
    left_hand_pose: torch.Tensor
    right_hand_pose: torch.Tensor

    @staticmethod
    def _at_time_tensor(tensor: torch.Tensor, frame_idx: int, *, name: str, dim: int) -> torch.Tensor:
        if tensor.ndim != 2:
            raise RuntimeError(f"HumanState.{name} must have shape (T,D) or (1,D), got {tuple(tensor.shape)}")
        if int(tensor.shape[1]) != dim:
            raise RuntimeError(f"HumanState.{name} must have dimension {dim}, got {tuple(tensor.shape)}")
        if int(tensor.shape[0]) == 1:
            return tensor[0]
        return tensor[frame_idx]

    @staticmethod
    def _select_time_tensor(tensor: torch.Tensor, idx: torch.Tensor, *, name: str, dim: int) -> torch.Tensor:
        if tensor.ndim != 2:
            raise RuntimeError(f"HumanState.{name} must have shape (T,D) or (1,D), got {tuple(tensor.shape)}")
        if int(tensor.shape[1]) != dim:
            raise RuntimeError(f"HumanState.{name} must have dimension {dim}, got {tuple(tensor.shape)}")
        batch_size = int(idx.shape[0])
        if int(tensor.shape[0]) == 1:
            return tensor.expand(batch_size, -1)
        return tensor.index_select(0, idx)

    @staticmethod
    def _root_translation_shape_and_axes(
        *,
        mode: str,
        num_frames: int,
        device: torch.device,
    ) -> tuple[tuple[int, int], torch.Tensor]:
        if mode == "fixed":
            return (1, 3), torch.tensor([[0.0, 0.0, 0.0]], dtype=torch.float32, device=device)
        if mode == "shared_xyz":
            return (1, 3), torch.tensor([[1.0, 1.0, 1.0]], dtype=torch.float32, device=device)
        if mode == "shared_z":
            return (1, 3), torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float32, device=device)
        if mode == "per_frame":
            return (num_frames, 3), torch.tensor([[1.0, 1.0, 1.0]], dtype=torch.float32, device=device)
        if mode == "per_frame_z":
            return (num_frames, 3), torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float32, device=device)
        raise RuntimeError(f"Unsupported HumanState root_translation_mode={mode!r}")

    @staticmethod
    def _normalize_time_tensor(
        tensor: torch.Tensor,
        *,
        name: str,
        dim: int,
        num_frames: int,
        device: torch.device,
    ) -> torch.Tensor:
        value = torch.as_tensor(tensor, dtype=torch.float32, device=device)
        if tuple(value.shape) != (num_frames, dim):
            raise RuntimeError(f"HumanState.{name} has shape {tuple(value.shape)}, expected {(num_frames, dim)}")
        return value

    @classmethod
    def from_base(
        cls,
        *,
        base_smpl_params: dict[str, torch.Tensor],
        device: torch.device,
        root_translation_mode: str,
    ) -> "HumanState":
        required = (
            ("global_orient", 3),
            ("transl", 3),
            ("body_pose", 63),
            ("left_hand_pose", 45),
            ("right_hand_pose", 45),
        )
        tensors: dict[str, torch.Tensor] = {}
        num_frames: int | None = None
        for name, dim in required:
            if name not in base_smpl_params:
                raise RuntimeError(f"Missing base SMPL-X parameter for HumanState.from_base: {name}")
            value = torch.as_tensor(base_smpl_params[name], dtype=torch.float32, device=device)
            if value.ndim != 2 or int(value.shape[1]) != dim:
                raise RuntimeError(f"Base SMPL-X parameter {name} must have shape (T,{dim}), got {tuple(value.shape)}")
            if num_frames is None:
                num_frames = int(value.shape[0])
            elif int(value.shape[0]) != num_frames:
                raise RuntimeError(
                    f"Base SMPL-X parameter {name} has {int(value.shape[0])} frames; expected {num_frames}"
                )
            tensors[name] = value
        if num_frames is None:
            raise RuntimeError("HumanState.from_base received no SMPL-X parameters")
        residual_shape, axes = cls._root_translation_shape_and_axes(
            mode=str(root_translation_mode),
            num_frames=num_frames,
            device=device,
        )
        return cls(
            global_orient=tensors["global_orient"],
            transl=tensors["transl"],
            shared_transl_residual=torch.zeros(residual_shape, dtype=torch.float32, device=device),
            root_translation_axes=axes,
            body_pose=tensors["body_pose"],
            left_hand_pose=tensors["left_hand_pose"],
            right_hand_pose=tensors["right_hand_pose"],
        )

    @classmethod
    def zeros(
        cls,
        *,
        num_frames: int,
        device: torch.device,
        root_translation_mode: str = "shared_z",
        root_orientation_mode: str = "fixed",
    ) -> "HumanState":
        if root_orientation_mode not in {"fixed", "per_frame"}:
            raise RuntimeError(f"Unsupported HumanState root_orientation_mode={root_orientation_mode!r}")
        residual_shape, axes = cls._root_translation_shape_and_axes(
            mode=str(root_translation_mode),
            num_frames=num_frames,
            device=device,
        )
        return cls(
            global_orient=torch.zeros((num_frames, 3), dtype=torch.float32, device=device),
            transl=torch.zeros((num_frames, 3), dtype=torch.float32, device=device),
            shared_transl_residual=torch.zeros(residual_shape, dtype=torch.float32, device=device),
            root_translation_axes=axes,
            body_pose=torch.zeros((num_frames, 63), dtype=torch.float32, device=device),
            left_hand_pose=torch.zeros((num_frames, 45), dtype=torch.float32, device=device),
            right_hand_pose=torch.zeros((num_frames, 45), dtype=torch.float32, device=device),
        )

    def tensors(self) -> dict[str, torch.Tensor]:
        return {name: getattr(self, name) for name, _dim in HUMAN_STATE_SPECS}

    def map_tensors(self, fn) -> "HumanState":
        values = {name: fn(name, getattr(self, name)) for name, _dim in HUMAN_STATE_SPECS}
        return HumanState(**values)

    def with_root_modes(
        self,
        *,
        num_frames: int,
        root_translation_mode: str,
        root_orientation_mode: str,
        device: torch.device,
    ) -> "HumanState":
        if root_orientation_mode not in {"per_frame", "fixed"}:
            raise RuntimeError(f"Unsupported HumanState root_orientation_mode={root_orientation_mode!r}")
        residual_shape, axes = self._root_translation_shape_and_axes(
            mode=str(root_translation_mode),
            num_frames=num_frames,
            device=device,
        )
        residual = torch.as_tensor(self.shared_transl_residual, dtype=torch.float32, device=device)
        if tuple(residual.shape) != residual_shape:
            if int(residual.shape[0]) == 1 and residual_shape[0] == num_frames:
                residual = residual.expand(num_frames, -1).clone()
            elif int(residual.shape[0]) == num_frames and residual_shape[0] == 1:
                residual = residual.median(dim=0).values.reshape(1, 3)
            else:
                raise RuntimeError(
                    f"HumanState.shared_transl_residual has shape {tuple(residual.shape)}, expected {residual_shape}"
                )
        return HumanState(
            global_orient=self._normalize_time_tensor(
                self.global_orient,
                name="global_orient",
                dim=3,
                num_frames=num_frames,
                device=device,
            ),
            transl=self._normalize_time_tensor(
                self.transl,
                name="transl",
                dim=3,
                num_frames=num_frames,
                device=device,
            ),
            shared_transl_residual=residual,
            root_translation_axes=axes,
            body_pose=self._normalize_time_tensor(
                self.body_pose,
                name="body_pose",
                dim=63,
                num_frames=num_frames,
                device=device,
            ),
            left_hand_pose=self._normalize_time_tensor(
                self.left_hand_pose,
                name="left_hand_pose",
                dim=45,
                num_frames=num_frames,
                device=device,
            ),
            right_hand_pose=self._normalize_time_tensor(
                self.right_hand_pose,
                name="right_hand_pose",
                dim=45,
                num_frames=num_frames,
                device=device,
            ),
        )

    def make_optimizable(
        self,
        *,
        device: torch.device,
        requires_grad_root_translation: bool,
        requires_grad_root_orientation: bool,
        requires_grad_body: bool,
        requires_grad_hand: bool,
    ) -> "HumanState":
        requires_grad_by_name = {
            "global_orient": bool(requires_grad_root_orientation),
            "transl": False,
            "shared_transl_residual": bool(requires_grad_root_translation),
            "root_translation_axes": False,
            "body_pose": bool(requires_grad_body),
            "left_hand_pose": bool(requires_grad_hand),
            "right_hand_pose": bool(requires_grad_hand),
        }

        def clone_tensor(name: str, tensor: torch.Tensor) -> torch.Tensor:
            return tensor.detach().clone().to(device=device).requires_grad_(requires_grad_by_name[name])

        return self.map_tensors(clone_tensor)

    def param_groups(self) -> dict[str, list[torch.Tensor]]:
        return {
            "root_translation": [self.shared_transl_residual] if self.shared_transl_residual.requires_grad else [],
            "root_orientation": [self.global_orient] if self.global_orient.requires_grad else [],
            "body": [self.body_pose] if self.body_pose.requires_grad else [],
            "hand": [
                tensor
                for tensor in (self.left_hand_pose, self.right_hand_pose)
                if tensor.requires_grad
            ],
        }

    def final_transl(self) -> torch.Tensor:
        return self.transl + self.shared_transl_residual * self.root_translation_axes

    def detach(self) -> "HumanState":
        return self.map_tensors(lambda _name, tensor: tensor.detach())

    def detach_clone(self) -> "HumanState":
        return self.map_tensors(lambda _name, tensor: tensor.detach().clone())

    def at(self, frame_idx: int) -> "HumanState":
        values = {
            name: self._at_time_tensor(getattr(self, name), frame_idx, name=name, dim=dim)
            for name, dim in HUMAN_STATE_SPECS
        }
        return HumanState(**values)

    def select(self, frame_indices: list[int] | torch.Tensor) -> "HumanState":
        idx = torch.as_tensor(frame_indices, device=self.transl.device, dtype=torch.long)
        values = {
            name: self._select_time_tensor(getattr(self, name), idx, name=name, dim=dim)
            for name, dim in HUMAN_STATE_SPECS
        }
        return HumanState(**values)


def make_object_state(
    *,
    rotation,
    translation,
    hinge,
    slider,
    scale,
    device: torch.device,
) -> ObjectState:
    """Create an optimization state tensor bundle on the target device."""
    scale_t = torch.as_tensor(scale, dtype=torch.float32, device=device)
    if scale_t.numel() == 1:
        scale_t = scale_t.reshape(())
    return ObjectState(
        rotation=torch.as_tensor(rotation, dtype=torch.float32, device=device),
        translation=torch.as_tensor(translation, dtype=torch.float32, device=device),
        hinge=torch.as_tensor(hinge, dtype=torch.float32, device=device),
        slider=torch.as_tensor(slider, dtype=torch.float32, device=device),
        scale=scale_t,
    )


def _expand_joint_to_frames(value: torch.Tensor, num_frames: int, *, name: str) -> torch.Tensor:
    """Expand shared articulation values into the explicit (T,J) state layout."""
    if value.ndim == 1:
        return value.reshape(1, -1).expand(num_frames, -1).clone()
    if value.ndim == 2:
        if value.shape[0] != num_frames:
            raise RuntimeError(f"{name} has shape {tuple(value.shape)}, expected ({num_frames}, J)")
        return value.clone()
    raise RuntimeError(f"{name} must have shape (J,) or (T,J), got {tuple(value.shape)}")


def build_sequence_state(
    init_state: ObjectState,
    *,
    num_frames: int,
    pose_mode: str,
    device: torch.device,
    scale_axes: str,
) -> ObjectState:
    """Materialize the fixed/free root and articulation layout used by sequence optimization."""
    if pose_mode == "fixed":
        rotation = init_state.rotation.reshape(-1)
        translation = init_state.translation.reshape(3)
    elif pose_mode == "free":
        if init_state.rotation.ndim == 2:
            if tuple(init_state.rotation.shape) != (num_frames, 3):
                raise RuntimeError(
                    "Free-root initialization rotation trajectory must have shape "
                    f"({num_frames}, 3), got {tuple(init_state.rotation.shape)}"
                )
            rotation = init_state.rotation.clone()
        else:
            rotation = init_state.rotation.reshape(1, -1).expand(num_frames, -1).clone()
        if init_state.translation.ndim == 2:
            if tuple(init_state.translation.shape) != (num_frames, 3):
                raise RuntimeError(
                    "Free-root initialization translation trajectory must have shape "
                    f"({num_frames}, 3), got {tuple(init_state.translation.shape)}"
                )
            translation = init_state.translation.clone()
        else:
            translation = init_state.translation.reshape(1, 3).expand(num_frames, 3).clone()
    else:
        raise RuntimeError(f"Unsupported object.rigid_pose_mode={pose_mode!r}")

    scale_axes = str(scale_axes).strip().lower()
    initial_scale = init_state.scale.reshape(-1)
    if scale_axes == "uniform":
        if initial_scale.numel() == 1:
            scale = initial_scale.reshape(())
        elif initial_scale.numel() == 3:
            scale = initial_scale.mean().reshape(())
        else:
            raise RuntimeError(f"Unsupported init scale shape: {tuple(init_state.scale.shape)}")
    elif scale_axes == "xyz":
        if initial_scale.numel() == 1:
            scale = initial_scale.reshape(1).expand(3).clone()
        elif initial_scale.numel() == 3:
            scale = initial_scale.clone()
        else:
            raise RuntimeError(f"Unsupported init scale shape for xyz scale: {tuple(init_state.scale.shape)}")
    else:
        raise RuntimeError(
            "optimization.object_pose.scale.axes must be 'uniform' or 'xyz', "
            f"got {scale_axes!r}"
        )

    return make_object_state(
        rotation=rotation,
        translation=translation,
        hinge=_expand_joint_to_frames(init_state.hinge, num_frames, name="hinge"),
        slider=_expand_joint_to_frames(init_state.slider, num_frames, name="slider"),
        scale=scale,
        device=device,
    )


def clone_optim_tensor(tensor: torch.Tensor, *, requires_grad: bool, device: torch.device) -> torch.Tensor:
    """Clone one state tensor and attach gradients only when that parameter is optimized."""
    out = tensor.to(device=device, dtype=torch.float32).clone().detach()
    if requires_grad:
        out.requires_grad_(True)
    return out


def enforce_rigid_pose_mode(state: ObjectState, *, pose_mode: str) -> ObjectState:
    """Collapse a state to the shared-root layout required by fixed-pose recipes."""
    if pose_mode == "free":
        return state
    if pose_mode != "fixed":
        raise RuntimeError(f"Unsupported object.rigid_pose_mode={pose_mode!r}")
    return ObjectState(
        rotation=state.rotation[0] if state.rotation.ndim > 1 else state.rotation,
        translation=state.translation[0] if state.translation.ndim > 1 else state.translation,
        hinge=state.hinge,
        slider=state.slider,
        scale=state.scale,
    )


def _expand_human_time_tensor(tensor: torch.Tensor, *, num_frames: int, name: str) -> torch.Tensor:
    if tensor.ndim != 2:
        raise RuntimeError(f"HumanState.{name} must have shape (T,D) or (1,D), got {tuple(tensor.shape)}")
    if int(tensor.shape[0]) == num_frames:
        return tensor
    if int(tensor.shape[0]) == 1:
        return tensor.expand(num_frames, -1).clone()
    raise RuntimeError(
        f"HumanState.{name} has {int(tensor.shape[0])} frames; expected {num_frames} or shared shape (1,D)"
    )


def expand_human_state_for_output(state: HumanState, *, num_frames: int) -> HumanState:
    """Expand shared human root tensors into the legacy full-video result.pt layout."""

    return HumanState(
        global_orient=_expand_human_time_tensor(
            state.global_orient,
            num_frames=num_frames,
            name="global_orient",
        ),
        transl=_expand_human_time_tensor(
            state.transl,
            num_frames=num_frames,
            name="transl",
        ),
        shared_transl_residual=_expand_human_time_tensor(
            state.shared_transl_residual,
            num_frames=num_frames,
            name="shared_transl_residual",
        ),
        root_translation_axes=_expand_human_time_tensor(
            state.root_translation_axes,
            num_frames=num_frames,
            name="root_translation_axes",
        ),
        body_pose=_expand_human_time_tensor(
            state.body_pose,
            num_frames=num_frames,
            name="body_pose",
        ),
        left_hand_pose=_expand_human_time_tensor(
            state.left_hand_pose,
            num_frames=num_frames,
            name="left_hand_pose",
        ),
        right_hand_pose=_expand_human_time_tensor(
            state.right_hand_pose,
            num_frames=num_frames,
            name="right_hand_pose",
        ),
    )


def expand_state_for_output(
    state: ObjectState,
    *,
    num_frames: int,
) -> dict:
    """Expand shared or per-frame state tensors into the (T,*) result.pt layout."""
    all_rots = (
        state.rotation.unsqueeze(0).expand(num_frames, -1)
        if state.rotation.ndim == 1
        else state.rotation
    )
    all_trans = (
        state.translation.unsqueeze(0).expand(num_frames, -1)
        if state.translation.ndim == 1
        else state.translation
    )
    all_hinge = (
        state.hinge.unsqueeze(0).expand(num_frames, -1)
        if state.hinge.ndim == 1
        else state.hinge
    )
    all_slider = (
        state.slider.unsqueeze(0).expand(num_frames, -1)
        if state.slider.ndim == 1
        else state.slider
    )
    return {
        "rotations": all_rots,
        "translations": all_trans,
        "hinge_values": all_hinge,
        "slider_values": all_slider,
        "object_scale": state.scale,
    }


def build_pose_matrices(all_rots: np.ndarray, all_trans: np.ndarray) -> np.ndarray:
    """Convert world axis-angle rotations and translations into 4x4 object poses."""
    num_frames = all_rots.shape[0]
    poses_world = np.zeros((num_frames, 4, 4), dtype=np.float64)
    rotations_input = torch.from_numpy(np.ascontiguousarray(all_rots, dtype=np.float64))
    rotations = axis_angle_to_matrix(rotations_input).numpy()
    poses_world[:, :3, :3] = rotations
    poses_world[:, :3, 3] = all_trans
    poses_world[:, 3, 3] = 1.0
    return poses_world
