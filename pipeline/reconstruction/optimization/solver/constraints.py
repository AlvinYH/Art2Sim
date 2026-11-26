"""Support-region extraction helpers for articulated objects."""

from __future__ import annotations

import numpy as np
import torch

from pipeline.reconstruction.optimization.solver.state import ObjectState
from pipeline.utils.geom_utils import axis_angle_to_rotation_matrix, rotation_matrix_to_axis_angle


def project_world_rotation_to_floor_yaw(rotation_world: np.ndarray) -> np.ndarray:
    """Project a world rotation matrix to yaw around the z-up floor normal."""
    rotation_world = np.asarray(rotation_world, dtype=np.float32).reshape(3, 3)
    yaw = float(np.arctan2(rotation_world[1, 0], rotation_world[0, 0]))
    cos_yaw = float(np.cos(yaw))
    sin_yaw = float(np.sin(yaw))
    return np.asarray(
        [
            [cos_yaw, -sin_yaw, 0.0],
            [sin_yaw, cos_yaw, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )


def compute_support_bottom_height_world(
    *,
    tensor_asset,
    support_vertex_indices: np.ndarray,
    rotation_world: np.ndarray,
    translation_world: np.ndarray,
    hinge_vals: np.ndarray,
    slider_vals: np.ndarray,
    scale: np.ndarray,
    device: torch.device,
) -> float:
    """Run FK and return the lowest selected support vertex z in world-frame meters."""
    rotation_aa = rotation_matrix_to_axis_angle(
        np.asarray(rotation_world, dtype=np.float32).reshape(3, 3)
    )
    with torch.no_grad():
        verts_world = tensor_asset.forward_kinematics_batch(
            rotation=torch.as_tensor(
                rotation_aa,
                dtype=torch.float32,
                device=device,
            ).reshape(1, 3),
            translation=torch.as_tensor(
                np.asarray(translation_world, dtype=np.float32),
                dtype=torch.float32,
                device=device,
            ).reshape(1, 3),
            hinge=torch.as_tensor(
                np.asarray(hinge_vals, dtype=np.float32),
                dtype=torch.float32,
                device=device,
            ).reshape(1, -1),
            slider=torch.as_tensor(
                np.asarray(slider_vals, dtype=np.float32),
                dtype=torch.float32,
                device=device,
            ).reshape(1, -1),
            scale=torch.as_tensor(
                np.asarray(scale, dtype=np.float32).reshape(-1),
                dtype=torch.float32,
                device=device,
            ),
            apply_global_transform=True,
        )[0]
    support_verts = verts_world.index_select(
        0,
        torch.as_tensor(
            support_vertex_indices,
            device=device,
            dtype=torch.long,
        ).reshape(-1),
    )
    return float(support_verts[:, 2].min().detach().cpu())


def apply_initial_support_constraints(
    state: ObjectState,
    *,
    tensor_asset,
    support_vertex_indices: np.ndarray,
    world: dict,
    object_pose_cfg,
) -> ObjectState:
    """Project the loaded object-init state into the configured support-plane parameterization."""
    floor_supported = world["floor_supported"]
    if floor_supported is None:
        if str(object_pose_cfg.rotation.mode) != "fixed" or str(object_pose_cfg.translation.mode) != "fixed":
            raise RuntimeError("An unknown object floor support requires a fixed object pose")
        return state
    if type(floor_supported) is not bool:
        raise RuntimeError("world.floor_supported must be a boolean")
    has_support_plane = bool(world["support"]["enabled"])
    use_floor_support_plane = has_support_plane and floor_supported
    rotation_mode = str(object_pose_cfg.rotation.mode)
    translation_mode = str(object_pose_cfg.translation.mode)
    if rotation_mode not in {"fixed", "yaw_only", "full_so3"}:
        raise RuntimeError(
            "optimization.object_pose.rotation.mode must be fixed, yaw_only, or full_so3; "
            f"got {rotation_mode!r}"
        )
    if translation_mode not in {"fixed", "full_xyz", "ground_support"}:
        raise RuntimeError(
            "optimization.object_pose.translation.mode must be fixed, full_xyz, or ground_support; "
            f"got {translation_mode!r}"
        )
    if rotation_mode == "yaw_only" and not has_support_plane:
        raise RuntimeError(
            "optimization.object_pose.rotation.mode='yaw_only' requires a support plane"
        )
    if translation_mode == "ground_support" and not use_floor_support_plane:
        raise RuntimeError(
            "optimization.object_pose.translation.mode='ground_support' requires "
            "a floor-supported object and support plane"
        )

    # The ARCTIC adapter supplies a full calibrated per-frame SE(3) trajectory.
    # With no floor constraint and unconstrained root modes there is nothing to
    # project; returning it unchanged preserves the trajectory shape.  Legacy
    # D3D paths still take the historical scalar-root code below.
    if (
        not use_floor_support_plane
        and rotation_mode == "full_so3"
        and translation_mode == "full_xyz"
    ):
        return state

    device = state.rotation.device
    rotation_world = axis_angle_to_rotation_matrix(
        state.rotation.detach().cpu().numpy().astype(np.float32, copy=False)
    )
    translation_world = state.translation.detach().cpu().numpy().astype(np.float32, copy=True)
    if rotation_mode == "yaw_only":
        rotation_world = project_world_rotation_to_floor_yaw(rotation_world)

    if translation_mode == "ground_support":
        support_plane_offset = world["support_plane_offset"]
        if support_plane_offset is None:
            raise RuntimeError("ground_support translation init requires support_plane_offset")
        init_bottom_z = compute_support_bottom_height_world(
            tensor_asset=tensor_asset,
            support_vertex_indices=support_vertex_indices,
            rotation_world=rotation_world,
            translation_world=translation_world,
            hinge_vals=state.hinge.detach().cpu().numpy(),
            slider_vals=state.slider.detach().cpu().numpy(),
            scale=state.scale.detach().cpu().numpy(),
            device=device,
        )
        translation_world[2] += float(support_plane_offset) - init_bottom_z
        print(
            "[Optimization] Support-plane init z correction: "
            f"bottom_z={init_bottom_z:.6f} -> {float(support_plane_offset):.6f}, "
            f"tz={float(translation_world[2]):.6f}"
        )

    constrained_state = ObjectState(
        rotation=torch.as_tensor(
            rotation_matrix_to_axis_angle(rotation_world),
            dtype=state.rotation.dtype,
            device=device,
        ),
        translation=torch.as_tensor(
            translation_world,
            dtype=state.translation.dtype,
            device=device,
        ),
        hinge=state.hinge,
        slider=state.slider,
        scale=state.scale,
    )
    return constrained_state
