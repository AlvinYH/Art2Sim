"""Helpers for turning articulated assets plus joint states into posed mesh.

This module adapts the canonical tensorized FK to mesh-renderer inputs.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F
import trimesh
from PIL import Image

from pipeline.object_assets.articulated_types import ArticulatedAsset
from pipeline.utils.rotation import rotation_matrix_to_axis_angle


def _joint_state_tensor(
    joint_states: Optional[Dict[str, object]],
    link_name: str,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Resolve one joint state value to a tensor, defaulting missing joints to zero."""

    joint_state_value = 0.0
    if joint_states and link_name in joint_states:
        joint_state_value = joint_states[link_name]
    if isinstance(joint_state_value, torch.Tensor):
        return joint_state_value.to(device=device, dtype=dtype)
    return torch.tensor(float(joint_state_value), device=device, dtype=dtype)


def compute_articulated_link_transforms(
    asset: ArticulatedAsset,
    joint_states: Optional[Dict[str, object]] = None,
    *,
    scale=1.0,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> Dict[str, torch.Tensor]:
    """Return the canonical FK affine map for every asset link.

    Each map takes a native link-local point directly into the shared object
    root.  It includes the object's shared-root xyz scale and can therefore be
    non-rigid when that scale is anisotropic.
    """

    device = device or torch.device("cpu")
    tensor = asset.tensorize(device=device, dtype=dtype)

    def states_for(link_ids: torch.Tensor) -> torch.Tensor:
        values = [
            _joint_state_tensor(
                joint_states,
                tensor.link_names[int(link_id)],
                device=device,
                dtype=dtype,
            )
            for link_id in link_ids.detach().cpu().tolist()
        ]
        if not values:
            return torch.zeros((0,), device=device, dtype=dtype)
        return torch.stack(values).reshape(-1)

    transforms = tensor.link_affine_transforms_batch(
        hinge=states_for(tensor.hinge_link_ids),
        slider=states_for(tensor.slider_link_ids),
        scale=scale,
    )[0]
    return {
        link_name: transforms[link_index]
        for link_index, link_name in enumerate(tensor.link_names)
    }


def compose_articulated_mesh_data(
    asset: ArticulatedAsset,
    joint_states: Optional[Dict[str, object]] = None,
    *,
    scale=1.0,
    rotation: Optional[torch.Tensor] = None,
    translation: Optional[torch.Tensor] = None,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> list[dict[str, object]]:
    """Run canonical FK and return posed mesh data in the object root frame."""

    device = device or torch.device("cpu")
    if rotation is not None:
        rotation = rotation.to(device=device, dtype=dtype).reshape(3, 3)
    if translation is not None:
        translation = translation.to(device=device, dtype=dtype).reshape(3)

    world_transforms = compute_articulated_link_transforms(
        asset,
        joint_states=joint_states,
        scale=scale,
        device=device,
        dtype=dtype,
    )

    meshes: list[dict[str, object]] = []
    for primitive in asset.primitives:
        verts = torch.as_tensor(primitive.vertices, device=device, dtype=dtype)
        world_transform = world_transforms[primitive.link_name]
        verts_h = torch.cat([verts, torch.ones((verts.shape[0], 1), device=device, dtype=dtype)], dim=-1)
        verts = (verts_h @ world_transform.T)[:, :3]
        if rotation is not None:
            verts = verts @ rotation.T
        if translation is not None:
            verts = verts + translation.unsqueeze(0)
        meshes.append(
            {
                "link_name": primitive.link_name,
                "shape_name": primitive.shape_name,
                "shape_id": int(primitive.shape_id),
                "primitive_order_in_shape": int(primitive.primitive_order_in_shape),
                "primitive_name": primitive.primitive_name,
                "vertices": verts,
                "faces": torch.as_tensor(primitive.faces, device=device, dtype=torch.int64),
                "uvs": torch.as_tensor(primitive.uvs, device=device, dtype=dtype),
                "material": primitive.material,
            }
        )
    return meshes


def set_renderer_joint_values_physical(
    renderer,
    hinge_vals: np.ndarray,
    slider_vals: np.ndarray,
) -> None:
    hinge_idx = 0
    slider_idx = 0
    for part in renderer.movable_parts:
        if part.joint_type == "hinge" and renderer.joint_angles is not None:
            renderer._set_joint_parameter_physical(renderer.joint_angles, hinge_idx, float(hinge_vals[hinge_idx]), part)
            hinge_idx += 1
        elif part.joint_type == "slider" and renderer.joint_distances is not None:
            renderer._set_joint_parameter_physical(renderer.joint_distances, slider_idx, float(slider_vals[slider_idx]), part)
            slider_idx += 1


def render_articulated_state(
    renderer,
    scale: float | np.ndarray | torch.Tensor,
    hinge_vals: np.ndarray,
    slider_vals: np.ndarray,
    pose_4x4: np.ndarray,
    camera,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Render one articulated object state while restoring the renderer afterwards."""
    previous_state = renderer.get_current_state()
    scale_tensor = torch.as_tensor(scale, dtype=torch.float32, device=device).reshape(-1)
    if scale_tensor.numel() not in {1, 3}:
        raise RuntimeError(f"object scale must be scalar or xyz, got shape {tuple(scale_tensor.shape)}")

    pose = np.asarray(pose_4x4, dtype=np.float64).reshape(4, 4)
    rotation = rotation_matrix_to_axis_angle(pose[:3, :3])
    renderer.global_scale.data = scale_tensor.reshape(-1)
    renderer.global_rotation_axis_angle.data = torch.as_tensor(rotation, dtype=torch.float32, device=device)
    renderer.global_translation.data = torch.as_tensor(pose[:3, 3], dtype=torch.float32, device=device)
    set_renderer_joint_values_physical(renderer, hinge_vals, slider_vals)

    try:
        with torch.no_grad():
            output = renderer.render(camera=camera, background_color=(0.0, 0.0, 0.0))
        rgb = output.rgb.detach().float()
        if rgb.ndim == 4:
            rgb = rgb.squeeze(0)
        return (
            rgb.clamp(0.0, 1.0),
            output.mask.detach().float().squeeze(),
            output.depth.detach().float().squeeze(),
        )
    finally:
        renderer.load_state(previous_state)


def render_articulated_state_numpy(
    renderer,
    scale: float | np.ndarray | torch.Tensor,
    hinge_vals: np.ndarray,
    slider_vals: np.ndarray,
    pose_4x4: np.ndarray,
    K: np.ndarray,
    height: int,
    width: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Render one articulated state and materialize RGB, mask, and depth arrays."""
    from pipeline.utils.camera_utils import make_image_camera

    rgb, mask, depth = render_articulated_state(
        renderer=renderer,
        scale=scale,
        hinge_vals=hinge_vals,
        slider_vals=slider_vals,
        pose_4x4=pose_4x4,
        camera=make_image_camera(
            camera_intrinsics=K,
            width=width,
            height=height,
            znear=0.001,
            zfar=100.0,
        ),
        device=device,
    )
    return articulated_render_outputs_to_numpy(rgb, mask, depth)


def articulated_render_outputs_to_numpy(
    rgb: torch.Tensor,
    mask: torch.Tensor,
    depth: torch.Tensor,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Materialize articulated render outputs using the initialization array convention."""
    rgb_array = np.clip(rgb.detach().cpu().numpy() * 255.0, 0.0, 255.0).astype(np.uint8)
    mask_array = (np.asarray(mask.detach().cpu().numpy()).squeeze() > 0.5).astype(np.uint8)
    depth_array = np.asarray(depth.detach().cpu().numpy()).squeeze().astype(np.float32)
    return rgb_array, mask_array, depth_array


def _foundation_pose_texture_visual(primitives):
    """Return one TextureVisuals for any articulated asset that has textures."""

    materials = [primitive.material for primitive in primitives]
    if not any(material.type == "texture" and material.texture_image is not None for material in materials):
        return None
    paths = {str(material.texture_path) for material in materials}
    if (
        len(paths) == 1
        and all(material.type == "texture" and material.texture_image is not None for material in materials)
    ):
        return trimesh.visual.texture.TextureVisuals(
            uv=np.concatenate([primitive.uvs for primitive in primitives], axis=0),
            image=Image.fromarray(np.asarray(materials[0].texture_image)),
        )

    images = []
    for material in materials:
        color = np.asarray(material.base_color[:3], dtype=np.float32)
        color = color / 255.0 if float(color.max()) > 1.0 else color
        if material.type == "texture" and material.texture_image is not None:
            image = np.asarray(material.texture_image)[..., :3].astype(np.float32)
            image = image / 255.0 if float(image.max()) > 1.0 else image
            images.append(np.clip(image * color.reshape(1, 1, 3), 0.0, 1.0))
        else:
            images.append(color.reshape(1, 1, 3))
    atlas_width = max(image.shape[1] for image in images)
    atlas_height = sum(image.shape[0] for image in images)
    atlas = np.zeros((atlas_height, atlas_width, 3), dtype=np.uint8)
    atlas_uvs = []
    y_offset = 0
    for primitive, image in zip(primitives, images):
        height, width = image.shape[:2]
        atlas[y_offset : y_offset + height, :width] = np.rint(image * 255.0).astype(np.uint8)
        uv = np.asarray(primitive.uvs, dtype=np.float32).copy()
        if float(np.max(np.abs(uv))) > 4.0:
            uv /= np.array([max(width, 1), max(height, 1)], dtype=np.float32)
        uv = np.mod(uv, 1.0)
        uv[:, 0] *= float(width) / float(atlas_width)
        uv[:, 1] = (uv[:, 1] * float(height) + float(y_offset)) / float(atlas_height)
        atlas_uvs.append(uv)
        y_offset += height
    return trimesh.visual.texture.TextureVisuals(
        uv=np.concatenate(atlas_uvs, axis=0),
        image=Image.fromarray(atlas),
    )


def build_articulated_mesh_from_state(
    renderer,
    scale: float,
    hinge_vals: np.ndarray,
    slider_vals: np.ndarray,
):
    prev_state = renderer.get_current_state()
    try:
        set_renderer_joint_values_physical(renderer, hinge_vals, slider_vals)
        vertices, faces = renderer.get_deformed_geometry(apply_global_scale=False)
        if vertices is None or faces is None:
            raise RuntimeError("Failed to compose articulated mesh for FoundationPose init")
        mesh = trimesh.Trimesh(
            vertices=np.asarray(vertices, dtype=np.float64) * float(scale),
            faces=np.asarray(faces, dtype=np.int64),
            process=False,
            maintain_order=True,
        )
        texture_visual = _foundation_pose_texture_visual(renderer.asset.primitives)
        if texture_visual is not None:
            mesh.visual = texture_visual
        return mesh
    finally:
        renderer.load_state(prev_state)


def build_canonical_verts_and_labels(renderer, device: torch.device):
    verts_list = []
    labels_list = []

    for part in renderer.static_parts:
        verts = renderer.original_vertices_cache[f"static_{renderer.static_parts.index(part)}"]
        verts_list.append(verts)
        labels_list.append(torch.zeros(verts.shape[0], dtype=torch.long, device=device))

    for idx, _part in enumerate(renderer.movable_parts):
        verts = renderer.original_vertices_cache[f"movable_{idx}"]
        verts_list.append(verts)
        labels_list.append(torch.full((verts.shape[0],), idx + 1, dtype=torch.long, device=device))

    canonical_verts = torch.cat(verts_list, dim=0) if verts_list else torch.empty(0, 3, device=device)
    part_labels = torch.cat(labels_list, dim=0) if labels_list else torch.empty(0, dtype=torch.long, device=device)
    return canonical_verts, part_labels


def split_joint_values(renderer, values_by_joint, *, tensor_asset=None) -> tuple[np.ndarray, np.ndarray]:
    """Resolve named joint values in renderer order or canonical FK order."""
    if tensor_asset is None:
        parts = renderer.movable_parts
        hinge_names = [part.joint_name for part in parts if part.joint_type == "hinge"]
        slider_names = [part.joint_name for part in parts if part.joint_type == "slider"]
    else:
        joints = renderer.asset.joints
        hinge_names = [joints[tensor_asset.link_names[i]].joint_name for i in tensor_asset.hinge_link_ids.tolist()]
        slider_names = [joints[tensor_asset.link_names[i]].joint_name for i in tensor_asset.slider_link_ids.tolist()]

    hinge = np.asarray([float(values_by_joint[name]) for name in hinge_names], dtype=np.float32)
    slider = np.asarray([float(values_by_joint[name]) for name in slider_names], dtype=np.float32)
    if not (np.isfinite(hinge).all() and np.isfinite(slider).all()):
        raise ValueError("Initial joint values must be finite")
    return hinge, slider


def build_joint_infos(renderer, device: torch.device):
    joint_infos = []
    joint_limits = []
    for part in renderer.movable_parts:
        joint_infos.append({
            "link_name": str(part.link_name),
            "joint_name": str(part.joint_name),
            "joint_id": int(part.joint_id),
            "joint_type": part.joint_type,
            "no_limit": bool(part.no_limit),
            "semantic_name": str(part.semantic_name),
            "origin": part.joint_origin.detach().clone().to(device),
            "direction": F.normalize(part.joint_direction.detach().clone().to(device), dim=-1),
        })
        joint_limits.append(type(renderer)._joint_limit_bounds(part))
    return joint_infos, joint_limits
