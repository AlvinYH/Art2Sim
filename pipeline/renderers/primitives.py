from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch

from pipeline.object_assets.articulated_types import ArticulatedAsset
from pipeline.utils.articulation_utils import compose_articulated_mesh_data


@dataclass
class MeshMaterial:
    """Material data consumed directly by the low-level mesh renderer."""

    type: str
    base_color: torch.Tensor
    texture_map: Optional[torch.Tensor]
    texture_path: Optional[str]
    cull_mode: str
    shading: str = "flat"


@dataclass
class MeshPrimitive:
    """Single triangle mesh primitive in the renderer's shared input format."""

    link_name: str
    shape_name: str
    shape_id: int
    primitive_order_in_shape: int
    primitive_name: str
    vertices: torch.Tensor
    faces: torch.Tensor
    uvs: torch.Tensor
    material: MeshMaterial


def texture_to_torch(texture_image: Optional[np.ndarray], device: torch.device) -> Optional[torch.Tensor]:
    """Convert numpy texture images into the tensor layout expected by nvdiffrast."""

    if texture_image is None:
        return None
    texture_np = np.asarray(texture_image)
    if texture_np.ndim == 2:
        texture_np = np.stack([texture_np] * 3, axis=-1)
    texture_t = torch.from_numpy(np.ascontiguousarray(texture_np)).to(device=device, dtype=torch.float32)
    if float(texture_t.max()) > 1.0:
        texture_t = texture_t / 255.0
    return texture_t.unsqueeze(0).contiguous()


def _base_color(color_value, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    color_t = color_value if torch.is_tensor(color_value) else torch.as_tensor(color_value, dtype=dtype)
    color_t = color_t.to(device=device, dtype=dtype)
    if color_t.ndim == 1:
        base_rgb = color_t.reshape(-1)[:3]
    elif color_t.ndim == 2 and color_t.shape[-1] >= 3:
        base_rgb = color_t[:, :3].mean(dim=0)
    else:
        raise ValueError(f"Unsupported mesh color shape: {tuple(color_t.shape)}")
    if float(base_rgb.max().item()) > 1.0:
        base_rgb = base_rgb / 255.0
    alpha = torch.ones((1,), device=device, dtype=dtype)
    return torch.cat([base_rgb.clamp(0.0, 1.0), alpha], dim=0)


def compose_mesh_primitives(
    meshes,
    *,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> list[MeshPrimitive]:
    """Adapt simple mesh dicts into the renderer's primitive format."""

    primitives: list[MeshPrimitive] = []
    for mesh_idx, mesh in enumerate(meshes):
        verts = mesh["vertices"]
        faces = mesh["faces"]
        colors = mesh["colors"]
        verts_t = verts.to(device=device, dtype=dtype) if torch.is_tensor(verts) else torch.as_tensor(
            verts,
            device=device,
            dtype=dtype,
        )
        faces_t = torch.as_tensor(faces, device=device, dtype=torch.int64)
        uvs_t = torch.zeros((verts_t.shape[0], 2), device=device, dtype=dtype)
        primitives.append(
            MeshPrimitive(
                link_name=f"mesh_{mesh_idx}",
                shape_name=f"mesh_{mesh_idx}",
                shape_id=mesh_idx,
                primitive_order_in_shape=0,
                primitive_name=f"mesh_{mesh_idx}",
                vertices=verts_t,
                faces=faces_t,
                uvs=uvs_t,
                material=MeshMaterial(
                    type="color",
                    base_color=_base_color(colors, device=device, dtype=dtype),
                    texture_map=None,
                    texture_path=None,
                    cull_mode="back",
                    shading=str(mesh.get("shading", "smooth_lit")),
                ),
            )
        )
    return primitives


def compose_articulated_primitives(
    asset: ArticulatedAsset,
    joint_states=None,
    *,
    scale=1.0,
    rotation: Optional[torch.Tensor] = None,
    translation: Optional[torch.Tensor] = None,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> list[MeshPrimitive]:
    """Build renderer primitives for one articulated asset pose."""

    device = device or torch.device("cpu")
    mesh_data = compose_articulated_mesh_data(
        asset,
        joint_states=joint_states,
        scale=scale,
        rotation=rotation,
        translation=translation,
        device=device,
        dtype=dtype,
    )
    primitives: list[MeshPrimitive] = []
    for mesh in mesh_data:
        material = mesh["material"]
        primitives.append(
            MeshPrimitive(
                link_name=str(mesh["link_name"]),
                shape_name=str(mesh["shape_name"]),
                shape_id=int(mesh["shape_id"]),
                primitive_order_in_shape=int(mesh["primitive_order_in_shape"]),
                primitive_name=str(mesh["primitive_name"]),
                vertices=torch.as_tensor(mesh["vertices"], device=device, dtype=dtype),
                faces=torch.as_tensor(mesh["faces"], device=device, dtype=torch.int64),
                uvs=torch.as_tensor(mesh["uvs"], device=device, dtype=dtype),
                material=MeshMaterial(
                    type=material.type,
                    base_color=torch.as_tensor(material.base_color, device=device, dtype=dtype),
                    texture_map=texture_to_torch(material.texture_image, device=device),
                    texture_path=material.texture_path,
                    cull_mode=str(material.cull_mode),
                    shading="flat",
                ),
            )
        )
    return primitives
