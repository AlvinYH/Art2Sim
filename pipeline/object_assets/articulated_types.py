from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

from pipeline.utils.rotation import rpy_to_matrix_np


_ROOT_PARENT_LINKS = {"", "world", "base"}


def _link_sort_key(link_name: str) -> tuple[int, str]:
    token = str(link_name).split("_")[-1]
    if token.isdigit():
        return int(token), str(link_name)
    return 10**9, str(link_name)


def _axis_and_angle_to_matrix_batch(axis: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    axis = axis.reshape(-1, 3)
    angle = angle.reshape(-1, 1)
    axis = axis / torch.linalg.norm(axis, dim=-1, keepdim=True).clamp_min(1e-8)
    x, y, z = axis[:, 0], axis[:, 1], axis[:, 2]
    c = torch.cos(angle[:, 0])
    s = torch.sin(angle[:, 0])
    C = 1.0 - c
    return torch.stack(
        [
            torch.stack([c + x * x * C, x * y * C - z * s, x * z * C + y * s], dim=-1),
            torch.stack([y * x * C + z * s, c + y * y * C, y * z * C - x * s], dim=-1),
            torch.stack([z * x * C - y * s, z * y * C + x * s, c + z * z * C], dim=-1),
        ],
        dim=1,
    )


def _axis_angle_vector_to_matrix_batch(axis_angle: torch.Tensor) -> torch.Tensor:
    axis_angle = axis_angle.reshape(-1, 3)
    angle = torch.linalg.norm(axis_angle, dim=-1, keepdim=True)
    axis = axis_angle / angle.clamp_min(1e-8)
    return _axis_and_angle_to_matrix_batch(axis=axis, angle=angle[:, 0])


def _broadcast_state_tensor(
    value: Optional[torch.Tensor | np.ndarray | float],
    *,
    batch_size: int,
    width: int,
    device: torch.device,
    dtype: torch.dtype,
    default: float,
    name: str,
) -> torch.Tensor:
    if width == 0:
        return torch.zeros((batch_size, 0), device=device, dtype=dtype)
    if value is None:
        return torch.full((batch_size, width), float(default), device=device, dtype=dtype)
    tensor = torch.as_tensor(value, device=device, dtype=dtype)
    if tensor.ndim == 0:
        return tensor.reshape(1, 1).expand(batch_size, width)
    if tensor.ndim == 1:
        if tensor.shape[0] == width:
            return tensor.reshape(1, width).expand(batch_size, width)
        if width == 1 and tensor.shape[0] == batch_size:
            return tensor.reshape(batch_size, 1)
        raise ValueError(f"Unsupported {name} shape: {tuple(tensor.shape)}")
    if tensor.ndim == 2:
        if tensor.shape[1] != width:
            raise ValueError(f"Unsupported {name} shape: {tuple(tensor.shape)}")
        if tensor.shape[0] == batch_size:
            return tensor
        if tensor.shape[0] == 1:
            return tensor.expand(batch_size, width)
    raise ValueError(f"Unsupported {name} shape: {tuple(tensor.shape)}")


def _broadcast_scale_tensor(
    value: Optional[torch.Tensor | np.ndarray | float],
    *,
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    if value is None:
        return torch.ones((batch_size, 3), device=device, dtype=dtype)
    tensor = torch.as_tensor(value, device=device, dtype=dtype)
    if tensor.ndim == 0:
        return tensor.reshape(1, 1).expand(batch_size, 3)
    if tensor.ndim == 1:
        if tensor.shape[0] == 1:
            return tensor.reshape(1, 1).expand(batch_size, 3)
        if tensor.shape[0] == 3:
            return tensor.reshape(1, 3).expand(batch_size, 3)
        if tensor.shape[0] == batch_size:
            return tensor.reshape(batch_size, 1).expand(batch_size, 3)
        raise ValueError(f"Unsupported scale shape: {tuple(tensor.shape)}")
    if tensor.ndim == 2:
        if tensor.shape == (batch_size, 3):
            return tensor
        if tensor.shape == (batch_size, 1):
            return tensor.expand(batch_size, 3)
        if tensor.shape == (1, 3):
            return tensor.expand(batch_size, 3)
        if tensor.shape == (1, 1):
            return tensor.expand(batch_size, 3)
    raise ValueError(f"Unsupported scale shape: {tuple(tensor.shape)}")


@dataclass
class TensorizedArticulatedMaterial:
    type: str
    base_color: torch.Tensor
    texture_map: Optional[torch.Tensor]
    texture_path: Optional[str]
    cull_mode: str


@dataclass
class TensorizedArticulatedAsset:
    asset_dir: str
    link_names: tuple[str, ...]
    rest_vertices: torch.Tensor
    faces: torch.Tensor
    vertex_link_ids: torch.Tensor
    link_parent_ids: tuple[int, ...]
    joint_types: tuple[int, ...]
    joint_origins: torch.Tensor
    joint_rpy_rot: torch.Tensor
    joint_axes: torch.Tensor
    joint_limit_lower: torch.Tensor
    joint_limit_upper: torch.Tensor
    joint_has_limit: torch.Tensor
    hinge_link_ids: torch.Tensor
    slider_link_ids: torch.Tensor
    uvs: Optional[torch.Tensor] = None
    face_material_ids: Optional[torch.Tensor] = None
    materials: Optional[List[TensorizedArticulatedMaterial]] = None

    @property
    def asset_id(self) -> str:
        return Path(self.asset_dir).name

    def _infer_batch_size(
        self,
        *,
        rotation: Optional[torch.Tensor | np.ndarray] = None,
        translation: Optional[torch.Tensor | np.ndarray] = None,
        hinge: Optional[torch.Tensor | np.ndarray] = None,
        slider: Optional[torch.Tensor | np.ndarray] = None,
        scale: Optional[torch.Tensor | np.ndarray | float] = None,
    ) -> int:
        candidates: list[int] = []
        for value, width in (
            (rotation, 3),
            (translation, 3),
            (hinge, int(self.hinge_link_ids.shape[0])),
            (slider, int(self.slider_link_ids.shape[0])),
        ):
            if value is None:
                continue
            tensor = torch.as_tensor(value)
            if tensor.ndim == 2:
                candidates.append(int(tensor.shape[0]))
            elif tensor.ndim == 1 and width == 1 and tensor.shape[0] != 1:
                candidates.append(int(tensor.shape[0]))
        if scale is not None:
            scale_t = torch.as_tensor(scale)
            if scale_t.ndim == 2:
                candidates.append(int(scale_t.shape[0]))
            elif scale_t.ndim == 1 and scale_t.shape[0] not in {1, 3}:
                candidates.append(int(scale_t.shape[0]))
        return max(candidates) if candidates else 1

    def link_affine_transforms_batch(
        self,
        *,
        hinge: Optional[torch.Tensor | np.ndarray] = None,
        slider: Optional[torch.Tensor | np.ndarray] = None,
        scale: Optional[torch.Tensor | np.ndarray | float] = None,
    ) -> torch.Tensor:
        """Return object-root affine maps from each link's native local frame."""
        device = self.rest_vertices.device
        dtype = self.rest_vertices.dtype
        batch_size = self._infer_batch_size(
            hinge=hinge,
            slider=slider,
            scale=scale,
        )
        hinge_b = _broadcast_state_tensor(
            hinge,
            batch_size=batch_size,
            width=int(self.hinge_link_ids.shape[0]),
            device=device,
            dtype=dtype,
            default=0.0,
            name="hinge",
        )
        slider_b = _broadcast_state_tensor(
            slider,
            batch_size=batch_size,
            width=int(self.slider_link_ids.shape[0]),
            device=device,
            dtype=dtype,
            default=0.0,
            name="slider",
        )
        scale_b = _broadcast_scale_tensor(
            scale,
            batch_size=batch_size,
            device=device,
            dtype=dtype,
        )

        num_links = len(self.link_parent_ids)
        link_state_values = torch.zeros((batch_size, num_links), device=device, dtype=dtype)
        if self.hinge_link_ids.numel() > 0:
            link_state_values[:, self.hinge_link_ids.long()] = hinge_b
        if self.slider_link_ids.numel() > 0:
            link_state_values[:, self.slider_link_ids.long()] = slider_b

        eye = torch.eye(4, device=device, dtype=dtype).unsqueeze(0).expand(batch_size, -1, -1)
        scale_transform = eye.clone()
        scale_transform[:, :3, :3] = torch.diag_embed(scale_b)
        rest_link_transforms = []
        dynamic_transforms = []
        link_affine_transforms = []
        for link_idx in range(num_links):
            parent_idx = self.link_parent_ids[link_idx]
            parent_rest = eye if parent_idx < 0 else rest_link_transforms[parent_idx]
            parent_dynamic = eye if parent_idx < 0 else dynamic_transforms[parent_idx]

            static_local = eye.clone()
            static_local[:, :3, :3] = self.joint_rpy_rot[link_idx].unsqueeze(0).expand(batch_size, -1, -1)
            static_local[:, :3, 3] = self.joint_origins[link_idx].unsqueeze(0).expand(batch_size, -1)
            rest_link = torch.bmm(parent_rest, static_local)
            rest_link_transforms.append(rest_link)

            joint_type = self.joint_types[link_idx]
            if joint_type == 1:
                pivot_rest = rest_link[:, :3, 3]
                pivot_h = torch.cat(
                    [pivot_rest, torch.ones((batch_size, 1), device=device, dtype=dtype)],
                    dim=-1,
                )
                pivot = torch.bmm(scale_transform, pivot_h.unsqueeze(-1)).squeeze(-1)[..., :3]
                pivot = torch.bmm(
                    parent_dynamic,
                    torch.cat(
                        [pivot, torch.ones((batch_size, 1), device=device, dtype=dtype)],
                        dim=-1,
                    ).unsqueeze(-1),
                ).squeeze(-1)[..., :3]
                axis_rest = torch.bmm(
                    rest_link[:, :3, :3],
                    self.joint_axes[link_idx].reshape(1, 3, 1).expand(batch_size, -1, -1),
                ).squeeze(-1)
                axis = torch.bmm(parent_dynamic[:, :3, :3], axis_rest.unsqueeze(-1)).squeeze(-1)
                rotation_joint = _axis_and_angle_to_matrix_batch(
                    axis=axis,
                    angle=link_state_values[:, link_idx],
                )
                motion = eye.clone()
                motion[:, :3, :3] = rotation_joint
                motion[:, :3, 3] = pivot - torch.bmm(
                    rotation_joint,
                    pivot.unsqueeze(-1),
                ).squeeze(-1)
                dynamic = torch.bmm(motion, parent_dynamic)
            elif joint_type == 2:
                axis_rest = torch.bmm(
                    rest_link[:, :3, :3],
                    self.joint_axes[link_idx].reshape(1, 3, 1).expand(batch_size, -1, -1),
                ).squeeze(-1)
                scaled_delta = (
                    scale_b
                    * axis_rest
                    * link_state_values[:, link_idx].unsqueeze(-1)
                )
                delta = torch.bmm(
                    parent_dynamic[:, :3, :3],
                    scaled_delta.unsqueeze(-1),
                ).squeeze(-1)
                dynamic = parent_dynamic.clone()
                dynamic[:, :3, 3] = dynamic[:, :3, 3] + delta
            else:
                dynamic = parent_dynamic
            dynamic_transforms.append(dynamic)
            link_affine_transforms.append(
                torch.bmm(torch.bmm(dynamic, scale_transform), rest_link)
            )
        return torch.stack(link_affine_transforms, dim=1)

    def forward_kinematics_batch(
        self,
        *,
        rotation: Optional[torch.Tensor | np.ndarray] = None,
        translation: Optional[torch.Tensor | np.ndarray] = None,
        hinge: Optional[torch.Tensor | np.ndarray] = None,
        slider: Optional[torch.Tensor | np.ndarray] = None,
        scale: Optional[torch.Tensor | np.ndarray | float] = None,
        apply_global_transform: bool = True,
    ) -> torch.Tensor:
        """Pose native link-local mesh vertices with shared-root xyz scale."""
        device = self.rest_vertices.device
        dtype = self.rest_vertices.dtype
        batch_size = self._infer_batch_size(
            rotation=rotation,
            translation=translation,
            hinge=hinge,
            slider=slider,
            scale=scale,
        )
        rotation_b = _broadcast_state_tensor(
            rotation,
            batch_size=batch_size,
            width=3,
            device=device,
            dtype=dtype,
            default=0.0,
            name="rotation",
        )
        translation_b = _broadcast_state_tensor(
            translation,
            batch_size=batch_size,
            width=3,
            device=device,
            dtype=dtype,
            default=0.0,
            name="translation",
        )
        hinge_b = _broadcast_state_tensor(
            hinge,
            batch_size=batch_size,
            width=int(self.hinge_link_ids.shape[0]),
            device=device,
            dtype=dtype,
            default=0.0,
            name="hinge",
        )
        slider_b = _broadcast_state_tensor(
            slider,
            batch_size=batch_size,
            width=int(self.slider_link_ids.shape[0]),
            device=device,
            dtype=dtype,
            default=0.0,
            name="slider",
        )
        scale_b = _broadcast_scale_tensor(
            scale,
            batch_size=batch_size,
            device=device,
            dtype=dtype,
        )

        link_affine = self.link_affine_transforms_batch(
            hinge=hinge_b,
            slider=slider_b,
            scale=scale_b,
        )
        verts_local = self.rest_vertices.unsqueeze(0).expand(batch_size, -1, -1)
        verts_h = torch.cat(
            [
                verts_local,
                torch.ones((batch_size, verts_local.shape[1], 1), device=device, dtype=dtype),
            ],
            dim=-1,
        )
        vertex_transforms = link_affine[:, self.vertex_link_ids.long(), :, :]
        verts_world = torch.matmul(
            verts_h.unsqueeze(-2),
            vertex_transforms.transpose(-1, -2),
        ).squeeze(-2)[..., :3]
        if not apply_global_transform:
            return verts_world

        global_rotation = _axis_angle_vector_to_matrix_batch(rotation_b)
        return torch.bmm(verts_world, global_rotation.transpose(1, 2)) + translation_b.unsqueeze(1)


@dataclass
class ArticulatedMaterial:
    type: str
    base_color: np.ndarray
    texture_image: Optional[np.ndarray] = None
    texture_path: Optional[str] = None
    cull_mode: str = "back"

    def __post_init__(self) -> None:
        self.type = str(self.type)
        self.cull_mode = str(self.cull_mode)
        self.base_color = np.asarray(self.base_color, dtype=np.float32).reshape(4)
        if self.texture_image is not None:
            tex = np.asarray(self.texture_image)
            if tex.ndim == 2:
                tex = np.stack([tex] * 3, axis=-1)
            if tex.ndim != 3 or tex.shape[2] not in {3, 4}:
                raise ValueError(f"Unexpected texture image shape: {tex.shape}")
            self.texture_image = np.ascontiguousarray(tex)


@dataclass
class ArticulatedPrimitive:
    link_name: str
    shape_name: str
    shape_id: int
    primitive_order_in_shape: int
    primitive_name: str
    vertices: np.ndarray
    faces: np.ndarray
    uvs: np.ndarray
    material: ArticulatedMaterial

    def __post_init__(self) -> None:
        self.vertices = np.asarray(self.vertices, dtype=np.float32).reshape(-1, 3)
        self.faces = np.asarray(self.faces, dtype=np.int64).reshape(-1, 3)
        self.uvs = np.asarray(self.uvs, dtype=np.float32).reshape(-1, 2)


@dataclass
class ArticulatedJoint:
    link_name: str
    joint_name: str
    joint_type: str
    axis_origin: np.ndarray
    axis_direction: np.ndarray
    limit_a: float
    limit_b: float
    no_limit: bool
    semantic_name: str = ""
    parent_link: str = ""
    joint_origin: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float32))
    joint_rpy: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float32))

    def __post_init__(self) -> None:
        self.axis_origin = np.asarray(self.axis_origin, dtype=np.float32).reshape(3)
        self.axis_direction = np.asarray(self.axis_direction, dtype=np.float32).reshape(3)
        self.joint_origin = np.asarray(self.joint_origin, dtype=np.float32).reshape(3)
        self.joint_rpy = np.asarray(self.joint_rpy, dtype=np.float32).reshape(3)


@dataclass
class ArticulatedAsset:
    asset_dir: str
    primitives: List[ArticulatedPrimitive]
    joints: Dict[str, ArticulatedJoint]
    bbox_min: np.ndarray
    bbox_max: np.ndarray
    metadata: Dict[str, object] = field(default_factory=dict)

    @property
    def asset_id(self) -> str:
        return Path(self.asset_dir).name

    def default_joint_values(self) -> Dict[str, float]:
        """Return the canonical native q for every movable asset joint."""
        values: Dict[str, float] = {}
        for child_link in sorted(self.joints):
            joint = self.joints[child_link]
            if joint.joint_type in {"static", "fixed"}:
                continue
            if joint.joint_type not in {"revolute", "prismatic"}:
                raise RuntimeError(
                    f"Unsupported movable joint type {joint.joint_type!r} "
                    f"for {joint.joint_name!r}"
                )
            if not joint.joint_name:
                raise RuntimeError(f"Movable joint on {child_link!r} has no joint name")
            if joint.joint_name in values:
                raise RuntimeError(f"Duplicate movable joint name {joint.joint_name!r}")
            if joint.no_limit:
                value = 0.0
            else:
                lower = min(float(joint.limit_a), float(joint.limit_b))
                upper = max(float(joint.limit_a), float(joint.limit_b))
                value = float(np.clip(0.0, lower, upper))
            values[joint.joint_name] = value
        return values

    def tensorize(
        self,
        device: torch.device | str,
        dtype: torch.dtype = torch.float32,
        include_materials: bool = False,
    ) -> TensorizedArticulatedAsset:
        device = torch.device(device)

        all_link_names = {primitive.link_name for primitive in self.primitives}
        all_link_names.update(self.joints.keys())
        for joint in self.joints.values():
            parent_name = str(joint.parent_link)
            if parent_name not in _ROOT_PARENT_LINKS:
                all_link_names.add(parent_name)

        ordered_links: list[str] = []
        visiting: set[str] = set()
        visited: set[str] = set()

        def visit(link_name: str) -> None:
            if link_name in visited:
                return
            if link_name in visiting:
                raise RuntimeError(f"Detected articulation cycle while tensorizing asset {self.asset_id}: {link_name}")
            visiting.add(link_name)
            if link_name in self.joints:
                parent_name = str(self.joints[link_name].parent_link)
                if parent_name not in _ROOT_PARENT_LINKS:
                    if parent_name not in all_link_names:
                        raise KeyError(
                            f"Parent link '{parent_name}' of '{link_name}' is missing in asset {self.asset_id}"
                        )
                    visit(parent_name)
            visiting.remove(link_name)
            visited.add(link_name)
            ordered_links.append(link_name)

        for link_name in sorted(all_link_names, key=_link_sort_key):
            visit(link_name)

        link_to_index = {link_name: idx for idx, link_name in enumerate(ordered_links)}
        num_links = len(ordered_links)

        link_parent_ids = [-1] * num_links
        joint_types = [0] * num_links
        joint_origins = torch.zeros((num_links, 3), device=device, dtype=dtype)
        joint_rpy_rot = torch.eye(3, device=device, dtype=dtype).unsqueeze(0).repeat(num_links, 1, 1)
        joint_axes = torch.zeros((num_links, 3), device=device, dtype=dtype)
        joint_limit_lower = torch.zeros((num_links,), device=device, dtype=dtype)
        joint_limit_upper = torch.zeros((num_links,), device=device, dtype=dtype)
        joint_has_limit = torch.zeros((num_links,), device=device, dtype=torch.bool)
        hinge_link_ids: list[int] = []
        slider_link_ids: list[int] = []

        joint_type_to_code = {"static": 0, "fixed": 0, "revolute": 1, "prismatic": 2}
        for link_idx, link_name in enumerate(ordered_links):
            if link_name not in self.joints:
                continue
            joint = self.joints[link_name]
            parent_name = str(joint.parent_link)
            if parent_name not in _ROOT_PARENT_LINKS:
                link_parent_ids[link_idx] = link_to_index[parent_name]
            if joint.joint_type not in joint_type_to_code:
                raise ValueError(f"Unsupported joint type '{joint.joint_type}' in asset {self.asset_id}")
            joint_type_code = joint_type_to_code[joint.joint_type]
            joint_types[link_idx] = joint_type_code
            joint_origins[link_idx] = torch.as_tensor(joint.joint_origin, device=device, dtype=dtype)
            joint_rpy_rot[link_idx] = torch.as_tensor(
                rpy_to_matrix_np(joint.joint_rpy),
                device=device,
                dtype=dtype,
            )
            joint_axes[link_idx] = torch.as_tensor(joint.axis_direction, device=device, dtype=dtype)
            if not bool(joint.no_limit) and abs(float(joint.limit_b) - float(joint.limit_a)) > 1e-8:
                joint_limit_lower[link_idx] = min(float(joint.limit_a), float(joint.limit_b))
                joint_limit_upper[link_idx] = max(float(joint.limit_a), float(joint.limit_b))
                joint_has_limit[link_idx] = True
            if joint_type_code == 1:
                hinge_link_ids.append(link_idx)
            elif joint_type_code == 2:
                slider_link_ids.append(link_idx)

        rest_vertices_list: list[np.ndarray] = []
        faces_list: list[np.ndarray] = []
        vertex_link_ids_list: list[np.ndarray] = []
        uvs_list: list[np.ndarray] = []
        face_material_ids_list: list[np.ndarray] = []
        materials: list[TensorizedArticulatedMaterial] = []
        vertex_offset = 0

        for primitive_idx, primitive in enumerate(self.primitives):
            link_idx = link_to_index[primitive.link_name]
            num_vertices = int(primitive.vertices.shape[0])
            num_faces = int(primitive.faces.shape[0])
            rest_vertices_list.append(np.asarray(primitive.vertices, dtype=np.float32))
            faces_list.append(np.asarray(primitive.faces, dtype=np.int32) + vertex_offset)
            vertex_link_ids_list.append(np.full((num_vertices,), link_idx, dtype=np.int64))
            if include_materials:
                uvs_list.append(np.asarray(primitive.uvs, dtype=np.float32))
                face_material_ids_list.append(np.full((num_faces,), primitive_idx, dtype=np.int64))
                texture_map = None
                if primitive.material.texture_image is not None:
                    texture_np = np.asarray(primitive.material.texture_image)
                    if texture_np.ndim == 2:
                        texture_np = np.stack([texture_np] * 3, axis=-1)
                    texture_map = torch.from_numpy(np.ascontiguousarray(texture_np)).to(device=device, dtype=dtype)
                    if float(texture_map.max()) > 1.0:
                        texture_map = texture_map / 255.0
                materials.append(
                    TensorizedArticulatedMaterial(
                        type=str(primitive.material.type),
                        base_color=torch.as_tensor(primitive.material.base_color, device=device, dtype=dtype),
                        texture_map=texture_map,
                        texture_path=primitive.material.texture_path,
                        cull_mode=str(primitive.material.cull_mode),
                    )
                )
            vertex_offset += num_vertices

        if not rest_vertices_list:
            raise RuntimeError(f"Asset {self.asset_id} has no renderable vertices to tensorize")

        rest_vertices = torch.from_numpy(np.concatenate(rest_vertices_list, axis=0)).to(device=device, dtype=dtype)
        faces = torch.from_numpy(np.concatenate(faces_list, axis=0)).to(device=device, dtype=torch.int32)
        vertex_link_ids = torch.from_numpy(np.concatenate(vertex_link_ids_list, axis=0)).to(device=device, dtype=torch.int64)

        uvs = None
        face_material_ids = None
        material_list = None
        if include_materials:
            uvs = torch.from_numpy(np.concatenate(uvs_list, axis=0)).to(device=device, dtype=dtype)
            face_material_ids = torch.from_numpy(np.concatenate(face_material_ids_list, axis=0)).to(device=device, dtype=torch.int64)
            material_list = materials

        return TensorizedArticulatedAsset(
            asset_dir=self.asset_dir,
            link_names=tuple(ordered_links),
            rest_vertices=rest_vertices,
            faces=faces,
            vertex_link_ids=vertex_link_ids,
            link_parent_ids=tuple(link_parent_ids),
            joint_types=tuple(joint_types),
            joint_origins=joint_origins,
            joint_rpy_rot=joint_rpy_rot,
            joint_axes=joint_axes,
            joint_limit_lower=joint_limit_lower,
            joint_limit_upper=joint_limit_upper,
            joint_has_limit=joint_has_limit,
            hinge_link_ids=torch.as_tensor(hinge_link_ids, device=device, dtype=torch.int64),
            slider_link_ids=torch.as_tensor(slider_link_ids, device=device, dtype=torch.int64),
            uvs=uvs,
            face_material_ids=face_material_ids,
            materials=material_list,
        )


__all__ = [
    "ArticulatedMaterial",
    "ArticulatedPrimitive",
    "ArticulatedJoint",
    "ArticulatedAsset",
    "TensorizedArticulatedMaterial",
    "TensorizedArticulatedAsset",
]
