from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import trimesh

from pipeline.object_assets.articulated_types import ArticulatedAsset
from pipeline.object_assets import load_visual_asset
from pipeline.renderers.primitives import MeshPrimitive, compose_articulated_primitives
from pipeline.utils.geom_utils import axis_angle_vector_to_matrix
from pipeline.utils.camera_utils import Camera, make_image_camera, make_orbit_camera
from pipeline.renderers.mesh import MeshRenderer, RenderOutput


@dataclass
class ArticulatedRenderConfig:
    """Default interactive render configuration for articulated assets."""

    image_size: tuple[int, int] = (512, 512)
    fov: float = 60.0
    background_color: tuple[float, float, float] = (1.0, 1.0, 1.0)
    camera_distance: float = 2.5
    camera_elev: float = 30.0
    camera_azim: float = 45.0
    enable_antialiasing: bool = True


@dataclass
class ArticulatedPart:
    """Bookkeeping entry for one articulated link used by optimization code."""

    link_name: str
    joint_name: str
    joint_type: str
    joint_id: int
    semantic_name: str
    joint_origin: torch.Tensor
    joint_direction: torch.Tensor
    limit_a: float
    limit_b: float
    no_limit: bool
    original_vertices: torch.Tensor
    vertices: torch.Tensor


def _legacy_joint_type(asset_joint_type: str) -> str:
    if asset_joint_type == "revolute":
        return "hinge"
    if asset_joint_type == "prismatic":
        return "slider"
    return "static"


def _link_id_from_name(link_name: str) -> int:
    try:
        return int(str(link_name).split("_")[-1])
    except Exception:
        return -1


class ArticulatedRenderer(nn.Module):
    """High-level articulated renderer built on top of `MeshRenderer`.

    This layer owns articulated state, FK, joint limits, and optimization-facing
    helpers. Actual triangle rasterization is delegated to the lower-level
    `MeshRenderer`.
    """

    def __init__(
        self,
        device: Optional[torch.device] = None,
        render_config: Optional[ArticulatedRenderConfig] = None,
    ) -> None:
        super().__init__()
        # Accept strings such as "cpu" or "cuda:0" so callers need not wrap them in torch.device.
        self.device = (
            torch.device(device)
            if device is not None
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.render_config = render_config or ArticulatedRenderConfig()

        self.asset: Optional[ArticulatedAsset] = None
        self.static_parts: List[ArticulatedPart] = []
        self.movable_parts: List[ArticulatedPart] = []
        self.original_vertices_cache: Dict[str, torch.Tensor] = {}
        self.joint_names: List[dict] = []
        self.disabled_joints: set[int] = set()
        self.data_loader = None

        self.global_translation = nn.Parameter(torch.zeros(3, device=self.device, dtype=torch.float32))
        self.global_rotation_axis_angle = nn.Parameter(torch.zeros(3, device=self.device, dtype=torch.float32))
        self.global_scale = nn.Parameter(torch.ones(1, device=self.device, dtype=torch.float32))
        self.joint_angles: Optional[nn.Parameter] = None
        self.joint_distances: Optional[nn.Parameter] = None
        self.time_model = None

        self.h, self.w = self.render_config.image_size
        self.fov = float(self.render_config.fov)
        self._renderer = None
        if self.device.type == "cuda":
            self._renderer = MeshRenderer(
                device=self.device,
                background_color=tuple(self.render_config.background_color),
                enable_antialiasing=bool(self.render_config.enable_antialiasing),
            )

    def _setup_optimization_params(self) -> None:
        hinge_count = sum(1 for part in self.movable_parts if part.joint_type == "hinge")
        slider_count = sum(1 for part in self.movable_parts if part.joint_type == "slider")
        self.joint_angles = (
            nn.Parameter(torch.zeros(hinge_count, device=self.device, dtype=torch.float32))
            if hinge_count > 0
            else None
        )
        self.joint_distances = (
            nn.Parameter(torch.zeros(slider_count, device=self.device, dtype=torch.float32))
            if slider_count > 0
            else None
        )

    def _build_joint_names(self) -> None:
        self.joint_names = [
            {
                "index": index,
                "name": part.joint_name,
                "type": part.joint_type,
                "joint_id": part.joint_id,
            }
            for index, part in enumerate(self.movable_parts)
        ]

    def set_asset(self, asset: ArticulatedAsset) -> None:
        """Load one articulated asset and rebuild optimization state for it."""

        self.asset = asset
        self.static_parts = []
        self.movable_parts = []
        self.original_vertices_cache = {}
        self.disabled_joints.clear()
        self.global_translation.data.zero_()
        self.global_rotation_axis_angle.data.zero_()
        self.global_scale.data.fill_(1.0)

        link_to_vertices: Dict[str, list[np.ndarray]] = {}
        for primitive in self.asset.primitives:
            link_to_vertices.setdefault(primitive.link_name, []).append(primitive.vertices)

        static_idx = 0
        movable_idx = 0
        for link_name, joint in sorted(self.asset.joints.items(), key=lambda item: _link_id_from_name(item[0])):
            verts_list = link_to_vertices[link_name] if link_name in link_to_vertices else []
            verts_np = np.concatenate(verts_list, axis=0) if verts_list else np.zeros((0, 3), dtype=np.float32)
            verts_t = torch.as_tensor(verts_np, device=self.device, dtype=torch.float32)
            part = ArticulatedPart(
                link_name=link_name,
                joint_name=str(joint.joint_name),
                joint_type=_legacy_joint_type(joint.joint_type),
                joint_id=_link_id_from_name(link_name),
                semantic_name=str(joint.semantic_name),
                joint_origin=torch.as_tensor(joint.axis_origin, device=self.device, dtype=torch.float32),
                joint_direction=torch.as_tensor(joint.axis_direction, device=self.device, dtype=torch.float32),
                limit_a=float(joint.limit_a),
                limit_b=float(joint.limit_b),
                no_limit=bool(joint.no_limit),
                original_vertices=verts_t.clone(),
                vertices=verts_t.clone(),
            )
            if part.joint_type == "static":
                self.static_parts.append(part)
                self.original_vertices_cache[f"static_{static_idx}"] = verts_t.clone()
                static_idx += 1
            else:
                self.movable_parts.append(part)
                self.original_vertices_cache[f"movable_{movable_idx}"] = verts_t.clone()
                movable_idx += 1

        self._setup_optimization_params()
        self._build_joint_names()

    def load_data(self, data_dir: str) -> None:
        self.set_asset(load_visual_asset(data_dir))

    def get_joint_info(self) -> list[dict]:
        return [
            {
                "index": index,
                "joint_type": part.joint_type,
                "joint_name": part.joint_name,
                "joint_id": part.joint_id,
                "origin": part.joint_origin.detach().cpu().numpy().tolist(),
                "direction": part.joint_direction.detach().cpu().numpy().tolist(),
                "limit_a": float(part.limit_a),
                "limit_b": float(part.limit_b),
                "no_limit": bool(part.no_limit),
                "semantic_name": part.semantic_name,
            }
            for index, part in enumerate(self.movable_parts)
        ]

    def disable_joint(self, identifier) -> None:
        if isinstance(identifier, list):
            for item in identifier:
                self.disable_joint(item)
            return
        if isinstance(identifier, int):
            if 0 <= identifier < len(self.movable_parts):
                self.disabled_joints.add(identifier)
            return
        if isinstance(identifier, str):
            for info in self.joint_names:
                if identifier.lower() in info["name"].lower() or info["name"].lower() == identifier.lower():
                    self.disabled_joints.add(info["index"])

    def enable_joint(self, identifier) -> None:
        if isinstance(identifier, list):
            for item in identifier:
                self.enable_joint(item)
            return
        if isinstance(identifier, int):
            self.disabled_joints.discard(identifier)
            return
        if isinstance(identifier, str):
            for info in self.joint_names:
                if identifier.lower() in info["name"].lower() or info["name"].lower() == identifier.lower():
                    self.disabled_joints.discard(info["index"])

    def disable_all_joints(self) -> None:
        self.disabled_joints = set(range(len(self.movable_parts)))

    def enable_all_joints(self) -> None:
        self.disabled_joints.clear()

    @staticmethod
    def _joint_limit_bounds(part) -> Optional[tuple[float, float]]:
        if getattr(part, "no_limit", True):
            return None
        limit_a = float(getattr(part, "limit_a", 0.0))
        limit_b = float(getattr(part, "limit_b", 0.0))
        lo, hi = (limit_a, limit_b) if limit_a <= limit_b else (limit_b, limit_a)
        if part.joint_type == "hinge" and (abs(lo) > 2.0 * np.pi or abs(hi) > 2.0 * np.pi):
            lo = np.deg2rad(lo)
            hi = np.deg2rad(hi)
        if abs(hi - lo) < 1e-8:
            return None
        return lo, hi

    def _clamp_physical_joint_state(self, physical_state, part):
        bounds = self._joint_limit_bounds(part)
        if bounds is None:
            return physical_state
        lo, hi = bounds
        if isinstance(physical_state, torch.Tensor):
            lo_t = torch.tensor(lo, device=self.device, dtype=physical_state.dtype)
            hi_t = torch.tensor(hi, device=self.device, dtype=physical_state.dtype)
            return physical_state.clamp(min=lo_t, max=hi_t)
        return float(np.clip(float(physical_state), lo, hi))

    def _set_joint_parameter_physical(self, joint_tensor, joint_idx: int, physical_state, part) -> None:
        joint_tensor.data[joint_idx] = torch.tensor(
            self._clamp_physical_joint_state(physical_state, part),
            device=self.device,
            dtype=joint_tensor.dtype,
        )

    def clamp_joint_params_(self) -> None:
        hinge_idx = 0
        slider_idx = 0
        for part in self.movable_parts:
            if part.joint_type == "hinge" and self.joint_angles is not None:
                self.joint_angles.data[hinge_idx] = self._clamp_physical_joint_state(self.joint_angles.data[hinge_idx], part)
                hinge_idx += 1
            elif part.joint_type == "slider" and self.joint_distances is not None:
                self.joint_distances.data[slider_idx] = self._clamp_physical_joint_state(self.joint_distances.data[slider_idx], part)
                slider_idx += 1

    def set_hinge_angle_physical(self, hinge_joint_idx: int, angle_rad: float) -> None:
        if self.joint_angles is None:
            return
        hinge_idx = 0
        target_part = None
        for part in self.movable_parts:
            if part.joint_type == "hinge":
                if hinge_idx == hinge_joint_idx:
                    target_part = part
                    break
                hinge_idx += 1
        if target_part is not None:
            self._set_joint_parameter_physical(self.joint_angles, hinge_joint_idx, angle_rad, target_part)

    def get_physical_joint_values_torch(self):
        hinge_vals = []
        slider_vals = []
        hinge_idx = 0
        slider_idx = 0
        for index, part in enumerate(self.movable_parts):
            if index in self.disabled_joints:
                if part.joint_type == "hinge":
                    hinge_idx += 1
                elif part.joint_type == "slider":
                    slider_idx += 1
                continue
            if part.joint_type == "hinge" and self.joint_angles is not None:
                hinge_vals.append(self._clamp_physical_joint_state(self.joint_angles[hinge_idx], part))
                hinge_idx += 1
            elif part.joint_type == "slider" and self.joint_distances is not None:
                slider_vals.append(self._clamp_physical_joint_state(self.joint_distances[slider_idx], part))
                slider_idx += 1
        hinge_t = torch.stack(hinge_vals) if hinge_vals else None
        slider_t = torch.stack(slider_vals) if slider_vals else None
        return hinge_t, slider_t

    def _current_joint_state_map(self) -> Dict[str, object]:
        state_map: Dict[str, object] = {}
        hinge_idx = 0
        slider_idx = 0
        for index, part in enumerate(self.movable_parts):
            if index in self.disabled_joints:
                if part.joint_type == "hinge":
                    hinge_idx += 1
                elif part.joint_type == "slider":
                    slider_idx += 1
                continue
            if part.joint_type == "hinge" and self.joint_angles is not None:
                state_map[part.link_name] = self._clamp_physical_joint_state(self.joint_angles[hinge_idx], part)
                hinge_idx += 1
            elif part.joint_type == "slider" and self.joint_distances is not None:
                state_map[part.link_name] = self._clamp_physical_joint_state(self.joint_distances[slider_idx], part)
                slider_idx += 1
        return state_map

    def compose_primitives(
        self,
        *,
        joint_states: Optional[Dict[str, object]] = None,
        scale=1.0,
        rotation: Optional[torch.Tensor] = None,
        translation: Optional[torch.Tensor] = None,
    ) -> list[MeshPrimitive]:
        """Compose articulated geometry for an explicit pose outside optimizer state."""

        if self.asset is None:
            raise RuntimeError("Call set_asset() or load_data() before compose_primitives()")
        return compose_articulated_primitives(
            self.asset,
            joint_states=joint_states,
            scale=scale,
            rotation=rotation,
            translation=translation,
            device=self.device,
        )

    def _compose_current_primitives(
        self,
        *,
        apply_global_transform: bool = True,
        apply_global_scale: bool = False,
        extra_rotation: Optional[torch.Tensor] = None,
        extra_translation: Optional[torch.Tensor] = None,
    ) -> list[MeshPrimitive]:
        """Compose primitives from the renderer's current optimization state."""

        assert self.asset is not None, "Call set_asset() or load_data() first"
        scale = self.global_scale
        rotation = None
        translation = None
        if apply_global_transform:
            rotation = axis_angle_vector_to_matrix(self.global_rotation_axis_angle)
            translation = self.global_translation
        elif not apply_global_scale:
            scale = 1.0

        if extra_rotation is not None:
            extra_rotation = extra_rotation.to(device=self.device, dtype=torch.float32).reshape(3, 3)
            rotation = extra_rotation if rotation is None else extra_rotation @ rotation
        if extra_translation is not None:
            extra_translation = extra_translation.to(device=self.device, dtype=torch.float32).reshape(3)
            if translation is None:
                translation = extra_translation
            elif extra_rotation is not None:
                translation = extra_rotation @ translation + extra_translation
            else:
                translation = translation + extra_translation

        primitives = compose_articulated_primitives(
            self.asset,
            joint_states=self._current_joint_state_map(),
            scale=scale,
            rotation=rotation,
            translation=translation,
            device=self.device,
        )
        self._sync_part_vertices(primitives)
        return primitives

    def _sync_part_vertices(self, primitives: Sequence[MeshPrimitive]) -> None:
        by_link: Dict[str, list[torch.Tensor]] = {}
        for primitive in primitives:
            by_link.setdefault(primitive.link_name, []).append(primitive.vertices)
        for part in self.static_parts + self.movable_parts:
            part_vertices = by_link[part.link_name] if part.link_name in by_link else []
            part.vertices = torch.cat(part_vertices, dim=0) if part_vertices else torch.empty((0, 3), device=self.device, dtype=torch.float32)

    def get_combined_geometry(self, include_colors: bool = False):
        primitives = self._compose_current_primitives(apply_global_transform=True)
        if not primitives:
            return (None, None, None) if include_colors else (None, None)
        all_vertices = []
        all_faces = []
        all_colors = []
        vertex_offset = 0
        for primitive in primitives:
            verts = primitive.vertices.detach().cpu().numpy()
            faces = primitive.faces.detach().cpu().numpy() + vertex_offset
            all_vertices.append(verts)
            all_faces.append(faces)
            if include_colors:
                base_color = primitive.material.base_color[:3].detach().cpu().numpy()
                all_colors.append(np.tile(base_color, (verts.shape[0], 1)))
            vertex_offset += verts.shape[0]
        vertices = np.concatenate(all_vertices, axis=0)
        faces = np.concatenate(all_faces, axis=0)
        if include_colors:
            return vertices, faces, np.concatenate(all_colors, axis=0)
        return vertices, faces

    def get_deformed_geometry(self, include_colors: bool = False, apply_global_scale: bool = True):
        primitives = self._compose_current_primitives(
            apply_global_transform=False,
            apply_global_scale=apply_global_scale,
        )
        if not primitives:
            return (None, None, None) if include_colors else (None, None)
        all_vertices = []
        all_faces = []
        all_colors = []
        vertex_offset = 0
        for primitive in primitives:
            verts = primitive.vertices.detach().cpu().numpy()
            faces = primitive.faces.detach().cpu().numpy() + vertex_offset
            all_vertices.append(verts)
            all_faces.append(faces)
            if include_colors:
                base_color = primitive.material.base_color[:3].detach().cpu().numpy()
                all_colors.append(np.tile(base_color, (verts.shape[0], 1)))
            vertex_offset += verts.shape[0]
        vertices = np.concatenate(all_vertices, axis=0)
        faces = np.concatenate(all_faces, axis=0)
        if include_colors:
            return vertices, faces, np.concatenate(all_colors, axis=0)
        return vertices, faces

    def get_combined_mesh(self):
        verts, faces = self.get_combined_geometry(include_colors=False)
        if verts is None:
            return None
        return trimesh.Trimesh(vertices=verts, faces=faces, process=False, maintain_order=True)

    def forward(self):
        primitives = self._compose_current_primitives(apply_global_transform=True, apply_global_scale=False)
        if not primitives:
            return None
        all_vertices = []
        all_faces = []
        vertex_offset = 0
        for primitive in primitives:
            verts = primitive.vertices.detach().cpu().numpy()
            faces = primitive.faces.detach().cpu().numpy() + vertex_offset
            all_vertices.append(verts)
            all_faces.append(faces)
            vertex_offset += verts.shape[0]
        return trimesh.Trimesh(
            vertices=np.concatenate(all_vertices, axis=0),
            faces=np.concatenate(all_faces, axis=0),
            process=False,
            maintain_order=True,
        )

    def render_outputs(
        self,
        camera: Camera,
        *,
        apply_global_transform: bool = True,
        background_color: Optional[tuple[float, float, float]] = None,
    ) -> RenderOutput:
        """Render the current articulated state under a world-space `Camera`.

        FK and object/global transforms are baked into the primitives here; the
        camera view transform is applied exactly once by `MeshRenderer`.
        """

        if self._renderer is None:
            raise RuntimeError("ArticulatedRenderer.render_outputs requires CUDA")
        primitives = self._compose_current_primitives(
            apply_global_transform=apply_global_transform,
            apply_global_scale=False,
        )
        return self._renderer.render(
            primitives=primitives,
            camera=camera,
            background_color=background_color,
        )

    def render_camera_space(
        self,
        *,
        camera_intrinsics: np.ndarray,
        width: int,
        height: int,
        joint_states: Optional[Dict[str, object]] = None,
        scale=1.0,
        rotation: Optional[torch.Tensor] = None,
        translation: Optional[torch.Tensor] = None,
        background_color: Optional[tuple[float, float, float]] = None,
    ) -> RenderOutput:
        """Render an explicit articulated pose already expressed in camera space.

        This is the clean entry point for canonical articulated visualizations:
        the articulated layer handles FK, while the low-level mesh renderer only
        sees flattened mesh primitives.
        """

        if self._renderer is None:
            raise RuntimeError("ArticulatedRenderer.render_camera_space requires CUDA")
        primitives = self.compose_primitives(
            joint_states=joint_states,
            scale=scale,
            rotation=rotation,
            translation=translation,
        )
        camera = make_image_camera(
            camera_intrinsics=camera_intrinsics,
            width=width,
            height=height,
        )
        return self._renderer.render(
            primitives=primitives,
            camera=camera,
            background_color=background_color,
        )

    def render(
        self,
        *,
        camera: Optional[Camera] = None,
        apply_global_transform: bool = True,
        elev: Optional[float] = None,
        azim: Optional[float] = None,
        distance: Optional[float] = None,
        background_color: Optional[tuple[float, float, float]] = None,
    ) -> RenderOutput:
        """Render the current articulated state from an orbit camera or provided camera."""

        if self._renderer is None:
            raise RuntimeError("ArticulatedRenderer.render requires CUDA")
        if camera is None:
            camera = make_orbit_camera(
                width=self.w,
                height=self.h,
                fov_deg=self.fov,
                elev=self.render_config.camera_elev if elev is None else elev,
                azim=self.render_config.camera_azim if azim is None else azim,
                distance=self.render_config.camera_distance if distance is None else distance,
            )
        return self.render_outputs(
            camera,
            apply_global_transform=apply_global_transform,
            background_color=background_color if background_color is not None else tuple(self.render_config.background_color),
        )

    def get_optimization_parameters(
        self,
        *,
        include_global: bool = True,
        include_joints: bool = True,
        include_time_model: bool = True,
        lr_global: float = 1e-3,
        lr_joints: float = 1e-3,
        lr_time_model: float = 1e-4,
        include_scale: bool = True,
    ) -> list[dict]:
        params = []
        if include_global:
            params.append({"params": [self.global_translation], "name": "global_translation", "lr": lr_global})
            params.append({"params": [self.global_rotation_axis_angle], "name": "global_rotation", "lr": lr_global})
            if include_scale:
                params.append({"params": [self.global_scale], "name": "global_scale", "lr": lr_global})
        if include_joints:
            if self.joint_angles is not None:
                params.append({"params": [self.joint_angles], "name": "joint_angles", "lr": lr_joints})
            if self.joint_distances is not None:
                params.append({"params": [self.joint_distances], "name": "joint_distances", "lr": lr_joints})
        if include_time_model and self.time_model is not None:
            params.append({"params": self.time_model.parameters(), "name": "time_model", "lr": lr_time_model})
        return params

    def get_current_state(self) -> dict:
        state = {
            "global_translation": self.global_translation.detach().cpu().numpy().tolist(),
            "global_rotation_axis_angle": self.global_rotation_axis_angle.detach().cpu().numpy().tolist(),
            "global_scale": self.global_scale.detach().cpu().numpy().tolist(),
            "disabled_joints": list(self.disabled_joints),
        }
        if self.joint_angles is not None:
            state["joint_angles"] = self.joint_angles.detach().cpu().numpy().tolist()
        if self.joint_distances is not None:
            state["joint_distances"] = self.joint_distances.detach().cpu().numpy().tolist()
        hinge_phys, slider_phys = self.get_physical_joint_values_torch()
        if hinge_phys is not None:
            state["joint_angles_physical"] = hinge_phys.detach().cpu().numpy().tolist()
        if slider_phys is not None:
            state["joint_distances_physical"] = slider_phys.detach().cpu().numpy().tolist()
        return state

    def load_state(self, state: dict) -> None:
        if "global_translation" in state:
            self.global_translation.data = torch.as_tensor(state["global_translation"], device=self.device, dtype=self.global_translation.dtype)
        if "global_rotation_axis_angle" in state:
            self.global_rotation_axis_angle.data = torch.as_tensor(state["global_rotation_axis_angle"], device=self.device, dtype=self.global_rotation_axis_angle.dtype)
        if "global_scale" in state:
            self.global_scale.data = torch.as_tensor(state["global_scale"], device=self.device, dtype=self.global_scale.dtype)
        if self.joint_angles is not None:
            if "joint_angles_physical" in state:
                self.joint_angles.data = torch.as_tensor(state["joint_angles_physical"], device=self.device, dtype=self.joint_angles.dtype)
            elif "joint_angles" in state:
                self.joint_angles.data = torch.as_tensor(state["joint_angles"], device=self.device, dtype=self.joint_angles.dtype)
        if self.joint_distances is not None:
            if "joint_distances_physical" in state:
                self.joint_distances.data = torch.as_tensor(state["joint_distances_physical"], device=self.device, dtype=self.joint_distances.dtype)
            elif "joint_distances" in state:
                self.joint_distances.data = torch.as_tensor(state["joint_distances"], device=self.device, dtype=self.joint_distances.dtype)
        self.clamp_joint_params_()
        if "disabled_joints" in state:
            self.disabled_joints = set(state["disabled_joints"])
