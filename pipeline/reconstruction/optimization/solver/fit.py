"""Articulated-object FK, camera/world transforms, and loss entry points.

Object state is stored in world coordinates. Rendering, 2D tracking, contact, and
penetration losses use camera-frame vertices after applying ``T_w2c``.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F
from omegaconf import DictConfig
from pytorch3d.transforms import axis_angle_to_matrix

from pipeline.reconstruction.optimization.solver.state import HumanState, ObjectState
from pipeline.utils.camera_utils import Camera

FrameBatch = dict[str, object]

_SMPLX_ARM_BODY_JOINT_IDS = (13, 14, 16, 17, 18, 19, 20, 21)


def _tensor_or_none(value, *, device: torch.device, dtype: torch.dtype):
    """Move optional numpy/torch inputs into the solver device and dtype."""
    if value is None:
        return None
    return torch.as_tensor(value, dtype=dtype, device=device)


class ArticulatedSolver:
    """Optimize articulated object state with 2D, depth, contact, and mask supervision."""

    def __init__(
        self,
        *,
        cfg: DictConfig,
        paths: dict,
        sequence: dict,
        smplx_assets: dict,
        object_ctx: dict,
        contact_surface_sampler: tuple[torch.Tensor, torch.Tensor] | None,
        part_mask_cfg,
        active_joints,
        grasp_assets: dict[str, object] | None,
    ):
        """Store mesh assets, camera transforms, and support-plane conventions."""
        self.device = paths["device"]
        self.optimization_cfg: DictConfig = cfg.optimization
        self.mask_center_normalize = float(sequence["mask_center_normalize"])
        self.joint_infos = object_ctx["joint_infos"]
        self.joint_limits = object_ctx["joint_limits"]
        self.tensor_asset = object_ctx["tensor_asset"]
        self.renderer = object_ctx["renderer"]
        self.object_faces = self.tensor_asset.faces.to(device=self.device, dtype=torch.long)
        rest_vertices = self.tensor_asset.rest_vertices.to(device=self.device, dtype=torch.float32)
        rest_triangles = rest_vertices.index_select(0, self.object_faces.reshape(-1)).reshape(-1, 3, 3)
        double_area = torch.linalg.norm(
            torch.cross(
                rest_triangles[:, 1] - rest_triangles[:, 0],
                rest_triangles[:, 2] - rest_triangles[:, 0],
                dim=1,
            ),
            dim=1,
        )
        bbox_diagonal = torch.linalg.norm(
            rest_vertices.max(dim=0).values - rest_vertices.min(dim=0).values
        )
        min_double_area = torch.clamp(bbox_diagonal.square() * 1.0e-8, min=1.0e-12)
        valid_penetration_faces = torch.isfinite(double_area) & (double_area > min_double_area)
        self.penetration_faces = self.object_faces[valid_penetration_faces]
        if int(self.penetration_faces.shape[0]) == 0:
            raise RuntimeError("Object mesh has no non-degenerate faces for penetration SDF")
        removed_penetration_faces = int((~valid_penetration_faces).sum().item())
        if removed_penetration_faces > 0:
            print(
                "[Optimization] Penetration SDF excluded "
                f"{removed_penetration_faces}/{int(self.object_faces.shape[0])} degenerate faces"
            )
        self.part_mask_faces = self._build_part_mask_faces(part_mask_cfg, active_joints)

        if object_ctx["object_front_dir"] is None:
            raise RuntimeError("object_ctx.object_front_dir must be provided")
        if object_ctx["object_up_dir"] is None:
            raise RuntimeError("object_ctx.object_up_dir must be provided")

        # Canonical object directions are in rest-object coordinates before global rotation.
        self.object_front_dir = torch.as_tensor(
            object_ctx["object_front_dir"],
            dtype=torch.float32,
            device=self.device,
        )
        self.object_up_dir = torch.as_tensor(
            object_ctx["object_up_dir"],
            dtype=torch.float32,
            device=self.device,
        )

        self.contact_surface_face_vidx = None
        self.contact_surface_barycentric = None
        if contact_surface_sampler is not None:
            face_vidx, barycentric = contact_surface_sampler
            self.contact_surface_face_vidx = torch.as_tensor(
                face_vidx,
                device=self.device,
                dtype=torch.long,
            ).reshape(-1, 3)
            self.contact_surface_barycentric = torch.as_tensor(
                barycentric,
                device=self.device,
                dtype=torch.float32,
            ).reshape(-1, 3)

        self.smplx_model = smplx_assets["model"]
        if self.smplx_model.v_template.device != self.device:
            raise RuntimeError(
                "Shared SMPL-X model device does not match solver device: "
                f"{self.smplx_model.v_template.device} != {self.device}"
            )
        self.human_arm_body_pose_mask = self._build_human_arm_body_pose_mask()

        self.support_vertex_indices = None
        if (
            object_ctx["support_vertex_indices"] is not None
            and torch.as_tensor(object_ctx["support_vertex_indices"]).numel() > 0
        ):
            # Support vertices are the object points expected to lie on the world floor plane.
            self.support_vertex_indices = _tensor_or_none(
                object_ctx["support_vertex_indices"],
                device=self.device,
                dtype=torch.long,
            ).reshape(-1)

        self.support_link_ids = None
        if self.support_vertex_indices is not None and self.support_vertex_indices.numel() > 0:
            self.support_link_ids = torch.unique(
                self.tensor_asset.vertex_link_ids.index_select(0, self.support_vertex_indices)
            ).to(device=self.device, dtype=torch.long)

        self.support_plane_normal = None
        if sequence["world"]["support_plane_normal"] is not None:
            # World support plane uses n.dot(x) = offset, with n in world coordinates.
            normal = _tensor_or_none(
                sequence["world"]["support_plane_normal"],
                device=self.device,
                dtype=torch.float32,
            ).reshape(3)
            self.support_plane_normal = F.normalize(normal, dim=0)

        self.world_to_camera_transform = torch.eye(4, dtype=torch.float32, device=self.device)
        if sequence["camera"]["T_w2c"] is not None:
            # T_w2c maps reconstruction world points into the image camera frame.
            self.world_to_camera_transform = _tensor_or_none(
                sequence["camera"]["T_w2c"],
                device=self.device,
                dtype=torch.float32,
            ).reshape(4, 4)
        self.support_plane_offset = None
        if sequence["world"]["support_plane_offset"] is not None:
            self.support_plane_offset = float(sequence["world"]["support_plane_offset"])

        self.object_pose_cfg = self.optimization_cfg.object_pose
        self.hoifhli_grasp_assets = grasp_assets
        self.penetration_cfg = self.optimization_cfg.penetration
        if int(self.penetration_cfg.batch_frames) <= 0:
            raise RuntimeError("optimization.penetration.batch_frames must be positive")
        if int(self.penetration_cfg.max_points) <= 0:
            raise RuntimeError("optimization.penetration.max_points must be positive")
        if float(self.penetration_cfg.barrier_margin_cm) < 0.0:
            raise RuntimeError("optimization.penetration.barrier_margin_cm must be non-negative")
        self.penetration_mode = str(self.penetration_cfg.mode).strip()
        if self.penetration_mode not in {"bbox", "kaolin"}:
            raise ValueError(
                "optimization.penetration.mode must be 'bbox' or 'kaolin', "
                f"got {self.penetration_mode!r}"
            )
        self.penetration_points_mode = str(self.penetration_cfg.points_mode).strip()
        if self.penetration_points_mode not in {"hand", "full_body", "near_object"}:
            raise ValueError(
                "optimization.penetration.points_mode must be 'hand', 'full_body', or 'near_object', "
                f"got {self.penetration_points_mode!r}"
            )

        floor_supported = sequence["world"]["floor_supported"]
        if floor_supported is None:
            if str(self.object_pose_cfg.rotation.mode) != "fixed" or str(self.object_pose_cfg.translation.mode) != "fixed":
                raise RuntimeError("An unknown object floor support requires a fixed object pose")
            floor_supported = False
        if type(floor_supported) is not bool:
            raise RuntimeError("world.floor_supported must be a boolean")
        self.object_floor_supported = floor_supported
        has_support_plane = bool(sequence["world"]["support"]["enabled"])
        use_floor_support_plane = has_support_plane and self.object_floor_supported
        rotation_mode = self.object_pose_cfg.rotation.mode
        translation_mode = self.object_pose_cfg.translation.mode
        if rotation_mode not in {"fixed", "yaw_only", "full_so3"}:
            raise RuntimeError(
                "optimization.object_pose.rotation.mode must be 'fixed', 'yaw_only', or 'full_so3', "
                f"got: {self.object_pose_cfg.rotation.mode!r}"
            )
        if translation_mode not in {"fixed", "full_xyz", "ground_support"}:
            raise RuntimeError(
                "optimization.object_pose.translation.mode must be 'fixed', 'full_xyz', or 'ground_support', "
                f"got: {self.object_pose_cfg.translation.mode!r}"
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
        self.use_support_plane_translation = (
            translation_mode == "ground_support"
            and use_floor_support_plane
        )
        self.floor_yaw_only = rotation_mode == "yaw_only"
        if self.floor_yaw_only and self.support_plane_normal is None:
            raise RuntimeError("rotation.mode='yaw_only' requires world.support plane normal")

        self.rotation_axis = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float32, device=self.device)
        if self.floor_yaw_only:
            self.rotation_axis = self.support_plane_normal
        self.rotation_basis = self._plane_basis_from_normal(self.rotation_axis)
        self._build_link_rest_bounds()

    def _build_human_arm_body_pose_mask(self) -> torch.Tensor:
        """Return a 63D mask that only allows SMPL-X arm/wrist body-pose deltas."""

        mask = torch.zeros((63,), dtype=torch.float32, device=self.device)
        for joint_id in _SMPLX_ARM_BODY_JOINT_IDS:
            start = (int(joint_id) - 1) * 3
            if start < 0 or start + 3 > int(mask.numel()):
                raise RuntimeError(f"Invalid SMPL-X body-pose joint id for arm mask: {joint_id}")
            mask[start:start + 3] = 1.0
        return mask

    def _build_link_rest_bounds(self) -> None:
        """Precompute rest-pose per-link AABBs used by the fast bbox penetration loss."""
        num_links = len(self.tensor_asset.link_parent_ids)
        self.link_has_geometry = torch.zeros((num_links,), dtype=torch.bool, device=self.device)
        self.link_bbox_min_rest = torch.zeros((num_links, 3), dtype=torch.float32, device=self.device)
        self.link_bbox_max_rest = torch.zeros_like(self.link_bbox_min_rest)
        for link_idx in range(num_links):
            link_mask = self.tensor_asset.vertex_link_ids == link_idx
            if bool(link_mask.any().item()):
                rest_link_verts = self.tensor_asset.rest_vertices[link_mask]
                self.link_has_geometry[link_idx] = True
                self.link_bbox_min_rest[link_idx] = rest_link_verts.min(dim=0).values
                self.link_bbox_max_rest[link_idx] = rest_link_verts.max(dim=0).values

    def _build_part_mask_faces(self, part_mask_cfg, active_joints: object) -> Optional[torch.Tensor]:
        """Return mesh faces for the configured movable part-mask supervision target."""
        if part_mask_cfg is None:
            return None

        selection = str(part_mask_cfg.link_selection).strip().lower()
        if selection == "active_joints":
            if active_joints is None:
                raise RuntimeError("part_mask.link_selection='active_joints' requires optimization.use_active_joints=true")
            if not isinstance(active_joints, dict):
                raise RuntimeError("active_joints must be a dict when part-mask supervision is enabled")
            link_ids = torch.as_tensor(
                active_joints["active_link_ids"], dtype=torch.long, device=self.device
            ).reshape(-1)
        elif selection == "all_movable":
            link_ids = torch.cat(
                [
                    self.tensor_asset.hinge_link_ids.to(device=self.device, dtype=torch.long).reshape(-1),
                    self.tensor_asset.slider_link_ids.to(device=self.device, dtype=torch.long).reshape(-1),
                ],
                dim=0,
            )
        elif selection == "link_names":
            requested_names = [str(name) for name in part_mask_cfg.link_names]
            if not requested_names:
                raise RuntimeError("part_mask.link_selection='link_names' requires non-empty part_mask.link_names")
            link_name_to_id = {
                str(link_name): int(link_idx)
                for link_idx, link_name in enumerate(self.tensor_asset.link_names)
            }
            missing_names = [name for name in requested_names if name not in link_name_to_id]
            if missing_names:
                raise RuntimeError(
                    f"Unknown part_mask.link_names {missing_names}; available={list(link_name_to_id.keys())}"
                )
            link_ids = torch.as_tensor(
                [link_name_to_id[name] for name in requested_names],
                dtype=torch.long,
                device=self.device,
            )
        else:
            raise RuntimeError(
                "stage loss.part_mask.link_selection must be "
                "'active_joints', 'all_movable', or 'link_names'; "
                f"got {part_mask_cfg.link_selection!r}"
            )
        link_ids = torch.unique(link_ids)
        if int(link_ids.numel()) == 0:
            raise RuntimeError("Part-mask supervision resolved zero active link ids")

        vertex_link_ids = self.tensor_asset.vertex_link_ids.to(device=self.device, dtype=torch.long)
        face_link_ids = vertex_link_ids.index_select(0, self.object_faces.reshape(-1)).reshape(self.object_faces.shape[0], 3)
        keep_face = (face_link_ids.unsqueeze(-1) == link_ids.reshape(1, 1, -1)).any(dim=-1).all(dim=1)
        part_faces = self.object_faces[keep_face]
        if int(part_faces.numel()) == 0:
            raise RuntimeError(f"Part-mask supervision resolved zero mesh faces for link ids {link_ids.tolist()}")
        print(
            "[Optimization] Part-mask target links: "
            f"ids={link_ids.detach().cpu().tolist()}, faces={int(part_faces.shape[0])}"
        )
        return part_faces

    def _zero(self) -> torch.Tensor:
        """Return a scalar zero loss on the solver device."""
        return torch.zeros((), dtype=torch.float32, device=self.device)

    def _broadcast_state_tensor(
        self,
        value: torch.Tensor,
        *,
        batch_size: int,
        width: int,
        name: str,
    ) -> torch.Tensor:
        """Broadcast state tensors from (D,), (1,D), or (B,D) to batch-major (B,D)."""
        tensor = value.to(device=self.device, dtype=torch.float32)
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

    def _plane_basis_from_normal(self, normal: torch.Tensor) -> torch.Tensor:
        """Build a right-handed floor basis whose z-axis is the support-plane normal."""
        normal = F.normalize(normal.reshape(3), dim=0, eps=1e-8)
        ref = torch.tensor([0.0, 0.0, 1.0], dtype=normal.dtype, device=normal.device)
        if float(torch.abs(torch.dot(normal, ref)).item()) > 0.99:
            ref = torch.tensor([1.0, 0.0, 0.0], dtype=normal.dtype, device=normal.device)
        tangent_x = F.normalize(torch.cross(ref, normal, dim=0), dim=0, eps=1e-8)
        tangent_y = F.normalize(torch.cross(normal, tangent_x, dim=0), dim=0, eps=1e-8)
        return torch.stack([tangent_x, tangent_y, normal], dim=1)

    def _rotation_axis_angle_from_internal(self, rotation: torch.Tensor) -> torch.Tensor:
        """Convert solver rotation parameters to world axis-angle rotation vectors."""
        rot = rotation.to(device=self.device, dtype=torch.float32)
        if not self.floor_yaw_only:
            return rot
        if rot.ndim == 0:
            return self.rotation_axis * rot.reshape(())
        if rot.ndim == 1:
            if rot.shape[0] == 3:
                return rot
            if rot.shape[0] == 1:
                return (rot.reshape(1, 1) * self.rotation_axis.reshape(1, 3))[0]
            raise ValueError(f"Unsupported yaw-only rotation shape: {tuple(rot.shape)}")
        if rot.ndim == 2:
            if rot.shape[1] == 3:
                return rot
            if rot.shape[1] == 1:
                return rot * self.rotation_axis.reshape(1, 3)
        raise ValueError(f"Unsupported yaw-only rotation shape: {tuple(rot.shape)}")

    def _rotation_internal_from_axis_angle(self, rotation: torch.Tensor) -> torch.Tensor:
        """Convert world axis-angle rotations into the solver's full-SO(3) or floor-yaw state."""
        rot = rotation.to(device=self.device, dtype=torch.float32)
        if not self.floor_yaw_only:
            return rot
        if rot.ndim == 0:
            return rot.reshape(1)
        if rot.ndim == 1 and rot.shape[0] == 1:
            return rot
        if rot.ndim == 2 and rot.shape[1] == 1:
            return rot
        if rot.ndim == 1 and rot.shape[0] == 3:
            rot_batch = rot.reshape(1, 3)
        elif rot.ndim == 2 and rot.shape[1] == 3:
            rot_batch = rot
        else:
            raise ValueError(f"Unsupported axis-angle rotation shape: {tuple(rot.shape)}")
        rot_mat = axis_angle_to_matrix(rot_batch)
        basis = self.rotation_basis.to(device=self.device, dtype=torch.float32)
        rot_local = torch.matmul(
            basis.transpose(0, 1).reshape(1, 3, 3),
            torch.matmul(rot_mat, basis.reshape(1, 3, 3)),
        )
        yaw = torch.atan2(rot_local[:, 1, 0], rot_local[:, 0, 0]).unsqueeze(-1)
        return yaw[0] if rot.ndim == 1 else yaw

    def _actual_scale_tensor(self, state: ObjectState) -> torch.Tensor:
        """Return positive metric scale; log-scale states are exponentiated here."""
        scale = state.scale.to(device=self.device, dtype=torch.float32)
        if self.object_pose_cfg.scale.mode == "log_scale":
            scale = torch.exp(scale)
        return scale.clamp_min(1e-6)

    def _state_batch_size(
        self,
        state: ObjectState,
        *,
        scale_tensor: Optional[torch.Tensor] = None,
    ) -> int:
        """Infer whether an object state describes one frame or a time/batch sequence."""
        if scale_tensor is None:
            scale_tensor = self._actual_scale_tensor(state)
        rotation = self._rotation_axis_angle_from_internal(state.rotation)
        return int(
            self.tensor_asset._infer_batch_size(
                rotation=rotation,
                translation=state.translation,
                hinge=state.hinge,
                slider=state.slider,
                scale=scale_tensor,
            )
        )

    def _has_support_plane_translation(self) -> bool:
        """Check whether translation is parameterized by the support plane."""
        return (
            self.use_support_plane_translation
            and self.support_plane_normal is not None
            and self.support_plane_offset is not None
        )

    def _effective_translation_and_world_verts(
        self,
        state: ObjectState,
        *,
        need_verts: bool,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Apply support-plane constraints and optionally return world-frame vertices."""
        actual_scale = self._actual_scale_tensor(state)
        batch_size = self._state_batch_size(state, scale_tensor=actual_scale)
        rotation_aa = self._rotation_axis_angle_from_internal(state.rotation)
        rotation_b = self._broadcast_state_tensor(rotation_aa, batch_size=batch_size, width=3, name="rotation")
        translation_b = self._broadcast_state_tensor(state.translation, batch_size=batch_size, width=3, name="translation")
        if not self._has_support_plane_translation():
            verts_world = None
            if need_verts:
                verts_world = self.tensor_asset.forward_kinematics_batch(
                    rotation=rotation_b,
                    translation=translation_b,
                    hinge=state.hinge,
                    slider=state.slider,
                    scale=actual_scale,
                    apply_global_transform=True,
                )
            return translation_b, verts_world

        normal = self.support_plane_normal.reshape(1, 3)
        # Ground-support translation optimizes only tangent motion; the normal
        # component is solved so the support patch stays on the support plane.
        translation_tangent = translation_b - (translation_b * normal).sum(dim=-1, keepdim=True) * normal
        verts_world_tangent = self.tensor_asset.forward_kinematics_batch(
            rotation=rotation_b,
            translation=translation_tangent,
            hinge=state.hinge,
            slider=state.slider,
            scale=actual_scale,
            apply_global_transform=True,
        )
        support_verts = verts_world_tangent
        if self.support_vertex_indices is not None and self.support_vertex_indices.numel() > 0:
            support_verts = verts_world_tangent.index_select(1, self.support_vertex_indices)
        support_heights = torch.matmul(support_verts, self.support_plane_normal.reshape(3))
        min_heights = support_heights.min(dim=1).values
        target_offsets = torch.full((batch_size,), float(self.support_plane_offset), dtype=torch.float32, device=self.device)
        # Shift each frame so the lowest support vertex satisfies n.dot(x)=target_offset.
        normal_shift = target_offsets - min_heights
        translation_eff = translation_tangent + normal_shift.unsqueeze(-1) * normal
        if not need_verts:
            return translation_eff, None
        verts_world = verts_world_tangent + normal_shift.reshape(-1, 1, 1) * normal.reshape(1, 1, 3)
        return translation_eff, verts_world

    def _effective_translation(self, state: ObjectState) -> torch.Tensor:
        """Return the world-frame translation used by FK after hard support correction."""
        translation_eff, _ = self._effective_translation_and_world_verts(state, need_verts=False)
        batch_size = int(translation_eff.shape[0])
        if batch_size == 1 and state.translation.ndim == 1 and self._state_batch_size(state) == 1:
            return translation_eff[0]
        return translation_eff

    def _export_state(self, state: ObjectState) -> ObjectState:
        """Convert internal yaw/log-scale/tangent-translation state to saved world state."""
        actual_scale = self._actual_scale_tensor(state)
        batch_size = self._state_batch_size(state, scale_tensor=actual_scale)
        translation_eff = self._effective_translation(state)
        rotation = self._rotation_axis_angle_from_internal(state.rotation)
        if batch_size > 1 and rotation.ndim == 1:
            rotation = rotation.reshape(1, 3).expand(batch_size, 3)
        scale_export = actual_scale
        if scale_export.ndim == 1 and scale_export.shape[0] == 1:
            scale_export = scale_export.reshape(())
        return ObjectState(
            rotation=rotation,
            translation=translation_eff,
            hinge=state.hinge,
            slider=state.slider,
            scale=scale_export,
        )

    def _to_internal_state(self, state: ObjectState) -> ObjectState:
        """Convert saved world state into the parameterization optimized by this solver."""
        rotation = self._rotation_internal_from_axis_angle(state.rotation.to(device=self.device, dtype=torch.float32))
        translation = state.translation.to(device=self.device, dtype=torch.float32)
        hinge = state.hinge.to(device=self.device, dtype=torch.float32)
        slider = state.slider.to(device=self.device, dtype=torch.float32)
        scale = state.scale.to(device=self.device, dtype=torch.float32).clamp_min(1e-6)
        if self._has_support_plane_translation():
            normal = self.support_plane_normal.reshape(1, 3)
            translation_w = translation.reshape(1, 3) if translation.ndim == 1 else translation
            translation_tangent = translation_w - (translation_w * normal).sum(dim=-1, keepdim=True) * normal
            translation = translation_tangent[0] if translation.ndim == 1 else translation_tangent
        if self.object_pose_cfg.scale.mode == "log_scale":
            scale = torch.log(scale)
        return ObjectState(rotation=rotation, translation=translation, hinge=hinge, slider=slider, scale=scale)

    def project_translation_gradient(self, grad: torch.Tensor) -> torch.Tensor:
        """Project translation gradients onto configured support-plane DOFs."""
        if not self._has_support_plane_translation():
            return grad
        normal = self.support_plane_normal.to(device=grad.device, dtype=grad.dtype)
        if grad.ndim != 1:
            normal = normal.reshape(1, 3)
        normal_grad = (grad * normal).sum(dim=-1, keepdim=True) * normal
        tangent_grad = grad - normal_grad
        return tangent_grad

    def _object_link_world_transforms(
        self,
        state: ObjectState,
        *,
        post_transform: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Return per-link affine maps; ``post_transform=T_w2c`` converts them to camera frame."""
        link_world = self._object_link_world_transforms_batch(
            state,
            post_transform=post_transform,
        )
        if int(link_world.shape[0]) != 1:
            raise RuntimeError("_object_link_world_transforms expects a single-frame state")
        return link_world[0]

    def _object_link_world_transforms_batch(
        self,
        state: ObjectState,
        *,
        post_transform: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Return batch-major per-link affine maps for one or more object states."""
        dtype = torch.float32
        actual_scale = self._actual_scale_tensor(state)
        batch_size = self._state_batch_size(state, scale_tensor=actual_scale)
        rotation = self._broadcast_state_tensor(
            self._rotation_axis_angle_from_internal(state.rotation),
            batch_size=batch_size,
            width=3,
            name="rotation",
        )
        translation_eff = self._effective_translation(state)
        translation = self._broadcast_state_tensor(
            translation_eff,
            batch_size=batch_size,
            width=3,
            name="translation",
        )
        link_world = self.tensor_asset.link_affine_transforms_batch(
            hinge=state.hinge,
            slider=state.slider,
            scale=actual_scale,
        )
        global_transform = torch.eye(4, dtype=dtype, device=self.device)
        global_transform = global_transform.reshape(1, 4, 4).expand(batch_size, -1, -1).clone()
        global_transform[:, :3, :3] = axis_angle_to_matrix(rotation).to(dtype=dtype)
        global_transform[:, :3, 3] = translation.to(dtype=dtype)
        link_world = torch.matmul(global_transform.unsqueeze(1), link_world)
        if post_transform is not None:
            link_world = torch.matmul(
                post_transform.reshape(1, 4, 4).to(device=self.device, dtype=dtype),
                link_world,
            )
        return link_world

    def _box_signed_distance(
        self,
        points_local: torch.Tensor,
        bbox_min: torch.Tensor,
        bbox_max: torch.Tensor,
    ) -> torch.Tensor:
        """Compute signed distance to a local-frame AABB; negative values are inside."""
        center = 0.5 * (bbox_min + bbox_max)
        half_extent = 0.5 * (bbox_max - bbox_min)
        q = (points_local - center.unsqueeze(0)).abs() - half_extent.unsqueeze(0)
        outside = torch.linalg.norm(q.clamp_min(0.0), dim=-1)
        inside = q.max(dim=-1).values.clamp_max(0.0)
        return outside + inside

    def _point_aabb_distance(
        self,
        points: torch.Tensor,
        bbox_min: torch.Tensor,
        bbox_max: torch.Tensor,
    ) -> torch.Tensor:
        """Compute unsigned point-to-AABB distance in the same coordinate frame."""
        delta = torch.maximum(
            torch.maximum(bbox_min.unsqueeze(0) - points, points - bbox_max.unsqueeze(0)),
            torch.zeros_like(points),
        )
        return torch.linalg.norm(delta, dim=-1)

    def _active_hand_points(self, frame_inputs: FrameBatch) -> Optional[torch.Tensor]:
        """Return camera-frame hand points currently marked as contact, if available."""
        if frame_inputs["hand_points_cam"] is None or frame_inputs["hand_points_cam"].numel() == 0:
            return None
        points = frame_inputs["hand_points_cam"]
        if (
            frame_inputs["hand_contact_vertices_cam"] is not None
            and frame_inputs["hand_contact_mask"] is not None
            and frame_inputs["hand_contact_mask"].numel() > 0
        ):
            active = frame_inputs["hand_contact_vertices_cam"][frame_inputs["hand_contact_mask"]].reshape(-1, 3)
            if active.numel() > 0:
                points = active
        return points if points.numel() > 0 else None

    def _cap_penetration_points(
        self,
        points: torch.Tensor,
        *,
        prefer_nearest: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Limit penetration samples while preserving nearest-object points when distances are given."""
        max_points = self.penetration_cfg.max_points
        if points.shape[0] <= max_points:
            return points
        if prefer_nearest is not None and prefer_nearest.shape[0] == points.shape[0]:
            keep = torch.argsort(prefer_nearest)[:max_points]
            return points.index_select(0, keep)
        sample_idx = torch.linspace(0, points.shape[0] - 1, steps=max_points, device=self.device).long()
        return points.index_select(0, sample_idx)

    def _select_penetration_points(
        self,
        frame_inputs: FrameBatch,
        *,
        verts_cam: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        """Choose camera-frame human samples for object-penetration penalties."""
        hand_points = self._active_hand_points(frame_inputs)
        human_vertices = (
            None
            if frame_inputs["human_vertices_cam"] is None or frame_inputs["human_vertices_cam"].numel() == 0
            else frame_inputs["human_vertices_cam"]
        )
        if self.penetration_points_mode == "hand":
            return None if hand_points is None else self._cap_penetration_points(hand_points)
        if self.penetration_points_mode == "full_body":
            source = human_vertices if human_vertices is not None else hand_points
            return None if source is None else self._cap_penetration_points(source)
        source = human_vertices if human_vertices is not None else hand_points
        if source is None:
            return None
        if verts_cam is None or verts_cam.numel() == 0:
            return self._cap_penetration_points(source)
        # Near-object mode keeps full-body samples close to the current object silhouette in 3D.
        bbox_min = verts_cam.min(dim=0).values
        bbox_max = verts_cam.max(dim=0).values
        dists = self._point_aabb_distance(source, bbox_min, bbox_max)
        near_mask = dists <= self.penetration_cfg.near_object_margin
        if bool(near_mask.any().item()):
            near_points = source[near_mask]
            near_dists = dists[near_mask]
            return self._cap_penetration_points(near_points, prefer_nearest=near_dists)
        return self._cap_penetration_points(source, prefer_nearest=dists)

    def _transform_points(self, points: torch.Tensor, transform: torch.Tensor) -> torch.Tensor:
        """Apply a 4x4 transform to (...,3) points without changing batch layout."""
        transform = transform.to(device=points.device, dtype=points.dtype).reshape(4, 4)
        return points @ transform[:3, :3].transpose(0, 1) + transform[:3, 3].reshape(*([1] * (points.ndim - 1)), 3)

    def _verts_world_batch_from_state(self, state: ObjectState) -> torch.Tensor:
        """Run FK and return batched world-frame object vertices with shape (B,V,3)."""
        _translation_eff, verts_world = self._effective_translation_and_world_verts(state, need_verts=True)
        if verts_world is None:
            raise RuntimeError("Failed to compute world vertices from state")
        return verts_world

    def _verts_world_from_state(self, state: ObjectState) -> torch.Tensor:
        """Run FK and squeeze the batch dimension for single-frame callers."""
        verts_world = self._verts_world_batch_from_state(state)
        return verts_world[0] if verts_world.ndim == 3 and verts_world.shape[0] == 1 else verts_world

    def _transform_world_to_camera_points(self, points_world: torch.Tensor) -> torch.Tensor:
        """Map reconstruction world points into the image camera frame with T_w2c."""
        return self._transform_points(points_world, self.world_to_camera_transform)

    def forward_human_state_batch(
        self,
        *,
        base_smpl_params: dict[str, torch.Tensor],
        human_state: HumanState,
        frame_indices: list[int],
        optimize_human_body: bool,
        optimize_human_arm: bool,
    ) -> dict[str, torch.Tensor]:
        """Forward current SMPL-X human geometry for a coupled HOI-align frame batch."""

        smplx_model = self.smplx_model
        idx = torch.as_tensor(frame_indices, device=self.device, dtype=torch.long)

        def select_param(name: str) -> torch.Tensor:
            if name not in base_smpl_params:
                raise RuntimeError(f"Missing base SMPL-X parameter for coupled HOI alignment: {name}")
            value = base_smpl_params[name].to(device=self.device, dtype=torch.float32)
            if value.ndim != 2:
                raise RuntimeError(f"Base SMPL-X parameter {name} must have shape (T,D), got {tuple(value.shape)}")
            return value.index_select(0, idx)

        human_batch = human_state.select(frame_indices)
        base_body_pose = select_param("body_pose")
        body_delta = human_batch.body_pose - base_body_pose
        if optimize_human_body:
            body_pose = human_batch.body_pose
        elif optimize_human_arm:
            body_pose = base_body_pose + body_delta * self.human_arm_body_pose_mask.reshape(1, -1)
        else:
            body_pose = base_body_pose
        params = {
            "global_orient": human_batch.global_orient,
            "body_pose": body_pose,
            "betas": select_param("betas"),
            "transl": human_batch.final_transl(),
            "expression": select_param("expression"),
            "left_hand_pose": human_batch.left_hand_pose,
            "right_hand_pose": human_batch.right_hand_pose,
            "jaw_pose": select_param("jaw_pose"),
            "leye_pose": select_param("leye_pose"),
            "reye_pose": select_param("reye_pose"),
        }
        out = smplx_model(**params)
        return {
            "vertices_world": out.vertices,
            "joints_world": out.joints,
            "params": params,
            "human_state": human_batch,
        }

    def hand_contact_vertices_cam_from_human(
        self,
        *,
        human_vertices_world: torch.Tensor,
        hand_contact_vertex_indices: torch.Tensor,
        hand_contact_vertex_valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Gather dynamic hand-contact vertices and map them to camera frame."""

        if hand_contact_vertex_indices is None or hand_contact_vertex_valid_mask is None:
            raise RuntimeError("Dynamic hand contact vertices require contact vertex indices and valid mask")
        vertex_indices = hand_contact_vertex_indices.to(device=human_vertices_world.device, dtype=torch.long)
        valid_mask = hand_contact_vertex_valid_mask.to(device=human_vertices_world.device, dtype=torch.bool)
        if vertex_indices.shape != valid_mask.shape:
            raise RuntimeError(
                "hand_contact_vertex_indices and hand_contact_vertex_valid_mask shape mismatch: "
                f"{tuple(vertex_indices.shape)} vs {tuple(valid_mask.shape)}"
            )
        safe_indices = torch.where(valid_mask, vertex_indices, torch.zeros_like(vertex_indices))
        flat_indices = safe_indices.reshape(-1)
        gathered = human_vertices_world.index_select(1, flat_indices)
        gathered = gathered.reshape(
            int(human_vertices_world.shape[0]),
            int(vertex_indices.shape[0]),
            int(vertex_indices.shape[1]),
            3,
        )
        return self._transform_world_to_camera_points(gathered)

    def _verts_cam_batch_from_state(self, state: ObjectState) -> torch.Tensor:
        """Run FK and return batched camera-frame object vertices with shape (B,V,3)."""
        return self._transform_world_to_camera_points(self._verts_world_batch_from_state(state))

    def _verts_cam_from_state(self, state: ObjectState) -> torch.Tensor:
        """Run FK and squeeze camera-frame vertices for single-frame losses."""
        verts_cam = self._verts_cam_batch_from_state(state)
        return verts_cam[0] if verts_cam.ndim == 3 and verts_cam.shape[0] == 1 else verts_cam

    def contact_object_surface_points_cam(self, verts_cam: torch.Tensor) -> torch.Tensor:
        """Evaluate fixed contact-surface barycentric samples on current object vertices."""
        return self.contact_object_surface_points_cam_batch(verts_cam.unsqueeze(0))[0]

    def contact_object_surface_points_cam_batch(self, verts_cam: torch.Tensor) -> torch.Tensor:
        """Evaluate contact-surface samples for a vertex batch."""
        if (
            self.contact_surface_face_vidx is None
            or self.contact_surface_barycentric is None
            or int(self.contact_surface_face_vidx.numel()) == 0
        ):
            raise RuntimeError("Contact loss requires fixed barycentric samples on the object contact region")
        face_vidx = self.contact_surface_face_vidx.to(device=verts_cam.device, dtype=torch.long)
        bary = self.contact_surface_barycentric.to(device=verts_cam.device, dtype=verts_cam.dtype)
        tri = verts_cam.index_select(1, face_vidx.reshape(-1)).reshape(
            int(verts_cam.shape[0]),
            -1,
            3,
            3,
        )
        return (tri * bary.reshape(1, -1, 3, 1)).sum(dim=2)

    def contact_object_surface_points_normals_world(self, verts_world: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Evaluate fixed contact-region surface samples and face normals in world frame."""
        if (
            self.contact_surface_face_vidx is None
            or self.contact_surface_barycentric is None
            or int(self.contact_surface_face_vidx.numel()) == 0
        ):
            raise RuntimeError(
                "HOI-FHLI-style grasp loss requires fixed barycentric samples on the object contact region"
            )
        face_vidx = self.contact_surface_face_vidx.to(device=verts_world.device, dtype=torch.long)
        bary = self.contact_surface_barycentric.to(device=verts_world.device, dtype=verts_world.dtype)
        tri = verts_world.index_select(0, face_vidx.reshape(-1)).reshape(-1, 3, 3)
        points = (tri * bary.unsqueeze(-1)).sum(dim=1)
        normals = torch.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], dim=1)
        normals = F.normalize(normals, dim=-1, eps=1.0e-12)
        return points, normals

    def _render_masks_batch(
        self,
        *,
        verts_cam_batch: torch.Tensor,
        cameras: list[Camera],
        faces: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Render differentiable object masks from camera-frame vertices."""
        if self.renderer is None or self.renderer._renderer is None:
            raise RuntimeError("Mask rendering requires a CUDA articulated renderer")
        render_faces = self.tensor_asset.faces if faces is None else faces
        masks, _depth = self.renderer._renderer.render_mask_depth_batch(
            vertices=verts_cam_batch,
            faces=render_faces,
            cameras=cameras,
        )
        return masks

    def _render_part_masks_batch(self, *, verts_cam_batch: torch.Tensor, cameras: list[Camera]) -> torch.Tensor:
        """Render differentiable active-part masks from camera-frame vertices."""
        if self.part_mask_faces is None:
            raise RuntimeError("Part-mask rendering requested but no part-mask faces were configured")
        return self._render_masks_batch(
            verts_cam_batch=verts_cam_batch,
            cameras=cameras,
            faces=self.part_mask_faces,
        )
