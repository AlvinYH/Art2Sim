from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import nvdiffrast.torch as dr
import torch

from pipeline.renderers.primitives import MeshMaterial, MeshPrimitive
from pipeline.utils.camera_utils import Camera, build_nvdiffrast_mvp_from_camera, make_image_camera


@dataclass
class RenderOutput:
    """Rendered premultiplied RGB, alpha-like mask, and z-depth buffers."""

    rgb: torch.Tensor
    mask: torch.Tensor
    alpha: torch.Tensor
    depth: torch.Tensor


class MeshRenderer:
    """Low-level triangle mesh renderer shared by static and articulated paths.

    This class only knows how to rasterize already-prepared mesh primitives.
    It does not own articulation, camera heuristics, panel composition, or
    any task-specific visualization logic.
    """

    def __init__(
        self,
        device: Optional[torch.device] = None,
        znear: float = 0.01,
        zfar: float = 100.0,
        background_color: tuple[float, float, float] = (1.0, 1.0, 1.0),
        enable_antialiasing: bool = True,
        flip_y_output: bool = True,
    ) -> None:
        self.device = device or torch.device("cuda")
        if self.device.type != "cuda":
            raise RuntimeError("MeshRenderer requires CUDA")
        self.znear = float(znear)
        self.zfar = float(zfar)
        self.background_color = torch.tensor(background_color, dtype=torch.float32, device=self.device).view(1, 1, 3)
        self.enable_antialiasing = bool(enable_antialiasing)
        self.flip_y_output = bool(flip_y_output)
        with torch.cuda.device(self.device):
            self.ctx = dr.RasterizeCudaContext()

    def _cull_faces(self, verts_clip: torch.Tensor, faces: torch.Tensor, cull_mode: str) -> torch.Tensor:
        """Apply simple winding-based face culling in clip space."""

        cull_mode = str(cull_mode)
        if cull_mode == "none":
            return faces
        if cull_mode == "both":
            return faces[:0]

        tri = faces.long()
        v0 = verts_clip[tri[:, 0]]
        v1 = verts_clip[tri[:, 1]]
        v2 = verts_clip[tri[:, 2]]
        eps = 1e-8
        p0 = v0[:, :2] / torch.clamp(v0[:, 3:4], min=eps)
        p1 = v1[:, :2] / torch.clamp(v1[:, 3:4], min=eps)
        p2 = v2[:, :2] / torch.clamp(v2[:, 3:4], min=eps)
        area2 = (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0])
        front_facing = area2 > 0.0
        keep = ~front_facing if cull_mode == "front" else front_facing
        return faces[keep]

    def _texture_mipmaps(self, texture: torch.Tensor) -> list[torch.Tensor]:
        levels = []
        image = texture.permute(0, 3, 1, 2)
        while image.shape[2] > 1 or image.shape[3] > 1:
            size = (max(1, image.shape[2] // 2), max(1, image.shape[3] // 2))
            image = torch.nn.functional.interpolate(image, size=size, mode="area")
            levels.append(image.permute(0, 2, 3, 1).contiguous())
        return levels

    def _sample_rgba(self, material: MeshMaterial, uv_map: torch.Tensor, uv_da: torch.Tensor) -> torch.Tensor:
        """Sample per-pixel material color in premultiplied-alpha form."""

        base = material.base_color.view(1, 1, 4)
        if material.type == "texture" and material.texture_map is not None:
            texture_map = material.texture_map.to(device=self.device, dtype=torch.float32).contiguous()
            mipmaps = self._texture_mipmaps(texture_map)
            if mipmaps:
                texture_sample = dr.texture(texture_map, uv_map.unsqueeze(0), uv_da=uv_da, mip=mipmaps,
                                            filter_mode="linear-mipmap-linear", boundary_mode="wrap")[0]
            else:
                texture_sample = dr.texture(texture_map, uv_map.unsqueeze(0), filter_mode="linear", boundary_mode="wrap")[0]
            if texture_sample.shape[-1] == 3:
                alpha = torch.ones_like(texture_sample[..., :1])
                texture_sample = torch.cat([texture_sample, alpha], dim=-1)
            return texture_sample[..., :4] * base
        return base.expand(uv_map.shape[0], uv_map.shape[1], 4)

    def _sample_rgba_batch(self, material: MeshMaterial, uv_map: torch.Tensor, uv_da: torch.Tensor) -> torch.Tensor:
        base = material.base_color.view(1, 1, 1, 4)
        if material.type == "texture" and material.texture_map is not None:
            texture_map = material.texture_map.to(device=self.device, dtype=torch.float32).contiguous()
            if texture_map.shape[0] == 1 and uv_map.shape[0] > 1:
                texture_map = texture_map.expand(uv_map.shape[0], -1, -1, -1).contiguous()
            mipmaps = self._texture_mipmaps(texture_map)
            if mipmaps:
                texture_sample = dr.texture(texture_map, uv_map, uv_da=uv_da, mip=mipmaps,
                                            filter_mode="linear-mipmap-linear", boundary_mode="wrap")
            else:
                texture_sample = dr.texture(texture_map, uv_map, filter_mode="linear", boundary_mode="wrap")
            if texture_sample.shape[-1] == 3:
                texture_sample = torch.cat(
                    [texture_sample, torch.ones_like(texture_sample[..., :1])],
                    dim=-1,
                )
            return texture_sample[..., :4] * base
        return base.expand(uv_map.shape[0], uv_map.shape[1], uv_map.shape[2], 4)

    def _smooth_normal_shading(
        self,
        *,
        verts: torch.Tensor,
        faces: torch.Tensor,
        rast: torch.Tensor,
        height: int,
        width: int,
    ) -> torch.Tensor:
        """Compute a lightweight camera-space normal lighting term for solid meshes."""

        faces_l = faces.long()
        tri = verts.index_select(0, faces_l.reshape(-1)).reshape(-1, 3, 3)
        face_normals = torch.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], dim=-1)
        face_normals = torch.nn.functional.normalize(face_normals, dim=-1, eps=1e-8)
        vertex_normals = torch.zeros_like(verts)
        for corner in range(3):
            vertex_normals.index_add_(0, faces_l[:, corner], face_normals)
        vertex_normals = torch.nn.functional.normalize(vertex_normals, dim=-1, eps=1e-8)
        normal_map, _ = dr.interpolate(vertex_normals.unsqueeze(0).contiguous(), rast, faces)
        normal_map = torch.nn.functional.normalize(normal_map[0], dim=-1, eps=1e-8)

        view_term = torch.abs(normal_map[..., 2])
        key_dir = torch.tensor([-0.35, -0.55, -0.75], dtype=torch.float32, device=self.device)
        key_dir = torch.nn.functional.normalize(key_dir, dim=0, eps=1e-8)
        key_term = torch.clamp(torch.abs((normal_map * key_dir.view(1, 1, 3)).sum(dim=-1)), 0.0, 1.0)
        rim_term = torch.clamp(1.0 - view_term, 0.0, 1.0)
        shade = 0.34 + 0.46 * view_term + 0.24 * key_term + 0.10 * rim_term
        return shade.reshape(height, width, 1).clamp(0.28, 1.18)

    def _smooth_normal_shading_batch(
        self,
        *,
        vertices: torch.Tensor,
        local_faces: Sequence[torch.Tensor],
        packed_faces: torch.Tensor,
        rast: torch.Tensor,
    ) -> torch.Tensor:
        vertex_normals = []
        for sample_index, faces in enumerate(local_faces):
            faces_l = faces.long()
            verts = vertices[sample_index]
            tri = verts.index_select(0, faces_l.reshape(-1)).reshape(-1, 3, 3)
            face_normals = torch.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], dim=-1)
            face_normals = torch.nn.functional.normalize(face_normals, dim=-1, eps=1e-8)
            sample_normals = torch.zeros_like(verts)
            for corner in range(3):
                sample_normals.index_add_(0, faces_l[:, corner], face_normals)
            vertex_normals.append(torch.nn.functional.normalize(sample_normals, dim=-1, eps=1e-8))

        normals = torch.stack(vertex_normals, dim=0).reshape(-1, 3).contiguous()
        normal_map, _ = dr.interpolate(normals, rast, packed_faces)
        normal_map = torch.nn.functional.normalize(normal_map, dim=-1, eps=1e-8)
        view_term = torch.abs(normal_map[..., 2])
        key_dir = torch.tensor([-0.35, -0.55, -0.75], dtype=torch.float32, device=self.device)
        key_dir = torch.nn.functional.normalize(key_dir, dim=0, eps=1e-8)
        key_term = torch.clamp(
            torch.abs((normal_map * key_dir.view(1, 1, 1, 3)).sum(dim=-1)),
            0.0,
            1.0,
        )
        rim_term = torch.clamp(1.0 - view_term, 0.0, 1.0)
        shade = 0.34 + 0.46 * view_term + 0.24 * key_term + 0.10 * rim_term
        return shade.unsqueeze(-1).clamp(0.28, 1.18)

    def _pack_batch_geometry(
        self,
        verts_clip: torch.Tensor,
        faces: torch.Tensor,
        cull_mode: str,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[torch.Tensor]]:
        batch_size, vertex_count = verts_clip.shape[:2]
        packed_faces = []
        local_faces = []
        ranges = []
        face_offset = 0
        for sample_index in range(batch_size):
            sample_faces = self._cull_faces(verts_clip[sample_index], faces, cull_mode)
            local_faces.append(sample_faces)
            packed_faces.append(sample_faces + sample_index * vertex_count)
            face_count = int(sample_faces.shape[0])
            ranges.append((face_offset, face_count))
            face_offset += face_count

        return (
            verts_clip.reshape(-1, 4).contiguous(),
            torch.cat(packed_faces, dim=0).to(dtype=torch.int32).contiguous(),
            torch.tensor(ranges, dtype=torch.int32, device="cpu"),
            local_faces,
        )

    def _mvp_batch_from_cameras(self, cameras: Sequence[Camera]) -> tuple[torch.Tensor, int, int]:
        if not cameras:
            raise ValueError("render_mask_depth_batch requires at least one camera")
        height = int(cameras[0].height)
        width = int(cameras[0].width)
        mvps = []
        for camera in cameras:
            if int(camera.height) != height or int(camera.width) != width:
                raise ValueError("All cameras in a render batch must share the same resolution")
            mvps.append(
                torch.as_tensor(
                    build_nvdiffrast_mvp_from_camera(camera),
                    device=self.device,
                    dtype=torch.float32,
                )
            )
        return torch.stack(mvps, dim=0).contiguous(), height, width

    def render_mask_depth_batch(
        self,
        *,
        vertices: torch.Tensor,
        faces: torch.Tensor,
        cameras: Optional[Sequence[Camera]] = None,
        mvp: Optional[torch.Tensor | np.ndarray] = None,
        height: Optional[int] = None,
        width: Optional[int] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Render only mask/depth for batched vertex sets under one or more cameras."""

        verts = torch.as_tensor(vertices, device=self.device, dtype=torch.float32)
        if verts.ndim == 2:
            verts = verts.unsqueeze(0)
        if verts.ndim != 3 or verts.shape[-1] != 3:
            raise ValueError(f"Expected vertices with shape (B, V, 3) or (V, 3), got {tuple(verts.shape)}")

        faces_t = torch.as_tensor(faces, device=self.device, dtype=torch.int32).contiguous()
        if faces_t.ndim != 2 or faces_t.shape[-1] != 3:
            raise ValueError(f"Expected faces with shape (F, 3), got {tuple(faces_t.shape)}")

        if cameras is not None:
            mvp_t, height_t, width_t = self._mvp_batch_from_cameras(cameras)
        elif mvp is not None and height is not None and width is not None:
            mvp_t = torch.as_tensor(mvp, device=self.device, dtype=torch.float32)
            if mvp_t.ndim == 2:
                mvp_t = mvp_t.unsqueeze(0)
            if mvp_t.ndim != 3 or mvp_t.shape[-2:] != (4, 4):
                raise ValueError(f"Expected mvp with shape (B, 4, 4) or (4, 4), got {tuple(mvp_t.shape)}")
            height_t = int(height)
            width_t = int(width)
        else:
            raise ValueError("render_mask_depth_batch expects either cameras or (mvp, height, width)")

        if mvp_t.shape[0] == 1 and verts.shape[0] > 1:
            mvp_t = mvp_t.expand(verts.shape[0], -1, -1)
        if verts.shape[0] != mvp_t.shape[0]:
            raise ValueError(f"Batch size mismatch between vertices {tuple(verts.shape)} and mvp {tuple(mvp_t.shape)}")

        ones = torch.ones((verts.shape[0], verts.shape[1], 1), device=self.device, dtype=torch.float32)
        verts_h = torch.cat([verts, ones], dim=-1).contiguous()
        verts_clip = torch.bmm(verts_h, mvp_t.transpose(1, 2)).to(dtype=torch.float32).contiguous()
        rast, _ = dr.rasterize(self.ctx, verts_clip, faces_t, resolution=[height_t, width_t])
        covered = rast[..., 3] > 0

        depth_attr = verts[..., 2:3].contiguous()
        depth, _ = dr.interpolate(depth_attr, rast, faces_t)
        depth = depth[..., 0]
        depth = torch.where(covered, depth, torch.full_like(depth, 1e9))

        alpha = covered.to(dtype=torch.float32)
        if self.enable_antialiasing:
            alpha = dr.antialias(alpha.unsqueeze(-1).contiguous(), rast, verts_clip, faces_t)[..., 0].clamp(0.0, 1.0)

        if self.flip_y_output:
            alpha = torch.flip(alpha, dims=[1]).contiguous()
            depth = torch.flip(depth, dims=[1]).contiguous()
        return alpha, depth

    def _render_primitive_mvp(
        self,
        primitive: MeshPrimitive,
        mvp: torch.Tensor,
        height: int,
        width: int,
        background_color: torch.Tensor,
    ) -> RenderOutput:
        """Render one primitive into premultiplied RGB/alpha/depth buffers."""

        verts = primitive.vertices.to(device=self.device, dtype=torch.float32).contiguous()
        uvs = primitive.uvs.to(device=self.device, dtype=torch.float32).contiguous()
        ones = torch.ones((verts.shape[0], 1), device=self.device, dtype=torch.float32)
        verts_h = torch.cat([verts, ones], dim=-1).contiguous()
        verts_clip = (verts_h @ mvp.T).to(dtype=torch.float32).contiguous()
        faces = self._cull_faces(
            verts_clip,
            primitive.faces.to(device=self.device, dtype=torch.int32),
            primitive.material.cull_mode,
        )
        if faces.shape[0] == 0:
            empty_rgb = background_color.expand(height, width, 3).clone()
            empty_alpha = torch.zeros((height, width), device=self.device, dtype=torch.float32)
            empty_depth = torch.full((height, width), 1e9, device=self.device, dtype=torch.float32)
            return RenderOutput(rgb=empty_rgb, mask=empty_alpha, alpha=empty_alpha, depth=empty_depth)

        rast, rast_db = dr.rasterize(self.ctx, verts_clip.unsqueeze(0), faces, resolution=[height, width])
        covered = rast[0, ..., 3] > 0

        depth_attr = verts[:, 2:3].unsqueeze(0).contiguous()
        depth, _ = dr.interpolate(depth_attr, rast, faces)
        depth = depth[0, :, :, 0]

        uv_attr = uvs.unsqueeze(0).contiguous()
        uv_map, uv_da = dr.interpolate(uv_attr, rast, faces, rast_db=rast_db, diff_attrs="all")
        uv_map = uv_map[0].contiguous()

        rgba = self._sample_rgba(primitive.material, uv_map, uv_da)
        if str(primitive.material.shading).strip().lower() == "smooth_lit":
            rgba = rgba.clone()
            rgba[..., :3] = (rgba[..., :3] * self._smooth_normal_shading(
                verts=verts,
                faces=faces,
                rast=rast,
                height=height,
                width=width,
            )).clamp(0.0, 1.0)
        alpha = torch.where(covered, rgba[..., 3].clamp(0.0, 1.0), torch.zeros_like(rgba[..., 3]))
        visible = covered & (alpha > 0.0)
        rgb = rgba[..., :3] * alpha.unsqueeze(-1) + background_color.expand(height, width, 3) * (1.0 - alpha.unsqueeze(-1))

        if self.enable_antialiasing:
            rgba_vis = torch.cat([rgb, alpha.unsqueeze(-1)], dim=-1).contiguous()
            rgba_vis = dr.antialias(rgba_vis.unsqueeze(0), rast, verts_clip.unsqueeze(0), faces)[0]
            rgb = rgba_vis[..., :3]
            alpha = rgba_vis[..., 3].clamp(0.0, 1.0)

        depth = torch.where(visible, depth, torch.full_like(depth, 1e9))
        return RenderOutput(rgb=rgb, mask=alpha, alpha=alpha, depth=depth)

    def _render_primitive_batch(
        self,
        *,
        vertices: torch.Tensor,
        faces: torch.Tensor,
        uvs: torch.Tensor,
        material: MeshMaterial,
        mvp: torch.Tensor,
        height: int,
        width: int,
        background_color: torch.Tensor,
    ) -> RenderOutput:
        vertices = vertices.to(device=self.device, dtype=torch.float32).contiguous()
        faces = faces.to(device=self.device, dtype=torch.int32).contiguous()
        uvs = uvs.to(device=self.device, dtype=torch.float32).contiguous()
        ones = torch.ones((*vertices.shape[:2], 1), device=self.device, dtype=torch.float32)
        verts_h = torch.cat([vertices, ones], dim=-1)
        verts_clip = torch.bmm(verts_h, mvp.transpose(1, 2)).contiguous()
        packed_clip, packed_faces, ranges, local_faces = self._pack_batch_geometry(
            verts_clip,
            faces,
            material.cull_mode,
        )
        if packed_faces.shape[0] == 0:
            batch_size = vertices.shape[0]
            empty_rgb = background_color.expand(batch_size, height, width, 3).clone()
            empty_alpha = torch.zeros((batch_size, height, width), device=self.device, dtype=torch.float32)
            empty_depth = torch.full((batch_size, height, width), 1e9, device=self.device, dtype=torch.float32)
            return RenderOutput(rgb=empty_rgb, mask=empty_alpha, alpha=empty_alpha, depth=empty_depth)
        rast, rast_db = dr.rasterize(
            self.ctx,
            packed_clip,
            packed_faces,
            resolution=[height, width],
            ranges=ranges,
        )
        covered = rast[..., 3] > 0

        depth_attr = vertices[..., 2:3].reshape(-1, 1).contiguous()
        depth, _ = dr.interpolate(depth_attr, rast, packed_faces)
        depth = depth[..., 0]

        uv_attr = uvs.unsqueeze(0).expand(vertices.shape[0], -1, -1).reshape(-1, 2).contiguous()
        uv_map, uv_da = dr.interpolate(uv_attr, rast, packed_faces, rast_db=rast_db, diff_attrs="all")
        rgba = self._sample_rgba_batch(material, uv_map, uv_da)
        if str(material.shading).strip().lower() == "smooth_lit":
            rgba = rgba.clone()
            rgba[..., :3] = (
                rgba[..., :3]
                * self._smooth_normal_shading_batch(
                    vertices=vertices,
                    local_faces=local_faces,
                    packed_faces=packed_faces,
                    rast=rast,
                )
            ).clamp(0.0, 1.0)

        alpha = torch.where(covered, rgba[..., 3].clamp(0.0, 1.0), torch.zeros_like(rgba[..., 3]))
        visible = covered & (alpha > 0.0)
        rgb = rgba[..., :3] * alpha.unsqueeze(-1) + background_color * (1.0 - alpha.unsqueeze(-1))
        if self.enable_antialiasing:
            rgba_vis = torch.cat([rgb, alpha.unsqueeze(-1)], dim=-1).contiguous()
            rgba_vis = dr.antialias(rgba_vis, rast, packed_clip, packed_faces)
            rgb = rgba_vis[..., :3]
            alpha = rgba_vis[..., 3].clamp(0.0, 1.0)

        depth = torch.where(visible, depth, torch.full_like(depth, 1e9))
        return RenderOutput(rgb=rgb, mask=alpha, alpha=alpha, depth=depth)

    def render_primitives_batch(
        self,
        *,
        primitive_vertices: Sequence[torch.Tensor],
        primitives: Sequence[MeshPrimitive],
        cameras: Sequence[Camera],
        background_color: Optional[tuple[float, float, float]] = None,
    ) -> RenderOutput:
        """Render matching mesh primitives for several frames in one raster batch."""

        if not cameras:
            raise ValueError("render_primitives_batch requires at least one frame")
        if len(primitive_vertices) != len(primitives):
            raise ValueError("primitive_vertices and primitives must have the same length")

        mvp, height, width = self._mvp_batch_from_cameras(cameras)
        batch_size = len(cameras)
        background = (
            self.background_color.view(1, 1, 1, 3)
            if background_color is None
            else torch.as_tensor(
                background_color,
                device=self.device,
                dtype=torch.float32,
            ).reshape(1, 1, 1, 3)
        )
        rgb = background.expand(batch_size, height, width, 3).clone()
        alpha = torch.zeros((batch_size, height, width), device=self.device, dtype=torch.float32)
        depth = torch.full((batch_size, height, width), 1e9, device=self.device, dtype=torch.float32)
        for vertices, primitive in zip(primitive_vertices, primitives):
            if vertices.shape[0] != batch_size:
                raise ValueError("Each primitive vertex batch must match the camera batch size")
            primitive_out = self._render_primitive_batch(
                vertices=vertices,
                faces=primitive.faces,
                uvs=primitive.uvs,
                material=primitive.material,
                mvp=mvp,
                height=height,
                width=width,
                background_color=background,
            )
            update = (primitive_out.alpha > 0.0) & (primitive_out.depth <= depth)
            if not torch.any(update):
                continue
            if self.enable_antialiasing:
                src_alpha = primitive_out.alpha[update].unsqueeze(-1)
                rgb[update] = primitive_out.rgb[update] * src_alpha + rgb[update] * (1.0 - src_alpha)
                alpha[update] = torch.maximum(alpha[update], primitive_out.alpha[update])
            else:
                rgb[update] = primitive_out.rgb[update]
                alpha[update] = primitive_out.alpha[update]
            depth[update] = primitive_out.depth[update]

        if self.flip_y_output:
            rgb = torch.flip(rgb, dims=[1]).contiguous()
            alpha = torch.flip(alpha, dims=[1]).contiguous()
            depth = torch.flip(depth, dims=[1]).contiguous()
        return RenderOutput(rgb=rgb, mask=alpha, alpha=alpha, depth=depth)

    def render(
        self,
        *,
        primitives: Sequence[MeshPrimitive],
        camera: Optional[Camera] = None,
        K: Optional[np.ndarray] = None,
        height: Optional[int] = None,
        width: Optional[int] = None,
        background_color: Optional[tuple[float, float, float]] = None,
    ) -> RenderOutput:
        """Render primitives under either a `Camera` or raw intrinsics + resolution."""

        if camera is None:
            if K is None or height is None or width is None:
                raise ValueError("render expects either camera or (K, height, width)")
            camera = make_image_camera(camera_intrinsics=K, width=int(width), height=int(height), znear=self.znear, zfar=self.zfar)
        mvp = torch.as_tensor(
            build_nvdiffrast_mvp_from_camera(camera),
            device=self.device,
            dtype=torch.float32,
        ).contiguous()
        return self.render_with_mvp(
            primitives=primitives,
            mvp=mvp,
            height=int(camera.height),
            width=int(camera.width),
            background_color=background_color,
        )

    def render_with_mvp(
        self,
        *,
        primitives: Sequence[MeshPrimitive],
        mvp: torch.Tensor | np.ndarray,
        height: int,
        width: int,
        background_color: Optional[tuple[float, float, float]] = None,
    ) -> RenderOutput:
        """Render primitives when the caller already has a world-to-clip matrix."""

        background = (
            self.background_color
            if background_color is None
            else torch.as_tensor(
                background_color,
                device=self.device,
                dtype=torch.float32,
            ).reshape(1, 1, 3)
        )

        if not primitives:
            rgb = background.expand(height, width, 3).clone()
            alpha = torch.zeros((height, width), device=self.device, dtype=torch.float32)
            depth = torch.full((height, width), 1e9, device=self.device, dtype=torch.float32)
            return RenderOutput(rgb=rgb, mask=alpha, alpha=alpha, depth=depth)

        mvp_t = torch.as_tensor(mvp, device=self.device, dtype=torch.float32).reshape(4, 4).contiguous()
        rgb = background.expand(height, width, 3).clone()
        alpha = torch.zeros((height, width), device=self.device, dtype=torch.float32)
        depth = torch.full((height, width), 1e9, device=self.device, dtype=torch.float32)
        ordered_primitives = sorted(primitives, key=lambda p: (int(p.shape_id), int(p.primitive_order_in_shape)))
        for primitive in ordered_primitives:
            primitive_out = self._render_primitive_mvp(
                primitive,
                mvp=mvp_t,
                height=height,
                width=width,
                background_color=background,
            )
            update = (primitive_out.alpha > 0.0) & (primitive_out.depth <= depth)
            if not torch.any(update):
                continue
            if self.enable_antialiasing:
                src_alpha = primitive_out.alpha[update].unsqueeze(-1)
                rgb[update] = primitive_out.rgb[update] * src_alpha + rgb[update] * (1.0 - src_alpha)
                alpha[update] = torch.maximum(alpha[update], primitive_out.alpha[update])
            else:
                rgb[update] = primitive_out.rgb[update]
                alpha[update] = primitive_out.alpha[update]
            depth[update] = primitive_out.depth[update]

        if self.flip_y_output:
            rgb = torch.flip(rgb, dims=[0]).contiguous()
            alpha = torch.flip(alpha, dims=[0]).contiguous()
            depth = torch.flip(depth, dims=[0]).contiguous()
        return RenderOutput(rgb=rgb, mask=alpha, alpha=alpha, depth=depth)
