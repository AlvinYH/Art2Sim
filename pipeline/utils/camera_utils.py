"""Unified camera helpers for rendering and optimization paths.

All public camera transforms follow the OpenCV convention unless otherwise noted:
- x right
- y down
- z forward
- projection: u = fx * x / z + cx, v = fy * y / z + cy
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import torch
from pytorch3d.renderer import PerspectiveCameras
from pytorch3d.transforms import axis_angle_to_matrix as aa2mat
from pytorch3d.utils.camera_conversions import cameras_from_opencv_projection

# OpenGL camera space (x right, y up, z backward) to OpenCV camera space (x right, y down, z forward)
GLCAM_IN_CVCAM = np.array(
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, -1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float32,
)

# SAPIEN's world space is z-up, so this rotates a SAPIEN world transform into OpenCV camera space.
SAPIEN_WORLD_TO_CAMERA_CV = np.array(
    [
        [0.0, -1.0, 0.0],
        [0.0, 0.0, -1.0],
        [1.0, 0.0, 0.0],
    ],
    dtype=np.float32,
)


def project_points_cam_to_image(points_cam: torch.Tensor, intrinsics: torch.Tensor) -> torch.Tensor:
    """Project camera-frame metric torch points to image pixels."""
    if points_cam.shape[-1] != 3:
        raise RuntimeError(f"points_cam must end with xyz coordinates, got {tuple(points_cam.shape)}")
    intrinsics = intrinsics.to(device=points_cam.device, dtype=points_cam.dtype)
    if intrinsics.ndim == 2:
        projected = points_cam @ intrinsics.T
    elif intrinsics.ndim == 3:
        projected = torch.einsum("bnc,bjc->bnj", points_cam, intrinsics)
    else:
        raise RuntimeError(
            f"intrinsics must have shape (3,3) or (B,3,3), got {tuple(intrinsics.shape)}"
        )
    return projected[..., :2] / projected[..., 2:3].clamp_min(1.0e-6)


def intrinsics_from_fov(width: int, height: int, fovx: float, fovy: float) -> np.ndarray:
    """Build centered OpenCV intrinsics from horizontal/vertical FoV in radians."""
    width = int(width)
    height = int(height)
    fovx = float(fovx)
    fovy = float(fovy)
    fx = width / (2.0 * np.tan(fovx / 2.0))
    fy = height / (2.0 * np.tan(fovy / 2.0))
    cx = width / 2.0
    cy = height / 2.0
    return np.array(
        [
            [fx, 0.0, cx],
            [0.0, fy, cy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )


def intrinsics_from_vertical_fov(width: int, height: int, fov_deg: float) -> np.ndarray:
    """Build centered OpenCV intrinsics from a single vertical FoV in degrees."""
    fovy = math.radians(float(fov_deg))
    aspect = float(width) / float(max(height, 1))
    fovx = 2.0 * math.atan(math.tan(fovy / 2.0) * aspect)
    return intrinsics_from_fov(width=width, height=height, fovx=fovx, fovy=fovy)


def scale_intrinsics_for_resolution(
    K: np.ndarray,
    source_height: int,
    source_width: int,
    target_height: int,
    target_width: int,
) -> np.ndarray:
    K_scaled = np.asarray(K, dtype=np.float32).copy().reshape(3, 3)
    scale_x = float(target_width) / float(max(source_width, 1))
    scale_y = float(target_height) / float(max(source_height, 1))
    K_scaled[0, 0] *= scale_x
    K_scaled[0, 2] *= scale_x
    K_scaled[1, 1] *= scale_y
    K_scaled[1, 2] *= scale_y
    return K_scaled


def backproject_depth_mask_to_points(
    depth_map: np.ndarray,
    mask: np.ndarray,
    K: np.ndarray,
    max_points: int = 4096,
) -> np.ndarray:
    mask_bool = np.asarray(mask > 0, dtype=bool)
    depth = np.asarray(depth_map, dtype=np.float32)
    ys, xs = np.where(mask_bool & (depth > 1e-4))
    if len(xs) == 0:
        return np.zeros((0, 3), dtype=np.float32)
    z = depth[ys, xs]
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    x = (xs.astype(np.float32) - cx) * z / max(fx, 1e-8)
    y = (ys.astype(np.float32) - cy) * z / max(fy, 1e-8)
    points = np.stack([x, y, z], axis=1).astype(np.float32)
    if max_points is not None and len(points) > int(max_points):
        idx = np.linspace(0, len(points) - 1, num=int(max_points), dtype=np.int64)
        points = points[idx]
    return points


def projection_matrix_from_intrinsics(
    camera_intrinsics: np.ndarray,
    height: int,
    width: int,
    znear: float,
    zfar: float,
    window_coords: str = "y_down",
) -> np.ndarray:
    """Convert OpenCV intrinsics to a row-major OpenGL projection matrix."""
    camera_intrinsics = np.asarray(camera_intrinsics, dtype=np.float32).reshape(3, 3)
    height = int(height)
    width = int(width)
    znear = float(znear)
    zfar = float(zfar)

    depth = float(zfar - znear)
    q = -(zfar + znear) / depth
    qn = -2.0 * (zfar * znear) / depth

    if window_coords == "y_up":
        proj = np.array(
            [
                [2.0 * camera_intrinsics[0, 0] / width, -2.0 * camera_intrinsics[0, 1] / width, (-2.0 * camera_intrinsics[0, 2] + width) / width, 0.0],
                [0.0, -2.0 * camera_intrinsics[1, 1] / height, (-2.0 * camera_intrinsics[1, 2] + height) / height, 0.0],
                [0.0, 0.0, q, qn],
                [0.0, 0.0, -1.0, 0.0],
            ],
            dtype=np.float32,
        )
    elif window_coords == "y_down":
        proj = np.array(
            [
                [2.0 * camera_intrinsics[0, 0] / width, -2.0 * camera_intrinsics[0, 1] / width, (-2.0 * camera_intrinsics[0, 2] + width) / width, 0.0],
                [0.0, 2.0 * camera_intrinsics[1, 1] / height, (2.0 * camera_intrinsics[1, 2] - height) / height, 0.0],
                [0.0, 0.0, q, qn],
                [0.0, 0.0, -1.0, 0.0],
            ],
            dtype=np.float32,
        )
    else:
        raise ValueError(f"Unsupported window_coords: {window_coords}")
    return proj


@dataclass(frozen=True)
class Camera:
    """Unified camera object used by rendering and optimization code."""

    camera_intrinsics: np.ndarray
    world_view_transform: np.ndarray
    width: int
    height: int
    znear: float = 0.01
    zfar: float = 100.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "camera_intrinsics", np.asarray(self.camera_intrinsics, dtype=np.float32).reshape(3, 3))
        object.__setattr__(self, "world_view_transform", np.asarray(self.world_view_transform, dtype=np.float32).reshape(4, 4))
        object.__setattr__(self, "width", int(self.width))
        object.__setattr__(self, "height", int(self.height))
        object.__setattr__(self, "znear", float(self.znear))
        object.__setattr__(self, "zfar", float(self.zfar))

    @property
    def rotation(self) -> np.ndarray:
        return self.world_view_transform[:3, :3]

    @property
    def translation(self) -> np.ndarray:
        return self.world_view_transform[:3, 3]

    @property
    def projection_matrix(self) -> np.ndarray:
        return projection_matrix_from_intrinsics(
            camera_intrinsics=self.camera_intrinsics,
            height=self.height,
            width=self.width,
            znear=self.znear,
            zfar=self.zfar,
        )

    @property
    def full_proj_transform(self) -> np.ndarray:
        return (self.projection_matrix @ GLCAM_IN_CVCAM @ self.world_view_transform).astype(np.float32)

    @property
    def camera_to_world(self) -> np.ndarray:
        return np.linalg.inv(self.world_view_transform).astype(np.float32)

    @property
    def camera_center(self) -> np.ndarray:
        return self.camera_to_world[:3, 3]

    def with_resolution(self, width: int, height: int) -> "Camera":
        return Camera(
            camera_intrinsics=self.camera_intrinsics,
            world_view_transform=self.world_view_transform,
            width=width,
            height=height,
            znear=self.znear,
            zfar=self.zfar,
        )

    def project(self, points_world: np.ndarray) -> np.ndarray:
        return project_points(points_world, self.camera_intrinsics, self.world_view_transform)


def identity_world_view_transform() -> np.ndarray:
    return np.eye(4, dtype=np.float32)


def make_image_camera(
    *,
    camera_intrinsics: np.ndarray,
    width: int,
    height: int,
    znear: float = 0.01,
    zfar: float = 100.0,
) -> Camera:
    """Build a camera whose view transform is identity (geometry already in camera space)."""
    return Camera(
        camera_intrinsics=camera_intrinsics,
        world_view_transform=identity_world_view_transform(),
        width=width,
        height=height,
        znear=znear,
        zfar=zfar,
    )


def auto_camera_from_bbox(
    bbox_min: np.ndarray,
    bbox_max: np.ndarray,
    width: int,
    height: int,
    distance: Optional[float] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a centered OpenCV camera that frames one axis-aligned bbox in camera space."""
    extent = np.asarray(bbox_max, dtype=np.float32) - np.asarray(bbox_min, dtype=np.float32)
    max_extent = float(np.max(extent))
    center = 0.5 * (np.asarray(bbox_min, dtype=np.float32) + np.asarray(bbox_max, dtype=np.float32))
    focal = max(int(width), int(height)) * 1.15
    z_offset = float(distance) if distance is not None else max(2.2, 2.8 * max_extent)
    translation = np.array([-center[0], -center[1], z_offset - center[2]], dtype=np.float32)
    K = np.array(
        [[focal, 0.0, width / 2.0], [0.0, focal, height / 2.0], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    return K, translation


def yaw_rotation_sapien_z_up(angle_deg: float) -> np.ndarray:
    """Yaw rotation in SAPIEN's z-up world convention."""
    angle = float(np.deg2rad(angle_deg))
    c = float(np.cos(angle))
    s = float(np.sin(angle))
    return np.array(
        [
            [c, -s, 0.0],
            [s, c, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )


def rotate_around_center(
    center: np.ndarray,
    translation: np.ndarray,
    rotation: Optional[np.ndarray],
) -> tuple[np.ndarray, Optional[np.ndarray]]:
    """Rotate a rigid transform around an explicit world-space center point."""
    center = np.asarray(center, dtype=np.float32).reshape(3)
    translation = np.asarray(translation, dtype=np.float32).reshape(3)
    if rotation is None:
        return translation, None
    rotation = np.asarray(rotation, dtype=np.float32).reshape(3, 3)
    rotated_translation = translation + center - rotation @ center
    return rotated_translation.astype(np.float32), rotation.astype(np.float32)


def world_to_camera_cv(
    translation: np.ndarray,
    rotation: Optional[np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Convert a SAPIEN z-up world transform into an OpenCV camera transform."""
    translation = np.asarray(translation, dtype=np.float32).reshape(3)
    world_rotation = (
        np.eye(3, dtype=np.float32)
        if rotation is None
        else np.asarray(rotation, dtype=np.float32).reshape(3, 3)
    )
    camera_rotation = SAPIEN_WORLD_TO_CAMERA_CV @ world_rotation
    camera_translation = translation @ SAPIEN_WORLD_TO_CAMERA_CV.T
    return camera_translation.astype(np.float32), camera_rotation.astype(np.float32)


def orbit_to_camera_pose(
    *,
    width: int,
    height: int,
    fov_deg: float,
    elev: float,
    azim: float,
    distance: float,
    center: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build intrinsics + world-view transform for an orbit camera in OpenCV convention."""
    center_np = np.zeros(3, dtype=np.float32) if center is None else np.asarray(center, dtype=np.float32).reshape(3)
    az_rad = math.radians(float(azim))
    el_rad = math.radians(float(elev))

    camera_position = np.array(
        [
            center_np[0] + float(distance) * math.cos(el_rad) * math.sin(az_rad),
            center_np[1] + float(distance) * math.sin(el_rad),
            center_np[2] + float(distance) * math.cos(el_rad) * math.cos(az_rad),
        ],
        dtype=np.float32,
    )

    z_axis = camera_position - center_np
    z_axis = z_axis / np.linalg.norm(z_axis)
    up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    x_axis = np.cross(up, z_axis)
    x_axis = x_axis / np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)

    camera_to_world = np.eye(4, dtype=np.float32)
    camera_to_world[:3, 0] = x_axis
    camera_to_world[:3, 1] = y_axis
    camera_to_world[:3, 2] = z_axis
    camera_to_world[:3, 3] = camera_position
    world_view_transform = np.linalg.inv(camera_to_world).astype(np.float32)

    camera_intrinsics = intrinsics_from_vertical_fov(width=width, height=height, fov_deg=fov_deg)
    return camera_intrinsics, world_view_transform


def make_orbit_camera(
    *,
    width: int,
    height: int,
    fov_deg: float,
    elev: float,
    azim: float,
    distance: float,
    center: Optional[np.ndarray] = None,
    znear: float = 0.01,
    zfar: float = 100.0,
) -> Camera:
    camera_intrinsics, world_view_transform = orbit_to_camera_pose(
        width=width,
        height=height,
        fov_deg=fov_deg,
        elev=elev,
        azim=azim,
        distance=distance,
        center=center,
    )
    return Camera(
        camera_intrinsics=camera_intrinsics,
        world_view_transform=world_view_transform,
        width=width,
        height=height,
        znear=znear,
        zfar=zfar,
    )


def adaptive_orbit_distance_from_bounds(
    *,
    T_c2w: torch.Tensor,
    center_world: torch.Tensor,
    bounds_min_world: torch.Tensor,
    bounds_max_world: torch.Tensor,
    K: torch.Tensor,
    width: int,
    height: int,
    framing_scale: float = 1.2,
    up_axis: str = "y",
) -> float:
    """Estimate an orbit-camera distance that keeps the full world-space bounds in frame."""

    extents = 0.5 * torch.clamp(bounds_max_world - bounds_min_world, min=0.0)
    if str(up_axis).strip().lower() == "z":
        horiz_radius = float(torch.linalg.norm(extents[[0, 1]]).item())
        vert_half = float(extents[2].item())
    else:
        horiz_radius = float(torch.linalg.norm(extents[[0, 2]]).item())
        vert_half = float(extents[1].item())
    sphere_radius = float(torch.linalg.norm(extents).item())

    fx = max(float(K[0, 0].item()), 1e-4)
    fy = max(float(K[1, 1].item()), 1e-4)
    hfov = 2.0 * np.arctan(float(width) / (2.0 * fx))
    vfov = 2.0 * np.arctan(float(height) / (2.0 * fy))
    min_half_fov = max(min(hfov, vfov) * 0.5, 1e-4)

    req_h = horiz_radius / max(np.tan(hfov * 0.5), 1e-4)
    req_v = vert_half / max(np.tan(vfov * 0.5), 1e-4)
    req_sphere = sphere_radius / max(np.sin(min_half_fov), 1e-4)
    target_distance = float(framing_scale) * max(req_h, req_v, req_sphere, 1e-3)
    base_distance = float(torch.linalg.norm(T_c2w[:3, 3] - center_world).item())
    return max(base_distance, target_distance)


def yaw_orbit_camera(
    T_c2w: torch.Tensor,
    center_world: torch.Tensor,
    yaw_deg: float,
    target_distance: float | None = None,
    up_axis: str = "y",
    elevation_scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build a yawed OpenCV look-at camera around a world-space center.

    The camera center is obtained by rotating the reference camera center around
    the requested world-up axis.  The orientation is then rebuilt to look exactly
    at ``center_world`` instead of inheriting the source camera's pitch/roll.
    This keeps the side views centered on the interaction volume.
    """

    C_world = T_c2w[:3, 3]
    base_offset = C_world - center_world
    up_axis_name = str(up_axis).strip().lower()
    up_index = 2 if up_axis_name == "z" else 1
    base_offset = base_offset.clone()
    base_offset[up_index] = base_offset[up_index] * float(elevation_scale)
    base_distance = float(torch.linalg.norm(base_offset).item())
    if target_distance is not None and np.isfinite(float(target_distance)) and float(target_distance) > 1e-6 and base_distance > 1e-8:
        base_offset = base_offset * (float(target_distance) / base_distance)
    if up_axis_name == "z":
        yaw = torch.tensor([0.0, 0.0, np.deg2rad(yaw_deg)], dtype=torch.float32, device=T_c2w.device)
        world_up = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float32, device=T_c2w.device)
    else:
        yaw = torch.tensor([0.0, np.deg2rad(yaw_deg), 0.0], dtype=torch.float32, device=T_c2w.device)
        world_up = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float32, device=T_c2w.device)
    R_yaw = aa2mat(yaw.unsqueeze(0))[0]
    C_new = center_world + R_yaw @ base_offset

    forward = center_world - C_new
    forward = forward / torch.clamp(torch.linalg.norm(forward), min=1.0e-8)
    right = torch.cross(forward, world_up, dim=0)
    if float(torch.linalg.norm(right).item()) < 1.0e-8:
        # Degenerate top-down/bottom-up view: choose a stable horizontal right axis.
        right = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float32, device=T_c2w.device)
    else:
        right = right / torch.clamp(torch.linalg.norm(right), min=1.0e-8)
    down = torch.cross(forward, right, dim=0)
    down = down / torch.clamp(torch.linalg.norm(down), min=1.0e-8)

    R_c2w_new = torch.stack([right, down, forward], dim=1)
    R_w2c_new = R_c2w_new.T
    t_w2c_new = -R_w2c_new @ C_new
    return R_w2c_new, t_w2c_new


def build_nvdiffrast_mvp_from_camera(camera: Camera) -> np.ndarray:
    """Build world-space -> clip transform for nvdiffrast from a Camera object."""
    return camera.full_proj_transform.astype(np.float32)


def build_nvdiffrast_mvp_from_K(
    camera_intrinsics: np.ndarray,
    height: int,
    width: int,
    znear: float = 0.01,
    zfar: float = 100.0,
) -> np.ndarray:
    """Legacy helper for camera-space geometry: projection only, no extra view transform."""
    projection = projection_matrix_from_intrinsics(
        camera_intrinsics=camera_intrinsics,
        height=height,
        width=width,
        znear=znear,
        zfar=zfar,
    )
    return (projection @ GLCAM_IN_CVCAM).astype(np.float32)


def transform_world_points(points: np.ndarray, world_view_transform: np.ndarray) -> np.ndarray:
    """Transform world-space points to OpenCV camera coordinates."""
    points = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    world_view_transform = np.asarray(world_view_transform, dtype=np.float32).reshape(4, 4)
    ones = np.ones((points.shape[0], 1), dtype=np.float32)
    hom = np.concatenate([points, ones], axis=1)
    camera_points = hom @ world_view_transform.T
    return camera_points[:, :3]


def project_points_opencv(points_camera: np.ndarray, camera_intrinsics: np.ndarray) -> np.ndarray:
    """Project camera-space points to image pixels using OpenCV intrinsics."""
    points_camera = np.asarray(points_camera, dtype=np.float64).reshape(-1, 3)
    camera_intrinsics = np.asarray(camera_intrinsics, dtype=np.float64).reshape(3, 3)
    depth = np.clip(points_camera[:, 2], 1e-8, None)
    u = camera_intrinsics[0, 0] * (points_camera[:, 0] / depth) + camera_intrinsics[0, 2]
    v = camera_intrinsics[1, 1] * (points_camera[:, 1] / depth) + camera_intrinsics[1, 2]
    return np.stack([u, v], axis=-1).astype(np.float32)


def project_points(points_world: np.ndarray, camera_intrinsics: np.ndarray, world_view_transform: np.ndarray) -> np.ndarray:
    points_camera = transform_world_points(points_world, world_view_transform)
    return project_points_opencv(points_camera, camera_intrinsics)


def bbox_from_projected_points(points_2d: np.ndarray, height: int, width: int) -> Optional[Tuple[float, float, float, float]]:
    """Return x0, y0, x1, y1 for in-frame projected points."""
    points_2d = np.asarray(points_2d, dtype=np.float32).reshape(-1, 2)
    if points_2d.size == 0:
        return None

    valid = (
        np.isfinite(points_2d[:, 0]) & np.isfinite(points_2d[:, 1]) &
        (points_2d[:, 0] >= 0) & (points_2d[:, 0] < width) &
        (points_2d[:, 1] >= 0) & (points_2d[:, 1] < height)
    )
    if not np.any(valid):
        return None

    points_2d = points_2d[valid]
    return float(points_2d[:, 0].min()), float(points_2d[:, 1].min()), float(points_2d[:, 0].max()), float(points_2d[:, 1].max())


def make_pytorch3d_camera(camera: Camera, device: torch.device) -> PerspectiveCameras:
    """Build a PyTorch3D camera that matches the unified Camera object."""
    camera_intrinsics = torch.as_tensor(camera.camera_intrinsics, dtype=torch.float32, device=device).unsqueeze(0)
    rotation = torch.as_tensor(camera.rotation, dtype=torch.float32, device=device).unsqueeze(0)
    translation = torch.as_tensor(camera.translation, dtype=torch.float32, device=device).unsqueeze(0)
    image_size = torch.tensor([[camera.height, camera.width]], dtype=torch.float32, device=device)
    return cameras_from_opencv_projection(
        R=rotation,
        tvec=translation,
        camera_matrix=camera_intrinsics,
        image_size=image_size,
    )


def camera_from_numpy(camera_intrinsics: np.ndarray, height: int, width: int, device: torch.device) -> PerspectiveCameras:
    camera = Camera(
        camera_intrinsics=camera_intrinsics,
        world_view_transform=identity_world_view_transform(),
        width=width,
        height=height,
    )
    return make_pytorch3d_camera(camera, device=device)
