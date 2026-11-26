"""One plane convention shared by scene preprocessing and object initialization.

Planes use the equation ``normal @ point = offset``.  The normal is always unit
length, so signed heights are expressed in metres.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch


@dataclass(frozen=True)
class Plane:
    normal: np.ndarray
    offset: float

    def __post_init__(self) -> None:
        normal = np.asarray(self.normal, dtype=np.float64).reshape(3)
        norm = float(np.linalg.norm(normal))
        if not np.isfinite(normal).all() or not np.isfinite(self.offset) or norm < 1.0e-8:
            raise RuntimeError("Plane requires a finite, non-zero normal and finite offset")
        object.__setattr__(self, "normal", (normal / norm).astype(np.float32))
        object.__setattr__(self, "offset", float(self.offset) / norm)

    @classmethod
    def from_camera_to_world(
        cls,
        T_c2w: np.ndarray,
        *,
        ground_z: float = 0.0,
    ) -> "Plane":
        """Return the camera-space plane mapped to ``world z = ground_z``."""
        transform = np.asarray(T_c2w, dtype=np.float64).reshape(4, 4)
        return cls(
            normal=transform[2, :3],
            offset=float(ground_z) - float(transform[2, 3]),
        )

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "Plane":
        return cls(normal=np.asarray(payload["normal"], dtype=np.float32), offset=payload["offset"])

    def as_dict(self) -> dict[str, Any]:
        return {
            "equation": "normal_dot_point_equals_offset",
            "normal": self.normal.tolist(),
            "offset": float(self.offset),
        }

    def transformed(self, transform: np.ndarray) -> "Plane":
        """Transform this plane with the same source-to-target transform as its points."""
        matrix = np.asarray(transform, dtype=np.float64).reshape(4, 4)
        coefficients = np.concatenate(
            [self.normal.astype(np.float64), np.asarray([-self.offset], dtype=np.float64)]
        )
        transformed = np.linalg.inv(matrix).T @ coefficients
        return Plane(normal=transformed[:3], offset=-float(transformed[3]))

    def camera_to_z_up_world(self) -> np.ndarray:
        """Build a legacy transform that maps this plane to world ``z=0``.

        New gravity-frame code must use :func:`gravity_rotation_from_camera_up`
        instead.  This legacy helper intentionally retains the plane offset for
        old cache migration utilities that need to map a *specific* plane to
        world zero.
        """
        transform = gravity_rotation_from_camera_up(self.normal)
        transform[2, 3] = np.float32(-self.offset)
        return transform

    def signed_height(self, points: np.ndarray) -> np.ndarray:
        values = np.asarray(points, dtype=np.float64)
        return values @ self.normal.astype(np.float64) - float(self.offset)



def _read_mask(path: Path) -> np.ndarray:
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(f"Ground-plane mask not found: {path}")
    return mask


def depth_to_camera_points(depth: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Back-project one camera-Z depth image to an OpenCV camera-space point image."""
    values = np.asarray(depth, dtype=np.float32)
    if values.ndim != 2:
        raise RuntimeError(f"Depth must have shape (H,W), got {values.shape}")
    intrinsics = np.asarray(K, dtype=np.float64).reshape(3, 3)
    height, width = values.shape
    ys, xs = np.indices((height, width), dtype=np.float32)
    points = np.empty((height, width, 3), dtype=np.float32)
    points[..., 2] = values
    points[..., 0] = (xs - float(intrinsics[0, 2])) * values / float(intrinsics[0, 0])
    points[..., 1] = (ys - float(intrinsics[1, 2])) * values / float(intrinsics[1, 1])
    return points


def gravity_rotation_from_camera_up(normal_cam: np.ndarray) -> np.ndarray:
    """Return a pure camera-to-world rotation whose world +Z is ``normal_cam``.

    The input is the direction that should become world up, expressed in the
    camera frame.  Its observed plane offset is deliberately not an argument:
    gravity direction and human-floor height are separate gauges.
    """
    z_axis = np.asarray(normal_cam, dtype=np.float64).reshape(3)
    z_norm = float(np.linalg.norm(z_axis))
    if not np.isfinite(z_axis).all() or z_norm < 1.0e-8:
        raise RuntimeError("camera up normal must be finite and non-zero")
    z_axis /= z_norm
    x_hint = np.asarray([1.0, 0.0, 0.0], dtype=np.float64)
    x_axis = x_hint - z_axis * float(x_hint @ z_axis)
    if float(np.linalg.norm(x_axis)) < 1.0e-6:
        x_hint = np.asarray([0.0, 0.0, 1.0], dtype=np.float64)
        x_axis = x_hint - z_axis * float(x_hint @ z_axis)
    x_axis /= max(float(np.linalg.norm(x_axis)), 1.0e-8)
    y_axis = np.cross(z_axis, x_axis)
    y_axis /= max(float(np.linalg.norm(y_axis)), 1.0e-8)

    transform = np.eye(4, dtype=np.float32)
    transform[:3, :3] = np.stack([x_axis, y_axis, z_axis], axis=0).astype(np.float32)
    if not np.allclose(transform[:3, 3], 0.0, atol=0.0):
        raise AssertionError("gravity rotation unexpectedly contains translation")
    return transform


def _resized_binary_mask(mask: np.ndarray, *, shape_hw: tuple[int, int], name: str) -> np.ndarray:
    values = np.asarray(mask)
    if values.ndim != 2:
        raise RuntimeError(f"{name} must be two-dimensional, got {values.shape}")
    if values.shape != shape_hw:
        values = cv2.resize(values, (shape_hw[1], shape_hw[0]), interpolation=cv2.INTER_NEAREST)
    return values > 0


def fit_masked_depth_plane(
    points: np.ndarray,
    excluded_mask: np.ndarray,
    candidate_mask: np.ndarray,
    *,
    n_iter: int = 2000,
    dist_thresh: float = 0.03,
    max_points: int = 120000,
    seed: int = 42,
) -> tuple[Plane, dict[str, Any]]:
    """Fit one camera-space plane from masked metric-depth points.

    ``candidate_mask`` selects candidate plane pixels and ``excluded_mask``
    removes pixels such as the inferred human.  The function is deliberately
    agnostic to whether that plane is a floor, table, or another support
    surface.  It returns geometry only: a camera-space :class:`Plane` and
    fitting provenance.  It never constructs or writes a world transform.
    """
    points_arr = np.asarray(points, dtype=np.float32)
    if points_arr.ndim != 3 or points_arr.shape[-1] != 3:
        raise RuntimeError(f"depth points must have shape (H,W,3), got {points_arr.shape}")
    if int(n_iter) <= 0 or float(dist_thresh) <= 0.0 or int(max_points) < 3:
        raise RuntimeError("plane RANSAC requires positive iterations, threshold, and at least three points")
    height, width = points_arr.shape[:2]
    excluded = _resized_binary_mask(excluded_mask, shape_hw=(height, width), name="excluded_mask")
    candidates = _resized_binary_mask(candidate_mask, shape_hw=(height, width), name="candidate_mask")
    flat_points = points_arr.reshape(-1, 3)
    keep = candidates.reshape(-1) & ~excluded.reshape(-1)
    keep &= np.isfinite(flat_points).all(axis=1)
    keep &= (flat_points[:, 2] > 0.05) & (flat_points[:, 2] < 20.0)
    fit_points = flat_points[keep]
    if fit_points.shape[0] < 100:
        raise RuntimeError(f"Not enough masked depth points for plane fit: {fit_points.shape[0]}")

    rng = np.random.default_rng(int(seed))
    if fit_points.shape[0] > int(max_points):
        fit_points = fit_points[rng.choice(fit_points.shape[0], size=int(max_points), replace=False)]
    best_inliers = np.zeros(fit_points.shape[0], dtype=bool)
    for _ in range(int(n_iter)):
        sample = fit_points[rng.choice(fit_points.shape[0], size=3, replace=False)].astype(np.float64)
        normal = np.cross(sample[1] - sample[0], sample[2] - sample[0])
        norm = float(np.linalg.norm(normal))
        if norm < 1.0e-8:
            continue
        normal /= norm
        signed_offset = -float(normal @ sample[0])
        # Preserve the former D3D convention: the up normal points opposite
        # the camera-origin direction of a visible support plane.
        if signed_offset < 0.0:
            normal, signed_offset = -normal, -signed_offset
        inliers = np.abs(fit_points @ normal + signed_offset) < float(dist_thresh)
        if int(inliers.sum()) > int(best_inliers.sum()):
            best_inliers = inliers

    inlier_points = fit_points[best_inliers].astype(np.float64)
    if inlier_points.shape[0] < 30:
        raise RuntimeError(f"RANSAC found too few plane inliers: {inlier_points.shape[0]}")
    centroid = inlier_points.mean(axis=0)
    _, _, right_vectors = np.linalg.svd(inlier_points - centroid, full_matrices=False)
    normal = right_vectors[-1]
    signed_offset = -float(normal @ centroid)
    if signed_offset < 0.0:
        normal, signed_offset = -normal, -signed_offset
    normal /= max(float(np.linalg.norm(normal)), 1.0e-8)
    # ``Plane`` uses normal dot point = offset, whereas RANSAC above uses
    # normal dot point + signed_offset = 0.
    plane = Plane(normal=normal, offset=-signed_offset)
    residuals = np.abs(inlier_points @ normal + signed_offset)
    return plane, {
        "inlier_count": int(inlier_points.shape[0]),
        "total_points": int(fit_points.shape[0]),
        "residual_median_m": float(np.median(residuals)),
        "normal_cam": plane.normal.astype(float).tolist(),
        "offset_cam": float(plane.offset),
        "ransac_iterations": int(n_iter),
        "ransac_distance_threshold_m": float(dist_thresh),
        "ransac_seed": int(seed),
    }


def _ground_plane_input_paths(video_dir: Path) -> list[Path]:
    return [
        video_dir / "depth" / "depth.npy",
        video_dir / "camera" / "meta.json",
        video_dir / "masks" / "human" / "00000.png",
        video_dir / "masks" / "objects" / "full" / "00000.png",
        video_dir / "masks" / "ground" / "00000.png",
    ]


def fit_ground_plane(video_dir: Path) -> tuple[Plane, dict[str, Any]]:
    """Fit the complete floor plane in the exact metric gauge used downstream."""
    from pipeline.reconstruction.preprocess.camera.io import load_camera_meta
    required = _ground_plane_input_paths(video_dir)
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Aligned scene-plane inputs are missing: {missing}")
    depth_sequence = np.load(str(required[0]), mmap_mode="r")
    if depth_sequence.ndim != 3 or depth_sequence.shape[0] == 0:
        raise RuntimeError(f"Aligned depth must have shape (T,H,W), got {depth_sequence.shape}")
    camera = load_camera_meta(video_dir)
    K = np.asarray(camera["intrinsics"]["K_fullimg"], dtype=np.float32).reshape(3, 3)
    points = depth_to_camera_points(np.asarray(depth_sequence[0], dtype=np.float32), K)
    height, width = points.shape[:2]

    def resized_mask(path: Path) -> np.ndarray:
        mask = _read_mask(path)
        return (
            mask
            if mask.shape == (height, width)
            else cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
        )

    excluded = np.maximum(resized_mask(required[2]), resized_mask(required[3]))
    plane, summary = fit_masked_depth_plane(
        points,
        excluded,
        resized_mask(required[4]),
    )
    summary["depth_source"] = "aligned_metric_depth_frame0"
    return plane, summary


def write_ground_plane(video_dir: Path) -> Plane:
    """Fit the floor and store it at ``camera/meta.json:scene.ground_plane``."""
    video_dir = Path(video_dir).expanduser().resolve()
    plane, fit_summary = fit_ground_plane(video_dir)
    from pipeline.reconstruction.preprocess.camera.io import write_camera_ground_plane

    write_camera_ground_plane(
        video_dir,
        normal=plane.normal,
        offset=plane.offset,
        source="aligned_depth_frame0",
        fit_summary=fit_summary,
    )
    return plane


def load_ground_plane(video_dir: Path) -> Plane:
    """Read the final camera-frame floor used by downstream stages."""
    video_dir = Path(video_dir).expanduser().resolve()
    from pipeline.reconstruction.preprocess.camera.io import load_camera_meta

    payload = load_camera_meta(video_dir)
    scene = payload.get("scene")
    if not isinstance(scene, dict) or not isinstance(scene.get("ground_plane"), dict):
        raise FileNotFoundError(
            f"camera/meta.json scene.ground_plane is missing for {video_dir}. "
            "Run human depth alignment first."
        )
    ground_plane = scene["ground_plane"]
    if ground_plane.get("frame") != "camera":
        raise RuntimeError(
            "camera/meta.json scene.ground_plane.frame must be 'camera', got "
            f"{ground_plane.get('frame')!r}"
        )
    return Plane.from_dict(ground_plane)


def load_depth_ground_plane(video_dir: Path) -> Plane:
    """Read the immutable depth/mask plane used to establish the motion gauge.

    Legacy caches predate ``depth_ground_plane``; their sole ground plane is
    treated as the raw input so they can be migrated without rerunning depth.
    """
    video_dir = Path(video_dir).expanduser().resolve()
    from pipeline.reconstruction.preprocess.camera.io import load_camera_meta

    payload = load_camera_meta(video_dir)
    scene = payload.get("scene")
    if not isinstance(scene, dict):
        raise FileNotFoundError(f"camera/meta.json scene is missing for {video_dir}")
    depth_plane = scene.get("depth_ground_plane") or scene.get("ground_plane")
    if not isinstance(depth_plane, dict):
        raise FileNotFoundError(
            f"camera/meta.json depth ground plane is missing for {video_dir}. "
            "Run the frame-0 ground-plane stage first."
        )
    if depth_plane.get("frame") != "camera":
        raise RuntimeError(
            "camera/meta.json depth ground-plane frame must be 'camera', got "
            f"{depth_plane.get('frame')!r}"
        )
    return Plane.from_dict(depth_plane)
