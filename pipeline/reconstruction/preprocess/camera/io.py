"""Read and write the canonical preprocess camera artifact."""

from __future__ import annotations

import json
import hashlib
from pathlib import Path
from typing import Any

import numpy as np


def camera_dir(video_dir: str | Path) -> Path:
    return Path(video_dir).expanduser().resolve() / "camera"


def camera_meta_path(video_dir: str | Path) -> Path:
    return camera_dir(video_dir) / "meta.json"


def frame0_geometry_path(video_dir: str | Path) -> Path:
    return camera_dir(video_dir) / "frame0_geometry.npz"


def load_camera_meta(video_dir: str | Path) -> dict[str, Any]:
    path = camera_meta_path(video_dir)
    return json.loads(path.read_text(encoding="utf-8"))


def _load_existing_or_new(video_dir: str | Path) -> dict[str, Any]:
    path = camera_meta_path(video_dir)
    if path.is_file():
        return load_camera_meta(video_dir)
    return {}


def _write_camera_meta(video_dir: str | Path, result: dict[str, Any]) -> Path:
    path = camera_meta_path(video_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return path


def _require_fixed_K(K_fullimg: np.ndarray, *, name: str) -> np.ndarray:
    K = np.asarray(K_fullimg, dtype=np.float32)
    if K.shape != (3, 3):
        raise RuntimeError(f"{name} must be one fixed (3,3) camera matrix, got {K.shape}")
    return K.astype(np.float32, copy=False)


def write_camera_intrinsics(
    video_dir: str | Path,
    *,
    source: str,
    producer: str,
    K_fullimg: np.ndarray,
    image_height: int,
    image_width: int,
    num_frames: int,
) -> Path:
    if int(image_height) <= 0 or int(image_width) <= 0:
        raise RuntimeError(f"Invalid camera image size: {(image_width, image_height)}")
    if int(num_frames) <= 0:
        raise RuntimeError(f"Invalid camera num_frames: {num_frames}")
    K = _require_fixed_K(K_fullimg, name="camera intrinsics K_fullimg")
    payload = _load_existing_or_new(video_dir)
    payload["image_height"] = int(image_height)
    payload["image_width"] = int(image_width)
    payload["num_frames"] = int(num_frames)
    payload["intrinsics"] = {
        "source": str(source),
        "producer": str(producer),
        "convention": "opencv",
        "units": "pixels",
        "frame_policy": "fixed_first_frame",
        "K_fullimg": K.tolist(),
    }
    return _write_camera_meta(video_dir, payload)


def write_camera_extrinsics(
    video_dir: str | Path,
    *,
    source: str,
    producer: str,
    T_c2w: np.ndarray,
    T_w2c: np.ndarray,
) -> Path:
    payload = load_camera_meta(video_dir)
    T_c2w_arr = np.asarray(T_c2w, dtype=np.float32).reshape(4, 4)
    T_w2c_arr = np.asarray(T_w2c, dtype=np.float32).reshape(4, 4)
    payload["extrinsics"] = {
        "source": str(source),
        "producer": str(producer),
        "convention": "opencv_camera_to_world_zup",
        "T_c2w": T_c2w_arr.tolist(),
        "T_w2c": T_w2c_arr.tolist(),
    }
    return _write_camera_meta(video_dir, payload)


def write_camera_robocasa_ground_plane(video_dir: str | Path, *, normal: np.ndarray, offset: float) -> Path:
    """Store the known RoboCasa floor in the camera coordinates used by recon."""
    payload = load_camera_meta(video_dir)
    if "scene" not in payload:
        payload["scene"] = {}
    payload["scene"]["ground_plane"] = {
        "frame": "camera", "normal": np.asarray(normal, dtype=np.float32).reshape(3).tolist(),
        "offset": float(offset), "source": "robocasa",
    }
    return _write_camera_meta(video_dir, payload)


def _as_gravity_transform(value: np.ndarray, *, name: str) -> np.ndarray:
    """Validate one direction-only gravity transform."""
    transform = np.asarray(value, dtype=np.float64)
    if transform.shape != (4, 4) or not np.isfinite(transform).all():
        raise RuntimeError(f"{name} must be a finite (4,4) transform, got {transform.shape}")
    if not np.allclose(transform[3], [0.0, 0.0, 0.0, 1.0], atol=2.0e-6, rtol=0.0):
        raise RuntimeError(f"{name} has an invalid homogeneous row")
    rotation = transform[:3, :3]
    if not np.allclose(rotation @ rotation.T, np.eye(3), atol=2.0e-5, rtol=0.0):
        raise RuntimeError(f"{name} rotation is not orthonormal")
    if not np.isclose(np.linalg.det(rotation), 1.0, atol=2.0e-5, rtol=0.0):
        raise RuntimeError(f"{name} rotation must have determinant +1")
    if not np.allclose(transform[:3, 3], 0.0, atol=2.0e-6, rtol=0.0):
        raise RuntimeError(f"{name} must be translation-free")
    return transform.astype(np.float32)


def _normalized_raw_plane(raw_plane: dict[str, Any]) -> dict[str, Any]:
    """Validate one observed camera-space plane retained only as provenance."""
    if raw_plane.get("frame") != "camera":
        raise RuntimeError("raw gravity plane must use frame='camera'")
    normal = np.asarray(raw_plane.get("normal"), dtype=np.float64).reshape(3)
    offset = float(raw_plane.get("offset"))
    norm = float(np.linalg.norm(normal))
    if not np.isfinite(normal).all() or not np.isfinite(offset) or norm < 1.0e-8:
        raise RuntimeError("raw gravity plane must have finite non-zero normal and finite offset")
    normalized = dict(raw_plane)
    normalized["normal"] = (normal / norm).astype(float).tolist()
    normalized["offset"] = offset / norm
    return normalized


def write_camera_gravity_frame(
    video_dir: str | Path,
    *,
    source: str,
    producer: str,
    T_c2w: np.ndarray,
    T_w2c: np.ndarray,
    raw_plane_key: str | None,
    raw_plane: dict[str, Any] | None,
) -> Path:
    """Atomically write the formal, direction-only gravity frame.

    ``raw_plane`` is an observed ground/table plane kept for provenance only;
    its offset never enters the transform or defines the human floor.  A new
    gravity direction invalidates the previous final human-floor metadata.
    """
    valid_raw_keys = {"depth_ground_plane", "table_plane"}
    if raw_plane_key not in valid_raw_keys | {None}:
        raise RuntimeError(f"Unsupported raw gravity plane key: {raw_plane_key!r}")
    if (raw_plane_key is None) != (raw_plane is None):
        raise RuntimeError("raw_plane_key and raw_plane must either both be set or both be absent")
    c2w = _as_gravity_transform(T_c2w, name="gravity T_c2w")
    w2c = _as_gravity_transform(T_w2c, name="gravity T_w2c")
    if not np.allclose(c2w @ w2c, np.eye(4), atol=2.0e-5, rtol=0.0):
        raise RuntimeError("gravity T_c2w and T_w2c must be mutual inverses")

    payload = load_camera_meta(video_dir)
    scene = payload.setdefault("scene", {})
    if not isinstance(scene, dict):
        raise RuntimeError("camera/meta.json scene must be an object")
    scene.pop("ground_plane", None)
    scene.pop("ground_plane_alignment", None)
    scene.pop("depth_ground_plane", None)
    scene.pop("table_plane", None)
    if raw_plane is not None:
        scene[str(raw_plane_key)] = _normalized_raw_plane(raw_plane)
    payload["extrinsics"] = {
        "source": str(source),
        "producer": str(producer),
        "convention": "opencv_camera_to_world_zup",
        "T_c2w": c2w.tolist(),
        "T_w2c": w2c.tolist(),
    }
    return _write_camera_meta(video_dir, payload)


def write_camera_ground_plane(
    video_dir: str | Path,
    *,
    normal: np.ndarray,
    offset: float,
    source: str,
    fit_summary: dict[str, Any],
) -> Path:
    """Write a raw depth ground-plane observation.

    This observation determines only a gravity normal upstream.  The final
    human floor is written later by ``write_camera_human_anchored_ground_plane``
    from visible, static sole support; a depth-plane offset is never promoted
    to that final floor.
    """
    normal_arr = np.asarray(normal, dtype=np.float32).reshape(3)
    if not np.isfinite(normal_arr).all() or not np.isfinite(float(offset)):
        raise RuntimeError("ground plane must have finite normal and offset")
    norm = float(np.linalg.norm(normal_arr))
    if norm < 1.0e-8:
        raise RuntimeError("ground plane normal must be non-zero")
    payload = load_camera_meta(video_dir)
    scene = payload.setdefault("scene", {})
    if not isinstance(scene, dict):
        raise RuntimeError("camera/meta.json scene must be an object")
    raw_plane = {
        "frame": "camera",
        "normal": (normal_arr / norm).tolist(),
        "offset": float(offset) / norm,
        "source": str(source),
        "fit_summary": fit_summary,
    }
    # A fresh raw observation invalidates any old human-anchored floor, but it
    # does not itself define that floor.
    scene["depth_ground_plane"] = raw_plane
    scene.pop("ground_plane", None)
    scene.pop("ground_plane_alignment", None)
    return _write_camera_meta(video_dir, payload)


def ground_plane_sha256(plane: dict[str, Any]) -> str:
    """Return a stable hash for the geometric camera-plane fields only."""
    canonical = {
        "frame": str(plane["frame"]),
        "normal": [float(value) for value in plane["normal"]],
        "offset": float(plane["offset"]),
    }
    return hashlib.sha256(
        json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def write_camera_human_anchored_ground_plane(
    video_dir: str | Path,
    *,
    normal: np.ndarray,
    offset: float,
    alignment: dict[str, Any],
) -> Path:
    """Write the final human-anchored floor without depending on a raw plane.

    ``normal`` and ``offset`` are camera-frame coefficients of the floor
    recovered from human sole support in a gravity-aligned world.  A raw depth
    floor or table observation may coexist in ``scene`` for provenance, but is
    neither required nor modified here.
    """
    normal_arr = np.asarray(normal, dtype=np.float32).reshape(3)
    norm = float(np.linalg.norm(normal_arr))
    if not np.isfinite(normal_arr).all() or not np.isfinite(float(offset)) or norm < 1.0e-8:
        raise RuntimeError("human-anchored ground plane must be finite and non-zero")
    payload = load_camera_meta(video_dir)
    scene = payload.setdefault("scene", {})
    if not isinstance(scene, dict):
        raise RuntimeError("camera/meta.json scene must be an object")
    if not isinstance(scene.get("depth_ground_plane"), dict):
        legacy_plane = scene.get("ground_plane")
        if isinstance(legacy_plane, dict):
            # Historical caches used ground_plane for the raw depth result.
            # Preserve that evidence before replacing it with the final human
            # floor; new gravity-frame outputs do not enter this migration.
            scene["depth_ground_plane"] = dict(legacy_plane)
    final_normal = normal_arr / norm
    final_plane = {
        "frame": "camera",
        "normal": final_normal.tolist(),
        "offset": float(offset) / norm,
        "source": "human_anchored_four_point_v1",
    }
    scene["ground_plane"] = final_plane
    scene["ground_plane_alignment"] = dict(alignment)
    scene["ground_plane_alignment"]["final_ground_plane_sha256"] = ground_plane_sha256(final_plane)
    return _write_camera_meta(video_dir, payload)


def load_frame0_geometry(video_dir: str | Path) -> dict[str, np.ndarray]:
    path = frame0_geometry_path(video_dir)
    if not path.is_file():
        raise FileNotFoundError(f"Camera frame-0 geometry not found: {path}")
    with np.load(str(path), allow_pickle=False) as data:
        return {key: np.asarray(data[key]) for key in data.files}
