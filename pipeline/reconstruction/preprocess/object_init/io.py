"""Persist the minimal object-initialization result."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import numpy as np


def load_object_init_result(video_dir: Path) -> dict:
    """Load the persisted object-initialization result."""
    path = Path(video_dir).expanduser().resolve() / "object_init" / "result.json"
    if not path.is_file():
        raise FileNotFoundError(f"Object-init result not found: {path}")
    result = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(result, dict):
        raise RuntimeError(f"Object-init result must be a JSON object: {path}")

    pose_shape = np.asarray(result["pose_cam"]).shape
    scale_shape = np.asarray(result["scale_xyz"]).shape
    support = result["support"]
    normal_shape = np.asarray(support["normal_cam"]).shape
    centroid_shape = np.asarray(support["centroid_cam"]).shape

    if pose_shape != (4, 4) or scale_shape != (3,):
        raise RuntimeError(
            f"Invalid object-init pose/scale shape at {path}: "
            f"pose={pose_shape}, scale={scale_shape}"
        )
    if normal_shape != (3,) or centroid_shape != (3,):
        raise RuntimeError(
            f"Invalid object-init support shape at {path}: "
            f"normal={normal_shape}, centroid={centroid_shape}"
        )

    if "pose_trajectory" in result:
        trajectory = result["pose_trajectory"]
        if not isinstance(trajectory, dict):
            raise RuntimeError(f"object-init pose_trajectory must be an object at {path}")
        poses_shape = np.asarray(trajectory["poses_cam"]).shape
        hinge_shape = np.asarray(trajectory["hinge"]).shape
        slider_shape = np.asarray(trajectory["slider"]).shape
        if (
            len(poses_shape) != 3
            or poses_shape[1:] != (4, 4)
            or len(hinge_shape) != 2
            or len(slider_shape) != 2
            or hinge_shape[0] != poses_shape[0]
            or slider_shape[0] != poses_shape[0]
        ):
            raise RuntimeError(
                f"Invalid object-init pose trajectory shape at {path}: "
                f"poses={poses_shape}, hinge={hinge_shape}, slider={slider_shape}"
            )

    return result


def load_fp_support_plane_world(video_dir: Path) -> tuple[np.ndarray, float]:
    """Load the FoundationPose bottom plane in reconstruction world coordinates."""
    from pipeline.reconstruction.preprocess.camera.io import load_camera_meta

    result = load_object_init_result(video_dir)
    camera = load_camera_meta(video_dir)
    normal_cam = np.asarray(result["support"]["normal_cam"], dtype=np.float32)
    centroid_cam = np.asarray(result["support"]["centroid_cam"], dtype=np.float32)
    transform = np.asarray(camera["extrinsics"]["T_c2w"], dtype=np.float32).reshape(4, 4)
    normal_world = transform[:3, :3] @ normal_cam
    normal_norm = float(np.linalg.norm(normal_world))
    if normal_norm < 1.0e-8:
        raise RuntimeError("FoundationPose bottom normal must be non-zero")
    normal_world /= normal_norm
    centroid_world = transform[:3, :3] @ centroid_cam + transform[:3, 3]
    return normal_world, float(np.dot(normal_world, centroid_world))


def write_object_init_result(video_dir: Path, result: dict) -> Path:
    """Atomically write the one persisted result."""
    path = Path(video_dir).expanduser().resolve() / "object_init" / "result.json"
    path.parent.mkdir(parents=True, exist_ok=True)

    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
        text=True,
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            # mkstemp defaults to 0600; this output lives in a shared group tree.
            os.fchmod(handle.fileno(), 0o660)
            json.dump(result, handle, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise

    return path
