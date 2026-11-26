"""Formal, source-agnostic construction of the D3D-HOI gravity frame.

Every source provides one camera-frame up direction.  This stage is the sole
formal writer of ``camera/meta.json.extrinsics`` and writes a pure rotation;
observed ground/table offsets are retained as provenance only.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from pipeline.reconstruction.preprocess.camera.io import write_camera_gravity_frame
from pipeline.reconstruction.preprocess.ground_plane import (
    Plane,
    fit_ground_plane,
    gravity_rotation_from_camera_up,
)


_ALLOWED_SOURCES = frozenset(
    {"ground_plane", "table_plane", "camera_upright", "fp_init_bottom"}
)
_PRODUCER = "pipeline.reconstruction.preprocess.gravity_frame"
_GROUND_PROMPT = "floor"


def allowed_gravity_frame_sources() -> frozenset[str]:
    """Return the public, closed set of gravity-frame sources."""
    return _ALLOWED_SOURCES


def _camera_upright_normal() -> np.ndarray:
    # This is the former camera-upright convention: world +Z is camera -Y,
    # while world +X remains camera +X.
    return np.asarray([0.0, -1.0, 0.0], dtype=np.float32)


def _fp_init_bottom_normal(video_dir: Path) -> tuple[np.ndarray, dict[str, Any]]:
    from pipeline.reconstruction.preprocess.object_init.io import load_object_init_result

    result = load_object_init_result(video_dir)
    normal = np.asarray(result["support"]["normal_cam"], dtype=np.float32).reshape(3)
    return normal, {
        "object_init_result": str(video_dir / "object_init" / "result.json"),
        "bottom_normal_cam": normal.astype(float).tolist(),
    }


def _ensure_ground_mask(video_dir: Path) -> None:
    """Materialize the one frame-0 floor observation required by ground RANSAC.

    The mask belongs to the gravity source, rather than generic segmentation:
    no other source needs it, and it is not an object-init input.  SAM3 owns
    its usual cache check, so this call is a no-op when the frame-0 mask exists.
    """
    if (video_dir / "masks" / "ground" / "00000.png").is_file():
        return
    from pipeline.reconstruction.preprocess.segmentation.sam3_masks import run_sam3_masks

    run_sam3_masks(
        video_dir=video_dir,
        output_dir=video_dir / "masks" / "ground",
        prompt=_GROUND_PROMPT,
        frame_idx=0,
    )


def _raw_plane_record(plane: Plane, *, source: str, fit_summary: dict[str, Any], **extra: Any) -> dict[str, Any]:
    record: dict[str, Any] = {
        "frame": "camera",
        "normal": plane.normal.astype(float).tolist(),
        "offset": float(plane.offset),
        "source": source,
        "fit_summary": dict(fit_summary),
    }
    record.update(extra)
    return record


def _source_normal_and_provenance(
    video_dir: Path,
    config,
    *,
    source: str,
) -> tuple[np.ndarray, str | None, dict[str, Any] | None]:
    """Resolve one source to an up normal and optional raw-plane record."""
    if source == "ground_plane":
        _ensure_ground_mask(video_dir)
        plane, fit = fit_ground_plane(video_dir)
        return (
            plane.normal,
            "depth_ground_plane",
            _raw_plane_record(
                plane,
                source="sam3_floor_depth_ransac",
                fit_summary=fit,
                reference_frame=0,
            ),
        )
    if source == "table_plane":
        from pipeline.reconstruction.preprocess.table_plane import fit_table_plane

        plane, provenance = fit_table_plane(video_dir, config)
        return (
            plane.normal,
            "table_plane",
            _raw_plane_record(
                plane,
                source=str(provenance["source"]),
                fit_summary=provenance["fit_summary"],
                reference_frame=int(provenance["reference_frame"]),
                result=str(provenance["result"]),
                result_sha256=str(provenance["result_sha256"]),
            ),
        )
    if source == "camera_upright":
        return _camera_upright_normal(), None, None
    if source == "fp_init_bottom":
        normal, _ = _fp_init_bottom_normal(video_dir)
        return normal, None, None
    raise RuntimeError(f"Unsupported world.gravity_frame_source: {source!r}")


def run_gravity_frame(video_dir: str | Path, config) -> Path:
    """Write the configured, direction-only camera gravity frame.

    ``config`` is the full runtime configuration.  The only selector is the
    public ``config['world']['gravity_frame_source']`` declaration; no source
    is inferred from category, CAD, visibility flag, or case identifier.
    """
    video_dir = Path(video_dir).expanduser().resolve()
    source = str(config["world"]["gravity_frame_source"]).strip()
    if source not in _ALLOWED_SOURCES:
        allowed = ", ".join(sorted(_ALLOWED_SOURCES))
        raise RuntimeError(
            f"world.gravity_frame_source must be one of [{allowed}], got {source!r}"
        )
    normal_cam, raw_key, raw_plane = _source_normal_and_provenance(
        video_dir,
        config,
        source=source,
    )
    T_c2w = gravity_rotation_from_camera_up(normal_cam)
    T_w2c = T_c2w.T.copy()
    T_w2c[3, :] = np.asarray([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    return write_camera_gravity_frame(
        video_dir,
        source=source,
        producer=_PRODUCER,
        T_c2w=T_c2w,
        T_w2c=T_w2c,
        raw_plane_key=raw_key,
        raw_plane=raw_plane,
    )
