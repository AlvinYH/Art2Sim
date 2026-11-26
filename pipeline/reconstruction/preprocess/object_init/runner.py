"""The only public execution entry point for object initialization."""

from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from pipeline.reconstruction.preprocess.object_init.io import (
    write_object_init_result,
)

if TYPE_CHECKING:
    from pipeline.object_assets.base import ReconInput


@contextmanager
def _deterministic_mask_depth_execution():
    """Make mask-depth candidate ranking reproducible across CUDA workers."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch

    previous = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(previous)


def run_object_init(
    video_dir: Path,
    config,
    object_input: "ReconInput",
) -> Path:
    """Run one initialization method and atomically persist one minimal result."""
    video_dir = Path(video_dir).expanduser().resolve()
    if object_input.object_source_type is None or object_input.object_source_uri is None:
        raise RuntimeError("object_input must provide object_source_type and object_source_uri")

    source_type = str(object_input.object_source_type)
    source_uri = Path(object_input.object_source_uri).expanduser().resolve()

    preprocess_cfg = config["reconstruction"]["preprocess"]
    object_init_cfg = preprocess_cfg["object_init"]
    debug_mode = bool(preprocess_cfg["debug_mode"])
    result_path = video_dir / "object_init" / "result.json"
    if result_path.is_file() and not bool(preprocess_cfg["overwrite"]):
        print(f"[object_init] reuse {result_path}")
        return result_path

    from pipeline.reconstruction.preprocess.object_init.mask_depth import initialize_mask_depth

    with _deterministic_mask_depth_execution():
        pose_cam, scale_xyz, hinge, slider, support = initialize_mask_depth(
            video_dir=video_dir,
            config=config,
            object_source_uri=source_uri,
            debug_mode=debug_mode,
        )

    result = {
        "object_source": {"type": source_type, "uri": str(source_uri)},
        "pose_cam": np.asarray(pose_cam, dtype=np.float32).reshape(4, 4).tolist(),
        "scale_xyz": np.asarray(scale_xyz, dtype=np.float32).reshape(3).tolist(),
        "hinge": np.asarray(hinge, dtype=np.float32).reshape(-1).tolist(),
        "slider": np.asarray(slider, dtype=np.float32).reshape(-1).tolist(),
        "support": support,
    }
    if "pose_trajectory" in support:
        result["pose_trajectory"] = support["pose_trajectory"]
    if "foundation_pose_keyframes" in support:
        # Keep the selected keyframes top-level so downstream tools can
        # establish the trajectory provenance without parsing support geometry.
        result["keyframes"] = support["foundation_pose_keyframes"]
    if "foundation_pose_keyframe_candidates" in support:
        result["keyframe_candidates"] = support["foundation_pose_keyframe_candidates"]

    result_path = write_object_init_result(video_dir, result)
    print(
        f"[object_init] complete result={result_path} "
        f"scale_xyz={result['scale_xyz']}"
    )
    return result_path
