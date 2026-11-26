"""Table-plane observation used by the formal gravity-frame stage.

This module has no world-frame side effect.  It returns a camera-space plane
whose normal can define gravity upstream; its observed offset is provenance
only and is never promoted to the human floor height.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from pipeline.reconstruction.preprocess.camera.io import load_camera_meta
from pipeline.reconstruction.preprocess.ground_plane import (
    Plane,
    depth_to_camera_points,
    fit_masked_depth_plane,
)
from pipeline.reconstruction.preprocess.object_init.mask_depth import select_object_init_frame
from pipeline.reconstruction.preprocess.segmentation.sam3_masks import run_sam3_masks


_RESULT_NAME = "result.json"
_DEFAULT_PROMPT = "table"
_PROBABILITY_THRESHOLD = 0.30
_RANSAC_SEED = 42
_RAW_SOURCE = "sam3_table_depth_ransac"
_UNIFORM_PROMPT_FRAME_COUNT = 5


def table_plane_result_path(video_dir: str | Path) -> Path:
    return Path(video_dir).expanduser().resolve() / "camera" / "table_plane" / _RESULT_NAME


def _table_prompt(config) -> str:
    """Resolve the optional inventory-declared support-surface prompt.

    ``table`` remains the method default.  A case may explicitly replace it in
    ``world.table_plane_prompt`` when the supporting surface is, for example,
    a countertop rather than an object conventionally called a table.
    """
    world = config["world"]
    if "table_plane_prompt" not in world:
        return _DEFAULT_PROMPT
    prompt = world["table_plane_prompt"]
    if not isinstance(prompt, str) or not prompt.strip():
        raise RuntimeError("world.table_plane_prompt must be a non-empty string when declared")
    return prompt.strip()


def _mask_cache_dir(table_dir: Path, *, prompt: str) -> Path:
    """Keep SAM3 outputs for distinct text prompts in distinct cache directories."""
    cache_key = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16]
    return table_dir / f"sam3_prompt_{cache_key}_mask"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _read_mask(path: Path, shape_hw: tuple[int, int]) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(path)
    if image.shape != shape_hw:
        image = cv2.resize(image, (shape_hw[1], shape_hw[0]), interpolation=cv2.INTER_NEAREST)
    return image > 0


def _table_prompt_frame_candidates(*, num_frames: int, object_init_reference_frame: int) -> list[int]:
    """Try the object-init reference first, then uniformly cover the clip.

    The table is only an observation of the camera-frame up direction.  It
    need not be visible in the object-init reference image, so a static table
    may be observed in another deterministic full-clip sample.
    """
    if num_frames < 1:
        raise ValueError(f"num_frames must be positive, got {num_frames}")
    if not 0 <= object_init_reference_frame < num_frames:
        raise ValueError(
            "object_init_reference_frame is outside the clip: "
            f"frame={object_init_reference_frame}, num_frames={num_frames}"
        )
    uniform = np.rint(
        np.linspace(0, num_frames - 1, num=min(_UNIFORM_PROMPT_FRAME_COUNT, num_frames))
    ).astype(np.int64)
    candidates = [int(object_init_reference_frame)]
    candidates.extend(int(frame) for frame in uniform if int(frame) != object_init_reference_frame)
    return list(dict.fromkeys(candidates))


def _input_paths(video_dir: Path, *, reference_frame: int, table_mask_path: Path) -> dict[str, Path]:
    paths = {
        "depth": video_dir / "depth" / "depth.npy",
        "human_mask": video_dir / "masks" / "human" / f"{reference_frame:05d}.png",
        "table_mask": table_mask_path,
    }
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Table-plane inputs are missing: {missing}")
    return paths


def _load_cached_plane(
    result_path: Path,
    *,
    reference_frame: int,
    object_init_reference_frame: int,
    prompt_frame_candidates: list[int],
    prompt: str,
    input_paths: dict[str, Path],
) -> tuple[Plane, dict[str, Any]] | None:
    if not result_path.is_file():
        return None
    try:
        payload = json.loads(result_path.read_text(encoding="utf-8"))
        if int(payload["reference_frame"]) != reference_frame:
            return None
        method = payload["method"]
        if (
            method["prompt"] != prompt
            or float(method["probability_threshold"]) != _PROBABILITY_THRESHOLD
            or int(method["ransac_seed"]) != _RANSAC_SEED
            or method["prompt_frame_selection"] != {
                "policy": "object_init_reference_then_uniform_full_clip_v1",
                "object_init_reference_frame": object_init_reference_frame,
                "candidate_frames": prompt_frame_candidates,
            }
            or method["method_gt_inputs"] is not False
            or method["object_mask_used_for_plane_fit"] is not False
        ):
            return None
        expected_hashes = payload["inputs"]["sha256"]
        if any(expected_hashes[name] != _sha256(path) for name, path in input_paths.items()):
            return None
        plane = Plane.from_dict(payload["table_plane_camera"])
        return plane, dict(payload["table_plane_camera"]["ransac"])
    except (KeyError, OSError, TypeError, ValueError):
        return None


def fit_table_plane(video_dir: str | Path, config) -> tuple[Plane, dict[str, Any]]:
    """Return one table plane from SAM3 and aligned depth.

    Only the inferred human mask is excluded from RANSAC.  Object masks, D3D
    annotations, pose, camera, and joint state are not fitting inputs.
    """
    video_dir = Path(video_dir).expanduser().resolve()
    recon_cfg = config["reconstruction"]
    prompt = _table_prompt(config)
    object_init_cfg = recon_cfg["preprocess"]["object_init"]
    # Try the object-init reference first.  A table can be occluded in that
    # image, however, while still providing a valid static gravity observation
    # elsewhere in the clip.  The formal orchestration runs tracks before this
    # table-only source only because the first candidate uses this selector;
    # table fitting itself receives no object-mask pixels.
    object_init_reference_frame = int(select_object_init_frame(video_dir, object_init_cfg["frame_selection"]))
    camera = load_camera_meta(video_dir)
    prompt_frame_candidates = _table_prompt_frame_candidates(
        num_frames=int(camera["num_frames"]),
        object_init_reference_frame=object_init_reference_frame,
    )
    table_dir = video_dir / "camera" / "table_plane"
    table_mask_dir = _mask_cache_dir(table_dir, prompt=prompt)
    result_path = table_plane_result_path(video_dir)
    reference_frame: int | None = None
    table_mask_path: Path | None = None
    for candidate_frame in prompt_frame_candidates:
        candidate_mask_path = table_mask_dir / f"{candidate_frame:05d}.png"
        try:
            run_sam3_masks(
                video_dir=video_dir,
                output_dir=table_mask_dir,
                prompt=prompt,
                prompt_frame_idx=candidate_frame,
                frame_idx=candidate_frame,
                output_prob_thresh=_PROBABILITY_THRESHOLD,
            )
        except RuntimeError as exc:
            if str(exc) != f"SAM3 found no valid instance for prompt '{prompt}' on frame {candidate_frame}.":
                raise
            continue
        reference_frame = candidate_frame
        table_mask_path = candidate_mask_path
        break
    if reference_frame is None or table_mask_path is None:
        raise RuntimeError(
            f"SAM3 found no valid instance for prompt {prompt!r} on deterministic prompt-frame candidates "
            f"{prompt_frame_candidates}."
        )
    input_paths = _input_paths(video_dir, reference_frame=reference_frame, table_mask_path=table_mask_path)
    cached = _load_cached_plane(
        result_path,
        reference_frame=reference_frame,
        object_init_reference_frame=object_init_reference_frame,
        prompt_frame_candidates=prompt_frame_candidates,
        prompt=prompt,
        input_paths=input_paths,
    )
    if cached is not None and not bool(recon_cfg["preprocess"]["overwrite"]):
        plane, fit = cached
        return plane, {
            "source": _RAW_SOURCE,
            "reference_frame": reference_frame,
            "result": str(result_path),
            "result_sha256": _sha256(result_path),
            "fit_summary": fit,
        }

    depth_values = np.load(str(input_paths["depth"]), mmap_mode="r")
    if depth_values.ndim != 3 or not 0 <= reference_frame < depth_values.shape[0]:
        raise RuntimeError(f"Unexpected aligned depth shape/reference frame: {depth_values.shape}, {reference_frame}")
    depth = np.asarray(depth_values[reference_frame], dtype=np.float32)
    K = np.asarray(camera["intrinsics"]["K_fullimg"], dtype=np.float32).reshape(3, 3)
    human_mask = _read_mask(input_paths["human_mask"], depth.shape)
    table_mask = _read_mask(input_paths["table_mask"], depth.shape)
    plane, fit = fit_masked_depth_plane(
        depth_to_camera_points(depth, K),
        human_mask,
        table_mask,
        seed=_RANSAC_SEED,
    )
    payload: dict[str, Any] = {
        "reference_frame": reference_frame,
        "method": {
            "segmenter": "sam3_text_prompt",
            "prompt": prompt,
            "probability_threshold": _PROBABILITY_THRESHOLD,
            "prompt_frame_selection": {
                "policy": "object_init_reference_then_uniform_full_clip_v1",
                "object_init_reference_frame": object_init_reference_frame,
                "candidate_frames": prompt_frame_candidates,
            },
            "fit": "depth_backprojection_plus_ransac",
            "ransac_seed": _RANSAC_SEED,
            "method_gt_inputs": False,
            "object_mask_used_for_plane_fit": False,
        },
        "inputs": {
            "sha256": {name: _sha256(path) for name, path in input_paths.items()},
            "paths": {name: str(path) for name, path in input_paths.items()},
        },
        "table_plane_camera": {
            **plane.as_dict(),
            "ransac": fit,
        },
    }
    _write_json(result_path, payload)
    return plane, {
        "source": _RAW_SOURCE,
        "reference_frame": reference_frame,
        "result": str(result_path),
        "result_sha256": _sha256(result_path),
        "fit_summary": fit,
    }
