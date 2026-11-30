"""HOI reconstruction pipeline."""

from __future__ import annotations

import json
import os
import shutil
import time
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, TypeVar

# Deterministic HOI alignment requires this before CUDA initializes cuBLAS.
if "CUBLAS_WORKSPACE_CONFIG" not in os.environ:
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import cv2
import numpy as np
from omegaconf import OmegaConf


_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
_VALID_SOURCE_DOMAINS = {"real", "synthetic"}
_T = TypeVar("_T")


class _PreprocessTimingRecorder:
    """Persist wall-clock timings without changing preprocess computation."""

    def __init__(self, *, output_dir: Path, config) -> None:
        self._timing_path = Path(output_dir).expanduser().resolve() / "preprocess" / "timing.json"
        self._pipeline_started_perf = time.perf_counter()
        self._payload: dict[str, Any] = {
            "status": "running",
            "started_at_utc": datetime.now(timezone.utc).isoformat(),
            "experiment": str(config["experiment"]["name"]),
            "device": str(config["system"]["device"]),
            "stages": [],
        }

    def _flush(self) -> None:
        self._timing_path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = self._timing_path.with_suffix(".json.tmp")
        temp_path.write_text(json.dumps(self._payload, indent=2), encoding="utf-8")
        temp_path.replace(self._timing_path)

    def run(self, name: str, function: Callable[[], _T]) -> _T:
        started_at = datetime.now(timezone.utc).isoformat()
        started_perf = time.perf_counter()
        print(f"[preprocess-timing] START stage={name}", flush=True)
        try:
            result = function()
        except BaseException as exc:
            elapsed = time.perf_counter() - started_perf
            self._payload["stages"].append(
                {
                    "name": name,
                    "status": "failed",
                    "started_at_utc": started_at,
                    "wall_seconds": elapsed,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
            )
            self._payload["status"] = "failed"
            self._payload["wall_seconds"] = time.perf_counter() - self._pipeline_started_perf
            self._payload["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
            self._flush()
            print(f"[preprocess-timing] FAIL stage={name} wall_s={elapsed:.3f}", flush=True)
            raise
        elapsed = time.perf_counter() - started_perf
        self._payload["stages"].append(
            {
                "name": name,
                "status": "success",
                "started_at_utc": started_at,
                "wall_seconds": elapsed,
            }
        )
        self._payload["wall_seconds"] = time.perf_counter() - self._pipeline_started_perf
        self._flush()
        print(f"[preprocess-timing] END stage={name} wall_s={elapsed:.3f}", flush=True)
        return result

    def skip(self, name: str, *, reason: str) -> None:
        self._payload["stages"].append(
            {
                "name": name,
                "status": "skipped",
                "started_at_utc": datetime.now(timezone.utc).isoformat(),
                "wall_seconds": 0.0,
                "reason": str(reason),
            }
        )
        self._payload["wall_seconds"] = time.perf_counter() - self._pipeline_started_perf
        self._flush()
        print(f"[preprocess-timing] SKIP stage={name} reason={reason}", flush=True)

    def complete(self, *, num_frames: int, fps: float) -> None:
        self._payload["status"] = "success"
        self._payload["num_frames"] = int(num_frames)
        self._payload["fps"] = float(fps)
        self._payload["wall_seconds"] = time.perf_counter() - self._pipeline_started_perf
        self._payload["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        self._flush()


def _resolve_project_path(path_text: str | Path) -> Path:
    path = Path(path_text).expanduser()
    if not path.is_absolute():
        path = (Path.cwd() / path).resolve()
    return path.resolve()


def _prepare_frames(
    input_path: Path,
    frames_dir: Path,
    *,
    max_frames: int,
) -> dict[str, Any]:
    """Prepare the canonical RGB frame sequence and write its sequence metadata."""
    if max_frames == 0 or max_frames < -1:
        raise RuntimeError(f"reconstruction.num_frames must be -1 or positive, got {max_frames}")
    input_path = Path(input_path).expanduser().resolve()
    frames_dir = Path(frames_dir).resolve()
    frames_dir.mkdir(parents=True, exist_ok=True)
    for item in frames_dir.iterdir():
        if item.is_file() or item.is_symlink():
            item.unlink()

    if input_path.is_file():
        cap = cv2.VideoCapture(str(input_path))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open input video: {input_path}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 0:
            cap.release()
            raise RuntimeError(f"Input video must provide a valid FPS: {input_path}")

        frame_idx = 0
        image_height = image_width = 0
        while True:
            if max_frames > 0 and frame_idx >= max_frames:
                break
            ok, frame = cap.read()
            if not ok:
                break
            if frame is None:
                cap.release()
                raise RuntimeError(f"Failed to decode frame {frame_idx} from {input_path}")
            if frame_idx == 0:
                image_height, image_width = frame.shape[:2]
            elif frame.shape[:2] != (image_height, image_width):
                frame = cv2.resize(frame, (image_width, image_height), interpolation=cv2.INTER_LINEAR)
            if not cv2.imwrite(str(frames_dir / f"{frame_idx:05d}.jpg"), frame):
                cap.release()
                raise RuntimeError(f"Failed to write frame {frame_idx} to {frames_dir}")
            frame_idx += 1
        cap.release()
        if frame_idx == 0:
            raise RuntimeError(f"Input video has no frames: {input_path}")
        if max_frames > 0 and frame_idx < max_frames:
            raise RuntimeError(
                f"Input video has only {frame_idx} frames, fewer than reconstruction.num_frames={max_frames}: "
                f"{input_path}"
            )

        runtime = {
            "input_path": str(input_path),
            "input_type": "video",
            "frames_dir": str(frames_dir),
            "original_video_path": str(input_path),
            "fps": float(fps),
            "num_frames": int(frame_idx),
            "image_width": int(image_width),
            "image_height": int(image_height),
        }
    else:
        raise FileNotFoundError(f"Input video not found: {input_path}")

    (frames_dir.parent / "meta.json").write_text(json.dumps(runtime, indent=2), encoding="utf-8")
    print(
        f"[recon] prepared frames: {runtime['num_frames']} frames, "
        f"{runtime['image_width']}x{runtime['image_height']} @ {runtime['fps']:.2f} fps"
    )
    return runtime


def _clear_directory(path: Path) -> None:
    if not path.exists():
        return
    for item in path.iterdir():
        if item.is_dir() and not item.is_symlink():
            shutil.rmtree(item)
        else:
            item.unlink()


def _build_reconstruction_paths(output_dir: Path) -> dict[str, Path]:
    output_dir = Path(output_dir).expanduser().resolve()
    preprocess_dir = output_dir / "preprocess"
    recon_output_dir = output_dir / "output"
    return {
        "case_dir": output_dir.parent,
        "preprocess_dir": preprocess_dir,
        "frames_dir": preprocess_dir / "frames",
        "object_mask_dir": preprocess_dir / "masks" / "objects" / "full",
        "active_part_mask_dir": preprocess_dir / "masks" / "objects" / "active_part",
        "human_mask_dir": preprocess_dir / "masks" / "human",
        "ground_mask_dir": preprocess_dir / "masks" / "ground",
        "motion_dir": preprocess_dir / "motion",
        "depth_dir": preprocess_dir / "depth",
        "camera_dir": preprocess_dir / "camera",
        "object_init_dir": preprocess_dir / "object_init",
        "contact_dir": preprocess_dir / "contact",
        "active_joint_dir": preprocess_dir / "active_joints",
        "tracks_dir": preprocess_dir / "tracks",
        "recon_output_dir": recon_output_dir,
        "optimization_cfg_path": recon_output_dir / "optimization_cfg.json",
    }


def _ensure_reconstruction_dirs(paths: dict[str, Path]) -> None:
    for path in paths.values():
        if path.suffix:
            path.parent.mkdir(parents=True, exist_ok=True)
        else:
            path.mkdir(parents=True, exist_ok=True)
    (paths["motion_dir"] / "preprocess").mkdir(parents=True, exist_ok=True)


def _write_optimization_runtime_config(paths: dict[str, Path], config) -> None:
    cfg = config["reconstruction"]
    source_domain = config["observation"]["source_domain"]
    if source_domain not in _VALID_SOURCE_DOMAINS:
        raise RuntimeError(f"Invalid observation.source_domain: {source_domain}. Expected one of {_VALID_SOURCE_DOMAINS}.")

    optimization_cfg = (
        OmegaConf.to_container(cfg["optimization"], resolve=True)
        if OmegaConf.is_config(cfg["optimization"])
        else cfg["optimization"]
    )
    preprocess_cfg = (
        OmegaConf.to_container(cfg["preprocess"], resolve=False)
        if OmegaConf.is_config(cfg["preprocess"])
        else cfg["preprocess"]
    )
    world_cfg = (
        OmegaConf.to_container(config["world"], resolve=True)
        if OmegaConf.is_config(config["world"])
        else config["world"]
    )
    object_cfg = (
        OmegaConf.to_container(config["object"], resolve=True)
        if OmegaConf.is_config(config["object"])
        else config["object"]
    )
    if not isinstance(optimization_cfg, Mapping):
        raise RuntimeError("reconstruction.optimization must materialize to a mapping.")
    if not isinstance(preprocess_cfg, Mapping):
        raise RuntimeError("reconstruction.preprocess must materialize to a mapping.")
    if not isinstance(object_cfg, Mapping):
        raise RuntimeError("object must materialize to a mapping.")
    reference_render_cfg: dict[str, str] = {
        "source_object_image": "",
        "metadata_path": "",
    }
    object_reference_cfg = preprocess_cfg["object_reference"]
    if not isinstance(object_reference_cfg, Mapping):
        raise RuntimeError("reconstruction.preprocess.object_reference must materialize to a mapping")
    if bool(object_reference_cfg["enabled"]):
        source_object_image = Path(str(object_reference_cfg["source_object_image"])).expanduser()
        if not source_object_image.is_absolute():
            source_object_image = (Path.cwd() / source_object_image).resolve()
        metadata_path_raw = object_reference_cfg["source_object_render_meta"]
        metadata_path = Path(str(metadata_path_raw))
        if not metadata_path.is_absolute():
            metadata_path = (Path.cwd() / metadata_path).resolve()
        reference_render_cfg = {
            "source_object_image": str(source_object_image),
            "metadata_path": str(metadata_path),
        }
    paths["optimization_cfg_path"].parent.mkdir(parents=True, exist_ok=True)
    paths["optimization_cfg_path"].write_text(
        json.dumps(
            {
                "dataset": config["dataset"],
                "object": dict(object_cfg),
                "world": dict(world_cfg),
                "preprocess": dict(preprocess_cfg),
                "optimization": dict(optimization_cfg),
                "reference_render": reference_render_cfg,
                "source_domain": source_domain,
                "object_prompt": cfg["object_prompt"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def _prepare_preprocess_dir(output_dir: Path, input_path: Path, config) -> tuple[dict[str, Path], dict[str, Any]]:
    """Create the reconstruction workspace and write the solver runtime config."""
    paths = _build_reconstruction_paths(output_dir)
    if bool(config["reconstruction"]["preprocess"]["overwrite"]):
        _clear_directory(paths["preprocess_dir"])

    _ensure_reconstruction_dirs(paths)

    runtime = _prepare_frames(
        input_path,
        paths["frames_dir"],
        max_frames=int(config["reconstruction"]["num_frames"]),
    )
    _write_optimization_runtime_config(paths, config)
    return paths, runtime


def _load_preprocess_dir(output_dir: Path, config) -> tuple[dict[str, Path], dict[str, Any]]:
    """Load an existing reconstruction workspace for solver-only reruns."""
    paths = _build_reconstruction_paths(output_dir)
    meta_path = paths["preprocess_dir"] / "meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Preprocess metadata not found: {meta_path}. Run art2sim preprocess first.")
    runtime = json.loads(meta_path.read_text(encoding="utf-8"))
    # The active config selects ``output_dir`` and therefore this case's
    # workspace.  Cached metadata records provenance only; it must not select
    # a different workspace after a run is copied or renamed.
    frames_dir = paths["frames_dir"]
    if not frames_dir.is_dir():
        raise FileNotFoundError(f"Preprocessed frames_dir not found: {frames_dir}")
    runtime["frames_dir"] = str(frames_dir)
    paths["recon_output_dir"].mkdir(parents=True, exist_ok=True)
    _write_optimization_runtime_config(paths, config)
    return paths, runtime


def _run_depth(paths: dict[str, Path], config) -> None:
    """Estimate monocular scene depth for scale and ground reasoning."""
    cfg = config["reconstruction"]
    depth_cfg = cfg["preprocess"]["depth"]
    if not depth_cfg["enabled"]:
        return
    if not _depth_consumers_will_refresh(config) and _dense_depth_consumers_complete(paths, config):
        print("[depth] downstream geometry is complete; dense depth is no longer required")
        return

    depth_raw_npy = paths["depth_dir"] / "depth_raw.npy"
    camera_meta_path = paths["camera_dir"] / "meta.json"
    frame_paths = sorted(p for p in paths["frames_dir"].iterdir() if p.suffix.lower() in _IMAGE_SUFFIXES)
    if not frame_paths:
        raise RuntimeError(f"No prepared RGB frames found under: {paths['frames_dir']}")
    first_frame = cv2.imread(str(frame_paths[0]), cv2.IMREAD_COLOR)
    if first_frame is None:
        raise RuntimeError(f"Failed to read prepared RGB frame: {frame_paths[0]}")
    image_height, image_width = first_frame.shape[:2]

    def _has_matching_depth_cache() -> bool:
        if not depth_raw_npy.is_file():
            return False
        if not camera_meta_path.is_file():
            return False
        payload = json.loads(camera_meta_path.read_text(encoding="utf-8"))
        if "intrinsics" not in payload:
            return False
        if "image_height" not in payload or "image_width" not in payload:
            return False
        if int(payload["image_height"]) != int(image_height) or int(payload["image_width"]) != int(image_width):
            print(
                "[depth] existing camera/meta.json size does not match prepared frames; regenerating depth "
                f"({payload['image_width']}x{payload['image_height']} vs {image_width}x{image_height})",
                flush=True,
            )
            return False
        depth_raw = np.load(str(depth_raw_npy), mmap_mode="r")
        if depth_raw.ndim != 3:
            raise RuntimeError(f"Expected depth_raw.npy shape (T,H,W), got {depth_raw.shape}")
        if int(depth_raw.shape[0]) != int(len(frame_paths)) or depth_raw.shape[1:3] != (image_height, image_width):
            print(
                "[depth] existing depth_raw.npy shape does not match prepared frames; regenerating depth "
                f"({depth_raw.shape} vs ({len(frame_paths)}, {image_height}, {image_width}))",
                flush=True,
            )
            return False
        return True

    if not _has_matching_depth_cache():
        from pipeline.reconstruction.preprocess.depth.da3 import run_da3
        run_da3(video_dir=paths["preprocess_dir"], recon_cfg=cfg)


def _initialize_d3dhoi_object(paths: dict[str, Path], config, object_input) -> None:
    """Fit the D3D-HOI object root and scale using masks and aligned depth."""
    result_path = paths["object_init_dir"] / "result.json"
    if result_path.is_file() and not bool(config["reconstruction"]["preprocess"]["overwrite"]):
        print(f"[object_init] reuse {result_path}")
        return
    aligned_depth_path = paths["depth_dir"] / "depth.npy"
    if not aligned_depth_path.is_file():
        raise RuntimeError(f"Aligned depth missing before object_init: {aligned_depth_path}")
    if object_input is None:
        raise RuntimeError("object_input is required for preprocess.object_init")
    from pipeline.reconstruction.preprocess.object_init.runner import run_object_init

    method = config["reconstruction"]["preprocess"]["object_init"]["method"]
    print(f"\n[recon] RUN: run_object_init(method={method})")
    run_object_init(
        paths["preprocess_dir"],
        config,
        object_input,
    )


def _run_sam3d_body_incam(paths: dict[str, Path], config) -> None:
    cfg = config["reconstruction"]
    motion_cfg = cfg["preprocess"]["motion"]
    if not motion_cfg["enabled"]:
        return
    if motion_cfg["model"] != "sam3d_body":
        raise RuntimeError(f"sam3d_body incam stage requires motion.model='sam3d_body', got {motion_cfg['model']!r}")
    incam_path = paths["motion_dir"] / "incam_result.pt"
    if incam_path.is_file() and not bool(cfg["preprocess"]["overwrite"]):
        print(f"[recon] reuse SAM3D-Body incam result: {incam_path}")
        return

    from pipeline.reconstruction.preprocess.human.sam3d_body import run_sam3d_body_incam

    if incam_path.is_file():
        run_sam3d_body_incam(video_dir=paths["preprocess_dir"], recon_cfg=cfg)
        return
    print("\n[recon] RUN: run_sam3d_body_incam")
    run_sam3d_body_incam(video_dir=paths["preprocess_dir"], recon_cfg=cfg)


def _finalize_sam3d_body_world(paths: dict[str, Path], config) -> None:
    cfg = config["reconstruction"]
    motion_cfg = cfg["preprocess"]["motion"]
    if not motion_cfg["enabled"]:
        return
    if motion_cfg["model"] != "sam3d_body":
        raise RuntimeError(f"sam3d_body world finalize requires motion.model='sam3d_body', got {motion_cfg['model']!r}")
    if not (paths["motion_dir"] / "incam_result.pt").is_file():
        raise RuntimeError(f"SAM3D-Body incam result missing before world finalize: {paths['motion_dir'] / 'incam_result.pt'}")

    from pipeline.reconstruction.preprocess.human.sam3d_body import finalize_sam3d_body_world

    print("\n[recon] RUN: finalize_sam3d_body_world")
    finalize_sam3d_body_world(video_dir=paths["preprocess_dir"], config=config)


def _run_gravity_frame(paths: dict[str, Path], config) -> None:
    """Write the one externally-defined, rotation-only gravity transform."""
    if not bool(config["reconstruction"]["preprocess"]["overwrite"]) and _camera_gravity_complete(paths, config):
        print(f"[gravity] reuse {paths['camera_dir'] / 'meta.json'}")
        return
    from pipeline.reconstruction.preprocess.gravity_frame import run_gravity_frame

    print("\n[recon] RUN: run_gravity_frame")
    run_gravity_frame(video_dir=paths["preprocess_dir"], config=config)


def _run_depth_alignment(paths: dict[str, Path], config, *, human_source: str) -> None:
    """Align depth to the human motion and estimate the support ground."""
    cfg = config["reconstruction"]
    preprocess_cfg = cfg["preprocess"]
    if not preprocess_cfg["depth"]["enabled"]:
        return
    if not _depth_consumers_will_refresh(config) and _dense_depth_consumers_complete(paths, config):
        print(f"[HumanDepthAlign] reuse {paths['depth_dir'] / 'human_depth_alignment.npz'}")
        return
    if not preprocess_cfg["human_depth_alignment"]["enabled"]:
        raise RuntimeError(f"Aligned depth missing and human-depth-alignment disabled: {paths['depth_dir'] / 'depth.npy'}")
    if str(human_source).strip() == "canonical_motion":
        if not (paths["motion_dir"] / "result.pt").exists():
            raise RuntimeError(f"Motion result missing before depth alignment: {paths['motion_dir'] / 'result.pt'}")
    elif str(human_source).strip() == "sam3d_body_incam":
        if not (paths["motion_dir"] / "incam_result.pt").exists():
            raise RuntimeError(f"SAM3D-Body incam result missing before depth alignment: {paths['motion_dir'] / 'incam_result.pt'}")
    else:
        raise RuntimeError(f"Unsupported depth-alignment human_source: {human_source!r}")
    if not (paths["depth_dir"] / "depth_raw.npy").exists():
        raise RuntimeError(f"Raw depth missing before depth alignment: {paths['depth_dir'] / 'depth_raw.npy'}")

    from pipeline.reconstruction.preprocess.depth.human_depth_alignment import run_human_depth_alignment

    print("\n[recon] RUN: run_human_depth_alignment")
    run_human_depth_alignment(
        video_dir=paths["preprocess_dir"],
        recon_cfg=cfg,
        motion_model=preprocess_cfg["motion"]["model"],
        human_source=human_source,
    )


def _tracks_2d_path(paths: dict[str, Path], config) -> Path:
    track_cfg = config["reconstruction"]["preprocess"]["tracks"]
    return paths["tracks_dir"] / track_cfg["model"] / "tracks_2d.npz"


def _dense_depth_consumers_complete(paths: dict[str, Path], config) -> bool:
    """Whether every persistent output derived from dense depth is complete."""
    preprocess_cfg = config["reconstruction"]["preprocess"]
    required_paths = [
        paths["camera_dir"] / "meta.json",
        paths["camera_dir"] / "frame0_geometry.npz",
        paths["depth_dir"] / "human_depth_alignment.npz",
    ]
    if bool(preprocess_cfg["object_init"]["enabled"]):
        required_paths.append(paths["object_init_dir"] / "result.json")
    if not all(path.is_file() for path in required_paths):
        return False
    if not _camera_gravity_complete(paths, config):
        return False

    track_cfg = preprocess_cfg["tracks"]
    if not bool(track_cfg["enabled"]):
        return True

    tracks_path = _tracks_2d_path(paths, config)
    if not tracks_path.is_file():
        return False
    with np.load(tracks_path, allow_pickle=False) as payload:
        keys = {"tracks_2d", "visibility", "tracks_3d", "visibility_3d", "tracks_3d_frame"}
        return keys.issubset(payload.files)


def _camera_gravity_complete(paths: dict[str, Path], config) -> bool:
    camera_meta_path = paths["camera_dir"] / "meta.json"
    if not camera_meta_path.is_file():
        return False
    payload = json.loads(camera_meta_path.read_text(encoding="utf-8"))
    if "extrinsics" not in payload:
        return False
    extrinsics = payload["extrinsics"]
    if "T_c2w" not in extrinsics or "T_w2c" not in extrinsics:
        return False
    if config["dataset"] == "robocasa":
        return True
    if "source" not in extrinsics:
        return False
    source = config["world"]["gravity_frame_source"]
    if extrinsics["source"] != source:
        return False
    from pipeline.reconstruction.preprocess.camera.io import _as_gravity_transform

    try:
        c2w = _as_gravity_transform(extrinsics["T_c2w"], name="gravity T_c2w")
        w2c = _as_gravity_transform(extrinsics["T_w2c"], name="gravity T_w2c")
        if source == "camera_upright":
            normal = np.array([0.0, -1.0, 0.0])
        else:
            plane_key = "depth_ground_plane" if source == "ground_plane" else "table_plane"
            normal = np.asarray(payload["scene"][plane_key]["normal"], dtype=float).reshape(3)
    except (KeyError, RuntimeError, TypeError, ValueError):
        return False
    norm = np.linalg.norm(normal)
    return (
        np.isfinite(norm) and norm > 1e-8
        and np.allclose(c2w @ w2c, np.eye(4), atol=2.0e-5, rtol=0)
        and np.allclose(c2w[:3, :3] @ (normal / norm), [0, 0, 1], atol=2.0e-5, rtol=0)
    )


def _depth_consumers_will_refresh(config) -> bool:
    preprocess_cfg = config["reconstruction"]["preprocess"]
    if bool(preprocess_cfg["overwrite"]):
        return True
    track_cfg = preprocess_cfg["tracks"]
    return (
        bool(track_cfg["enabled"])
        and str(track_cfg["model"]) == "cotracker3"
        and bool(track_cfg["cotracker3"]["overwrite"])
    )


def _optimization_uses_dense_depth(config) -> bool:
    optimization_cfg = config["reconstruction"]["optimization"]
    stages_cfg = optimization_cfg["stages"]
    for stage_name in ("object_pose_recon", "hoi_align"):
        if stage_name not in stages_cfg:
            continue
        stage_cfg = stages_cfg[stage_name]
        if not bool(stage_cfg["enabled"]):
            continue
        for phase_name in stage_cfg["phase_order"]:
            phase_cfg = stage_cfg["phases"][str(phase_name)]
            if float(phase_cfg["loss"]["depth"]) > 0.0:
                return True
    return False


def _cleanup_dense_depth(paths: dict[str, Path], config) -> None:
    """Remove dense depth after all persistent consumers have finished."""
    depth_cfg = config["reconstruction"]["preprocess"]["depth"]
    if not bool(depth_cfg["enabled"]) or bool(depth_cfg["retain_dense_depth"]):
        return
    if _optimization_uses_dense_depth(config):
        print("[depth] retaining dense depth because an enabled optimization phase uses depth loss")
        return
    if not _dense_depth_consumers_complete(paths, config):
        raise RuntimeError("Refusing to remove dense depth before all persistent depth-derived outputs are complete")

    removed = []
    for path in (paths["depth_dir"] / "depth_raw.npy", paths["depth_dir"] / "depth.npy"):
        if path.is_file():
            path.unlink()
            removed.append(path.name)
    if removed:
        print(f"[depth] removed temporary dense depth: {', '.join(removed)}")


def _run_tracks(paths: dict[str, Path], config) -> None:
    """Track object-region points through the sequence."""
    cfg = config["reconstruction"]
    track_cfg = cfg["preprocess"]["tracks"]
    from pipeline.reconstruction.preprocess.tracks.point_tracks import run_point_tracks

    print(f"\n[recon] RUN: run_point_tracks(model={track_cfg['model']})")
    tracks_2d = run_point_tracks(
        video_dir=paths["preprocess_dir"],
        recon_cfg=cfg,
        device=config["system"]["device"],
    )
    if tracks_2d != _tracks_2d_path(paths, config):
        raise RuntimeError(f"Unexpected track output path: {tracks_2d}")


def _run_solver(paths: dict[str, Path], runtime: dict[str, Any], config, object_input) -> Path:
    """Optimize object pose, articulation, scale, and render outputs."""
    from argparse import Namespace

    from omegaconf import OmegaConf

    from pipeline.reconstruction.optimization.run import run_optimization_from_config

    cfg = config["reconstruction"]
    print("\n[recon] RUN: run_optimization")
    args = Namespace(
        video_dir=str(paths["preprocess_dir"]),
        video_path=runtime["original_video_path"],
        object_source_type=object_input.object_source_type,
        object_source_uri=str(object_input.object_source_uri),
        output=str(paths["recon_output_dir"]),
        max_frames=None,
        config=str(paths["optimization_cfg_path"]),
        smplx_model_path=cfg["preprocess"]["object_init"]["smplx_model_path"],
        device=config["system"]["device"],
    )
    optimization_cfg = OmegaConf.load(args.config)
    OmegaConf.set_struct(optimization_cfg, True)
    run_optimization_from_config(args, optimization_cfg)

    result_path = paths["recon_output_dir"] / "result.pt"
    return result_path


def _install_case_annotations(paths, runtime, annotations):
    from pipeline.reconstruction.preprocess.contact.labels import load_contact_labels

    num_frames = int(runtime["num_frames"])
    expected = {f"{index:05d}.png" for index in range(num_frames)}
    for name in ("human_mask_dir", "object_mask_dir", "active_part_mask_dir", "ground_mask_dir"):
        if name not in annotations:
            continue
        source = annotations[name]
        filenames = {path.name for path in source.glob("*.png")}
        if "00000.png" not in filenames or not filenames <= expected or (name != "ground_mask_dir" and filenames != expected):
            raise ValueError(f"Invalid mask frame sequence: {source} for {num_frames} video frames")
        for filename in sorted(filenames):
            mask = cv2.imread(str(source / filename), cv2.IMREAD_GRAYSCALE)
            if mask is None or mask.shape != (runtime["image_height"], runtime["image_width"]):
                raise ValueError(f"Mask dimensions must match the video: {source / filename}")
            shutil.copyfile(source / filename, paths[name] / filename)
    if "contact_labels" in annotations:
        labels = annotations["contact_labels"]
        load_contact_labels(labels, expected_num_frames=num_frames)
        shutil.copyfile(labels, paths["contact_dir"] / "contact_labels.npz")
    shutil.copyfile(annotations["active_joints"], paths["active_joint_dir"] / "result.json")


def _estimate_depth_and_human(paths, config, timing):
    if len(list(paths["human_mask_dir"].glob("*.png"))) != len(list(paths["frames_dir"].glob("*.jpg"))):
        from pipeline.reconstruction.preprocess.segmentation.sam3_masks import run_sam3_masks

        timing.run("human_masks", lambda: run_sam3_masks(
            video_dir=paths["preprocess_dir"], output_dir=paths["human_mask_dir"], prompt="person",
            checkpoint_path=config["reconstruction"]["preprocess"]["segmentation"]["sam3_checkpoint_path"] or None,
        ))

    timing.run("depth", lambda: _run_depth(paths, config))
    timing.run("motion_incam", lambda: _run_sam3d_body_incam(paths, config))
    timing.run(
        "human_depth_alignment",
        lambda: _run_depth_alignment(paths, config, human_source="sam3d_body_incam"),
    )


def _preprocess_d3dhoi(paths, config, timing, object_input):
    if (paths["motion_dir"] / "result.pt").is_file() and not _camera_gravity_complete(paths, config):
        raise ValueError("Existing D3D-HOI motion uses a different or invalid gravity frame. Use a fresh work directory.")
    _estimate_depth_and_human(paths, config, timing)
    # Track lifting stays in camera coordinates, and table-plane fitting uses the 2D tracks.
    timing.run("tracks", lambda: _run_tracks(paths, config))
    timing.run("gravity_frame", lambda: _run_gravity_frame(paths, config))
    timing.run("motion_world_finalize", lambda: _finalize_sam3d_body_world(paths, config))
    timing.run("object_init", lambda: _initialize_d3dhoi_object(paths, config, object_input))


def _preprocess_robocasa(paths, runtime, config, timing, object_input):
    from pipeline.reconstruction.preprocess.robocasa_scene import install_camera, initialize_object

    preprocess_dir = paths["preprocess_dir"]
    timing.run("camera", lambda: install_camera(preprocess_dir, runtime, config))
    _estimate_depth_and_human(paths, config, timing)
    timing.run("motion_world_finalize", lambda: _finalize_sam3d_body_world(paths, config))
    timing.run("tracks", lambda: _run_tracks(paths, config))
    timing.run("object_init", lambda: initialize_object(preprocess_dir, config, object_input))


def run_reconstruction_preprocess(
    config, *, video_path: Path, output_dir: Path, object_input, annotations, contact_vlm=None,
):
    """Read the case annotations and produce the observations consumed by the solver."""
    if contact_vlm is None and "contact_labels" not in annotations:
        raise ValueError("Provide annotations.contact_labels or select a contact VLM.")
    timing = _PreprocessTimingRecorder(output_dir=output_dir, config=config)
    paths, runtime = timing.run(
        "prepare_frames", lambda: _prepare_preprocess_dir(output_dir, video_path, config),
    )
    timing.run("annotations", lambda: _install_case_annotations(paths, runtime, annotations))

    dataset = config["dataset"]
    if dataset == "d3dhoi":
        _preprocess_d3dhoi(paths, config, timing, object_input)
    elif dataset == "robocasa":
        _preprocess_robocasa(paths, runtime, config, timing, object_input)
    else:
        raise ValueError(f"Unsupported reconstruction dataset: {dataset}")
    if contact_vlm is not None:
        from pipeline.reconstruction.preprocess.contact.hmr import infer_contact_labels

        timing.run("contact_labels", lambda: infer_contact_labels(
            paths["preprocess_dir"],
            Path(config["reconstruction"]["preprocess"]["motion"]["sam3d_body"]["smplx_model_path"]),
            contact_vlm,
            paths["contact_dir"] / "contact_labels.npz",
        ))
    timing.run("depth_cleanup", lambda: _cleanup_dense_depth(paths, config))
    timing.complete(num_frames=int(runtime["num_frames"]), fps=float(runtime["fps"]))
    return paths["preprocess_dir"]


def run_reconstruction_solver(
    config,
    *,
    config_path: Path | None = None,
    output_dir: str | Path,
    object_input=None,
) -> dict[str, Any]:
    """Run object optimization from an existing reconstruction preprocess directory."""

    _ = config_path
    cfg = config["reconstruction"]
    assert cfg["method_type"] == "ours"
    if object_input is None:
        raise ValueError("An articulated object asset is required.")

    paths, runtime = _load_preprocess_dir(Path(output_dir), config)

    # Optimize object pose, articulation, scale, and render outputs.
    result_path = _run_solver(paths, runtime, config, object_input)

    print("\n[recon] optimization complete")
    print(f"  preprocess_dir: {paths['preprocess_dir']}")
    print(f"  output_dir: {paths['recon_output_dir']}")
    print(f"  result: {result_path}")

    return {
        "preprocess_dir": str(paths["preprocess_dir"]),
        "output_dir": str(paths["recon_output_dir"]),
        "result_path": str(result_path),
    }
