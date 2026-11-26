"""Estimate Depth Anything 3 depth from RGB frames."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np
import torch

from pipeline.reconstruction.preprocess.camera.io import (
    frame0_geometry_path,
    load_camera_meta,
    write_camera_intrinsics,
)
from pipeline.utils.io import list_frame_paths, load_video_fps


os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

PROJECT_ROOT = Path(__file__).resolve().parents[4]
DA3_SRC_ROOT = (PROJECT_ROOT / "submodules" / "Depth-Anything-3" / "src").resolve()
def _install_da3_path() -> Path:
    """Expose the local Depth-Anything-3 checkout for imports."""
    if not DA3_SRC_ROOT.exists():
        raise RuntimeError(f"Depth-Anything-3 src not found at: {DA3_SRC_ROOT}")
    if str(DA3_SRC_ROOT) not in sys.path:
        sys.path.insert(0, str(DA3_SRC_ROOT))
    return DA3_SRC_ROOT


def _write_depth_debug_video(depth_arr: np.ndarray, output_path: Path, *, fps: float) -> None:
    """Write a colorized metric-depth preview without depending on DA3 app utils."""
    depth = np.asarray(depth_arr, dtype=np.float32)
    valid = np.isfinite(depth) & (depth > 0.0)
    if np.any(valid):
        vmin, vmax = np.percentile(depth[valid], [2.0, 98.0]).astype(np.float32)
    else:
        vmin, vmax = np.float32(0.0), np.float32(1.0)
    if not np.isfinite(vmin) or not np.isfinite(vmax) or float(vmax - vmin) < 1e-6:
        vmin, vmax = np.float32(0.0), np.float32(1.0)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(
        str(output_path),
        fps=float(fps),
        codec="libx264",
        quality=8,
        macro_block_size=None,
    )
    try:
        for frame in depth:
            frame_valid = np.isfinite(frame) & (frame > 0.0)
            norm = np.clip((frame - float(vmin)) / float(vmax - vmin), 0.0, 1.0)
            gray = (norm * 255.0).astype(np.uint8)
            color = cv2.applyColorMap(gray, cv2.COLORMAP_TURBO)
            color = cv2.cvtColor(color, cv2.COLOR_BGR2RGB)
            color[~frame_valid] = 0
            writer.append_data(color)
    finally:
        writer.close()


def _resolve_model_dir(model_dir: str) -> Path:
    resolved = Path(model_dir).expanduser()
    if not resolved.is_absolute():
        resolved = (PROJECT_ROOT / resolved).resolve()

    if not resolved.exists():
        raise RuntimeError(
            f"Depth-Anything-3 model_dir not found: {resolved}\n"
            "Expected a local checkpoint directory containing config.json and model.safetensors."
        )
    if not (resolved / "config.json").is_file() or not (resolved / "model.safetensors").is_file():
        raise RuntimeError(
            f"Invalid Depth-Anything-3 model_dir: {resolved}\n"
            "Expected files: config.json and model.safetensors."
        )
    return resolved


def _load_first_frame_shape(frame_path: Path) -> tuple[int, int]:
    bgr = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f"Failed to read frame: {frame_path}")
    return int(bgr.shape[0]), int(bgr.shape[1])


def _resize_sequence(seq: np.ndarray, height: int, width: int, interpolation: int) -> np.ndarray:
    if seq.shape[1:3] == (height, width):
        return seq.astype(np.float32, copy=True)
    resized = [cv2.resize(frame, (width, height), interpolation=interpolation) for frame in seq]
    return np.stack(resized, axis=0).astype(np.float32)


def _scale_intrinsics_sequence(intrinsics: np.ndarray, src_h: int, src_w: int, dst_h: int, dst_w: int) -> np.ndarray:
    if intrinsics.ndim != 3 or intrinsics.shape[1:] != (3, 3):
        raise RuntimeError(f"Invalid DA3 intrinsics shape: {intrinsics.shape}")
    K = intrinsics.astype(np.float32, copy=True)
    sx = float(dst_w - 1) / float(max(src_w - 1, 1))
    sy = float(dst_h - 1) / float(max(src_h - 1, 1))
    K[:, 0, :] *= sx
    K[:, 1, :] *= sy
    return K


def _unproject_depth(depth: np.ndarray, K: np.ndarray) -> np.ndarray:
    height, width = depth.shape
    yy, xx = np.meshgrid(
        np.arange(height, dtype=np.float32),
        np.arange(width, dtype=np.float32),
        indexing="ij",
    )
    z = depth.astype(np.float32)
    fx = max(float(K[0, 0]), 1.0e-6)
    fy = max(float(K[1, 1]), 1.0e-6)
    x = (xx - float(K[0, 2])) * z / fx
    y = (yy - float(K[1, 2])) * z / fy
    return np.stack([x, y, z], axis=-1).astype(np.float32)


def _build_streaming_chunks(num_frames: int, chunk_size: int, overlap: int) -> list[tuple[int, int]]:
    if chunk_size <= 0 or chunk_size >= num_frames:
        return [(0, num_frames)]
    if overlap < 0 or overlap >= chunk_size:
        raise RuntimeError(f"Invalid DA3 streaming overlap={overlap} for chunk_size={chunk_size}")

    step = chunk_size - overlap
    chunks = []
    for start in range(0, num_frames, step):
        end = min(start + chunk_size, num_frames)
        chunks.append((start, end))
        if end == num_frames:
            break
    return chunks


def _chunk_keep_slice(chunk_idx: int, num_chunks: int, chunk_len: int, overlap: int) -> slice:
    if num_chunks == 1 or overlap <= 0:
        return slice(0, chunk_len)
    if chunk_idx == num_chunks - 1:
        return slice(0, chunk_len)
    return slice(0, max(chunk_len - overlap, 0))


def _estimate_overlap_scale(prev_depth: np.ndarray, curr_depth: np.ndarray) -> float:
    """Estimate a robust scalar that maps current chunk depth into previous scale."""
    if prev_depth.size == 0 or curr_depth.size == 0:
        return 1.0
    n = min(prev_depth.shape[0], curr_depth.shape[0])
    if n <= 0:
        return 1.0
    prev = prev_depth[-n:].astype(np.float32, copy=False)
    curr = curr_depth[:n].astype(np.float32, copy=False)
    valid = np.isfinite(prev) & np.isfinite(curr) & (prev > 1.0e-6) & (curr > 1.0e-6)
    if int(valid.sum()) < 1024:
        return 1.0
    ratios = prev[valid] / curr[valid]
    ratios = ratios[np.isfinite(ratios) & (ratios > 0.05) & (ratios < 20.0)]
    if ratios.size < 1024:
        return 1.0
    scale = float(np.median(ratios))
    if not np.isfinite(scale) or scale <= 0.0:
        return 1.0
    return scale


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def run_da3(video_dir: Path, recon_cfg) -> Path:
    """Estimate Depth Anything 3 depth from RGB frames."""

    # 1. Prepare folders and validate frames.
    video_dir = Path(video_dir).resolve()
    depth_cfg = recon_cfg["preprocess"]["depth"]
    da3_cfg = depth_cfg["da3"]
    debug_mode = recon_cfg["preprocess"]["debug_mode"]
    depth_mode = recon_cfg["depth_mode"]
    frames_dir = video_dir / "frames"
    if not frames_dir.exists():
        raise RuntimeError(f"frames folder not found: {frames_dir}")

    depth_dir = video_dir / "depth"
    depth_dir.mkdir(parents=True, exist_ok=True)
    frame_paths = list_frame_paths(frames_dir)
    image_height, image_width = _load_first_frame_shape(frame_paths[0])
    camera_cfg = recon_cfg["preprocess"].get("camera", {})
    intrinsics_mode = str(camera_cfg.get("intrinsics_mode", "estimated")).strip().lower()
    if intrinsics_mode not in {"estimated", "supplied"}:
        raise RuntimeError(
            "preprocess.camera.intrinsics_mode must be 'estimated' or 'supplied', "
            f"got {intrinsics_mode!r}"
        )
    supplied_K0: np.ndarray | None = None
    if intrinsics_mode == "supplied":
        camera = load_camera_meta(video_dir)
        try:
            supplied_K0 = np.asarray(camera["intrinsics"]["K_fullimg"], dtype=np.float32).reshape(3, 3)
        except (KeyError, TypeError, ValueError) as exc:
            raise RuntimeError(
                "preprocess.camera.intrinsics_mode='supplied' requires a valid camera/meta.json "
                "before DA3 runs"
            ) from exc
        if not np.isfinite(supplied_K0).all():
            raise RuntimeError("Supplied camera intrinsics contain non-finite values")
        if int(camera.get("image_height", -1)) != image_height or int(camera.get("image_width", -1)) != image_width:
            raise RuntimeError(
                "Supplied camera metadata dimensions do not match DA3 input frames: "
                f"camera={(camera.get('image_width'), camera.get('image_height'))} "
                f"frames={(image_width, image_height)}"
            )

    # 2. Load Depth-Anything-3 from the local submodule and local checkpoint directory.
    _install_da3_path()
    from depth_anything_3.api import DepthAnything3  # type: ignore

    model_dir_cfg = da3_cfg["model_dir"]
    process_res = da3_cfg["process_res"]
    process_res_method = da3_cfg["process_res_method"]
    confidence_quantile = da3_cfg["confidence_quantile"]
    use_ray_pose = da3_cfg["use_ray_pose"]
    ref_view_strategy = da3_cfg["ref_view_strategy"]
    streaming = da3_cfg["streaming"]
    chunk_size = da3_cfg["chunk_size"]
    overlap = da3_cfg["overlap"]
    scale_overlap = da3_cfg["scale_overlap"]

    if not isinstance(model_dir_cfg, str) or not model_dir_cfg:
        raise RuntimeError(f"Invalid da3.model_dir: {model_dir_cfg!r}")
    if not _is_int(process_res):
        raise RuntimeError(f"Invalid da3.process_res type: {type(process_res).__name__}")
    if process_res <= 0:
        raise RuntimeError(f"Invalid da3.process_res: {process_res}")
    if not isinstance(process_res_method, str):
        raise RuntimeError(f"Invalid da3.process_res_method type: {type(process_res_method).__name__}")
    if process_res_method not in {"upper_bound_resize", "upper_bound_crop", "lower_bound_resize", "lower_bound_crop"}:
        raise RuntimeError(f"Invalid da3.process_res_method: {process_res_method}")
    if not isinstance(confidence_quantile, float):
        raise RuntimeError(f"Invalid da3.confidence_quantile type: {type(confidence_quantile).__name__}")
    if not (0.0 <= confidence_quantile < 1.0):
        raise RuntimeError(f"Invalid da3.confidence_quantile: {confidence_quantile}")
    if not isinstance(use_ray_pose, bool):
        raise RuntimeError(f"Invalid da3.use_ray_pose type: {type(use_ray_pose).__name__}")
    if not isinstance(ref_view_strategy, str):
        raise RuntimeError(f"Invalid da3.ref_view_strategy type: {type(ref_view_strategy).__name__}")
    if not isinstance(streaming, bool):
        raise RuntimeError(f"Invalid da3.streaming type: {type(streaming).__name__}")
    if not _is_int(chunk_size):
        raise RuntimeError(f"Invalid da3.chunk_size type: {type(chunk_size).__name__}")
    if chunk_size < 0:
        raise RuntimeError(f"Invalid da3.chunk_size: {chunk_size}")
    if not _is_int(overlap):
        raise RuntimeError(f"Invalid da3.overlap type: {type(overlap).__name__}")
    if not isinstance(scale_overlap, bool):
        raise RuntimeError(f"Invalid da3.scale_overlap type: {type(scale_overlap).__name__}")
    if not streaming:
        overlap = 0

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_dir = _resolve_model_dir(model_dir_cfg)
    chunk_indices = _build_streaming_chunks(len(frame_paths), chunk_size if streaming else 0, overlap)
    print(
        f"[DA3] {len(frame_paths)} frames; model_dir={model_dir}; process_res={process_res}; "
        f"method={process_res_method}; depth_mode={depth_mode}; "
        f"streaming={streaming}; chunks={len(chunk_indices)}; chunk_size={chunk_size}; overlap={overlap}"
    )
    model = DepthAnything3.from_pretrained(str(model_dir), local_files_only=True)
    model = model.to(device).eval()

    # 3. Run DA3 inference with a DA3-Streaming style sliding window. The official
    # streaming script additionally aligns full camera trajectories; this wrapper
    # keeps the downstream depth/cache contract and only uses overlap to avoid OOM.
    depth_parts: list[np.ndarray] = []
    conf_parts: list[np.ndarray | None] = []
    K0_processed: np.ndarray | None = None
    prev_scaled_depth: np.ndarray | None = None
    with torch.no_grad():
        for chunk_idx, (start, end) in enumerate(chunk_indices):
            print(
                f"[DA3] inference chunk {chunk_idx + 1}/{len(chunk_indices)} "
                f"frames {start}:{end}/{len(frame_paths)}",
                flush=True,
            )
            prediction = model.inference(
                [str(p) for p in frame_paths[start:end]],
                infer_gs=False,
                process_res=process_res,
                process_res_method=process_res_method,
                use_ray_pose=use_ray_pose,
                ref_view_strategy=ref_view_strategy,
            )
            depth_chunk = np.asarray(prediction.depth, dtype=np.float32)
            if depth_chunk.ndim != 3:
                raise RuntimeError(f"Invalid DA3 chunk depth shape: {depth_chunk.shape}")

            scale = 1.0
            if scale_overlap and prev_scaled_depth is not None and overlap > 0:
                scale = _estimate_overlap_scale(prev_scaled_depth, depth_chunk)
            depth_chunk = depth_chunk * np.float32(scale)

            conf_chunk = None if prediction.conf is None else np.asarray(prediction.conf, dtype=np.float32)
            if K0_processed is None and intrinsics_mode == "estimated":
                if prediction.intrinsics is None:
                    raise RuntimeError("DA3 did not return first-frame intrinsics; cannot build camera cache")
                int_chunk = np.asarray(prediction.intrinsics, dtype=np.float32)
                if int_chunk.ndim != 3 or int_chunk.shape[1:] != (3, 3) or int_chunk.shape[0] <= 0:
                    raise RuntimeError(f"Invalid DA3 intrinsics shape for first chunk: {int_chunk.shape}")
                K0_processed = int_chunk[0].astype(np.float32, copy=True)

            keep = _chunk_keep_slice(chunk_idx, len(chunk_indices), depth_chunk.shape[0], overlap)
            depth_parts.append(depth_chunk[keep])
            conf_parts.append(None if conf_chunk is None else conf_chunk[keep])
            prev_scaled_depth = depth_chunk

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    depth_processed = np.concatenate(depth_parts, axis=0)
    if depth_processed.ndim != 3:
        raise RuntimeError(f"Invalid DA3 depth shape: {depth_processed.shape}")
    if depth_processed.shape[0] != len(frame_paths):
        raise RuntimeError(f"DA3 frame count mismatch: got {depth_processed.shape[0]}, expected {len(frame_paths)}")

    if all(conf_part is None for conf_part in conf_parts):
        conf_processed = None
    else:
        conf_processed = np.concatenate(
            [np.zeros_like(depth_part, dtype=np.float32) if conf_part is None else conf_part for depth_part, conf_part in zip(depth_parts, conf_parts)],
            axis=0,
        )
    confidence_threshold = np.array([np.nan], dtype=np.float32)
    if conf_processed is not None:
        finite_conf = conf_processed[np.isfinite(conf_processed)]
        if finite_conf.size > 0:
            threshold = float(np.quantile(finite_conf, confidence_quantile))
            confidence_threshold[0] = threshold

    # The common pipeline interface expects depth maps in the original frame coordinates.
    depth_arr = _resize_sequence(depth_processed, image_height, image_width, cv2.INTER_LINEAR)
    if conf_processed is not None:
        conf_arr = _resize_sequence(conf_processed, image_height, image_width, cv2.INTER_LINEAR)
        if np.isfinite(confidence_threshold[0]):
            depth_arr[conf_arr < float(confidence_threshold[0])] = 0.0
    depth_arr[~np.isfinite(depth_arr)] = 0.0
    depth_arr[depth_arr < 0.0] = 0.0

    # 4. Write depth outputs and the canonical preprocess camera artifact.
    depth_npy = depth_dir / "depth_raw.npy"
    np.save(str(depth_npy), depth_arr.astype(np.float32))

    if intrinsics_mode == "supplied":
        if supplied_K0 is None:
            raise AssertionError("supplied intrinsics were not initialized")
        K0_fullimg = supplied_K0
    else:
        if K0_processed is None:
            raise RuntimeError("DA3 did not produce first-frame intrinsics")
        K0_fullimg = _scale_intrinsics_sequence(
            K0_processed.reshape(1, 3, 3),
            src_h=int(depth_processed.shape[1]),
            src_w=int(depth_processed.shape[2]),
            dst_h=image_height,
            dst_w=image_width,
        )[0].astype(np.float32, copy=True)
    points0 = _unproject_depth(depth_arr[0], K0_fullimg)
    if intrinsics_mode == "estimated":
        write_camera_intrinsics(
            video_dir,
            source="da3",
            producer="depth_anything_3",
            K_fullimg=K0_fullimg,
            image_height=int(image_height),
            image_width=int(image_width),
            num_frames=int(len(frame_paths)),
        )
    else:
        print("[DA3] keeping supplied camera intrinsics; DA3 depth is not permitted to overwrite calibration", flush=True)
    frame0_geom_path = frame0_geometry_path(video_dir)
    frame0_geom_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        str(frame0_geom_path),
        points=points0.astype(np.float32),
        depth=depth_arr[0].astype(np.float32),
        valid_mask=(np.isfinite(depth_arr[0]) & (depth_arr[0] > 0.0)),
        frame_path=np.array(str(frame_paths[0])),
        source=np.array(["da3"]),
    )

    # 5. Write optional debug visualization.
    if debug_mode:
        depth_vis_path = depth_dir / "depth_raw_vis.mp4"
        _write_depth_debug_video(depth_arr, depth_vis_path, fps=load_video_fps(video_dir))
        print(f"[DA3] saved debug vis: {depth_vis_path}")

    print(f"[DA3] saved depth: {depth_npy} shape={depth_arr.shape} dtype={depth_arr.dtype}")
    print(f"[DA3] saved camera meta: {video_dir / 'camera' / 'meta.json'}")
    print(f"[DA3] saved frame0 geometry: {frame0_geom_path}")
    return depth_npy
