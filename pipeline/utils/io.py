"""Shared pipeline I/O helpers for images, videos, and debug outputs."""

from __future__ import annotations

import atexit
import json
import queue
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import cv2
import imageio.v2 as imageio
import numpy as np
from PIL import Image


CRF = 23


@dataclass
class _ImageWriteTask:
    path: str
    image: np.ndarray
    backend: str


class AsyncImageSaver:
    """Background image writer with a bounded queue."""

    def __init__(self, max_queue_size: int = 64):
        self._queue: queue.Queue[object] = queue.Queue(maxsize=max(int(max_queue_size), 1))
        self._stop_token = object()
        self._thread = threading.Thread(
            target=self._worker,
            name="async-image-saver",
            daemon=True,
        )
        self._error: Optional[BaseException] = None
        self._closed = False
        self._thread.start()

    def _worker(self) -> None:
        queue_take = getattr(queue.Queue, "get")
        while True:
            task = queue_take(self._queue)
            try:
                if task is self._stop_token:
                    return
                if not isinstance(task, _ImageWriteTask):
                    raise TypeError(f"Unexpected task type: {type(task)!r}")
                path = Path(task.path)
                path.parent.mkdir(parents=True, exist_ok=True)
                if task.backend == "cv2":
                    ok = cv2.imwrite(str(path), task.image)
                    if not ok:
                        raise RuntimeError(f"cv2.imwrite failed: {path}")
                elif task.backend == "imageio":
                    imageio.imwrite(str(path), task.image)
                else:
                    raise ValueError(f"Unsupported image backend: {task.backend}")
            except BaseException as exc:  # pragma: no cover - background thread
                self._error = exc
            finally:
                self._queue.task_done()

    def _raise_if_failed(self) -> None:
        if self._error is not None:
            raise RuntimeError("Async image saver worker failed") from self._error

    def submit(self, path: Path | str, image: np.ndarray, backend: str = "imageio") -> None:
        if self._closed:
            raise RuntimeError("AsyncImageSaver is already closed")
        self._raise_if_failed()
        payload = np.ascontiguousarray(np.array(image, copy=True))
        self._queue.put(_ImageWriteTask(path=str(path), image=payload, backend=str(backend)))

    def flush(self) -> None:
        self._queue.join()
        self._raise_if_failed()

    def close(self) -> None:
        if self._closed:
            return
        self.flush()
        self._queue.put(self._stop_token)
        self._queue.join()
        self._thread.join()
        self._closed = True
        self._raise_if_failed()


_DEFAULT_IMAGE_SAVER: Optional[AsyncImageSaver] = None
_DEFAULT_LOCK = threading.Lock()


def get_async_image_saver() -> AsyncImageSaver:
    global _DEFAULT_IMAGE_SAVER
    with _DEFAULT_LOCK:
        if _DEFAULT_IMAGE_SAVER is None:
            _DEFAULT_IMAGE_SAVER = AsyncImageSaver()
        return _DEFAULT_IMAGE_SAVER


def async_imwrite(path: Path | str, image: np.ndarray, backend: str = "imageio") -> None:
    get_async_image_saver().submit(path=path, image=image, backend=backend)


def flush_async_image_saves() -> None:
    global _DEFAULT_IMAGE_SAVER
    with _DEFAULT_LOCK:
        saver = _DEFAULT_IMAGE_SAVER
    if saver is not None:
        saver.flush()


def close_async_image_saver() -> None:
    global _DEFAULT_IMAGE_SAVER
    with _DEFAULT_LOCK:
        saver = _DEFAULT_IMAGE_SAVER
        _DEFAULT_IMAGE_SAVER = None
    if saver is not None:
        saver.close()


atexit.register(close_async_image_saver)


def list_frame_paths(frames_dir: Path) -> List[Path]:
    """List RGB frames in numeric filename order."""
    if not frames_dir.is_dir():
        raise FileNotFoundError(f"Frame directory not found: {frames_dir}")
    exts = (".png", ".jpg", ".jpeg")
    paths = [path for path in frames_dir.iterdir() if path.is_file() and path.suffix.lower() in exts]
    if not paths:
        raise RuntimeError(f"No frames found in: {frames_dir}")

    def _key(path: Path) -> tuple:
        try:
            return 0, int(path.stem), path.suffix.lower(), path.name
        except ValueError:
            return 1, path.stem.lower(), path.suffix.lower(), path.name

    return sorted(paths, key=_key)


def load_video_fps(video_dir: Path) -> float:
    """Read a positive finite FPS value from ``video_dir/meta.json``."""
    meta_path = video_dir / "meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Preprocess metadata not found: {meta_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    fps = float(meta["fps"])
    if not np.isfinite(fps) or fps <= 0.0:
        raise RuntimeError(f"Invalid preprocess fps in {meta_path}: {fps}")
    return fps


def load_frames(frames_dir: Path, max_frames: Optional[int] = None) -> List[np.ndarray]:
    """Load RGB frames from a frame directory."""
    paths = list_frame_paths(frames_dir)
    if max_frames is not None:
        paths = paths[:max_frames]
    frames = []
    for path in paths:
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"Failed to read frame: {path}")
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    return frames


def load_depth_sequence(depth_npy: Path, max_frames: Optional[int] = None) -> np.ndarray:
    """Load a metric depth sequence as a `(T, H, W)` float32 array."""
    depth = np.load(str(depth_npy)).astype(np.float32)
    if depth.ndim != 3:
        raise RuntimeError(f"Expected depth.npy shape (T,H,W), got {depth.shape}")
    if max_frames is not None:
        depth = depth[:max_frames]
    return depth


def save_mask(mask: np.ndarray, path: str | Path) -> Path:
    """Save one binary mask as a lossless, compressed 8-bit PNG."""
    path = Path(path)
    array = np.asarray(mask)
    if array.ndim == 3 and array.shape[0] == 1:
        array = array[0]
    if array.ndim == 3 and array.shape[-1] == 1:
        array = array[..., 0]
    if array.ndim != 2:
        raise ValueError(f"Mask must have shape (H,W), got {array.shape}: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    binary_u8 = (array != 0).astype(np.uint8) * 255
    Image.fromarray(binary_u8, mode="L").save(path, compress_level=1)
    return path


def load_mask(mask_dir: Path, frame_idx: int) -> np.ndarray:
    """Load one binary PNG mask as canonical uint8 values in ``{0, 1}``.

    Masks stay encoded as ``0/255`` grayscale PNGs on disk for compatibility
    and compression.  All in-memory pipeline consumers use ``0/1``.
    """
    path = mask_dir / f"{frame_idx:05d}.png"
    if not path.exists():
        raise RuntimeError(f"Mask not found: {path}")
    with Image.open(path) as image:
        grayscale = np.asarray(image.convert("L"), dtype=np.uint8)
    # Accept both historical 0/255 PNGs and any compact 0/1 uint8 PNGs.
    return (grayscale != 0).astype(np.uint8)


def load_mask_float(mask_dir: Path, frame_idx: int) -> np.ndarray:
    """Load one binary mask frame as canonical float32 values in ``{0, 1}``."""
    return load_mask(mask_dir, frame_idx).astype(np.float32)


def make_video_writer(output_path: str | Path, fps: int | float = 30):
    """Create an ffmpeg-backed RGB video writer with consistent encoding params."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fps_int = int(round(float(fps))) if float(fps) > 0 else 30

    class _WriterAdapter:
        def __init__(self, path: Path, fps_value: int):
            self._path = str(path)
            self._fps = int(fps_value)
            self._writer = None

        def append_data(self, frame: np.ndarray) -> None:
            frame_np = np.asarray(frame)
            if frame_np.ndim != 3 or frame_np.shape[2] != 3:
                raise ValueError(f"Expected RGB frame with shape (H, W, 3), got {frame_np.shape}")
            if frame_np.dtype != np.uint8:
                frame_np = np.clip(frame_np, 0, 255).astype(np.uint8)
            if self._writer is None:
                self._writer = imageio.get_writer(
                    self._path,
                    format="ffmpeg",
                    fps=self._fps,
                    codec="libx264",
                    output_params=["-pix_fmt", "yuv420p", "-crf", str(CRF)],
                )
            self._writer.append_data(frame_np)

        def close(self) -> None:
            if self._writer is not None:
                self._writer.close()
                self._writer = None

    return _WriterAdapter(output_path, fps_int)


def get_video_lwh(video_path: str | Path) -> tuple[int, int, int]:
    """Return video length, width, and height without depending on external model repos."""
    video_path = Path(video_path)
    if video_path.is_dir():
        frame_paths = list_frame_paths(video_path)
        first = cv2.imread(str(frame_paths[0]), cv2.IMREAD_COLOR)
        if first is None:
            raise RuntimeError(f"Failed to read first frame: {frame_paths[0]}")
        height, width = first.shape[:2]
        return int(len(frame_paths)), int(width), int(height)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    try:
        length = int(round(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        width = int(round(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
        height = int(round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        if width <= 0 or height <= 0:
            ok, frame = cap.read()
            if not ok or frame is None:
                raise RuntimeError(f"Video has no readable frames: {video_path}")
            height, width = frame.shape[:2]
        if length <= 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            length = 0
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                length += 1
        if length <= 0:
            raise RuntimeError(f"Video has no frames: {video_path}")
        return int(length), int(width), int(height)
    finally:
        cap.release()


def get_video_reader(video_path: str | Path):
    """Create an RGB video reader."""
    video_path = Path(video_path)
    if video_path.is_dir():
        class _FrameDirReader:
            def __init__(self, frames_dir: Path):
                self._frame_paths = list_frame_paths(frames_dir)

            def __iter__(self):
                for frame_path in self._frame_paths:
                    bgr = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
                    if bgr is None:
                        raise RuntimeError(f"Failed to read frame: {frame_path}")
                    yield cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

            def close(self) -> None:
                return None

        return _FrameDirReader(video_path)
    return imageio.get_reader(str(video_path))
