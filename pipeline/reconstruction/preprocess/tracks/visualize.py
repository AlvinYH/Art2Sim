#!/usr/bin/env python3
"""Render preprocessing 2D point tracks as colored RGB overlays."""

import argparse
import os
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np
import shutil

from pipeline.utils.io import list_frame_paths, load_video_fps


def run_track_overlay(
    *,
    video_dir: Path,
    track_npz: Path | str = "",
    output_video: Path | str = "",
    fps: float = 0.0,
    max_frames: int | None = None,
    max_points: int = 512,
    point_radius: int = 3,
    trail_len: int = 8,
    overlay_alpha: float = 0.85,
) -> Path:
    # 1. Resolve file layout and validate the track file.
    video_dir = Path(video_dir).resolve()
    frames_dir = video_dir / "frames"
    resolved_track_npz = Path(track_npz).resolve() if track_npz else video_dir / "tracks" / "tapip3d" / "tracks_2d.npz"
    output_path = Path(output_video).resolve() if output_video else resolved_track_npz.with_name("tracks_2d_overlay.mp4")

    if not frames_dir.exists():
        raise RuntimeError(f"frames dir not found: {frames_dir}")
    if not resolved_track_npz.exists():
        raise RuntimeError(f"track npz not found: {resolved_track_npz}")

    # 2. Load pixel tracks and render a deterministic subset if there are too many points.
    data = np.load(str(resolved_track_npz))
    tracks_2d = data["tracks_2d"].astype(np.float32)
    visibility = data["visibility"].astype(bool)
    keep_idx = _subsample_track_indices(tracks_2d.shape[1], int(max_points))
    tracks_2d = tracks_2d[:, keep_idx]
    visibility = visibility[:, keep_idx]

    frame_paths = list_frame_paths(frames_dir)
    resolved_fps = float(fps) if float(fps) > 0.0 else load_video_fps(video_dir)

    T, N = tracks_2d.shape[:2]
    print(f"[Track Overlay] {N} tracks, {T} frames, fps={resolved_fps:.1f}")

    colors = _make_point_colors(N)

    num_frames = min(len(frame_paths), T)
    if max_frames is not None:
        num_frames = min(num_frames, int(max_frames))

    # 3. Render into MP4 for human inspection.
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_exe = _resolve_imageio_ffmpeg_exe()
    if ffmpeg_exe:
        os.environ["IMAGEIO_FFMPEG_EXE"] = ffmpeg_exe
    writer = imageio.get_writer(str(output_path), fps=float(resolved_fps))
    try:
        for fi in range(num_frames):
            frame_bgr = cv2.imread(str(frame_paths[fi]), cv2.IMREAD_COLOR)
            if frame_bgr is None:
                raise RuntimeError(f"Failed to read frame: {frame_paths[fi]}")
            vis_frame = _draw_tracks(
                frame_bgr=frame_bgr,
                tracks_2d=tracks_2d,
                visibility=visibility,
                colors=colors,
                frame_idx=fi,
                point_radius=point_radius,
                trail_len=trail_len,
                overlay_alpha=overlay_alpha,
            )
            writer.append_data(cv2.cvtColor(vis_frame, cv2.COLOR_BGR2RGB))
            if fi % 30 == 0:
                print(f"  Rendered {fi}/{num_frames} frames ...")
    finally:
        writer.close()

    print(f"[Track Overlay] Saved: {output_path}")
    return output_path


def _make_point_colors(num_points: int) -> np.ndarray:
    """Generate distinct colors for each point using HSV colormap. Returns (N, 3) BGR."""
    hues = np.linspace(0, 179, num_points, endpoint=False, dtype=np.uint8)
    hsv = np.zeros((1, num_points, 3), dtype=np.uint8)
    hsv[0, :, 0] = hues
    hsv[0, :, 1] = 220
    hsv[0, :, 2] = 230
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    return bgr[0]  # (N, 3)


def _subsample_track_indices(num_tracks: int, max_points: int) -> np.ndarray:
    if max_points <= 0 or num_tracks <= max_points:
        return np.arange(num_tracks, dtype=np.int64)
    return np.linspace(0, num_tracks - 1, num=max_points, dtype=np.int64)


def _resolve_imageio_ffmpeg_exe() -> str | None:
    configured = os.environ.get("IMAGEIO_FFMPEG_EXE", "").strip()
    if configured:
        configured_path = Path(configured).expanduser()
        if configured_path.is_file() and os.access(configured_path, os.X_OK):
            return str(configured_path.resolve())
    for candidate in ("/usr/bin/ffmpeg", "/usr/local/bin/ffmpeg", shutil.which("ffmpeg") or ""):
        if not candidate:
            continue
        candidate_path = Path(candidate).expanduser()
        if candidate_path.is_file() and os.access(candidate_path, os.X_OK):
            return str(candidate_path.resolve())
    return None


def _draw_tracks(
    frame_bgr: np.ndarray,
    tracks_2d: np.ndarray,
    visibility: np.ndarray,
    colors: np.ndarray,
    frame_idx: int,
    point_radius: int,
    trail_len: int,
    overlay_alpha: float,
) -> np.ndarray:
    overlay = frame_bgr.copy()
    H, W = frame_bgr.shape[:2]
    num_tracks = tracks_2d.shape[1]
    trail_start = max(0, frame_idx - max(trail_len, 1) + 1)

    for ti in range(num_tracks):
        color = tuple(int(c) for c in colors[ti])
        prev_pt = None

        for hi in range(trail_start, frame_idx + 1):
            if not visibility[hi, ti]:
                prev_pt = None
                continue

            x, y = tracks_2d[hi, ti]
            if not (0 <= x < W and 0 <= y < H):
                prev_pt = None
                continue

            pt = (int(round(x)), int(round(y)))
            fade = 0.35 + 0.65 * ((hi - trail_start + 1) / float(frame_idx - trail_start + 1))
            fade_color = tuple(int(np.clip(c * fade, 0, 255)) for c in color)

            if prev_pt is not None:
                cv2.line(overlay, prev_pt, pt, fade_color, thickness=1, lineType=cv2.LINE_AA)
            if hi != frame_idx:
                cv2.circle(overlay, pt, max(point_radius - 1, 1), fade_color,
                           thickness=-1, lineType=cv2.LINE_AA)
            prev_pt = pt

        # Current frame: white outline + colored fill
        if visibility[frame_idx, ti]:
            x, y = tracks_2d[frame_idx, ti]
            if 0 <= x < W and 0 <= y < H:
                pt = (int(round(x)), int(round(y)))
                cv2.circle(overlay, pt, point_radius + 1, (255, 255, 255),
                           thickness=-1, lineType=cv2.LINE_AA)
                cv2.circle(overlay, pt, point_radius, color,
                           thickness=-1, lineType=cv2.LINE_AA)

    out = cv2.addWeighted(overlay, float(overlay_alpha), frame_bgr, 1.0 - float(overlay_alpha), 0.0)

    vis_count = int(visibility[frame_idx].sum())
    text = f"2D tracks  frame={frame_idx:04d}  visible={vis_count}/{num_tracks}"
    text_size, _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
    cv2.rectangle(out, (10, 10), (22 + text_size[0], 24 + text_size[1]), (0, 0, 0), thickness=-1)
    cv2.putText(out, text, (16, 16 + text_size[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

    return out


def main():
    parser = argparse.ArgumentParser(description="Overlay 2D point tracks on RGB video frames")
    parser.add_argument("--video_dir", type=str, required=True,
                        help="Sequence directory with frames/ and preprocess meta")
    parser.add_argument("--track_npz", type=str, default="",
                        help="Override path to tracks_2d.npz")
    parser.add_argument("--output_video", type=str, default="",
                        help="Output mp4 path")
    parser.add_argument("--fps", type=float, default=0.0)
    parser.add_argument("--max_frames", type=int, default=None)
    parser.add_argument("--max_points", type=int, default=512)
    parser.add_argument("--point_radius", type=int, default=3)
    parser.add_argument("--trail_len", type=int, default=8)
    parser.add_argument("--overlay_alpha", type=float, default=0.85)
    args = parser.parse_args()

    run_track_overlay(
        video_dir=Path(args.video_dir),
        track_npz=Path(args.track_npz) if args.track_npz else "",
        output_video=Path(args.output_video) if args.output_video else "",
        fps=float(args.fps),
        max_frames=None if args.max_frames is None else int(args.max_frames),
        max_points=int(args.max_points),
        point_radius=int(args.point_radius),
        trail_len=int(args.trail_len),
        overlay_alpha=float(args.overlay_alpha),
    )


if __name__ == "__main__":
    main()
