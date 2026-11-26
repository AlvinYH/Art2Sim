"""Align raw monocular depth to rendered human depth."""

from __future__ import annotations

from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np
import torch
from pipeline.renderers.mesh import MeshRenderer
from pipeline.reconstruction.preprocess.camera.io import load_camera_meta
from pipeline.utils.camera_utils import make_image_camera
from pipeline.utils.human_utils import compute_human_visual_state
from pipeline.utils.io import list_frame_paths, load_video_fps


HUMAN_MASK_THRESH = 127
HUMAN_MASK_ERODE_KERNEL = (5, 5)
SMPL_DEPTH_MIN_M = 1e-4
METRIC_DEPTH_MIN_M = 1e-4
RELATIVE_DISPARITY_MIN = 1e-6
RELATIVE_MIN_VALID_PAIRS = 256
METRIC_MIN_VALID_PAIRS = 64
AFFINE_RANSAC_ITERS = 1000
AFFINE_RANSAC_TAU_M = 0.001
def _fit_lstsq(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Fit y = scale * x + offset for relative-depth disparity alignment."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.size == 0:
        raise RuntimeError("No valid pairs for least-squares fitting")
    A = np.stack((x, np.ones_like(x)), axis=1)
    scale, offset = np.linalg.lstsq(A, y, rcond=None)[0]
    if not np.isfinite(scale) or not np.isfinite(offset):
        raise RuntimeError(f"Invalid least-squares result: scale={scale}, offset={offset}")
    return float(scale), float(offset)


def _depth_from_disparity(disparity: np.ndarray) -> np.ndarray:
    """Convert aligned disparity to metric depth while preserving invalid zeros."""
    valid = np.isfinite(disparity) & (disparity > RELATIVE_DISPARITY_MIN)
    depth = np.zeros_like(disparity, dtype=np.float32)
    depth[valid] = 1.0 / disparity[valid]
    return depth


def _erode_human_mask(mask: np.ndarray) -> np.ndarray:
    """Shrink the human mask so boundary pixels do not dominate the depth fit."""
    kernel = np.ones(HUMAN_MASK_ERODE_KERNEL, dtype=np.uint8)
    return cv2.erode((mask > HUMAN_MASK_THRESH).astype(np.uint8), kernel, iterations=1) > 0


def _ransac_affine(
    x: np.ndarray,
    y: np.ndarray,
    *,
    n_iters: int = AFFINE_RANSAC_ITERS,
    tau: float = AFFINE_RANSAC_TAU_M,
    rng: np.random.Generator | None = None,
) -> tuple[float, float, int]:
    """RANSAC fit of ``y ≈ s*x + b`` for metric human-depth alignment.

    Reference from arXiv:2512.06368, §3.2.1:
      - sample 2 points to fit ``y = s*x + b``
      - inlier residual threshold ``tau = 0.001`` on depth values (meters)
      - ``n_iters = 1000`` iterations
      - keep the (s, b) from the iteration with the largest inlier count

    Returns ``(s, b, best_inlier_count)``.
    """
    n = int(x.size)
    if n < 2:
        return 1.0, 0.0, 0
    if rng is None:
        rng = np.random.default_rng(0)
    s_best, b_best = 1.0, 0.0
    best_count = -1
    for _ in range(n_iters):
        i, j = rng.choice(n, size=2, replace=False)
        x1, x2 = float(x[i]), float(x[j])
        if abs(x1 - x2) < 1e-10:
            continue
        y1, y2 = float(y[i]), float(y[j])
        s = (y1 - y2) / (x1 - x2)
        b = y1 - s * x1
        residuals = np.abs(y - (s * x + b))
        count = int((residuals < tau).sum())
        if count > best_count:
            best_count = count
            s_best, b_best = s, b
    return float(s_best), float(b_best), max(best_count, 0)


def _fit_global_metric_transform(
    fit_x: np.ndarray,
    fit_y: np.ndarray,
    *,
    metric_fit: str,
) -> tuple[float, float]:
    """Fit one metric-depth transform shared by every frame in the clip."""
    x = np.asarray(fit_x, dtype=np.float32).reshape(-1)
    y = np.asarray(fit_y, dtype=np.float32).reshape(-1)
    valid = np.isfinite(x) & np.isfinite(y) & (x > METRIC_DEPTH_MIN_M) & (y > METRIC_DEPTH_MIN_M)
    x, y = x[valid], y[valid]
    if x.size < METRIC_MIN_VALID_PAIRS:
        raise RuntimeError(f"Global metric depth alignment has too few pairs: {x.size}")
    if metric_fit == "offset_only":
        return 1.0, float(np.median(y - x))
    scale, offset, inlier_count = _ransac_affine(x, y)
    if inlier_count < METRIC_MIN_VALID_PAIRS:
        raise RuntimeError(f"Global affine depth alignment has too few inliers: {inlier_count}")
    return float(scale), float(offset)


def _load_mask(mask_dir: Path, t: int) -> np.ndarray:
    path = mask_dir / f"{t:05d}.png"
    if not path.exists():
        raise RuntimeError(f"Human mask not found: {path}")
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise RuntimeError(f"Failed to read human mask: {path}")
    return mask


def _render_smpl_depth_sequence(
    human_incam_seq: torch.Tensor,
    faces: np.ndarray,
    K_seq: torch.Tensor,
    height: int,
    width: int,
    device: torch.device,
    batch_size: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    depth_seq = []
    mask_seq = []
    renderer = MeshRenderer(
        device=device,
        background_color=(0.0, 0.0, 0.0),
        enable_antialiasing=False,
    )
    faces_t = torch.as_tensor(faces, dtype=torch.int32, device=device)
    verts_seq = human_incam_seq.to(device=device, dtype=torch.float32)
    K_seq_np = K_seq.detach().cpu().numpy().astype(np.float32)
    batch_size = max(int(batch_size), 1)
    for start in range(0, len(verts_seq), batch_size):
        end = min(start + batch_size, len(verts_seq))
        cameras = [
            make_image_camera(
                camera_intrinsics=K_seq_np[t],
                width=width,
                height=height,
            )
            for t in range(start, end)
        ]
        alpha_t, depth_t = renderer.render_mask_depth_batch(
            vertices=verts_seq[start:end],
            faces=faces_t,
            cameras=cameras,
        )
        mask_t = alpha_t > 1e-3
        depth_t = torch.where(mask_t, depth_t, torch.zeros_like(depth_t))
        depth_seq.append(depth_t.detach().cpu().numpy().astype(np.float32))
        mask_seq.append(mask_t.detach().cpu().numpy().astype(np.uint8))
    depth = np.concatenate(depth_seq, axis=0).astype(np.float32)
    mask = np.concatenate(mask_seq, axis=0).astype(np.uint8)
    depth[mask <= 0] = 0.0
    return depth, mask


def _resize_depth(depth: np.ndarray, width: int, height: int) -> np.ndarray:
    if depth.shape[:2] == (height, width):
        return depth.astype(np.float32, copy=False)
    return cv2.resize(np.asarray(depth, dtype=np.float32), (width, height), interpolation=cv2.INTER_LINEAR)


def _resize_mask(mask: np.ndarray, width: int, height: int) -> np.ndarray:
    if mask.shape[:2] == (height, width):
        return mask.astype(np.uint8, copy=False)
    return cv2.resize(np.asarray(mask, dtype=np.uint8), (width, height), interpolation=cv2.INTER_NEAREST)


def _scale_intrinsics(K: np.ndarray, sx: float, sy: float) -> np.ndarray:
    K_scaled = np.asarray(K, dtype=np.float32).copy()
    K_scaled[0, 0] *= float(sx)
    K_scaled[0, 2] *= float(sx)
    K_scaled[1, 1] *= float(sy)
    K_scaled[1, 2] *= float(sy)
    return K_scaled


def _build_fit_frames(T: int, frame_index: int, fit_stride: int) -> list[int]:
    if int(frame_index) >= 0:
        return [int(frame_index)]
    fit_stride = max(int(fit_stride), 1)
    frames = list(range(0, T, fit_stride))
    if not frames or frames[-1] != T - 1:
        frames.append(T - 1)
    return frames


def _interpolate_sparse(values: np.ndarray, valid_mask: np.ndarray, default: float) -> np.ndarray:
    out = np.full(values.shape, float(default), dtype=np.float32)
    idx = np.flatnonzero(valid_mask)
    if idx.size == 0:
        return out
    if idx.size == 1:
        out[:] = float(values[idx[0]])
        return out
    return np.interp(
        np.arange(values.shape[0], dtype=np.float32),
        idx.astype(np.float32),
        values[idx].astype(np.float32),
    ).astype(np.float32)


def _valid_depth_range(depth: np.ndarray, valid: np.ndarray) -> tuple[float, float]:
    if not np.any(valid):
        return np.nan, np.nan
    vals = depth[valid]
    lo = float(np.percentile(vals, 2.0))
    hi = float(np.percentile(vals, 98.0))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        lo = float(np.min(vals))
        hi = float(np.max(vals))
    return lo, hi


def _colorize_depth_shared(
    depth_a: np.ndarray,
    depth_b: np.ndarray,
    valid_a: np.ndarray,
    valid_b: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    all_vals = np.concatenate([depth_a[valid_a], depth_b[valid_b]], axis=0) if np.any(valid_a) or np.any(valid_b) else np.zeros((0,), dtype=np.float32)
    if all_vals.size == 0:
        lo, hi = 0.0, 1.0
    else:
        lo = float(np.percentile(all_vals, 2.0))
        hi = float(np.percentile(all_vals, 98.0))
        if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
            lo = float(np.min(all_vals))
            hi = float(np.max(all_vals))
        if hi <= lo:
            hi = lo + 1.0

    def _one(depth: np.ndarray, valid: np.ndarray) -> np.ndarray:
        out = np.full(depth.shape + (3,), 255, dtype=np.uint8)
        if np.any(valid):
            norm = np.clip((depth - lo) / (hi - lo), 0.0, 1.0)
            color = cv2.applyColorMap((norm * 255.0).astype(np.uint8), cv2.COLORMAP_TURBO)
            out[valid] = color[valid]
        return out

    return _one(depth_a, valid_a), _one(depth_b, valid_b)


def _diff_to_color(depth_ref: np.ndarray, depth_cmp: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, float]:
    diff = depth_cmp - depth_ref
    out = np.full(depth_ref.shape + (3,), 255, dtype=np.uint8)
    if not np.any(valid):
        return out, 1.0
    vmax = float(np.percentile(np.abs(diff[valid]), 98.0))
    vmax = max(vmax, 1e-3)
    norm = np.clip((diff / vmax + 1.0) * 0.5, 0.0, 1.0)
    out[valid] = cv2.applyColorMap((norm * 255.0).astype(np.uint8), cv2.COLORMAP_COOL)[valid]
    return out, vmax


def _write_text(img: np.ndarray, lines: list[str]) -> np.ndarray:
    out = img.copy()
    y = 28
    for line in lines:
        cv2.putText(out, line, (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(out, line, (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (10, 10, 10), 1, cv2.LINE_AA)
        y += 26
    return out


def _export_alignment_video(
    video_dir: Path,
    smpl_depth_seq: np.ndarray,
    smpl_mask_seq: np.ndarray,
    depth_aligned_seq: np.ndarray,
    frame_limit: int = -1,
) -> Path:
    frames_dir = video_dir / "frames"
    mask_dir = video_dir / "masks" / "human"
    out_path = video_dir / "depth" / "depth_aligned.mp4"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frame_paths = list_frame_paths(frames_dir)
    fps = load_video_fps(video_dir)
    T = min(len(frame_paths), depth_aligned_seq.shape[0], smpl_depth_seq.shape[0], smpl_mask_seq.shape[0])
    if frame_limit > 0:
        T = min(T, int(frame_limit))
    frame0 = cv2.imread(str(frame_paths[0]), cv2.IMREAD_COLOR)
    if frame0 is None:
        raise RuntimeError(f"Failed to read frame: {frame_paths[0]}")
    h, w = depth_aligned_seq[0].shape[:2]
    writer = imageio.get_writer(
        str(out_path),
        fps=fps,
        codec="libx264",
        macro_block_size=None,
        ffmpeg_log_level="error",
    )

    for t in range(T):
        rgb = cv2.imread(str(frame_paths[t]), cv2.IMREAD_COLOR)
        if rgb is None:
            raise RuntimeError(f"Failed to read frame: {frame_paths[t]}")
        if rgb.shape[:2] != (h, w):
            rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_LINEAR)
        mask_t = _load_mask(mask_dir, t)
        if mask_t.shape[:2] != (h, w):
            mask_t = cv2.resize(mask_t, (w, h), interpolation=cv2.INTER_NEAREST)
        mask_bin = mask_t > HUMAN_MASK_THRESH

        smpl_depth_t = smpl_depth_seq[t]
        smpl_mask_t = smpl_mask_seq[t] > 0
        valid_smpl = mask_bin & smpl_mask_t & np.isfinite(smpl_depth_t) & (smpl_depth_t > SMPL_DEPTH_MIN_M)
        aligned_depth_t = depth_aligned_seq[t]
        valid_aligned = mask_bin & np.isfinite(aligned_depth_t) & (aligned_depth_t > METRIC_DEPTH_MIN_M)
        smpl_vis, aligned_vis = _colorize_depth_shared(smpl_depth_t, aligned_depth_t, valid_smpl, valid_aligned)
        diff_vis, diff_vmax = _diff_to_color(smpl_depth_t, aligned_depth_t, valid_smpl & valid_aligned)
        smpl_lo, smpl_hi = _valid_depth_range(smpl_depth_t, valid_smpl)
        aligned_lo, aligned_hi = _valid_depth_range(aligned_depth_t, valid_aligned)

        rgb_panel = _write_text(rgb, [f"RGB", f"frame={t:05d}"])
        smpl_panel = _write_text(smpl_vis, [f"SMPL Depth", f"range=[{smpl_lo:.2f}, {smpl_hi:.2f}] m"])
        aligned_panel = _write_text(aligned_vis, [f"Aligned Depth", f"range=[{aligned_lo:.2f}, {aligned_hi:.2f}] m"])
        diff_panel = _write_text(diff_vis, [f"Depth Diff", f"range=[-{diff_vmax:.2f}, {diff_vmax:.2f}] m"])

        canvas = np.concatenate([rgb_panel, smpl_panel, aligned_panel, diff_panel], axis=1)
        writer.append_data(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    writer.close()
    return out_path


def run_human_depth_alignment(
    video_dir: Path,
    recon_cfg,
    *,
    motion_model: str = "gvhmr",
    human_source: str = "canonical_motion",
) -> Path:
    """Align depth values to the rendered human without changing the canonical world frame."""

    # 1. Prepare paths, read config, and validate upstream outputs.
    video_dir = Path(video_dir).resolve()
    depth_mode = recon_cfg["depth_mode"]
    preprocess_cfg = recon_cfg["preprocess"]
    debug_mode = preprocess_cfg["debug_mode"]
    depth_alignment_cfg = preprocess_cfg["human_depth_alignment"]
    depth_dir = video_dir / "depth"
    depth_dir.mkdir(parents=True, exist_ok=True)
    result_pt = video_dir / "motion" / "result.pt"
    incam_result_pt = video_dir / "motion" / "incam_result.pt"
    depth_raw_path = depth_dir / "depth_raw.npy"
    depth_aligned_path = depth_dir / "depth.npy"
    stats_path = depth_dir / "human_depth_alignment.npz"
    human_mask_dir = video_dir / "masks" / "human"
    outputs = [depth_aligned_path, stats_path]
    if (
        not bool(preprocess_cfg["overwrite"])
        and all(path.is_file() for path in outputs)
    ):
        print(f"[HumanDepthAlign] reuse {depth_aligned_path}")
        return depth_aligned_path

    metric_fit = depth_alignment_cfg["metric_fit"]
    metric_alignment_scope = str(depth_alignment_cfg["metric_alignment_scope"])
    max_pairs_per_frame = int(depth_alignment_cfg["max_pairs_per_frame"])
    frame_index = int(depth_alignment_cfg["frame_index"])
    fit_downsample = int(depth_alignment_cfg["fit_downsample"])
    fit_stride = int(depth_alignment_cfg["fit_stride"])
    render_batch_size = int(depth_alignment_cfg["render_batch_size"])

    human_source = str(human_source).strip()
    if human_source not in {"canonical_motion", "sam3d_body_incam"}:
        raise RuntimeError(f"Unsupported human_source: {human_source!r}")
    if human_source == "sam3d_body_incam" and motion_model != "sam3d_body":
        raise RuntimeError("human_source='sam3d_body_incam' requires motion_model='sam3d_body'")

    required_paths = [
        (depth_raw_path, "depth_raw.npy"),
        (human_mask_dir, "masks/human"),
    ]
    if human_source == "canonical_motion":
        required_paths.append((result_pt, "motion/result.pt"))
    else:
        required_paths.append((incam_result_pt, "motion/incam_result.pt"))
    for p, name in required_paths:
        if not p.exists():
            raise RuntimeError(f"{name} not found: {p}")

    if depth_mode not in {"relative", "metric"}:
        raise RuntimeError(f"Unsupported depth_mode: {depth_mode}")
    if motion_model not in {"gvhmr", "sam3d_body"}:
        raise RuntimeError(f"Unsupported motion_model: {motion_model}")
    if metric_fit not in {"offset_only", "affine"}:
        raise RuntimeError(f"Unsupported metric_fit: {metric_fit}")
    if metric_alignment_scope not in {"global", "per_frame"}:
        raise RuntimeError(
            "human_depth_alignment.metric_alignment_scope must be 'global' or 'per_frame', "
            f"got {metric_alignment_scope!r}"
        )
    if int(fit_downsample) < 1:
        raise RuntimeError(f"fit_downsample must be >= 1, got {fit_downsample}")
    if int(fit_stride) < 1:
        raise RuntimeError(f"fit_stride must be >= 1, got {fit_stride}")
    if int(render_batch_size) < 1:
        raise RuntimeError(f"render_batch_size must be >= 1, got {render_batch_size}")

    # 2. Load human geometry and render it in the camera frame.  The default path
    # decodes canonical world motion; the staged SAM3D path uses cached camera-space MHR vertices.
    depth_raw_seq = np.load(str(depth_raw_path)).astype(np.float32)
    camera = load_camera_meta(video_dir)
    if human_source == "canonical_motion":
        pred = torch.load(str(result_pt), map_location="cpu", weights_only=False)
        state, _ = compute_human_visual_state(
            pred,
            camera_meta=camera,
            flat_hand_mean=True,
            use_pca=False,
            device="cuda",
        )
        human_incam_seq = state["human_incam"]
        faces = np.asarray(state["faces"], dtype=np.int64)
    else:
        incam = torch.load(str(incam_result_pt), map_location="cpu", weights_only=False)
        if str(incam["motion_model"]) != "sam3d_body":
            raise RuntimeError(f"Unexpected incam motion_model={incam['motion_model']!r} at {incam_result_pt}")
        human_incam_seq = torch.as_tensor(np.asarray(incam["mhr_vertices_cam"], dtype=np.float32), dtype=torch.float32)
        faces = np.asarray(incam["mhr_faces"], dtype=np.int64)

    T = min(depth_raw_seq.shape[0], human_incam_seq.shape[0])
    K0 = np.asarray(camera["intrinsics"]["K_fullimg"], dtype=np.float32)
    if K0.shape != (3, 3):
        raise RuntimeError(f"camera/meta.json intrinsics.K_fullimg must be fixed (3,3), got {K0.shape}")
    K_seq = torch.as_tensor(np.repeat(K0.reshape(1, 3, 3), int(T), axis=0), dtype=torch.float32)
    h, w = depth_raw_seq[0].shape[:2]
    fit_h = max(h // int(fit_downsample), 1)
    fit_w = max(w // int(fit_downsample), 1)
    fit_sx = float(fit_w) / float(w)
    fit_sy = float(fit_h) / float(h)
    fit_frames = _build_fit_frames(T, frame_index=int(frame_index), fit_stride=int(fit_stride))
    K_fit = torch.as_tensor(
        np.stack(
            [_scale_intrinsics(K_seq[t].detach().cpu().numpy(), fit_sx, fit_sy) for t in fit_frames],
            axis=0,
        ),
        dtype=torch.float32,
    )
    print(
        f"[HumanDepthAlign] render fit frames={len(fit_frames)}/{T}, fit_size={fit_w}x{fit_h}, "
        f"fit_stride={max(int(fit_stride), 1)}, batch={int(render_batch_size)}"
    )
    smpl_depth_fit_seq, smpl_mask_fit_seq = _render_smpl_depth_sequence(
        human_incam_seq=human_incam_seq[fit_frames],
        faces=faces,
        K_seq=K_fit,
        height=fit_h,
        width=fit_w,
        device=torch.device("cuda"),
        batch_size=int(render_batch_size),
    )
    pair_x = []
    pair_y = []
    valid_counts = np.zeros((T,), dtype=np.int32)
    per_frame_median_residual = np.zeros((T,), dtype=np.float32)
    scale_global = 1.0
    offset_global = 0.0

    # 3. Estimate the depth transform from human-mask pixels shared with rendered SMPL.
    if depth_mode == "metric":
        # MoGe2 already produces metric depth, but it has a per-frame bias
        # vs the rendered SMPL/MHR human depth. Fit a single closed-form
        # transform per frame on the human-visible region, with two recipes:
        #   offset_only : y = x + b  (1 DoF, robust median)
        #   affine      : y = s*x + b (2 DoF RANSAC)
        print(
            f"[HumanDepthAlign] depth_mode=metric, motion_model={motion_model}, "
            f"human_source={human_source}, metric_fit={metric_fit}"
        )
        fit_x_chunks: list[np.ndarray] = []
        fit_y_chunks: list[np.ndarray] = []
        scale_per_frame = np.ones((T,), dtype=np.float32)
        offset_per_frame = np.zeros((T,), dtype=np.float32)

        for fit_idx, t in enumerate(fit_frames):
            depth_t = _resize_depth(depth_raw_seq[t], fit_w, fit_h)
            mask_t = _resize_mask(_load_mask(human_mask_dir, t), fit_w, fit_h)
            mask_eroded = _erode_human_mask(mask_t)
            smpl_depth_t = smpl_depth_fit_seq[fit_idx]
            smpl_mask_t = smpl_mask_fit_seq[fit_idx] > 0
            valid = mask_eroded & smpl_mask_t & np.isfinite(smpl_depth_t) & (smpl_depth_t > SMPL_DEPTH_MIN_M)
            valid &= np.isfinite(depth_t) & (depth_t > METRIC_DEPTH_MIN_M)
            idx = np.flatnonzero(valid.reshape(-1))
            if idx.size > max_pairs_per_frame:
                idx = np.random.choice(idx, size=max_pairs_per_frame, replace=False)

            scale_t = 1.0
            offset_t = 0.0
            if idx.size >= METRIC_MIN_VALID_PAIRS:
                x_t = depth_t.reshape(-1)[idx].astype(np.float32)
                y_t = smpl_depth_t.reshape(-1)[idx].astype(np.float32)
                if metric_fit == "offset_only":
                    offset_t = float(np.median(y_t - x_t))
                else:
                    s, b, _ = _ransac_affine(x_t, y_t)
                    scale_t, offset_t = float(s), float(b)
                fit_x_chunks.append(x_t)
                fit_y_chunks.append(y_t)
                valid_counts[t] = int(idx.size)
                aligned_t = scale_t * depth_t + offset_t
                aligned_valid = valid & np.isfinite(aligned_t) & (aligned_t > METRIC_DEPTH_MIN_M)
                if np.any(aligned_valid):
                    per_frame_median_residual[t] = float(np.median(smpl_depth_t[aligned_valid] - aligned_t[aligned_valid]))

            scale_per_frame[t] = scale_t
            offset_per_frame[t] = offset_t

        fit_x = np.concatenate(fit_x_chunks, axis=0) if fit_x_chunks else np.zeros((0,), dtype=np.float32)
        fit_y = np.concatenate(fit_y_chunks, axis=0) if fit_y_chunks else np.zeros((0,), dtype=np.float32)
        fit_valid = valid_counts > 0
        scale_per_frame = _interpolate_sparse(scale_per_frame, fit_valid, default=1.0)
        offset_per_frame = _interpolate_sparse(offset_per_frame, fit_valid, default=0.0)
        per_frame_median_residual = _interpolate_sparse(per_frame_median_residual, fit_valid, default=0.0)
        if metric_alignment_scope == "global":
            scale_global, offset_global = _fit_global_metric_transform(
                fit_x, fit_y, metric_fit=str(metric_fit)
            )
            scale_per_frame[:] = scale_global
            offset_per_frame[:] = offset_global
        else:
            scale_global = float(np.median(scale_per_frame[fit_valid])) if np.any(fit_valid) else 1.0
            offset_global = float(np.median(offset_per_frame[fit_valid])) if np.any(fit_valid) else 0.0
        depth_aligned_seq = (
            scale_per_frame[:, None, None] * depth_raw_seq[:T] + offset_per_frame[:, None, None]
        ).astype(np.float32)
        depth_aligned_seq[~np.isfinite(depth_aligned_seq)] = 0.0
        depth_aligned_seq[depth_aligned_seq < METRIC_DEPTH_MIN_M] = 0.0
        print(
            f"[HumanDepthAlign] metric scope={metric_alignment_scope}: "
            f"scale={scale_global:.4f} offset={offset_global:+.4f} m, "
            f"valid_frames={int((valid_counts > 0).sum())}/{T}"
        )
    else:
        print(f"[HumanDepthAlign] depth_mode=relative, fitting disparity with lstsq from {len(fit_frames)} frame(s) ...")
        for fit_idx, t in enumerate(fit_frames):
            if t < 0 or t >= T:
                raise IndexError(f"frame_index {t} out of range [0, {T - 1}]")
            depth_t = _resize_depth(depth_raw_seq[t], fit_w, fit_h)
            mask_t = _resize_mask(_load_mask(human_mask_dir, t), fit_w, fit_h)
            mask_eroded = _erode_human_mask(mask_t)
            smpl_depth_t = smpl_depth_fit_seq[fit_idx]
            smpl_mask_t = smpl_mask_fit_seq[fit_idx] > 0
            valid = mask_eroded & smpl_mask_t & np.isfinite(smpl_depth_t) & (smpl_depth_t > SMPL_DEPTH_MIN_M)
            valid &= np.isfinite(depth_t) & (depth_t > RELATIVE_DISPARITY_MIN)
            idx = np.flatnonzero(valid.reshape(-1))
            if idx.size < RELATIVE_MIN_VALID_PAIRS:
                continue
            if idx.size > max_pairs_per_frame:
                idx = np.random.choice(idx, size=max_pairs_per_frame, replace=False)
            pred_disp_t = depth_t.reshape(-1)[idx].astype(np.float32)
            gt_disp_t = (1.0 / smpl_depth_t.reshape(-1)[idx]).astype(np.float32)
            pair_x.append(pred_disp_t)
            pair_y.append(gt_disp_t)
            valid_counts[t] = int(idx.size)
            print(
                f"  frame {t:04d}: valid_pairs={idx.size}, "
                f"pred_disp=[{pred_disp_t.min():.4f},{pred_disp_t.max():.4f}], "
                f"gt_disp=[{gt_disp_t.min():.4f},{gt_disp_t.max():.4f}]"
            )

        if not pair_x:
            raise RuntimeError("[HumanDepthAlign] No valid human-depth correspondences found for relative-depth fitting")

        fit_x = np.concatenate(pair_x, axis=0)
        fit_y = np.concatenate(pair_y, axis=0)
        scale_global, offset_global = _fit_lstsq(fit_x, fit_y)
        print(f"[HumanDepthAlign] Global fit: smpl_disp = {scale_global:.6f} * pred_disp + {offset_global:.6f}")

        aligned_disp_seq = scale_global * depth_raw_seq + offset_global
        aligned_disp_seq = aligned_disp_seq.astype(np.float32)
        aligned_disp_seq[~np.isfinite(aligned_disp_seq)] = 0.0

        for fit_idx, t in enumerate(fit_frames):
            depth_t = _resize_depth(depth_raw_seq[t], fit_w, fit_h)
            mask_t = _resize_mask(_load_mask(human_mask_dir, t), fit_w, fit_h)
            mask_eroded = _erode_human_mask(mask_t)
            smpl_depth_t = smpl_depth_fit_seq[fit_idx]
            smpl_mask_t = smpl_mask_fit_seq[fit_idx] > 0
            valid = mask_eroded & smpl_mask_t & np.isfinite(smpl_depth_t) & (smpl_depth_t > SMPL_DEPTH_MIN_M)
            valid &= np.isfinite(depth_t) & (depth_t > RELATIVE_DISPARITY_MIN)
            aligned_fit_t = _resize_depth(aligned_disp_seq[t], fit_w, fit_h)
            valid &= aligned_fit_t > RELATIVE_DISPARITY_MIN
            if np.any(valid):
                gt_disp_t = 1.0 / smpl_depth_t[valid]
                residual = gt_disp_t - aligned_fit_t[valid]
                per_frame_median_residual[t] = float(np.median(residual))
                aligned_disp_seq[t] += per_frame_median_residual[t]
                aligned_disp_seq[t][aligned_disp_seq[t] < RELATIVE_DISPARITY_MIN] = 0.0
            else:
                per_frame_median_residual[t] = 0.0
        fit_valid = valid_counts > 0
        per_frame_median_residual = _interpolate_sparse(per_frame_median_residual, fit_valid, default=0.0)
        for t in range(T):
            if t in fit_frames:
                continue
            if per_frame_median_residual[t] != 0.0:
                aligned_disp_seq[t] += per_frame_median_residual[t]
                aligned_disp_seq[t][aligned_disp_seq[t] < RELATIVE_DISPARITY_MIN] = 0.0

        depth_aligned_seq = _depth_from_disparity(aligned_disp_seq)

    # 4. Write downstream depth and alignment stats.
    np.save(str(depth_aligned_path), depth_aligned_seq)
    np.savez(
        str(stats_path),
        depth_mode=np.array([depth_mode]),
        human_source=np.array([human_source]),
        metric_alignment_scope=np.array([metric_alignment_scope]),
        metric_fit=np.array([metric_fit]),
        scale_global=np.array([scale_global], dtype=np.float32),
        offset_global=np.array([offset_global], dtype=np.float32),
        per_frame_median_residual=per_frame_median_residual,
        valid_counts=valid_counts,
        fit_x=fit_x.astype(np.float32),
        fit_y=fit_y.astype(np.float32),
    )
    video_path = None
    if debug_mode:
        # 5. Render a side-by-side debug video; this is not a stage handoff.
        print("[HumanDepthAlign] rendering debug alignment video ...")
        smpl_depth_seq, smpl_mask_seq = _render_smpl_depth_sequence(
            human_incam_seq=human_incam_seq[:T],
            faces=faces,
            K_seq=K_seq[:T],
            height=h,
            width=w,
            device=torch.device("cuda"),
            batch_size=int(render_batch_size),
        )
        video_path = _export_alignment_video(
            video_dir=video_dir,
            smpl_depth_seq=smpl_depth_seq,
            smpl_mask_seq=smpl_mask_seq,
            depth_aligned_seq=depth_aligned_seq,
        )
    print(f"[HumanDepthAlign] Saved aligned depth : {depth_aligned_path}")
    print(f"[HumanDepthAlign] Saved stats         : {stats_path}")
    if video_path is not None:
        print(f"[HumanDepthAlign] Saved video        : {video_path}")

    return depth_aligned_path
