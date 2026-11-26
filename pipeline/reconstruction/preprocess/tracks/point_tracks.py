"""Generate point tracks for object optimization."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import logging
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from einops import repeat

from pipeline.reconstruction.preprocess.camera.io import load_camera_meta
from pipeline.utils.io import list_frame_paths


logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[4]




def _load_object_mask_sequence(mask_dir: Path, num_frames: int) -> np.ndarray:
    mask_paths = list_frame_paths(mask_dir)[:num_frames]
    if len(mask_paths) < num_frames:
        raise RuntimeError(f"Object mask count mismatch: found {len(mask_paths)}, expected {num_frames}")

    masks = []
    for mask_path in mask_paths:
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise RuntimeError(f"Failed to read object mask: {mask_path}")
        masks.append(mask > 0)
    return np.stack(masks, axis=0)


def _resolve_cotracker3_query_mask_dir(video_dir: Path, query_mask: str) -> Path:
    query_mask = str(query_mask).strip()
    if not query_mask:
        raise RuntimeError("preprocess.tracks.cotracker3.query_mask must be a non-empty masks/ subdirectory name")
    query_mask_path = Path(query_mask)
    if query_mask_path.is_absolute() or ".." in query_mask_path.parts:
        raise RuntimeError(
            "preprocess.tracks.cotracker3.query_mask must name a relative subdirectory under masks/, "
            f"got {query_mask!r}"
        )
    mask_dir = video_dir / "masks" / query_mask_path
    if not mask_dir.is_dir():
        raise RuntimeError(f"CoTracker3 query mask directory not found: {mask_dir}")
    return mask_dir












def _write_track_overlay(video_dir: Path, track_npz: Path, output_path: Path) -> None:
    from pipeline.reconstruction.preprocess.tracks.visualize import run_track_overlay

    run_track_overlay(
        video_dir=video_dir,
        track_npz=track_npz,
        output_video=output_path,
    )














def _load_cotracker3_video_full(frame_paths: list[Path], *, device: str) -> torch.Tensor:
    frames = []
    for frame_path in frame_paths:
        frame_bgr = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
        if frame_bgr is None:
            raise RuntimeError(f"Failed to read RGB frame for CoTracker3: {frame_path}")
        frames.append(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    video = np.stack(frames, axis=0).astype(np.float32, copy=False)
    return torch.from_numpy(video).permute(0, 3, 1, 2)[None].float().to(device)


def _load_cotracker3_online_predictor(*, device: str):
    cached_repo = PROJECT_ROOT / "submodules" / "co-tracker"
    checkpoint_path = PROJECT_ROOT / "ckpts" / "cotracker3" / "scaled_online.pth"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"CoTracker3 online checkpoint not found: {checkpoint_path}")
    model = torch.hub.load(str(cached_repo), "cotracker3_online", pretrained=False, source="local")
    state_dict = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
    if "model" in state_dict:
        state_dict = state_dict["model"]
    model.model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()
    return model


def _erode_cotracker_mask(mask: torch.Tensor, *, kernel_size: int) -> torch.Tensor:
    kernel_size = int(kernel_size)
    if kernel_size <= 1:
        return mask > 0.5
    kernel = torch.ones((1, 1, kernel_size, kernel_size), device=mask.device, dtype=torch.float32)
    pad_total = kernel_size - 1
    pad_left = pad_total // 2
    pad_right = pad_total - pad_left
    pad_top = pad_total // 2
    pad_bottom = pad_total - pad_top
    padded = F.pad(mask.float().reshape(1, 1, *mask.shape), (pad_left, pad_right, pad_top, pad_bottom))
    response = F.conv2d(padded, kernel)
    return response.reshape(mask.shape) >= float(kernel_size * kernel_size)


def _query_grid_over_cotracker_mask(mask: torch.Tensor, *, grid_size: int, erode_radius: int) -> torch.Tensor:
    eroded = _erode_cotracker_mask(mask, kernel_size=int(erode_radius))
    positive = torch.nonzero(eroded, as_tuple=False)
    if int(positive.shape[0]) == 0:
        return torch.empty((0, 2), device=mask.device, dtype=torch.float32)
    min_y, min_x = positive.min(dim=0).values.detach().cpu().tolist()
    max_y, max_x = positive.max(dim=0).values.detach().cpu().tolist()
    min_y = int(min_y)
    min_x = int(min_x)
    max_y = int(max_y)
    max_x = int(max_x)
    grid_size = int(grid_size)
    if grid_size <= 1:
        raise RuntimeError(f"preprocess.tracks.cotracker3.grid_size must be > 1, got {grid_size}")
    y_step = max(1, (max_y - min_y) // (grid_size - 1))
    x_step = max(1, (max_x - min_x) // (grid_size - 1))
    points = []
    for y in range(min_y, max_y + 1, y_step):
        for x in range(min_x, max_x + 1, x_step):
            if y < int(eroded.shape[0]) and x < int(eroded.shape[1]) and bool(eroded[y, x].item()):
                points.append([x, y])
    if not points:
        return torch.empty((0, 2), device=mask.device, dtype=torch.float32)
    return torch.as_tensor(points, device=mask.device, dtype=torch.float32)


def _cotracker_online_one_pass(model, video: torch.Tensor, queries: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    frame_count = int(video.shape[1])
    if frame_count <= 0:
        raise RuntimeError("CoTracker3 online received an empty video")
    step = int(model.step)
    model(video[:, :step], is_first_step=True, queries=queries)
    for end in range(2 * step, frame_count, step):
        model(video[:, end - 2 * step:end], is_first_step=False)
    tail_start = max(0, ((frame_count - 1) // step) * step - step)
    pred_tracks, pred_visibility = model(video[:, tail_start:], is_first_step=False)
    if pred_tracks is None or pred_visibility is None:
        raise RuntimeError("CoTracker3 online returned no predictions")
    return pred_tracks, pred_visibility


def _track_cotracker3_online_sqt(
    model,
    video: torch.Tensor,
    queries: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    frame_count = int(video.shape[1])
    query_count = int(queries.shape[1])
    pred_tracks_fwd, pred_visibility_fwd = _cotracker_online_one_pass(model, video, queries)
    pred_tracks_fwd = pred_tracks_fwd[0, :, :query_count]
    pred_visibility_fwd = pred_visibility_fwd[0, :, :query_count]

    video_inv = video.flip(1)
    queries_inv = queries.clone()
    queries_inv[..., 0] = float(frame_count - 1) - queries_inv[..., 0]
    pred_tracks_bwd, pred_visibility_bwd = _cotracker_online_one_pass(model, video_inv, queries_inv)
    pred_tracks_bwd = pred_tracks_bwd.flip(1)[0, :, :query_count]
    pred_visibility_bwd = pred_visibility_bwd.flip(1)[0, :, :query_count]

    frame_ids = torch.arange(frame_count, device=queries.device)[:, None]
    before_query = frame_ids < queries[0, :, 0][None, :]
    pred_tracks = torch.where(before_query[..., None], pred_tracks_bwd, pred_tracks_fwd)
    pred_visibility = torch.where(before_query, pred_visibility_bwd, pred_visibility_fwd)
    if tuple(pred_tracks.shape) != (frame_count, query_count, 2):
        raise RuntimeError(f"Unexpected CoTracker3 online tracks shape: {tuple(pred_tracks.shape)}")
    if tuple(pred_visibility.shape) != (frame_count, query_count):
        raise RuntimeError(f"Unexpected CoTracker3 online visibility shape: {tuple(pred_visibility.shape)}")
    return pred_tracks, pred_visibility.bool()


def _normalize_cotracker_coords(coords: torch.Tensor, *, height: int, width: int) -> torch.Tensor:
    scale = torch.tensor([float(width - 1), float(height - 1)], device=coords.device, dtype=coords.dtype)
    return coords / scale.reshape(1, 1, 2) * 2.0 - 1.0


def _mask_gate_cotracker_visibility(
    tracks_2d: torch.Tensor,
    visibility: torch.Tensor,
    masks: torch.Tensor,
) -> torch.Tensor:
    height, width = masks.shape[1:]
    samples = F.grid_sample(
        masks[:, None].float(),
        _normalize_cotracker_coords(tracks_2d, height=int(height), width=int(width))[:, None],
        align_corners=True,
    )[:, 0, 0]
    if samples.shape != visibility.shape:
        raise RuntimeError(f"CoTracker3 mask samples shape {tuple(samples.shape)} != visibility {tuple(visibility.shape)}")
    return visibility.bool() & (samples >= 0.5)


def _load_aligned_depth_for_tracks(video_dir: Path, *, num_frames: int, image_height: int, image_width: int) -> np.ndarray:
    depth_path = video_dir / "depth" / "depth.npy"
    if not depth_path.is_file():
        raise RuntimeError(f"Aligned metric depth not found for CoTracker3 track lifting: {depth_path}")
    depth = np.asarray(np.load(str(depth_path)), dtype=np.float32)
    if depth.ndim != 3:
        raise RuntimeError(f"Aligned metric depth must have shape [T,H,W], got {depth.shape}: {depth_path}")
    if int(depth.shape[0]) < int(num_frames):
        raise RuntimeError(
            f"Aligned metric depth has too few frames for CoTracker3 tracks: {depth.shape[0]} < {num_frames}"
        )
    depth = depth[:num_frames]
    if depth.shape[1:] != (int(image_height), int(image_width)):
        raise RuntimeError(
            "Aligned metric depth resolution must match RGB frames for track lifting: "
            f"depth={depth.shape[1:]} rgb={(int(image_height), int(image_width))}"
        )
    return depth


def _lift_cotracker_tracks_to_camera3d(
    *,
    video_dir: Path,
    tracks_2d: np.ndarray,
    visibility: np.ndarray,
    image_height: int,
    image_width: int,
    device: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Lift full-sequence 2D tracks with aligned metric depth into camera-frame meters."""
    if tracks_2d.ndim != 3 or tracks_2d.shape[-1] != 2:
        raise RuntimeError(f"tracks_2d must have shape [T,N,2], got {tracks_2d.shape}")
    if visibility.shape != tracks_2d.shape[:2]:
        raise RuntimeError(f"visibility shape mismatch for track lifting: {visibility.shape} vs {tracks_2d.shape[:2]}")
    num_frames = int(tracks_2d.shape[0])
    depth = _load_aligned_depth_for_tracks(
        video_dir,
        num_frames=num_frames,
        image_height=int(image_height),
        image_width=int(image_width),
    )
    camera = load_camera_meta(video_dir)
    K = np.asarray(camera["intrinsics"]["K_fullimg"], dtype=np.float32)
    if K.shape != (3, 3):
        raise RuntimeError(f"camera/meta.json intrinsics.K_fullimg must have shape (3,3), got {K.shape}")

    tracks_t = torch.as_tensor(tracks_2d, dtype=torch.float32, device=device)
    depth_t = torch.as_tensor(depth, dtype=torch.float32, device=device)
    coords_norm = _normalize_cotracker_coords(tracks_t, height=int(image_height), width=int(image_width))
    sampled_depth = F.grid_sample(
        depth_t[:, None],
        coords_norm[:, None],
        align_corners=True,
        padding_mode="border",
    )[:, 0, 0]
    inv_k = torch.linalg.inv(torch.as_tensor(K, dtype=torch.float32, device=device))
    homogeneous = F.pad(tracks_t, (0, 1), value=1.0)
    rays = torch.einsum("ij,tnj->tni", inv_k, homogeneous)
    tracks_3d = rays * sampled_depth[..., None]

    in_bounds = (
        (tracks_t[..., 0] >= 0.0)
        & (tracks_t[..., 0] <= float(image_width - 1))
        & (tracks_t[..., 1] >= 0.0)
        & (tracks_t[..., 1] <= float(image_height - 1))
    )
    depth_valid = torch.isfinite(sampled_depth) & (sampled_depth > 1e-6)
    finite_xyz = torch.isfinite(tracks_3d).all(dim=-1)
    visibility_t = torch.as_tensor(visibility, dtype=torch.bool, device=device)
    visibility_3d = visibility_t & in_bounds & depth_valid & finite_xyz
    tracks_3d_np = tracks_3d.detach().cpu().numpy().astype(np.float32, copy=False)
    visibility_3d_np = visibility_3d.detach().cpu().numpy().astype(bool, copy=False)
    return tracks_3d_np, visibility_3d_np


def _run_cotracker3_inference(
    *,
    video_dir: Path,
    output_path: Path,
    cotracker3_cfg,
    device: str,
) -> None:
    frame_paths = list_frame_paths(video_dir / "frames")
    num_frames = len(frame_paths)
    first_frame = cv2.imread(str(frame_paths[0]), cv2.IMREAD_COLOR)
    if first_frame is None:
        raise RuntimeError(f"Failed to read RGB frame for CoTracker3: {frame_paths[0]}")
    image_height, image_width = first_frame.shape[:2]

    query_mask = str(cotracker3_cfg["query_mask"]).strip()
    query_mask_dir = _resolve_cotracker3_query_mask_dir(video_dir, query_mask)
    object_masks = _load_object_mask_sequence(query_mask_dir, num_frames)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not str(device).startswith("cuda"):
        raise RuntimeError("CoTracker3 preprocessing requires CUDA")

    query_interval = int(cotracker3_cfg["query_interval"])
    grid_size = int(cotracker3_cfg["grid_size"])
    mask_erode_radius = int(cotracker3_cfg["mask_erode_radius"])
    if query_interval <= 0:
        raise RuntimeError(
            f"preprocess.tracks.cotracker3.query_interval must be positive, got {query_interval}"
        )

    predictor = _load_cotracker3_online_predictor(device=device)
    video = _load_cotracker3_video_full(frame_paths, device=device)
    masks = torch.as_tensor(object_masks.astype(np.float32), dtype=torch.float32, device=device)
    query_frames = list(range(0, num_frames, query_interval))
    if query_frames[-1] != num_frames - 1:
        query_frames.append(num_frames - 1)

    tracks_all = []
    visibility_raw_all = []
    point_source_frames = []
    with torch.inference_mode():
        for frame_idx in query_frames:
            query_xy = _query_grid_over_cotracker_mask(
                masks[frame_idx],
                grid_size=grid_size,
                erode_radius=mask_erode_radius,
            )
            if int(query_xy.shape[0]) == 0:
                print(f"[CoTracker3] skip query frame {frame_idx}: empty eroded mask", flush=True)
                continue
            query_t = torch.cat(
                [
                    torch.full((query_xy.shape[0], 1), float(frame_idx), device=query_xy.device),
                    query_xy,
                ],
                dim=-1,
            ).unsqueeze(0)
            pred_tracks, pred_visibility = _track_cotracker3_online_sqt(predictor, video, query_t)
            tracks_all.append(pred_tracks.detach().cpu())
            visibility_raw_all.append(pred_visibility.detach().cpu())
            point_source_frames.extend([int(frame_idx) for _ in range(int(query_xy.shape[0]))])
            print(f"[CoTracker3] query frame {frame_idx}: queries={int(query_xy.shape[0])}", flush=True)
            del query_t, pred_tracks, pred_visibility
            torch.cuda.empty_cache()

    if not tracks_all:
        raise RuntimeError("CoTracker3 online single-query-time produced no tracks")
    tracks_cat = torch.cat(tracks_all, dim=1)
    visibility_raw = torch.cat(visibility_raw_all, dim=1).bool()
    visibility = _mask_gate_cotracker_visibility(
        tracks_cat.to(device), visibility_raw.to(device), masks
    ).detach().cpu()
    tracks_2d = tracks_cat.numpy().astype(np.float32, copy=False)
    visibility_np = visibility.numpy().astype(bool, copy=False)
    point_source_frame = np.asarray(point_source_frames, dtype=np.int32)

    tracks_3d, visibility_3d = _lift_cotracker_tracks_to_camera3d(
        video_dir=video_dir,
        tracks_2d=tracks_2d,
        visibility=visibility_np,
        image_height=int(image_height),
        image_width=int(image_width),
        device=device,
    )

    np.savez_compressed(
        str(output_path),
        tracks_2d=tracks_2d,
        tracks_3d=tracks_3d,
        visibility=visibility_np,
        visibility_3d=visibility_3d,
        point_source_frame=point_source_frame,
        tracks_3d_frame=np.asarray("camera"),
    )
    print(f"[CoTracker3] saved tracks: {output_path} shape={tracks_2d.shape}", flush=True)


def _run_cotracker3_tracks(video_dir: Path, cotracker3_cfg, debug_mode: bool, device: str) -> Path:
    track_dir = video_dir / "tracks" / "cotracker3"
    tracks_2d_path = track_dir / "tracks_2d.npz"
    overlay_path = track_dir / "tracks_2d_overlay.mp4"

    overwrite = bool(cotracker3_cfg["overwrite"])
    if not tracks_2d_path.exists() or overwrite:
        if tracks_2d_path.exists():
            tracks_2d_path.unlink()
        _run_cotracker3_inference(
            video_dir=video_dir,
            output_path=tracks_2d_path,
            cotracker3_cfg=cotracker3_cfg,
            device=device,
        )
    if debug_mode and (not overlay_path.exists() or overlay_path.stat().st_mtime < tracks_2d_path.stat().st_mtime):
        _write_track_overlay(video_dir, tracks_2d_path, overlay_path)
    return tracks_2d_path


def run_point_tracks(video_dir: Path, recon_cfg, *, device: str) -> Path:
    """Generate the configured point tracks and return the solver 2D track file."""
    video_dir = Path(video_dir).resolve()
    track_cfg = recon_cfg["preprocess"]["tracks"]
    debug_mode = recon_cfg["preprocess"]["debug_mode"]
    return _run_cotracker3_tracks(video_dir, track_cfg["cotracker3"], bool(debug_mode), device)
