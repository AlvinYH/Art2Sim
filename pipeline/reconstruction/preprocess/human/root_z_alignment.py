"""Estimate one human-anchored offset for a fixed-normal ground plane.

This module deliberately never changes SMPL-X parameters or camera transforms.
It only decides how far the *plane* should move along its existing normal.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class GroundPlaneAlignmentConfig:
    """Small controls for selecting reliable four-point foot support."""

    fps: float = 30.0
    static_speed_threshold_mps: float = 0.25
    min_support_samples: int = 8
    min_support_run_frames: int = 8


@dataclass(frozen=True)
class GroundPlaneAlignmentResult:
    """A single offset update and the evidence used to obtain it.

    ``plane_offset_delta_m`` is added to a plane expressed as
    ``normal.dot(point) = offset``.  ``foot_height_*`` are signed distances
    relative to the input plane, with one value per frame and foot.
    """

    plane_offset_delta_m: float
    final_plane_offset_m: float
    foot_height_before_m: np.ndarray
    foot_height_after_m: np.ndarray
    contact_confidence: np.ndarray
    contact_mask: np.ndarray
    applied: bool
    summary: dict[str, object]


def _validate_config(config: GroundPlaneAlignmentConfig) -> None:
    if not np.isfinite(config.fps) or config.fps <= 0.0:
        raise ValueError(f"fps must be positive and finite, got {config.fps}")
    if not np.isfinite(config.static_speed_threshold_mps) or config.static_speed_threshold_mps <= 0.0:
        raise ValueError(
            "static_speed_threshold_mps must be positive and finite, got "
            f"{config.static_speed_threshold_mps}"
        )
    if config.min_support_samples < 1:
        raise ValueError(f"min_support_samples must be at least one, got {config.min_support_samples}")
    if config.min_support_run_frames < 1:
        raise ValueError(
            "min_support_run_frames must be at least one, got "
            f"{config.min_support_run_frames}"
        )


def _wham_stationary_score(points: np.ndarray, config: GroundPlaneAlignmentConfig) -> np.ndarray:
    """WHAM-style centered speed score for four heel/toe landmarks."""
    frames = points.shape[0]
    if frames == 1:
        speed = np.zeros((1, 4), dtype=np.float64)
    elif frames == 2:
        speed = np.linalg.norm(points[1] - points[0], axis=-1)[None] * float(config.fps)
        speed = np.repeat(speed, 2, axis=0)
    else:
        speed = np.empty((frames, 4), dtype=np.float64)
        speed[1:-1] = np.linalg.norm(points[2:] - points[:-2], axis=-1) * (float(config.fps) / 2.0)
        speed[0] = speed[1]
        speed[-1] = speed[-2]
    logits = np.clip(
        5.0 * (1.0 - speed / float(config.static_speed_threshold_mps)),
        -60.0,
        60.0,
    )
    return 1.0 / (1.0 + np.exp(-logits))


def _retain_long_runs(mask: np.ndarray, minimum: int) -> np.ndarray:
    """Keep only contiguous true runs of at least ``minimum`` frames."""
    kept = np.zeros_like(mask, dtype=np.bool_)
    for foot in range(mask.shape[1]):
        start: int | None = None
        for frame in range(mask.shape[0] + 1):
            active = frame < mask.shape[0] and bool(mask[frame, foot])
            if active and start is None:
                start = frame
            elif not active and start is not None:
                if frame - start >= minimum:
                    kept[start:frame, foot] = True
                start = None
    return kept


def solve_human_anchored_ground_plane(
    foot_points_world: np.ndarray,
    *,
    plane_normal: np.ndarray,
    plane_offset: float,
    config: GroundPlaneAlignmentConfig | None = None,
    point_visible: np.ndarray | None = None,
) -> GroundPlaneAlignmentResult:
    """Estimate the final plane height from four SMPL-X heel/toe landmarks.

    ``foot_points_world`` has shape ``(T, 4, 3)`` in left-heel, left-toe,
    right-heel, right-toe order. The plane normal is retained exactly; only
    its offset is updated. A missing reliable support run is an explicit,
    safe no-op.
    """
    cfg = config or GroundPlaneAlignmentConfig()
    _validate_config(cfg)
    points = np.asarray(foot_points_world, dtype=np.float64)
    if points.ndim != 3 or points.shape[1:] != (4, 3) or points.shape[0] < 1:
        raise ValueError(f"foot_points_world must have shape (T,4,3) with T >= 1, got {points.shape}")
    if not np.isfinite(points).all():
        raise ValueError("foot_points_world contains non-finite values")
    normal = np.asarray(plane_normal, dtype=np.float64).reshape(3)
    normal_norm = float(np.linalg.norm(normal))
    if not np.isfinite(normal).all() or normal_norm < 1.0e-8 or not np.isfinite(plane_offset):
        raise ValueError("plane_normal and plane_offset must be finite")
    normal /= normal_norm
    input_offset = float(plane_offset) / normal_norm

    frames = int(points.shape[0])
    if point_visible is None:
        visible = np.ones((frames, 4), dtype=np.bool_)
    else:
        visible = np.asarray(point_visible, dtype=np.bool_)
        if visible.shape != (frames, 4):
            raise ValueError(f"point_visible must have shape ({frames},4), got {visible.shape}")

    confidence = _wham_stationary_score(points, cfg)
    stationary = confidence >= 0.5
    valid = stationary & visible
    point_height = points @ normal - input_offset

    # Each foot contributes at most one support height per frame: its lower
    # visible/stationary heel or toe point.
    candidates = np.where(valid, point_height, np.inf).reshape(frames, 2, 2)
    selected_local = np.argmin(candidates, axis=-1)
    selected_height = np.take_along_axis(candidates, selected_local[..., None], axis=-1)[..., 0]
    selected_valid = np.isfinite(selected_height)
    retained = _retain_long_runs(selected_valid, int(cfg.min_support_run_frames))
    selected_height = np.where(retained, selected_height, np.nan)

    contact_mask = np.zeros((frames, 4), dtype=np.bool_)
    frame_ids, foot_ids = np.nonzero(retained)
    contact_mask[frame_ids, foot_ids * 2 + selected_local[frame_ids, foot_ids]] = True
    support_samples = selected_height[retained]
    applied = int(support_samples.size) >= int(cfg.min_support_samples)
    delta = float(np.median(support_samples)) if applied else 0.0
    final_offset = input_offset + delta
    after = selected_height - delta if applied else selected_height.copy()

    before_samples = selected_height[retained]
    after_samples = after[retained]
    summary: dict[str, object] = {
        "mode": "human_anchored_ground_plane_four_point_v1",
        "applied": bool(applied),
        "reason": None if applied else "no_reliable_visible_static_support",
        "config": asdict(cfg),
        "frames": frames,
        "raw_support_samples": int(np.sum(selected_valid)),
        "support_samples": int(support_samples.size),
        "visible_points": int(np.sum(visible)),
        "stationary_points": int(np.sum(stationary)),
        "valid_support_points": int(np.sum(valid)),
        "support_rule": "lower_visible_stationary_heel_or_toe_per_foot_per_frame_with_contiguous_runs",
        "plane_offset_delta_m": float(delta),
        "input_plane_offset_m": float(input_offset),
        "final_plane_offset_m": float(final_offset),
        "support_height_before_median_m": (
            float(np.median(before_samples)) if before_samples.size else None
        ),
        "support_height_after_median_m": (
            float(np.median(after_samples)) if after_samples.size else None
        ),
        "support_height_mad_m": (
            float(np.median(np.abs(before_samples - np.median(before_samples))))
            if before_samples.size
            else None
        ),
    }
    return GroundPlaneAlignmentResult(
        plane_offset_delta_m=float(delta),
        final_plane_offset_m=float(final_offset),
        foot_height_before_m=selected_height.astype(np.float32),
        foot_height_after_m=after.astype(np.float32),
        contact_confidence=confidence.astype(np.float32),
        contact_mask=contact_mask,
        applied=bool(applied),
        summary=summary,
    )


def solve_human_anchored_ground_plane_with_visibility_fallback(
    foot_points_world: np.ndarray,
    *,
    plane_normal: np.ndarray,
    plane_offset: float,
    config: GroundPlaneAlignmentConfig | None = None,
    point_visible: np.ndarray | None = None,
) -> tuple[GroundPlaneAlignmentResult, str, GroundPlaneAlignmentResult | None]:
    """Prefer observed sole support, then use the same model-sole rule.

    The fallback removes only the image-mask visibility filter.  It retains
    the stationary-foot, contiguous-run, and minimum-sample requirements of
    :func:`solve_human_anchored_ground_plane`.
    """
    if point_visible is None:
        estimate = solve_human_anchored_ground_plane(
            foot_points_world,
            plane_normal=plane_normal,
            plane_offset=plane_offset,
            config=config,
            point_visible=None,
        )
        return estimate, "predicted_static_soles", None

    visible_estimate = solve_human_anchored_ground_plane(
        foot_points_world,
        plane_normal=plane_normal,
        plane_offset=plane_offset,
        config=config,
        point_visible=point_visible,
    )
    if visible_estimate.applied:
        return visible_estimate, "visible_static_soles", visible_estimate

    predicted_estimate = solve_human_anchored_ground_plane(
        foot_points_world,
        plane_normal=plane_normal,
        plane_offset=plane_offset,
        config=config,
        point_visible=None,
    )
    return predicted_estimate, "predicted_static_soles", visible_estimate
