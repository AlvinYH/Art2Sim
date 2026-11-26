"""Minimal semantic contact-label file contract."""

from __future__ import annotations

from pathlib import Path

import numpy as np


CONTACT_LABELS_FILENAME = "contact_labels.npz"
HAND_BINARY_MODE = "mano_binary"
FINGERTIP_MODE = "mano_fingertip10"
CONTACT_LABEL_NAMES = tuple(
    f"{side}_{finger}"
    for side in ("left", "right")
    for finger in ("thumb", "index", "middle", "ring", "pinky")
)


def validate_contact_labels(
    labels: np.ndarray,
    *,
    path: str | Path,
    expected_num_frames: int | None = None,
) -> np.ndarray:
    """Validate the sole ``labels`` array and return a boolean copy."""

    path = Path(path)
    array = np.asarray(labels)
    if array.ndim != 2:
        raise RuntimeError(f"Contact labels must have shape (T,L), got {array.shape}: {path}")
    if array.shape[1] != 10:
        raise RuntimeError(f"Contact labels must have shape (T,10), got {array.shape}: {path}")
    if expected_num_frames is not None and array.shape[0] != int(expected_num_frames):
        raise RuntimeError(
            f"Contact labels have T={array.shape[0]}, expected {int(expected_num_frames)}: {path}"
        )
    if array.dtype != np.bool_:
        if not np.issubdtype(array.dtype, np.integer) or not np.all((array == 0) | (array == 1)):
            raise RuntimeError(f"Contact labels must be boolean or binary integers: {path}")
    return array.astype(np.bool_, copy=True)


def load_contact_labels(
    path: str | Path,
    *,
    expected_num_frames: int | None = None,
) -> np.ndarray:
    """Load the per-frame, ten-finger contact labels."""

    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    with np.load(path, allow_pickle=False) as payload:
        if payload.files != ["labels"]:
            raise RuntimeError(
                f"Contact-label NPZ must contain only 'labels', got {payload.files}: {path}"
            )
        labels = np.asarray(payload["labels"])
    return validate_contact_labels(labels, path=path, expected_num_frames=expected_num_frames)


def adapt_contact_labels(labels: np.ndarray, *, target_mode: str) -> np.ndarray:
    """Derive per-hand masks when a consumer operates on whole hands."""

    source = validate_contact_labels(labels, path="<memory>")
    if target_mode == FINGERTIP_MODE:
        return source
    if target_mode == HAND_BINARY_MODE:
        return np.stack((source[:, :5].any(axis=1), source[:, 5:].any(axis=1)), axis=1)
    raise RuntimeError(f"Cannot adapt finger contact labels to {target_mode!r}")
