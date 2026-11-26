"""Human/body-model helpers shared across reconstruction, physics, and visualization.

This module owns human-specific logic such as:
- motion/result.pt decoding for SMPL-X sequences
- body/hand asset loading and MANO -> SMPL-X merge helpers
- world/camera-frame human geometry preparation
- visualization-oriented human state assembly built on top of body-model assets
"""

from __future__ import annotations

import pickle
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import roma
import smplx
import torch
from einops import einsum
from scipy.spatial.transform import Rotation as R
from smplx import body_models as smplx_body_models

from pipeline.utils.geom_utils import project_points_np
from pipeline.utils.smplx_utils import build_smplx_model
from pipeline.utils.geom_utils import ayfz_to_zup_rotation, invert_pose_matrix
from pipeline.utils.io import load_mask

_LEFT_HAND_INTERACTION_JOINT_IDS: tuple[int, ...] = (
    20, 34, 35, 36, 22, 23, 24, 25, 26, 27, 31, 32, 33, 28, 29, 30, 63, 64, 65, 66, 67,
)
_RIGHT_HAND_INTERACTION_JOINT_IDS: tuple[int, ...] = (
    21, 49, 50, 51, 37, 38, 39, 40, 41, 42, 46, 47, 48, 43, 44, 45, 68, 69, 70, 71, 72,
)
_BOTH_HAND_INTERACTION_JOINT_IDS: tuple[int, ...] = (
    _LEFT_HAND_INTERACTION_JOINT_IDS + _RIGHT_HAND_INTERACTION_JOINT_IDS
)
_SMPL_PARAM_DIMS = {
    "global_orient": 3,
    "body_pose": 63,
    "betas": 10,
    "transl": 3,
    "expression": 10,
    "left_hand_pose": 45,
    "right_hand_pose": 45,
    "jaw_pose": 3,
    "leye_pose": 3,
    "reye_pose": 3,
}
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_BODY_MODEL_DIR = (_PROJECT_ROOT / "ckpts" / "body_model").resolve()
VALID_MANO_FINGERS: tuple[str, ...] = ("thumb", "index", "middle", "ring", "pinky")
VALID_MANO_CONTACT_MODES: tuple[str, ...] = ("mano_fingertip10", "mano_phalanx30", "mano_binary")
VALID_MANO_SEGMENTS: tuple[str, ...] = ("proximal", "middle", "distal")
MANO_FINGERTIP_CENTER_VERTEX_IDS: dict[str, int] = {
    "thumb": 745,
    "index": 317,
    "middle": 444,
    "ring": 556,
    "pinky": 673,
}
MANO_FINGERTIP_VERTICES_PER_FINGER = 16
MANO_CONTACT_VERTICES_PER_LABEL = 16
MANO_SEGMENT_ALIASES: dict[str, str] = {
    "1": "proximal",
    "base": "proximal",
    "proximal": "proximal",
    "root": "proximal",
    "2": "middle",
    "mid": "middle",
    "middle": "middle",
    "3": "distal",
    "tip": "distal",
    "distal": "distal",
}

# Sparse MANO-right palmar/contact-surface prior from the bundled HOI-FHLI MANO
# assets.  It is used only as a surface-side preference; every label still falls
# back to LBS-based segment vertices so the table is complete without HOI-FHLI.
MANO_PALMAR_CONTACT_VERTEX_IDS: tuple[int, ...] = (
    699, 700, 753, 754, 714, 741, 755, 757, 739, 756, 760, 740, 762, 763,
    194, 195, 165, 48, 49, 166, 46, 47, 280, 237, 238, 340, 341, 330, 342,
    328, 343, 375, 386, 387, 358, 359, 376, 356, 357, 402, 396, 397, 452,
    453, 440, 454, 438, 455, 485, 496, 497, 470, 471, 486, 468, 469, 513,
    506, 507, 563, 564, 551, 565, 549, 566, 614, 615, 582, 583, 580, 581,
    681, 681, 625, 666, 683, 73, 96, 98, 99, 772, 774, 775, 777,
)

_SMPLX_HAND_JOINT_IDS: dict[str, dict[str, dict[str, int]]] = {
    "left": {
        "index": {"proximal": 25, "middle": 26, "distal": 27},
        "middle": {"proximal": 28, "middle": 29, "distal": 30},
        "pinky": {"proximal": 31, "middle": 32, "distal": 33},
        "ring": {"proximal": 34, "middle": 35, "distal": 36},
        "thumb": {"proximal": 37, "middle": 38, "distal": 39},
    },
    "right": {
        "index": {"proximal": 40, "middle": 41, "distal": 42},
        "middle": {"proximal": 43, "middle": 44, "distal": 45},
        "pinky": {"proximal": 46, "middle": 47, "distal": 48},
        "ring": {"proximal": 49, "middle": 50, "distal": 51},
        "thumb": {"proximal": 52, "middle": 53, "distal": 54},
    },
}


@contextmanager
def patched_smplx_create_mean_pose():
    """Patch SMPL-X mean-pose construction to stay tensor-safe on CUDA defaults."""

    original = smplx_body_models.SMPLX.create_mean_pose

    def _create_mean_pose(self, data_struct, flat_hand_mean=False):
        del data_struct, flat_hand_mean
        hand_device = self.left_hand_mean.device
        global_orient_mean = torch.zeros([3], dtype=self.dtype, device=hand_device)
        body_pose_mean = torch.zeros([self.NUM_BODY_JOINTS * 3], dtype=self.dtype, device=hand_device)
        jaw_pose_mean = torch.zeros([3], dtype=self.dtype, device=hand_device)
        leye_pose_mean = torch.zeros([3], dtype=self.dtype, device=hand_device)
        reye_pose_mean = torch.zeros([3], dtype=self.dtype, device=hand_device)
        return torch.cat(
            [
                global_orient_mean,
                body_pose_mean,
                jaw_pose_mean,
                leye_pose_mean,
                reye_pose_mean,
                self.left_hand_mean,
                self.right_hand_mean,
            ],
            dim=0,
        )

    smplx_body_models.SMPLX.create_mean_pose = _create_mean_pose
    try:
        yield
    finally:
        smplx_body_models.SMPLX.create_mean_pose = original


_patched_smplx_create_mean_pose = patched_smplx_create_mean_pose


def _make_visual_smplx_model(*, flat_hand_mean: bool, device: torch.device):
    layer_arg = {
        "create_global_orient": False,
        "create_body_pose": False,
        "create_left_hand_pose": False,
        "create_right_hand_pose": False,
        "create_jaw_pose": False,
        "create_leye_pose": False,
        "create_reye_pose": False,
        "create_betas": False,
        "create_expression": False,
        "create_transl": False,
    }
    model = smplx.create(
        str(_BODY_MODEL_DIR),
        model_type="smplx",
        gender="neutral",
        num_betas=10,
        num_expression_coeffs=10,
        use_pca=False,
        use_face_contour=True,
        flat_hand_mean=flat_hand_mean,
        **layer_arg,
    )
    return model.to(device)


@lru_cache(maxsize=1)
def _load_smpl_faces() -> np.ndarray:
    with open(_BODY_MODEL_DIR / "smpl" / "SMPL_NEUTRAL.pkl", "rb") as f:
        smpl_data = pickle.load(f, encoding="latin1")
    return np.asarray(smpl_data["f"], dtype=np.int64)


def _load_body_assets(device: torch.device):
    """Load shared body-model assets used by both geometry and visualization paths."""

    smplx2smpl_path = (_BODY_MODEL_DIR / "smplx2smpl_sparse.pt").resolve()
    j_reg_path = (_BODY_MODEL_DIR / "smpl_neutral_J_regressor.pt").resolve()
    if not smplx2smpl_path.exists():
        raise FileNotFoundError(f"Missing body-model asset: {smplx2smpl_path}")
    if not j_reg_path.exists():
        raise FileNotFoundError(f"Missing body-model asset: {j_reg_path}")
    return (
        torch.load(str(smplx2smpl_path), map_location=device).to(device),
        torch.load(str(j_reg_path), map_location=device).to(device),
    )


def _resolve_mano_smplx_vertex_ids_path(smplx_model_path: str | Path | None = None) -> Path:
    """Resolve the MANO-to-SMPL-X vertex mapping used by SMPL-X hand assets."""
    candidates: list[Path] = []
    if smplx_model_path is not None:
        model_path = Path(smplx_model_path).expanduser().absolute()
        candidates.extend(
            [
                model_path.parent / "MANO_SMPLX_vertex_ids.pkl",
                model_path.parent.parent / "MANO_SMPLX_vertex_ids.pkl",
            ]
        )
    candidates.extend([
        _BODY_MODEL_DIR / "MANO_SMPLX_vertex_ids.pkl",
        _PROJECT_ROOT / "data/hoifhli_release/data/smpl_all_models/MANO_SMPLX_vertex_ids.pkl",
    ])
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(
        "Missing MANO_SMPLX_vertex_ids.pkl; tried: "
        + ", ".join(str(path) for path in candidates)
    )


@lru_cache(maxsize=8)
def _load_mano_smplx_vertex_ids_cached(path_str: str) -> dict[str, np.ndarray]:
    path = Path(path_str).expanduser().resolve()
    with path.open("rb") as f:
        payload = pickle.load(f, encoding="latin1")
    required = ("left_hand", "right_hand")
    out: dict[str, np.ndarray] = {}
    for key in required:
        if key not in payload:
            raise RuntimeError(f"{path} is missing {key!r}")
        ids = np.asarray(payload[key], dtype=np.int64).reshape(-1)
        if ids.shape[0] != 778:
            raise RuntimeError(f"{path} {key} must have 778 MANO vertices, got {ids.shape[0]}")
        out[key] = ids
    return out


def load_mano_smplx_vertex_ids(smplx_model_path: str | Path | None = None) -> dict[str, np.ndarray]:
    """Load MANO vertex order to SMPL-X vertex id arrays for left/right hands."""
    path = _resolve_mano_smplx_vertex_ids_path(smplx_model_path)
    cached = _load_mano_smplx_vertex_ids_cached(str(path))
    return {key: value.copy() for key, value in cached.items()}


@lru_cache(maxsize=8)
def _build_mano_fingertip_vertex_table_cached(
    smplx_model_path_str: str,
    vertices_per_finger: int,
) -> dict[str, np.ndarray]:
    if vertices_per_finger <= 0:
        raise RuntimeError(f"vertices_per_finger must be positive, got {vertices_per_finger}")
    smplx_model, _faces = build_smplx_model(smplx_model_path_str)
    template_vertices = smplx_model.v_template.detach().cpu().numpy().astype(np.float32, copy=False)
    hand_vertex_ids = load_mano_smplx_vertex_ids(smplx_model_path_str)

    finger_names: list[str] = []
    finger_sides: list[str] = []
    mano_vertex_ids: list[np.ndarray] = []
    smplx_vertex_ids: list[np.ndarray] = []
    for side, map_key in (("left", "left_hand"), ("right", "right_hand")):
        hand_ids = np.asarray(hand_vertex_ids[map_key], dtype=np.int64).reshape(-1)
        hand_template = template_vertices[hand_ids]
        for finger in VALID_MANO_FINGERS:
            center_id = int(MANO_FINGERTIP_CENTER_VERTEX_IDS[finger])
            if center_id < 0 or center_id >= hand_template.shape[0]:
                raise RuntimeError(f"MANO fingertip center id out of range: {finger}={center_id}")
            center = hand_template[center_id]
            d2 = np.sum((hand_template - center.reshape(1, 3)) ** 2, axis=1)
            selected_mano = np.argsort(d2, kind="stable")[:vertices_per_finger].astype(np.int32, copy=False)
            selected_smplx = hand_ids[selected_mano].astype(np.int32, copy=False)
            finger_names.append(finger)
            finger_sides.append(side)
            mano_vertex_ids.append(selected_mano)
            smplx_vertex_ids.append(selected_smplx)

    return {
        "finger_names": np.asarray(finger_names),
        "finger_sides": np.asarray(finger_sides),
        "mano_vertex_ids": np.stack(mano_vertex_ids, axis=0).astype(np.int32, copy=False),
        "smplx_vertex_ids": np.stack(smplx_vertex_ids, axis=0).astype(np.int32, copy=False),
    }


def build_mano_fingertip_vertex_table(
    *,
    smplx_model_path: str | Path,
    vertices_per_finger: int = MANO_FINGERTIP_VERTICES_PER_FINGER,
) -> dict[str, np.ndarray]:
    """Build 10 MANO fingertip vertex sets mapped into SMPL-X vertex ids.

    Rows are ordered as left thumb/index/middle/ring/pinky, then right
    thumb/index/middle/ring/pinky.  Every stored vertex id is a real SMPL-X mesh
    vertex obtained through MANO_SMPLX_vertex_ids.pkl, so the contact points lie
    on the hand mesh rather than on SMPL-X joint regressors.
    """
    table = _build_mano_fingertip_vertex_table_cached(
        str(Path(smplx_model_path).expanduser().resolve()),
        int(vertices_per_finger),
    )
    return {key: value.copy() for key, value in table.items()}


def _normalize_mano_contact_mode(contact_mode: str) -> str:
    mode = str(contact_mode).strip().lower()
    if mode not in VALID_MANO_CONTACT_MODES:
        raise RuntimeError(f"Unsupported MANO contact mode: {contact_mode!r}")
    return mode


def normalize_mano_segment_name(segment: str) -> str:
    key = str(segment).strip().lower()
    if key not in MANO_SEGMENT_ALIASES:
        raise RuntimeError(f"Unsupported MANO finger segment: {segment!r}")
    return MANO_SEGMENT_ALIASES[key]


def smplx_hand_joint_id(*, side: str, finger: str, segment: str) -> int:
    """Return the SMPL-X full-joint id for a MANO-style hand contact label."""
    side_key = str(side).strip().lower()
    finger_key = str(finger).strip().lower()
    segment_key = normalize_mano_segment_name(segment)
    if side_key not in _SMPLX_HAND_JOINT_IDS:
        raise RuntimeError(f"Unsupported hand side: {side!r}")
    if finger_key not in _SMPLX_HAND_JOINT_IDS[side_key]:
        raise RuntimeError(f"Unsupported hand finger: {finger!r}")
    return int(_SMPLX_HAND_JOINT_IDS[side_key][finger_key][segment_key])


def _mano_phalanx_label_rows() -> list[tuple[str, str, str]]:
    rows: list[tuple[str, str, str]] = []
    for side in ("left", "right"):
        for finger in VALID_MANO_FINGERS:
            for segment in VALID_MANO_SEGMENTS:
                rows.append((side, finger, segment))
    return rows


def _select_ranked_vertices(indices: np.ndarray, rank_score: np.ndarray, count: int) -> np.ndarray:
    unique = np.unique(indices.astype(np.int64, copy=False))
    if unique.size == 0:
        raise RuntimeError("Cannot select vertices from an empty MANO segment")
    order = np.argsort(rank_score[unique], kind="stable")
    selected = unique[order[: min(int(count), int(unique.size))]]
    if selected.size < int(count):
        pad = np.full((int(count) - int(selected.size),), int(selected[-1]), dtype=np.int64)
        selected = np.concatenate([selected, pad], axis=0)
    return selected.astype(np.int32, copy=False)


def _select_farthest_vertices(indices: np.ndarray, points: np.ndarray, count: int) -> np.ndarray:
    unique = np.unique(indices.astype(np.int64, copy=False))
    if unique.size == 0:
        raise RuntimeError("Cannot select vertices from an empty MANO hand candidate set")
    candidates = np.asarray(points, dtype=np.float32)[unique]
    center = candidates.mean(axis=0)
    first = int(np.argmin(np.sum((candidates - center.reshape(1, 3)) ** 2, axis=1)))
    selected_positions = [first]
    min_dist2 = np.sum((candidates - candidates[first].reshape(1, 3)) ** 2, axis=1)
    while len(selected_positions) < min(int(count), int(unique.size)):
        next_pos = int(np.argmax(min_dist2))
        selected_positions.append(next_pos)
        next_dist2 = np.sum((candidates - candidates[next_pos].reshape(1, 3)) ** 2, axis=1)
        min_dist2 = np.minimum(min_dist2, next_dist2)
    selected = unique[np.asarray(selected_positions, dtype=np.int64)]
    if selected.size < int(count):
        pad = np.full((int(count) - int(selected.size),), int(selected[-1]), dtype=np.int64)
        selected = np.concatenate([selected, pad], axis=0)
    return selected.astype(np.int32, copy=False)


def _build_mano_phalanx_vertex_table_from_model(
    smplx_model: torch.nn.Module,
    smplx_model_path_str: str,
    vertices_per_label: int,
    surface_side: str,
) -> dict[str, np.ndarray]:
    if vertices_per_label <= 0:
        raise RuntimeError(f"vertices_per_label must be positive, got {vertices_per_label}")
    surface = str(surface_side).strip().lower()
    if surface not in {"palmar", "all"}:
        raise RuntimeError(f"Unsupported MANO contact surface side: {surface_side!r}")

    template_vertices = smplx_model.v_template.detach().cpu().numpy().astype(np.float32, copy=False)
    lbs_weights = smplx_model.lbs_weights.detach().cpu().numpy().astype(np.float32, copy=False)
    hand_vertex_ids = load_mano_smplx_vertex_ids(smplx_model_path_str)
    palmar_ids = np.unique(np.asarray(MANO_PALMAR_CONTACT_VERTEX_IDS, dtype=np.int64))

    label_names: list[str] = []
    label_sides: list[str] = []
    label_fingers: list[str] = []
    label_segments: list[str] = []
    mano_vertex_ids: list[np.ndarray] = []
    smplx_vertex_ids: list[np.ndarray] = []
    valid_masks: list[np.ndarray] = []

    for side, finger, segment in _mano_phalanx_label_rows():
        map_key = f"{side}_hand"
        hand_ids = np.asarray(hand_vertex_ids[map_key], dtype=np.int64).reshape(-1)
        smplx_joint_id = int(_SMPLX_HAND_JOINT_IDS[side][finger][segment])
        joint_weights = lbs_weights[hand_ids, smplx_joint_id]
        segment_candidates = np.nonzero(joint_weights > 0.05)[0].astype(np.int64, copy=False)
        if segment_candidates.size == 0:
            segment_candidates = np.argsort(-joint_weights, kind="stable")[: max(vertices_per_label * 2, 8)]
        segment_center = template_vertices[hand_ids[segment_candidates]].mean(axis=0)

        if surface == "palmar":
            preferred = np.intersect1d(segment_candidates, palmar_ids, assume_unique=False)
            if preferred.size > 0:
                candidate_pool = preferred
            else:
                candidate_pool = palmar_ids
        else:
            candidate_pool = segment_candidates

        dist2 = np.sum((template_vertices[hand_ids] - segment_center.reshape(1, 3)) ** 2, axis=1)
        rank_score = dist2 - 0.01 * joint_weights
        selected_mano = _select_ranked_vertices(candidate_pool, rank_score, vertices_per_label)
        selected_smplx = hand_ids[selected_mano].astype(np.int32, copy=False)

        label_names.append(f"{side}_{finger}_{segment}")
        label_sides.append(side)
        label_fingers.append(finger)
        label_segments.append(segment)
        mano_vertex_ids.append(selected_mano)
        smplx_vertex_ids.append(selected_smplx)
        valid_masks.append(np.ones((vertices_per_label,), dtype=np.bool_))

    return {
        "contact_label_names": np.asarray(label_names),
        "contact_label_sides": np.asarray(label_sides),
        "contact_label_fingers": np.asarray(label_fingers),
        "contact_label_segments": np.asarray(label_segments),
        "contact_mano_vertex_ids": np.stack(mano_vertex_ids, axis=0).astype(np.int32, copy=False),
        "contact_smplx_vertex_ids": np.stack(smplx_vertex_ids, axis=0).astype(np.int32, copy=False),
        "contact_vertex_valid_mask": np.stack(valid_masks, axis=0).astype(np.bool_, copy=False),
    }


def build_mano_contact_vertex_table(
    *,
    contact_mode: str,
    smplx_model_path: str | Path,
    vertices_per_label: int = MANO_CONTACT_VERTICES_PER_LABEL,
    surface_side: str = "palmar",
    smplx_model: torch.nn.Module,
) -> dict[str, np.ndarray]:
    """Build contact-label MANO/SMPL-X vertex sets for reconstruction losses."""
    mode = _normalize_mano_contact_mode(contact_mode)
    model_path = str(Path(smplx_model_path).expanduser().resolve())
    surface = str(surface_side).strip().lower()
    if mode in {"mano_binary", "mano_fingertip10"}:
        phalanx_table = _build_mano_phalanx_vertex_table_from_model(
            smplx_model,
            model_path,
            int(vertices_per_label),
            surface,
        )
        label_names = np.asarray(
            [
                f"{side}_{finger}"
                for side in ("left", "right")
                for finger in VALID_MANO_FINGERS
            ]
        )
        phalanx_label_names = phalanx_table["contact_label_names"].astype("U32").reshape(-1)
        row_by_name = {str(name): int(idx) for idx, name in enumerate(phalanx_label_names.tolist())}
        distal_rows = np.asarray(
            [
                row_by_name[f"{side}_{finger}_distal"]
                for side in ("left", "right")
                for finger in VALID_MANO_FINGERS
            ],
            dtype=np.int64,
        )
        label_sides = np.asarray(
            [side for side in ("left", "right") for _finger in VALID_MANO_FINGERS],
        )
        label_fingers = np.asarray(
            [finger for _side in ("left", "right") for finger in VALID_MANO_FINGERS],
        )
        label_segments = np.asarray(["distal"] * int(label_names.shape[0]))
        fingertip_table = {
            "contact_label_names": label_names.copy(),
            "contact_label_sides": label_sides,
            "contact_label_fingers": label_fingers,
            "contact_label_segments": label_segments,
            "contact_mano_vertex_ids": phalanx_table["contact_mano_vertex_ids"][distal_rows].copy(),
            "contact_smplx_vertex_ids": phalanx_table["contact_smplx_vertex_ids"][distal_rows].copy(),
            "contact_vertex_valid_mask": phalanx_table["contact_vertex_valid_mask"][distal_rows].copy(),
        }
        if mode == "mano_fingertip10":
            return fingertip_table
        return {
            "contact_label_names": np.asarray(["left_hand", "right_hand"]),
            "contact_label_sides": np.asarray(["left", "right"]),
            "contact_label_fingers": np.asarray(["hand", "hand"]),
            "contact_label_segments": np.asarray(["hand", "hand"]),
            "contact_mano_vertex_ids": fingertip_table["contact_mano_vertex_ids"].reshape(2, -1),
            "contact_smplx_vertex_ids": fingertip_table["contact_smplx_vertex_ids"].reshape(2, -1),
            "contact_vertex_valid_mask": fingertip_table["contact_vertex_valid_mask"].reshape(2, -1),
        }

    table = _build_mano_phalanx_vertex_table_from_model(
        smplx_model,
        model_path,
        int(vertices_per_label),
        surface,
    )
    return {key: value.copy() for key, value in table.items()}


def _to_device_recursive(x, device: torch.device):
    """Move nested tensors in dict/list/tuple containers onto one device."""

    if torch.is_tensor(x):
        return x.to(device)
    if isinstance(x, dict):
        return {k: _to_device_recursive(v, device) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(_to_device_recursive(v, device) for v in x)
    return x


def _load_motion(video_dir: str | Path) -> dict:
    """Load the canonical motion result payload for one preprocess directory."""
    from pipeline.utils.world_utils import load_canonical_motion
    video_dir = Path(video_dir).resolve()
    return load_canonical_motion(video_dir / "motion" / "result.pt")


def transform_points_world_to_camera(points_world: np.ndarray, T_w2c: np.ndarray) -> np.ndarray:
    """Transform world-space points into the static camera frame."""
    points_world = np.asarray(points_world, dtype=np.float32)
    T_w2c = np.asarray(T_w2c, dtype=np.float32).reshape(4, 4)
    return (
        points_world @ T_w2c[:3, :3].T
        + T_w2c[:3, 3].reshape(*([1] * (points_world.ndim - 1)), 3)
    ).astype(np.float32)


def transform_dirs_world_to_camera(dirs_world: np.ndarray, T_w2c: np.ndarray) -> np.ndarray:
    """Rotate world-space direction vectors into the static camera frame."""
    dirs_world = np.asarray(dirs_world, dtype=np.float32)
    T_w2c = np.asarray(T_w2c, dtype=np.float32).reshape(4, 4)
    return _normalize_vectors_np(dirs_world @ T_w2c[:3, :3].T)


def _normalize_vectors_np(vectors: np.ndarray) -> np.ndarray:
    """Normalize a batch of 3D vectors, keeping zeros at zero."""
    vectors = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    out = np.zeros_like(vectors, dtype=np.float32)
    valid = norms[:, 0] > 1e-8
    out[valid] = vectors[valid] / norms[valid]
    return out


def _resolve_hand_joint_indices(hand_joint_indices: Optional[tuple[int, ...]] = None) -> tuple[int, ...]:
    """Resolve the SMPL-X hand/contact joint subset used for supervision."""
    if hand_joint_indices is not None:
        return tuple(int(idx) for idx in hand_joint_indices)
    return _BOTH_HAND_INTERACTION_JOINT_IDS


def _load_motion_params(video_dir: str | Path) -> dict:
    """Load canonical world-frame SMPL parameter payload from motion output."""
    motion = _load_motion(video_dir)
    return {"motion": motion, "smpl_params": motion["smpl_params_global"]}


def _build_smplx_forward_params(smpl_params: dict, *, num_frames: int, device: torch.device) -> dict:
    """Build a batched SMPL-X forward-input dict from a motion payload."""
    zero3 = torch.zeros((num_frames, 3), dtype=torch.float32, device=device)
    params = {}
    for key, dim in _SMPL_PARAM_DIMS.items():
        if key not in smpl_params:
            params[key] = torch.zeros((num_frames, dim), dtype=torch.float32, device=device)
            continue
        value = smpl_params[key]
        tensor = (
            value.detach().to(device=device, dtype=torch.float32)
            if isinstance(value, torch.Tensor)
            else torch.as_tensor(value, dtype=torch.float32, device=device)
        )
        tensor = tensor.reshape(1, -1) if tensor.ndim == 1 else tensor.reshape(tensor.shape[0], -1)
        if tensor.shape[0] == 1 and num_frames > 1:
            tensor = tensor.repeat(num_frames, 1)
        params[key] = tensor[:num_frames]
    for key in ("jaw_pose", "leye_pose", "reye_pose"):
        if params[key].shape[-1] != 3:
            params[key] = zero3
    return params


def _infer_smpl_num_frames(smpl_params: dict) -> int:
    for key in ("global_orient", "body_pose", "transl", "betas"):
        if key not in smpl_params:
            continue
        value = smpl_params[key]
        tensor = value if isinstance(value, torch.Tensor) else torch.as_tensor(value)
        return 1 if tensor.ndim == 1 else int(tensor.shape[0])
    raise RuntimeError("Cannot infer SMPL-X sequence length from parameters")


def _compute_human_orientation_dirs(joints_world: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Estimate front/up directions from the first 22 SMPL-X joints."""
    left_hip = joints_world[:, 1]
    right_hip = joints_world[:, 2]
    left_knee = joints_world[:, 4]
    left_ankle = joints_world[:, 7]
    right_ankle = joints_world[:, 8]
    left_toe = joints_world[:, 10]
    right_toe = joints_world[:, 11]
    left_shoulder = joints_world[:, 13]
    right_shoulder = joints_world[:, 14]
    right_wrist = joints_world[:, 21]
    front_dirs = _normalize_vectors_np(np.cross(right_shoulder - left_hip, left_shoulder - right_hip))
    arm = right_wrist - right_shoulder
    front_dirs[np.sum(front_dirs * arm, axis=1) < 0.0] *= -1.0
    up_dirs = _normalize_vectors_np(np.cross(right_toe - left_ankle, left_toe - right_ankle))
    leg = left_knee - left_ankle
    up_dirs[np.sum(up_dirs * leg, axis=1) < 0.0] *= -1.0
    return front_dirs.astype(np.float32), up_dirs.astype(np.float32)


def _load_human_batch(
    *,
    video_dir: str | Path,
    smplx_model_path: str,
    max_frames: int,
    hand_joint_indices: Optional[tuple[int, ...]] = None,
    T_w2c: np.ndarray | None = None,
    smplx_model: torch.nn.Module | None = None,
    smplx_faces: np.ndarray | None = None,
) -> dict:
    """Decode one canonical world-zup human sequence and package geometry/direction batches."""
    motion_batch = _load_motion_params(video_dir)
    smpl_params = motion_batch["smpl_params"]
    num_frames = int(min(int(max_frames), smpl_params["global_orient"].shape[0]))
    if (smplx_model is None) != (smplx_faces is None):
        raise RuntimeError("smplx_model and smplx_faces must be provided together")
    if smplx_model is None:
        smplx_model, smplx_faces = build_smplx_model(smplx_model_path)
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        smplx_model = smplx_model.to(device=device)
    else:
        device = smplx_model.v_template.device
    smplx_forward_params = _build_smplx_forward_params(
        smpl_params,
        num_frames=num_frames,
        device=device,
    )
    with torch.no_grad():
        smplx_out = smplx_model(**smplx_forward_params)
    joints = smplx_out.joints.detach().cpu().numpy().astype(np.float32)
    vertices = smplx_out.vertices.detach().cpu().numpy().astype(np.float32)
    take_idx = [idx for idx in _resolve_hand_joint_indices(hand_joint_indices) if idx < joints.shape[1]]
    hand_points = joints[:, take_idx] if take_idx else np.zeros((num_frames, 0, 3), dtype=np.float32)
    front_dirs, up_dirs = _compute_human_orientation_dirs(joints[:, :22])
    human_batch = {
        "hand_points": hand_points.astype(np.float32),
        "joints": joints.astype(np.float32),
        "vertices": vertices.astype(np.float32),
        "faces": np.asarray(smplx_faces, dtype=np.int64),
        "smpl_params": {
            key: value.detach().cpu().numpy().astype(np.float32)
            for key, value in smplx_forward_params.items()
        },
        "left_hand_pose": smplx_forward_params["left_hand_pose"].detach().cpu().numpy().astype(np.float32),
        "right_hand_pose": smplx_forward_params["right_hand_pose"].detach().cpu().numpy().astype(np.float32),
        "front_dirs": front_dirs,
        "up_dirs": up_dirs,
        "motion_meta": dict(motion_batch["motion"]["meta"]),
    }
    if T_w2c is not None:
        human_batch["hand_points_cam"] = transform_points_world_to_camera(human_batch["hand_points"], T_w2c)
        human_batch["vertices_cam"] = transform_points_world_to_camera(human_batch["vertices"], T_w2c)
        human_batch["front_dirs_cam"] = transform_dirs_world_to_camera(human_batch["front_dirs"], T_w2c)
        human_batch["up_dirs_cam"] = transform_dirs_world_to_camera(human_batch["up_dirs"], T_w2c)
    return human_batch


def load_human_batch_world_zup(
    *,
    video_dir: str | Path,
    smplx_model_path: str,
    max_frames: int,
    hand_joint_indices: Optional[tuple[int, ...]] = None,
    T_w2c: np.ndarray | None = None,
    smplx_model: torch.nn.Module | None = None,
    smplx_faces: np.ndarray | None = None,
) -> dict:
    """Load world-Z-up human geometry, hand points, and orientation directions."""
    return _load_human_batch(
        video_dir=video_dir,
        smplx_model_path=smplx_model_path,
        max_frames=max_frames,
        hand_joint_indices=hand_joint_indices,
        T_w2c=T_w2c,
        smplx_model=smplx_model,
        smplx_faces=smplx_faces,
    )


def load_human_orientation_dirs_sequence_world_zup(
    *,
    video_dir: str | Path,
    smplx_model_path: str,
    max_frames: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Load world-Z-up human front/up direction sequences."""
    human_batch = load_human_batch_world_zup(
        video_dir=video_dir,
        smplx_model_path=smplx_model_path,
        max_frames=max_frames,
    )
    return human_batch["front_dirs"], human_batch["up_dirs"]


def load_human_hand_points_sequence_world_zup(
    *,
    video_dir: str | Path,
    smplx_model_path: str,
    max_frames: int,
    hand_joint_indices: Optional[tuple[int, ...]] = None,
) -> np.ndarray:
    """Load world-Z-up human hand/contact joint trajectories."""
    human_batch = load_human_batch_world_zup(
        video_dir=video_dir,
        smplx_model_path=smplx_model_path,
        max_frames=max_frames,
        hand_joint_indices=hand_joint_indices,
    )
    return human_batch["hand_points"]


def load_human_vertices_sequence_world_zup(
    *,
    video_dir: str | Path,
    smplx_model_path: str,
    max_frames: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Load world-Z-up human mesh vertices and faces."""
    human_batch = load_human_batch_world_zup(
        video_dir=video_dir,
        smplx_model_path=smplx_model_path,
        max_frames=max_frames,
    )
    return human_batch["vertices"], human_batch["faces"]


def compute_human_visual_state(
    pred: dict,
    camera_meta: dict,
    flat_hand_mean: bool = False,
    use_pca: bool = True,
    use_smplx_faces: bool = False,
    device: str = "cuda",
):
    """Decode canonical motion output into a visualization state bundle.

    Single SMPL-X forward on world-zup ``smpl_params_global``; cam-frame verts
    are derived by applying ``T_w2c = inv(T_c2w)`` to the world verts. Returns
    a state dict and the unmodified ``pred`` for back-compat.
    """

    from pipeline.utils.world_utils import ensure_canonical_motion

    pred_canonical = ensure_canonical_motion(pred)
    device_t = torch.device(device)
    with patched_smplx_create_mean_pose():
        smplx_model = _make_visual_smplx_model(flat_hand_mean=flat_hand_mean, device=device_t)
    smplx2smpl, j_regressor = _load_body_assets(device_t)
    smpl_params_global_raw = _to_device_recursive(pred_canonical["smpl_params_global"], device_t)
    smpl_params_global = _build_smplx_forward_params(
        smpl_params_global_raw,
        num_frames=_infer_smpl_num_frames(smpl_params_global_raw),
        device=device_t,
    )

    smplx_out_global = smplx_model(**smpl_params_global)
    smplx_vertices_global = smplx_out_global.vertices.to(dtype=torch.float32)
    smplx2smpl = smplx2smpl.to(dtype=torch.float32)
    verts_global_smpl = torch.stack([torch.matmul(smplx2smpl, v_) for v_ in smplx_vertices_global])

    if use_smplx_faces:
        render_faces = np.asarray(smplx_model.faces, dtype=np.int64)
        verts_world_render = smplx_vertices_global
    else:
        render_faces = _load_smpl_faces()
        verts_world_render = verts_global_smpl

    T_c2w = torch.as_tensor(camera_meta["extrinsics"]["T_c2w"], dtype=torch.float32, device=device_t).reshape(4, 4)
    T_w2c = torch.as_tensor(invert_pose_matrix(T_c2w.detach().cpu().numpy()), dtype=torch.float32, device=device_t)
    R_w2c = T_w2c[:3, :3]
    t_w2c = T_w2c[:3, 3]
    verts_incam_render = verts_world_render @ R_w2c.T + t_w2c

    joints_world = einsum(j_regressor, verts_global_smpl, "j v, l v i -> l j i")
    root_world = joints_world[:, 0]

    root_min = root_world.min(0)[0]
    root_max = root_world.max(0)[0]
    vert_min = verts_global_smpl.reshape(-1, 3).min(0)[0]
    vert_max = verts_global_smpl.reshape(-1, 3).max(0)[0]

    meta = pred_canonical["meta"]
    if "ground_z" not in meta:
        raise RuntimeError("compute_human_visual_state: meta['ground_z'] missing")
    ground_z = float(meta["ground_z"])

    K0 = torch.as_tensor(camera_meta["intrinsics"]["K_fullimg"], dtype=torch.float32).detach().cpu()
    if tuple(K0.shape) != (3, 3):
        raise RuntimeError(f"camera/meta.json intrinsics.K_fullimg must be fixed (3,3), got {tuple(K0.shape)}")
    K_seq = K0.unsqueeze(0).repeat(verts_incam_render.shape[0], 1, 1)

    return {
        "pred": pred,
        "K_seq": K_seq,
        "faces": render_faces,
        "human_incam": verts_incam_render.detach().cpu(),
        "human_world": verts_world_render.detach().cpu(),
        "root_world": root_world.detach().cpu(),
        "camera_T_c2w": T_c2w.detach().cpu(),
        "camera_T_w2c": T_w2c.detach().cpu(),
        "world_up_axis": "z",
        "ground_mesh": {
            "length": float(max((vert_max - vert_min)[0], (vert_max - vert_min)[1]).item() * 1.5),
            "cx": float(((root_min + root_max) / 2.0)[0].item()),
            "cy": float(((root_min + root_max) / 2.0)[1].item()),
            "z": ground_z,
        },
    }, pred
