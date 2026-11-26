"""HOI-FHLI-style grasp energy on the current SMPL-X hand mesh.

This module adapts the five HOI-FHLI grasp terms to the reconstruction
pipeline. It does not run the original standalone MANO annealing optimizer:
the inputs are the current SMPL-X vertices/joints/hand pose and the current
object contact-region surface samples.
"""

from __future__ import annotations

import pickle
from pathlib import Path
import re
from typing import Optional

import torch
import torch.nn.functional as F
from pytorch3d.ops import knn_points as pytorch3d_knn_points


def knn_points(points, targets, *, K):
    """Use the same KNN indices with a deterministic distance gradient when required."""
    if (
        not torch.are_deterministic_algorithms_enabled()
        or not torch.is_grad_enabled()
        or not (points.requires_grad or targets.requires_grad)
    ):
        return pytorch3d_knn_points(points, targets, K=K)
    with torch.no_grad():
        nearest = pytorch3d_knn_points(points, targets, K=K)
    indices = nearest.idx
    batch, count, neighbors = indices.shape
    selected = torch.gather(
        targets, 1, indices.reshape(batch, -1, 1).expand(-1, -1, 3),
    ).reshape(batch, count, neighbors, 3)
    distances = ((points.unsqueeze(2) - selected) ** 2).sum(dim=-1)
    return nearest._replace(dists=distances)


_FINGER_ALIASES = {
    "t": "thumb",
    "thumb": "thumb",
    "i": "index",
    "index": "index",
    "m": "middle",
    "middle": "middle",
    "r": "ring",
    "ring": "ring",
    "p": "pinky",
    "pinky": "pinky",
    "little": "pinky",
}
_VALID_FINGERS = ("thumb", "index", "middle", "ring", "pinky")
_SIDE_ALIASES = {"l": "left", "left": "left", "r": "right", "right": "right"}
_WHOLE_HAND_LABEL = "hand"


def _knn_k1_squared(points: torch.Tensor, targets: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return squared KNN distance and index for each point against targets."""
    if points.ndim != 2 or points.shape[-1] != 3:
        raise RuntimeError(f"points must have shape (N,3), got {tuple(points.shape)}")
    if targets.ndim != 2 or targets.shape[-1] != 3:
        raise RuntimeError(f"targets must have shape (M,3), got {tuple(targets.shape)}")
    if int(points.shape[0]) == 0 or int(targets.shape[0]) == 0:
        raise RuntimeError("KNN distance requires non-empty points and targets")
    result = knn_points(
        points.reshape(1, -1, 3).contiguous(),
        targets.reshape(1, -1, 3).contiguous(),
        K=1,
    )
    return result.dists[0, :, 0], result.idx[0, :, 0]


def _resolve_grasp_root(asset_root: str | Path) -> Path:
    root = Path(asset_root).expanduser()
    if (root / "mano" / "contact_indices.json").is_file():
        return root
    if (root / "grasp_generation" / "mano" / "contact_indices.json").is_file():
        return root / "grasp_generation"
    raise FileNotFoundError(
        "Could not resolve HOI-FHLI grasp_generation root from "
        f"{root}. Expected mano/contact_indices.json below it."
    )


def _torch_load_pose_distrib(path: Path, *, device: torch.device):
    try:
        return torch.load(str(path), map_location=device, weights_only=False)
    except TypeError:
        return torch.load(str(path), map_location=device)


def _tensor_from_pickle_key(path: Path, key: str, *, device: torch.device) -> torch.Tensor:
    with path.open("rb") as fh:
        data = pickle.load(fh)
    return torch.as_tensor(data[key], dtype=torch.long, device=device)


def load_hoifhli_grasp_assets(asset_root: str | Path, *, device: torch.device) -> dict[str, object]:
    """Load the same MANO/SMPL-X hand assets used by HOI-FHLI."""

    grasp_root = _resolve_grasp_root(asset_root)
    model_root = grasp_root.parent / "data" / "smpl_all_models"
    vertex_ids_path = model_root / "MANO_SMPLX_vertex_ids.pkl"
    face_ids_path = model_root / "MANO_SMPLX_face_ids.pkl"
    if not vertex_ids_path.is_file():
        raise FileNotFoundError(f"Missing HOI-FHLI MANO->SMPL-X vertex map: {vertex_ids_path}")
    if not face_ids_path.is_file():
        raise FileNotFoundError(f"Missing HOI-FHLI MANO->SMPL-X face map: {face_ids_path}")

    pose_distrib = _torch_load_pose_distrib(grasp_root / "mano" / "pose_distrib.pt", device=device)
    if len(pose_distrib) < 2:
        raise RuntimeError(f"{grasp_root / 'mano' / 'pose_distrib.pt'} must contain mean and std tensors")
    pose_mean = torch.as_tensor(pose_distrib[0], dtype=torch.float32, device=device).reshape(-1)
    pose_std = torch.as_tensor(pose_distrib[1], dtype=torch.float32, device=device).reshape(-1)
    if int(pose_mean.numel()) != 45 or int(pose_std.numel()) != 45:
        raise RuntimeError(
            "HOI-FHLI pose_distrib.pt must provide 45D hand-pose mean/std, "
            f"got mean={tuple(pose_mean.shape)} std={tuple(pose_std.shape)}"
        )

    finger_contact_indices = {
        # These are the local MANO/SMPL-X hand vertex ids hard-coded in HOI-FHLI HandModel.
        "thumb": torch.tensor(
            [699, 700, 753, 754, 714, 741, 755, 757, 739, 756, 760, 740, 762, 763],
            dtype=torch.long,
            device=device,
        ),
        "index": torch.tensor(
            [194, 195, 165, 48, 49, 166, 46, 47, 280, 237, 238, 340, 341, 330, 342, 328, 343],
            dtype=torch.long,
            device=device,
        ),
        "middle": torch.tensor(
            [375, 386, 387, 358, 359, 376, 356, 357, 402, 396, 397, 452, 453, 440, 454, 438, 455],
            dtype=torch.long,
            device=device,
        ),
        "ring": torch.tensor(
            [485, 496, 497, 470, 471, 486, 468, 469, 513, 506, 507, 563, 564, 551, 565, 549, 566],
            dtype=torch.long,
            device=device,
        ),
        "pinky": torch.tensor(
            [614, 615, 582, 583, 580, 581, 681, 681, 625, 666, 683],
            dtype=torch.long,
            device=device,
        ),
        "palm": torch.tensor([73, 96, 98, 99, 772, 774, 775, 777], dtype=torch.long, device=device),
    }
    return {
        "left_hand_vertex_ids": _tensor_from_pickle_key(vertex_ids_path, "left_hand", device=device).reshape(-1),
        "right_hand_vertex_ids": _tensor_from_pickle_key(vertex_ids_path, "right_hand", device=device).reshape(-1),
        "left_hand_faces": _tensor_from_pickle_key(face_ids_path, "left_hand", device=device).reshape(-1, 3),
        "right_hand_faces": _tensor_from_pickle_key(face_ids_path, "right_hand", device=device).reshape(-1, 3),
        "pose_mean": pose_mean,
        "pose_std": pose_std.clamp_min(1.0e-6),
        "finger_contact_indices": finger_contact_indices,
        "left_spen_joint_ids": torch.as_tensor(
            list(range(20, 21)) + list(range(25, 40)) + list(range(-61, -56)),
            dtype=torch.long,
            device=device,
        ),
        "right_spen_joint_ids": torch.as_tensor(
            list(range(21, 22)) + list(range(40, 55)) + list(range(-56, -51)),
            dtype=torch.long,
            device=device,
        ),
    }


def has_enabled_grasp_weights(grasp_cfg) -> bool:
    """Return whether any HOI-FHLI-style grasp term is enabled."""

    return (
        grasp_cfg.dis > 0.0
        or grasp_cfg.fc > 0.0
        or grasp_cfg.pen > 0.0
        or grasp_cfg.prior > 0.0
        or grasp_cfg.spen > 0.0
    )


def parse_contact_label(label: object) -> tuple[Optional[str], Optional[str]]:
    """Parse pipeline contact labels into anatomical side and finger names."""

    text = str(label).strip()
    if not text:
        return None, None
    normalized = re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_").lower()
    tokens = [tok for tok in normalized.split("_") if tok]
    side = None
    finger = None
    if len(tokens) >= 2:
        if tokens[0] in _SIDE_ALIASES:
            side = _SIDE_ALIASES[tokens[0]]
        if tokens[1] == _WHOLE_HAND_LABEL:
            finger = _WHOLE_HAND_LABEL
        elif tokens[1] in _FINGER_ALIASES:
            finger = _FINGER_ALIASES[tokens[1]]
    if side is None or finger is None:
        compact = normalized
        if len(compact) >= 2:
            if compact[0] in _SIDE_ALIASES:
                side = _SIDE_ALIASES[compact[0]]
            if compact[1] in _FINGER_ALIASES:
                finger = _FINGER_ALIASES[compact[1]]
    return side, finger


def _zero_like_reference(ref: torch.Tensor) -> torch.Tensor:
    return ref.sum() * 0.0


def _mesh_vertex_normals(vertices: torch.Tensor, faces: torch.Tensor) -> torch.Tensor:
    normals = torch.zeros_like(vertices)
    if vertices.numel() == 0 or faces.numel() == 0:
        return normals
    tri = vertices.index_select(0, faces.reshape(-1)).reshape(-1, 3, 3)
    face_normals = torch.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], dim=1)
    normals.index_add_(0, faces[:, 0], face_normals)
    normals.index_add_(0, faces[:, 1], face_normals)
    normals.index_add_(0, faces[:, 2], face_normals)
    return F.normalize(normals, dim=-1, eps=1.0e-12)


def _mesh_vertex_normals_batch(vertices: torch.Tensor, faces: torch.Tensor) -> torch.Tensor:
    normals = torch.zeros_like(vertices)
    batch_size, face_count = int(vertices.shape[0]), int(faces.shape[1])
    tri = torch.gather(
        vertices,
        1,
        faces.reshape(batch_size, -1).unsqueeze(-1).expand(-1, -1, 3),
    ).reshape(
        batch_size,
        face_count,
        3,
        3,
    )
    face_normals = torch.cross(tri[:, :, 1] - tri[:, :, 0], tri[:, :, 2] - tri[:, :, 0], dim=2)
    normals.scatter_add_(1, faces[:, :, 0].unsqueeze(-1).expand(-1, -1, 3), face_normals)
    normals.scatter_add_(1, faces[:, :, 1].unsqueeze(-1).expand(-1, -1, 3), face_normals)
    normals.scatter_add_(1, faces[:, :, 2].unsqueeze(-1).expand(-1, -1, 3), face_normals)
    return F.normalize(normals, dim=-1, eps=1.0e-12)


def _active_labels(
    *,
    hand_contact_mask: torch.Tensor,
    contact_label_names,
) -> list[tuple[int, str, str, str]]:
    active = torch.nonzero(hand_contact_mask.reshape(-1), as_tuple=False).reshape(-1)
    if contact_label_names is None:
        raise RuntimeError("HOI-FHLI-style grasp loss requires contact_label_names")
    labels = [str(x) for x in contact_label_names]
    out: list[tuple[int, str, str, str]] = []
    for offset_t in active.detach().cpu().tolist():
        offset = int(offset_t)
        if offset < 0 or offset >= len(labels):
            raise RuntimeError(
                f"Active contact label index {offset} is out of range for {len(labels)} grasp labels"
            )
        side, finger = parse_contact_label(labels[offset])
        if side is None or finger is None:
            raise RuntimeError(f"Could not parse active contact label for grasp loss: {labels[offset]!r}")
        out.append((offset, labels[offset], side, finger))
    return out


def _side_hand_vertices(
    assets: dict[str, object],
    human_vertices_world: torch.Tensor,
    side: str,
) -> torch.Tensor:
    ids = assets["left_hand_vertex_ids"] if side == "left" else assets["right_hand_vertex_ids"]
    return human_vertices_world.index_select(0, ids.to(device=human_vertices_world.device, dtype=torch.long))


def _side_hand_faces(assets: dict[str, object], side: str, *, device: torch.device) -> torch.Tensor:
    faces = assets["left_hand_faces"] if side == "left" else assets["right_hand_faces"]
    return faces.to(device=device, dtype=torch.long)


def _side_pose_mean(assets: dict[str, object], side: str, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    mean = assets["pose_mean"].to(device=device, dtype=dtype)
    if side == "left":
        mean = mean.clone()
        mean[1::3] *= -1.0
        mean[2::3] *= -1.0
    return mean


def _select_label_contact_points(
    *,
    assets: dict[str, object],
    human_vertices_world: torch.Tensor,
    object_surface_points_world: torch.Tensor,
    active: list[tuple[int, str, str, str]],
    points_per_label: int,
) -> torch.Tensor:
    selected = []
    for _offset, _label, side, finger in active:
        hand_vertices = _side_hand_vertices(assets, human_vertices_world, side)
        if finger == _WHOLE_HAND_LABEL:
            candidate_parts = [assets["finger_contact_indices"][name].reshape(-1) for name in _VALID_FINGERS]
            candidates = torch.unique(torch.cat(candidate_parts, dim=0))
        else:
            candidates = assets["finger_contact_indices"][finger]
        candidates = candidates.to(device=hand_vertices.device, dtype=torch.long).reshape(-1)
        if candidates.numel() == 0:
            continue
        candidate_points = hand_vertices.index_select(0, candidates)
        with torch.no_grad():
            dist, _nearest = _knn_k1_squared(candidate_points, object_surface_points_world)
            k = min(int(points_per_label), int(candidate_points.shape[0]))
            chosen = torch.topk(dist, k=k, largest=False).indices
        selected.append(candidate_points.index_select(0, chosen))
    if not selected:
        return human_vertices_world.new_zeros((0, 3))
    return torch.cat(selected, dim=0)


def _force_closure_loss(
    *,
    contact_points_world: torch.Tensor,
    contact_normals_world: torch.Tensor,
    object_center_world: torch.Tensor,
) -> torch.Tensor:
    """HOI-FHLI force-closure term after expressing points in object-local coordinates."""

    n_contact = int(contact_points_world.shape[0])
    if n_contact <= 0:
        return _zero_like_reference(contact_points_world)
    points = contact_points_world - object_center_world.reshape(1, 3)
    normals = contact_normals_world.reshape(1, 1, 3 * n_contact)
    transform = torch.tensor(
        [
            [0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ],
        dtype=contact_points_world.dtype,
        device=contact_points_world.device,
    )
    g = torch.cat(
        [
            torch.eye(3, dtype=contact_points_world.dtype, device=contact_points_world.device)
            .expand(1, n_contact, 3, 3)
            .reshape(1, 3 * n_contact, 3),
            (points @ transform).reshape(1, 3 * n_contact, 3),
        ],
        dim=2,
    )
    return torch.norm(normals @ g, dim=[1, 2]).pow(2)[0]


def _hand_surface_penetration(
    *,
    assets: dict[str, object],
    human_vertices_world: torch.Tensor,
    object_surface_points_world: torch.Tensor,
    side: str,
) -> torch.Tensor:
    hand_vertices = _side_hand_vertices(assets, human_vertices_world, side)
    hand_faces = _side_hand_faces(assets, side, device=human_vertices_world.device)
    if hand_vertices.numel() == 0 or hand_faces.numel() == 0 or object_surface_points_world.numel() == 0:
        return _zero_like_reference(human_vertices_world)
    hand_normals = _mesh_vertex_normals(hand_vertices, hand_faces).detach()
    _dist, nn = _knn_k1_squared(object_surface_points_world, hand_vertices)
    nearest_hand = hand_vertices.index_select(0, nn)
    nearest_normals = hand_normals.index_select(0, nn)
    # Same sign convention as HOI-FHLI HandModel.cal_distance: interiors are positive.
    signed = -((object_surface_points_world - nearest_hand) * nearest_normals).sum(dim=-1)
    return torch.where(signed > 0.0, signed, torch.zeros_like(signed)).sum()


def _hand_pose_prior(
    *,
    assets: dict[str, object],
    side: str,
    hand_pose: torch.Tensor,
    human_joints_world: torch.Tensor,
    wrist_anchor_world: torch.Tensor,
    wrist_anchor_weight: float,
) -> torch.Tensor:
    pose = hand_pose.reshape(-1).to(dtype=torch.float32)
    if int(pose.numel()) != 45:
        raise RuntimeError(f"{side} hand pose must be 45D for HOI-FHLI prior, got {tuple(hand_pose.shape)}")
    mean = _side_pose_mean(assets, side, device=pose.device, dtype=pose.dtype)
    std = assets["pose_std"].to(device=pose.device, dtype=pose.dtype).clamp_min(1.0e-6)
    prior = torch.norm((pose - mean) / std, dim=-1)
    wrist_id = 20 if side == "left" else 21
    if int(human_joints_world.shape[0]) <= wrist_id:
        raise RuntimeError(
            f"SMPL-X joint tensor has {int(human_joints_world.shape[0])} joints, "
            f"which is insufficient for HOI-FHLI {side} wrist translation prior"
        )
    wrist = human_joints_world[wrist_id].to(device=pose.device, dtype=pose.dtype)
    anchor = wrist_anchor_world.to(device=pose.device, dtype=pose.dtype).reshape(3)
    prior = prior + wrist_anchor_weight * torch.norm(wrist - anchor, dim=-1)
    return prior


def _self_penetration_exact(
    *,
    assets: dict[str, object],
    side: str,
    human_joints_world: torch.Tensor,
) -> torch.Tensor:
    joint_ids = assets["left_spen_joint_ids"] if side == "left" else assets["right_spen_joint_ids"]
    joint_ids = joint_ids.to(device=human_joints_world.device, dtype=torch.long)
    joint_ids = torch.where(joint_ids < 0, joint_ids + int(human_joints_world.shape[0]), joint_ids)
    if bool((joint_ids < 0).any().item()) or bool((joint_ids >= int(human_joints_world.shape[0])).any().item()):
        raise RuntimeError(
            f"SMPL-X joint tensor has {int(human_joints_world.shape[0])} joints, "
            f"which is insufficient for HOI-FHLI {side} hand self-penetration"
        )
    keypoints = human_joints_world.index_select(0, joint_ids)
    dis = (
        (keypoints.unsqueeze(0) - keypoints.unsqueeze(1) + 1.0e-13)
        .square()
        .sum(dim=-1)
        .sqrt()
    )
    dis = torch.where(dis < 1.0e-6, 1.0e6 * torch.ones_like(dis), dis)
    loss = -torch.where(dis < 0.018, dis, torch.zeros_like(dis))
    return loss.sum()


def compute_hoifhli_grasp_energy_smplx(
    *,
    assets: dict[str, object],
    frame_inputs: dict[str, object],
    object_surface_points_world: torch.Tensor,
    object_surface_normals_world: torch.Tensor,
    contact_points_per_label: int,
    prior_wrist_anchor_weight: float,
) -> dict[str, torch.Tensor]:
    """Evaluate raw HOI-FHLI-style terms on active contact labels.

    ``object_surface_points_world`` and ``object_surface_normals_world`` must be
    sampled from the object contact region. The function intentionally has no
    access to the full object mesh.
    """
    if contact_points_per_label <= 0:
        raise RuntimeError(
            "optimization.grasp.contact_points_per_label must be positive, "
            f"got {contact_points_per_label}"
        )

    human_vertices_world = frame_inputs["human_vertices_world"]
    human_joints_world = frame_inputs["human_joints_world"]
    left_hand_pose = frame_inputs["left_hand_pose"]
    right_hand_pose = frame_inputs["right_hand_pose"]
    left_wrist_anchor_world = frame_inputs["left_wrist_anchor_world"]
    right_wrist_anchor_world = frame_inputs["right_wrist_anchor_world"]
    hand_contact_mask = frame_inputs["hand_contact_mask"]
    contact_label_names = frame_inputs["contact_label_names"]

    if human_vertices_world is None or human_vertices_world.numel() == 0:
        raise RuntimeError("HOI-FHLI-style grasp loss requires human_vertices_world")
    if human_joints_world is None or human_joints_world.numel() == 0:
        raise RuntimeError("HOI-FHLI-style grasp loss requires human_joints_world")

    zero = _zero_like_reference(human_vertices_world)
    active = _active_labels(hand_contact_mask=hand_contact_mask, contact_label_names=contact_label_names)
    if not active:
        return {"dis": zero, "fc": zero, "pen": zero, "prior": zero, "spen": zero}
    if object_surface_points_world is None or object_surface_points_world.numel() == 0:
        raise RuntimeError("HOI-FHLI-style grasp loss requires object contact-region surface samples")
    if object_surface_normals_world is None or object_surface_normals_world.numel() == 0:
        raise RuntimeError("HOI-FHLI-style grasp loss requires object contact-region surface normals")

    object_surface_points_world = object_surface_points_world.to(
        device=human_vertices_world.device,
        dtype=human_vertices_world.dtype,
    )
    object_surface_normals_world = F.normalize(
        object_surface_normals_world.to(device=human_vertices_world.device, dtype=human_vertices_world.dtype),
        dim=-1,
        eps=1.0e-12,
    )

    contact_points = _select_label_contact_points(
        assets=assets,
        human_vertices_world=human_vertices_world,
        object_surface_points_world=object_surface_points_world,
        active=active,
        points_per_label=contact_points_per_label,
    )
    if contact_points.numel() == 0:
        dis = zero
        fc = zero
    else:
        nearest_dist_sq, nearest_indices = _knn_k1_squared(contact_points, object_surface_points_world)
        dis = nearest_dist_sq.clamp_min(1.0e-12).sqrt().sum()
        nearest_normals = object_surface_normals_world.index_select(0, nearest_indices)
        fc = _force_closure_loss(
            contact_points_world=contact_points,
            contact_normals_world=nearest_normals,
            object_center_world=object_surface_points_world.mean(dim=0),
        )

    active_sides = sorted({side for _offset, _label, side, _finger in active})
    pen = zero
    prior = zero
    spen = zero
    for side in active_sides:
        pen = pen + _hand_surface_penetration(
            assets=assets,
            human_vertices_world=human_vertices_world,
            object_surface_points_world=object_surface_points_world,
            side=side,
        )
        pose = left_hand_pose if side == "left" else right_hand_pose
        wrist_anchor = left_wrist_anchor_world if side == "left" else right_wrist_anchor_world
        prior = prior + _hand_pose_prior(
            assets=assets,
            side=side,
            hand_pose=pose,
            human_joints_world=human_joints_world,
            wrist_anchor_world=wrist_anchor,
            wrist_anchor_weight=prior_wrist_anchor_weight,
        )
        spen = spen + _self_penetration_exact(
            assets=assets,
            side=side,
            human_joints_world=human_joints_world,
        )

    return {"dis": dis, "fc": fc, "pen": pen, "prior": prior, "spen": spen}


def prepare_hoifhli_grasp_batch_inputs(
    *,
    assets: dict[str, object],
    frame_inputs: list[dict[str, object]],
    grasp_cfg,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Prepare fixed contact-label tensors used by every sampled batch."""
    contact_assignment = str(grasp_cfg.contact_assignment)
    if contact_assignment not in {"nearest", "annealing", "oriented", "opposed", "opposed_surface", "opposed_mesh", "opposed_mesh_contact_only"}:
        raise RuntimeError(
            f"Unsupported optimization.grasp.contact_assignment={contact_assignment!r}"
        )
    labels = [str(value) for value in frame_inputs[0]["contact_label_names"]]
    candidate_indices: list[torch.Tensor] = []
    thumb_candidates: list[torch.Tensor] = []
    label_sides: list[int] = []
    for label in labels:
        side, finger = parse_contact_label(label)
        if side is None or finger is None:
            raise RuntimeError(f"Could not parse contact label for grasp loss: {label!r}")
        if finger == _WHOLE_HAND_LABEL:
            if contact_assignment == "annealing":
                parts = [
                    assets["finger_contact_indices"][name].reshape(-1)
                    for name in (*_VALID_FINGERS, "palm")
                ]
            else:
                parts = [assets["finger_contact_indices"][name].reshape(-1) for name in _VALID_FINGERS]
            local_indices = torch.unique(torch.cat(parts, dim=0))
        else:
            local_indices = assets["finger_contact_indices"][finger]
        hand_indices = assets[f"{side}_hand_vertex_ids"].to(device=device, dtype=torch.long)
        candidate_indices.append(hand_indices.index_select(0, local_indices.to(device=device, dtype=torch.long)))
        if contact_assignment in {"opposed", "opposed_surface", "opposed_mesh", "opposed_mesh_contact_only"}:
            thumb = assets["finger_contact_indices"]["thumb"].to(device=device, dtype=torch.long).reshape(-1)
            if finger == _WHOLE_HAND_LABEL:
                thumb_candidates.append(torch.isin(local_indices.to(device=device, dtype=torch.long), thumb))
            else:
                thumb_candidates.append(torch.zeros(local_indices.numel(), dtype=torch.bool, device=device))
        label_sides.append(0 if side == "left" else 1)

    max_candidates = max(int(indices.numel()) for indices in candidate_indices)
    padded_indices = torch.zeros((len(labels), max_candidates), dtype=torch.long, device=device)
    candidate_valid = torch.zeros((len(labels), max_candidates), dtype=torch.bool, device=device)
    for label_idx, indices in enumerate(candidate_indices):
        count = int(indices.numel())
        padded_indices[label_idx, :count] = indices
        candidate_valid[label_idx, :count] = True

    contact_masks = torch.stack(
        [item["hand_contact_mask"].reshape(-1) for item in frame_inputs],
        dim=0,
    ).to(device=device, dtype=torch.bool)
    wrist_anchors = torch.stack(
        [
            torch.stack(
                [item["left_wrist_anchor_world"], item["right_wrist_anchor_world"]],
                dim=0,
            )
            for item in frame_inputs
        ],
        dim=0,
    ).to(device=device)
    hand_vertex_indices = torch.stack(
        [assets["left_hand_vertex_ids"], assets["right_hand_vertex_ids"]],
        dim=0,
    ).to(device=device, dtype=torch.long)
    hand_faces = torch.stack(
        [assets["left_hand_faces"], assets["right_hand_faces"]],
        dim=0,
    ).to(device=device, dtype=torch.long)
    spen_joint_indices = torch.stack(
        [assets["left_spen_joint_ids"], assets["right_spen_joint_ids"]],
        dim=0,
    ).to(device=device, dtype=torch.long)
    pose_means = torch.stack(
        [
            _side_pose_mean(assets, "left", device=device, dtype=torch.float32),
            _side_pose_mean(assets, "right", device=device, dtype=torch.float32),
        ],
        dim=0,
    )
    prepared = {
        "contact_masks": contact_masks,
        "wrist_anchors": wrist_anchors,
        "candidate_vertex_indices": padded_indices,
        "candidate_valid": candidate_valid,
        "label_sides": F.one_hot(
            torch.as_tensor(label_sides, dtype=torch.long, device=device),
            num_classes=2,
        ).to(dtype=torch.bool),
        "hand_vertex_indices": hand_vertex_indices,
        "hand_faces": hand_faces,
        "spen_joint_indices": spen_joint_indices,
        "pose_means": pose_means,
    }
    if contact_assignment in {"oriented", "opposed", "opposed_surface", "opposed_mesh", "opposed_mesh_contact_only"}:
        local_indices = torch.zeros_like(padded_indices)
        for label_idx, side_idx in enumerate(label_sides):
            valid = candidate_valid[label_idx]
            matches = padded_indices[label_idx, valid, None] == hand_vertex_indices[side_idx, None, :]
            if not bool((matches.sum(dim=1) == 1).all()):
                raise RuntimeError("Grasp candidates must map uniquely to their hand vertices")
            local_indices[label_idx, valid] = matches.long().argmax(dim=1)
        prepared["candidate_hand_indices"] = local_indices
    if contact_assignment in {"opposed", "opposed_surface", "opposed_mesh", "opposed_mesh_contact_only"}:
        thumb_mask = torch.zeros_like(candidate_valid)
        for label_idx, mask in enumerate(thumb_candidates):
            thumb_mask[label_idx, :mask.numel()] = mask
        prepared["thumb_candidates"] = thumb_mask
    if contact_assignment == "opposed_surface":
        prepared["surface_penetration"] = torch.ones((), dtype=torch.bool, device=device)
    if contact_assignment in {"opposed_mesh", "opposed_mesh_contact_only"}:
        for side in range(2):
            for finger in range(5):
                prepared[f"finger_mesh_{side}_{finger}"] = assets["finger_mesh_indices"][side][finger]
    if contact_assignment == "annealing":
        contact_count = int(grasp_cfg.contact_points_per_label)
        if contact_count <= 0:
            raise RuntimeError(
                "optimization.grasp.contact_points_per_label must be positive, "
                f"got {contact_count}"
            )
        contact_point_indices = torch.empty(
            (len(frame_inputs), len(labels), contact_count),
            dtype=torch.long,
            device=device,
        )
        for label_idx, indices in enumerate(candidate_indices):
            contact_point_indices[:, label_idx] = torch.randint(
                int(indices.numel()),
                (len(frame_inputs), contact_count),
                device=device,
            )
        prepared["contact_point_indices"] = contact_point_indices
        prepared["contact_annealing_steps"] = torch.zeros(
            len(frame_inputs),
            dtype=torch.long,
            device=device,
        )
    return prepared


def _hoifhli_contact_terms(
    *,
    candidate_points: torch.Tensor,
    contact_masks: torch.Tensor,
    contact_point_indices: torch.Tensor,
    contact_point_valid: torch.Tensor,
    object_points: torch.Tensor,
    object_normals: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate the HOI-FHLI distance and force-closure terms for an assignment."""
    batch_size, label_count, _candidate_count, _ = candidate_points.shape
    contact_count = int(contact_point_indices.shape[2])
    contact_points = torch.gather(
        candidate_points,
        2,
        contact_point_indices.unsqueeze(-1).expand(-1, -1, -1, 3),
    ).reshape(batch_size, label_count * contact_count, 3)
    contact_point_mask = (
        contact_masks.unsqueeze(-1) & contact_point_valid
    ).reshape(batch_size, label_count * contact_count)

    nearest = knn_points(
        contact_points.contiguous(),
        object_points.contiguous(),
        K=1,
    )
    nearest_distance = nearest.dists[:, :, 0].clamp_min(1.0e-12).sqrt()
    dis = (nearest_distance * contact_point_mask).sum(dim=1)
    nearest_normals = torch.gather(
        object_normals,
        1,
        nearest.idx[:, :, 0].unsqueeze(-1).expand(-1, -1, 3),
    )

    centered_points = contact_points - object_points.mean(dim=1, keepdim=True)
    transform = torch.tensor(
        [
            [0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ],
        dtype=contact_points.dtype,
        device=contact_points.device,
    )
    point_count = int(contact_points.shape[1])
    identity = torch.eye(
        3,
        dtype=contact_points.dtype,
        device=contact_points.device,
    )
    grasp_map = torch.cat(
        [
            identity.expand(batch_size, point_count, 3, 3).reshape(
                batch_size,
                3 * point_count,
                3,
            ),
            (centered_points @ transform).reshape(
                batch_size,
                3 * point_count,
                3,
            ),
        ],
        dim=2,
    )
    masked_normals = nearest_normals * contact_point_mask.unsqueeze(-1)
    wrench = torch.bmm(
        masked_normals.reshape(batch_size, 1, 3 * point_count),
        grasp_map,
    )
    fc = torch.linalg.vector_norm(wrench, dim=(1, 2)).square()
    return dis, fc


def anneal_hoifhli_contact_point_indices(
    *,
    frame_indices: torch.Tensor,
    batch_inputs: dict[str, torch.Tensor],
    human_geometry: dict[str, torch.Tensor],
    object_surface_points_world: torch.Tensor,
    object_surface_normals_world: torch.Tensor,
    grasp_cfg,
    grasp_loss_cfg,
) -> None:
    """Apply HOI-FHLI's contact-index proposal and Metropolis acceptance step."""
    frame_index = frame_indices.to(
        device=human_geometry["candidate_points"].device,
        dtype=torch.long,
    )
    current = batch_inputs["contact_point_indices"].index_select(0, frame_index)
    contact_masks = batch_inputs["contact_masks"].index_select(0, frame_index)
    active_frames = contact_masks.any(dim=1)
    proposal = current.clone()
    switch_mask = (
        torch.rand(proposal.shape, device=proposal.device)
        < float(grasp_cfg.annealing.switch_possibility)
    ) & contact_masks.unsqueeze(-1)
    candidate_valid = batch_inputs["candidate_valid"]
    for label_idx in range(int(proposal.shape[1])):
        sampled = torch.randint(
            int(candidate_valid[label_idx].sum().item()),
            proposal[:, label_idx].shape,
            device=proposal.device,
        )
        proposal[:, label_idx] = torch.where(
            switch_mask[:, label_idx],
            sampled,
            proposal[:, label_idx],
        )

    candidate_points = human_geometry["candidate_points"]
    object_points = object_surface_points_world.to(
        device=candidate_points.device,
        dtype=candidate_points.dtype,
    )
    object_normals = F.normalize(
        object_surface_normals_world.to(
            device=candidate_points.device,
            dtype=candidate_points.dtype,
        ),
        dim=-1,
        eps=1.0e-12,
    )
    with torch.no_grad():
        current_dis, current_fc = _hoifhli_contact_terms(
            candidate_points=candidate_points,
            contact_masks=contact_masks,
            contact_point_indices=current,
            contact_point_valid=torch.ones_like(current, dtype=torch.bool),
            object_points=object_points,
            object_normals=object_normals,
        )
        proposal_dis, proposal_fc = _hoifhli_contact_terms(
            candidate_points=candidate_points,
            contact_masks=contact_masks,
            contact_point_indices=proposal,
            contact_point_valid=torch.ones_like(proposal, dtype=torch.bool),
            object_points=object_points,
            object_normals=object_normals,
        )
        current_energy = grasp_loss_cfg.dis * current_dis + grasp_loss_cfg.fc * current_fc
        proposal_energy = grasp_loss_cfg.dis * proposal_dis + grasp_loss_cfg.fc * proposal_fc
        steps = batch_inputs["contact_annealing_steps"].index_select(0, frame_index)
        steps = steps + active_frames.to(dtype=steps.dtype)
        temperature = float(grasp_cfg.annealing.starting_temperature) * torch.pow(
            torch.as_tensor(
                float(grasp_cfg.annealing.temperature_decay),
                dtype=current_energy.dtype,
                device=current_energy.device,
            ),
            torch.div(
                steps,
                int(grasp_cfg.annealing.annealing_period),
                rounding_mode="floor",
            ),
        )
        accept = torch.rand(len(frame_index), device=proposal.device) < torch.exp(
            (current_energy - proposal_energy) / temperature
        )
        accepted = torch.where(
            accept.reshape(-1, 1, 1),
            proposal,
            current,
        )
        batch_inputs["contact_point_indices"].index_copy_(0, frame_index, accepted)
        batch_inputs["contact_annealing_steps"].index_copy_(0, frame_index, steps)


def compute_hoifhli_grasp_human_geometry(
    *,
    assets: dict[str, object],
    frame_indices: torch.Tensor,
    batch_inputs: dict[str, torch.Tensor],
    human_vertices_world: torch.Tensor,
    human_joints_world: torch.Tensor,
    left_hand_pose: torch.Tensor,
    right_hand_pose: torch.Tensor,
    prior_wrist_anchor_weight: float,
) -> dict[str, torch.Tensor]:
    """Compute the human geometry shared by all grasp terms."""
    batch_size = int(human_vertices_world.shape[0])
    frame_index = frame_indices.to(
        device=human_vertices_world.device,
        dtype=torch.long,
    )
    candidate_indices = batch_inputs["candidate_vertex_indices"]
    label_count, candidate_count = (
        int(candidate_indices.shape[0]),
        int(candidate_indices.shape[1]),
    )
    candidate_points = human_vertices_world.index_select(
        1,
        candidate_indices.reshape(-1),
    ).reshape(batch_size, label_count, candidate_count, 3)

    hand_indices = batch_inputs["hand_vertex_indices"]
    hand_count = int(hand_indices.shape[1])
    hand_vertices = human_vertices_world.index_select(
        1,
        hand_indices.reshape(-1),
    ).reshape(batch_size, 2, hand_count, 3)
    flat_hand_vertices = hand_vertices.reshape(batch_size * 2, hand_count, 3)
    hand_faces = batch_inputs["hand_faces"].unsqueeze(0).expand(
        batch_size,
        -1,
        -1,
        -1,
    )
    flat_hand_faces = hand_faces.reshape(
        batch_size * 2,
        int(hand_faces.shape[2]),
        3,
    )
    hand_normals = _mesh_vertex_normals_batch(
        flat_hand_vertices,
        flat_hand_faces,
    ).reshape(batch_size, 2, hand_count, 3)
    if "candidate_hand_indices" not in batch_inputs:
        hand_normals = hand_normals.detach()

    poses = torch.stack(
        [left_hand_pose, right_hand_pose],
        dim=1,
    ).reshape(batch_size, 2, -1).to(dtype=torch.float32)
    pose_std = assets["pose_std"].to(
        device=poses.device,
        dtype=poses.dtype,
    ).clamp_min(1.0e-6)
    side_prior = torch.linalg.vector_norm(
        (poses - batch_inputs["pose_means"].unsqueeze(0))
        / pose_std.reshape(1, 1, -1),
        dim=2,
    )
    wrist_indices = torch.tensor(
        [20, 21],
        dtype=torch.long,
        device=human_joints_world.device,
    )
    wrists = human_joints_world.index_select(1, wrist_indices).to(
        dtype=poses.dtype,
    )
    wrist_anchors = batch_inputs["wrist_anchors"].index_select(
        0,
        frame_index,
    ).to(dtype=poses.dtype)
    side_prior = side_prior + prior_wrist_anchor_weight * torch.linalg.vector_norm(
        wrists - wrist_anchors,
        dim=2,
    )

    joint_indices = batch_inputs["spen_joint_indices"]
    joint_indices = torch.where(
        joint_indices < 0,
        joint_indices + int(human_joints_world.shape[1]),
        joint_indices,
    )
    keypoints = human_joints_world.index_select(
        1,
        joint_indices.reshape(-1),
    ).reshape(batch_size, 2, int(joint_indices.shape[1]), 3)
    distances = (
        (keypoints.unsqueeze(3) - keypoints.unsqueeze(2) + 1.0e-13)
        .square()
        .sum(dim=-1)
        .sqrt()
    )
    distances = torch.where(
        distances < 1.0e-6,
        1.0e6 * torch.ones_like(distances),
        distances,
    )
    side_spen = -torch.where(
        distances < 0.018,
        distances,
        torch.zeros_like(distances),
    ).sum(dim=(2, 3))
    geometry = {
        "candidate_points": candidate_points,
        "hand_vertices": hand_vertices,
        "hand_normals": hand_normals,
        "side_prior": side_prior,
        "side_spen": side_spen,
    }
    if "candidate_hand_indices" in batch_inputs:
        sides = batch_inputs["label_sides"].long().argmax(dim=1)
        normals_by_label = hand_normals.index_select(1, sides)
        local_indices = batch_inputs["candidate_hand_indices"]
        geometry["candidate_normals"] = torch.gather(
            normals_by_label, 2, local_indices[None, :, :, None].expand(batch_size, -1, -1, 3)
        )
    return geometry


def select_hoifhli_grasp_human_geometry(
    geometry: dict[str, torch.Tensor],
    frame_indices: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Select a frame batch from cached grasp human geometry."""
    selected = {
        "candidate_points": geometry["candidate_points"].index_select(0, frame_indices),
        "hand_vertices": geometry["hand_vertices"].index_select(0, frame_indices),
        "hand_normals": geometry["hand_normals"].index_select(0, frame_indices),
        "side_prior": geometry["side_prior"].index_select(0, frame_indices),
        "side_spen": geometry["side_spen"].index_select(0, frame_indices),
    }
    if "candidate_normals" in geometry:
        selected["candidate_normals"] = geometry["candidate_normals"].index_select(0, frame_indices)
    return selected


def compute_hoifhli_grasp_energy_batch(
    *,
    frame_indices: torch.Tensor,
    batch_inputs: dict[str, torch.Tensor],
    human_geometry: dict[str, torch.Tensor],
    object_surface_points_world: torch.Tensor,
    object_surface_normals_world: torch.Tensor,
    contact_points_per_label: int,
) -> dict[str, torch.Tensor]:
    """Evaluate grasp terms from human geometry and object surface samples."""
    if contact_points_per_label <= 0:
        raise RuntimeError(
            "optimization.grasp.contact_points_per_label must be positive, "
            f"got {contact_points_per_label}"
        )

    candidate_points = human_geometry["candidate_points"]
    batch_size, label_count, candidate_count = (
        int(candidate_points.shape[0]),
        int(candidate_points.shape[1]),
        int(candidate_points.shape[2]),
    )
    frame_index = frame_indices.to(
        device=candidate_points.device,
        dtype=torch.long,
    )
    contact_masks = batch_inputs["contact_masks"].index_select(0, frame_index)
    object_points = object_surface_points_world.to(
        device=candidate_points.device,
        dtype=candidate_points.dtype,
    )
    object_normals = F.normalize(
        object_surface_normals_world.to(
            device=candidate_points.device,
            dtype=candidate_points.dtype,
        ),
        dim=-1,
        eps=1.0e-12,
    )

    if "contact_point_indices" in batch_inputs:
        selected_indices = batch_inputs["contact_point_indices"].index_select(
            0,
            frame_index,
        )
        selected_valid = torch.ones_like(selected_indices, dtype=torch.bool)
    else:
        with torch.no_grad():
            candidate_nearest = knn_points(
                candidate_points.reshape(batch_size, -1, 3).contiguous(),
                object_points.contiguous(),
                K=1,
            )
            candidate_distances = candidate_nearest.dists[:, :, 0].reshape(batch_size, label_count, candidate_count)
            if "candidate_normals" in human_geometry:
                nearest_index = candidate_nearest.idx[:, :, 0]
                target_normals = torch.gather(object_normals, 1, nearest_index[..., None].expand(-1, -1, 3))
                target_points = torch.gather(object_points, 1, nearest_index[..., None].expand(-1, -1, 3))
                normal_dot = (human_geometry["candidate_normals"].reshape(batch_size, -1, 3) * target_normals).sum(dim=-1)
                signed = ((candidate_points.reshape(batch_size, -1, 3) - target_points) * target_normals).sum(dim=-1)
                rank = candidate_distances.sqrt().reshape(batch_size, -1)
                rank = rank + 0.01 * F.relu(normal_dot + 0.25) + 2.0 * F.relu(0.001 - signed)
                candidate_distances = rank.reshape(batch_size, label_count, candidate_count)
            candidate_valid = batch_inputs["candidate_valid"].unsqueeze(0).expand(
                batch_size,
                -1,
                -1,
            )
            candidate_distances = candidate_distances.masked_fill(
                ~candidate_valid,
                float("inf"),
            )
            selected_count = min(contact_points_per_label, candidate_count)
            selected_indices = torch.topk(
                candidate_distances,
                k=selected_count,
                dim=2,
                largest=False,
            ).indices
            selected_valid = torch.gather(candidate_valid, 2, selected_indices)
    dis, fc = _hoifhli_contact_terms(
        candidate_points=candidate_points,
        contact_masks=contact_masks,
        contact_point_indices=selected_indices,
        contact_point_valid=selected_valid,
        object_points=object_points,
        object_normals=object_normals,
    )
    if "candidate_normals" in human_geometry:
        count = int(selected_indices.shape[2])
        chosen_points = torch.gather(candidate_points, 2, selected_indices[..., None].expand(-1, -1, -1, 3)).reshape(batch_size, -1, 3)
        chosen_normals = torch.gather(human_geometry["candidate_normals"], 2, selected_indices[..., None].expand(-1, -1, -1, 3)).reshape(batch_size, -1, 3)
        nearest = knn_points(chosen_points.contiguous(), object_points.contiguous(), K=1)
        nearest_index = nearest.idx[:, :, 0]
        target_points = torch.gather(object_points, 1, nearest_index[..., None].expand(-1, -1, 3))
        target_normals = torch.gather(object_normals, 1, nearest_index[..., None].expand(-1, -1, 3))
        signed = ((chosen_points - target_points) * target_normals).sum(dim=-1)
        normal_dot = (chosen_normals * target_normals).sum(dim=-1)
        valid = (contact_masks.unsqueeze(-1) & selected_valid).reshape(batch_size, label_count * count)
        dis = dis + ((0.01 * F.relu(normal_dot + 0.25) + 2.0 * F.relu(0.001 - signed)) * valid).sum(dim=1)

    if "thumb_candidates" in batch_inputs:
        for label in range(label_count):
            thumb_mask = batch_inputs["thumb_candidates"][label]
            other_mask = batch_inputs["candidate_valid"][label] & ~thumb_mask
            if not bool(thumb_mask.any() and other_mask.any()):
                continue
            points = candidate_points[:, label]
            normals = human_geometry["candidate_normals"][:, label]
            with torch.no_grad():
                nearest = knn_points(points.contiguous(), object_points.contiguous(), K=1)
                anchor_candidate = nearest.dists[:, :, 0].masked_fill(~thumb_mask, float("inf")).argmin(dim=1)
                anchor_index = nearest.idx[:, :, 0].gather(1, anchor_candidate[:, None])[:, 0]
                batch = torch.arange(batch_size, device=points.device)
                anchor = object_points[batch, anchor_index]
                anchor_normal = object_normals[batch, anchor_index]
                delta = object_points - anchor[:, None]
                separation = torch.linalg.vector_norm(delta, dim=-1)
                direction = delta / separation.clamp_min(1.0e-8)[..., None]
                opposed = ((object_normals * anchor_normal[:, None]).sum(dim=-1) < -0.5)
                opposed &= ((direction * anchor_normal[:, None]).sum(dim=-1) < -0.5)
                opposed &= ((direction * object_normals).sum(dim=-1) > 0.5)
                opposed &= (separation > 0.005) & (separation < 0.08)
                distances = torch.cdist(object_points, points)
                distances = distances.masked_fill(~other_mask[None, None], float("inf"))
                closest, other_candidate = distances.min(dim=2)
                target_index = closest.masked_fill(~opposed, float("inf")).argmin(dim=1)
                other_candidate = other_candidate[batch, target_index]
                pair_valid = opposed.any(dim=1) & contact_masks[:, label]
            for human_index, object_index in ((anchor_candidate, anchor_index), (other_candidate, target_index)):
                point = points[batch, human_index]
                normal = normals[batch, human_index]
                target = object_points[batch, object_index]
                target_normal = object_normals[batch, object_index]
                distance = torch.linalg.vector_norm(point - target, dim=-1)
                normal_error = F.relu((normal * target_normal).sum(dim=-1) + 0.25)
                dis = dis + (distance + 0.01 * normal_error) * pair_valid

    side_masks = (
        contact_masks.to(dtype=torch.float32)
        @ batch_inputs["label_sides"].to(dtype=torch.float32)
    ) > 0.0
    hand_vertices = human_geometry["hand_vertices"]
    hand_normals = human_geometry["hand_normals"]
    hand_count = int(hand_vertices.shape[2])
    flat_hand_vertices = hand_vertices.reshape(batch_size * 2, hand_count, 3)
    flat_hand_normals = hand_normals.reshape(batch_size * 2, hand_count, 3)
    flat_object_points = object_points.unsqueeze(1).expand(
        -1,
        2,
        -1,
        -1,
    ).reshape(batch_size * 2, int(object_points.shape[1]), 3)
    nearest = knn_points(
        flat_object_points.contiguous(),
        flat_hand_vertices.contiguous(),
        K=1,
    )
    nearest_indices = nearest.idx[:, :, 0]
    nearest_hand = torch.gather(
        flat_hand_vertices,
        1,
        nearest_indices.unsqueeze(-1).expand(-1, -1, 3),
    )
    nearest_hand_normals = torch.gather(
        flat_hand_normals,
        1,
        nearest_indices.unsqueeze(-1).expand(-1, -1, 3),
    )
    signed = -(
        (flat_object_points - nearest_hand) * nearest_hand_normals
    ).sum(dim=-1)
    side_pen = torch.where(
        signed > 0.0,
        signed,
        torch.zeros_like(signed),
    ).sum(dim=1).reshape(batch_size, 2)
    pen = (side_pen * side_masks).sum(dim=1)
    if "surface_penetration" in batch_inputs:
        nearest = knn_points(flat_hand_vertices.contiguous(), flat_object_points.contiguous(), K=1)
        indices = nearest.idx[:, :, 0]
        surface = torch.gather(flat_object_points, 1, indices[..., None].expand(-1, -1, 3))
        flat_object_normals = object_normals.unsqueeze(1).expand(-1, 2, -1, -1).reshape_as(flat_object_points)
        normals = torch.gather(flat_object_normals, 1, indices[..., None].expand(-1, -1, 3))
        signed = ((flat_hand_vertices - surface) * normals).sum(dim=-1)
        near = nearest.dists[:, :, 0] < 0.02 ** 2
        surface_pen = (F.relu(-signed) * near).sum(dim=1).reshape(batch_size, 2)
        pen = pen + (surface_pen * side_masks).sum(dim=1)
    prior = (human_geometry["side_prior"] * side_masks).sum(dim=1)
    spen = (human_geometry["side_spen"] * side_masks).sum(dim=1)
    if "finger_mesh_0_0" in batch_inputs:
        for side in range(2):
            vertices = hand_vertices[:, side]
            normals = hand_normals[:, side].detach()
            groups = [batch_inputs[f"finger_mesh_{side}_{finger}"] for finger in range(5)]
            for first in range(5):
                for second in range(first + 1, 5):
                    for source_ids, target_ids in ((groups[first], groups[second]), (groups[second], groups[first])):
                        source = vertices.index_select(1, source_ids)
                        target = vertices.index_select(1, target_ids)
                        target_normals = normals.index_select(1, target_ids)
                        nearest = knn_points(source.contiguous(), target.contiguous(), K=1)
                        indices = nearest.idx[:, :, 0]
                        closest = torch.gather(target, 1, indices[..., None].expand(-1, -1, 3))
                        closest_normals = torch.gather(target_normals, 1, indices[..., None].expand(-1, -1, 3))
                        signed = ((source - closest) * closest_normals).sum(dim=-1)
                        near = nearest.dists[:, :, 0] < 0.01 ** 2
                        spen = spen + (F.relu(-signed) * near).sum(dim=1) * side_masks[:, side]
    return {"dis": dis, "fc": fc, "pen": pen, "prior": prior, "spen": spen}
