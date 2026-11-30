"""Object asset loading for reconstruction optimization."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re

import numpy as np
import torch

# EGL must be selected before importing the renderer on headless training machines.
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

from pipeline.object_assets import load_visual_asset
from pipeline.reconstruction.optimization.solver.state import make_object_state
from pipeline.reconstruction.preprocess.object_init.io import load_object_init_result
from pipeline.renderers.articulated import ArticulatedRenderer
from pipeline.utils.articulation_utils import build_joint_infos
from pipeline.utils.geom_utils import camera_pose_to_world_pose
from pipeline.utils.rotation import rotation_matrix_to_axis_angle


_PROJECT_ROOT = Path(__file__).resolve().parents[4]


def load_active_joint_result(
    *,
    video_dir: Path,
    device: torch.device,
    use_active_joints: bool,
    object_ctx: dict,
) -> dict[str, object] | None:
    """Load the preprocess active-joint result used by object optimization."""
    if not use_active_joints:
        return None

    path = Path(video_dir).resolve() / "active_joints" / "result.json"
    result = json.loads(path.read_text(encoding="utf-8"))
    ordered = {}
    active_link_ids = []
    for joint_type in ("hinge", "slider"):
        entries = result[f"{joint_type}_joints"]
        selected = {item["joint_name"]: item for item in entries}
        infos = [info for info in object_ctx["joint_infos"] if info["joint_type"] == joint_type]
        asset_names = {info["joint_name"] for info in infos}
        active_names = {item["joint_name"] for item in entries if item["active"]}
        if len(selected) != len(entries) or not asset_names.issubset(selected) or not active_names.issubset(asset_names):
            raise RuntimeError(f"Active-joint selection does not match asset {joint_type} joints: {path}")
        ordered[joint_type] = []
        for index, info in enumerate(infos):
            item = dict(selected[info["joint_name"]])
            if item["link_name"] != info["link_name"]:
                raise RuntimeError(f"Active-joint link does not match asset for {info['joint_name']}: {path}")
            item["index"] = index
            item["link_id"] = object_ctx["tensor_asset"].link_names.index(info["link_name"])
            ordered[joint_type].append(item)
            if item["active"]:
                active_link_ids.append(item["link_id"])
    return {
        "result": str(path),
        "hinge": torch.as_tensor([item["active"] for item in ordered["hinge"]], dtype=torch.bool, device=device),
        "slider": torch.as_tensor([item["active"] for item in ordered["slider"]], dtype=torch.bool, device=device),
        "active_link_ids": active_link_ids,
        "hinge_joints": ordered["hinge"],
        "slider_joints": ordered["slider"],
    }


def _axis_name_to_vector(axis_name: object) -> np.ndarray:
    text = str(axis_name).strip().upper()
    if not text:
        raise RuntimeError("Canonical object axis must be configured explicitly")
    sign = -1.0 if text.startswith("-") else 1.0
    axis = text[1:] if text[:1] in {"+", "-"} else text
    if axis == "X":
        return np.asarray([sign, 0.0, 0.0], dtype=np.float32)
    if axis == "Y":
        return np.asarray([0.0, sign, 0.0], dtype=np.float32)
    if axis == "Z":
        return np.asarray([0.0, 0.0, sign], dtype=np.float32)
    raise RuntimeError(f"Canonical object axis must be one of +/-X, +/-Y, or +/-Z, got {axis_name!r}")


def load_object_renderer(
    *,
    object_source_uri: str | Path,
    device: torch.device,
) -> ArticulatedRenderer:
    """Load the object asset and return an articulated renderer bound to that asset."""
    renderer = ArticulatedRenderer(device=device)
    renderer.set_asset(load_visual_asset(object_source_uri))
    return renderer


def load_object_axes(renderer: ArticulatedRenderer) -> tuple[np.ndarray, np.ndarray]:
    """Return canonical object front/up axes used by the human-facing loss."""
    metadata = renderer.asset.metadata
    front = _axis_name_to_vector(metadata["canonical_front_axis"])
    up = _axis_name_to_vector(metadata["canonical_up_axis"])
    if abs(float(np.dot(front, up))) > 1.0e-6:
        raise RuntimeError("Canonical object front/up axes must be perpendicular")
    return front, up


def _object_init_joint_values(
    result: dict,
    joint_infos: list[dict],
    *,
    num_frames: int,
) -> tuple[np.ndarray, np.ndarray]:
    hinge = np.asarray(result["hinge"], dtype=np.float32).reshape(-1)
    slider = np.asarray(result["slider"], dtype=np.float32).reshape(-1)
    expected_hinge = sum(str(info["joint_type"]) == "hinge" for info in joint_infos)
    expected_slider = sum(str(info["joint_type"]) == "slider" for info in joint_infos)
    if hinge.shape != (expected_hinge,) or slider.shape != (expected_slider,):
        raise RuntimeError(
            "object_init articulation does not match the current asset; "
            f"hinge={hinge.shape}/{expected_hinge}, slider={slider.shape}/{expected_slider}; "
            "rerun object init"
        )
    if "pose_trajectory" not in result:
        return hinge, slider
    trajectory = result["pose_trajectory"]

    hinge_track = np.asarray(trajectory["hinge"], dtype=np.float32)
    slider_track = np.asarray(trajectory["slider"], dtype=np.float32)
    expected_hinge_track = (int(num_frames), expected_hinge)
    expected_slider_track = (int(num_frames), expected_slider)
    if hinge_track.shape != expected_hinge_track or slider_track.shape != expected_slider_track:
        raise RuntimeError(
            "object-init articulation trajectory does not match this sequence/asset; "
            f"hinge={hinge_track.shape}/{expected_hinge_track}, "
            f"slider={slider_track.shape}/{expected_slider_track}"
        )
    return hinge_track, slider_track


def load_object_inputs(paths: dict, sequence: dict) -> dict:
    """Load the object asset and decode the persisted object-init result for optimization."""
    renderer = load_object_renderer(
        object_source_uri=paths["object_source_uri"],
        device=paths["device"],
    )
    object_front_dir, object_up_dir = load_object_axes(renderer)
    renderer_joint_infos, renderer_joint_limits = build_joint_infos(renderer, paths["device"])
    tensor_asset = renderer.asset.tensorize(
        device=paths["device"],
        dtype=torch.float32,
        include_materials=False,
    )
    by_link = {
        info["link_name"]: (info, limit)
        for info, limit in zip(renderer_joint_infos, renderer_joint_limits)
    }
    if len(by_link) != len(renderer_joint_infos):
        raise RuntimeError("Object asset has multiple movable joints on the same link")
    ordered_links = [
        tensor_asset.link_names[int(link_id)]
        for link_id in torch.cat((tensor_asset.hinge_link_ids, tensor_asset.slider_link_ids)).tolist()
    ]
    if set(ordered_links) != set(by_link) or len(ordered_links) != len(by_link):
        raise RuntimeError("Object renderer and tensor asset disagree on movable joints")
    joint_infos = [by_link[link][0] for link in ordered_links]
    joint_limits = [by_link[link][1] for link in ordered_links]

    result = load_object_init_result(paths["video_dir"])
    expected_type = str(paths["object_source_type"])
    expected_uri = str(Path(paths["object_source_uri"]).expanduser().resolve())
    if result["object_source"]["type"] != expected_type or result["object_source"]["uri"] != expected_uri:
        raise RuntimeError("object_init result does not match the current object source; rerun object init")

    num_frames = int(sequence["num_frames"])
    if "pose_trajectory" not in result:
        pose_cam = np.asarray(result["pose_cam"], dtype=np.float32).reshape(4, 4)
        pose_world = camera_pose_to_world_pose(
            pose_cam[None],
            np.asarray(sequence["camera"]["T_c2w"], dtype=np.float32).reshape(4, 4),
        )[0].astype(np.float32)
    else:
        trajectory = result["pose_trajectory"]
        poses_cam = np.asarray(trajectory["poses_cam"], dtype=np.float32)
        if poses_cam.shape != (num_frames, 4, 4):
            raise RuntimeError(
                "object-init pose trajectory does not match this sequence: "
                f"poses={poses_cam.shape}, expected={(num_frames, 4, 4)}"
            )
        pose_world = camera_pose_to_world_pose(
            poses_cam,
            np.asarray(sequence["camera"]["T_c2w"], dtype=np.float32).reshape(4, 4),
        ).astype(np.float32)
    scale_xyz = np.asarray(result["scale_xyz"], dtype=np.float32).reshape(3)
    hinge, slider = _object_init_joint_values(result, renderer_joint_infos, num_frames=num_frames)
    renderer_hinges = [info["link_name"] for info in renderer_joint_infos if info["joint_type"] == "hinge"]
    renderer_sliders = [info["link_name"] for info in renderer_joint_infos if info["joint_type"] == "slider"]
    tensor_hinges = [tensor_asset.link_names[int(link_id)] for link_id in tensor_asset.hinge_link_ids.tolist()]
    tensor_sliders = [tensor_asset.link_names[int(link_id)] for link_id in tensor_asset.slider_link_ids.tolist()]
    hinge = hinge[..., [renderer_hinges.index(link) for link in tensor_hinges]]
    slider = slider[..., [renderer_sliders.index(link) for link in tensor_sliders]]
    support_vertex_indices = np.asarray(result["support"]["vertex_indices"], dtype=np.int64).reshape(-1)
    if support_vertex_indices.shape[0] < 3:
        raise RuntimeError(
            "object_init support.vertex_indices must contain at least 3 vertices, "
            f"got {support_vertex_indices.shape[0]}"
        )

    if pose_world.ndim == 3:
        rotation = np.asarray(
            [rotation_matrix_to_axis_angle(pose[:3, :3]) for pose in pose_world],
            dtype=np.float32,
        )
        translation = pose_world[:, :3, 3]
    else:
        rotation = rotation_matrix_to_axis_angle(pose_world[:3, :3])
        translation = pose_world[:3, 3]
    initial_state = make_object_state(
        rotation=rotation,
        translation=translation,
        hinge=hinge,
        slider=slider,
        scale=scale_xyz,
        device=paths["device"],
    )
    print(
        "[Optimization] Canonical mesh: "
        f"{tensor_asset.rest_vertices.shape[0]} verts, {len(joint_infos)} joints"
    )
    return {
        "renderer": renderer,
        "tensor_asset": tensor_asset,
        "initial_state": initial_state,
        "support_vertex_indices": support_vertex_indices,
        "object_front_dir": np.asarray(object_front_dir, dtype=np.float32),
        "object_up_dir": np.asarray(object_up_dir, dtype=np.float32),
        "joint_infos": joint_infos,
        "joint_limits": joint_limits,
    }


def _slug(text: object) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(text).strip()).strip("_")



def _contact_vertex_indices_to_tensor(
    vertex_indices: np.ndarray,
    *,
    source_label: str,
    tensor_asset,
    device: torch.device,
) -> torch.Tensor:
    if vertex_indices.size == 0:
        raise RuntimeError(f"Empty contact vertex set in {source_label}")
    if not np.issubdtype(vertex_indices.dtype, np.integer):
        raise RuntimeError(f"contact vertex_indices must be integer typed in {source_label}")

    vertex_indices = np.unique(vertex_indices.reshape(-1).astype(np.int64, copy=False))
    num_rest_vertices = int(tensor_asset.rest_vertices.shape[0])
    min_index = int(vertex_indices.min())
    max_index = int(vertex_indices.max())
    if min_index < 0 or max_index >= num_rest_vertices:
        raise RuntimeError(
            f"Contact vertex indices in {source_label} are out of range for this asset: "
            f"min={min_index}, max={max_index}, num_vertices={num_rest_vertices}"
        )
    return torch.as_tensor(vertex_indices, dtype=torch.long, device=device)


def _load_contact_vertex_indices(contact_vertices_path: Path, tensor_asset, device: torch.device) -> torch.Tensor:
    with np.load(contact_vertices_path, allow_pickle=False) as data:
        vertex_indices = np.asarray(data["vertex_indices"])
    return _contact_vertex_indices_to_tensor(
        vertex_indices,
        source_label=str(contact_vertices_path),
        tensor_asset=tensor_asset,
        device=device,
    )


def load_contact_vertex_indices(
    *,
    contact_vertices_path: Path,
    tensor_asset,
) -> torch.Tensor:
    """Load the immutable contact vertices for one dataset asset."""
    return _load_contact_vertex_indices(
        contact_vertices_path,
        tensor_asset,
        tensor_asset.rest_vertices.device,
    )


def build_contact_surface_sampler(
    *,
    contact_vertices_path: Path,
    tensor_asset,
    contact_cfg,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build fixed barycentric samples on the object contact submesh."""
    device = tensor_asset.rest_vertices.device
    sample_count = int(contact_cfg["object_surface_sample_count"])
    sample_seed = int(contact_cfg["object_surface_sample_seed"])

    contact_object_indices = _load_contact_vertex_indices(contact_vertices_path, tensor_asset, device)
    faces = tensor_asset.faces.to(device=device, dtype=torch.long)
    num_vertices = int(tensor_asset.rest_vertices.shape[0])
    contact_mask = torch.zeros((num_vertices,), dtype=torch.bool, device=device)
    contact_mask.index_fill_(0, contact_object_indices, True)
    face_mask = contact_mask.index_select(0, faces.reshape(-1)).reshape(-1, 3).all(dim=1)
    contact_faces = faces.index_select(0, torch.nonzero(face_mask, as_tuple=False).reshape(-1))
    if int(contact_faces.numel()) == 0:
        raise RuntimeError(
            f"No complete contact submesh faces found from contact vertices: {contact_vertices_path}"
        )

    rest_vertices = tensor_asset.rest_vertices.to(device=device, dtype=torch.float32)
    tri = rest_vertices.index_select(0, contact_faces.reshape(-1)).reshape(-1, 3, 3)
    areas = 0.5 * torch.linalg.norm(
        torch.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], dim=1),
        dim=1,
    )
    valid = areas > 1e-12
    if not bool(valid.any().item()):
        raise RuntimeError(f"Contact submesh faces have zero area: {contact_vertices_path}")
    contact_faces = contact_faces.index_select(0, torch.nonzero(valid, as_tuple=False).reshape(-1))
    areas = areas[valid]

    probs = (areas / areas.sum()).detach().cpu().numpy()
    rng = np.random.default_rng(sample_seed)
    sampled_rows = rng.choice(
        np.arange(int(contact_faces.shape[0])),
        size=sample_count,
        replace=True,
        p=probs,
    )
    sampled_face_vidx = contact_faces.detach().cpu().numpy()[sampled_rows].astype(np.int64, copy=False)
    u = rng.random(sample_count, dtype=np.float32)
    v = rng.random(sample_count, dtype=np.float32)
    sqrt_u = np.sqrt(u, dtype=np.float32)
    bary = np.stack(
        [1.0 - sqrt_u, sqrt_u * (1.0 - v), sqrt_u * v],
        axis=1,
    ).astype(np.float32, copy=False)

    return (
        torch.as_tensor(sampled_face_vidx, dtype=torch.long, device=device),
        torch.as_tensor(bary, dtype=torch.float32, device=device),
    )
