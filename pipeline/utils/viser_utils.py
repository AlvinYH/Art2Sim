"""Interactive Viser visualization for exported reconstruction ``result.pt`` files."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re

import cv2
import numpy as np
import torch

from pipeline.object_assets.articulated_types import ArticulatedAsset
from pipeline.utils.articulation_utils import (
    compose_articulated_mesh_data,
    compute_articulated_link_transforms,
)
from pipeline.utils.io import list_frame_paths
from pipeline.utils.viser_timeline import (
    CameraTrack,
    MeshStyle,
    MeshTrack,
    TimelineGroup,
    TimelineScene,
    TransformTrack,
    ViserTimelineViewer,
)


HUMAN_COLOR = (190, 220, 246)
PHYSICS_HUMANOID_COLOR = (70, 155, 215)
TARGET_HAND_COLOR = (84, 160, 137)
OBJECT_COLOR = (229, 180, 123)
CONTACT_REGION_COLOR = (205, 99, 91)
PHYSICS_INACTIVE_OBJECT_COLOR = (230, 190, 144)
PHYSICS_ACTIVE_OBJECT_COLOR = (220, 160, 99)
HUMAN_OPACITY = None
TARGET_HAND_OPACITY = 0.88
OBJECT_OPACITY = 0.92
_PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _as_numpy(value: object, *, dtype: np.dtype = np.float32) -> np.ndarray:
    if torch.is_tensor(value):
        return value.detach().cpu().numpy().astype(dtype, copy=False)
    return np.asarray(value, dtype=dtype)


def link_sort_key(link_name: str) -> tuple[int, str]:
    """Sort numbered articulated-link names in their natural order."""

    token = str(link_name).split("_")[-1]
    return (int(token), str(link_name)) if token.isdigit() else (10**9, str(link_name))


def safe_scene_component(value: str) -> str:
    token = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("_")
    return token or "unnamed"


def normalize_object_scale(value: object) -> np.ndarray:
    """Return a scalar or XYZ object scale as a three-vector."""

    scale = _as_numpy(value).reshape(-1)
    if scale.size == 1:
        return np.repeat(scale, 3).astype(np.float32)
    if scale.size == 3:
        return scale.astype(np.float32, copy=False)
    raise RuntimeError(f"object.scale must contain one or three values, got shape {scale.shape}")


@dataclass(frozen=True)
class ViewerLinkMesh:
    """One link-local mesh uploaded once to the Viser client."""

    link_name: str
    scene_name: str
    vertices: np.ndarray
    faces: np.ndarray
    color: tuple[int, int, int]
    uvs: np.ndarray | None = None
    texture_image: np.ndarray | None = None


@dataclass(frozen=True)
class HoiResultViewerState:
    """Visualization-ready 4D HOI sequence decoded from an exported result."""

    result_path: Path
    stage_name: str
    source_fps: float
    human_vertices_world: np.ndarray
    human_faces: np.ndarray
    left_hand_vertices_world: np.ndarray
    left_hand_faces: np.ndarray
    right_hand_vertices_world: np.ndarray
    right_hand_faces: np.ndarray
    target_hand_labels: np.ndarray
    object_link_meshes: tuple[ViewerLinkMesh, ...]
    object_link_transforms_world: dict[str, np.ndarray]
    object_joint_values: np.ndarray
    object_joint_labels: tuple[str, ...]
    camera_K: np.ndarray
    camera_T_c2w: np.ndarray
    camera_width: int
    camera_height: int
    ground_z: float
    frame_paths: tuple[Path, ...]

    @property
    def num_frames(self) -> int:
        return int(self.human_vertices_world.shape[0])

    def load_rgb_frame(self, frame_index: int) -> np.ndarray | None:
        """Load one source RGB frame on demand for the camera-frustum preview."""

        if not self.frame_paths:
            return None
        path = self.frame_paths[int(frame_index)]
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"Failed to read source frame: {path}")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def scene_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """Return conservative world-space bounds over the complete sequence."""

        bounds_min = self.human_vertices_world.reshape(-1, 3).min(axis=0)
        bounds_max = self.human_vertices_world.reshape(-1, 3).max(axis=0)
        for vertices in (self.left_hand_vertices_world, self.right_hand_vertices_world):
            bounds_min = np.minimum(bounds_min, vertices.reshape(-1, 3).min(axis=0))
            bounds_max = np.maximum(bounds_max, vertices.reshape(-1, 3).max(axis=0))
        for mesh in self.object_link_meshes:
            vertices = mesh.vertices
            local_min = vertices.min(axis=0)
            local_max = vertices.max(axis=0)
            corners = np.asarray(
                [
                    [x, y, z]
                    for x in (local_min[0], local_max[0])
                    for y in (local_min[1], local_max[1])
                    for z in (local_min[2], local_max[2])
                ],
                dtype=np.float32,
            )
            transforms = self.object_link_transforms_world[mesh.link_name]
            world_corners = (
                np.einsum("tij,cj->tci", transforms[:, :3, :3], corners)
                + transforms[:, None, :3, 3]
            )
            bounds_min = np.minimum(bounds_min, world_corners.reshape(-1, 3).min(axis=0))
            bounds_max = np.maximum(bounds_max, world_corners.reshape(-1, 3).max(axis=0))
        return bounds_min.astype(np.float32), bounds_max.astype(np.float32)


def load_object_contact_vertex_indices(path: Path) -> np.ndarray:
    """Read an optional contact-region mesh annotation."""
    with np.load(path, allow_pickle=False) as payload:
        if "vertex_indices" not in payload:
            raise RuntimeError(f"Contact-region file has no vertex_indices: {path}")
        vertex_indices = np.asarray(payload["vertex_indices"])
    if not np.issubdtype(vertex_indices.dtype, np.integer):
        raise RuntimeError(f"Contact-region vertex indices must be integers: {path}")
    return np.unique(vertex_indices.reshape(-1).astype(np.int64, copy=False))


def _append_face_partition(
    *,
    output_vertices: list[np.ndarray],
    output_faces: list[np.ndarray],
    vertices: np.ndarray,
    faces: np.ndarray,
) -> None:
    """Append a compact face subset to an aggregate link-local mesh."""

    if faces.shape[0] == 0:
        return
    used_vertex_ids = np.unique(faces)
    remap = np.full(vertices.shape[0], -1, dtype=np.int64)
    remap[used_vertex_ids] = np.arange(used_vertex_ids.shape[0], dtype=np.int64)
    vertex_offset = sum(part.shape[0] for part in output_vertices)
    output_vertices.append(vertices[used_vertex_ids])
    output_faces.append(remap[faces] + vertex_offset)


def build_viewer_link_meshes(
    asset: ArticulatedAsset,
    scale: np.ndarray,
    *,
    contact_vertex_indices: np.ndarray | None = None,
    mesh_frame: str = "link_local",
) -> tuple[ViewerLinkMesh, ...]:
    """Build complete visual-material link meshes for the Viser client.

    ``mesh_frame="link_local"`` scales the native link-local vertices in the link
    frame.  That is only exact when ``scale`` commutes with each link's rest
    rotation (isotropic scale, or axis-aligned links), because a diagonal scale
    does not commute with a rotation.

    ``mesh_frame="root_rest"`` reuses :func:`compose_articulated_mesh_data`, so
    the uploaded mesh is the object's rest pose expressed in the *scaled* object
    root.  The per-frame FK map then reduces to a rigid motion (see
    :func:`build_link_transform_sequences`), which is exactly what a Viser scene
    node can represent.
    """

    if mesh_frame not in {"link_local", "root_rest"}:
        raise ValueError(f"Unsupported mesh frame: {mesh_frame!r}")
    composed_vertices: list[np.ndarray] | None = None
    if mesh_frame == "root_rest":
        composed = compose_articulated_mesh_data(
            asset,
            joint_states={},
            scale=scale,
            device=torch.device("cpu"),
        )
        if len(composed) != len(asset.primitives):
            raise RuntimeError(
                "compose_articulated_mesh_data must return one entry per primitive, "
                f"got {len(composed)} for {len(asset.primitives)}"
            )
        composed_vertices = [
            _as_numpy(entry["vertices"], dtype=np.float32) for entry in composed
        ]

    total_vertices = sum(int(primitive.vertices.shape[0]) for primitive in asset.primitives)
    contact_mask = np.zeros(total_vertices, dtype=np.bool_)
    if contact_vertex_indices is not None:
        contact_vertex_indices = np.asarray(contact_vertex_indices, dtype=np.int64).reshape(-1)
        if contact_vertex_indices.size:
            min_index = int(contact_vertex_indices.min())
            max_index = int(contact_vertex_indices.max())
            if min_index < 0 or max_index >= total_vertices:
                raise RuntimeError(
                    "Contact-region vertex indices are outside the object mesh: "
                    f"min={min_index}, max={max_index}, vertices={total_vertices}"
                )
            contact_mask[contact_vertex_indices] = True

    visual_meshes_by_link: dict[str, list[ViewerLinkMesh]] = {}
    contact_partitions_by_link: dict[str, tuple[list[np.ndarray], list[np.ndarray]]] = {}
    global_vertex_offset = 0
    for primitive_index, primitive in enumerate(asset.primitives):
        link_name = str(primitive.link_name)
        if link_name not in visual_meshes_by_link:
            visual_meshes_by_link[link_name] = []
            contact_partitions_by_link[link_name] = ([], [])
        vertices = (
            np.asarray(primitive.vertices, dtype=np.float32) * scale[None, :]
            if composed_vertices is None
            else composed_vertices[primitive_index]
        )
        faces = np.asarray(primitive.faces, dtype=np.int64)
        base_color = np.asarray(primitive.material.base_color[:3], dtype=np.float32)
        if float(base_color.max()) <= 1.0:
            base_color = base_color * 255.0
        color = tuple(int(value) for value in np.rint(np.clip(base_color, 0.0, 255.0)))
        texture_image = primitive.material.texture_image
        viewer_uvs = None
        if texture_image is not None:
            texture_array = np.asarray(texture_image)
            if np.issubdtype(texture_array.dtype, np.floating):
                if float(texture_array.max()) <= 1.0:
                    texture_array = texture_array * 255.0
                texture_array = np.rint(texture_array)
            texture_image = np.ascontiguousarray(
                np.clip(texture_array, 0, 255),
                dtype=np.uint8,
            )
            # Visual assets use top-left UVs. Trimesh expects bottom-left UVs
            # and flips V back when the Viser mesh is exported as glTF.
            viewer_uvs = np.array(primitive.uvs, dtype=np.float32, order="C", copy=True)
            viewer_uvs[:, 1] = 1.0 - viewer_uvs[:, 1]
        visual_meshes_by_link[link_name].append(
            ViewerLinkMesh(
                link_name=link_name,
                scene_name=(
                    f"/object/links/{safe_scene_component(link_name)}/visual/"
                    f"{primitive_index:04d}_{safe_scene_component(primitive.primitive_name)}"
                ),
                vertices=np.ascontiguousarray(vertices, dtype=np.float32),
                faces=np.ascontiguousarray(faces, dtype=np.int64),
                color=color,
                uvs=viewer_uvs,
                texture_image=texture_image,
            )
        )
        num_vertices = int(vertices.shape[0])
        primitive_contact_mask = contact_mask[
            global_vertex_offset : global_vertex_offset + num_vertices
        ]
        contact_face_mask = np.all(primitive_contact_mask[faces], axis=1)
        _append_face_partition(
            output_vertices=contact_partitions_by_link[link_name][0],
            output_faces=contact_partitions_by_link[link_name][1],
            vertices=vertices,
            faces=faces[contact_face_mask],
        )
        global_vertex_offset += num_vertices

    meshes: list[ViewerLinkMesh] = []
    for link_name in sorted(visual_meshes_by_link, key=link_sort_key):
        meshes.extend(visual_meshes_by_link[link_name])
        contact_vertices, contact_faces = contact_partitions_by_link[link_name]
        if contact_faces:
            meshes.append(
                ViewerLinkMesh(
                    link_name=link_name,
                    scene_name=f"/object/links/{safe_scene_component(link_name)}/contact_region",
                    vertices=np.ascontiguousarray(
                        np.concatenate(contact_vertices, axis=0),
                        dtype=np.float32,
                    ),
                    faces=np.ascontiguousarray(
                        np.concatenate(contact_faces, axis=0),
                        dtype=np.int64,
                    ),
                    color=CONTACT_REGION_COLOR,
                )
            )
    if not meshes:
        raise RuntimeError(f"Articulated asset {asset.asset_id} has no visual primitives")
    return tuple(meshes)


def _extract_mesh_partition(
    vertices: np.ndarray,
    faces: np.ndarray,
    vertex_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract fixed-topology faces wholly contained in ``vertex_ids``."""

    vertex_ids = np.asarray(vertex_ids, dtype=np.int64).reshape(-1)
    remap = np.full(vertices.shape[1], -1, dtype=np.int64)
    remap[vertex_ids] = np.arange(vertex_ids.shape[0], dtype=np.int64)
    contained_faces = np.all(remap[faces] >= 0, axis=1)
    partition_faces = remap[faces[contained_faces]]
    return (
        np.ascontiguousarray(vertices[:, vertex_ids], dtype=np.float32),
        np.ascontiguousarray(partition_faces, dtype=np.int64),
        contained_faces,
    )


def partition_smplx_human_mesh(
    vertices: np.ndarray,
    faces: np.ndarray,
    smplx_model_path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split a full SMPL-X mesh into body, left-hand, and right-hand meshes."""

    from pipeline.utils.human_utils import load_mano_smplx_vertex_ids

    hand_vertex_ids = load_mano_smplx_vertex_ids(smplx_model_path)
    left_vertices, left_faces, left_face_mask = _extract_mesh_partition(
        vertices,
        faces,
        hand_vertex_ids["left_hand"],
    )
    right_vertices, right_faces, right_face_mask = _extract_mesh_partition(
        vertices,
        faces,
        hand_vertex_ids["right_hand"],
    )

    # Faces wholly inside either MANO hand are rendered by their hand handle.
    # Wrist boundary faces stay with the body so the surface remains connected.
    body_faces_smplx = faces[~(left_face_mask | right_face_mask)]
    body_vertex_ids = np.unique(body_faces_smplx)
    body_remap = np.full(vertices.shape[1], -1, dtype=np.int64)
    body_remap[body_vertex_ids] = np.arange(body_vertex_ids.shape[0], dtype=np.int64)
    body_faces = body_remap[body_faces_smplx]

    return (
        np.ascontiguousarray(vertices[:, body_vertex_ids], dtype=np.float32),
        np.ascontiguousarray(body_faces, dtype=np.int64),
        left_vertices,
        left_faces,
        right_vertices,
        right_faces,
    )


def _joint_layout(asset: ArticulatedAsset) -> tuple[list[str], list[str]]:
    ordered = sorted(asset.joints.items(), key=lambda item: link_sort_key(item[0]))
    revolute = [name for name, joint in ordered if str(joint.joint_type) == "revolute"]
    prismatic = [name for name, joint in ordered if str(joint.joint_type) == "prismatic"]
    return revolute, prismatic


def build_link_transform_sequences(
    *,
    asset: ArticulatedAsset,
    object_poses: np.ndarray,
    joint_values: np.ndarray,
    scale: np.ndarray,
    rendered_links: tuple[str, ...],
    mesh_frame: str = "link_local",
) -> tuple[dict[str, np.ndarray], tuple[str, ...]]:
    if mesh_frame not in {"link_local", "root_rest"}:
        raise ValueError(f"Unsupported mesh frame: {mesh_frame!r}")
    revolute_links, prismatic_links = _joint_layout(asset)
    expected_joint_count = len(revolute_links) + len(prismatic_links)
    if joint_values.shape != (object_poses.shape[0], expected_joint_count):
        raise RuntimeError(
            "object.joint_values must store revolute columns followed by prismatic columns; "
            f"got {joint_values.shape}, expected {(object_poses.shape[0], expected_joint_count)}"
        )

    transforms = {
        link_name: np.empty((object_poses.shape[0], 4, 4), dtype=np.float32)
        for link_name in rendered_links
    }
    mesh_rest_inverse: dict[str, np.ndarray] = {}
    if mesh_frame == "root_rest":
        # FK(q) = dynamic(q) @ scale @ rest.  The uploaded mesh already contains
        # ``scale @ rest``, so the rigid motion of the scene node is
        # ``dynamic(q) = FK(q) @ FK(0)^-1``: this keeps the anisotropic scale out
        # of the per-frame transform, which Viser can only encode as a rotation
        # plus a translation.
        rest_transforms = compute_articulated_link_transforms(
            asset,
            joint_states={},
            scale=scale,
            device=torch.device("cpu"),
        )
        mesh_rest_inverse = {
            link_name: np.linalg.inv(rest_transforms[link_name].detach().cpu().numpy())
            for link_name in rendered_links
        }
    with torch.no_grad():
        for frame_index in range(object_poses.shape[0]):
            joint_states = {
                link_name: float(joint_values[frame_index, joint_index])
                for joint_index, link_name in enumerate(revolute_links)
            }
            joint_states.update(
                {
                    link_name: float(joint_values[frame_index, len(revolute_links) + joint_index])
                    for joint_index, link_name in enumerate(prismatic_links)
                }
            )
            link_transforms = compute_articulated_link_transforms(
                asset,
                joint_states=joint_states,
                scale=scale,
                device=torch.device("cpu"),
            )
            for link_name in rendered_links:
                asset_from_link = link_transforms[link_name].detach().cpu().numpy()
                if mesh_frame == "root_rest":
                    asset_from_link = asset_from_link @ mesh_rest_inverse[link_name]
                transforms[link_name][frame_index] = object_poses[frame_index] @ asset_from_link

    labels = tuple(
        [f"{link_name} (revolute)" for link_name in revolute_links]
        + [f"{link_name} (prismatic)" for link_name in prismatic_links]
    )
    return transforms, labels


def load_hoi_result_viewer_state(
    result_path: str | Path,
    *,
    device: str = "cuda",
    contact_vertices_path: Path | None = None,
    object_source_uri: Path,
    smplx_model_path: Path,
) -> HoiResultViewerState:
    """Decode ``result.pt`` into meshes and transforms for interactive playback."""

    from pipeline.object_assets import load_visual_asset
    from pipeline.reconstruction.preprocess.contact.labels import (
        HAND_BINARY_MODE,
        adapt_contact_labels,
        load_contact_labels,
    )
    from pipeline.utils.human_utils import _build_smplx_forward_params
    from pipeline.utils.smplx_utils import build_smplx_model

    path = Path(result_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Reconstruction result not found: {path}")
    result = torch.load(str(path), map_location="cpu", weights_only=False)
    required_blocks = {"stage", "camera", "world", "object", "human", "meta"}
    missing = sorted(required_blocks.difference(result))
    if missing:
        raise RuntimeError(f"Result is missing required blocks: {missing}")
    visual_device = torch.device(device)
    model, smplx_faces = build_smplx_model(str(smplx_model_path))
    model = model.to(visual_device)
    human = result["human"]
    params = {name: human[name] for name in ("betas", "body_pose", "left_hand_pose", "right_hand_pose")}
    params["global_orient"] = human["root_orient"]
    params["transl"] = human["root_transl"]
    with torch.inference_mode():
        forward = _build_smplx_forward_params(
            params, num_frames=len(human["root_transl"]), device=visual_device,
        )
        smplx_vertices = _as_numpy(model(**forward).vertices)
    smplx_faces = np.asarray(smplx_faces, dtype=np.int64)
    if smplx_vertices.ndim != 3 or smplx_vertices.shape[-1] != 3:
        raise RuntimeError(f"Decoded human vertices must be (T,V,3), got {smplx_vertices.shape}")
    (
        human_vertices,
        human_faces,
        left_hand_vertices,
        left_hand_faces,
        right_hand_vertices,
        right_hand_faces,
    ) = partition_smplx_human_mesh(smplx_vertices, smplx_faces, smplx_model_path)

    object_block = result["object"]
    object_poses = _as_numpy(object_block["pose"])
    joint_values = _as_numpy(object_block["joint_values"])
    if object_poses.shape != (human_vertices.shape[0], 4, 4):
        raise RuntimeError(
            f"object.pose must match human frames with shape (T,4,4), got {object_poses.shape}"
        )
    if joint_values.ndim != 2 or joint_values.shape[0] != human_vertices.shape[0]:
        raise RuntimeError(f"object.joint_values must be (T,J), got {joint_values.shape}")

    meta = result["meta"]
    articulated_asset = load_visual_asset(object_source_uri)
    scale = normalize_object_scale(object_block["scale"])
    contact_vertex_indices = (
        load_object_contact_vertex_indices(contact_vertices_path) if contact_vertices_path is not None else None
    )
    link_meshes = build_viewer_link_meshes(
        articulated_asset,
        scale,
        contact_vertex_indices=contact_vertex_indices,
        mesh_frame="root_rest",
    )
    link_transforms, joint_labels = build_link_transform_sequences(
        asset=articulated_asset,
        object_poses=object_poses,
        joint_values=joint_values,
        scale=scale,
        rendered_links=tuple(sorted({mesh.link_name for mesh in link_meshes}, key=link_sort_key)),
        mesh_frame="root_rest",
    )

    camera_block = result["camera"]
    camera_K = _as_numpy(camera_block["K"])
    if camera_K.shape == (3, 3):
        camera_K = np.repeat(camera_K[None, ...], human_vertices.shape[0], axis=0)
    elif camera_K.shape == (1, 3, 3):
        camera_K = np.repeat(camera_K, human_vertices.shape[0], axis=0)
    if camera_K.shape != (human_vertices.shape[0], 3, 3):
        raise RuntimeError(f"camera.K must be (3,3) or (T,3,3), got {camera_K.shape}")
    camera_T_c2w = _as_numpy(result["world"]["T_c2w"]).reshape(4, 4)
    camera_width = int(camera_block["width"])
    camera_height = int(camera_block["height"])
    if camera_width <= 0 or camera_height <= 0:
        raise RuntimeError(f"Invalid camera image size: {(camera_width, camera_height)}")

    preprocess_dir = path.parent.parent / "preprocess"

    active_joints_path = preprocess_dir / "active_joints" / "result.json"
    if active_joints_path.is_file():
        active_joints = json.loads(active_joints_path.read_text(encoding="utf-8"))
        active_link_names = {
            str(joint["link_name"])
            for joint_group in (active_joints["hinge_joints"], active_joints["slider_joints"])
            for joint in joint_group
            if bool(joint["active"])
        }
        active_indices = [
            index
            for index, label in enumerate(joint_labels)
            if label.split(" (", maxsplit=1)[0] in active_link_names
        ]
        joint_values = joint_values[:, active_indices]
        joint_labels = tuple(joint_labels[index] for index in active_indices)

    frames_dir = preprocess_dir / "frames"
    frame_paths = tuple(list_frame_paths(frames_dir)) if frames_dir.is_dir() else ()
    if frame_paths and len(frame_paths) < human_vertices.shape[0]:
        raise RuntimeError(
            f"Source frame count {len(frame_paths)} is smaller than result frame count "
            f"{human_vertices.shape[0]}"
        )
    frame_paths = frame_paths[: human_vertices.shape[0]]
    source_fps = float(meta["fps"])

    contact_labels_path = preprocess_dir / "contact" / "contact_labels.npz"
    if contact_labels_path.is_file():
        raw_contact_labels = load_contact_labels(
            contact_labels_path,
            expected_num_frames=human_vertices.shape[0],
        )
        target_hand_labels = adapt_contact_labels(
            raw_contact_labels,
            target_mode=HAND_BINARY_MODE,
        )
    else:
        target_hand_labels = np.zeros((human_vertices.shape[0], 2), dtype=np.bool_)

    return HoiResultViewerState(
        result_path=path,
        stage_name=str(result["stage"]["name"]),
        source_fps=source_fps,
        human_vertices_world=np.ascontiguousarray(human_vertices, dtype=np.float32),
        human_faces=np.ascontiguousarray(human_faces, dtype=np.int64),
        left_hand_vertices_world=np.ascontiguousarray(left_hand_vertices, dtype=np.float32),
        left_hand_faces=np.ascontiguousarray(left_hand_faces, dtype=np.int64),
        right_hand_vertices_world=np.ascontiguousarray(right_hand_vertices, dtype=np.float32),
        right_hand_faces=np.ascontiguousarray(right_hand_faces, dtype=np.int64),
        target_hand_labels=np.ascontiguousarray(target_hand_labels, dtype=np.bool_),
        object_link_meshes=link_meshes,
        object_link_transforms_world=link_transforms,
        object_joint_values=np.ascontiguousarray(joint_values, dtype=np.float32),
        object_joint_labels=joint_labels,
        camera_K=np.ascontiguousarray(camera_K, dtype=np.float32),
        camera_T_c2w=np.ascontiguousarray(camera_T_c2w, dtype=np.float32),
        camera_width=camera_width,
        camera_height=camera_height,
        ground_z=float(np.asarray(result["world"]["ground_offset"], dtype=np.float32).reshape(())),
        frame_paths=frame_paths,
    )


def _build_frame_info(state: HoiResultViewerState) -> tuple[str, ...]:
    entries: list[str] = []
    for frame_index in range(state.num_frames):
        values = state.object_joint_values[frame_index]
        if values.size == 0:
            joint_text = "No movable joint"
        else:
            joint_text = " · ".join(
                f"`{label}`={float(value):.3f}"
                for label, value in zip(state.object_joint_labels, values)
            )
        left_target, right_target = state.target_hand_labels[frame_index]
        target_names = [
            name
            for name, active in (("Left hand", left_target), ("Right hand", right_target))
            if active
        ]
        target_text = ", ".join(target_names) if target_names else "None"
        entries.append(
            f"**Frame:** {frame_index + 1}/{state.num_frames} · "
            f"**Target hand:** {target_text}  \n{joint_text}"
        )
    return tuple(entries)


def build_hoi_result_timeline(state: HoiResultViewerState) -> TimelineScene:
    """Adapt a decoded reconstruction result to the standard timeline schema."""

    human_style = MeshStyle(
        color=HUMAN_COLOR,
        opacity=HUMAN_OPACITY,
        material="standard",
        side="double",
        flat_shading=False,
    )
    left_colors = np.repeat(
        np.asarray(HUMAN_COLOR, dtype=np.uint8)[None],
        state.num_frames,
        axis=0,
    )
    right_colors = left_colors.copy()

    mesh_tracks: list[MeshTrack] = [
        MeshTrack(
            name="/human/body",
            vertices=state.human_vertices_world,
            faces=state.human_faces,
            style=human_style,
            group="human",
        ),
        MeshTrack(
            name="/human/left_hand",
            vertices=state.left_hand_vertices_world,
            faces=state.left_hand_faces,
            style=human_style,
            group="human",
            frame_colors=left_colors,
        ),
        MeshTrack(
            name="/human/right_hand",
            vertices=state.right_hand_vertices_world,
            faces=state.right_hand_faces,
            style=human_style,
            group="human",
            frame_colors=right_colors,
        ),
    ]
    transform_tracks: list[TransformTrack] = []
    for link_name in sorted(state.object_link_transforms_world, key=link_sort_key):
        transform_tracks.append(
            TransformTrack(
                name=f"/object/links/{safe_scene_component(link_name)}",
                transforms=state.object_link_transforms_world[link_name],
                group="object",
            )
        )
    for mesh in state.object_link_meshes:
        mesh_tracks.append(
            MeshTrack(
                name=mesh.scene_name,
                vertices=mesh.vertices,
                faces=mesh.faces,
                style=MeshStyle(
                    color=mesh.color,
                    opacity=None if mesh.texture_image is not None else OBJECT_OPACITY,
                ),
                group="object",
                transform_track=f"/object/links/{safe_scene_component(mesh.link_name)}",
                uvs=mesh.uvs,
                texture_image=mesh.texture_image,
            )
        )

    return TimelineScene(
        title=f"HOI result · {state.stage_name}",
        source_path=state.result_path,
        fps=state.source_fps,
        num_frames=state.num_frames,
        mesh_tracks=tuple(mesh_tracks),
        transform_tracks=tuple(transform_tracks),
        groups=(
            TimelineGroup("human", "Human"),
            TimelineGroup("object", "Object"),
        ),
        frame_info=_build_frame_info(state),
        ground_z=state.ground_z,
        camera=CameraTrack(
            K=state.camera_K,
            T_c2w=state.camera_T_c2w,
            width=state.camera_width,
            height=state.camera_height,
            frame_paths=state.frame_paths,
            initial_visible=False,
        ),
    )


class HoiResultViserViewer(ViserTimelineViewer):
    """Compatibility wrapper around the standard timeline viewer."""

    def __init__(
        self,
        state: HoiResultViewerState,
        *,
        host: str = "0.0.0.0",
        port: int = 8080,
        autoplay: bool = True,
        playback_controls_visible: bool = True,
        embedded: bool = False,
    ) -> None:
        self.state = state
        self._contact_hand_highlight_enabled = False
        self._contact_region_highlight_enabled = False
        super().__init__(
            build_hoi_result_timeline(state),
            host=host,
            port=port,
            autoplay=autoplay,
            playback_controls_visible=playback_controls_visible,
            embedded=embedded,
        )
        # Preserve the small handle surface used by existing diagnostics/tests.
        self._human_handle = self._mesh_handles["/human/body"]
        self._left_hand_handle = self._mesh_handles["/human/left_hand"]
        self._right_hand_handle = self._mesh_handles["/human/right_hand"]
        self._human_handles = (
            self._human_handle,
            self._left_hand_handle,
            self._right_hand_handle,
        )
        self._object_handles = {
            mesh.scene_name: self._mesh_handles[mesh.scene_name]
            for mesh in state.object_link_meshes
        }
        self._show_human = self._group_controls["human"]
        self._show_object = self._group_controls["object"]
        with self._display_folder:
            self._show_contact_hand_highlight = self.server.gui.add_checkbox(
                "Highlight contact hand",
                initial_value=False,
            )
            self._show_contact_region_highlight = self.server.gui.add_checkbox(
                "Highlight contact region",
                initial_value=False,
            )
        self._show_contact_hand_highlight.on_update(
            self._on_contact_hand_highlight_update
        )
        self._show_contact_region_highlight.on_update(
            self._on_contact_region_highlight_update
        )
        self.set_frame(self._current_frame, force=True)

    def _on_contact_hand_highlight_update(self, _event: object) -> None:
        self._contact_hand_highlight_enabled = bool(
            self._show_contact_hand_highlight.value
        )
        self.set_frame(self._current_frame, force=True)

    def _on_contact_region_highlight_update(self, _event: object) -> None:
        self._contact_region_highlight_enabled = bool(
            self._show_contact_region_highlight.value
        )
        self.set_frame(self._current_frame, force=True)

    def set_frame(self, frame_index: int, *, force: bool = False) -> None:
        with self._update_lock:
            super().set_frame(frame_index, force=force)
            frame_index = int(np.clip(frame_index, 0, self.state.num_frames - 1))
            with self.server.atomic():
                for hand_index, scene_name in enumerate(
                    ("/human/left_hand", "/human/right_hand")
                ):
                    highlighted = bool(
                        self._contact_hand_highlight_enabled
                        and self.state.target_hand_labels[frame_index, hand_index]
                    )
                    handle = self._mesh_handles[scene_name]
                    handle.color = TARGET_HAND_COLOR if highlighted else HUMAN_COLOR
                    handle.opacity = TARGET_HAND_OPACITY if highlighted else HUMAN_OPACITY
                for scene_name, handle in self._mesh_handles.items():
                    if scene_name.endswith("/contact_region"):
                        handle.visible = self._contact_region_highlight_enabled


def render_result(
    result_path: str | Path,
    *,
    host: str = "0.0.0.0",
    port: int = 8080,
    device: str = "cuda",
    autoplay: bool = True,
    playback_controls_visible: bool = True,
    embedded: bool = False,
    contact_vertices_path: Path | None = None,
    object_source_uri: Path,
    smplx_model_path: Path,
) -> HoiResultViserViewer:
    """Load one exported reconstruction result and start its Viser server."""

    state = load_hoi_result_viewer_state(
        result_path,
        device=device,
        smplx_model_path=smplx_model_path,
        contact_vertices_path=contact_vertices_path,
        object_source_uri=object_source_uri,
    )
    viewer = HoiResultViserViewer(
        state,
        host=host,
        port=port,
        autoplay=autoplay,
        playback_controls_visible=playback_controls_visible,
        embedded=embedded,
    )
    viewer.server.scene.configure_default_lights(enabled=True, cast_shadow=True)
    viewer.server.scene.configure_environment_map(
        hdri="studio",
        background=False,
        environment_intensity=0.7,
    )
    return viewer


__all__ = [
    "CONTACT_REGION_COLOR",
    "HUMAN_COLOR",
    "HUMAN_OPACITY",
    "HoiResultViewerState",
    "HoiResultViserViewer",
    "OBJECT_COLOR",
    "PHYSICS_HUMANOID_COLOR",
    "OBJECT_OPACITY",
    "TARGET_HAND_COLOR",
    "TARGET_HAND_OPACITY",
    "ViewerLinkMesh",
    "build_link_transform_sequences",
    "build_hoi_result_timeline",
    "build_viewer_link_meshes",
    "load_hoi_result_viewer_state",
    "load_object_contact_vertex_indices",
    "link_sort_key",
    "normalize_object_scale",
    "partition_smplx_human_mesh",
    "render_result",
    "safe_scene_component",
]
