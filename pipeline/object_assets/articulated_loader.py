from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import trimesh

from .articulated_types import (
    ArticulatedAsset,
    ArticulatedJoint,
    ArticulatedMaterial,
    ArticulatedPrimitive,
)


def _normalize_joint_type(raw_type: str) -> str:
    value = str(raw_type).strip().lower()
    if value in {"slider", "prismatic"}:
        return "prismatic"
    if value in {"hinge", "revolute", "continuous"}:
        return "revolute"
    if value in {"fixed", "static"}:
        return "static"
    return value


def _normalize_axis(axis: np.ndarray) -> np.ndarray:
    axis = np.asarray(axis, dtype=np.float32).reshape(3)
    norm = float(np.linalg.norm(axis))
    if norm < 1e-8:
        return np.array([0.0, 1.0, 0.0], dtype=np.float32)
    return axis / norm


def _parse_rpy_to_matrix(rpy: np.ndarray) -> np.ndarray:
    roll, pitch, yaw = [float(v) for v in np.asarray(rpy, dtype=np.float32).reshape(3)]
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]], dtype=np.float32)
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]], dtype=np.float32)
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], dtype=np.float32)
    return rz @ ry @ rx


def _make_transform(xyz: np.ndarray, rpy: Optional[np.ndarray] = None) -> np.ndarray:
    T = np.eye(4, dtype=np.float32)
    T[:3, 3] = np.asarray(xyz, dtype=np.float32).reshape(3)
    if rpy is not None:
        T[:3, :3] = _parse_rpy_to_matrix(np.asarray(rpy, dtype=np.float32).reshape(3))
    return T


def _mesh_scale_attr(node: ET.Element) -> np.ndarray:
    raw = str(node.attrib.get("scale", "")).strip()
    if not raw:
        return np.ones(3, dtype=np.float32)
    values = np.fromstring(raw, sep=" ", dtype=np.float32)
    if values.size == 1:
        return np.repeat(values.astype(np.float32), 3)
    if values.size != 3:
        raise ValueError(f"URDF mesh scale must have 1 or 3 values, got {values.size}: {raw!r}")
    return values.astype(np.float32)


def _transform_points(vertices: np.ndarray, T: np.ndarray) -> np.ndarray:
    hom = np.concatenate([vertices, np.ones((vertices.shape[0], 1), dtype=np.float32)], axis=1)
    return (hom @ T.T)[:, :3].astype(np.float32)


def _parse_urdf_joint_meta(urdf_path: Path) -> Dict[str, dict]:
    tree = ET.parse(str(urdf_path))
    root = tree.getroot()
    joint_by_child: Dict[str, dict] = {}
    for joint in root.findall("joint"):
        child_node = joint.find("child")
        parent_node = joint.find("parent")
        axis_node = joint.find("axis")
        origin_node = joint.find("origin")
        limit_node = joint.find("limit")
        if child_node is None:
            continue

        child_link = child_node.attrib["link"]
        parent_link = parent_node.attrib["link"] if parent_node is not None else ""
        joint_type = _normalize_joint_type(joint.attrib["type"])
        joint_name = joint.attrib["name"]

        origin_xyz = np.zeros(3, dtype=np.float32)
        origin_rpy = np.zeros(3, dtype=np.float32)
        if origin_node is not None and "xyz" in origin_node.attrib:
            origin_xyz = np.fromstring(origin_node.attrib["xyz"], sep=" ", dtype=np.float32)
        if origin_node is not None and "rpy" in origin_node.attrib:
            origin_rpy = np.fromstring(origin_node.attrib["rpy"], sep=" ", dtype=np.float32)

        axis_xyz = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        if axis_node is not None and "xyz" in axis_node.attrib:
            axis_xyz = np.fromstring(axis_node.attrib["xyz"], sep=" ", dtype=np.float32)

        lower = 0.0
        upper = 0.0
        no_limit = True
        if limit_node is not None:
            if joint.attrib['type'] in {'revolute', 'prismatic'} and (
                'lower' not in limit_node.attrib or 'upper' not in limit_node.attrib
            ):
                raise ValueError(f"Joint {joint_name} must specify both lower and upper limits")
            if "lower" in limit_node.attrib:
                lower = float(limit_node.attrib["lower"])
            if "upper" in limit_node.attrib:
                upper = float(limit_node.attrib["upper"])
            no_limit = joint.attrib['type'] == 'continuous'
        mujoco_joint = joint.find('mujoco')
        if mujoco_joint is not None and 'limited' in mujoco_joint.attrib:
            no_limit = mujoco_joint.attrib['limited'] == '0'

        joint_by_child[child_link] = {
            "joint_name": joint_name,
            "joint_type": joint_type,
            "parent_link": parent_link,
            "joint_origin": origin_xyz,
            "joint_rpy": origin_rpy,
            "axis_origin": origin_xyz,
            "axis_direction": axis_xyz,
            "limit_a": lower,
            "limit_b": upper,
            "no_limit": no_limit,
        }
    return joint_by_child


def _material_from_trimesh_visual(visual) -> ArticulatedMaterial:
    material = getattr(visual, "material", None)
    image = getattr(material, "image", None) if material is not None else None
    texture_image = np.asarray(image) if image is not None else None
    main_color = getattr(material, "main_color", None) if material is not None else None
    if texture_image is not None:
        # When a diffuse texture map exists, force white base_color so the
        # texture is not tinted by trimesh's parsed MTL ambient/specular color.
        # PyBullet / TinyRenderer applies map_Kd directly without such a tint.
        base_color = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32)
    elif main_color is None:
        base_color = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32)
    else:
        base_color = np.asarray(main_color, dtype=np.float32).reshape(-1)
        if base_color.size == 3:
            base_color = np.concatenate([base_color, np.array([255.0], dtype=np.float32)])
        if float(base_color.max()) > 1.0:
            base_color = base_color / 255.0
    texture_path = None
    if image is not None and getattr(image, "filename", None):
        texture_path = str(image.filename)
    return ArticulatedMaterial(
        type="texture" if texture_image is not None else "color",
        base_color=base_color.astype(np.float32),
        texture_image=texture_image,
        texture_path=texture_path,
        cull_mode="back",
    )


def _load_trimesh_parts(mesh_path: Path) -> List[trimesh.Trimesh]:
    # OBJ texture seams use UVs per face corner.  Let trimesh split vertices at
    # those seams; preserving geometric vertex order overwrites their UVs.
    loaded = trimesh.load(mesh_path, force="mesh", process=False, maintain_order=False)
    if isinstance(loaded, trimesh.Scene):
        meshes = []
        for geom in loaded.geometry.values():
            if isinstance(geom, trimesh.Trimesh):
                meshes.append(geom)
        return meshes
    if isinstance(loaded, trimesh.Trimesh):
        return [loaded]
    raise TypeError(f"Unsupported trimesh payload from {mesh_path}: {type(loaded).__name__}")


def build_articulated_asset_from_clean_urdf_bundle(
    data_dir: str | Path,
    urdf_path: Optional[str | Path] = None,
) -> ArticulatedAsset:
    data_dir = Path(data_dir).resolve()
    if urdf_path is None:
        candidates = sorted(data_dir.glob("*.urdf"))
        if len(candidates) != 1:
            raise ValueError(f"Expected one URDF under {data_dir}, found: {[p.name for p in candidates]}")
        urdf_path = candidates[0]
    urdf_path = Path(urdf_path).resolve()
    root = ET.parse(str(urdf_path)).getroot()
    joint_meta = _parse_urdf_joint_meta(urdf_path)

    world_cache: Dict[str, np.ndarray] = {}

    def world_from_link(link_name: str) -> np.ndarray:
        if link_name in world_cache:
            return world_cache[link_name]
        if link_name not in joint_meta:
            T = np.eye(4, dtype=np.float32)
        else:
            meta = joint_meta[link_name]
            parent = str(meta["parent_link"])
            parent_T = np.eye(4, dtype=np.float32) if parent in {"", "world", "base"} else world_from_link(parent)
            T = parent_T @ _make_transform(meta["joint_origin"], meta["joint_rpy"])
        world_cache[link_name] = T.astype(np.float32)
        return world_cache[link_name]

    primitives: List[ArticulatedPrimitive] = []
    all_vertices: List[np.ndarray] = []
    joints: Dict[str, ArticulatedJoint] = {}
    global_shape_id = 0
    geometry_name = "visual"

    for link_node in root.findall("link"):
        link_name = str(link_node.attrib["name"])
        if link_name in {"", "world", "base"}:
            continue

        if link_name in joint_meta:
            meta = joint_meta[link_name]
            joint_type_value = meta["joint_type"] if "joint_type" in meta else meta["joint_raw"]
            joint_type = _normalize_joint_type(joint_type_value)
            parent_link = str(meta["parent_link"])
            joint_origin_parent = np.asarray(meta["joint_origin"], dtype=np.float32)
            joint_rpy = np.asarray(meta["joint_rpy"], dtype=np.float32)
            axis_direction_local = _normalize_axis(meta["axis_direction"])
            joint_name = str(meta["joint_name"]) if "joint_name" in meta else link_name
            limit_a = float(meta["limit_a"])
            limit_b = float(meta["limit_b"])
            no_limit = bool(meta["no_limit"])
        else:
            joint_type = "static"
            parent_link = ""
            joint_origin_parent = np.zeros(3, dtype=np.float32)
            joint_rpy = np.zeros(3, dtype=np.float32)
            axis_direction_local = np.array([0.0, 1.0, 0.0], dtype=np.float32)
            joint_name = link_name
            limit_a = 0.0
            limit_b = 0.0
            no_limit = True
        joint_world = world_from_link(link_name)
        parent_world = np.eye(4, dtype=np.float32) if parent_link in {"", "world", "base"} else world_from_link(parent_link)
        joint_frame_world = parent_world @ _make_transform(joint_origin_parent, joint_rpy)
        joints[link_name] = ArticulatedJoint(
            link_name=link_name,
            joint_name=joint_name,
            joint_type=joint_type,
            axis_origin=joint_frame_world[:3, 3],
            axis_direction=axis_direction_local,
            limit_a=limit_a,
            limit_b=limit_b,
            no_limit=no_limit,
            parent_link=parent_link,
            joint_origin=joint_origin_parent,
            joint_rpy=joint_rpy,
        )

        for geometry_idx, geometry_source in enumerate(link_node.findall(geometry_name)):
            geometry_node = geometry_source.find("geometry")
            mesh_node = None if geometry_node is None else geometry_node.find("mesh")
            if mesh_node is None or "filename" not in mesh_node.attrib:
                continue
            mesh_path = (urdf_path.parent / mesh_node.attrib["filename"]).resolve()
            if not mesh_path.exists():
                raise FileNotFoundError(
                    f"Missing {geometry_name} mesh referenced by URDF: {mesh_path}"
                )
            mesh_scale = _mesh_scale_attr(mesh_node)

            origin_node = geometry_source.find("origin")
            geometry_xyz = np.zeros(3, dtype=np.float32)
            geometry_rpy = np.zeros(3, dtype=np.float32)
            if origin_node is not None and "xyz" in origin_node.attrib:
                geometry_xyz = np.fromstring(origin_node.attrib["xyz"], sep=" ", dtype=np.float32)
            if origin_node is not None and "rpy" in origin_node.attrib:
                geometry_rpy = np.fromstring(origin_node.attrib["rpy"], sep=" ", dtype=np.float32)
            T_geometry = _make_transform(geometry_xyz, geometry_rpy)

            for part_idx, mesh in enumerate(_load_trimesh_parts(mesh_path)):
                vertices = np.asarray(mesh.vertices, dtype=np.float32).reshape(-1, 3)
                vertices = vertices * mesh_scale.reshape(1, 3)
                faces = np.asarray(mesh.faces, dtype=np.int64).reshape(-1, 3)
                visual = mesh.visual
                uvs = getattr(visual, "uv", None)
                if uvs is None:
                    uvs = np.zeros((vertices.shape[0], 2), dtype=np.float32)
                else:
                    uvs = np.asarray(uvs, dtype=np.float32).reshape(-1, 2)
                vertices = _transform_points(vertices, T_geometry)
                material = _material_from_trimesh_visual(visual)
                primitive = ArticulatedPrimitive(
                    link_name=link_name,
                    shape_name=f"{geometry_name}_{geometry_idx}",
                    shape_id=int(global_shape_id),
                    primitive_order_in_shape=int(part_idx),
                    primitive_name=(
                        f"{link_name}:{geometry_name}_{geometry_idx}:part{part_idx:02d}"
                    ),
                    vertices=vertices,
                    faces=faces,
                    uvs=uvs,
                    material=material,
                )
                primitives.append(primitive)
                all_vertices.append(_transform_points(vertices, joint_world))
            global_shape_id += 1

    if not primitives:
        raise RuntimeError(f"No {geometry_name} primitives parsed from clean URDF bundle: {data_dir}")

    stacked = np.concatenate(all_vertices, axis=0)
    bbox_min = stacked.min(axis=0).astype(np.float32)
    bbox_max = stacked.max(axis=0).astype(np.float32)
    metadata = {
        "num_primitives": len(primitives),
        "num_links": len(joints),
        "source": f"clean_urdf_{geometry_name}_bundle",
        "urdf_path": str(urdf_path),
    }
    return ArticulatedAsset(
        asset_dir=str(data_dir),
        primitives=primitives,
        joints=joints,
        bbox_min=bbox_min,
        bbox_max=bbox_max,
        metadata=metadata,
    )
