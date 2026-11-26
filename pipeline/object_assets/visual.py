"""Load articulated visual geometry while preserving contact vertex indices."""

from pathlib import Path
import json

import numpy as np

from .articulated_types import ArticulatedAsset, ArticulatedJoint, ArticulatedMaterial, ArticulatedPrimitive


def resolve_visual_asset(path: str | Path) -> Path:
    asset = Path(path).expanduser().resolve()
    if asset.is_dir():
        asset = asset / "visual_asset.npz"
    if not asset.is_file():
        raise FileNotFoundError(f"Visual asset: {asset}")
    if asset.suffix.lower() not in {".npz", ".urdf"}:
        raise ValueError(f"Expected a visual asset bundle (.npz) or visual URDF: {asset}")
    return asset


def load_visual_asset(path: str | Path) -> ArticulatedAsset:
    path = resolve_visual_asset(path)
    if path.suffix.lower() == ".urdf":
        from .articulated_loader import build_articulated_asset_from_clean_urdf_bundle

        asset = build_articulated_asset_from_clean_urdf_bundle(path.parent, urdf_path=path)
        # OBJ UVs start at the bottom left. Texture images start at the top left.
        for primitive in asset.primitives:
            primitive.uvs[:, 1] = 1.0 - primitive.uvs[:, 1]
        asset.metadata.update(asset_id=path.stem, canonical_front_axis="+X", canonical_up_axis="+Z")
        return asset

    with np.load(path, allow_pickle=False) as archive:
        manifest = json.loads(str(archive["manifest"].item()))
        joints = {entry["link_name"]: ArticulatedJoint(**entry) for entry in manifest["joints"]}
        primitives = []
        for index, entry in enumerate(manifest["primitives"]):
            properties = dict(entry)
            material = properties.pop("material")
            texture_key = f"{index}_texture"
            texture = archive[texture_key] if texture_key in archive else None
            primitives.append(ArticulatedPrimitive(
                **properties,
                vertices=archive[f"{index}_vertices"],
                faces=archive[f"{index}_faces"],
                uvs=archive[f"{index}_uvs"],
                material=ArticulatedMaterial(**material, texture_image=texture),
            ))
    return ArticulatedAsset(
        asset_dir=str(path.parent),
        primitives=primitives,
        joints=joints,
        bbox_min=np.asarray(manifest["bbox_min"], dtype=np.float32),
        bbox_max=np.asarray(manifest["bbox_max"], dtype=np.float32),
        metadata={key: manifest[key] for key in ("asset_id", "canonical_front_axis", "canonical_up_axis")},
    )
