"""Turn one portable case manifest into the reconstruction configuration."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RECIPES = {
    "d3dhoi": ROOT / "configs/recon/d3dhoi/d3dhoi_default.yaml",
    "robocasa": ROOT / "configs/recon/robocasa/robocasa_known_scene.yaml",
}
REQUIRED_ANNOTATIONS = {
    "object_mask_dir", "active_part_mask_dir", "contact_labels", "active_joints", "contact_vertices",
}


def _path(owner: Path, value: str, *, directory: bool) -> Path:
    path = (owner.parent / Path(value).expanduser()).resolve()
    if not (path.is_dir() if directory else path.is_file()):
        raise FileNotFoundError(f"{owner.name} references a missing {'directory' if directory else 'file'}: {path}")
    return path


def _set_upright_target(mapping: dict, target: str) -> None:
    for key, value in mapping.items():
        if key == "object_upright_target":
            mapping[key] = target
        elif isinstance(value, dict):
            _set_upright_target(value, target)


def configure_case(
    case_path: Path, work_dir: Path, smplx_model: Path, device: str, *,
    require_annotations: bool, infer_contact: bool = False,
):
    from omegaconf import OmegaConf

    from pipeline.reconstruction.runtime import materialize_reconstruction_runtime
    from pipeline.object_assets import resolve_visual_asset
    from pipeline.object_assets.base import ReconInput

    case = json.loads(case_path.read_text(encoding="utf-8"))
    dataset = case["dataset"]
    if dataset not in RECIPES:
        raise ValueError(f"Unsupported dataset: {dataset!r}")
    is_d3d = dataset == "d3dhoi"
    asset = (case_path.parent / Path(case["asset"]).expanduser()).resolve()
    resolve_visual_asset(asset)
    video = _path(case_path, case["video"], directory=False) if require_annotations else case_path.parent / case["video"]
    annotation_values = case["annotations"]
    required = REQUIRED_ANNOTATIONS if require_annotations else {"contact_vertices"}
    if infer_contact:
        required = required - {"contact_labels"}
    if missing := required.difference(annotation_values):
        raise ValueError(f"Missing case annotation paths: {', '.join(sorted(missing))}")
    annotations = {
        name: _path(case_path, annotation_values[name], directory=name.endswith("_dir"))
        for name in sorted(required | ({"human_mask_dir", "ground_mask_dir"} & annotation_values.keys()
                                       if require_annotations else set()))
    }
    if not smplx_model.is_file():
        raise FileNotFoundError(f"SMPL-X neutral model: {smplx_model}")
    source_type = "partnet" if is_d3d else "robocasa"
    if is_d3d:
        floor_supported = case["world"]["floor_supported"]
        if type(floor_supported) is not bool:
            raise ValueError("D3D-HOI world.floor_supported must be a boolean")
        world = {"floor_supported": floor_supported}
        if "gravity_frame_source" in case["world"]:
            source = case["world"]["gravity_frame_source"]
            if source not in ("ground_plane", "table_plane", "camera_upright"):
                raise ValueError(
                    "D3D-HOI world.gravity_frame_source must be ground_plane, table_plane, or camera_upright"
                )
            world["gravity_frame_source"] = source
        if "table_plane_prompt" in case["world"]:
            world["table_plane_prompt"] = case["world"]["table_plane_prompt"]
    else:
        world = {"robocasa_case_json": str(case_path)}
    inventory = {
        "dataset": dataset,
        "action": "",
        "world": world,
        "object": {"source_type": source_type, "source_uri": str(asset), "rigid_pose_mode": "fixed"},
        "observation": {
            "source_type": "external", "source_domain": "real" if is_d3d else "synthetic",
            "source_uri": str(video),
        },
        "reconstruction": {"object_prompt": ""},
    }
    runtime = materialize_reconstruction_runtime(
        recipe_path=RECIPES[dataset], case=inventory,
        run={"name": case["case_id"], "output_dir": str(work_dir), "device": device},
    )
    preprocess = runtime["reconstruction"]["preprocess"]
    preprocess["object_init"]["smplx_model_path"] = str(smplx_model)
    preprocess["motion"]["sam3d_body"]["smplx_model_path"] = str(smplx_model)
    optimization = runtime["reconstruction"]["optimization"]
    optimization["contact"]["vertices_path"] = str(annotations["contact_vertices"])
    optimization["grasp"]["asset_root"] = str(ROOT / "data/hoifhli_release/grasp_generation")

    if is_d3d:
        if "initial_joint_values" in case:
            preprocess["object_init"]["joint_values"] = case["initial_joint_values"]
        if not floor_supported:
            runtime["world"]["support"] = {"geometry_type": "", "plane_source": "", "plane_offset": None}
        _set_upright_target(optimization, "support_plane" if floor_supported else "world_z")

    config = OmegaConf.create(runtime)
    OmegaConf.set_struct(config, True)
    object_input = ReconInput(object_source_type=source_type, object_source_uri=str(asset))
    return config, annotations, object_input
