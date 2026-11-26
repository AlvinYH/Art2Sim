"""Materialize the complete runtime config consumed by reconstruction."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

from pipeline.data_manager import DataManager


def _deep_update(target: dict[str, Any], update: dict[str, Any]) -> None:
    for key, value in update.items():
        if key in target and isinstance(target[key], dict) and isinstance(value, dict):
            _deep_update(target[key], value)
        else:
            target[key] = copy.deepcopy(value)


def materialize_reconstruction_runtime(
    *,
    recipe_path: Path,
    case: dict[str, Any],
    run: dict[str, str],
) -> dict[str, Any]:
    """Combine one recon recipe, one inventory case, and explicit run context."""

    recipe = DataManager._load_yaml_with_extends(recipe_path)
    recipe_world = recipe["world"]
    recipe_reconstruction = recipe["reconstruction"]
    case_world = case["world"]
    case_object = case["object"]
    case_observation = case["observation"]
    case_reconstruction = case["reconstruction"]

    if not isinstance(recipe_world, dict):
        raise RuntimeError(f"{recipe_path}: world must be an object")
    if not isinstance(recipe_reconstruction, dict):
        raise RuntimeError(f"{recipe_path}: reconstruction must be an object")
    if not isinstance(case_world, dict):
        raise RuntimeError("case.world must be an object")
    if not isinstance(case_object, dict):
        raise RuntimeError("case.object must be an object")
    if not isinstance(case_observation, dict):
        raise RuntimeError("case.observation must be an object")
    if not isinstance(case_reconstruction, dict):
        raise RuntimeError("case.reconstruction must be an object")

    runtime = {
        "dataset": copy.deepcopy(case["dataset"]),
        "system": {"device": run["device"]},
        "experiment": {
            "name": run["name"],
            "output_dir": run["output_dir"],
        },
        "action": copy.deepcopy(case["action"]),
        "world": copy.deepcopy(recipe_world),
        "object": copy.deepcopy(case_object),
        "observation": copy.deepcopy(case_observation),
        "reconstruction": copy.deepcopy(recipe_reconstruction),
    }
    _deep_update(runtime["world"], case_world)
    _deep_update(runtime["reconstruction"], case_reconstruction)
    return runtime
