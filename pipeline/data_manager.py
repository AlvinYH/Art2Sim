"""
Data I/O utilities for 4D HOI pipeline
"""

from __future__ import annotations
from pathlib import Path


class DataManager:
    """Utilities for data loading and I/O operations."""

    @staticmethod
    def _resolve_config_ref(path_str: str, *, base_dir: Path | None = None) -> Path:
        path = Path(path_str)
        if path.is_absolute():
            return path.resolve()
        if base_dir is not None:
            candidate = (base_dir / path).resolve()
            if candidate.exists():
                return candidate
        return path.resolve()

    @staticmethod
    def _deep_update_dict(dst: dict, src: dict) -> dict:
        import copy

        for key, value in src.items():
            if key in dst and isinstance(value, dict) and isinstance(dst[key], dict):
                DataManager._deep_update_dict(dst[key], value)
            else:
                dst[key] = copy.deepcopy(value)
        return dst

    @staticmethod
    def _load_yaml_with_extends(config_path: Path, seen: set[Path] | None = None) -> dict:
        import yaml

        config_path = config_path.resolve()
        seen = set() if seen is None else set(seen)
        if config_path in seen:
            raise ValueError(f"Recursive config extends detected at: {config_path}")
        seen.add(config_path)

        with config_path.open("r", encoding="utf-8") as f:
            payload = yaml.safe_load(f) or {}
        if not isinstance(payload, dict):
            raise ValueError(f"Config yaml must be a mapping: {config_path}")

        extends = payload.pop("extends", None)
        if not extends:
            return payload
        if isinstance(extends, str):
            parent_refs = [extends]
        elif isinstance(extends, list) and all(isinstance(item, str) for item in extends):
            parent_refs = list(extends)
        else:
            raise ValueError(f"Invalid extends in {config_path}: expected string or list of strings")

        merged: dict = {}
        for parent_ref in parent_refs:
            parent_path = DataManager._resolve_config_ref(parent_ref, base_dir=config_path.parent)
            DataManager._deep_update_dict(merged, DataManager._load_yaml_with_extends(parent_path, seen))
        DataManager._deep_update_dict(merged, payload)
        return merged

    @staticmethod
    def load_config(config_path: str):
        """Load YAML config file and return a struct-mode DictConfig."""
        from omegaconf import OmegaConf

        cfg_payload = DataManager._load_yaml_with_extends(Path(config_path))
        cfg = OmegaConf.create(cfg_payload)
        OmegaConf.set_struct(cfg, True)
        return cfg
