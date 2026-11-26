"""Shared interpretation of the per-case object floor-support label."""

from __future__ import annotations


def object_floor_supported(config) -> bool:
    """Return whether the target object is supported by the shared scene floor.

    Every materialized reconstruction config must provide
    ``world.floor_supported`` explicitly.
    """
    value = config["world"]["floor_supported"]
    if type(value) is not bool:
        raise RuntimeError("world.floor_supported must be a boolean")
    return value
