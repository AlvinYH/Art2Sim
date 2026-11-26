"""Lightweight NumPy rotation conversions shared across the pipeline."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation as sRot


def rpy_to_matrix_np(rpy: np.ndarray, *, dtype=np.float32) -> np.ndarray:
    """Convert fixed-axis roll-pitch-yaw angles to a rotation matrix."""

    dtype = np.dtype(dtype)
    roll, pitch, yaw = [float(value) for value in np.asarray(rpy, dtype=dtype).reshape(3)]
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]], dtype=dtype)
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]], dtype=dtype)
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], dtype=dtype)
    return rz @ ry @ rx


def rotation_matrix_to_rpy(rotation: np.ndarray) -> np.ndarray:
    """Convert a rotation matrix to URDF fixed-axis roll-pitch-yaw angles."""

    rotation = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
    pitch = np.arctan2(
        -rotation[2, 0],
        np.sqrt(rotation[0, 0] ** 2 + rotation[1, 0] ** 2),
    )
    roll = np.arctan2(rotation[2, 1], rotation[2, 2])
    yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
    return np.array([roll, pitch, yaw], dtype=np.float64)


def axis_angle_to_rotation_matrix(axis_angle: np.ndarray) -> np.ndarray:
    """Convert a three-dimensional rotation vector to a rotation matrix."""

    return sRot.from_rotvec(
        np.asarray(axis_angle, dtype=np.float64).reshape(3)
    ).as_matrix().astype(np.float64)


def rotation_matrix_to_axis_angle(rotation_matrix: np.ndarray) -> np.ndarray:
    """Convert a rotation matrix to a three-dimensional rotation vector."""

    return sRot.from_matrix(
        np.asarray(rotation_matrix, dtype=np.float64).reshape(3, 3)
    ).as_rotvec().astype(np.float64)
