"""Shared data contracts for single-frame ball detection."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

def _finite_array(value: Any, shape: tuple[int, ...], name: str) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"{name} must be a finite array with shape {shape}")
    return array.copy()


@dataclass(frozen=True)
class CameraModel:
    camera_id: str
    image_size: tuple[int, int]
    camera_matrix: np.ndarray
    distortion_coefficients: np.ndarray
    distortion_model: str
    T_world_camera: np.ndarray
    verified: bool = False

    def __post_init__(self) -> None:
        if not self.camera_id:
            raise ValueError("camera_id cannot be empty")
        if (
            len(self.image_size) != 2
            or min(self.image_size) <= 0
            or not all(isinstance(v, int) for v in self.image_size)
        ):
            raise ValueError("image_size must contain two positive integers")
        matrix = _finite_array(self.camera_matrix, (3, 3), "camera_matrix")
        if matrix[0, 0] <= 0 or matrix[1, 1] <= 0:
            raise ValueError("camera focal lengths must be positive")
        if not np.allclose(matrix[2], [0, 0, 1]):
            raise ValueError("camera_matrix last row must be [0, 0, 1]")
        distortion = np.asarray(self.distortion_coefficients, dtype=float).reshape(-1)
        if not np.isfinite(distortion).all():
            raise ValueError("distortion coefficients must be finite")
        pose = _finite_array(self.T_world_camera, (4, 4), "T_world_camera")
        if (
            not np.allclose(pose[3], [0, 0, 0, 1])
            or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(pose[:3, :3]), 1.0)
        ):
            raise ValueError("T_world_camera must be a right-handed rigid transform")
        if self.distortion_model not in {
            "pinhole",
            "plumb_bob",
            "rational_polynomial",
            "fisheye",
        }:
            raise ValueError(f"unsupported distortion model: {self.distortion_model}")
        if self.distortion_model == "fisheye" and distortion.size != 4:
            raise ValueError("fisheye distortion requires exactly four coefficients")
        object.__setattr__(self, "camera_matrix", matrix)
        object.__setattr__(self, "distortion_coefficients", distortion)
        object.__setattr__(self, "T_world_camera", pose)


@dataclass(frozen=True)
class Detection2D:
    timestamp_ns: int
    camera_id: str
    u: float
    v: float
    covariance_px: np.ndarray
    confidence: float = 1.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.timestamp_ns <= 0:
            raise ValueError("timestamp_ns must be positive")
        if not np.isfinite([self.u, self.v]).all():
            raise ValueError("detection coordinates must be finite")
        covariance = _finite_array(self.covariance_px, (2, 2), "covariance_px")
        if np.any(np.linalg.eigvalsh(covariance) <= 0):
            raise ValueError("pixel covariance must be positive definite")
        if not np.isfinite(self.confidence) or not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be in [0, 1]")
        object.__setattr__(self, "covariance_px", covariance)
