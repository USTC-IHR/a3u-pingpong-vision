"""Single-frame comparison between visual observations and Mocap references."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class MocapTrack:
    timestamps_ns: np.ndarray
    positions_m: np.ndarray

    def __post_init__(self) -> None:
        timestamps = np.asarray(self.timestamps_ns, dtype=np.int64).reshape(-1)
        positions = np.asarray(self.positions_m, dtype=float)
        if positions.shape != (len(timestamps), 3):
            raise ValueError("positions_m must have shape (N, 3)")
        if len(timestamps) < 2:
            raise ValueError("at least two Mocap samples are required")
        if np.any(np.diff(timestamps) <= 0):
            raise ValueError("Mocap timestamps must be strictly increasing")
        if not np.isfinite(positions).all():
            raise ValueError("Mocap positions must be finite")
        object.__setattr__(self, "timestamps_ns", timestamps)
        object.__setattr__(self, "positions_m", positions)

    def interpolate(
        self,
        timestamp_ns: float,
        max_gap_s: float,
    ) -> np.ndarray | None:
        if max_gap_s <= 0:
            raise ValueError("max_gap_s must be positive")
        index = int(np.searchsorted(self.timestamps_ns, timestamp_ns))
        if index == 0:
            if float(timestamp_ns) == float(self.timestamps_ns[0]):
                return self.positions_m[0].copy()
            return None
        if index == len(self.timestamps_ns):
            if float(timestamp_ns) == float(self.timestamps_ns[-1]):
                return self.positions_m[-1].copy()
            return None
        before_ns = int(self.timestamps_ns[index - 1])
        after_ns = int(self.timestamps_ns[index])
        gap_ns = after_ns - before_ns
        if gap_ns <= 0 or gap_ns > max_gap_s * 1e9:
            return None
        weight = (float(timestamp_ns) - before_ns) / float(gap_ns)
        return (
            self.positions_m[index - 1] * (1.0 - weight)
            + self.positions_m[index] * weight
        )


@dataclass(frozen=True)
class MocapPairError:
    timestamp_ns: int
    mocap_timestamp_ns: int
    world_m: np.ndarray
    camera_m: np.ndarray
    projected_uv: np.ndarray
    visual_uv: np.ndarray
    pixel_error_px: np.ndarray
    pixel_error_norm_px: float
    covered_by_visual_95: bool
    visual_camera_m: np.ndarray | None
    position_error_m: np.ndarray | None
    position_error_norm_m: float | None


def transform_world_to_camera(
    world_m: np.ndarray,
    rotation_world_to_camera: np.ndarray,
    translation_world_to_camera_m: np.ndarray,
) -> np.ndarray:
    rotation = np.asarray(rotation_world_to_camera, dtype=float)
    translation = np.asarray(translation_world_to_camera_m, dtype=float)
    if rotation.shape != (3, 3):
        raise ValueError("rotation_world_to_camera must have shape (3, 3)")
    if translation.shape != (3,):
        raise ValueError("translation_world_to_camera_m must have shape (3,)")
    return rotation @ np.asarray(world_m, dtype=float).reshape(3) + translation


def project_camera_point(
    camera_m: np.ndarray,
    camera_matrix: np.ndarray,
    distortion_coefficients: np.ndarray,
) -> np.ndarray | None:
    camera = np.asarray(camera_m, dtype=float).reshape(3)
    if camera[2] <= 0.1 or not np.isfinite(camera).all():
        return None
    projected, _ = cv2.projectPoints(
        camera.reshape(1, 1, 3),
        np.zeros(3),
        np.zeros(3),
        np.asarray(camera_matrix, dtype=float),
        np.asarray(distortion_coefficients, dtype=float),
    )
    pixel = projected.reshape(2)
    return pixel if np.isfinite(pixel).all() else None


def compare_mocap_pair(
    timestamp_ns: int,
    mocap_timestamp_ns: int,
    world_m: np.ndarray,
    visual_uv: np.ndarray,
    visual_covariance_px: np.ndarray,
    rotation_world_to_camera: np.ndarray,
    translation_world_to_camera_m: np.ndarray,
    camera_matrix: np.ndarray,
    distortion_coefficients: np.ndarray,
    visual_camera_m: np.ndarray | None = None,
) -> MocapPairError | None:
    camera = transform_world_to_camera(
        world_m,
        rotation_world_to_camera,
        translation_world_to_camera_m,
    )
    projected = project_camera_point(
        camera,
        camera_matrix,
        distortion_coefficients,
    )
    if projected is None:
        return None
    covariance = np.asarray(visual_covariance_px, dtype=float)
    if covariance.shape != (2, 2) or np.any(np.linalg.eigvalsh(covariance) <= 0):
        raise ValueError("visual_covariance_px must be positive definite 2x2")
    visual = np.asarray(visual_uv, dtype=float).reshape(2)
    pixel_error = visual - projected
    squared_norm = float(pixel_error @ np.linalg.solve(covariance, pixel_error))
    position_error = None
    position_error_norm = None
    if visual_camera_m is not None:
        position_error = np.asarray(visual_camera_m, dtype=float).reshape(3) - camera
        position_error_norm = float(np.linalg.norm(position_error))
    return MocapPairError(
        timestamp_ns=int(timestamp_ns),
        mocap_timestamp_ns=int(mocap_timestamp_ns),
        world_m=np.asarray(world_m, dtype=float).reshape(3).copy(),
        camera_m=camera,
        projected_uv=projected,
        visual_uv=visual,
        pixel_error_px=pixel_error,
        pixel_error_norm_px=float(np.linalg.norm(pixel_error)),
        covered_by_visual_95=bool(squared_norm <= 5.991),
        visual_camera_m=(
            None
            if visual_camera_m is None
            else np.asarray(visual_camera_m, dtype=float).reshape(3).copy()
        ),
        position_error_m=position_error,
        position_error_norm_m=position_error_norm,
    )


def percentile_stats(values: list[float]) -> dict:
    if not values:
        return {
            "n": 0,
            "mean": None,
            "rms": None,
            "p50": None,
            "p95": None,
            "max": None,
        }
    array = np.asarray(values, dtype=float)
    return {
        "n": int(len(array)),
        "mean": float(array.mean()),
        "rms": float(math.sqrt(float(np.mean(array**2)))),
        "p50": float(np.quantile(array, 0.50)),
        "p95": float(np.quantile(array, 0.95)),
        "max": float(array.max()),
    }
