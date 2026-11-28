"""RGB-D calibration, depth sampling, and pixel backprojection."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from .types import CameraModel, Detection2D


@dataclass(frozen=True)
class DepthSample:
    depth_m: float
    sigma_m: float
    valid_ratio: float
    sample_count: int


@dataclass(frozen=True)
class RGBDCalibration:
    frame_id: str
    color: CameraModel
    depth: CameraModel
    depth_scale_m: float
    depth_aligned_to_color: bool
    depth_scale_verified: bool
    source: str

    def __post_init__(self) -> None:
        if self.depth_scale_m <= 0:
            raise ValueError("depth_scale_m must be positive")


@dataclass(frozen=True)
class RGBDObservation:
    timestamp_ns: int
    frame_id: str
    position: np.ndarray
    covariance: np.ndarray
    detection: Detection2D
    depth: DepthSample


def _intrinsics(payload: dict) -> tuple[np.ndarray, np.ndarray, int, int, int]:
    fx = float(payload["fx"])
    fy = float(payload["fy"])
    cx = float(payload["ppx"])
    cy = float(payload["ppy"])
    matrix = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=float)
    distortion = np.asarray(payload.get("coeffs", []), dtype=float).reshape(-1)
    return (
        matrix,
        distortion,
        int(payload["width"]),
        int(payload["height"]),
        int(payload.get("distortion_model", 0)),
    )


def load_d457_calibration(
    path: str | Path,
    depth_scale_m: float = 0.001,
    depth_aligned_to_color: bool = True,
    depth_scale_verified: bool = False,
) -> RGBDCalibration:
    source = str(Path(path).resolve())
    payload = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("D457 camera info must be a YAML object")
    color_k, color_d, color_w, color_h, color_model = _intrinsics(
        payload["color_intrinsics"]
    )
    depth_k, depth_d, depth_w, depth_h, depth_model = _intrinsics(
        payload["depth_intrinsics"]
    )
    if color_model == 0 or depth_model == 0:
        raise ValueError("unsupported D457 distortion model")
    translation_m = (
        np.asarray(payload["depth_to_color"]["translation"], dtype=float) / 1000.0
    )
    rotation = np.asarray(
        payload["depth_to_color"]["rotation"], dtype=float
    ).reshape(3, 3)
    transform_color_depth = np.eye(4)
    transform_color_depth[:3, :3] = rotation
    transform_color_depth[:3, 3] = translation_m
    if not np.allclose(
        rotation.T @ rotation, np.eye(3), atol=1e-5
    ) or not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-6):
        raise ValueError("invalid D457 depth-to-color rotation")
    transform_world_depth = np.linalg.inv(transform_color_depth)
    color = CameraModel(
        camera_id="D457_color",
        image_size=(color_w, color_h),
        camera_matrix=color_k,
        distortion_coefficients=color_d,
        distortion_model="pinhole",
        T_world_camera=np.eye(4),
        verified=False,
    )
    depth = CameraModel(
        camera_id="D457_depth",
        image_size=(depth_w, depth_h),
        camera_matrix=depth_k,
        distortion_coefficients=depth_d,
        distortion_model="pinhole",
        T_world_camera=transform_world_depth,
        verified=False,
    )
    return RGBDCalibration(
        frame_id="D457_color_optical",
        color=color,
        depth=depth,
        depth_scale_m=depth_scale_m,
        depth_aligned_to_color=depth_aligned_to_color,
        depth_scale_verified=depth_scale_verified,
        source=source,
    )


def sample_depth_patch(
    depth_image: np.ndarray,
    pixel: tuple[float, float] | np.ndarray,
    depth_scale_m: float,
    radius: int = 3,
    min_valid_ratio: float = 0.35,
) -> DepthSample:
    depth_image = np.asarray(depth_image)
    if depth_image.ndim != 2 or not np.issubdtype(depth_image.dtype, np.number):
        raise ValueError("depth image must be a 2D numeric array")
    if depth_scale_m <= 0:
        raise ValueError("depth_scale_m must be positive")
    if radius < 0:
        raise ValueError("radius cannot be negative")
    u, v = (int(round(value)) for value in pixel)
    h, w = depth_image.shape
    if not (0 <= u < w and 0 <= v < h):
        raise ValueError("pixel outside depth image")
    patch = depth_image[
        max(0, v - radius) : min(h, v + radius + 1),
        max(0, u - radius) : min(w, u + radius + 1),
    ]
    valid = patch[patch > 0].astype(float)
    ratio = valid.size / max(patch.size, 1)
    if ratio < min_valid_ratio or valid.size == 0:
        raise ValueError(f"depth patch is too sparse: {valid.size}/{patch.size}")
    raw_depth = float(np.median(valid))
    mad = float(np.median(np.abs(valid - raw_depth)))
    sigma_raw = max(1.0, 1.4826 * mad) / np.sqrt(valid.size)
    return DepthSample(
        depth_m=raw_depth * depth_scale_m,
        sigma_m=max(sigma_raw * depth_scale_m, depth_scale_m / np.sqrt(valid.size)),
        valid_ratio=float(ratio),
        sample_count=int(valid.size),
    )


def backproject_color_pixel(
    detection: Detection2D,
    depth_image: np.ndarray,
    calibration: RGBDCalibration,
    patch_radius: int = 3,
) -> RGBDObservation:
    if not calibration.depth_aligned_to_color:
        raise ValueError(
            "depth is not marked aligned to color; per-pixel RGB-D fusion is disabled"
        )
    if detection.camera_id not in ("D457_color", calibration.color.camera_id):
        raise ValueError("detection camera_id does not match RGB-D color camera")
    depth = sample_depth_patch(
        depth_image,
        (detection.u, detection.v),
        calibration.depth_scale_m,
        radius=patch_radius,
    )
    k = calibration.color.camera_matrix
    z = depth.depth_m
    x = (detection.u - k[0, 2]) / k[0, 0] * z
    y = (detection.v - k[1, 2]) / k[1, 1] * z
    point_camera = np.array([x, y, z], dtype=float)
    jacobian = np.array(
        [
            [z / k[0, 0], 0.0, (detection.u - k[0, 2]) / k[0, 0]],
            [0.0, z / k[1, 1], (detection.v - k[1, 2]) / k[1, 1]],
            [0.0, 0.0, 1.0],
        ],
        dtype=float,
    )
    input_covariance = np.zeros((3, 3), dtype=float)
    input_covariance[:2, :2] = detection.covariance_px
    input_covariance[2, 2] = depth.sigma_m**2
    covariance = jacobian @ input_covariance @ jacobian.T
    covariance = (
        calibration.color.T_world_camera[:3, :3]
        @ covariance
        @ calibration.color.T_world_camera[:3, :3].T
    )
    covariance += np.eye(3) * 1e-10
    point_world = (
        calibration.color.T_world_camera[:3, :3] @ point_camera
        + calibration.color.T_world_camera[:3, 3]
    )
    return RGBDObservation(
        timestamp_ns=detection.timestamp_ns,
        frame_id=calibration.frame_id,
        position=point_world,
        covariance=covariance,
        detection=detection,
        depth=depth,
    )
