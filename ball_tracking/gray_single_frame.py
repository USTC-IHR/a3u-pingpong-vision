"""Single-frame localization for the gray reflective ball."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from .rgbd import RGBDCalibration, backproject_color_pixel
from .single_frame import (
    ROIBounds,
    SingleFrameEstimate,
    _ellipse_axes,
    _intensity_orientation,
    _shape_estimate,
    _visible_streak_extent,
)
from .types import Detection2D


@dataclass(frozen=True)
class GrayBallConfig:
    saturation_max: int = 45
    value_min: int = 90
    value_max: int = 195
    bgr_channel_spread_max: int = 38
    background_difference_min: float = 20.0
    min_area_px: float = 20.0
    max_area_px: float = 420.0
    min_width_px: int = 5
    max_width_px: int = 48
    min_height_px: int = 5
    max_height_px: int = 48
    max_aspect: float = 3.2
    min_fill_ratio: float = 0.30
    expected_core_radius_px: float = 5.0
    min_core_radius_px: float = 2.5
    max_core_radius_px: float = 11.0
    hough_param1: float = 60.0
    hough_param2: float = 10.0
    hough_min_radius_px: int = 3
    hough_max_radius_px: int = 12
    min_inner_gray_fraction: float = 0.45
    min_ring_blue_fraction: float = 0.35
    min_inner_background_difference: float = 15.0
    morphology_kernel_px: int = 3
    depth_patch_radius: int = 3
    systematic_3d_sigma_m: float = 0.004

    def __post_init__(self) -> None:
        if self.min_area_px <= 0 or self.max_area_px <= self.min_area_px:
            raise ValueError("invalid gray-ball area bounds")
        if self.max_aspect < 1:
            raise ValueError("max_aspect must be at least one")
        if not 0 < self.min_fill_ratio <= 1:
            raise ValueError("min_fill_ratio must be in (0, 1]")
        if self.background_difference_min < 0:
            raise ValueError("background_difference_min cannot be negative")


def _hough_choice(
    crop: np.ndarray,
    background_crop: np.ndarray | None,
    low_saturation_mask: np.ndarray,
    config: GrayBallConfig,
) -> tuple[dict, np.ndarray] | None:
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 1.0)
    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1.0,
        minDist=10,
        param1=config.hough_param1,
        param2=config.hough_param2,
        minRadius=config.hough_min_radius_px,
        maxRadius=config.hough_max_radius_px,
    )
    if circles is None:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    blue_table = (
        (hsv[:, :, 0] >= 90)
        & (hsv[:, :, 0] <= 135)
        & (hsv[:, :, 1] >= 60)
        & (hsv[:, :, 2] >= 35)
        & (hsv[:, :, 2] <= 210)
    )
    difference = (
        np.zeros(crop.shape[:2], dtype=np.float32)
        if background_crop is None
        else np.abs(
            crop.astype(np.int16) - background_crop.astype(np.int16)
        ).max(axis=2)
    )
    yy, xx = np.mgrid[: crop.shape[0], : crop.shape[1]]
    roi_center = np.array(
        [(crop.shape[1] - 1) / 2.0, (crop.shape[0] - 1) / 2.0],
        dtype=float,
    )
    choices = []
    for u, v, radius in circles[0]:
        distance_squared = (xx - u) ** 2 + (yy - v) ** 2
        inner = distance_squared <= (0.90 * radius) ** 2
        ring = (distance_squared >= (1.70 * radius) ** 2) & (
            distance_squared <= (3.00 * radius) ** 2
        )
        if np.count_nonzero(inner) < 8 or np.count_nonzero(ring) < 20:
            continue
        inner_gray_fraction = float(
            np.count_nonzero(low_saturation_mask & inner)
        ) / np.count_nonzero(inner)
        ring_blue_fraction = float(
            np.count_nonzero(blue_table & ring)
        ) / np.count_nonzero(ring)
        inner_difference = float(difference[inner].mean())
        if inner_gray_fraction < config.min_inner_gray_fraction:
            continue
        if ring_blue_fraction < config.min_ring_blue_fraction:
            continue
        if (
            background_crop is not None
            and inner_difference < config.min_inner_background_difference
        ):
            continue
        seed_distance = float(
            np.linalg.norm(np.array([u, v], dtype=float) - roi_center)
        )
        score = (
            seed_distance
            + 18.0 * (1.0 - inner_gray_fraction)
            + 16.0 * (1.0 - ring_blue_fraction)
            + 4.0 * abs(float(radius) - 6.0)
            - 0.08 * inner_difference
        )
        choices.append(
            (
                score,
                {
                    "u": float(u),
                    "v": float(v),
                    "radius": float(radius),
                    "inner_gray_fraction": inner_gray_fraction,
                    "ring_blue_fraction": ring_blue_fraction,
                    "inner_background_difference": inner_difference,
                    "seed_distance": seed_distance,
                    "score": score,
                },
            )
        )
    if not choices:
        return None
    _, metadata = min(choices, key=lambda item: item[0])
    u = metadata["u"]
    v = metadata["v"]
    radius = metadata["radius"]
    distance_squared = (xx - u) ** 2 + (yy - v) ** 2
    local_mask = (
        low_saturation_mask & (distance_squared <= (radius + 3.0) ** 2)
    ).astype(np.uint8)
    count, labels = cv2.connectedComponents(local_mask)
    if count <= 1:
        return None
    center_u = int(round(u))
    center_v = int(round(v))
    label = int(labels[center_v, center_u])
    if label == 0:
        nearest_distance = np.inf
        label = 0
        for component in range(1, count):
            ys, xs = np.where(labels == component)
            distance = float(
                np.min((xs - u) ** 2 + (ys - v) ** 2)
            )
            if distance < nearest_distance:
                nearest_distance = distance
                label = component
    if label == 0:
        return None
    component = (labels == label).astype(np.uint8)
    area = int(np.count_nonzero(component))
    if not config.min_area_px <= area <= config.max_area_px:
        return None
    thickness = cv2.distanceTransform(component, cv2.DIST_L2, 5)
    metadata["core_radius"] = float(thickness.max())
    return metadata, component


def _component_choice(
    mask: np.ndarray,
    roi_center: tuple[float, float],
    config: GrayBallConfig,
) -> tuple[np.ndarray, dict] | None:
    count, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
    choices = []
    for label in range(1, count):
        x, y, width, height, area = stats[label]
        if not config.min_area_px <= area <= config.max_area_px:
            continue
        if not config.min_width_px <= width <= config.max_width_px:
            continue
        if not config.min_height_px <= height <= config.max_height_px:
            continue
        aspect = max(width, height) / max(1, min(width, height))
        if aspect > config.max_aspect:
            continue
        fill = area / max(1, width * height)
        if fill < config.min_fill_ratio:
            continue
        center = centers[label]
        distance = float(
            math.hypot(
                center[0] - roi_center[0],
                center[1] - roi_center[1],
            )
        )
        component = (labels == label).astype(np.uint8)
        thickness = cv2.distanceTransform(component, cv2.DIST_L2, 5)
        peak = float(thickness.max())
        if not config.min_core_radius_px <= peak <= config.max_core_radius_px:
            continue
        score = (
            distance
            + 1.5 * abs(peak - config.expected_core_radius_px)
            + 4.0 * abs(aspect - 1.0)
            + 3.0 * abs(fill - 0.72)
        )
        choices.append(
            (
                score,
                label,
                component,
                {
                    "area": int(area),
                    "width": int(width),
                    "height": int(height),
                    "aspect": float(aspect),
                    "fill": float(fill),
                    "core_radius": peak,
                    "seed_distance": distance,
                },
            )
        )
    if not choices:
        return None
    _, _, component, metadata = min(choices, key=lambda item: item[0])
    return component, metadata


def localize_gray_ball_in_roi(
    image: np.ndarray,
    timestamp_ns: int,
    roi: ROIBounds,
    calibration: RGBDCalibration,
    depth_image: np.ndarray | None = None,
    background: np.ndarray | None = None,
    config: GrayBallConfig | None = None,
) -> SingleFrameEstimate:
    config = config or GrayBallConfig()
    if image is None or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("expected a BGR image")
    crop = image[roi.y_min : roi.y_max, roi.x_min : roi.x_max]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    spread = crop.max(axis=2).astype(np.int16) - crop.min(axis=2).astype(np.int16)
    mask = (
        (hsv[:, :, 1] <= config.saturation_max)
        & (hsv[:, :, 2] >= config.value_min)
        & (hsv[:, :, 2] <= config.value_max)
        & (spread <= config.bgr_channel_spread_max)
    ).astype(np.uint8)
    background_crop = None
    if background is not None:
        if background.shape != image.shape:
            raise ValueError("background shape must match the BGR image")
        background_crop = background[
            roi.y_min : roi.y_max,
            roi.x_min : roi.x_max,
        ]
        difference = np.abs(
            crop.astype(np.int16) - background_crop.astype(np.int16)
        ).max(axis=2)
        mask &= (difference >= config.background_difference_min).astype(np.uint8)
    if config.morphology_kernel_px > 1:
        kernel = np.ones(
            (config.morphology_kernel_px, config.morphology_kernel_px),
            dtype=np.uint8,
        )
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    hough_choice = _hough_choice(
        crop,
        background_crop,
        mask,
        config,
    )
    if hough_choice is not None:
        component_metadata, component = hough_choice
        component_metadata["detection_method"] = "hough_gray_circle"
    else:
        choice = _component_choice(
            mask,
            (roi.width / 2.0 - 0.5, roi.height / 2.0 - 0.5),
            config,
        )
        if choice is None:
            raise ValueError("no gray ball-like component found in ROI")
        component, component_metadata = choice
        component_metadata["detection_method"] = "connected_component"
    pixel, angle, major, minor, area, fill_ratio = _shape_estimate(component, roi)
    blur_length = max(0.0, major - minor)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    center_local = pixel - np.array([roi.x_min, roi.y_min])
    intensity_orientation = _intensity_orientation(gray, component, center_local)
    if intensity_orientation is None:
        intensity_orientation = angle
        disagreement_deg = 180.0
    else:
        disagreement_deg = abs(
            math.degrees(
                math.atan2(
                    math.sin(angle - intensity_orientation),
                    math.cos(angle - intensity_orientation),
                )
            )
        )
    orientation_reliable = (
        blur_length >= 5.0
        and disagreement_deg <= 8.0
        and component_metadata["core_radius"] >= 3.0
    )
    visible_extent = _visible_streak_extent(
        component,
        center_local,
        angle,
        minor,
    )
    if visible_extent is None:
        visible_extent = major
        length_ratio = 1.0
        length_reliable = False
    else:
        length_ratio = visible_extent / max(major, 1e-6)
        length_reliable = (
            orientation_reliable
            and 0.65 <= length_ratio <= 1.60
            and visible_extent >= 0.90 * minor
        )
    if length_reliable:
        major = visible_extent
        blur_length = max(0.0, major - minor)
    sigma_major = (
        0.60
        + 0.06 * blur_length
        + 0.10 * max(
            0.0,
            abs(component_metadata["core_radius"] - config.expected_core_radius_px),
        )
    )
    sigma_minor = 0.60 + 0.012 * minor
    rotation = np.array(
        [
            [math.cos(angle), -math.sin(angle)],
            [math.sin(angle), math.cos(angle)],
        ]
    )
    covariance_px = (
        rotation @ np.diag([sigma_major**2, sigma_minor**2]) @ rotation.T
    )
    covariance_major, covariance_minor, covariance_angle = _ellipse_axes(
        covariance_px,
        confidence_95=False,
    )
    pixel_error_major, pixel_error_minor, _ = _ellipse_axes(
        covariance_px,
        confidence_95=True,
    )
    object_values = crop[component > 0]
    ring_mask = cv2.dilate(component, np.ones((9, 9), np.uint8)) - component
    ring_values = gray[ring_mask > 0]
    object_mean = float(object_values.mean())
    ring_median = float(np.median(ring_values)) if ring_values.size else 0.0
    contrast = float(np.clip((object_mean - ring_median) / 128.0, 0.0, 1.0))
    confidence = float(
        np.clip(
            0.35
            + 0.30 * fill_ratio
            + 0.20 * min(area / 150.0, 1.0)
            + 0.15 * min(component_metadata["core_radius"] / 6.0, 1.0),
            0.05,
            1.0,
        )
    )
    detection = Detection2D(
        timestamp_ns=timestamp_ns,
        camera_id=calibration.color.camera_id,
        u=float(pixel[0]),
        v=float(pixel[1]),
        covariance_px=covariance_px,
        confidence=confidence,
        metadata=component_metadata,
    )
    depth_sample = None
    position_3d = None
    covariance_3d = None
    error_1sigma = None
    error_95 = None
    failure_reason = None
    if depth_image is not None:
        try:
            observation = backproject_color_pixel(
                detection,
                depth_image,
                calibration,
                patch_radius=config.depth_patch_radius,
            )
        except ValueError as exc:
            failure_reason = str(exc)
        else:
            depth_sample = observation.depth
            position_3d = observation.position
            covariance_3d = observation.covariance.copy()
            covariance_3d += (
                np.eye(3) * config.systematic_3d_sigma_m**2
            )
            eigenvalues = np.linalg.eigvalsh(covariance_3d)
            error_1sigma = float(
                math.sqrt(max(float(np.trace(covariance_3d)), 0.0))
            )
            error_95 = float(
                math.sqrt(7.8147 * max(float(eigenvalues[-1]), 0.0))
            )
    else:
        failure_reason = "depth image not provided"
    return SingleFrameEstimate(
        timestamp_ns=timestamp_ns,
        frame_id=calibration.frame_id,
        u=float(pixel[0]),
        v=float(pixel[1]),
        covariance_px=covariance_px,
        sigma_major_px=sigma_major,
        sigma_minor_px=sigma_minor,
        covariance_major_px=covariance_major,
        covariance_minor_px=covariance_minor,
        pixel_error_95_major_px=pixel_error_major,
        pixel_error_95_minor_px=pixel_error_minor,
        orientation_rad=covariance_angle,
        orientation_reference_rad=float(intensity_orientation),
        orientation_disagreement_deg=float(disagreement_deg),
        orientation_residual_deg=float(disagreement_deg),
        orientation_sigma_deg=1.0 if orientation_reliable else 30.0,
        orientation_95_deg=1.96 if orientation_reliable else 58.8,
        orientation_reliable=bool(orientation_reliable),
        streak_major_px=major,
        streak_minor_px=minor,
        streak_extent_px=visible_extent,
        streak_length_ratio=length_ratio,
        length_reliable=length_reliable,
        blur_length_px=blur_length,
        area_px=area,
        fill_ratio=fill_ratio,
        contrast=contrast,
        confidence_2d=confidence,
        center_shift_px=float(np.linalg.norm(pixel - np.asarray(roi.center))),
        depth=depth_sample,
        position_3d=position_3d,
        covariance_3d=covariance_3d,
        error_1sigma_m=error_1sigma,
        error_95_m=error_95,
        failure_reason=failure_reason,
    )
