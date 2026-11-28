"""Single-frame ping-pong ball localization with uncertainty."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from .detector import HSVRange
from .rgbd import DepthSample, RGBDCalibration, backproject_color_pixel
from .types import Detection2D


@dataclass(frozen=True)
class ROIBounds:
    x_min: int
    y_min: int
    x_max: int
    y_max: int

    def __post_init__(self) -> None:
        if self.x_max <= self.x_min or self.y_max <= self.y_min:
            raise ValueError("ROI must have positive width and height")

    @classmethod
    def around(
        cls,
        u: float,
        v: float,
        radius: int,
        image_width: int,
        image_height: int,
    ) -> "ROIBounds":
        if radius <= 0:
            raise ValueError("ROI radius must be positive")
        return cls(
            max(0, int(round(u)) - radius),
            max(0, int(round(v)) - radius),
            min(image_width, int(round(u)) + radius + 1),
            min(image_height, int(round(v)) + radius + 1),
        )

    @property
    def width(self) -> int:
        return self.x_max - self.x_min

    @property
    def height(self) -> int:
        return self.y_max - self.y_min

    @property
    def center(self) -> tuple[float, float]:
        return (
            (self.x_min + self.x_max - 1) / 2.0,
            (self.y_min + self.y_max - 1) / 2.0,
        )


@dataclass(frozen=True)
class SingleFrameConfig:
    ranges: tuple[HSVRange, ...] = (
        HSVRange((0, 0, 140), (179, 150, 255)),
        HSVRange((5, 90, 100), (30, 255, 255)),
    )
    morphology_kernel_px: int = 3
    min_area_px: float = 20.0
    max_area_px: float = 5000.0
    min_fill_ratio: float = 0.20
    max_roi_distance_fraction: float = 0.75
    max_center_shift_px: float = 25.0
    thickness_search_fraction: float = 0.40
    local_radius_scale: float = 2.0
    base_center_sigma_px: float = 0.60
    cross_sigma_fraction: float = 0.010
    along_sigma_fraction: float = 0.050
    depth_patch_radius: int = 4
    min_depth_valid_ratio: float = 0.25
    systematic_3d_sigma_m: float = 0.003
    min_blur_orientation_px: float = 6.0
    max_orientation_disagreement_deg: float = 5.0
    base_orientation_sigma_deg: float = 0.75

    def __post_init__(self) -> None:
        if not self.ranges:
            raise ValueError("at least one HSV range is required")
        if self.min_area_px <= 0 or self.max_area_px <= self.min_area_px:
            raise ValueError("invalid component area bounds")
        if not 0 < self.min_fill_ratio <= 1:
            raise ValueError("min_fill_ratio must be in (0, 1]")
        if not 0 < self.max_roi_distance_fraction <= 1:
            raise ValueError("max_roi_distance_fraction must be in (0, 1]")
        if self.max_center_shift_px <= 0:
            raise ValueError("max_center_shift_px must be positive")
        if not 0 < self.thickness_search_fraction <= 1:
            raise ValueError("thickness_search_fraction must be in (0, 1]")
        if self.local_radius_scale <= 1:
            raise ValueError("local_radius_scale must exceed one")
        if self.base_center_sigma_px <= 0:
            raise ValueError("base_center_sigma_px must be positive")
        if self.systematic_3d_sigma_m < 0:
            raise ValueError("systematic_3d_sigma_m cannot be negative")
        if self.min_blur_orientation_px < 0:
            raise ValueError("min_blur_orientation_px cannot be negative")
        if self.max_orientation_disagreement_deg <= 0:
            raise ValueError("max_orientation_disagreement_deg must be positive")
        if self.base_orientation_sigma_deg <= 0:
            raise ValueError("base_orientation_sigma_deg must be positive")


@dataclass(frozen=True)
class SingleFrameEstimate:
    timestamp_ns: int
    frame_id: str
    u: float
    v: float
    covariance_px: np.ndarray
    sigma_major_px: float
    sigma_minor_px: float
    covariance_major_px: float
    covariance_minor_px: float
    pixel_error_95_major_px: float
    pixel_error_95_minor_px: float
    orientation_rad: float
    orientation_reference_rad: float
    orientation_disagreement_deg: float
    orientation_residual_deg: float
    orientation_sigma_deg: float
    orientation_95_deg: float
    orientation_reliable: bool
    streak_major_px: float
    streak_minor_px: float
    streak_extent_px: float
    streak_length_ratio: float
    length_reliable: bool
    blur_length_px: float
    area_px: float
    fill_ratio: float
    contrast: float
    confidence_2d: float
    center_shift_px: float
    depth: DepthSample | None
    position_3d: np.ndarray | None
    covariance_3d: np.ndarray | None
    error_1sigma_m: float | None
    error_95_m: float | None
    failure_reason: str | None

    def to_dict(self) -> dict:
        return {
            "timestamp_ns": self.timestamp_ns,
            "frame_id": self.frame_id,
            "u": self.u,
            "v": self.v,
            "covariance_px": self.covariance_px.tolist(),
            "sigma_major_px": self.sigma_major_px,
            "sigma_minor_px": self.sigma_minor_px,
            "covariance_major_px": self.covariance_major_px,
            "covariance_minor_px": self.covariance_minor_px,
            "pixel_error_95_major_px": self.pixel_error_95_major_px,
            "pixel_error_95_minor_px": self.pixel_error_95_minor_px,
            "orientation_rad": self.orientation_rad,
            "orientation_reference_rad": self.orientation_reference_rad,
            "orientation_disagreement_deg": self.orientation_disagreement_deg,
            "orientation_residual_deg": self.orientation_residual_deg,
            "orientation_sigma_deg": self.orientation_sigma_deg,
            "orientation_95_deg": self.orientation_95_deg,
            "orientation_reliable": self.orientation_reliable,
            "streak_major_px": self.streak_major_px,
            "streak_minor_px": self.streak_minor_px,
            "streak_extent_px": self.streak_extent_px,
            "streak_length_ratio": self.streak_length_ratio,
            "length_reliable": self.length_reliable,
            "blur_length_px": self.blur_length_px,
            "area_px": self.area_px,
            "fill_ratio": self.fill_ratio,
            "contrast": self.contrast,
            "confidence_2d": self.confidence_2d,
            "center_shift_px": self.center_shift_px,
            "depth_m": None if self.depth is None else self.depth.depth_m,
            "depth_sigma_m": None if self.depth is None else self.depth.sigma_m,
            "depth_valid_ratio": (
                None if self.depth is None else self.depth.valid_ratio
            ),
            "position_3d_m": (
                None if self.position_3d is None else self.position_3d.tolist()
            ),
            "covariance_3d": (
                None if self.covariance_3d is None else self.covariance_3d.tolist()
            ),
            "error_1sigma_m": self.error_1sigma_m,
            "error_95_m": self.error_95_m,
            "failure_reason": self.failure_reason,
        }


def _mask_from_ranges(hsv: np.ndarray, ranges: tuple[HSVRange, ...]) -> np.ndarray:
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for item in ranges:
        mask = cv2.bitwise_or(
            mask,
            cv2.inRange(
                hsv,
                np.asarray(item.lower, dtype=np.uint8),
                np.asarray(item.upper, dtype=np.uint8),
            ),
        )
    return mask


def _choose_component(
    mask: np.ndarray,
    roi_center: tuple[float, float],
    config: SingleFrameConfig,
) -> np.ndarray:
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(mask)
    candidates = []
    search_radius = config.thickness_search_fraction * min(mask.shape)
    yy, xx = np.mgrid[: mask.shape[0], : mask.shape[1]]
    center_distance = np.hypot(xx - roi_center[0], yy - roi_center[1])
    center_search = center_distance <= search_radius
    max_distance = config.max_roi_distance_fraction * min(mask.shape)
    for label in range(1, count):
        area = float(stats[label, cv2.CC_STAT_AREA])
        if not config.min_area_px <= area <= config.max_area_px:
            continue
        u, v = centroids[label]
        distance = float(np.linalg.norm(np.array([u, v]) - roi_center))
        if distance > max_distance:
            continue
        component = (labels == label).astype(np.uint8)
        thickness = cv2.distanceTransform(component, cv2.DIST_L2, 5)
        thickness[~center_search] = 0.0
        peak_value = float(np.max(thickness))
        if peak_value < 2.0:
            continue
        support = thickness >= 0.90 * peak_value
        peak_score = thickness - 0.15 * center_distance
        peak_score[~support] = -np.inf
        peak_flat = int(np.argmax(peak_score))
        peak_v, peak_u = np.unravel_index(peak_flat, thickness.shape)
        peak_distance = float(
            np.hypot(peak_u - roi_center[0], peak_v - roi_center[1])
        )
        score = peak_distance + 5.0 * max(0.0, 6.0 - peak_value) - 0.5 * peak_value
        candidates.append((score, label, peak_u, peak_v, peak_value))
    if not candidates:
        raise ValueError("no ball-like component found in ROI")
    _, label, peak_u, peak_v, peak_value = min(candidates)
    local_radius = max(10.0, config.local_radius_scale * peak_value)
    distance_from_peak = np.hypot(xx - peak_u, yy - peak_v)
    local_mask = ((labels == label) & (distance_from_peak <= local_radius)).astype(
        np.uint8
    )
    local_count, local_labels, _, _ = cv2.connectedComponentsWithStats(local_mask)
    peak_label = int(local_labels[peak_v, peak_u])
    if peak_label == 0:
        local_thickness = cv2.distanceTransform(local_mask, cv2.DIST_L2, 5)
        peak_v, peak_u = np.unravel_index(
            int(np.argmax(local_thickness)), local_thickness.shape
        )
        peak_label = int(local_labels[peak_v, peak_u])
    if peak_label == 0:
        raise ValueError("cannot isolate thick component near ROI center")
    return local_labels == peak_label


def _shape_estimate(
    component: np.ndarray,
    roi: ROIBounds,
) -> tuple[np.ndarray, float, float, float, float, float]:
    component_u8 = component.astype(np.uint8)
    moments = cv2.moments(component_u8, binaryImage=True)
    if moments["m00"] <= 1e-9:
        raise ValueError("empty component")
    u_local = moments["m10"] / moments["m00"]
    v_local = moments["m01"] / moments["m00"]
    covariance = np.array(
        [
            [moments["mu20"] / moments["m00"], moments["mu11"] / moments["m00"]],
            [moments["mu11"] / moments["m00"], moments["mu02"] / moments["m00"]],
        ],
        dtype=float,
    )
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = np.maximum(eigenvalues[order], 1e-6)
    major_vector = eigenvectors[:, order[0]]
    minor_vector = eigenvectors[:, order[1]]
    angle = math.atan2(float(major_vector[1]), float(major_vector[0]))
    major = 4.0 * math.sqrt(float(eigenvalues[0]))
    minor = 4.0 * math.sqrt(float(eigenvalues[1]))
    distance = cv2.distanceTransform(component_u8, cv2.DIST_L2, 5)
    peak = float(np.max(distance))
    if peak <= 0:
        center = np.array(
            [moments["m10"] / moments["m00"], moments["m01"] / moments["m00"]]
        )
    else:
        ys, xs = np.where(distance >= 0.90 * peak)
        points = np.column_stack([xs, ys]).astype(float)
        projections_major = points @ major_vector
        projections_minor = points @ minor_vector
        center = (
            0.5
            * (
                float(np.min(projections_major))
                + float(np.max(projections_major))
            )
            * major_vector
            + 0.5
            * (
                float(np.min(projections_minor))
                + float(np.max(projections_minor))
            )
            * minor_vector
        )
    contours, _ = cv2.findContours(
        component_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    contour = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(contour))
    ellipse_area = math.pi * major * minor / 4.0
    fill_ratio = float(np.clip(area / max(ellipse_area, 1e-9), 0.0, 1.0))
    return (
        np.array([center[0] + roi.x_min, center[1] + roi.y_min]),
        angle,
        major,
        minor,
        area,
        fill_ratio,
    )


def _ellipse_axes(covariance_px: np.ndarray, confidence_95: bool) -> tuple[float, float, float]:
    values, vectors = np.linalg.eigh(covariance_px)
    order = np.argsort(values)[::-1]
    values = values[order]
    vectors = vectors[:, order]
    multiplier = math.sqrt(5.991) if confidence_95 else 1.0
    angle = math.atan2(float(vectors[1, 0]), float(vectors[0, 0]))
    return (
        float(multiplier * math.sqrt(max(values[0], 0.0))),
        float(multiplier * math.sqrt(max(values[1], 0.0))),
        angle,
    )


def _angle_difference(first: float, second: float) -> float:
    return math.atan2(math.sin(first - second), math.cos(first - second))


def _intensity_orientation(
    gray: np.ndarray,
    component: np.ndarray,
    center: np.ndarray,
) -> float | None:
    ys, xs = np.where(component > 0)
    if len(xs) < 6:
        return None
    background_values = gray[component == 0]
    if background_values.size == 0:
        return None
    background = float(np.median(background_values))
    residual = np.maximum(gray[ys, xs].astype(float) - background, 0.0)
    weights = residual * residual
    if float(weights.sum()) <= 1e-9:
        return None
    points = np.column_stack([xs, ys]).astype(float) - center
    covariance = np.cov(points, rowvar=False, aweights=weights, bias=True)
    if not np.isfinite(covariance).all():
        return None
    values, vectors = np.linalg.eigh(covariance)
    major = vectors[:, int(np.argmax(values))]
    return math.atan2(float(major[1]), float(major[0]))


def _visible_streak_extent(
    component: np.ndarray,
    center: np.ndarray,
    angle: float,
    minor_axis_px: float,
) -> float | None:
    ys, xs = np.where(component > 0)
    if len(xs) < 10:
        return None
    axis = np.array([math.cos(angle), math.sin(angle)], dtype=float)
    normal = np.array([-axis[1], axis[0]], dtype=float)
    points = np.column_stack([xs, ys]).astype(float) - center
    along = points @ axis
    across = points @ normal
    corridor = np.abs(across) <= max(4.0, 0.75 * minor_axis_px)
    projections = along[corridor]
    if len(projections) < 10:
        return None
    return float(
        np.percentile(projections, 98) - np.percentile(projections, 2)
    )


def localize_ball_in_roi(
    image: np.ndarray,
    timestamp_ns: int,
    roi: ROIBounds,
    calibration: RGBDCalibration,
    depth_image: np.ndarray | None = None,
    config: SingleFrameConfig | None = None,
) -> SingleFrameEstimate:
    config = config or SingleFrameConfig()
    if image is None or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("expected a BGR image")
    h, w = image.shape[:2]
    if roi.x_min < 0 or roi.y_min < 0 or roi.x_max > w or roi.y_max > h:
        raise ValueError("ROI is outside the image")
    hsv = cv2.cvtColor(image[roi.y_min : roi.y_max, roi.x_min : roi.x_max], cv2.COLOR_BGR2HSV)
    mask = _mask_from_ranges(hsv, config.ranges)
    if config.morphology_kernel_px > 1:
        kernel = np.ones(
            (config.morphology_kernel_px, config.morphology_kernel_px),
            dtype=np.uint8,
        )
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    center_local = (roi.width / 2.0 - 0.5, roi.height / 2.0 - 0.5)
    component = _choose_component(mask, center_local, config)
    (
        pixel,
        angle,
        major,
        minor,
        area,
        fill_ratio,
    ) = _shape_estimate(component, roi)
    component = component.astype(np.uint8)
    blur_length = max(0.0, major - minor)
    center_shift = float(np.linalg.norm(pixel - np.asarray(roi.center)))
    if center_shift > config.max_center_shift_px:
        raise ValueError(
            f"candidate center shifted {center_shift:.2f}px from ROI center"
        )
    gray = cv2.cvtColor(image[roi.y_min : roi.y_max, roi.x_min : roi.x_max], cv2.COLOR_BGR2GRAY)
    center_local = pixel - np.array([roi.x_min, roi.y_min])
    intensity_orientation = _intensity_orientation(gray, component, center_local)
    if intensity_orientation is None:
        intensity_orientation = angle
        orientation_disagreement_deg = 180.0
    else:
        orientation_disagreement_deg = abs(
            math.degrees(_angle_difference(angle, intensity_orientation))
        )
    orientation_reliable = (
        blur_length >= config.min_blur_orientation_px
        and orientation_disagreement_deg
        <= config.max_orientation_disagreement_deg
    )
    if orientation_reliable:
        angle = angle + 0.5 * _angle_difference(
            intensity_orientation, angle
        )
        angle = math.atan2(math.sin(angle), math.cos(angle))
        orientation_residual_deg = abs(
            math.degrees(_angle_difference(angle, intensity_orientation))
        )
        orientation_sigma_deg = max(
            config.base_orientation_sigma_deg,
            orientation_residual_deg,
        )
    else:
        orientation_residual_deg = orientation_disagreement_deg
        orientation_sigma_deg = 30.0
    orientation_95_deg = min(90.0, 1.96 * orientation_sigma_deg)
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
    object_values = gray[component > 0]
    ring_mask = cv2.dilate(component, np.ones((9, 9), np.uint8)) - component
    ring_values = gray[ring_mask > 0]
    object_mean = float(np.mean(object_values))
    ring_mean = float(np.median(ring_values)) if ring_values.size else 0.0
    contrast = float(np.clip((object_mean - ring_mean) / 128.0, 0.0, 1.0))
    asymmetry_penalty = 1.0 + 0.5 * (1.0 - fill_ratio)
    sigma_major = (
        config.base_center_sigma_px
        + config.along_sigma_fraction * blur_length
    ) * asymmetry_penalty
    sigma_minor = (
        config.base_center_sigma_px
        + config.cross_sigma_fraction * minor
    ) * asymmetry_penalty
    rotation = np.array(
        [
            [math.cos(angle), -math.sin(angle)],
            [math.sin(angle), math.cos(angle)],
        ]
    )
    covariance_px = rotation @ np.diag([sigma_major**2, sigma_minor**2]) @ rotation.T
    covariance_major, covariance_minor, covariance_angle = _ellipse_axes(
        covariance_px, confidence_95=False
    )
    pixel_error_major, pixel_error_minor, _ = _ellipse_axes(
        covariance_px, confidence_95=True
    )
    confidence_2d = float(
        np.clip(
            0.30 + 0.35 * fill_ratio + 0.25 * contrast + 0.10 * min(area / 1000.0, 1.0),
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
        confidence=confidence_2d,
        metadata={
            "streak_major_px": major,
            "streak_minor_px": minor,
            "blur_length_px": blur_length,
            "orientation_rad": angle,
        },
    )
    depth_sample = None
    position_3d = None
    covariance_3d = None
    error_1sigma = None
    error_95 = None
    reason = None
    if depth_image is not None:
        try:
            observation = backproject_color_pixel(
                detection,
                depth_image,
                calibration,
                patch_radius=config.depth_patch_radius,
            )
        except ValueError as exc:
            reason = str(exc)
        else:
            depth_sample = observation.depth
            position_3d = observation.position
            covariance_3d = observation.covariance.copy()
            covariance_3d += (
                np.eye(3) * config.systematic_3d_sigma_m**2
            )
            eigenvalues = np.linalg.eigvalsh(covariance_3d)
            error_1sigma = float(math.sqrt(max(np.trace(covariance_3d), 0.0)))
            error_95 = float(math.sqrt(7.8147 * max(float(eigenvalues[-1]), 0.0)))
    else:
        reason = "depth image not provided"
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
        orientation_disagreement_deg=float(orientation_disagreement_deg),
        orientation_residual_deg=float(orientation_residual_deg),
        orientation_sigma_deg=float(orientation_sigma_deg),
        orientation_95_deg=float(orientation_95_deg),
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
        confidence_2d=confidence_2d,
        center_shift_px=center_shift,
        depth=depth_sample,
        position_3d=position_3d,
        covariance_3d=covariance_3d,
        error_1sigma_m=error_1sigma,
        error_95_m=error_95,
        failure_reason=reason,
    )
