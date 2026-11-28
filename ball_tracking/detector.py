"""Detector interface and a dependency-light color baseline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import cv2
import numpy as np

from .types import Detection2D


class BallDetector(Protocol):
    def detect(
        self,
        image: np.ndarray,
        timestamp_ns: int,
        camera_id: str,
    ) -> list[Detection2D]:
        """Return ball candidates ordered by descending confidence."""


@dataclass(frozen=True)
class HSVRange:
    lower: tuple[int, int, int]
    upper: tuple[int, int, int]


@dataclass(frozen=True)
class ColorDetectorConfig:
    ranges: tuple[HSVRange, ...]
    min_area_px: float = 8.0
    max_area_px: float = 5000.0
    min_fill_ratio: float = 0.35
    morphology_kernel_px: int = 3
    center_sigma_px: float = 0.75
    max_candidates: int = 5


def _hsv_range(payload: dict) -> HSVRange:
    lower = tuple(int(v) for v in payload["lower"])
    upper = tuple(int(v) for v in payload["upper"])
    if len(lower) != 3 or len(upper) != 3:
        raise ValueError("HSV lower/upper must contain three values")
    if not all(0 <= v <= 255 for v in lower + upper):
        raise ValueError("HSV values must be in [0, 255]")
    if any(lo > hi for lo, hi in zip(lower, upper)):
        raise ValueError("HSV lower bound exceeds upper bound")
    return HSVRange(lower=lower, upper=upper)


def color_config_from_dict(payload: dict) -> ColorDetectorConfig:
    ranges = tuple(_hsv_range(item) for item in payload["ranges"])
    if not ranges:
        raise ValueError("at least one HSV range is required")
    config = ColorDetectorConfig(
        ranges=ranges,
        min_area_px=float(payload.get("min_area_px", 8.0)),
        max_area_px=float(payload.get("max_area_px", 5000.0)),
        min_fill_ratio=float(payload.get("min_fill_ratio", 0.35)),
        morphology_kernel_px=int(payload.get("morphology_kernel_px", 3)),
        center_sigma_px=float(payload.get("center_sigma_px", 0.75)),
        max_candidates=int(payload.get("max_candidates", 5)),
    )
    if config.min_area_px <= 0 or config.max_area_px <= config.min_area_px:
        raise ValueError("invalid detector area bounds")
    if not 0 <= config.min_fill_ratio <= 1:
        raise ValueError("min_fill_ratio must be in [0, 1]")
    if config.center_sigma_px <= 0:
        raise ValueError("center_sigma_px must be positive")
    return config


class ColorBallDetector:
    """Controlled-lighting baseline; replaceable by a learned detector later."""

    def __init__(self, config: ColorDetectorConfig):
        self.config = config

    def detect(
        self,
        image: np.ndarray,
        timestamp_ns: int,
        camera_id: str,
    ) -> list[Detection2D]:
        if image is None or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("detector expects a BGR image")
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
        for color_range in self.config.ranges:
            mask = cv2.bitwise_or(
                mask,
                cv2.inRange(
                    hsv,
                    np.asarray(color_range.lower, dtype=np.uint8),
                    np.asarray(color_range.upper, dtype=np.uint8),
                ),
            )
        kernel_size = self.config.morphology_kernel_px
        if kernel_size > 1:
            kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        candidates: list[Detection2D] = []
        for contour in contours:
            area = float(cv2.contourArea(contour))
            if not self.config.min_area_px <= area <= self.config.max_area_px:
                continue
            moments = cv2.moments(contour)
            if moments["m00"] <= 1e-9:
                continue
            u = moments["m10"] / moments["m00"]
            v = moments["m01"] / moments["m00"]
            (_, _), radius = cv2.minEnclosingCircle(contour)
            enclosing_area = np.pi * radius * radius
            fill_ratio = area / max(enclosing_area, 1e-9)
            if fill_ratio < self.config.min_fill_ratio:
                continue
            base_variance = self.config.center_sigma_px**2
            var_u = max(moments["mu20"] / moments["m00"], base_variance)
            var_v = max(moments["mu02"] / moments["m00"], base_variance)
            cov_uv = moments["mu11"] / moments["m00"]
            covariance = np.array([[var_u, cov_uv], [cov_uv, var_v]], dtype=float)
            covariance += np.eye(2) * 1e-6
            confidence = float(
                np.clip(
                    0.35 + 0.5 * fill_ratio + 0.15 * min(area / 100.0, 1.0),
                    0.0,
                    1.0,
                )
            )
            candidates.append(
                Detection2D(
                    timestamp_ns=timestamp_ns,
                    camera_id=camera_id,
                    u=float(u),
                    v=float(v),
                    covariance_px=covariance,
                    confidence=confidence,
                    metadata={"area_px": area, "fill_ratio": fill_ratio},
                )
            )
        candidates.sort(key=lambda item: item.confidence, reverse=True)
        return candidates[: self.config.max_candidates]
