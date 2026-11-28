from __future__ import annotations

import math
import unittest

import cv2
import numpy as np

from ball_tracking.rgbd import RGBDCalibration
from ball_tracking.gray_single_frame import (
    GrayBallConfig,
    localize_gray_ball_in_roi,
)
from ball_tracking.single_frame import (
    ROIBounds,
    _visible_streak_extent,
    localize_ball_in_roi,
)
from ball_tracking.types import CameraModel


def _calibration() -> RGBDCalibration:
    camera = CameraModel(
        camera_id="synthetic_color",
        image_size=(200, 150),
        camera_matrix=np.array(
            [[100.0, 0.0, 100.0], [0.0, 100.0, 75.0], [0.0, 0.0, 1.0]]
        ),
        distortion_coefficients=np.zeros(5),
        distortion_model="pinhole",
        T_world_camera=np.eye(4),
        verified=True,
    )
    depth = CameraModel(
        camera_id="synthetic_depth",
        image_size=(200, 150),
        camera_matrix=camera.camera_matrix.copy(),
        distortion_coefficients=np.zeros(5),
        distortion_model="pinhole",
        T_world_camera=np.eye(4),
        verified=True,
    )
    return RGBDCalibration(
        frame_id="camera",
        color=camera,
        depth=depth,
        depth_scale_m=0.001,
        depth_aligned_to_color=True,
        depth_scale_verified=True,
        source="synthetic",
    )


class BallTrackingSingleFrameTests(unittest.TestCase):
    def test_visible_streak_extent_uses_only_supplied_component(self) -> None:
        component = np.zeros((100, 200), dtype=np.uint8)
        component[45:55, 40:140] = 1
        component[18:22, 5:195] = 1

        extent = _visible_streak_extent(
            component,
            center=np.array([90.0, 50.0]),
            angle=0.0,
            minor_axis_px=10.0,
        )

        self.assertIsNotNone(extent)
        self.assertAlmostEqual(float(extent), 95.0, delta=1.0)

    def test_blurred_streak_center_and_axis_uncertainty(self) -> None:
        image = np.zeros((150, 200, 3), dtype=np.uint8)
        cv2.line(image, (55, 75), (145, 75), (255, 255, 255), 12)
        cv2.circle(image, (55, 75), 6, (255, 255, 255), -1)
        cv2.circle(image, (145, 75), 6, (255, 255, 255), -1)
        depth = np.full((150, 200), 1000, dtype=np.uint16)
        estimate = localize_ball_in_roi(
            image,
            timestamp_ns=1_700_000_000_000_000_000,
            roi=ROIBounds.around(100, 75, 60, 200, 150),
            calibration=_calibration(),
            depth_image=depth,
        )
        self.assertAlmostEqual(estimate.u, 100.0, delta=1.5)
        self.assertAlmostEqual(estimate.v, 75.0, delta=1.0)
        self.assertGreater(estimate.streak_major_px, estimate.streak_minor_px)
        self.assertLess(
            abs(math.atan2(math.sin(estimate.orientation_rad), math.cos(estimate.orientation_rad))),
            0.15,
        )
        self.assertGreater(estimate.sigma_major_px, estimate.sigma_minor_px)
        self.assertIsNotNone(estimate.position_3d)
        np.testing.assert_allclose(estimate.position_3d, [0, 0, 1], atol=1e-9)
        self.assertGreater(estimate.error_95_m, estimate.error_1sigma_m)
        self.assertGreater(estimate.confidence_2d, 0.5)

    def test_missing_ball_fails_closed(self) -> None:
        image = np.zeros((150, 200, 3), dtype=np.uint8)
        with self.assertRaisesRegex(ValueError, "no ball-like component"):
            localize_ball_in_roi(
                image,
                timestamp_ns=1_700_000_000_000_000_000,
                roi=ROIBounds.around(100, 75, 40, 200, 150),
                calibration=_calibration(),
            )

    def test_gray_ball_hough_localization_uses_current_frame(self) -> None:
        background = np.zeros((150, 200, 3), dtype=np.uint8)
        background[:, :] = (130, 70, 45)
        image = background.copy()
        cv2.circle(image, (100, 75), 6, (120, 121, 125), -1)
        cv2.circle(image, (100, 75), 5, (128, 128, 132), -1)
        depth = np.full((150, 200), 1000, dtype=np.uint16)
        estimate = localize_gray_ball_in_roi(
            image,
            timestamp_ns=1_700_000_000_000_000_000,
            roi=ROIBounds.around(100, 75, 40, 200, 150),
            calibration=_calibration(),
            depth_image=depth,
            background=background,
            config=GrayBallConfig(),
        )
        self.assertAlmostEqual(estimate.u, 100.0, delta=1.5)
        self.assertAlmostEqual(estimate.v, 75.0, delta=1.5)
        self.assertGreaterEqual(estimate.area_px, 20)
        self.assertIsNotNone(estimate.position_3d)
        np.testing.assert_allclose(
            estimate.position_3d,
            [0.0, 0.0, 1.0],
            atol=1e-9,
        )


if __name__ == "__main__":
    unittest.main()
