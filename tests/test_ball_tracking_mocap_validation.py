from __future__ import annotations

import csv
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import numpy as np

from ball_tracking.mocap_validation import (
    MocapTrack,
    compare_mocap_pair,
    transform_world_to_camera,
)
from ball_tracking.rgbd import load_d457_calibration


ROOT = Path(__file__).resolve().parents[1]


class MocapValidationTests(unittest.TestCase):
    def test_interpolation_and_gap_rejection(self) -> None:
        track = MocapTrack(
            timestamps_ns=np.array([1_000_000_000, 1_010_000_000]),
            positions_m=np.array([[0.0, 0.0, 1.0], [0.1, 0.0, 1.0]]),
        )
        np.testing.assert_allclose(
            track.interpolate(1_005_000_000, max_gap_s=0.02),
            [0.05, 0.0, 1.0],
        )
        self.assertIsNone(track.interpolate(1_005_000_000, max_gap_s=0.005))

    def test_compare_pair_projects_and_checks_covariance(self) -> None:
        world = np.array([0.1, 0.0, 1.0])
        rotation = np.eye(3)
        translation = np.zeros(3)
        camera_matrix = np.array(
            [[100.0, 0.0, 50.0], [0.0, 100.0, 40.0], [0.0, 0.0, 1.0]]
        )
        distortion = np.zeros(5)
        np.testing.assert_allclose(
            transform_world_to_camera(world, rotation, translation),
            world,
        )
        pair = compare_mocap_pair(
            timestamp_ns=1,
            mocap_timestamp_ns=1,
            world_m=world,
            visual_uv=np.array([60.5, 40.5]),
            visual_covariance_px=np.diag([2.0**2, 2.0**2]),
            rotation_world_to_camera=rotation,
            translation_world_to_camera_m=translation,
            camera_matrix=camera_matrix,
            distortion_coefficients=distortion,
            visual_camera_m=np.array([0.11, 0.0, 1.0]),
        )
        self.assertIsNotNone(pair)
        assert pair is not None
        np.testing.assert_allclose(pair.projected_uv, [60.0, 40.0], atol=1e-9)
        self.assertAlmostEqual(pair.pixel_error_norm_px, np.hypot(0.5, 0.5))
        self.assertTrue(pair.covered_by_visual_95)
        self.assertAlmostEqual(pair.position_error_norm_m, 0.01)

    def test_evaluator_computes_paired_errors_when_prerequisites_pass(
        self,
    ) -> None:
        tool_path = ROOT / "tools" / "evaluate_single_frame_mocap.py"
        spec = importlib.util.spec_from_file_location(
            "evaluate_single_frame_mocap",
            tool_path,
        )
        self.assertIsNotNone(spec)
        self.assertIsNotNone(spec.loader)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        camera_info = (
            ROOT
            / "robot_param"
            / "hal"
            / "d457_chest_front_depth_camera_info.yaml"
        )
        calibration = load_d457_calibration(
            camera_info,
            depth_scale_m=0.001,
            depth_aligned_to_color=True,
        )
        fx = calibration.color.camera_matrix[0, 0]
        fy = calibration.color.camera_matrix[1, 1]
        cx = calibration.color.camera_matrix[0, 2]
        cy = calibration.color.camera_matrix[1, 2]
        first_stamp_ns = 1_700_000_000_000_000_000
        world_points = np.array(
            [[0.0, 0.0, 1.0], [0.01, 0.0, 1.0]],
            dtype=float,
        )
        visual_uv = np.column_stack(
            [
                cx + fx * world_points[:, 0] / world_points[:, 2],
                cy + fy * world_points[:, 1] / world_points[:, 2],
            ]
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            visual_csv = root / "visual.csv"
            with visual_csv.open("w", newline="", encoding="utf-8") as handle:
                fields = [
                    "event_id",
                    "time_s",
                    "sequence",
                    "u",
                    "v",
                    "cov_xx_px",
                    "cov_xy_px",
                    "cov_yy_px",
                    "position_x_m",
                    "position_y_m",
                    "position_z_m",
                ]
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                for index, (uv, world) in enumerate(
                    zip(visual_uv, world_points, strict=True)
                ):
                    writer.writerow(
                        {
                            "event_id": "test",
                            "time_s": index * 0.01,
                            "sequence": index,
                            "u": uv[0],
                            "v": uv[1],
                            "cov_xx_px": 4.0,
                            "cov_xy_px": 0.0,
                            "cov_yy_px": 4.0,
                            "position_x_m": world[0],
                            "position_y_m": world[1],
                            "position_z_m": world[2],
                        }
                    )
            mocap_csv = root / "mocap.csv"
            with mocap_csv.open("w", newline="", encoding="utf-8") as handle:
                fields = [
                    "recv_wall_ns",
                    "marker_x_m",
                    "marker_y_m",
                    "marker_z_m",
                ]
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                for index, world in enumerate(world_points):
                    writer.writerow(
                        {
                            "recv_wall_ns": first_stamp_ns + index * 10_000_000,
                            "marker_x_m": world[0],
                            "marker_y_m": world[1],
                            "marker_z_m": world[2],
                        }
                    )
            pose_json = root / "pose.json"
            pose_json.write_text(
                json.dumps(
                    {
                        "R_world_to_cam": np.eye(3).tolist(),
                        "t_world_to_cam": [0.0, 0.0, 0.0],
                    }
                ),
                encoding="utf-8",
            )
            output = root / "output"
            argv = [
                str(tool_path),
                "--visual-csv",
                str(visual_csv),
                "--mocap-csv",
                str(mocap_csv),
                "--pose-json",
                str(pose_json),
                "--camera-info",
                str(camera_info),
                "--output-directory",
                str(output),
                "--camera-first-source-stamp-ns",
                str(first_stamp_ns),
                "--time-offset-s",
                "0",
                "--mocap-role",
                "ball_center",
                "--mocap-ball-identity-verified",
                "--time-sync-verified",
                "--extrinsics-verified",
            ]
            with (
                mock.patch.object(sys, "argv", argv),
                redirect_stdout(io.StringIO()),
            ):
                module.main()
            summary = json.loads(
                (output / "single_frame_mocap_error.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(summary["paired_frames"], 2)
            self.assertLess(
                summary["metrics"]["pixel_error_norm_px"]["max"],
                1e-3,
            )
            self.assertLess(
                summary["metrics"]["position_error_norm_m"]["max"],
                1e-6,
            )


if __name__ == "__main__":
    unittest.main()
