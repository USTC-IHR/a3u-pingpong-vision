from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import yaml

from ball_tracking.a3_d457 import load_d457_sequence
from ball_tracking.rgbd import (
    backproject_color_pixel,
    load_d457_calibration,
    sample_depth_patch,
)
from ball_tracking.types import Detection2D


def _camera_info() -> dict:
    return {
        "type": "RealsenseV3",
        "model": 1,
        "depth_intrinsics": {
            "width": 64,
            "height": 48,
            "fx": 50,
            "fy": 50,
            "ppx": 32,
            "ppy": 24,
            "distortion_model": 4,
            "coeffs": [0, 0, 0, 0, 0],
        },
        "color_intrinsics": {
            "width": 64,
            "height": 48,
            "fx": 50,
            "fy": 50,
            "ppx": 32,
            "ppy": 24,
            "distortion_model": 2,
            "coeffs": [0, 0, 0, 0, 0],
        },
        "depth_to_color": {
            "rotation": np.eye(3).reshape(-1).tolist(),
            "translation": [0, 0, 0],
        },
    }


class BallTrackingRGBDTests(unittest.TestCase):
    def test_depth_patch_and_backprojection(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "camera.yaml"
            path.write_text(yaml.safe_dump(_camera_info()), encoding="utf-8")
            calibration = load_d457_calibration(
                path,
                depth_scale_m=0.001,
                depth_aligned_to_color=True,
            )
        depth = np.full((48, 64), 1000, dtype=np.uint16)
        sample = sample_depth_patch(depth, (32, 24), 0.001)
        self.assertAlmostEqual(sample.depth_m, 1.0)
        observation = backproject_color_pixel(
            Detection2D(
                1_700_000_000_000_000_000,
                calibration.color.camera_id,
                32,
                24,
                np.eye(2) * 0.5**2,
            ),
            depth,
            calibration,
        )
        np.testing.assert_allclose(observation.position, [0, 0, 1], atol=1e-9)
        self.assertTrue(np.all(np.linalg.eigvalsh(observation.covariance) > 0))

    def test_a3_d457_manifest_pairing(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "rgb").mkdir()
            (root / "depth").mkdir()
            rgb = np.zeros((48, 64, 3), dtype=np.uint8)
            depth = np.full((48, 64), 1000, dtype=np.uint16)
            np.save(root / "rgb" / "00000000_100.npy", rgb)
            np.save(root / "depth" / "00000000_102.npy", depth)
            rows = [
                {
                    "stream": "rgb",
                    "sequence": 0,
                    "source_stamp_ns": 1_700_000_000_000_000_000,
                    "file": "rgb/00000000_100.npy",
                    "frame_id": "test",
                },
                {
                    "stream": "depth",
                    "sequence": 0,
                    "source_stamp_ns": 1_700_000_000_002_000_000,
                    "file": "depth/00000000_102.npy",
                    "frame_id": "test",
                },
            ]
            (root / "manifest.jsonl").write_text(
                "\n".join(json.dumps(row) for row in rows) + "\n",
                encoding="utf-8",
            )
            sequence = load_d457_sequence(root)
            self.assertEqual(len(sequence.frames), 1)
            self.assertEqual(sequence.frames[0].timestamp_ns, 1_700_000_000_001_000_000)
            self.assertAlmostEqual(sequence.source_offset_ms["p50"], 2.0)
            loaded_rgb = sequence.read_rgb(sequence.frames[0])
            loaded_depth = sequence.read_depth(sequence.frames[0])
            self.assertEqual(loaded_rgb.shape, rgb.shape)
            self.assertEqual(loaded_depth.dtype, np.uint16)


if __name__ == "__main__":
    unittest.main()
