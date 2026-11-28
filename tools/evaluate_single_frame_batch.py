#!/usr/bin/env python3
"""Evaluate single-frame localization for every available observed ball frame."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from ball_tracking.a3_d457 import load_d457_sequence  # noqa: E402
from ball_tracking.rgbd import load_d457_calibration  # noqa: E402
from ball_tracking.single_frame import (  # noqa: E402
    ROIBounds,
    localize_ball_in_roi,
)


def read_rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def percentile(values: list[float], fraction: float) -> float | None:
    return float(np.quantile(values, fraction)) if values else None


def stats(values: list[float]) -> dict:
    return {
        "n": len(values),
        "mean": float(np.mean(values)) if values else None,
        "p50": percentile(values, 0.50),
        "p95": percentile(values, 0.95),
        "max": max(values) if values else None,
    }


def blur_bin(value: float) -> str:
    if value < 3:
        return "0-3px"
    if value < 8:
        return "3-8px"
    if value < 15:
        return "8-15px"
    if value < 30:
        return "15-30px"
    return "30px+"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--camera-info", required=True)
    parser.add_argument("--observations-3d", required=True)
    parser.add_argument("--output-directory", required=True)
    parser.add_argument("--roi-radius", type=int, default=50)
    args = parser.parse_args()

    output = Path(args.output_directory).resolve()
    output.mkdir(parents=True, exist_ok=True)
    sequence = load_d457_sequence(args.dataset)
    frame_by_sequence = {frame.sequence: frame for frame in sequence.frames}
    calibration = load_d457_calibration(
        args.camera_info,
        depth_scale_m=0.001,
        depth_aligned_to_color=True,
    )
    inputs = read_rows(Path(args.observations_3d))
    fields = [
        "event_id",
        "sequence",
        "status",
        "reason",
        "seed_u",
        "seed_v",
        "u",
        "v",
        "center_shift_px",
        "confidence_2d",
        "blur_length_px",
        "streak_major_px",
        "streak_minor_px",
        "streak_extent_px",
        "streak_length_ratio",
        "length_reliable",
        "orientation_rad",
        "orientation_reference_rad",
        "orientation_disagreement_deg",
        "orientation_residual_deg",
        "orientation_sigma_deg",
        "orientation_95_deg",
        "orientation_reliable",
        "cov_xx_px",
        "cov_xy_px",
        "cov_yy_px",
        "pixel_error_95_major_px",
        "pixel_error_95_minor_px",
        "area_px",
        "fill_ratio",
        "contrast",
        "depth_m",
        "depth_sigma_m",
        "depth_valid_ratio",
        "position_x_m",
        "position_y_m",
        "position_z_m",
        "error_1sigma_m",
        "error_95_m",
    ]
    records = []
    for row in inputs:
        sequence_number = int(row["sequence"])
        frame = frame_by_sequence.get(sequence_number)
        if frame is None:
            records.append(
                {
                    "event_id": row["event_id"],
                    "sequence": sequence_number,
                    "status": "failed",
                    "reason": "frame absent from sequence",
                    "seed_u": row["u_px"],
                    "seed_v": row["v_px"],
                }
            )
            continue
        image = sequence.read_rgb(frame)
        depth = sequence.read_depth(frame)
        try:
            estimate = localize_ball_in_roi(
                image,
                frame.timestamp_ns,
                ROIBounds.around(
                    float(row["u_px"]),
                    float(row["v_px"]),
                    args.roi_radius,
                    image.shape[1],
                    image.shape[0],
                ),
                calibration,
                depth,
            )
        except ValueError as exc:
            records.append(
                {
                    "event_id": row["event_id"],
                    "sequence": sequence_number,
                    "status": "failed",
                    "reason": str(exc),
                    "seed_u": row["u_px"],
                    "seed_v": row["v_px"],
                }
            )
            continue
        record = {
            "event_id": row["event_id"],
            "sequence": sequence_number,
            "status": "valid_3d" if estimate.position_3d is not None else "valid_2d",
            "reason": estimate.failure_reason or "",
            "seed_u": float(row["u_px"]),
            "seed_v": float(row["v_px"]),
            "u": estimate.u,
            "v": estimate.v,
            "center_shift_px": estimate.center_shift_px,
            "confidence_2d": estimate.confidence_2d,
            "blur_length_px": estimate.blur_length_px,
            "streak_major_px": estimate.streak_major_px,
            "streak_minor_px": estimate.streak_minor_px,
            "streak_extent_px": estimate.streak_extent_px,
            "streak_length_ratio": estimate.streak_length_ratio,
            "length_reliable": estimate.length_reliable,
            "orientation_rad": estimate.orientation_rad,
            "orientation_reference_rad": estimate.orientation_reference_rad,
            "orientation_disagreement_deg": estimate.orientation_disagreement_deg,
            "orientation_residual_deg": estimate.orientation_residual_deg,
            "orientation_sigma_deg": estimate.orientation_sigma_deg,
            "orientation_95_deg": estimate.orientation_95_deg,
            "orientation_reliable": estimate.orientation_reliable,
            "cov_xx_px": estimate.covariance_px[0, 0],
            "cov_xy_px": estimate.covariance_px[0, 1],
            "cov_yy_px": estimate.covariance_px[1, 1],
            "pixel_error_95_major_px": estimate.pixel_error_95_major_px,
            "pixel_error_95_minor_px": estimate.pixel_error_95_minor_px,
            "area_px": estimate.area_px,
            "fill_ratio": estimate.fill_ratio,
            "contrast": estimate.contrast,
            "depth_m": None if estimate.depth is None else estimate.depth.depth_m,
            "depth_sigma_m": None if estimate.depth is None else estimate.depth.sigma_m,
            "depth_valid_ratio": (
                None if estimate.depth is None else estimate.depth.valid_ratio
            ),
            "position_x_m": (
                None if estimate.position_3d is None else estimate.position_3d[0]
            ),
            "position_y_m": (
                None if estimate.position_3d is None else estimate.position_3d[1]
            ),
            "position_z_m": (
                None if estimate.position_3d is None else estimate.position_3d[2]
            ),
            "error_1sigma_m": estimate.error_1sigma_m,
            "error_95_m": estimate.error_95_m,
        }
        records.append(record)

    per_frame_path = output / "single_frame_per_frame.csv"
    with per_frame_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)

    valid = [
        row
        for row in records
        if row["status"] in ("valid_2d", "valid_3d")
    ]
    reliable = [row for row in valid if row.get("orientation_reliable") is True]
    blurred = [row for row in valid if float(row["blur_length_px"]) >= 6.0]
    valid_3d = [row for row in valid if row["status"] == "valid_3d"]
    bins = {}
    for label in ("0-3px", "3-8px", "8-15px", "15-30px", "30px+"):
        subset = [row for row in valid if blur_bin(float(row["blur_length_px"])) == label]
        reliable_subset = [row for row in subset if row["orientation_reliable"]]
        bins[label] = {
            "valid_frames": len(subset),
            "reliable_orientation": len(reliable_subset),
            "orientation_residual_deg": stats(
                [float(row["orientation_residual_deg"]) for row in reliable_subset]
            ),
            "pixel_95_major_px": stats(
                [float(row["pixel_error_95_major_px"]) for row in subset]
            ),
            "error_95_m": stats(
                [
                    float(row["error_95_m"])
                    for row in subset
                    if row["error_95_m"] is not None
                ]
            ),
        }
    summary = {
        "input_frames": len(inputs),
        "successful_localizations": len(valid),
        "failed_localizations": len(inputs) - len(valid),
        "valid_3d": len(valid_3d),
        "valid_2d_only": len(valid) - len(valid_3d),
        "depth_success_rate": len(valid_3d) / max(len(valid), 1),
        "orientation_reliable": len(reliable),
        "orientation_coverage_of_valid": len(reliable) / max(len(valid), 1),
        "orientation_coverage_of_blurred": len(reliable) / max(len(blurred), 1),
        "orientation_residual_deg": stats(
            [float(row["orientation_residual_deg"]) for row in reliable]
        ),
        "orientation_raw_disagreement_deg": stats(
            [float(row["orientation_disagreement_deg"]) for row in reliable]
        ),
        "length_reliable_of_orientation": sum(
            bool(row["length_reliable"]) for row in reliable
        ),
        "length_ratio": stats(
            [float(row["streak_length_ratio"]) for row in reliable]
        ),
        "center_shift_px": stats(
            [float(row["center_shift_px"]) for row in valid]
        ),
        "pixel_95_major_px": stats(
            [float(row["pixel_error_95_major_px"]) for row in valid]
        ),
        "error_95_m": stats(
            [float(row["error_95_m"]) for row in valid_3d]
        ),
        "blur_bins": bins,
    }
    (output / "single_frame_statistics.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    blur_values = [float(row["blur_length_px"]) for row in reliable]
    residual_values = [float(row["orientation_residual_deg"]) for row in reliable]
    pixel_values = [float(row["pixel_error_95_major_px"]) for row in valid]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), facecolor="#101418")
    for axis in axes:
        axis.set_facecolor("#101418")
        axis.tick_params(colors="white")
        axis.grid(color="#33404a", alpha=0.5)
        for spine in axis.spines.values():
            spine.set_color("#53616d")
    axes[0].scatter(blur_values, residual_values, color="#40d98b", s=34)
    axes[0].set_xlabel("blur length (px)", color="white")
    axes[0].set_ylabel("final orientation residual (deg)", color="white")
    axes[0].set_title("Direction agreement", color="white")
    axes[1].hist(pixel_values, bins=18, color="#45a9ff", edgecolor="#bfe3ff")
    axes[1].set_xlabel("95% pixel semi-major (px)", color="white")
    axes[1].set_ylabel("frames", color="white")
    axes[1].set_title("Position uncertainty", color="white")
    axes[2].hist(
        [float(row["error_95_m"]) * 1000 for row in valid_3d],
        bins=18,
        color="#ffbd45",
        edgecolor="#ffe4ad",
    )
    axes[2].set_xlabel("3D 95% radius (mm)", color="white")
    axes[2].set_ylabel("frames", color="white")
    axes[2].set_title("3D uncertainty", color="white")
    fig.tight_layout()
    fig.savefig(
        output / "single_frame_statistics.png",
        dpi=170,
        facecolor=fig.get_facecolor(),
    )
    plt.close(fig)
    print(
        json.dumps(
            {
                "per_frame": str(per_frame_path),
                "summary": str(output / "single_frame_statistics.json"),
                "plot": str(output / "single_frame_statistics.png"),
                **summary,
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
