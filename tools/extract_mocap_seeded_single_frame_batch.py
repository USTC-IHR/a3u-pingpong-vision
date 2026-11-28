#!/usr/bin/env python3
"""Extract single-frame ball measurements using Mocap only as a coarse ROI seed."""

from __future__ import annotations

import argparse
import csv
import io
import json
import zipfile
from pathlib import Path

import cv2
import numpy as np

from ball_tracking.gray_single_frame import (
    GrayBallConfig,
    localize_gray_ball_in_roi,
)
from ball_tracking.mocap_validation import (
    MocapTrack,
    project_camera_point,
    transform_world_to_camera,
)
from ball_tracking.rgbd import load_d457_calibration
from ball_tracking.single_frame import ROIBounds


def load_mocap(path: Path) -> MocapTrack:
    rows = []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if not all(
                row.get(key, "")
                for key in ("marker_x_m", "marker_y_m", "marker_z_m")
            ):
                continue
            rows.append(
                [
                    int(row["recv_wall_ns"]),
                    float(row["marker_x_m"]),
                    float(row["marker_y_m"]),
                    float(row["marker_z_m"]),
                ]
            )
    values = np.asarray(rows, dtype=float)
    if len(values) < 2:
        raise ValueError("Mocap CSV has fewer than two valid marker positions")
    values = values[np.argsort(values[:, 0])]
    return MocapTrack(
        timestamps_ns=values[:, 0].astype(np.int64),
        positions_m=values[:, 1:4],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--archive-prefix", required=True)
    parser.add_argument("--camera-info", required=True, type=Path)
    parser.add_argument("--mocap-csv", required=True, type=Path)
    parser.add_argument("--pose-json", required=True, type=Path)
    parser.add_argument("--camera-epoch-wall-ns", required=True, type=int)
    parser.add_argument(
        "--time-offset-s",
        required=True,
        type=float,
        help="t_camera_relative = (t_mocap_wall - camera_epoch_wall) + offset",
    )
    parser.add_argument("--start-s", type=float, default=0.0)
    parser.add_argument("--end-s", type=float, default=1e9)
    parser.add_argument("--frame-step", type=int, default=3)
    parser.add_argument("--roi-radius", type=int, default=80)
    parser.add_argument("--seed-offset-u-px", type=float, default=0.0)
    parser.add_argument("--seed-offset-v-px", type=float, default=0.0)
    parser.add_argument("--max-mocap-gap-ms", type=float, default=20.0)
    parser.add_argument("--depth-scale-m", type=float, default=0.001)
    parser.add_argument("--background", type=Path)
    parser.add_argument("--min-area-px", type=float, default=10.0)
    parser.add_argument("--max-area-px", type=float, default=1000.0)
    parser.add_argument("--max-axis-aspect", type=float, default=3.0)
    parser.add_argument("--min-fill-ratio", type=float, default=0.25)
    parser.add_argument("--max-seed-shift-px", type=float, default=90.0)
    parser.add_argument("--gray-saturation-max", type=int, default=70)
    parser.add_argument("--gray-value-min", type=int, default=100)
    parser.add_argument("--gray-value-max", type=int, default=210)
    parser.add_argument("--output-csv", required=True, type=Path)
    parser.add_argument("--output-summary-json", required=True, type=Path)
    args = parser.parse_args()

    calibration = load_d457_calibration(
        args.camera_info,
        depth_scale_m=args.depth_scale_m,
        depth_aligned_to_color=True,
    )
    pose = json.loads(args.pose_json.read_text(encoding="utf-8"))
    rotation = np.asarray(pose["R_world_to_cam"], dtype=float)
    translation = np.asarray(pose["t_world_to_cam"], dtype=float)
    mocap = load_mocap(args.mocap_csv)
    background = (
        None
        if args.background is None
        else np.load(args.background)
    )
    config = GrayBallConfig(
        saturation_max=args.gray_saturation_max,
        value_min=args.gray_value_min,
        value_max=args.gray_value_max,
        min_area_px=args.min_area_px,
        max_area_px=args.max_area_px,
        max_aspect=args.max_axis_aspect,
        min_fill_ratio=args.min_fill_ratio,
    )
    base = args.archive_prefix.rstrip("/") + "/camera/d457/"
    with zipfile.ZipFile(args.archive) as archive:
        manifest = [
            json.loads(line)
            for line in archive.open(base + "manifest.jsonl")
            if line.strip()
        ]
        rgb_rows = sorted(
            (row for row in manifest if row["stream"] == "rgb"),
            key=lambda row: int(row["source_stamp_ns"]),
        )
        depth_rows = sorted(
            (row for row in manifest if row["stream"] == "depth"),
            key=lambda row: int(row["source_stamp_ns"]),
        )
        camera_t0_ns = int(rgb_rows[0]["source_stamp_ns"])
        selected = [
            row
            for row in rgb_rows
            if args.start_s
            <= (int(row["source_stamp_ns"]) - camera_t0_ns) / 1e9
            <= args.end_s
        ][:: args.frame_step]

        records = []
        rejections: dict[str, int] = {}
        for frame_index, row in enumerate(selected):
            camera_ns = int(row["source_stamp_ns"])
            camera_time_s = (camera_ns - camera_t0_ns) / 1e9
            mocap_target_ns = args.camera_epoch_wall_ns + (
                camera_time_s - args.time_offset_s
            ) * 1e9
            world = mocap.interpolate(
                mocap_target_ns,
                args.max_mocap_gap_ms / 1000.0,
            )
            base_record = {
                "time_s": camera_time_s,
                "source_stamp_ns": camera_ns,
                "sequence": int(row["sequence"]),
            }
            if world is None:
                rejections["mocap_gap"] = rejections.get("mocap_gap", 0) + 1
                continue
            camera_position = transform_world_to_camera(
                world,
                rotation,
                translation,
            )
            projected = project_camera_point(
                camera_position,
                calibration.color.camera_matrix,
                calibration.color.distortion_coefficients,
            )
            if projected is None:
                rejections["mocap_behind_camera"] = (
                    rejections.get("mocap_behind_camera", 0) + 1
                )
                continue
            if not (
                -args.roi_radius
                <= projected[0]
                < calibration.color.image_size[0] + args.roi_radius
                and -args.roi_radius
                <= projected[1]
                < calibration.color.image_size[1] + args.roi_radius
            ):
                rejections["mocap_projection_outside"] = (
                    rejections.get("mocap_projection_outside", 0) + 1
                )
                continue
            seed_u = float(projected[0] + args.seed_offset_u_px)
            seed_v = float(projected[1] + args.seed_offset_v_px)
            if not (
                -args.roi_radius
                <= seed_u
                < calibration.color.image_size[0] + args.roi_radius
                and -args.roi_radius
                <= seed_v
                < calibration.color.image_size[1] + args.roi_radius
            ):
                rejections["corrected_seed_outside"] = (
                    rejections.get("corrected_seed_outside", 0) + 1
                )
                continue
            image = np.load(io.BytesIO(archive.read(base + row["file"])))
            depth_row = min(
                depth_rows,
                key=lambda item: abs(
                    int(item["source_stamp_ns"]) - camera_ns
                ),
            )
            depth = np.load(
                io.BytesIO(archive.read(base + depth_row["file"]))
            )
            try:
                estimate = localize_gray_ball_in_roi(
                    image,
                    camera_ns,
                    ROIBounds.around(
                        seed_u,
                        seed_v,
                        args.roi_radius,
                        image.shape[1],
                        image.shape[0],
                    ),
                    calibration,
                    depth,
                    background,
                    config,
                )
            except ValueError as exc:
                key = "localization_failed"
                rejections[key] = rejections.get(key, 0) + 1
                if len(records) < 20:
                    print(
                        f"reject t={camera_time_s:.3f}s "
                        f"seed=({seed_u:.1f},{seed_v:.1f}) {exc}",
                        flush=True,
                    )
                continue
            if estimate.center_shift_px > args.max_seed_shift_px:
                rejections["seed_shift_too_large"] = (
                    rejections.get("seed_shift_too_large", 0) + 1
                )
                continue
            aspect = max(
                estimate.streak_major_px,
                estimate.streak_minor_px,
            ) / max(
                min(estimate.streak_major_px, estimate.streak_minor_px),
                1e-9,
            )
            if aspect > args.max_axis_aspect:
                rejections["axis_aspect_too_large"] = (
                    rejections.get("axis_aspect_too_large", 0) + 1
                )
                continue
            records.append(
                {
                    **base_record,
                    "seed_u": float(projected[0]),
                    "seed_v": float(projected[1]),
                    "roi_seed_u": seed_u,
                    "roi_seed_v": seed_v,
                    "mocap_world_x_m": float(world[0]),
                    "mocap_world_y_m": float(world[1]),
                    "mocap_world_z_m": float(world[2]),
                    "mocap_camera_x_m": float(camera_position[0]),
                    "mocap_camera_y_m": float(camera_position[1]),
                    "mocap_camera_z_m": float(camera_position[2]),
                    "u": estimate.u,
                    "v": estimate.v,
                    "center_shift_px": estimate.center_shift_px,
                    "cov_xx_px": float(estimate.covariance_px[0, 0]),
                    "cov_xy_px": float(estimate.covariance_px[0, 1]),
                    "cov_yy_px": float(estimate.covariance_px[1, 1]),
                    "pixel_error_95_major_px": estimate.pixel_error_95_major_px,
                    "pixel_error_95_minor_px": estimate.pixel_error_95_minor_px,
                    "area_px": estimate.area_px,
                    "streak_major_px": estimate.streak_major_px,
                    "streak_minor_px": estimate.streak_minor_px,
                    "blur_length_px": estimate.blur_length_px,
                    "fill_ratio": estimate.fill_ratio,
                    "contrast": estimate.contrast,
                    "confidence_2d": estimate.confidence_2d,
                    "depth_m": (
                        None if estimate.depth is None else estimate.depth.depth_m
                    ),
                    "depth_sigma_m": (
                        None if estimate.depth is None else estimate.depth.sigma_m
                    ),
                    "depth_valid_ratio": (
                        None
                        if estimate.depth is None
                        else estimate.depth.valid_ratio
                    ),
                    "position_x_m": (
                        None
                        if estimate.position_3d is None
                        else float(estimate.position_3d[0])
                    ),
                    "position_y_m": (
                        None
                        if estimate.position_3d is None
                        else float(estimate.position_3d[1])
                    ),
                    "position_z_m": (
                        None
                        if estimate.position_3d is None
                        else float(estimate.position_3d[2])
                    ),
                    "error_95_m": estimate.error_95_m,
                    "status": (
                        "valid_3d"
                        if estimate.position_3d is not None
                        else "valid_2d"
                    ),
                }
            )
            if (frame_index + 1) % 300 == 0:
                print(
                    f"frames={frame_index + 1}/{len(selected)} "
                    f"accepted={len(records)}",
                    flush=True,
                )

    records.sort(key=lambda row: float(row["time_s"]))
    fields = list(records[0]) if records else [
        "time_s",
        "source_stamp_ns",
        "sequence",
        "status",
    ]
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    summary = {
        "selected_frames": len(selected),
        "accepted_frames": len(records),
        "valid_3d_frames": sum(row["status"] == "valid_3d" for row in records),
        "rejections": dict(sorted(rejections.items())),
        "time_offset_s": args.time_offset_s,
        "roi_radius_px": args.roi_radius,
        "seed_offset_px": [
            args.seed_offset_u_px,
            args.seed_offset_v_px,
        ],
        "frame_step": args.frame_step,
        "time_range_s": [args.start_s, args.end_s],
        "position_source": (
            "current-frame HSV gray-ball localization and depth; "
            "Mocap projection used only as ROI seed"
        ),
        "uses_temporal_position_fit": False,
        "uses_ballistic_model": False,
        "output_csv": str(args.output_csv),
    }
    args.output_summary_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_summary_json.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
