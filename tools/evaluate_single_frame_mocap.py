#!/usr/bin/env python3
"""Compare per-frame visual ball positions with calibrated Mocap references."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from ball_tracking.mocap_validation import (
    MocapTrack,
    compare_mocap_pair,
    percentile_stats,
)
from ball_tracking.rgbd import load_d457_calibration


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def parse_float(row: dict[str, str], key: str) -> float | None:
    value = row.get(key, "")
    return float(value) if value not in ("", None) else None


def load_mocap(path: Path) -> tuple[MocapTrack, int]:
    rows = read_rows(path)
    valid = [
        row
        for row in rows
        if all(
            row.get(key, "") != ""
            for key in ("marker_x_m", "marker_y_m", "marker_z_m")
        )
    ]
    if len(valid) < 2:
        raise ValueError("Mocap CSV has fewer than two complete ball positions")
    timestamps_ns = np.asarray(
        [int(row["recv_wall_ns"]) for row in valid],
        dtype=np.int64,
    )
    positions_m = np.asarray(
        [
            [
                float(row["marker_x_m"]),
                float(row["marker_y_m"]),
                float(row["marker_z_m"]),
            ]
            for row in valid
        ],
        dtype=float,
    )
    order = np.argsort(timestamps_ns)
    return MocapTrack(timestamps_ns[order], positions_m[order]), len(rows)


def camera_timestamp_ns(
    row: dict[str, str],
    first_source_stamp_ns: int | None,
) -> int:
    if row.get("timestamp_ns"):
        return int(row["timestamp_ns"])
    if row.get("source_stamp_ns"):
        return int(row["source_stamp_ns"])
    time_s = parse_float(row, "time_s")
    if time_s is None:
        raise ValueError("visual CSV needs timestamp_ns, source_stamp_ns, or time_s")
    if first_source_stamp_ns is None:
        raise ValueError(
            "--camera-first-source-stamp-ns is required when visual CSV uses time_s"
        )
    return first_source_stamp_ns + int(round(time_s * 1e9))


def build_summary(paired: list[dict]) -> dict:
    pixel_x = [row["pixel_error_u_px"] for row in paired]
    pixel_y = [row["pixel_error_v_px"] for row in paired]
    pixel_norm = [row["pixel_error_norm_px"] for row in paired]
    position_rows = [row for row in paired if row["position_error_norm_m"] is not None]
    position_x = [row["position_error_x_m"] for row in position_rows]
    position_y = [row["position_error_y_m"] for row in position_rows]
    position_z = [row["position_error_z_m"] for row in position_rows]
    position_norm = [row["position_error_norm_m"] for row in position_rows]
    by_event: dict[str, dict] = {}
    for event_id in sorted({row["event_id"] for row in paired}):
        subset = [row for row in paired if row["event_id"] == event_id]
        position_subset = [
            row for row in subset if row["position_error_norm_m"] is not None
        ]
        by_event[event_id] = {
            "paired_frames": len(subset),
            "pixel_error_norm_px": percentile_stats(
                [row["pixel_error_norm_px"] for row in subset]
            ),
            "position_error_norm_m": percentile_stats(
                [row["position_error_norm_m"] for row in position_subset]
            ),
            "pixel_95_coverage": float(
                np.mean([row["covered_by_visual_95"] for row in subset])
            ),
        }
    return {
        "paired_frames": len(paired),
        "pixel_error_u_px": percentile_stats(pixel_x),
        "pixel_error_v_px": percentile_stats(pixel_y),
        "pixel_error_norm_px": percentile_stats(pixel_norm),
        "position_error_x_m": percentile_stats(position_x),
        "position_error_y_m": percentile_stats(position_y),
        "position_error_z_m": percentile_stats(position_z),
        "position_error_norm_m": percentile_stats(position_norm),
        "pixel_95_coverage": (
            float(np.mean([row["covered_by_visual_95"] for row in paired]))
            if paired
            else None
        ),
        "events": by_event,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--visual-csv", required=True, type=Path)
    parser.add_argument("--mocap-csv", required=True, type=Path)
    parser.add_argument("--pose-json", required=True, type=Path)
    parser.add_argument("--camera-info", required=True, type=Path)
    parser.add_argument("--output-directory", required=True, type=Path)
    parser.add_argument("--camera-first-source-stamp-ns", type=int)
    parser.add_argument(
        "--camera-epoch-wall-ns",
        type=int,
        help=(
            "Optional recording-session wall epoch. When provided, "
            "t_camera_rel = (t_mocap_wall - epoch) + offset."
        ),
    )
    parser.add_argument("--time-offset-s", type=float)
    parser.add_argument("--max-mocap-gap-ms", type=float, default=20.0)
    parser.add_argument("--max-projection-margin-px", type=float, default=0.0)
    parser.add_argument("--mocap-role", default="unverified")
    parser.add_argument("--mocap-ball-identity-verified", action="store_true")
    parser.add_argument("--time-sync-verified", action="store_true")
    parser.add_argument("--extrinsics-verified", action="store_true")
    args = parser.parse_args()

    output = args.output_directory.resolve()
    output.mkdir(parents=True, exist_ok=True)
    prerequisites = {
        "mocap_role": args.mocap_role,
        "mocap_ball_identity_verified": args.mocap_ball_identity_verified,
        "time_sync_verified": args.time_sync_verified,
        "extrinsics_verified": args.extrinsics_verified,
        "time_offset_s": args.time_offset_s,
    }
    blocked_reasons = [
        reason
        for reason, passed in (
            ("Mocap marker identity is not a verified ball center", args.mocap_ball_identity_verified),
            ("camera-Mocap time synchronization is not verified", args.time_sync_verified),
            ("camera-Mocap extrinsics are not verified", args.extrinsics_verified),
            ("verified time offset is missing", args.time_offset_s is not None),
        )
        if not passed
    ]
    visual_rows = read_rows(args.visual_csv)
    paired: list[dict] = []
    input_frames = len(visual_rows)
    rejected_projection = 0
    rejected_gap = 0
    if not blocked_reasons:
        calibration = load_d457_calibration(
            args.camera_info,
            depth_scale_m=0.001,
            depth_aligned_to_color=True,
        )
        pose = json.loads(args.pose_json.read_text(encoding="utf-8"))
        rotation = np.asarray(pose["R_world_to_cam"], dtype=float)
        translation = np.asarray(pose["t_world_to_cam"], dtype=float)
        track, _ = load_mocap(args.mocap_csv)
        height = calibration.color.image_size[1]
        width = calibration.color.image_size[0]
        margin = args.max_projection_margin_px
        for row in visual_rows:
            timestamp_ns = camera_timestamp_ns(
                row,
                args.camera_first_source_stamp_ns,
            )
            if args.camera_epoch_wall_ns is not None:
                if args.camera_first_source_stamp_ns is None:
                    raise ValueError(
                        "--camera-first-source-stamp-ns is required with "
                        "--camera-epoch-wall-ns"
                    )
                camera_relative_s = (
                    timestamp_ns - args.camera_first_source_stamp_ns
                ) / 1e9
                mocap_timestamp_ns = args.camera_epoch_wall_ns + int(
                    round(
                        (camera_relative_s - args.time_offset_s) * 1e9
                    )
                )
            else:
                mocap_timestamp_ns = timestamp_ns - int(
                    round(args.time_offset_s * 1e9)
                )
            world = track.interpolate(
                mocap_timestamp_ns,
                args.max_mocap_gap_ms / 1000.0,
            )
            if world is None:
                rejected_gap += 1
                continue
            visual_camera = None
            if all(
                parse_float(row, key) is not None
                for key in ("position_x_m", "position_y_m", "position_z_m")
            ):
                visual_camera = np.asarray(
                    [
                        parse_float(row, "position_x_m"),
                        parse_float(row, "position_y_m"),
                        parse_float(row, "position_z_m"),
                    ],
                    dtype=float,
                )
            pair = compare_mocap_pair(
                timestamp_ns=timestamp_ns,
                mocap_timestamp_ns=mocap_timestamp_ns,
                world_m=world,
                visual_uv=np.asarray(
                    [parse_float(row, "u"), parse_float(row, "v")],
                    dtype=float,
                ),
                visual_covariance_px=np.asarray(
                    [
                        [
                            parse_float(row, "cov_xx_px"),
                            parse_float(row, "cov_xy_px"),
                        ],
                        [
                            parse_float(row, "cov_xy_px"),
                            parse_float(row, "cov_yy_px"),
                        ],
                    ],
                    dtype=float,
                ),
                rotation_world_to_camera=rotation,
                translation_world_to_camera_m=translation,
                camera_matrix=calibration.color.camera_matrix,
                distortion_coefficients=calibration.color.distortion_coefficients,
                visual_camera_m=visual_camera,
            )
            if pair is None:
                rejected_projection += 1
                continue
            if not (
                -margin <= pair.projected_uv[0] < width + margin
                and -margin <= pair.projected_uv[1] < height + margin
            ):
                rejected_projection += 1
                continue
            paired.append(
                {
                    "event_id": row.get("event_id", ""),
                    "sequence": row.get("sequence", ""),
                    "timestamp_ns": pair.timestamp_ns,
                    "mocap_timestamp_ns": pair.mocap_timestamp_ns,
                    "visual_u_px": pair.visual_uv[0],
                    "visual_v_px": pair.visual_uv[1],
                    "mocap_projected_u_px": pair.projected_uv[0],
                    "mocap_projected_v_px": pair.projected_uv[1],
                    "pixel_error_u_px": pair.pixel_error_px[0],
                    "pixel_error_v_px": pair.pixel_error_px[1],
                    "pixel_error_norm_px": pair.pixel_error_norm_px,
                    "covered_by_visual_95": pair.covered_by_visual_95,
                    "mocap_world_x_m": pair.world_m[0],
                    "mocap_world_y_m": pair.world_m[1],
                    "mocap_world_z_m": pair.world_m[2],
                    "mocap_camera_x_m": pair.camera_m[0],
                    "mocap_camera_y_m": pair.camera_m[1],
                    "mocap_camera_z_m": pair.camera_m[2],
                    "visual_camera_x_m": (
                        None if pair.visual_camera_m is None else pair.visual_camera_m[0]
                    ),
                    "visual_camera_y_m": (
                        None if pair.visual_camera_m is None else pair.visual_camera_m[1]
                    ),
                    "visual_camera_z_m": (
                        None if pair.visual_camera_m is None else pair.visual_camera_m[2]
                    ),
                    "position_error_x_m": (
                        None if pair.position_error_m is None else pair.position_error_m[0]
                    ),
                    "position_error_y_m": (
                        None if pair.position_error_m is None else pair.position_error_m[1]
                    ),
                    "position_error_z_m": (
                        None if pair.position_error_m is None else pair.position_error_m[2]
                    ),
                    "position_error_norm_m": pair.position_error_norm_m,
                }
            )

    paired_csv = output / "single_frame_mocap_pairs.csv"
    fields = [
        "event_id",
        "sequence",
        "timestamp_ns",
        "mocap_timestamp_ns",
        "visual_u_px",
        "visual_v_px",
        "mocap_projected_u_px",
        "mocap_projected_v_px",
        "pixel_error_u_px",
        "pixel_error_v_px",
        "pixel_error_norm_px",
        "covered_by_visual_95",
        "mocap_world_x_m",
        "mocap_world_y_m",
        "mocap_world_z_m",
        "mocap_camera_x_m",
        "mocap_camera_y_m",
        "mocap_camera_z_m",
        "visual_camera_x_m",
        "visual_camera_y_m",
        "visual_camera_z_m",
        "position_error_x_m",
        "position_error_y_m",
        "position_error_z_m",
        "position_error_norm_m",
    ]
    with paired_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(paired)
    summary = {
        "status": "ok" if not blocked_reasons and paired else "blocked_or_no_pairs",
        "prerequisites": prerequisites,
        "blocked_reasons": blocked_reasons,
        "input_visual_frames": input_frames,
        "paired_frames": len(paired),
        "rejected_mocap_gap": rejected_gap,
        "rejected_projection": rejected_projection,
        "metrics": build_summary(paired),
        "paired_csv": str(paired_csv),
    }
    summary_path = output / "single_frame_mocap_error.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps({**summary, "summary_json": str(summary_path)}, indent=2))


if __name__ == "__main__":
    main()
