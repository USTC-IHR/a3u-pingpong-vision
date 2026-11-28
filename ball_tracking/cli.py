"""Command-line entry points for single-frame ball localization."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np

from .a3_d457 import load_d457_sequence, load_observation_rows
from .rgbd import backproject_color_pixel, load_d457_calibration
from .single_frame import ROIBounds, localize_ball_in_roi
from .types import Detection2D


def rgbd_inspect_command(args) -> int:
    sequence = load_d457_sequence(args.dataset)
    calibration = load_d457_calibration(
        args.camera_info,
        depth_scale_m=args.depth_scale_m,
        depth_aligned_to_color=args.assume_aligned_depth,
    )
    frame = sequence.frames[0]
    rgb = sequence.read_rgb(frame)
    depth = sequence.read_depth(frame)
    valid = depth[depth > 0]
    summary = {
        "dataset": str(sequence.root),
        "paired_frames": len(sequence.frames),
        "duration_s": (
            sequence.frames[-1].timestamp_ns - sequence.frames[0].timestamp_ns
        )
        / 1e9,
        "source_offset_ms": sequence.source_offset_ms,
        "rgb_shape": list(rgb.shape),
        "depth_shape": list(depth.shape),
        "depth_nonzero_ratio": float(np.count_nonzero(depth) / depth.size),
        "depth_raw_percentiles": (
            np.percentile(valid, [1, 50, 95, 99]).tolist() if valid.size else []
        ),
        "depth_scale_m": calibration.depth_scale_m,
        "depth_scale_verified": calibration.depth_scale_verified,
        "depth_aligned_to_color": calibration.depth_aligned_to_color,
        "camera_info": calibration.source,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def rgbd_observations_command(args) -> int:
    sequence = load_d457_sequence(args.dataset)
    calibration = load_d457_calibration(
        args.camera_info,
        depth_scale_m=args.depth_scale_m,
        depth_aligned_to_color=args.assume_aligned_depth,
    )
    frame_by_sequence = {frame.sequence: frame for frame in sequence.frames}
    observations = load_observation_rows(args.observations)
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    failures = 0
    for item in observations:
        frame = frame_by_sequence.get(item.sequence)
        if frame is None:
            failures += 1
            continue
        radius_px = max(2.0, math.sqrt(max(item.area_px, 1.0) / math.pi) / 3.0)
        sigma_px = max(0.75, radius_px / 3.0)
        detection = Detection2D(
            timestamp_ns=frame.timestamp_ns,
            camera_id=calibration.color.camera_id,
            u=item.u_px,
            v=item.v_px,
            covariance_px=np.eye(2) * sigma_px**2,
            confidence=float(np.clip(item.area_px / 1000.0, 0.05, 1.0)),
            metadata={"event_id": item.event_id, "source_area_px": item.area_px},
        )
        try:
            observation = backproject_color_pixel(
                detection,
                sequence.read_depth(frame),
                calibration,
                patch_radius=args.depth_patch_radius,
            )
        except ValueError:
            failures += 1
            continue
        rows.append(
            {
                "event_id": item.event_id,
                "sequence": item.sequence,
                "timestamp_ns": frame.timestamp_ns,
                "u_px": item.u_px,
                "v_px": item.v_px,
                "depth_m": observation.depth.depth_m,
                "depth_sigma_m": observation.depth.sigma_m,
                "depth_valid_ratio": observation.depth.valid_ratio,
                "x_m": observation.position[0],
                "y_m": observation.position[1],
                "z_m": observation.position[2],
                "cov_xx": observation.covariance[0, 0],
                "cov_yy": observation.covariance[1, 1],
                "cov_zz": observation.covariance[2, 2],
            }
        )
    fieldnames = [
        "event_id",
        "sequence",
        "timestamp_ns",
        "u_px",
        "v_px",
        "depth_m",
        "depth_sigma_m",
        "depth_valid_ratio",
        "x_m",
        "y_m",
        "z_m",
        "cov_xx",
        "cov_yy",
        "cov_zz",
    ]
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(
        json.dumps(
            {
                "input_observations": len(observations),
                "converted_observations": len(rows),
                "failed_observations": failures,
                "output": str(output),
                "coordinate_frame": calibration.frame_id,
                "depth_scale_m": calibration.depth_scale_m,
                "depth_scale_verified": calibration.depth_scale_verified,
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


def single_frame_command(args) -> int:
    sequence = load_d457_sequence(args.dataset)
    frame = next(
        (item for item in sequence.frames if item.sequence == args.sequence),
        None,
    )
    if frame is None:
        raise ValueError(f"sequence {args.sequence} not found")
    calibration = load_d457_calibration(
        args.camera_info,
        depth_scale_m=args.depth_scale_m,
        depth_aligned_to_color=True,
    )
    image = sequence.read_rgb(frame)
    depth = sequence.read_depth(frame)
    estimate = localize_ball_in_roi(
        image,
        frame.timestamp_ns,
        ROIBounds.around(
            args.u,
            args.v,
            args.roi_radius,
            image.shape[1],
            image.shape[0],
        ),
        calibration,
        depth,
    )
    output = Path(args.output_directory).resolve()
    output.mkdir(parents=True, exist_ok=True)
    payload = estimate.to_dict()
    (output / f"single_frame_{args.sequence}.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    annotated = image.copy()
    center = (int(round(estimate.u)), int(round(estimate.v)))
    cv2.drawMarker(
        annotated,
        center,
        (0, 255, 0),
        cv2.MARKER_CROSS,
        28,
        2,
        cv2.LINE_AA,
    )
    values, vectors = np.linalg.eigh(estimate.covariance_px)
    order = np.argsort(values)[::-1]
    values = values[order]
    vectors = vectors[:, order]
    angle = math.degrees(math.atan2(vectors[1, 0], vectors[0, 0]))
    axes = (
        max(1, int(round(estimate.pixel_error_95_major_px))),
        max(1, int(round(estimate.pixel_error_95_minor_px))),
    )
    cv2.ellipse(
        annotated,
        center,
        axes,
        angle,
        0,
        360,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )
    radius = max(80, 3 * args.roi_radius)
    x0 = max(0, center[0] - radius)
    y0 = max(0, center[1] - radius)
    x1 = min(image.shape[1], center[0] + radius)
    y1 = min(image.shape[0], center[1] + radius)
    crop = annotated[y0:y1, x0:x1]
    crop = cv2.resize(crop, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(str(output / f"single_frame_{args.sequence}.png"), crop)
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Single-frame ping-pong ball localization")
    commands = parser.add_subparsers(dest="command", required=True)
    rgbd_inspect = commands.add_parser(
        "rgbd-inspect",
        help="Inspect an A3 D457 RGB-D npy sequence",
    )
    rgbd_inspect.add_argument("dataset")
    rgbd_inspect.add_argument("--camera-info", required=True)
    rgbd_inspect.add_argument("--depth-scale-m", type=float, default=0.001)
    rgbd_inspect.add_argument("--assume-aligned-depth", action="store_true")
    rgbd_inspect.set_defaults(func=rgbd_inspect_command)
    rgbd_observations = commands.add_parser(
        "rgbd-observations",
        help="Convert detected RGB pixels and depth patches into single-frame 3D positions",
    )
    rgbd_observations.add_argument("dataset")
    rgbd_observations.add_argument("--camera-info", required=True)
    rgbd_observations.add_argument("--observations", required=True)
    rgbd_observations.add_argument("--output", required=True)
    rgbd_observations.add_argument("--depth-scale-m", type=float, default=0.001)
    rgbd_observations.add_argument("--depth-patch-radius", type=int, default=3)
    rgbd_observations.add_argument("--assume-aligned-depth", action="store_true")
    rgbd_observations.set_defaults(func=rgbd_observations_command)
    single_frame = commands.add_parser(
        "single-frame",
        help="Localize one ball from one RGB-D frame and estimate uncertainty",
    )
    single_frame.add_argument("dataset")
    single_frame.add_argument("--camera-info", required=True)
    single_frame.add_argument("--sequence", type=int, required=True)
    single_frame.add_argument("--u", type=float, required=True)
    single_frame.add_argument("--v", type=float, required=True)
    single_frame.add_argument("--roi-radius", type=int, default=40)
    single_frame.add_argument("--depth-scale-m", type=float, default=0.001)
    single_frame.add_argument("--output-directory", required=True)
    single_frame.set_defaults(func=single_frame_command)
    args = parser.parse_args()
    raise SystemExit(args.func(args))


if __name__ == "__main__":
    main()
