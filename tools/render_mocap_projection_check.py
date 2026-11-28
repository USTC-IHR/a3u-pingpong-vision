#!/usr/bin/env python3
"""Render single-frame Mocap projections without temporal trajectory fitting."""

from __future__ import annotations

import argparse
import bisect
import csv
import io
import json
import zipfile
from pathlib import Path

import cv2
import numpy as np

from ball_tracking.rgbd import load_d457_calibration


def load_mocap(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows = list(csv.DictReader(path.open(newline="", encoding="utf-8")))
    valid_rows = [
        row
        for row in rows
        if row.get("marker_x_m")
        and row.get("marker_y_m")
        and row.get("marker_z_m")
    ]
    if not valid_rows:
        raise ValueError("Mocap CSV has no complete marker positions")
    timestamps_ns = np.asarray(
        [int(row["recv_wall_ns"]) for row in valid_rows],
        dtype=np.int64,
    )
    positions_m = np.asarray(
        [
            [
                float(row["marker_x_m"]),
                float(row["marker_y_m"]),
                float(row["marker_z_m"]),
            ]
            for row in valid_rows
        ],
        dtype=float,
    )
    order = np.argsort(timestamps_ns)
    return timestamps_ns[order], positions_m[order], np.asarray(rows, dtype=object)


def interpolate_position(
    timestamps_ns: np.ndarray,
    positions_m: np.ndarray,
    timestamp_ns: float,
) -> np.ndarray | None:
    index = int(np.searchsorted(timestamps_ns, timestamp_ns))
    if index <= 0 or index >= len(timestamps_ns):
        return None
    before = int(timestamps_ns[index - 1])
    after = int(timestamps_ns[index])
    gap_ns = after - before
    if gap_ns <= 0 or gap_ns > 30_000_000:
        return None
    weight = (float(timestamp_ns) - before) / gap_ns
    return positions_m[index - 1] * (1.0 - weight) + positions_m[index] * weight


def project(
    world: np.ndarray,
    rotation: np.ndarray,
    translation: np.ndarray,
    camera_matrix: np.ndarray,
    distortion: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    camera = rotation @ world + translation
    if camera[2] <= 0.1:
        return camera, np.full(2, np.nan)
    pixel, _ = cv2.projectPoints(
        world.reshape(1, 1, 3),
        cv2.Rodrigues(rotation)[0],
        translation,
        camera_matrix,
        distortion,
    )
    return camera, pixel.reshape(2)


def contact_sheet(images: list[np.ndarray], columns: int) -> np.ndarray:
    if not images:
        raise ValueError("no images to render")
    width = max(image.shape[1] for image in images)
    height = max(image.shape[0] for image in images)
    rows = []
    for start in range(0, len(images), columns):
        row_images = images[start : start + columns]
        padded = []
        for image in row_images:
            canvas = np.zeros((height, width, 3), dtype=np.uint8)
            canvas[: image.shape[0], : image.shape[1]] = image
            padded.append(canvas)
        while len(padded) < columns:
            padded.append(np.zeros((height, width, 3), dtype=np.uint8))
        rows.append(np.hstack(padded))
    return np.vstack(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--archive-prefix", required=True)
    parser.add_argument("--camera-info", required=True, type=Path)
    parser.add_argument("--pose-json", required=True, type=Path)
    parser.add_argument("--mocap-csv", required=True, type=Path)
    parser.add_argument("--mocap-start-s", required=True, type=float)
    parser.add_argument("--mocap-end-s", required=True, type=float)
    parser.add_argument(
        "--offsets-s",
        required=True,
        help="Comma-separated t_camera - t_mocap values.",
    )
    parser.add_argument("--samples", type=int, default=12)
    parser.add_argument(
        "--crop-half-size",
        type=int,
        default=0,
        help="Optional square crop half-size around the projected point.",
    )
    parser.add_argument("--crop-scale", type=int, default=1)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    calibration = load_d457_calibration(
        args.camera_info,
        depth_scale_m=0.001,
        depth_aligned_to_color=True,
    )
    pose = json.loads(args.pose_json.read_text(encoding="utf-8"))
    rotation = np.asarray(pose["R_world_to_cam"], dtype=float)
    translation = np.asarray(pose["t_world_to_cam"], dtype=float)
    mocap_ns, positions_m, _ = load_mocap(args.mocap_csv)
    mocap_t0_ns = int(mocap_ns[0])
    mocap_start_ns = mocap_t0_ns + int(round(args.mocap_start_s * 1e9))
    mocap_end_ns = mocap_t0_ns + int(round(args.mocap_end_s * 1e9))
    sample_mocap_times = np.linspace(mocap_start_ns, mocap_end_ns, args.samples)
    offsets = [float(value) for value in args.offsets_s.split(",")]

    requested_camera_ns = sorted(
        {
            int(round(mocap_ns + offset * 1e9))
            for offset in offsets
            for mocap_ns in sample_mocap_times
        }
    )
    base = args.archive_prefix.rstrip("/") + "/"
    with zipfile.ZipFile(args.archive) as archive:
        manifest = [
            json.loads(line)
            for line in archive.open(base + "camera/d457/manifest.jsonl")
            if line.strip()
        ]
        rgb_rows = sorted(
            (row for row in manifest if row["stream"] == "rgb"),
            key=lambda row: int(row["source_stamp_ns"]),
        )
        camera_timestamps_ns = np.asarray(
            [int(row["source_stamp_ns"]) for row in rgb_rows],
            dtype=np.int64,
        )
        sorted_camera_ns = [int(value) for value in camera_timestamps_ns]

        rendered: list[np.ndarray] = []
        for offset in offsets:
            for mocap_time_ns in sample_mocap_times:
                requested_ns = int(round(mocap_time_ns + offset * 1e9))
                index = bisect.bisect_left(sorted_camera_ns, requested_ns)
                nearby = [
                    candidate
                    for candidate in (index - 1, index)
                    if 0 <= candidate < len(rgb_rows)
                ]
                if not nearby:
                    continue
                frame_index = min(
                    nearby,
                    key=lambda candidate: abs(
                        int(camera_timestamps_ns[candidate]) - requested_ns
                    ),
                )
                camera_time_ns = int(camera_timestamps_ns[frame_index])
                if abs(camera_time_ns - requested_ns) > 17_000_000:
                    continue
                world = interpolate_position(
                    mocap_ns,
                    positions_m,
                    mocap_time_ns,
                )
                if world is None:
                    continue
                camera, pixel = project(
                    world,
                    rotation,
                    translation,
                    calibration.color.camera_matrix,
                    calibration.color.distortion_coefficients,
                )
                if (
                    not np.isfinite(pixel).all()
                    or not (-50 <= pixel[0] < 1330 and -50 <= pixel[1] < 770)
                ):
                    continue
                row = rgb_rows[frame_index]
                image = np.load(
                    io.BytesIO(archive.read(base + "camera/d457/" + row["file"]))
                )
                u, v = (int(round(value)) for value in pixel)
                cv2.circle(image, (u, v), 18, (0, 255, 255), 2)
                cv2.drawMarker(
                    image,
                    (u, v),
                    (0, 255, 0),
                    cv2.MARKER_CROSS,
                    28,
                    2,
                )
                label = (
                    f"cam={row['sequence']} t={row['source_stamp_ns']} "
                    f"mocap={mocap_time_ns} offset={offset:+.3f}s "
                    f"world=({world[0]:.3f},{world[1]:.3f},{world[2]:.3f}) "
                    f"camZ={camera[2]:.3f}m"
                )
                cv2.putText(
                    image,
                    label,
                    (8, 26),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.52,
                    (0, 0, 0),
                    3,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    image,
                    label,
                    (8, 26),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.52,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )
                if args.crop_half_size > 0:
                    half = args.crop_half_size
                    x0 = max(0, u - half)
                    y0 = max(0, v - half)
                    x1 = min(image.shape[1], u + half)
                    y1 = min(image.shape[0], v + half)
                    image = image[y0:y1, x0:x1]
                if args.crop_scale > 1:
                    image = cv2.resize(
                        image,
                        None,
                        fx=args.crop_scale,
                        fy=args.crop_scale,
                        interpolation=cv2.INTER_NEAREST,
                    )
                elif args.crop_half_size <= 0:
                    image = cv2.resize(image, (640, 360))
                rendered.append(image)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    sheet = contact_sheet(rendered, columns=3)
    if not cv2.imwrite(str(args.output), sheet):
        raise RuntimeError(f"failed to write {args.output}")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "rendered_frames": len(rendered),
                "mocap_start_s": args.mocap_start_s,
                "mocap_end_s": args.mocap_end_s,
                "offsets_s": offsets,
                "crop_half_size": args.crop_half_size,
                "crop_scale": args.crop_scale,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
